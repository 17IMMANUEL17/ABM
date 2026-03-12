import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import torchvision
import torchvision.transforms as transforms

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on device: {device}")

# ==========================================
# 1. DYADIC NETWORK LAYERS (UNCHANGED)
# ==========================================
class DyadicConv2d:
    def __init__(self, in_ch, out_ch, kernel_size, device, padding=1):
        # He initialization — critical for deeper networks
        scale = np.sqrt(2.0 / (in_ch * kernel_size * kernel_size))
        self.W = torch.randn(out_ch, in_ch, kernel_size, kernel_size, device=device) * scale
        self.bias = torch.zeros(1, out_ch, 1, 1, device=device)
        self.padding = padding

    def fwd(self, x):
        return F.conv2d(x, self.W, padding=self.padding)

    def bwd(self, y):
        return F.conv_transpose2d(y, self.W, padding=self.padding)

    def compute_grad(self, x_in, y_out):
        """
        Hebbian Conv Trick:
        Computes spatial cross-correlation between input and output rates
        using F.conv2d — entirely avoids autodiff.
        """
        B = x_in.shape[0]
        x_t = x_in.transpose(0, 1)   # (in_ch, B, H, W)
        y_t = y_out.transpose(0, 1)   # (out_ch, B, H', W')
        grad_W = F.conv2d(x_t, y_t).transpose(0, 1) / B
        return grad_W


class DyadicLinear:
    def __init__(self, in_features, out_features, device):
        scale = np.sqrt(2.0 / in_features)
        self.W = torch.randn(out_features, in_features, device=device) * scale
        self.bias = torch.zeros(1, out_features, device=device)

    def fwd(self, x):
        return x @ self.W.t()

    def bwd(self, y):
        return y @ self.W

    def compute_grad(self, x_in, y_out):
        B = x_in.shape[0]
        return (y_out.t() @ x_in) / B


class DyadicAvgPool:
    """
    Average pooling — linear operator, so its transpose is exact.
    No learnable parameters.
    Forward  : avg_pool2d
    Backward : nearest upsample / k^2  (exact transpose of avg_pool)
    """
    def __init__(self, kernel_size=2):
        self.k = kernel_size

    def fwd(self, x):
        return F.avg_pool2d(x, self.k, self.k)

    def bwd(self, y):
        return F.interpolate(y, scale_factor=self.k, mode='nearest') / (self.k ** 2)

    def compute_grad(self, x_in, y_out):
        return None  # no parameters


# ==========================================
# 2. CIFAR DYADIC NETWORK
# ==========================================
class CIFARDyadicCHL:
    """
    Architecture (CIFAR 32x32x3 input):
    ─────────────────────────────────────
    Conv1 : 3  → 32,  3×3, pad=1  │ 32×32 → 32×32  (SAME)
    Pool1 : 2×2                    │ 32×32 → 16×16
    Conv2 : 32 → 64,  3×3, pad=1  │ 16×16 → 16×16  (SAME)
    Pool2 : 2×2                    │ 16×16 →  8×8
    Conv3 : 64 → 128, 3×3, pad=1  │  8×8  →  8×8   (SAME)
    Flat  :                        │ 128×8×8 = 8192
    FC1   : 8192 → 512
    FC2   :  512 → 10
    ─────────────────────────────────────
    All spatial dims stay even → no floor-division mismatch in backward path.
    """

    def __init__(self, dt=0.05):
        self.dt = dt
        self.device = device

        # padding=1 with 3×3 kernel = SAME convolution (spatial size preserved)
        self.conv1 = DyadicConv2d(3,   32,  3, device, padding=1)
        self.pool1 = DyadicAvgPool(2)
        self.conv2 = DyadicConv2d(32,  64,  3, device, padding=1)
        self.pool2 = DyadicAvgPool(2)
        self.conv3 = DyadicConv2d(64,  128, 3, device, padding=1)

        self.flat_size = 128 * 8 * 8   # 8192

        self.fc1 = DyadicLinear(self.flat_size, 512, device)
        self.fc2 = DyadicLinear(512, 10, device)

        # --- Momentum buffers for all learnable parameters ---
        self.mom = {
            'conv1_W': torch.zeros_like(self.conv1.W),
            'conv1_b': torch.zeros_like(self.conv1.bias),
            'conv2_W': torch.zeros_like(self.conv2.W),
            'conv2_b': torch.zeros_like(self.conv2.bias),
            'conv3_W': torch.zeros_like(self.conv3.W),
            'conv3_b': torch.zeros_like(self.conv3.bias),
            'fc1_W':   torch.zeros_like(self.fc1.W),
            'fc1_b':   torch.zeros_like(self.fc1.bias),
            'fc2_W':   torch.zeros_like(self.fc2.W),
            'fc2_b':   torch.zeros_like(self.fc2.bias),
        }

    # ------------------------------------------------------------------
    # CORE ALGORITHM — UNCHANGED LOGIC, EXTENDED FOR 5-LAYER ARCHITECTURE
    # ------------------------------------------------------------------
    def relax_dual(self, X_batch, Y_batch=None, phase="free",
                   max_steps=500, epsilon=5e-5):
        B = X_batch.shape[0]

        # Layer 0: Input (always clamped to data)
        z0,  zp0  = X_batch.clone(), X_batch.clone()

        # Layer 1: After Conv1 → 32×32×32  (SAME padding keeps size)
        z1  = torch.randn(B, 32,  32, 32, device=self.device) * 0.01
        zp1 = torch.randn(B, 32,  32, 32, device=self.device) * 0.01

        # Layer 2: After Conv2 → 16×16×64  (after pool1)
        z2  = torch.randn(B, 64,  16, 16, device=self.device) * 0.01
        zp2 = torch.randn(B, 64,  16, 16, device=self.device) * 0.01

        # Layer 3: After Conv3 → 8×8×128   (after pool2, SAME padding)
        z3  = torch.randn(B, 128,  8,  8, device=self.device) * 0.01
        zp3 = torch.randn(B, 128,  8,  8, device=self.device) * 0.01

        # Layer 4: FC1 → 512
        z4  = torch.randn(B, 512, device=self.device) * 0.01
        zp4 = torch.randn(B, 512, device=self.device) * 0.01

        # Layer 5: FC2 / Output → 10
        z5  = torch.randn(B, 10,  device=self.device) * 0.01
        zp5 = torch.randn(B, 10,  device=self.device) * 0.01

        # Counter-Clamp outputs in positive phase
        if phase == "clamped":
            z5  =  Y_batch.clone()
            zp5 = -Y_batch.clone()

        for step in range(max_steps):

            # --- FIRING RATES ---
            rz0,  rzp0  = torch.tanh(z0),  torch.tanh(zp0)
            rz1,  rzp1  = torch.tanh(z1),  torch.tanh(zp1)
            rz2,  rzp2  = torch.tanh(z2),  torch.tanh(zp2)
            rz3,  rzp3  = torch.tanh(z3),  torch.tanh(zp3)
            rz4,  rzp4  = torch.tanh(z4),  torch.tanh(zp4)
            rz5,  rzp5  = torch.tanh(z5),  torch.tanh(zp5)

            # Jacobian factors  φ'(u) = 1 - tanh²(u)
            rp1,  rpp1  = 1 - rz1**2,  1 - rzp1**2
            rp2,  rpp2  = 1 - rz2**2,  1 - rzp2**2
            rp3,  rpp3  = 1 - rz3**2,  1 - rzp3**2
            rp4,  rpp4  = 1 - rz4**2,  1 - rzp4**2
            rp5,  rpp5  = 1 - rz5**2,  1 - rzp5**2

            # ----------------------------------------------------------
            # POOLED RATES (no parameters, just transform)
            # ----------------------------------------------------------
            pr1,  prp1  = self.pool1.fwd(rz1),  self.pool1.fwd(rzp1)   # 16×16×32
            pr2,  prp2  = self.pool2.fwd(rz2),  self.pool2.fwd(rzp2)   #  8×8×64

            # ----------------------------------------------------------
            # FORWARD DRIVES (bottom-up)
            # ----------------------------------------------------------
            fwd_z1  = self.conv1.fwd( rz0  +  rzp0) / 2.0
            fwd_zp1 = self.conv1.fwd(-(rz0  -  rzp0)) / 2.0

            fwd_z2  = self.conv2.fwd( pr1  +  prp1) / 2.0
            fwd_zp2 = self.conv2.fwd(-(pr1  -  prp1)) / 2.0

            fwd_z3  = self.conv3.fwd( pr2  +  prp2) / 2.0
            fwd_zp3 = self.conv3.fwd(-(pr2  -  prp2)) / 2.0

            rz3_flat,  rzp3_flat  = rz3.view(B, -1),  rzp3.view(B, -1)  # 128*8*8=8192
            fwd_z4  = self.fc1.fwd( rz3_flat  +  rzp3_flat) / 2.0
            fwd_zp4 = self.fc1.fwd(-(rz3_flat -  rzp3_flat)) / 2.0

            fwd_z5  = self.fc2.fwd( rz4  +  rzp4) / 2.0
            fwd_zp5 = self.fc2.fwd(-(rz4  -  rzp4)) / 2.0

            # ----------------------------------------------------------
            # BACKWARD DRIVES (top-down, through pool via exact transpose)
            # ----------------------------------------------------------
            # FC2 → FC1
            bwd_z4  = self.fc2.bwd(rz5  - rzp5) / 2.0
            bwd_zp4 = self.fc2.bwd(rz5  + rzp5) / 2.0

            # FC1 → Conv3  (flatten → reshape)
            bwd_z3_flat  = self.fc1.bwd(rz4  - rzp4) / 2.0
            bwd_zp3_flat = self.fc1.bwd(rz4  + rzp4) / 2.0
            bwd_z3  = bwd_z3_flat.view(B, 128, 8, 8)
            bwd_zp3 = bwd_zp3_flat.view(B, 128, 8, 8)

            # Conv3 → Pool2 → Conv2
            bwd_z2  = self.pool2.bwd(self.conv3.bwd(rz3  - rzp3) / 2.0)
            bwd_zp2 = self.pool2.bwd(self.conv3.bwd(rz3  + rzp3) / 2.0)

            # Conv2 → Pool1 → Conv1
            bwd_z1  = self.pool1.bwd(self.conv2.bwd(rz2  - rzp2) / 2.0)
            bwd_zp1 = self.pool1.bwd(self.conv2.bwd(rz2  + rzp2) / 2.0)

            # ----------------------------------------------------------
            # STATE DERIVATIVES  dz = φ'(z) ⊙ (fwd + bwd + bias) - z
            # ----------------------------------------------------------
            dz1  = rp1  * (fwd_z1  + bwd_z1  + self.conv1.bias) - z1
            dzp1 = rpp1 * (fwd_zp1 + bwd_zp1 + self.conv1.bias) - zp1
            dz2  = rp2  * (fwd_z2  + bwd_z2  + self.conv2.bias) - z2
            dzp2 = rpp2 * (fwd_zp2 + bwd_zp2 + self.conv2.bias) - zp2
            dz3  = rp3  * (fwd_z3  + bwd_z3  + self.conv3.bias) - z3
            dzp3 = rpp3 * (fwd_zp3 + bwd_zp3 + self.conv3.bias) - zp3
            dz4  = rp4  * (fwd_z4  + bwd_z4  + self.fc1.bias)   - z4
            dzp4 = rpp4 * (fwd_zp4 + bwd_zp4 + self.fc1.bias)   - zp4

            # --- EULER INTEGRATION ---
            z1  += self.dt * dz1;   zp1 += self.dt * dzp1
            z2  += self.dt * dz2;   zp2 += self.dt * dzp2
            z3  += self.dt * dz3;   zp3 += self.dt * dzp3
            z4  += self.dt * dz4;   zp4 += self.dt * dzp4

            # Output layer only evolves in free phase
            if phase == "free":
                dz5  = rp5  * (fwd_z5  + self.fc2.bias) - z5
                dzp5 = rpp5 * (fwd_zp5 + self.fc2.bias) - zp5
                z5  += self.dt * dz5
                zp5 += self.dt * dzp5

            # --- CONVERGENCE CHECK (after 30-step burn-in) ---
            if step > 30:
                vels = [dz1, dzp1, dz2, dzp2, dz3, dzp3, dz4, dzp4]
                if phase == "free":
                    vels += [dz5, dzp5]
                max_vel = max(v.abs().mean().item() for v in vels)
                if max_vel < epsilon:
                    break

        rates_z  = (rz0, rz1, rz2, rz3, rz4, rz5)
        rates_zp = (rzp0, rzp1, rzp2, rzp3, rzp4, rzp5)
        return rates_z, rates_zp

    # ------------------------------------------------------------------
    # HEBBIAN UPDATE — UNCHANGED
    # ------------------------------------------------------------------
    def get_layer_updates(self, layer, u_z, u_zp, v_z, v_zp):
        """Fuses ΔS and ΔA into a single ΔW without explicit decomposition."""
        dW_sum  = layer.compute_grad(u_z + u_zp,  v_z)
        dW_diff = layer.compute_grad(u_z - u_zp, -v_zp)
        return 0.5 * (dW_sum + dW_diff)

    def _mom_update(self, key, grad, lr, mu=0.9):
        """SGD with momentum — biologically interpretable as eligibility trace."""
        self.mom[key] = mu * self.mom[key] + grad
        return lr * self.mom[key]

    # ------------------------------------------------------------------
    # INFERENCE — UNTOUCHED LOGIC, EXTENDED TO 5 LAYERS
    # ------------------------------------------------------------------
    def predict(self, X_batch, T_steps=100000, epsilon=1e-4):
        """Single-stream primal relaxation for inference."""
        B = X_batch.shape[0]
        z0 = X_batch.clone()
        z1 = torch.zeros(B, 32,  32, 32, device=self.device)
        z2 = torch.zeros(B, 64,  16, 16, device=self.device)
        z3 = torch.zeros(B, 128,  8,  8, device=self.device)
        z4 = torch.zeros(B, 512,        device=self.device)
        z5 = torch.zeros(B, 10,         device=self.device)

        for step in range(T_steps):
            rz0 = torch.tanh(z0)
            rz1 = torch.tanh(z1)
            rz2 = torch.tanh(z2)
            rz3 = torch.tanh(z3)
            rz4 = torch.tanh(z4)
            rz5 = torch.tanh(z5)

            rp1 = 1 - rz1**2
            rp2 = 1 - rz2**2
            rp3 = 1 - rz3**2
            rp4 = 1 - rz4**2
            rp5 = 1 - rz5**2

            # Pooled rates
            pr1 = self.pool1.fwd(rz1)
            pr2 = self.pool2.fwd(rz2)

            # Forward drives (bottom-up)
            fwd_z1 = self.conv1.fwd(rz0)
            fwd_z2 = self.conv2.fwd(pr1)
            fwd_z3 = self.conv3.fwd(pr2)
            fwd_z4 = self.fc1.fwd(rz3.view(B, -1))
            fwd_z5 = self.fc2.fwd(rz4)

            # Backward drives (top-down)
            bwd_z4 = self.fc2.bwd(rz5)
            bwd_z3 = self.fc1.bwd(rz4).view(B, 128, 8, 8)
            bwd_z2 = self.pool2.bwd(self.conv3.bwd(rz3))
            bwd_z1 = self.pool1.bwd(self.conv2.bwd(rz2))

            dz1 = rp1 * (fwd_z1 + bwd_z1 + self.conv1.bias) - z1
            dz2 = rp2 * (fwd_z2 + bwd_z2 + self.conv2.bias) - z2
            dz3 = rp3 * (fwd_z3 + bwd_z3 + self.conv3.bias) - z3
            dz4 = rp4 * (fwd_z4 + bwd_z4 + self.fc1.bias)   - z4
            dz5 = rp5 * (fwd_z5           + self.fc2.bias)   - z5

            z1 += self.dt * dz1
            z2 += self.dt * dz2
            z3 += self.dt * dz3
            z4 += self.dt * dz4
            z5 += self.dt * dz5

            # Global average velocity (same stopping criterion as MNIST)
            sum_vel  = (dz1.abs().sum() + dz2.abs().sum() + dz3.abs().sum()
                        + dz4.abs().sum() + dz5.abs().sum())
            total_el = dz1.numel() + dz2.numel() + dz3.numel() + dz4.numel() + dz5.numel()
            if (sum_vel / total_el).item() < epsilon:
                break

        return torch.tanh(z5)

    # ------------------------------------------------------------------
    # TRAINING LOOP
    # ------------------------------------------------------------------
    def train(self, X_train, Y_train, X_val, Y_val,
              epochs=150, batch_size=1024, lr=0.02, mu=0.9,
              max_steps=500, epsilon=5e-3):

        n_samples  = X_train.shape[0]
        loss_hist, tr_acc, val_acc = [], [], []

        for epoch in range(epochs):
            # Cosine LR decay — smooth, avoids abrupt drops
            lr_t = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))

            indices    = torch.randperm(n_samples, device=device)
            epoch_loss = 0.0

            pbar = tqdm(range(0, n_samples, batch_size), desc=f"Ep {epoch+1}/{epochs}")
            for i in pbar:
                idx     = indices[i:i+batch_size]
                X_batch = X_train[idx]
                Y_batch = Y_train[idx]
                B       = X_batch.shape[0]

                # On-the-fly augmentation (horizontal flip + random crop)
                X_batch = augment_batch(X_batch)

                # ======================================================
                # PHASES — identical contrastive structure as MNIST
                # ======================================================
                rz_p, rzp_p = self.relax_dual(X_batch, Y_batch, "clamped", max_steps, epsilon)
                rz_m, rzp_m = self.relax_dual(X_batch, None,    "free",    max_steps, epsilon)

                rz0_p,  rz1_p,  rz2_p,  rz3_p,  rz4_p,  rz5_p  = rz_p
                rzp0_p, rzp1_p, rzp2_p, rzp3_p, rzp4_p, rzp5_p = rzp_p
                rz0_m,  rz1_m,  rz2_m,  rz3_m,  rz4_m,  rz5_m  = rz_m
                rzp0_m, rzp1_m, rzp2_m, rzp3_m, rzp4_m, rzp5_m = rzp_m

                rz3_p_flat,  rzp3_p_flat  = rz3_p.view(B,-1),  rzp3_p.view(B,-1)
                rz3_m_flat,  rzp3_m_flat  = rz3_m.view(B,-1),  rzp3_m.view(B,-1)

                # ======================================================
                # HEBBIAN GRADIENTS — get_layer_updates unchanged
                # ======================================================
                # Conv1: input = raw pixel rates
                dW1 = (self.get_layer_updates(self.conv1, rz0_p, rzp0_p, rz1_p, rzp1_p) -
                       self.get_layer_updates(self.conv1, rz0_m, rzp0_m, rz1_m, rzp1_m))

                # Conv2: input = pooled conv1 rates
                pr1_p,  prp1_p = self.pool1.fwd(rz1_p),  self.pool1.fwd(rzp1_p)
                pr1_m,  prp1_m = self.pool1.fwd(rz1_m),  self.pool1.fwd(rzp1_m)
                dW2 = (self.get_layer_updates(self.conv2, pr1_p, prp1_p, rz2_p, rzp2_p) -
                       self.get_layer_updates(self.conv2, pr1_m, prp1_m, rz2_m, rzp2_m))

                # Conv3: input = pooled conv2 rates
                pr2_p,  prp2_p = self.pool2.fwd(rz2_p),  self.pool2.fwd(rzp2_p)
                pr2_m,  prp2_m = self.pool2.fwd(rz2_m),  self.pool2.fwd(rzp2_m)
                dW3 = (self.get_layer_updates(self.conv3, pr2_p, prp2_p, rz3_p, rzp3_p) -
                       self.get_layer_updates(self.conv3, pr2_m, prp2_m, rz3_m, rzp3_m))

                # FC1
                dW4 = (self.get_layer_updates(self.fc1, rz3_p_flat, rzp3_p_flat, rz4_p, rzp4_p) -
                       self.get_layer_updates(self.fc1, rz3_m_flat, rzp3_m_flat, rz4_m, rzp4_m))

                # FC2
                dW5 = (self.get_layer_updates(self.fc2, rz4_p, rzp4_p, rz5_p, rzp5_p) -
                       self.get_layer_updates(self.fc2, rz4_m, rzp4_m, rz5_m, rzp5_m))

                # ======================================================
                # WEIGHT UPDATES WITH MOMENTUM
                # ======================================================
                self.conv1.W += self._mom_update('conv1_W', dW1, lr_t, mu)
                self.conv2.W += self._mom_update('conv2_W', dW2, lr_t, mu)
                self.conv3.W += self._mom_update('conv3_W', dW3, lr_t, mu)
                self.fc1.W   += self._mom_update('fc1_W',   dW4, lr_t, mu)
                self.fc2.W   += self._mom_update('fc2_W',   dW5, lr_t, mu)

                # Bias updates (Δb = mean(r⁺ - r⁻) — same rule as MNIST)
                db1 = (rz1_p - rz1_m).mean(dim=(0,2,3), keepdim=True)
                db2 = (rz2_p - rz2_m).mean(dim=(0,2,3), keepdim=True)
                db3 = (rz3_p - rz3_m).mean(dim=(0,2,3), keepdim=True)
                db4 = (rz4_p - rz4_m).mean(dim=0, keepdim=True)
                db5 = (rz5_p - rz5_m).mean(dim=0, keepdim=True)

                self.conv1.bias += self._mom_update('conv1_b', db1, lr_t, mu)
                self.conv2.bias += self._mom_update('conv2_b', db2, lr_t, mu)
                self.conv3.bias += self._mom_update('conv3_b', db3, lr_t, mu)
                self.fc1.bias   += self._mom_update('fc1_b',   db4, lr_t, mu)
                self.fc2.bias   += self._mom_update('fc2_b',   db5, lr_t, mu)

                with torch.no_grad():
                    epoch_loss += torch.mean((rz5_m - Y_batch)**2).item()

            n_batches = max(1, n_samples // batch_size)
            loss_hist.append(epoch_loss / n_batches)

            # --- Validation (fast subset) ---
            with torch.no_grad():
                tr_pred  = self.predict(X_train[:500])
                val_pred = self.predict(X_val[:1000])
                tr_a  = (tr_pred.argmax(1) == Y_train[:500].argmax(1)).float().mean().item()
                val_a = (val_pred.argmax(1) == Y_val[:1000].argmax(1)).float().mean().item()
                tr_acc.append(tr_a)
                val_acc.append(val_a)
                print(f"  LR: {lr_t:.5f} | Loss: {loss_hist[-1]:.4f} "
                      f"| Train: {tr_a:.4f} | Val: {val_a:.4f}")

        return loss_hist, tr_acc, val_acc


# ==========================================
# 3. DATA UTILITIES
# ==========================================
def augment_batch(X_batch):
    """
    On-the-fly augmentation as pure tensor ops — no torchvision per-sample overhead.
    Applied only during training, never during inference.
      - Random horizontal flip (p=0.5)
      - Random crop  (pad=4, crop back to 32×32)
    """
    B, C, H, W = X_batch.shape

    # Random horizontal flip
    flip = torch.rand(B, device=X_batch.device) > 0.5
    X_batch = X_batch.clone()
    X_batch[flip] = torch.flip(X_batch[flip], dims=[-1])

    # Random crop: pad by 4, then crop 32×32
    pad = 4
    X_pad = F.pad(X_batch, (pad, pad, pad, pad), mode='reflect')
    top  = torch.randint(0, 2 * pad, (1,)).item()
    left = torch.randint(0, 2 * pad, (1,)).item()
    X_batch = X_pad[:, :, top:top + H, left:left + W].contiguous()

    return X_batch


def load_and_prep_cifar():
    print("Downloading CIFAR-10...")

    # Normalize to [-1, 1] — same scale convention as the MNIST version
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    train_set = torchvision.datasets.CIFAR10(root='./data', train=True,
                                              download=True, transform=transform)
    test_set  = torchvision.datasets.CIFAR10(root='./data', train=False,
                                              download=True, transform=transform)

    # Load everything into GPU tensors at once
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=len(train_set),
                                               num_workers=2, pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(test_set,  batch_size=len(test_set),
                                               num_workers=2, pin_memory=True)

    X_train_np, Y_train_raw = next(iter(train_loader))
    X_test_np,  Y_test_raw  = next(iter(test_loader))

    # One-hot → ±0.85   (same encoding as MNIST version)
    def to_onehot(y, n=10):
        oh = torch.zeros(len(y), n)
        oh.scatter_(1, y.unsqueeze(1).long(), 1.0)
        return torch.where(oh == 0, torch.tensor(-0.85), torch.tensor(0.85))

    Y_train = to_onehot(Y_train_raw)
    Y_test  = to_onehot(Y_test_raw)

    print(f"Train: {X_train_np.shape}  Test: {X_test_np.shape}")

    return (X_train_np.to(device), Y_train.to(device),
            X_test_np.to(device),  Y_test.to(device))


# ==========================================
# 4. EXECUTION
# ==========================================
if __name__ == "__main__":
    X_train, Y_train, X_test, Y_test = load_and_prep_cifar()

    net = CIFARDyadicCHL(dt=0.05)

    losses, train_accs, val_accs = net.train(
        X_train, Y_train, X_test, Y_test,
        epochs    = 150,
        batch_size= 1024,
        lr        = 0.03,     # Peak LR (cosine decay to 0)
        mu        = 0.9,      # Momentum coefficient
        max_steps = 500,      # Max relaxation steps per phase
        epsilon   = 3e-5,     # Convergence threshold
    )

    # --- Full test-set evaluation ---
    print("\n========== FINAL TEST ACCURACY ==========")
    with torch.no_grad():
        chunk_size = 500
        all_preds  = []
        for i in range(0, len(X_test), chunk_size):
            chunk = X_test[i:i+chunk_size]
            all_preds.append(net.predict(chunk).argmax(1))
        all_preds  = torch.cat(all_preds)
        labels     = Y_test.argmax(1)
        final_acc  = (all_preds == labels).float().mean().item()
        print(f"Full Test Accuracy: {final_acc:.4f}  ({final_acc*100:.2f}%)")

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(losses, color='royalblue')
    axes[0].set_title("Training Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(train_accs, label="Train", color='seagreen')
    axes[1].plot(val_accs,   label="Val",   color='tomato')
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # LR schedule preview
    lrs = [0.02 * 0.5 * (1 + np.cos(np.pi * e / 150)) for e in range(150)]
    axes[2].plot(lrs, color='darkorchid')
    axes[2].set_title("Cosine LR Schedule")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate")
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(f"CIFAR-10 Dyadic CHL  —  Final Acc: {final_acc*100:.2f}%",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig("cifar_dyadic_results.png", dpi=150)
    plt.show()
    print("Plot saved to cifar_dyadic_results.png")