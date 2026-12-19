"""
Minimal 2D Gaussian splatting in PyTorch.

Idea (same as 3D Gaussian splatting, minus the camera projection):
  1. Represent an image as a set of N anisotropic, colored, semi-transparent Gaussians.
  2. "Splat" them onto the pixel grid with front-to-back alpha compositing.
  3. Because rendering is differentiable, optimize all Gaussian parameters
     with gradient descent so the render matches a target image.

Run:  python gaussian_splatting_2d.py
Needs: torch  (matplotlib optional, for saving the result)
"""
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"
H = W = 96
N = 300          # number of Gaussians
STEPS = 1500


# ---------------------------------------------------------------- target image
def make_target():
    """Synthetic target so the script needs no external files."""
    ys, xs = torch.meshgrid(
        torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij"
    )
    img = torch.stack([xs, ys, 1 - xs * ys], dim=-1) * 0.4  # soft gradient
    for cx, cy, r, col in [
        (0.30, 0.35, 0.18, (1.0, 0.2, 0.2)),
        (0.68, 0.40, 0.14, (0.2, 0.9, 0.3)),
        (0.50, 0.72, 0.20, (0.2, 0.4, 1.0)),
    ]:
        mask = ((xs - cx) ** 2 + (ys - cy) ** 2) < r**2
        img[mask] = torch.tensor(col)
    return img.to(device)


# ---------------------------------------------------------------- Gaussians
class Gaussians(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.mean = torch.nn.Parameter(torch.rand(n, 2))                 # position in [0,1]^2
        self.log_scale = torch.nn.Parameter(torch.full((n, 2), -3.5))    # std-dev (log)
        self.theta = torch.nn.Parameter(torch.rand(n) * 3.14159)         # rotation angle
        self.color_logit = torch.nn.Parameter(torch.randn(n, 3) * 0.5)   # RGB via sigmoid
        self.opacity_logit = torch.nn.Parameter(torch.full((n,), 0.0))   # opacity via sigmoid
        self.depth = torch.nn.Parameter(torch.rand(n))                   # sort key (front -> back)

    def render(self, H, W):
        # Pixel grid, (H, W, 2) in [0,1]
        ys, xs = torch.meshgrid(
            torch.linspace(0, 1, H, device=device),
            torch.linspace(0, 1, W, device=device),
            indexing="ij",
        )
        pix = torch.stack([xs, ys], dim=-1)

        # Sort Gaussians front to back
        order = torch.argsort(self.depth)
        mean = self.mean[order]
        sx, sy = self.log_scale[order].exp().unbind(-1)
        th = self.theta[order]
        color = torch.sigmoid(self.color_logit[order])
        opacity = torch.sigmoid(self.opacity_logit[order])

        # Inverse covariance  Sigma^-1 = R diag(1/sx^2, 1/sy^2) R^T  -> [[a, b], [b, c]]
        cos, sin = torch.cos(th), torch.sin(th)
        a = cos**2 / sx**2 + sin**2 / sy**2
        b = cos * sin * (1 / sx**2 - 1 / sy**2)
        c = sin**2 / sx**2 + cos**2 / sy**2

        # Gaussian weight for every (gaussian, pixel):  exp(-0.5 d^T Sigma^-1 d)
        d = pix[None] - mean[:, None, None, :]                   # (N, H, W, 2)
        dx, dy = d[..., 0], d[..., 1]
        power = -0.5 * (a[:, None, None] * dx**2
                        + 2 * b[:, None, None] * dx * dy
                        + c[:, None, None] * dy**2)
        alpha = (opacity[:, None, None] * torch.exp(power)).clamp(max=0.99)  # (N, H, W)

        # Front-to-back alpha compositing:  C = sum_i T_i * alpha_i * c_i
        # where T_i = prod_{j<i} (1 - alpha_j)
        trans = torch.cumprod(1 - alpha, dim=0)
        trans = torch.cat([torch.ones_like(trans[:1]), trans[:-1]], dim=0)   # exclusive cumprod
        weights = trans * alpha                                              # (N, H, W)
        img = (weights[..., None] * color[:, None, None, :]).sum(0)          # (H, W, 3)
        return img


# ---------------------------------------------------------------- optimize
def main():
    target = make_target()
    g = Gaussians(N).to(device)
    opt = torch.optim.Adam(
        [
            {"params": [g.mean], "lr": 5e-3},
            {"params": [g.log_scale], "lr": 5e-3},
            {"params": [g.theta], "lr": 1e-2},
            {"params": [g.color_logit], "lr": 3e-2},
            {"params": [g.opacity_logit], "lr": 3e-2},
            {"params": [g.depth], "lr": 1e-2},
        ]
    )

    for step in range(STEPS + 1):
        opt.zero_grad()
        render = g.render(H, W)
        loss = torch.nn.functional.mse_loss(render, target)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            psnr = -10 * torch.log10(loss.detach())
            print(f"step {step:4d}  loss {loss.item():.5f}  PSNR {psnr.item():.2f} dB")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(target.cpu()); ax[0].set_title("Target")
        ax[1].imshow(g.render(H, W).detach().clamp(0, 1).cpu()); ax[1].set_title(f"{N} Gaussians")
        for a_ in ax:
            a_.axis("off")
        plt.tight_layout()
        plt.savefig("result.png", dpi=150)
        print("Saved result.png")
    except ImportError:
        print("matplotlib not installed; skipping image output")


if __name__ == "__main__":
    main()