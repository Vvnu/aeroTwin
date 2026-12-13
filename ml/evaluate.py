"""Day 4: train the baseline, plot the loss curve and report how good the model is.

Run from the repo root:  python -m ml.evaluate

Writes docs/loss_curve.png and prints a table of results. The last table shows how
well the model obeys the heat equation. The Week 1 model is NOT trained on the
equation, so its residual is expected to be large. The Week 2 physics loss targets it.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from ml.physics.heat import exact_solution, sample_points  # noqa: E402
from ml.train import CONFIG, relative_l2, train  # noqa: E402

FIGURE = Path(__file__).resolve().parents[1] / "docs" / "loss_curve.png"


def pde_residual(fn, pts: torch.Tensor, alpha: float) -> torch.Tensor:
    """dT/dt - alpha * (T_xx + T_yy + T_zz) at each point; zero if T obeys the heat equation."""
    p = pts.clone().requires_grad_(True)
    grad = torch.autograd.grad(fn(p).sum(), p, create_graph=True)[0]
    laplacian = sum(
        torch.autograd.grad(grad[:, i].sum(), p, create_graph=True)[0][:, i] for i in range(3)
    )
    return grad[:, 3] - alpha * laplacian


def moving_average(values: list[float], window: int) -> np.ndarray:
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_loss(losses: list[float], path: Path, window: int = 50) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    steps = np.arange(1, len(losses) + 1)
    ax.semilogy(steps, losses, color="0.75", lw=0.8, label="loss at each step")
    ax.semilogy(steps[window - 1:], moving_average(losses, window), color="C0", lw=2,
                label=f"moving average ({window} steps)")
    ax.set_xlabel("training step")
    ax.set_ylabel("mean squared error (log scale)")
    ax.set_title("Baseline training loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    alpha = cfg["alpha"]
    model, losses = train(cfg, device="cpu", verbose=False)
    plot_loss(losses, FIGURE)

    pts = sample_points(20000, torch.Generator().manual_seed(123))
    with torch.no_grad():
        true = exact_solution(pts, alpha)
        error = model(pts) - true

    print(f"Loss curve saved to {FIGURE}")
    print(f"\nFinal loss (mean of last 100 steps): {np.mean(losses[-100:]):.2e}")
    print("\n| Metric | Value |\n|---|---|")
    print(f"| Relative L2 error | {relative_l2(model, alpha, 'cpu'):.4f} |")
    print(f"| Mean absolute error | {error.abs().mean():.4f} |")
    print(f"| Max absolute error | {error.abs().max():.4f} |")

    print("\n| Time range | Relative error |\n|---|---|")
    for lo in np.arange(0.0, 1.0, 0.2):
        m = (pts[:, 3] >= lo) & (pts[:, 3] < lo + 0.2)
        rel = torch.linalg.norm(error[m]) / torch.linalg.norm(true[m])
        print(f"| {lo:.1f} to {lo + 0.2:.1f} | {rel:.4f} |")

    sample = sample_points(2000, torch.Generator().manual_seed(7))
    res_model = pde_residual(model, sample, alpha)
    rate_scale = (alpha * 3 * np.pi**2) * exact_solution(sample, alpha).pow(2).mean().sqrt()
    print("\n| Heat equation check (2000 points) | Value |\n|---|---|")
    print(f"| RMS residual of the trained model | {res_model.pow(2).mean().sqrt():.4f} |")
    print(f"| Typical size of dT/dt (RMS) | {rate_scale:.4f} |")


if __name__ == "__main__":
    main()