"""Week 1 baseline: SUPERVISED fit to the exact solution (no physics loss yet).

Run from the repo root:  python -m ml.train
"""
import argparse
from pathlib import Path

import torch
import yaml

from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution, sample_points

CONFIG = Path(__file__).with_name("config.yaml")


def relative_l2(model, alpha: float, device: str) -> float:
    pts = sample_points(20000, torch.Generator().manual_seed(123)).to(device)
    with torch.no_grad():
        true = exact_solution(pts, alpha)
        return (torch.linalg.norm(model(pts) - true) / torch.linalg.norm(true)).item()


def train(cfg: dict, steps: int | None = None, device: str = "cpu", verbose: bool = True):
    """Train the baseline. Returns the model and the loss at every step."""
    steps = steps or cfg["train"]["steps"]
    torch.manual_seed(cfg["seed"])
    model = TemperatureNet(**cfg["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    losses: list[float] = []

    for step in range(1, steps + 1):
        pts = sample_points(cfg["train"]["batch_size"]).to(device)
        loss = torch.mean((model(pts) - exact_solution(pts, cfg["alpha"])) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if verbose and (step % 500 == 0 or step == steps):
            print(f"step {step:5d}  mse {losses[-1]:.2e}")
    return model, losses


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=cfg["train"]["steps"])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = train(cfg, args.steps, device)

    print(f"device: {device}")
    print(f"relative L2 error: {relative_l2(model, cfg['alpha'], device):.4f}")
    Path("outputs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "outputs/baseline.pt")


if __name__ == "__main__":
    main()