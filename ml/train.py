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


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=cfg["train"]["steps"])
    args = parser.parse_args()

    torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TemperatureNet(**cfg["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    for step in range(1, args.steps + 1):
        pts = sample_points(cfg["train"]["batch_size"]).to(device)
        loss = torch.mean((model(pts) - exact_solution(pts, cfg["alpha"])) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == args.steps:
            print(f"step {step:5d}  mse {loss.item():.2e}")

    print(f"device: {device}")
    print(f"relative L2 error: {relative_l2(model, cfg['alpha'], device):.4f}")
    Path("outputs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "outputs/baseline.pt")


if __name__ == "__main__":
    main()
