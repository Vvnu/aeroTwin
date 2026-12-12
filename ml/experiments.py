"""Day 3: compare network sizes on the supervised baseline.

Run from the repo root:  python -m ml.experiments
"""
import time

import torch
import yaml

from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution, sample_points
from ml.train import CONFIG, relative_l2

SIZES = [(2, 16), (4, 64), (6, 128)]  # (depth, width)
STEPS = 3000


def run(depth: int, width: int, cfg: dict) -> tuple[int, float, float]:
    torch.manual_seed(cfg["seed"])
    model = TemperatureNet(width=width, depth=depth)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    start = time.time()
    for _ in range(STEPS):
        pts = sample_points(cfg["train"]["batch_size"])
        loss = torch.mean((model(pts) - exact_solution(pts, cfg["alpha"])) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    params = sum(p.numel() for p in model.parameters())
    return params, relative_l2(model, cfg["alpha"], "cpu"), time.time() - start


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    print("| Depth | Width | Parameters | Relative L2 error | Time (s) |")
    print("|---|---|---|---|---|")
    for depth, width in SIZES:
        params, err, secs = run(depth, width, cfg)
        print(f"| {depth} | {width} | {params} | {err:.4f} | {secs:.0f} |")


if __name__ == "__main__":
    main()