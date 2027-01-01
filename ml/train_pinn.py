"""Train the PINN with our own physics loss (ml/physics/loss.py). No exact-solution labels are used.

Run from the repo root:
    python -m ml.train_pinn                       # 3000 Adam steps, generates points on the fly
    python -m ml.train_pinn --points outputs/collocation.npz   # use a saved file (ml.collocation)
    python -m ml.train_pinn --steps 40 --n-interior 256        # quick smoke run

The exact solution is used only AFTER training, to audit the error on fresh points.
Writes outputs/<name>.pt (weights, default pinn) and outputs/<name>_losses.csv (every loss term per step).
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from ml import collocation
from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution
from ml.physics.loss import pde_residual, total_loss
from ml.sensors import load_sensors

CONFIG = Path(__file__).with_name("config.yaml")


def parse_box(text: str) -> tuple[float, ...]:
    """'x0,x1,y0,y1,z0,z1' -> six floats."""
    box = tuple(float(v) for v in text.split(","))
    if len(box) != 6 or any(box[i] >= box[i + 1] for i in (0, 2, 4)):
        raise ValueError("box must be x0,x1,y0,y1,z0,z1 with x0<x1, y0<y1, z0<z1")
    return box


def in_box(xyzt, box) -> "torch.Tensor":
    """True for rows whose (x, y, z) lies inside the box (any time)."""
    x0, x1, y0, y1, z0, z1 = box
    x, y, z = xyzt[:, 0], xyzt[:, 1], xyzt[:, 2]
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)


def audit(model, alpha: float, n: int = 20000, n_res: int = 2000, seed: int = 123) -> tuple[float, float]:
    """Relative L2 error on n fresh random points, and RMS PDE residual on n_res fresh points."""
    g = torch.Generator().manual_seed(seed)
    pts = torch.rand(n, 4, generator=g)
    with torch.no_grad():
        true = exact_solution(pts, alpha)
        err = (torch.linalg.norm(model(pts) - true) / torch.linalg.norm(true)).item()
    res = pde_residual(model, pts[:n_res], alpha).detach()
    return err, res.pow(2).mean().sqrt().item()


def train_pinn(cfg: dict, points: dict, steps: int, weights: dict | None = None, seed: int | None = None,
               verbose: bool = True, sensor: tuple[torch.Tensor, torch.Tensor] | None = None):
    """Full-batch Adam on the physics loss, optionally plus measured sensor temperatures.

    Returns (model, history), history = list of dicts.
    """
    torch.manual_seed(cfg["seed"] if seed is None else seed)
    model = TemperatureNet(**cfg["model"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=cfg["train"]["lr"] * 0.01)
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        total, parts = total_loss(model, points, cfg["alpha"], weights, sensor=sensor)
        total.backward()
        opt.step()
        sched.step()
        history.append({"step": step, "total": float(total.detach()), **parts})
        if verbose and (step % 500 == 0 or step == steps or step == 1):
            sensor_term = f"  sensor {parts['sensor']:.2e}" if "sensor" in parts else ""
            print(f"step {step:5d}  total {history[-1]['total']:.2e}  pde {parts['pde']:.2e}  "
                  f"boundary {parts['boundary']:.2e}  initial {parts['initial']:.2e}{sensor_term}")
    return model, history


def thin_sensors(data, keep: int, seed: int):
    """Keep whole randomly selected sensors (never individual rows)."""
    if keep < 0:
        raise ValueError("--sensors must be zero or positive")
    ids = np.unique(data.sensor)
    if keep > len(ids):
        raise ValueError(f"--sensors cannot exceed the {len(ids)} sensors in {data}")
    if keep == 0:
        mask = np.zeros(len(data), dtype=bool)
        return data.subset(mask)
    if keep >= len(ids):
        return data
    chosen = np.random.default_rng(seed).permutation(ids)[:keep]
    return data.subset(np.isin(data.sensor, chosen))


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=cfg["train"]["steps"])
    p.add_argument("--seed", type=int, default=cfg["seed"])
    p.add_argument("--points", type=Path, default=None, help="saved collocation .npz (default: generate)")
    p.add_argument("--n-interior", type=int, default=4096)
    p.add_argument("--n-boundary", type=int, default=1024)
    p.add_argument("--n-initial", type=int, default=1024)
    p.add_argument("--w-pde", type=float, default=1.0)
    p.add_argument("--w-boundary", type=float, default=1.0)
    p.add_argument("--w-initial", type=float, default=1.0)
    p.add_argument("--sensors", type=int, default=None, help="number of whole sensors to use (0 = physics-only)")
    p.add_argument("--w-sensor", type=float, default=1.0, help="weight of the measured-temperature loss")
    p.add_argument("--hole", type=parse_box, default=None, metavar="x0,x1,y0,y1,z0,z1",
                   help="remove all interior training points inside this box (for ml.audit)")
    p.add_argument("--name", default="pinn", help="output file stem (default pinn -> outputs/pinn.pt)")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    args = p.parse_args()

    if args.points:
        raw = collocation.load(args.points)
        print(f"loaded {args.points} ({raw['method']}, seed {raw['seed']})")
    else:
        raw = collocation.generate(args.n_interior, args.n_boundary, args.n_initial, "sobol", args.seed)
    points = collocation.to_torch(raw)
    if args.hole:
        keep = ~in_box(points["interior"], args.hole)
        print(f"hole {args.hole}: removed {int((~keep).sum())} interior points")
        points["interior"] = points["interior"][keep]
    print(f"seed = {args.seed}; points: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in points.items()))

    sensor = None
    weights = {"pde": args.w_pde, "boundary": args.w_boundary, "initial": args.w_initial}
    if args.sensors is not None:
        if args.sensors == 0:
            print("sensors = 0; sensor readings = 0 (physics-only)")
        else:
            data = thin_sensors(load_sensors(), args.sensors, args.seed)
            sensor = data.to_torch()
            weights["sensor"] = args.w_sensor
            print(f"sensors = {args.sensors}; sensor readings = {len(data)}")

    t0 = time.time()
    model, history = train_pinn(cfg, points, args.steps, weights, args.seed, sensor=sensor)
    secs = time.time() - t0

    err, rms = audit(model, cfg["alpha"])
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out / f"{args.name}.pt")
    with open(args.out / f"{args.name}_losses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    print(f"\ntraining time: {secs:.0f} s")
    print(f"Relative L2 error on 20000 fresh points: {err:.4f}")
    print(f"RMS heat equation residual on 2000 fresh points: {rms:.4f}")
    print("Targets: error < 0.05, residual < 0.02.  DeepXDE run (seed 42): 0.0327 / 0.0124")


if __name__ == "__main__":
    main()