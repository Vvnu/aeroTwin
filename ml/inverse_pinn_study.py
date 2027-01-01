"""Run V's inverse PINN on the hidden-alpha datasets (Week 3, Day 5).

The finite difference baseline (ml/inverse_fd_study.py) was run on 3 sensor counts x 3 noise levels. This runs the
PINN (ml/inverse.py, V's `train_inverse`) on exactly the same readings, so the two can be compared case by case:
same data files, same spread-out sensor subsets, same start guess 0.02, true alpha used only to score the result.

The settings are small by default (a 32 x 3 network, 2000 steps) so that a case takes about half a minute on a CPU;
V's full setting (64 x 4, 8000 steps, 4096 points) takes about ten minutes per case. Use --width, --depth, --steps
and --points to change them. The settings are written into every result so a table always says what it used.

Run from the repository root:
    python -m ml.inverse_pinn_study --alpha 0.05 --sensors 20 10 5 --noise 0 2 5 --weights 1 10 --out outputs/pinn_a.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from data.make_inverse_data import make_dataset, select_sensors
from ml import collocation
from ml.inverse import CONFIG, train_inverse
from ml.sensors import SensorData

START = 0.02


def run_pinn_case(alpha: float, noise_percent: int, n_sensors: int, weight: float = 1.0, steps: int = 2000,
                  width: int = 32, depth: int = 3, points: int = 1024, start: float = START, seed: int = 0) -> dict:
    """One PINN fit. The true alpha is used only to compute the error after training."""
    arrays = make_dataset(alpha, noise_percent)
    data = select_sensors(SensorData(arrays["xyzt"], arrays["T_measured"], arrays["sensor"]), n_sensors, arrays["sensor_order"])
    xyzt, T = data.to_torch()

    cfg = yaml.safe_load(Path(CONFIG).read_text())
    cfg["model"] = {"width": width, "depth": depth}
    pts = collocation.to_torch(collocation.generate(points, points // 4, points // 4, "sobol", seed))

    t0 = time.perf_counter()
    _, log_alpha, history = train_inverse(cfg, pts, xyzt, T, alpha0=start, steps=steps, seed=seed,
                                          weights={"data": weight}, record_every=max(steps // 40, 1), verbose=False)
    seconds = time.perf_counter() - t0
    est = float(log_alpha.detach().exp())
    return {
        "alpha_true": alpha, "noise_percent": noise_percent, "sensors": n_sensors, "data_weight": weight,
        "alpha": est, "error_percent": 100.0 * (est / alpha - 1.0), "seconds": seconds, "steps": steps,
        "width": width, "depth": depth, "points": points, "start": start, "seed": seed, "readings": len(data),
        "history": [(h["step"], h["alpha"]) for h in history],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--sensors", type=int, nargs="+", default=[20, 10, 5])
    p.add_argument("--noise", type=int, nargs="+", default=[0, 2, 5])
    p.add_argument("--weights", type=float, nargs="+", default=[1.0])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--points", type=int, default=1024)
    p.add_argument("--out", default="outputs/inverse_pinn.json")
    a = p.parse_args(argv)

    rows = []
    print(f"{'sensors':>7} {'noise':>6} {'weight':>6} {'alpha':>8} {'error':>8} {'seconds':>8}")
    for s in a.sensors:
        for n in a.noise:
            for w in a.weights:
                r = run_pinn_case(a.alpha, n, s, w, a.steps, a.width, a.depth, a.points)
                rows.append(r)
                print(f"{s:7d} {n:5d}% {w:6g} {r['alpha']:8.4f} {r['error_percent']:+7.1f}% {r['seconds']:8.1f}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows))
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
