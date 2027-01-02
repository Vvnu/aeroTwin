"""Finite difference fit on V's sensor-count and noise cases (Week 3, Day 6).

V's study (ml/sensor_study.py, docs/inverse_results.md) uses the real sensor file with 16, 8, 4 and 2 training sensors, extra noise of
0.05 and 0.10, and a start of 0.2. This runs the finite difference fit (ml/inverse_fd.py) on exactly those readings: the same
held-out split, the same thinned sensors (V's `thin`), and the same extra noise (V's generator). The PINN study could run only one seed
(about 70 minutes for three); the FD fit takes a few seconds per case, so three seeds are run here.

The real file is the Week 2 file with a per-sensor bias and drift, so a fit that models neither is expected to be a few percent low
(`docs/inverse_fd_baseline.md`). This shows how much of the PINN's low estimate is explained by the data and how much is the PINN.

Run from the repository root:
    python -m ml.inverse_fd_real --seeds 3
Writes outputs/inverse_fd_real.json and prints a markdown table in the layout of docs/inverse_results.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from ml.inverse_fd import DEFAULT_GRID, fit_alpha, simulate
from ml.sensor_study import SETTINGS, thin
from ml.sensors import SensorData, load_sensors, split_by_sensor, true_alpha


def case_arrays(keep: int, noise: float, seed: int) -> tuple[SensorData, SensorData]:
    """(training readings, held-out readings) for one of V's settings and seed."""
    train, val = split_by_sensor(load_sensors(), n_val=4, seed=0)
    sub = thin(train, keep, seed)
    T = sub.T.copy()
    if noise > 0:                                    # the same extra noise V adds
        g = torch.Generator().manual_seed(1000 + seed)
        T = T + noise * torch.randn(T.shape, generator=g).numpy()
    return SensorData(sub.xyzt, T, sub.sensor), val


def run_setting(index: int, seed: int, grid: int = DEFAULT_GRID) -> dict:
    """One fit for SETTINGS[index]. The true alpha is used only to score the result."""
    label, keep, noise, start = SETTINGS[index]
    data, val = case_arrays(keep, noise, seed)
    r = fit_alpha(data, start, n=grid)
    held = simulate(r.alpha, val.xyzt, n=grid) - val.T[:, 0]
    truth = true_alpha()
    return {"setting": label, "index": index, "seed": seed, "sensors": data.n_sensors, "readings": len(data),
            "extra_noise": noise, "start": start, "alpha": r.alpha, "alpha_std": r.alpha_std,
            "error_percent": 100.0 * (r.alpha / truth - 1.0), "heldout_rmse": float(np.sqrt(np.mean(held**2))),
            "seconds": r.seconds, "solves": r.n_solves, "success": r.success, "hit_bound": r.hit_bound}


def table(rows: list[dict]) -> str:
    lines = ["| Setting | Runs | alpha (mean) | alpha error % (mean, worst) | Held-out RMSE (mean) | Run time (s, mean) |",
             "|---|---|---|---|---|---|"]
    for i in sorted({r["index"] for r in rows}):
        g = [r for r in rows if r["index"] == i]
        err = [r["error_percent"] for r in g]
        worst = max(err, key=abs)
        lines.append(f"| {g[0]['setting']} | {len(g)} | {np.mean([r['alpha'] for r in g]):.4f} | {np.mean(err):+.1f}, {worst:+.1f} | "
                     f"{np.mean([r['heldout_rmse'] for r in g]):.4f} | {np.mean([r['seconds'] for r in g]):.1f} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--grid", type=int, default=DEFAULT_GRID)
    p.add_argument("--out", default="outputs/inverse_fd_real.json")
    a = p.parse_args(argv)
    rows = [run_setting(i, s, a.grid) for i in range(len(SETTINGS)) for s in range(a.seeds)]
    print(f"FD fit on V's cases, {a.seeds} seed(s), grid {a.grid}^3, true alpha {true_alpha()}\n")
    print(table(rows))
    out = Path(a.out)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
