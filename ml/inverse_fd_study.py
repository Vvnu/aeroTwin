"""Noise and sensor-count study for the finite difference baseline (Week 3, Day 3).

V's study asks: how well does the PINN recover alpha with 20, 10 and 5 sensors and with 0, 2 and 5 percent
noise? This file runs the classical finite difference fit (ml/inverse_fd.py) on exactly those cases, so the
two methods can be put side by side.

Cases: hidden alpha in {0.03, 0.05, 0.08}, noise in {0, 2, 5} percent, sensors in {20, 10, 5}, all taken
from data/make_inverse_data.py (the same files as data/inverse_*.npz). The 10 and 5 sensor cases keep the
first sensors of the spread-out order, so they cover the cube.

Two modes:
    main    one fit per case, on the committed data files. Reports alpha, error, run time.
    spread  the same case repeated with many different noise draws, to show how much the answer
            varies from one draw to the next. One noise draw can be lucky or unlucky.

Run from the repository root:
    python -m ml.inverse_fd_study main --alphas 0.05
    python -m ml.inverse_fd_study spread --alpha 0.05 --repeats 20 --grid 11
Both print a markdown table and write outputs/inverse_fd_<mode>_<alpha>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from data.make_inverse_data import ALPHAS, BASE_SEED, NOISE_PERCENTS, make_dataset, select_sensors
from ml.inverse_fd import DEFAULT_GRID, fit_alpha
from ml.sensors import SensorData

SENSOR_COUNTS = (20, 10, 5)
START = 0.02          # the same start guess V uses
FAILURE = 0.10        # an answer more than 10% from the truth counts as a failure


def case_data(alpha: float, noise_percent: int, n_sensors: int, seed: int = BASE_SEED) -> SensorData:
    """The readings of one case: the first n_sensors sensors of the spread-out order."""
    a = make_dataset(alpha, noise_percent, seed)
    data = SensorData(a["xyzt"], a["T_measured"], a["sensor"])
    return select_sensors(data, n_sensors, a["sensor_order"])


def run_case(alpha: float, noise_percent: int, n_sensors: int, start: float = START,
             grid: int = DEFAULT_GRID, seed: int = BASE_SEED) -> dict:
    """One fit. The true alpha is used only to compute the error afterwards."""
    r = fit_alpha(case_data(alpha, noise_percent, n_sensors, seed), start, n=grid)
    return {
        "alpha_true": alpha, "noise_percent": noise_percent, "sensors": n_sensors, "start": start, "grid": grid,
        "seed": seed, "alpha": r.alpha, "alpha_std": r.alpha_std, "error_percent": 100.0 * (r.alpha / alpha - 1.0),
        "rmse": r.rmse, "solves": r.n_solves, "seconds": r.seconds, "success": r.success, "hit_bound": r.hit_bound,
        "readings": r.n_readings,
    }


def main_study(alphas=ALPHAS, noises=NOISE_PERCENTS, sensor_counts=SENSOR_COUNTS, start: float = START,
               grid: int = DEFAULT_GRID) -> list[dict]:
    return [run_case(a, p, s, start, grid) for a in alphas for s in sensor_counts for p in noises]


def spread_study(alpha: float, noises=NOISE_PERCENTS, sensor_counts=SENSOR_COUNTS, repeats: int = 20,
                 start: float = START, grid: int = 11) -> list[dict]:
    """Each case repeated with `repeats` different noise draws (seeds BASE_SEED, BASE_SEED + 1, ...)."""
    rows = []
    for s in sensor_counts:
        for p in noises:
            fits = [run_case(alpha, p, s, start, grid, seed=BASE_SEED + k) for k in range(repeats)]
            est = np.array([f["alpha"] for f in fits])
            err = 100.0 * (est / alpha - 1.0)
            rows.append({
                "alpha_true": alpha, "noise_percent": p, "sensors": s, "repeats": repeats, "grid": grid,
                "mean_alpha": float(est.mean()), "std_alpha": float(est.std(ddof=1)) if repeats > 1 else float("nan"),
                "mean_error_percent": float(err.mean()), "rms_error_percent": float(np.sqrt((err**2).mean())),
                "worst_error_percent": float(err[np.argmax(np.abs(err))]),
                "failures": int((np.abs(err) > 100 * FAILURE).sum()),
                "mean_seconds": float(np.mean([f["seconds"] for f in fits])),
                "not_converged": int(sum(not f["success"] for f in fits)),
            })
    return rows


# ---------------------------------------------------------------------- markdown tables
def main_table(rows: list[dict]) -> str:
    lines = ["| Sensors | Noise | alpha | +/- | Error | Run time (s) | FD solver runs |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['sensors']} | {r['noise_percent']}% | {r['alpha']:.4f} | {r['alpha_std']:.4f} | "
                     f"{r['error_percent']:+.1f}% | {r['seconds']:.1f} | {r['solves']} |")
    return "\n".join(lines)


def spread_table(rows: list[dict]) -> str:
    lines = ["| Sensors | Noise | Mean alpha | Std of alpha | Mean error | RMS error | Worst error | "
             f"Failures (>{int(FAILURE * 100)}%) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['sensors']} | {r['noise_percent']}% | {r['mean_alpha']:.4f} | {r['std_alpha']:.4f} | "
                     f"{r['mean_error_percent']:+.1f}% | {r['rms_error_percent']:.1f}% | "
                     f"{r['worst_error_percent']:+.1f}% | {r['failures']} of {r['repeats']} |")
    return "\n".join(lines)


def _save(rows: list[dict], name: str) -> Path:
    path = Path("outputs") / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows, indent=2))
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("main", help="one fit per case on the committed data")
    m.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    m.add_argument("--start", type=float, default=START)
    m.add_argument("--grid", type=int, default=DEFAULT_GRID)
    s = sub.add_parser("spread", help="repeat each case with many noise draws")
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--repeats", type=int, default=20)
    s.add_argument("--start", type=float, default=START)
    s.add_argument("--grid", type=int, default=11)
    a = p.parse_args(argv)

    if a.mode == "main":
        rows = main_study(a.alphas, start=a.start, grid=a.grid)
        for alpha in a.alphas:
            print(f"\nhidden alpha = {alpha}   (start {a.start}, grid {a.grid}^3)\n")
            print(main_table([r for r in rows if r["alpha_true"] == alpha]))
            _save([r for r in rows if r["alpha_true"] == alpha], f"inverse_fd_main_{alpha:.2f}_start{a.start}.json")
    else:
        rows = spread_study(a.alpha, repeats=a.repeats, start=a.start, grid=a.grid)
        print(f"\nhidden alpha = {a.alpha}, {a.repeats} noise draws per case (start {a.start}, grid {a.grid}^3)\n")
        print(spread_table(rows))
        _save(rows, f"inverse_fd_spread_{a.alpha:.2f}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
