"""Week 3 study: how well does the inverse solver recover alpha with fewer or noisier sensors?

Every run uses the real sensor file. The 4 held-out sensors (same split as ml.inverse) are only used for
scoring. The training sensors are thinned out or given extra noise, then alpha is recovered from a
start guess. The true alpha is used only to score.

Settings tested (each repeated for every seed):
    sensors  : 16 (all training sensors), 8, 4, 2     extra noise 0
    noise    : extra Gaussian noise 0.05 and 0.10 on top of the file's own noise (all 16 sensors)
    start    : start guess 0.2 instead of 0.02         (all 16 sensors, no extra noise)

Run from the repo root (one run at a time, 2 CPU cores are easily overloaded):
    python -m ml.sensor_study                       # 3 seeds, 4000 steps each (about 7 settings x 3 runs)
    python -m ml.sensor_study --seeds 1 --steps 2000   # quick look
Writes outputs/sensor_study.json and outputs/sensor_study.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ml import collocation
from ml.inverse import CONFIG, evaluate, train_inverse
from ml.sensors import load_sensors, split_by_sensor, true_alpha

# (label, number of training sensors kept, extra noise std, start alpha)
SETTINGS = [
    ("16 sensors (baseline)", 16, 0.0, 0.02),
    ("8 sensors", 8, 0.0, 0.02),
    ("4 sensors", 4, 0.0, 0.02),
    ("2 sensors", 2, 0.0, 0.02),
    ("16 sensors, +0.05 noise", 16, 0.05, 0.02),
    ("16 sensors, +0.10 noise", 16, 0.10, 0.02),
    ("16 sensors, start 0.2", 16, 0.0, 0.2),
]


def thin(train, keep: int, seed: int):
    """Keep `keep` randomly chosen sensors (whole sensors, never single rows)."""
    ids = np.unique(train.sensor)
    if keep >= len(ids):
        return train
    chosen = np.random.default_rng(seed).permutation(ids)[:keep]
    return train.subset(np.isin(train.sensor, chosen))


def run_one(cfg, train, val, keep, noise, alpha0, steps, seed, n_interior):
    sub = thin(train, keep, seed)
    xyzt, T = sub.to_torch()
    if noise > 0:
        g = torch.Generator().manual_seed(1000 + seed)
        T = T + noise * torch.randn(T.shape, generator=g)
    pts = collocation.to_torch(collocation.generate(n_interior, 512, 512, "sobol", seed))
    model, log_alpha, _ = train_inverse(cfg, pts, xyzt, T, alpha0, steps, seed, verbose=False)
    est = float(log_alpha.detach().exp())
    res = evaluate(model, est, true_alpha(), val)
    res["n_readings"] = len(sub)
    return res


def table(rows: list[dict]) -> str:
    head = ("| Setting | Runs | alpha (mean) | alpha error % (mean, worst) | Field L2 (mean) | "
            "Held-out RMSE (mean) |\n|---|---|---|---|---|---|\n")
    lines = []
    for r in rows:
        e = [100 * x["alpha_rel_error"] for x in r["runs"]]
        a = [x["alpha_final"] for x in r["runs"]]
        f = [x["field_rel_l2"] for x in r["runs"]]
        h = [x["heldout_sensor_rmse"] for x in r["runs"]]
        lines.append(f"| {r['label']} | {len(e)} | {np.mean(a):.4f} | {np.mean(e):.1f}, {max(e):.1f} | "
                     f"{np.mean(f):.3f} | {np.mean(h):.4f} |")
    return head + "\n".join(lines) + "\n"


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--n-interior", type=int, default=2048)
    p.add_argument("--only", type=int, nargs="*", help="run only these setting numbers (0 = first)")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()

    train, val = split_by_sensor(load_sensors(), n_val=4, seed=0)
    chosen = a.only if a.only else range(len(SETTINGS))
    rows = []
    for i in chosen:
        label, keep, noise, alpha0 = SETTINGS[i]
        runs = []
        for seed in range(a.seeds):
            r = run_one(cfg, train, val, keep, noise, alpha0, a.steps, seed, a.n_interior)
            print(f"{label:28s} seed {seed}: alpha {r['alpha_final']:.4f}  error {100 * r['alpha_rel_error']:.1f}%  "
                  f"field {r['field_rel_l2']:.3f}  held-out {r['heldout_sensor_rmse']:.4f}", flush=True)
            runs.append(r)
        rows.append({"label": label, "keep": keep, "noise": noise, "alpha0": alpha0, "runs": runs})

    md = table(rows)
    print("\n" + md)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "sensor_study.json").write_text(json.dumps({"steps": a.steps, "seeds": a.seeds, "rows": rows}, indent=1))
    (a.out / "sensor_study.md").write_text(md)
    print(f"saved {a.out / 'sensor_study.md'}")


if __name__ == "__main__":
    main()