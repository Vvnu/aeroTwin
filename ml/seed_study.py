"""Train the PINN with several seeds and report mean and spread (Week 2, Day 5).

One seed can be lucky. This trains the same setup with different seeds (different network start
AND different training points) and audits each model on the same fresh points.

Run from the repo root (about 2-4 minutes per seed on a CPU):
    python -m ml.seed_study                      # seeds 42 1 2, 3000 steps
    python -m ml.seed_study --seeds 42 7 --steps 6000

Writes outputs/seed_study.json and outputs/pinn_seed<N>.pt for every seed, and prints a markdown
table ready to paste into docs/pinn_results.md.
"""
import argparse
import json
import statistics as st
from pathlib import Path

import torch
import yaml

from ml import collocation
from ml.audit import LIMITS, audit_model
from ml.train_pinn import CONFIG, train_pinn

COLUMNS = [("error_l2", "L2 error"), ("residual_rms", "Residual RMS"),
           ("boundary_max_abs", "Faces max |T|"), ("initial_rms", "Start-shape RMS"),
           ("T_min", "T min")]


def run(seeds, steps, n_interior, n_boundary, n_initial, out: Path, cfg: dict) -> list[dict]:
    rows = []
    for seed in seeds:
        print(f"\n=== seed {seed} ===")
        pts = collocation.to_torch(collocation.generate(n_interior, n_boundary, n_initial, "sobol", seed))
        model, _ = train_pinn(cfg, pts, steps, seed=seed, verbose=False)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / f"pinn_seed{seed}.pt")
        res = audit_model(model.eval(), cfg["alpha"])
        rows.append({"seed": seed, **res})
        print(f"  error {res['error_l2']:.4f}  residual {res['residual_rms']:.4f}  "
              f"faces {res['boundary_max_abs']:.4f}  T min {res['T_min']:.3f}")
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    for key, _ in COLUMNS:
        vals = [r[key] for r in rows]
        out[key] = {"mean": st.mean(vals), "std": st.stdev(vals) if len(vals) > 1 else 0.0,
                    "min": min(vals), "max": max(vals)}
    return out


def markdown(rows: list[dict], summ: dict) -> str:
    head = "| Seed | " + " | ".join(name for _, name in COLUMNS) + " |"
    lines = [head, "|" + "---|" * (len(COLUMNS) + 1)]
    for r in rows:
        lines.append(f"| {r['seed']} | " + " | ".join(f"{r[k]:.4f}" for k, _ in COLUMNS) + " |")
    lines.append("| **mean** | " + " | ".join(f"**{summ[k]['mean']:.4f}**" for k, _ in COLUMNS) + " |")
    lines.append("| std | " + " | ".join(f"{summ[k]['std']:.4f}" for k, _ in COLUMNS) + " |")
    ok = summ["error_l2"]["mean"] < LIMITS["error"] and summ["residual_rms"]["mean"] < LIMITS["residual"]
    lines.append(f"\nWeek 2 target (mean error < {LIMITS['error']}, mean residual < {LIMITS['residual']}): "
                 f"{'MET' if ok else 'NOT MET'}")
    return "\n".join(lines)


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    p.add_argument("--steps", type=int, default=cfg["train"]["steps"])
    p.add_argument("--n-interior", type=int, default=4096)
    p.add_argument("--n-boundary", type=int, default=1024)
    p.add_argument("--n-initial", type=int, default=1024)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()

    rows = run(a.seeds, a.steps, a.n_interior, a.n_boundary, a.n_initial, a.out, cfg)
    summ = summarise(rows)
    (a.out / "seed_study.json").write_text(json.dumps({"steps": a.steps, "rows": rows, "summary": summ}, indent=2))
    print("\n" + markdown(rows, summ))


if __name__ == "__main__":
    main()