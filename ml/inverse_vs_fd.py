"""Table and figures for the PINN against FD comparison of alpha (Week 3, Day 5).

Reads the saved results of
    ml/inverse_fd_study.py      (finite difference fit, outputs/inverse_fd_main_<alpha>_start0.02.json)
    ml/inverse_pinn_study.py    (the PINN on the same readings, outputs/inverse_pinn_*.json)
and writes
    one markdown table printed to the screen,
    docs/inverse_vs_fd_errors.png   error of each method for every sensor count and noise level,
    docs/inverse_vs_fd_time.png     the estimate of alpha against run time, for one case.

Run from the repository root:
    python -m ml.inverse_vs_fd --fd outputs/inverse_fd_main_0.05_start0.02.json \\
        --pinn outputs/inverse_pinn_a0.05_w1.json outputs/inverse_pinn_a0.05_w10.json outputs/inverse_pinn_big_*.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SENSORS = (20, 10, 5)
NOISES = (0, 2, 5)
CASES = [(s, n) for s in SENSORS for n in NOISES]
FD_COLOR, SMALL1_COLOR, SMALL10_COLOR, BIG_COLOR = "#1f77b4", "#ff7f0e", "#2ca02c", "#222222"


def load_rows(paths) -> list[dict]:
    rows = []
    for p in paths:
        rows += json.loads(Path(p).read_text())
    return rows


def is_big(r: dict) -> bool:
    """The larger PINN setting (64 x 4 network) as opposed to the default small one (32 x 3)."""
    return r["width"] >= 64


def pick(rows: list[dict], sensors: int, noise: int, **match) -> dict | None:
    for r in rows:
        if r["sensors"] == sensors and r["noise_percent"] == noise and all(r.get(k) == v for k, v in match.items()):
            return r
    return None


def cell(r: dict | None) -> str:
    return "-" if r is None else f"{r['alpha']:.4f} ({r['error_percent']:+.1f}%, {r['seconds']:.0f} s)"


def comparison_table(fd: list[dict], pinn: list[dict]) -> str:
    """One table: the estimate of alpha, its error and the run time of each method for every case."""
    small = [r for r in pinn if not is_big(r)]
    big = [r for r in pinn if is_big(r)]
    head = ["Sensors", "Noise", "FD fit", "PINN small, data weight 1", "PINN small, data weight 10",
            "PINN large, data weight 1", "PINN large, data weight 10"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s, n in CASES:
        lines.append(f"| {s} | {n}% | {cell(pick(fd, s, n))} | {cell(pick(small, s, n, data_weight=1.0))} | "
                     f"{cell(pick(small, s, n, data_weight=10.0))} | {cell(pick(big, s, n, data_weight=1.0))} | "
                     f"{cell(pick(big, s, n, data_weight=10.0))} |")
    return "\n".join(lines)


def plot_errors(fd, pinn, path: Path, alpha: float) -> Path:
    small = [r for r in pinn if not is_big(r)]
    big = [r for r in pinn if is_big(r)]
    x = np.arange(len(CASES))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.6), constrained_layout=True)

    def vals(rows, **m):
        return [pick(rows, s, n, **m)["error_percent"] if pick(rows, s, n, **m) else np.nan for s, n in CASES]

    ax.bar(x - w, vals(fd), w, label="FD fit", color=FD_COLOR)
    ax.bar(x, vals(small, data_weight=1.0), w, label="PINN small (32x3, 2500 steps), data weight 1", color=SMALL1_COLOR)
    ax.bar(x + w, vals(small, data_weight=10.0), w, label="PINN small, data weight 10", color=SMALL10_COLOR)
    first = True
    for wt, mk in ((1.0, "D"), (10.0, "s")):
        v = vals(big, data_weight=wt)
        if not np.all(np.isnan(v)):
            ax.scatter(x, v, marker=mk, s=60, color=BIG_COLOR, zorder=5, facecolor="white" if wt == 10 else BIG_COLOR,
                       label=f"PINN large (64x4, 4000 steps), data weight {wt:g}")
            first = False
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, [f"{s} sensors\n{n}% noise" for s, n in CASES], fontsize=8)
    ax.set_ylabel("error in alpha (%)  (estimate / true - 1)")
    ax.set_title(f"Recovering alpha = {alpha}: error by sensor count and noise level")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_time(fd_trace: dict, pinn_runs: list[dict], path: Path, alpha: float, title_case: str) -> Path:
    """Estimate of alpha against run time. fd_trace = {'history': [(solve no., alpha)], 'seconds': total}."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
    h = fd_trace["history"]
    t_fd = [i * fd_trace["seconds"] / len(h) for i, _ in h]
    ax.plot(t_fd, [a for _, a in h], "o-", color=FD_COLOR, label=f"FD fit ({len(h)} solver runs, {fd_trace['seconds']:.0f} s)")
    for r, color, name in pinn_runs:
        steps = r["history"]
        t = [s / r["steps"] * r["seconds"] for s, _ in steps]
        ax.plot(t, [a for _, a in steps], "-", color=color, label=f"{name} ({r['seconds']:.0f} s)")
    ax.axhline(alpha, color="k", ls="--", lw=1, label=f"true alpha = {alpha}")
    ax.set_xscale("log")
    ax.set_xlim(left=0.3)          # the first few training steps take milliseconds and would waste the axis
    ax.set_xlabel("run time (seconds, log scale)")
    ax.set_ylabel("estimate of alpha")
    ax.set_title(f"Estimate of alpha against run time ({title_case})")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--fd", required=True, help="outputs/inverse_fd_main_<alpha>_start0.02.json")
    p.add_argument("--pinn", nargs="+", required=True, help="outputs/inverse_pinn_*.json files")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--out-dir", default="docs")
    p.add_argument("--trace-case", type=int, nargs=2, default=[20, 2], metavar=("SENSORS", "NOISE"),
                   help="case for the run-time figure")
    a = p.parse_args(argv)

    fd, pinn = load_rows([a.fd]), load_rows(a.pinn)
    print(comparison_table(fd, pinn))
    out = Path(a.out_dir)
    print("\n", plot_errors(fd, pinn, out / "inverse_vs_fd_errors.png", a.alpha))

    from ml.inverse_fd import fit_alpha
    from ml.inverse_fd_study import case_data

    s, n = a.trace_case
    r = fit_alpha(case_data(a.alpha, n, s), 0.02)
    row = pick(fd, s, n)           # use the table's run time so the figure and the table agree
    trace = {"history": r.history, "seconds": row["seconds"] if row else r.seconds}
    runs = []
    for rr in pinn:
        if rr["sensors"] == s and rr["noise_percent"] == n and rr["data_weight"] == 1.0:
            runs.append((rr, BIG_COLOR if is_big(rr) else SMALL1_COLOR, "PINN large" if is_big(rr) else "PINN small"))
    print(plot_time(trace, runs, out / "inverse_vs_fd_time.png", a.alpha, f"{s} sensors, {n}% noise"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
