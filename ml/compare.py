"""Compare a saved model with a finite difference (FD) field.

For 3 horizontal slices (z = const) and 3 times it plots

    error map    : T_model - T_FD          (is the temperature right?)
    residual map : dT/dt - alpha * Laplacian(T_model)   (does the model obey the heat equation?)

and prints the numbers behind the pictures. The FD field is the reference from
data/reference_field.npz (made by data/generate_sensor_data.py), or any other file with the
same keys x, y, z, t, u[t, x, y, z], alpha, for example data/reference_hotwall.npz.

The residual is computed here with its own autograd code, not imported from ml/physics/loss.py,
so it also works as an independent check of that file (tests/test_compare.py compares the two).

Run from the repo root:
    python -m ml.compare --model outputs/pinn.pt
    python -m ml.compare --model outputs/baseline.pt --slices 0.25 0.5 0.75 --times 0.1 0.5 1.0

--model is a state_dict saved from ml.models.network.TemperatureNet; width and depth are read
from the weights, so no extra arguments are needed.
Figures go to docs/ as compare_<model name>_error.png and compare_<model name>_residual.png.

Add --report docs/pinn_vs_fd.md to also write the written report (numbers, figures and a short
reading of where the error sits). --note "text" adds a banner line, for example to say that the
model is a stand-in. Re-run without --note once the real model is available.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from ml.models.network import TemperatureNet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "data" / "reference_field.npz"
DEFAULT_SLICES = (0.25, 0.5, 0.75)
DEFAULT_TIMES = (0.1, 0.5, 1.0)


# ------------------------------------------------------------------ loading
def load_reference(path: str | Path) -> dict:
    """FD field as float64 arrays: x, y, z, t, u (nt, nx, ny, nz) and alpha."""
    with np.load(path) as f:
        ref = {k: np.asarray(f[k], dtype=np.float64) for k in ("x", "y", "z", "t", "u")}
        ref["alpha"] = float(f["alpha"])
    return ref


def infer_architecture(state_dict: dict) -> tuple[int, int]:
    """(width, depth) of a TemperatureNet from its weights."""
    weights = [v for k, v in state_dict.items() if k.endswith("weight")]
    if weights[0].shape[1] != 4 or weights[-1].shape[0] != 1:
        raise ValueError("not a TemperatureNet checkpoint (expected 4 inputs and 1 output)")
    return weights[0].shape[0], len(weights) - 1


def load_model(path: str | Path, dtype: torch.dtype = torch.float32) -> TemperatureNet:
    state = torch.load(path, map_location="cpu", weights_only=True)
    width, depth = infer_architecture(state)
    model = TemperatureNet(width=width, depth=depth)
    model.load_state_dict(state)
    return model.to(dtype).eval()


# ------------------------------------------------------------------ model on a grid
def grid_points(x, y, z, t: float, dtype=torch.float32) -> torch.Tensor:
    """(nx*ny*nz, 4) points (x, y, z, t) for all grid nodes at one time, x slowest."""
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    T = np.full_like(X, t)
    return torch.as_tensor(np.stack([X, Y, Z, T], axis=-1).reshape(-1, 4), dtype=dtype)


def predict(model, pts: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        return model(pts).squeeze(1).double().numpy()


def residual(model, pts: torch.Tensor, alpha: float) -> np.ndarray:
    """dT/dt - alpha * (T_xx + T_yy + T_zz) at each point (autograd, one scalar per point)."""
    p = pts.clone().requires_grad_(True)
    grad = torch.autograd.grad(model(p).sum(), p, create_graph=True)[0]  # columns: T_x T_y T_z T_t
    lap = 0.0
    for k in range(3):
        lap = lap + torch.autograd.grad(grad[:, k].sum(), p, create_graph=True)[0][:, k]
    return (grad[:, 3] - alpha * lap).detach().double().numpy()


def evaluate(model, ref: dict, dtype=torch.float32) -> dict:
    """Error and residual on every node of the FD grid at every saved time.

    Returns arrays of shape (nt, nx, ny, nz): pred, error, residual.
    """
    nt, nx, ny, nz = ref["u"].shape
    pred = np.empty_like(ref["u"])
    res = np.empty_like(ref["u"])
    for i, t in enumerate(ref["t"]):
        pts = grid_points(ref["x"], ref["y"], ref["z"], float(t), dtype)
        pred[i] = predict(model, pts).reshape(nx, ny, nz)
        res[i] = residual(model, pts, ref["alpha"]).reshape(nx, ny, nz)
    return {"pred": pred, "error": pred - ref["u"], "residual": res}


# ------------------------------------------------------------------ numbers
def rel_l2(error: np.ndarray, truth: np.ndarray) -> float:
    return float(np.linalg.norm(error) / np.linalg.norm(truth))


def summarise(out: dict, ref: dict, times=DEFAULT_TIMES) -> dict:
    """Headline numbers: whole field, and at the chosen times."""
    err, res, u = out["error"], out["residual"], ref["u"]
    summary = {
        "relative_l2_error": rel_l2(err, u),
        "mean_abs_error": float(np.abs(err).mean()),
        "max_abs_error": float(np.abs(err).max()),
        "rms_residual": float(np.sqrt((res**2).mean())),
        "max_abs_residual": float(np.abs(res).max()),
        "rms_dTdt": float(np.sqrt((np.gradient(u, ref["t"], axis=0) ** 2).mean())),  # size scale for the residual
        "n_points": int(u.size),
        "by_time": [],
    }
    for t in times:
        i = int(np.argmin(np.abs(ref["t"] - t)))
        summary["by_time"].append({
            "t": float(ref["t"][i]),
            "relative_l2_error": rel_l2(err[i], u[i]),
            "max_abs_error": float(np.abs(err[i]).max()),
            "rms_residual": float(np.sqrt((res[i] ** 2).mean())),
        })
    return summary


def markdown_table(summary: dict) -> str:
    rows = [
        "| Metric | Value |", "|---|---|",
        f"| Relative L2 error (all FD nodes, all times) | {summary['relative_l2_error']:.4f} |",
        f"| Mean absolute error | {summary['mean_abs_error']:.4f} |",
        f"| Max absolute error | {summary['max_abs_error']:.4f} |",
        f"| RMS heat equation residual | {summary['rms_residual']:.4f} |",
        f"| Max absolute residual | {summary['max_abs_residual']:.4f} |",
        f"| Size of dT/dt for scale (RMS, from the FD field) | {summary['rms_dTdt']:.4f} |",
        "", "| Time | Relative L2 error | Max abs error | RMS residual |", "|---|---|---|---|",
    ]
    rows += [f"| {r['t']:.2f} | {r['relative_l2_error']:.4f} | {r['max_abs_error']:.4f} | {r['rms_residual']:.4f} |"
             for r in summary["by_time"]]
    return "\n".join(rows)


# ------------------------------------------------------------------ figures
def _nearest(values: np.ndarray, wanted: float) -> int:
    return int(np.argmin(np.abs(values - wanted)))


def plot_maps(field: np.ndarray, ref: dict, slices, times, title: str, label: str, path: Path,
              diverging: bool) -> Path:
    """Grid of heat maps: one row per time, one column per z slice, shared colour scale."""
    ks = [_nearest(ref["z"], z) for z in slices]
    its = [_nearest(ref["t"], t) for t in times]
    sub = [[field[i][:, :, k] for k in ks] for i in its]
    if diverging:
        vmax = max(np.abs(s).max() for row in sub for s in row) or 1.0
        norm_kw, cmap = dict(vmin=-vmax, vmax=vmax), "RdBu_r"
    else:
        vmax = max(s.max() for row in sub for s in row) or 1.0
        norm_kw, cmap = dict(vmin=0.0, vmax=vmax), "viridis"

    fig, axes = plt.subplots(len(its), len(ks), figsize=(3.2 * len(ks) + 1.0, 3.0 * len(its)),
                             squeeze=False, constrained_layout=True)
    extent = (ref["x"][0], ref["x"][-1], ref["y"][0], ref["y"][-1])
    for r, i in enumerate(its):
        for c, k in enumerate(ks):
            ax = axes[r][c]
            im = ax.imshow(sub[r][c].T, origin="lower", extent=extent, cmap=cmap, aspect="equal", **norm_kw)
            ax.set_title(f"t = {ref['t'][i]:.2f},  z = {ref['z'][k]:.2f}", fontsize=9)
            if c == 0:
                ax.set_ylabel("y")
            if r == len(its) - 1:
                ax.set_xlabel("x")
    fig.colorbar(im, ax=axes, shrink=0.85, label=label)
    fig.suptitle(title, fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_all(out: dict, ref: dict, name: str, out_dir: Path, slices=DEFAULT_SLICES, times=DEFAULT_TIMES):
    err_path = plot_maps(out["error"], ref, slices, times, f"Error map: {name} minus FD field",
                         "T_model - T_FD", out_dir / f"compare_{name}_error.png", diverging=True)
    res_path = plot_maps(np.abs(out["residual"]), ref, slices, times,
                         f"Residual map: |dT/dt - alpha * Laplacian(T)|, {name}",
                         "|residual|", out_dir / f"compare_{name}_residual.png", diverging=False)
    return err_path, res_path


# ------------------------------------------------------------------ where is the error?
SHELL_WIDTH = 0.1  # "near a face" means closer than this to one of the six faces
TARGETS = {"relative_l2_error": 0.05, "rms_residual": 0.02}  # Week 2 targets (docs/week2_plan.md)


def analyse(out: dict, ref: dict) -> dict:
    """Where the error sits: worst point, near-face share, worst time, and interior-only error."""
    err, u = out["error"], ref["u"]
    it, ix, iy, iz = np.unravel_index(np.argmax(np.abs(err)), err.shape)
    X, Y, Z = np.meshgrid(ref["x"], ref["y"], ref["z"], indexing="ij")
    dist = np.minimum.reduce([X, 1 - X, Y, 1 - Y, Z, 1 - Z])
    shell = dist <= SHELL_WIDTH + 1e-9
    sq = err**2
    per_time = [rel_l2(err[i], u[i]) if np.linalg.norm(u[i]) > 0 else float("nan") for i in range(len(ref["t"]))]
    inner = ~shell
    return {
        "worst_point": {"x": float(ref["x"][ix]), "y": float(ref["y"][iy]), "z": float(ref["z"][iz]),
                        "t": float(ref["t"][it]), "error": float(err[it, ix, iy, iz])},
        "shell_share_of_squared_error": float(sq[:, shell].sum() / sq.sum()),
        "shell_share_of_nodes": float(shell.mean()),
        "worst_time": float(ref["t"][int(np.nanargmax(per_time))]),
        "worst_time_rel_l2": float(np.nanmax(per_time)),
        "peak_last_over_first": float(u[-1].max() / u[0].max()) if u[0].max() > 0 else float("nan"),
        "interior_relative_l2_error": rel_l2(err[:, inner], u[:, inner]),
        "interior_rms_residual": float(np.sqrt((out["residual"][:, inner] ** 2).mean())),
    }


def build_report(summary: dict, where: dict, name: str, model_path: str, ref_path: str, alpha: float,
                 times, slices, note: str | None = None, fig_dir: str = ".", audit: tuple | None = None) -> str:
    """Markdown report written from the numbers, so the text cannot drift from the results."""
    ok = lambda v, key: "met" if v < TARGETS[key] else "NOT met"
    prefix = "" if fig_dir in (".", "") else f"{fig_dir}/"
    l2, rms = summary["relative_l2_error"], summary["rms_residual"]
    w = where["worst_point"]
    lines = ["# PINN against the finite difference field", ""]
    if note:
        lines += [f"> **Note:** {note}", ""]
    lines += [
        f"Model: `{model_path}`. Reference: `{ref_path}` (finite difference solution, alpha = {alpha}). "
        "Produced by `ml/compare.py`; every number below comes from that script.", "",
        "## Result", "", markdown_table(summary), "",
        "Week 2 targets (from `docs/week2_plan.md`): relative L2 error below 5% and RMS residual below 0.02.",
        f"- Relative L2 error {l2:.4f} on the FD nodes: target {ok(l2, 'relative_l2_error')}.",
        f"- RMS residual {rms:.4f} on the FD nodes: target {ok(rms, 'rms_residual')}.",
    ]
    if audit is not None:
        l2a, resa = audit
        verdict = lambda v, key: "meets" if v < TARGETS[key] else "misses"
        lines += [f"- Same model on 20,000 random fresh points (the audit in `ml/train_pinn.py`): relative L2 error "
                  f"{l2a:.4f} ({verdict(l2a, 'relative_l2_error')} the target), RMS residual {resa:.4f} "
                  f"({verdict(resa, 'rms_residual')} the target). The Week 2 targets were written for that point set."]
    lines += [
        "- This is **one run of one seed**. The targets are defined as a mean over 3 seeds, so this does not "
        "settle them (see `docs/week2_plan.md`).", "",
        "The error here is measured on every node of the FD grid, including the cold faces where the true "
        "temperature is 0, so it is stricter than the 20,000 random points used in `ml/train_pinn.py`, "
        "`docs/pinn_deepxde.md` and `ml/evaluate.py`. Compare models with each other using one script, "
        "not these numbers with those.", "",
        "## Figures", "",
        f"![Error maps]({prefix}compare_{name}_error.png)", "",
        f"*Error = model minus FD field, for z = {', '.join(f'{z:g}' for z in slices)} (columns) and "
        f"t = {', '.join(f'{t:g}' for t in times)} (rows). Red means the model is too hot, blue too cold. "
        "One colour scale is shared by all nine panels.*", "",
        f"![Residual maps]({prefix}compare_{name}_residual.png)", "",
        "*Residual = |dT/dt - alpha * Laplacian(T)| of the model, same slices and times. "
        "Zero means the model obeys the heat equation at that point, whether or not its temperature is right.*", "",
        "## Where the error is", "",
        f"- Largest single error: {w['error']:+.4f} at x = {w['x']:.2f}, y = {w['y']:.2f}, z = {w['z']:.2f}, "
        f"t = {w['t']:.2f}.",
        f"- The outer shell (closer than {SHELL_WIDTH:g} to a face) holds {where['shell_share_of_nodes']:.0%} of the nodes "
        f"and {where['shell_share_of_squared_error']:.0%} of the squared error.",
        f"- Away from the faces the relative L2 error is {where['interior_relative_l2_error']:.4f} and the RMS "
        f"residual {where['interior_rms_residual']:.4f}.",
        f"- The relative error is largest at t = {where['worst_time']:.2f} ({where['worst_time_rel_l2']:.4f}).",
    ]
    by_t = summary["by_time"]
    if where["shell_share_of_squared_error"] > 0.7:
        lines.append("- Most of the error sits next to the faces. The faces are enforced only through the boundary "
                     "loss (a soft penalty). V's seed study (`docs/pinn_results.md`) found that training twice as "
                     "long brought the face error under its limit while a larger boundary weight did not help, "
                     "so under-training is the likely cause.")
    if (len(by_t) > 1 and by_t[-1]["relative_l2_error"] > by_t[0]["relative_l2_error"]
            and by_t[-1]["max_abs_error"] < by_t[0]["max_abs_error"] and where["peak_last_over_first"] < 1):
        lines.append(f"- The relative error grows with time while the largest absolute error shrinks. The temperature "
                     f"decays (its peak at the last time is {where['peak_last_over_first']:.0%} of the peak at the start), "
                     "so the same absolute error is a bigger fraction of a smaller signal.")
    lines += [""]
    lines += [
        "## What this does and does not show", "",
        "- A small error means the temperatures match the FD field. A small residual means the model obeys the "
        "heat equation. They can disagree, so both are reported. A model can have a small residual and a wrong "
        "answer if the boundary or initial conditions are poorly enforced, and the reverse is also possible.",
        "- The FD field is a reference, not the exact truth. On this grid it differs from the exact solution by "
        "about 1e-3 at most (`data/sensor_metadata.json`), far below the errors above.",
        "- The model is for a unit cube, not the turbine blade, so the heatmap on the blade is a stand-in "
        "for a real blade result.", "",
        "## Reproduce", "",
        "```", f"python -m ml.compare --model {model_path} --report docs/pinn_vs_fd.md", "```", "",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ command line
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="state_dict of a TemperatureNet, e.g. outputs/pinn.pt")
    p.add_argument("--reference", default=str(DEFAULT_REFERENCE), help="FD field .npz")
    p.add_argument("--slices", type=float, nargs=3, default=DEFAULT_SLICES, help="three z values")
    p.add_argument("--times", type=float, nargs=3, default=DEFAULT_TIMES, help="three times")
    p.add_argument("--out-dir", default=str(ROOT / "docs"))
    p.add_argument("--name", default=None, help="label used in titles and file names (default: model file name)")
    p.add_argument("--report", default=None, help="also write the markdown report to this path")
    p.add_argument("--note", default=None, help="banner line for the report, e.g. to flag a stand-in model")
    a = p.parse_args()

    name = a.name or Path(a.model).stem
    ref = load_reference(a.reference)
    model = load_model(a.model)
    out = evaluate(model, ref)
    summary = summarise(out, ref, a.times)
    err_path, res_path = plot_all(out, ref, name, Path(a.out_dir), a.slices, a.times)

    print(f"model: {a.model}   reference: {Path(a.reference).name}   alpha = {ref['alpha']}\n")
    print(markdown_table(summary))
    print(f"\nfigures: {err_path}\n         {res_path}")
    metrics = Path("outputs") / f"compare_{name}.json"
    metrics.parent.mkdir(exist_ok=True)
    metrics.write_text(json.dumps(summary, indent=2))
    print(f"numbers: {metrics}")

    if a.report:
        where = analyse(out, ref)
        audit = None
        if Path(a.reference).name == "reference_field.npz":   # the audit uses the exact sin-sin-sin solution
            try:
                from ml.train_pinn import audit as pinn_audit

                audit = pinn_audit(model, ref["alpha"])
            except ImportError:
                pass
        fig_dir = Path(os.path.relpath(Path(a.out_dir).resolve(), Path(a.report).resolve().parent)).as_posix()
        text = build_report(summary, where, name, a.model, Path(a.reference).name, ref["alpha"],
                            a.times, a.slices, a.note, fig_dir=fig_dir, audit=audit)
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(text, encoding="utf-8")
        print(f"report:  {a.report}")


if __name__ == "__main__":
    main()
