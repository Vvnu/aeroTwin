"""Compare a saved model with a finite difference (FD) field (Week 2, Day 3).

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
"""
from __future__ import annotations

import argparse
import json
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


# ------------------------------------------------------------------ command line
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, help="state_dict of a TemperatureNet, e.g. outputs/pinn.pt")
    p.add_argument("--reference", default=str(DEFAULT_REFERENCE), help="FD field .npz")
    p.add_argument("--slices", type=float, nargs=3, default=DEFAULT_SLICES, help="three z values")
    p.add_argument("--times", type=float, nargs=3, default=DEFAULT_TIMES, help="three times")
    p.add_argument("--out-dir", default=str(ROOT / "docs"))
    p.add_argument("--name", default=None, help="label used in titles and file names (default: model file name)")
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


if __name__ == "__main__":
    main()
