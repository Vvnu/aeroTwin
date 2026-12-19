"""Export model predictions at every blade vertex for the frontend (Week 2, Day 5).

Reads   frontend/public/mesh_vertices.json   (Praveen: 1968 blade vertices scaled into the unit cube)
        outputs/pinn.pt                       (trained model, ml.train_pinn)
Writes  frontend/public/predictions.json      (read by frontend/src/App.jsx)

File format (what App.jsx checks):
    {"times": [0.0, 0.1, ..., 1.0],            one entry per time step
     "values": [[T at vertex 0, ..., vertex 1967], ...]   one row per time, same vertex order as the mesh
     "min": 0.0, "max": 1.0,                   colour range (fixed, so colours are comparable over time)
     ... extra keys (unit, model, n_vertices) are for humans and are ignored by the viewer}

Run from the repo root:
    python -m ml.export_predictions
    python -m ml.export_predictions --model outputs/pinn_seed1.pt --times 0 0.25 0.5 1

IMPORTANT, read before showing this in a demo
  * T is dimensionless (start shape peaks at 1). It is not a temperature in kelvin.
  * The model was trained on the unit cube with cold faces. The blade vertices are only scaled into that
    cube, so the picture is the model's field evaluated at the blade's positions, not a blade simulation.
  * --display-range LOW HIGH maps 0..1 to LOW..HIGH for display only (for example 300 1100 to match the demo
    file). It changes the numbers, not the physics, and the file then says so.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ml.audit import load_model
from ml.physics.heat import exact_solution
from ml.train_pinn import CONFIG

MESH = Path("frontend/public/mesh_vertices.json")
OUT = Path("frontend/public/predictions.json")


def load_vertices(path: Path) -> np.ndarray:
    data = json.loads(path.read_text())
    v = np.asarray(data["vertices"], dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"{path}: vertices must be N x 3, got {v.shape}")
    count = data.get("count", data.get("n_vertices"))
    if count is not None and count != len(v):
        raise ValueError(f"{path}: says {count} vertices but lists {len(v)}")
    if v.min() < -1e-6 or v.max() > 1 + 1e-6:
        raise ValueError(f"{path}: vertices must be scaled to [0, 1], got {v.min():.3f} to {v.max():.3f}")
    return v


def predict(model, vertices: np.ndarray, times: list[float]) -> np.ndarray:
    """T for every (time, vertex): array of shape (len(times), N)."""
    xyz = torch.as_tensor(vertices, dtype=torch.float32)
    rows = []
    with torch.no_grad():
        for t in times:
            pts = torch.cat([xyz, torch.full((len(xyz), 1), float(t))], dim=1)
            rows.append(model(pts).squeeze(1).numpy())
    return np.stack(rows)


def build(values: np.ndarray, times: list[float], model_name: str, display_range=None) -> dict:
    lo, hi = 0.0, 1.0
    unit = "dimensionless (start shape peaks at 1)"
    if display_range:
        lo_d, hi_d = display_range
        values = lo_d + values * (hi_d - lo_d)
        lo, hi = lo_d, hi_d
        unit = f"display only: 0..1 mapped to {lo_d}..{hi_d}, not a real temperature"
    return {"times": [float(t) for t in times], "min": lo, "max": hi, "unit": unit,
            "model": model_name, "n_vertices": int(values.shape[1]),
            "values": np.round(values, 5).tolist()}


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, default=Path("outputs/pinn.pt"))
    p.add_argument("--mesh", type=Path, default=MESH)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--times", type=float, nargs="+", default=[round(0.1 * i, 1) for i in range(11)])
    p.add_argument("--display-range", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"))
    a = p.parse_args()

    if not a.model.exists():
        raise SystemExit(f"{a.model} not found. Train first: python -m ml.train_pinn")
    if not all(0.0 <= t <= 1.0 for t in a.times):
        raise SystemExit("times must lie in [0, 1] (the range the model was trained on)")

    vertices = load_vertices(a.mesh)
    values = predict(load_model(a.model, cfg), vertices, a.times)

    # sanity check against the exact solution at the same points (information only)
    xyz = torch.as_tensor(vertices, dtype=torch.float32)
    exact = np.stack([exact_solution(torch.cat([xyz, torch.full((len(xyz), 1), t)], 1), cfg["alpha"]).squeeze(1).numpy()
                      for t in a.times])
    rel = np.linalg.norm(values - exact) / np.linalg.norm(exact)

    payload = build(values, a.times, a.model.name, a.display_range)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(payload))
    print(f"wrote {a.out}: {len(a.times)} times x {values.shape[1]} vertices, model {a.model.name}")
    print(f"T range {values.min():.3f} to {values.max():.3f}; relative error vs exact at these vertices {rel:.4f}")
    print(f"unit: {payload['unit']}")


if __name__ == "__main__":
    main()