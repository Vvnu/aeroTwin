"""Export the inverse problem results for the dashboard (Week 3).

Reads   outputs/inverse_result.json   written by  python -m ml.inverse
        outputs/inverse.pt            the model trained in that same run
        data/sensor_data_clean.csv    the sensor readings
Writes  frontend/public/inverse_result.json   read by AlphaPanel.jsx
        frontend/public/sensor_compare.json   measured and predicted values at every sensor

inverse_result.json keeps the keys the panel needs (alpha_true, alpha_final, history = [[step, alpha], ...])
and the run settings. sensor_compare.json looks like:

    {"sensors": [{"id": "S01", "sensor": 0, "role": "train" | "held-out",
                  "xyz": [x, y, z], "times": [...], "measured": [...], "predicted": [...]}, ...],
     "unit": ..., "model": ..., "note": ...}

Times are normalised (0 to 1, the 10 second window is 0 to 10 s). "role" says whether the sensor was used to
train alpha or was held back for scoring, so a chart can show which predictions the model has seen the data for.

Run from the repo root, after  python -m ml.inverse :
    python -m ml.export_inverse
    python -m ml.export_inverse --result outputs/inverse_result.json --model outputs/inverse.pt --n-val 4
The held-out split must match the one used in training (python -m ml.inverse uses --n-val 4, seed 0).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ml.audit import load_model
from ml.sensors import load_sensors, split_by_sensor

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "ml" / "config.yaml"
OUT_DIR = ROOT / "frontend" / "public"
NOTE = "Synthetic sensor data. The true alpha is used only to score the result, never in training."
REQUIRED = ("alpha_true", "alpha_final", "history")


def check_result(result: dict) -> None:
    """Fail early with a clear message if the result file is not what the dashboard expects."""
    missing = [k for k in REQUIRED if k not in result]
    if missing:
        raise ValueError(f"inverse result is missing {missing}; run python -m ml.inverse again")
    h = result["history"]
    if len(h) < 2 or any(len(p) != 2 or not all(np.isfinite(p)) for p in h):
        raise ValueError("inverse result: history must be a list of at least two finite [step, alpha] pairs")
    if not all(np.isfinite([result["alpha_true"], result["alpha_final"]])):
        raise ValueError("inverse result: alpha_true and alpha_final must be finite numbers")


def sensor_compare(model, data, val_ids: set[int]) -> dict:
    """Measured and predicted values for every sensor, sorted by time."""
    sensors = []
    for sid in np.unique(data.sensor):
        rows = np.where(data.sensor == sid)[0]
        rows = rows[np.argsort(data.xyzt[rows, 3])]
        xyzt = data.xyzt[rows]
        with torch.no_grad():
            pred = model(torch.as_tensor(xyzt, dtype=torch.float32)).squeeze(1).numpy()
        sensors.append({"id": f"S{int(sid) + 1:02d}", "sensor": int(sid),
                        "role": "held-out" if int(sid) in val_ids else "train",
                        "xyz": [round(float(v), 5) for v in xyzt[0, :3]],
                        "times": [round(float(t), 5) for t in xyzt[:, 3]],
                        "measured": [round(float(v), 5) for v in data.T[rows, 0]],
                        "predicted": [round(float(v), 5) for v in pred]})
    return {"sensors": sensors, "unit": "dimensionless (start shape peaks at 1)", "note": NOTE}


def export(result_path: Path, model_path: Path, out_dir: Path, n_val: int = 4, seed: int = 0) -> dict:
    result = json.loads(Path(result_path).read_text())
    check_result(result)
    if not Path(model_path).exists():
        raise FileNotFoundError(f"{model_path} not found; run python -m ml.inverse first")
    cfg = yaml.safe_load(CONFIG.read_text())
    model = load_model(Path(model_path), cfg)

    data = load_sensors()
    val_ids = set()
    if n_val:
        _, val = split_by_sensor(data, n_val=n_val, seed=seed)
        val_ids = {int(s) for s in np.unique(val.sensor)}
    compare = sensor_compare(model, data, val_ids)
    compare["model"] = Path(model_path).name

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inverse_result.json").write_text(json.dumps({**result, "note": NOTE}))
    (out_dir / "sensor_compare.json").write_text(json.dumps(compare))
    return {"history_points": len(result["history"]), "sensors": len(compare["sensors"]),
            "held_out": sorted(val_ids), "out_dir": str(out_dir)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--result", type=Path, default=ROOT / "outputs" / "inverse_result.json")
    p.add_argument("--model", type=Path, default=ROOT / "outputs" / "inverse.pt")
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--n-val", type=int, default=4, help="held-out sensors, must match ml.inverse (default 4)")
    a = p.parse_args()
    try:
        info = export(a.result, a.model, a.out, a.n_val)
    except (FileNotFoundError, ValueError) as err:
        raise SystemExit(f"export_inverse: {err}")
    print(f"wrote inverse_result.json ({info['history_points']} history points) and sensor_compare.json "
          f"({info['sensors']} sensors, held out {info['held_out']}) to {info['out_dir']}")


if __name__ == "__main__":
    main()
