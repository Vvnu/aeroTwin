"""Generate synthetic noisy sensor data for the AeroTwin PINN (3D).

Conventions match the model code (ml/physics/heat.py, ml/config.yaml):
    unit cube [0, 1]^3, t in [0, 1], alpha = 0.05, T = 0 on all faces,
    all quantities non-dimensional.

Ground truth is the exact solution of the 3D heat equation
    T = exp(-3 pi^2 alpha t) sin(pi x) sin(pi y) sin(pi z)
(no numerical error). Sensors "measure" it and corrupt the readings the way
real thermocouples misbehave:

    * Gaussian measurement noise
    * per-sensor constant calibration bias
    * slow linear drift
    * rare outlier spikes
    * random dropouts (NaN)

A finite difference solution (solver.heat_fd.solve_heat_3d, Crank-Nicolson) is
also saved on a grid so the PINN can be validated over the whole cube.

Usage (from the repository root):  python data/generate_sensor_data.py
Outputs in data/:
    sensor_data.csv        noisy readings (+ ground-truth columns for evaluation only)
    sensor_data_clean.csv  same readings without dropouts and flagged outliers; columns x, y, z, t, T_measured
                           (cleaned using the is_outlier flag, so it is the best case; a real
                           pipeline has to detect the outliers itself)
    sensor_metadata.json   true parameters and noise settings
    reference_field.npz    FD solution, 21 x 21 x 21 grid, 21 time points
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.heat_fd import exact_sine_mode_3d, solve_heat_3d  # noqa: E402

OUT = Path(__file__).resolve().parent

CONFIG = dict(
    seed=2026,
    alpha_true=0.05,        # same as ml/config.yaml
    t_end=1.0,
    sample_dt=0.05,         # sensor sampling period -> 21 samples per sensor
    n_sensors=20,
    noise_std=0.02,         # about 2% of the peak value (1.0)
    bias_std=0.01,          # per-sensor calibration offset
    drift_per_t=0.02,       # drift rate, multiplied by a per-sensor factor in [0, 2]
    outlier_rate=0.02,
    outlier_size=0.3,       # spike magnitude (15 x noise)
    dropout_rate=0.02,
    sensor_margin=0.1,      # keep sensors away from the cold faces
    grid_n=21,
    fd_dt=0.005,
)


def truth(x, y, z, t, alpha=CONFIG["alpha_true"]):
    return exact_sine_mode_3d(x, y, z, t, alpha)


def generate(c=CONFIG):
    rng = np.random.default_rng(c["seed"])
    m = c["sensor_margin"]
    sx, sy, sz = (rng.uniform(m, 1 - m, c["n_sensors"]) for _ in range(3))
    t = np.round(np.arange(0.0, c["t_end"] + 1e-9, c["sample_dt"]), 10)

    bias = rng.normal(0.0, c["bias_std"], c["n_sensors"])
    drift = c["drift_per_t"] * rng.uniform(0.0, 2.0, c["n_sensors"])

    frames = []
    for k in range(c["n_sensors"]):
        T_true = truth(sx[k], sy[k], sz[k], t, c["alpha_true"])
        meas = T_true + rng.normal(0.0, c["noise_std"], t.size) + bias[k] + drift[k] * t

        is_outlier = rng.random(t.size) < c["outlier_rate"]
        meas = np.where(is_outlier, meas + rng.choice([-1, 1], t.size) * c["outlier_size"], meas)

        dropout = rng.random(t.size) < c["dropout_rate"]
        meas = np.where(dropout, np.nan, meas)

        frames.append(pd.DataFrame({
            "sensor_id": f"S{k + 1:02d}",
            "x": sx[k], "y": sy[k], "z": sz[k], "t": t,
            "T_measured": meas,
            "T_true": T_true,
            "is_outlier": is_outlier & ~dropout,
        }))
    df = pd.concat(frames, ignore_index=True)
    truth_params = dict(bias=bias.tolist(), drift=drift.tolist())
    return df, truth_params


def reference_field(c=CONFIG):
    n = c["grid_n"]
    a = c["alpha_true"]
    res = solve_heat_3d(
        a, lambda X, Y, Z: exact_sine_mode_3d(X, Y, Z, 0.0, a), c["t_end"],
        nx=n, ny=n, nz=n, scheme="cn", dt=c["fd_dt"],
        n_save=int(round(c["t_end"] / c["sample_dt"])) + 1,
    )
    X, Y, Z = np.meshgrid(res.x, res.y, res.z, indexing="ij")
    err = max(np.abs(res.u[i] - exact_sine_mode_3d(X, Y, Z, t, a)).max() for i, t in enumerate(res.t))
    return res, float(err)


def clean(df):
    """Keep only readings with a value and no injected outlier."""
    keep = df["T_measured"].notna() & ~df["is_outlier"]
    return df.loc[keep, ["x", "y", "z", "t", "T_measured"]]


def main():
    df, tp = generate()
    df.to_csv(OUT / "sensor_data.csv", index=False, float_format="%.6f")
    clean(df).to_csv(OUT / "sensor_data_clean.csv", index=False, float_format="%.6f")

    res, fd_err = reference_field()
    np.savez_compressed(
        OUT / "reference_field.npz",
        x=res.x, y=res.y, z=res.z, t=res.t, u=res.u.astype(np.float32), alpha=CONFIG["alpha_true"],
    )

    meta = {
        "config": CONFIG,
        "units": "non-dimensional (unit cube, t in [0, 1])",
        "n_rows": int(len(df)),
        "n_missing": int(df["T_measured"].isna().sum()),
        "n_outliers": int(df["is_outlier"].sum()),
        "fd_reference_max_error_vs_exact": fd_err,
        "per_sensor_truth": {"bias": tp["bias"], "drift_per_t": tp["drift"]},
        "columns": {
            "T_measured": "what the sensor reports (noisy, biased, drifting, with gaps)",
            "T_true": "exact solution at the sensor; for evaluation only, never train on it",
            "is_outlier": "injected spike flag; for evaluation only",
        },
    }
    (OUT / "sensor_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {len(df)} rows ({meta['n_missing']} missing, {meta['n_outliers']} outliers); "
          f"FD reference max error vs exact = {fd_err:.2e}")


if __name__ == "__main__":
    main()