"""Sensor datasets with a hidden diffusivity alpha.

The inverse problem asks: given temperature readings at a few sensors, what is alpha?
To judge any answer we need datasets where alpha is known, so these files are made
from the exact solution with a chosen alpha:

    T(x, y, z, t) = exp(-3 pi^2 alpha t) sin(pi x) sin(pi y) sin(pi z)

and then noise is added. Not only alpha = 0.05 (the value the rest of the project uses):
a method that only works at 0.05 may just have memorised it. The study uses

    alpha          : 0.03, 0.05, 0.08     (slow, normal and fast diffusion)
    noise percent  : 0, 2, 5              (Gaussian, see below)

which gives 9 files, data/inverse_alpha<alpha>_noise<percent>.npz.

Noise: additive Gaussian with standard deviation = percent / 100 x 1.0, where 1.0 is the largest
temperature the exact solution can take (the starting peak in the cube centre). So "2 percent" means
std 0.02, the same level as data/sensor_data.csv. It is a fixed amount of noise, so late
readings, where the signal has decayed, are relatively noisier.

Only Gaussian noise is added. The faults in data/sensor_data.csv (per-sensor bias, drift, spikes,
dropouts) are left out on purpose, so a result can be traced to noise alone.

Sensors: the same 20 positions as data/sensor_data.csv (S01 to S20), read at 21 times,
t = 0, 0.05, ..., 1 (420 readings). `sensor_order` lists the sensors so that the first 10, and the
first 5, are spread through the cube (farthest-point order). Use `select_sensors(data, n)` for the
20, 10 and 5 sensor study.

Run from the repository root:   python data/make_inverse_data.py
Use in code:
    from data.make_inverse_data import load_inverse, select_sensors
    ds = load_inverse("data/inverse_alpha0.03_noise2.npz")
    train = ds.data                       # SensorData: xyzt (N, 4), T (N, 1), sensor (N,)
    few = select_sensors(ds.data, 5, ds.sensor_order)
    # ds.alpha_true and ds.T_clean are for SCORING ONLY. Never use them in training.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.sensors import SensorData  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent
SENSOR_POSITIONS_CSV = DATA_DIR / "sensor_data.csv"

ALPHAS = (0.03, 0.05, 0.08)
NOISE_PERCENTS = (0, 2, 5)
PEAK_TEMPERATURE = 1.0      # largest value of the exact solution; noise percent is relative to this
T_END = 1.0
SAMPLE_DT = 0.05
BASE_SEED = 2026


def file_name(alpha: float, noise_percent: int) -> str:
    return f"inverse_alpha{alpha:.2f}_noise{noise_percent}.npz"


def exact_solution(xyzt: np.ndarray, alpha: float) -> np.ndarray:
    """Exact temperature at rows (x, y, z, t); shape (N,)."""
    x, y, z, t = xyzt.T
    return np.exp(-3 * np.pi**2 * alpha * t) * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)


def sensor_positions(path: Path = SENSOR_POSITIONS_CSV) -> tuple[np.ndarray, np.ndarray]:
    """(ids, positions) of the 20 project sensors: ids like 'S01', positions (20, 3)."""
    df = pd.read_csv(path, usecols=["sensor_id", "x", "y", "z"]).drop_duplicates("sensor_id").sort_values("sensor_id")
    return df["sensor_id"].to_numpy(dtype=str), df[["x", "y", "z"]].to_numpy(dtype=np.float64)


def spread_order(positions: np.ndarray) -> np.ndarray:
    """Sensor indices in farthest-point order, so every prefix is spread through the cube.

    Starts with the sensor closest to the cube centre, then repeatedly adds the sensor farthest
    from all those already chosen.
    """
    centre = np.full(3, 0.5)
    chosen = [int(np.argmin(np.linalg.norm(positions - centre, axis=1)))]
    dist = np.linalg.norm(positions - positions[chosen[0]], axis=1)
    while len(chosen) < len(positions):
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(positions - positions[nxt], axis=1))
    return np.array(chosen, dtype=np.int64)


def make_dataset(alpha: float, noise_percent: int, seed: int = BASE_SEED) -> dict[str, np.ndarray]:
    """One dataset as a dict of arrays (the contents of one .npz file)."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if noise_percent < 0:
        raise ValueError("noise_percent must be >= 0")

    ids, pos = sensor_positions()
    times = np.round(np.arange(0.0, T_END + 1e-9, SAMPLE_DT), 10)
    n_s, n_t = len(ids), len(times)

    xyzt = np.empty((n_s * n_t, 4))
    xyzt[:, :3] = np.repeat(pos, n_t, axis=0)
    xyzt[:, 3] = np.tile(times, n_s)
    sensor = np.repeat(np.arange(n_s), n_t)

    T_clean = exact_solution(xyzt, alpha)
    noise_std = noise_percent / 100.0 * PEAK_TEMPERATURE
    # one stream per (alpha, noise level) so every file has its own independent noise
    rng = np.random.default_rng(np.random.SeedSequence([seed, round(alpha * 1000), noise_percent]))
    T_measured = T_clean + noise_std * rng.standard_normal(len(T_clean))

    return {
        "xyzt": xyzt,
        "T_measured": T_measured[:, None],
        "sensor": sensor,
        "sensor_id": ids,
        "sensor_order": spread_order(pos),
        # ---- for scoring only, never for training ----
        "alpha_true": np.float64(alpha),
        "T_clean": T_clean[:, None],
        # ---- how it was made ----
        "noise_percent": np.int64(noise_percent),
        "noise_std": np.float64(noise_std),
        "seed": np.int64(seed),
    }


def save_dataset(arrays: dict[str, np.ndarray], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def make_all(out_dir: Path = DATA_DIR, alphas=ALPHAS, noise_percents=NOISE_PERCENTS) -> list[Path]:
    """Write every (alpha, noise) combination into out_dir."""
    return [save_dataset(make_dataset(a, p), Path(out_dir) / file_name(a, p)) for a in alphas for p in noise_percents]


# ---------------------------------------------------------------------- loading
@dataclass(frozen=True)
class InverseDataset:
    data: SensorData            # what a model may see: points and measured temperatures
    sensor_ids: np.ndarray      # 'S01'..'S20', indexed by data.sensor
    sensor_order: np.ndarray    # spread-out sensor order, for the 20 / 10 / 5 sensor study
    noise_percent: int
    noise_std: float
    seed: int
    alpha_true: float           # SCORING ONLY
    T_clean: np.ndarray         # SCORING ONLY, (N, 1) exact temperature at the same points


def load_inverse(path: str | Path) -> InverseDataset:
    """Read one data/inverse_*.npz file. The truth is kept apart from `data` on purpose."""
    with np.load(path, allow_pickle=False) as f:
        data = SensorData(f["xyzt"], f["T_measured"], f["sensor"].astype(int))
        return InverseDataset(
            data=data, sensor_ids=f["sensor_id"], sensor_order=f["sensor_order"].astype(int),
            noise_percent=int(f["noise_percent"]), noise_std=float(f["noise_std"]), seed=int(f["seed"]),
            alpha_true=float(f["alpha_true"]), T_clean=f["T_clean"],
        )


def select_sensors(data: SensorData, n: int, sensor_order: np.ndarray) -> SensorData:
    """Keep the first n sensors of the spread-out order (for example 20, 10 or 5)."""
    if not 1 <= n <= len(sensor_order):
        raise ValueError(f"n must be between 1 and {len(sensor_order)}, got {n}")
    return data.subset(np.isin(data.sensor, sensor_order[:n]))


if __name__ == "__main__":
    for p in make_all():
        ds = load_inverse(p)
        print(f"{p.name:34s} {len(ds.data)} readings, alpha {ds.alpha_true:.2f}, noise std {ds.noise_std:.2f}")
