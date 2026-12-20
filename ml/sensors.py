"""Load the cleaned sensor data for Week 3 (Week 2, Day 5).

The PINN's inverse problem (Week 3) learns the thermal diffusivity from a few temperature
readings. This module turns data/sensor_data_clean.csv into arrays in the same layout as
the rest of the code: each point is a row (x, y, z, t), temperatures are (N, 1).

    from ml.sensors import load_sensors, split_by_sensor
    data = load_sensors()                  # 407 readings from 20 sensors
    train, val = split_by_sensor(data, n_val=4, seed=0)
    xyzt, T = train.to_torch()             # float32 tensors, ready for model(xyzt) vs T

The file must contain only what a real sensor reports: x, y, z, t, T_measured. Files that still
hold the ground-truth columns (T_true, is_outlier), such as data/sensor_data.csv, are rejected
on purpose, so the answer can never leak into training by accident.

Sensors have no id in the cleaned file, so a sensor is identified by its position (x, y, z).
Sensor numbers 0..n-1 are assigned in sorted position order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "data" / "sensor_data_clean.csv"
METADATA_PATH = ROOT / "data" / "sensor_metadata.json"
COLUMNS = ["x", "y", "z", "t", "T_measured"]
FORBIDDEN = {"T_true", "is_outlier"}  # ground truth that a real sensor never reports


@dataclass(frozen=True)
class SensorData:
    xyzt: np.ndarray    # (N, 4) float64, columns x, y, z, t
    T: np.ndarray       # (N, 1) float64, measured temperature
    sensor: np.ndarray  # (N,) int, sensor number

    def __len__(self) -> int:
        return len(self.T)

    @property
    def n_sensors(self) -> int:
        return len(np.unique(self.sensor))

    def subset(self, mask: np.ndarray) -> "SensorData":
        return SensorData(self.xyzt[mask], self.T[mask], self.sensor[mask])

    def to_torch(self, dtype=None, device: str = "cpu"):
        """(xyzt, T) as tensors. Default dtype float32, like ml.collocation.to_torch."""
        import torch

        dtype = dtype or torch.float32
        return (torch.as_tensor(self.xyzt, dtype=dtype, device=device),
                torch.as_tensor(self.T, dtype=dtype, device=device))


def load_sensors(path: str | Path = DEFAULT_PATH) -> SensorData:
    """Read and check a cleaned sensor CSV. Raises ValueError with a clear message if it is not usable."""
    df = pd.read_csv(path)
    leaked = FORBIDDEN & set(df.columns)
    if leaked:
        raise ValueError(f"{Path(path).name} contains ground-truth column(s) {sorted(leaked)}; "
                         "use the cleaned file data/sensor_data_clean.csv")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name} is missing column(s) {missing}; expected {COLUMNS}")
    df = df[COLUMNS]
    if df.empty:
        raise ValueError(f"{Path(path).name} has no rows")
    values = df.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{Path(path).name} has NaN or infinite values; drop them before training")
    if values[:, :4].min() < 0.0 or values[:, :4].max() > 1.0:
        raise ValueError("x, y, z and t must lie in [0, 1] (the unit cube and the time window)")
    _, sensor = np.unique(values[:, :3], axis=0, return_inverse=True)
    return SensorData(values[:, :4], values[:, 4:5], sensor.reshape(-1).astype(int))


def split_by_sensor(data: SensorData, n_val: int = 4, seed: int = 0) -> tuple[SensorData, SensorData]:
    """Hold out whole sensors for validation.

    Splitting by sensor, not by row, matters: neighbouring readings from one sensor are almost
    the same, so a row split would let the model "see" the validation sensors during training.
    """
    ids = np.unique(data.sensor)
    if not 1 <= n_val < len(ids):
        raise ValueError(f"n_val must be between 1 and {len(ids) - 1}, got {n_val}")
    val_ids = np.random.default_rng(seed).permutation(ids)[:n_val]
    is_val = np.isin(data.sensor, val_ids)
    return data.subset(~is_val), data.subset(is_val)


def load_metadata(path: str | Path = METADATA_PATH) -> dict:
    return json.loads(Path(path).read_text())


def true_alpha(path: str | Path = METADATA_PATH) -> float:
    """The diffusivity used to make the data. For scoring the Week 3 inverse problem only."""
    return float(load_metadata(path)["config"]["alpha_true"])
