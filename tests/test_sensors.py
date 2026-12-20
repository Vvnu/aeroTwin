import numpy as np
import pandas as pd
import pytest
import torch

from ml import sensors
from ml.collocation import generate, to_torch
from ml.models.network import TemperatureNet
from ml.physics import loss as L


@pytest.fixture(scope="module")
def data():
    return sensors.load_sensors()


def test_real_file_shape_and_content(data):
    assert data.xyzt.shape == (407, 4) and data.T.shape == (407, 1) and data.sensor.shape == (407,)
    assert data.n_sensors == 20
    assert np.isfinite(data.xyzt).all() and np.isfinite(data.T).all()
    assert data.xyzt.min() >= 0 and data.xyzt.max() <= 1
    assert data.xyzt.dtype == np.float64


def test_columns_are_in_x_y_z_t_order_and_match_csv(data):
    df = pd.read_csv(sensors.DEFAULT_PATH)
    assert np.array_equal(data.xyzt[:, 0], df["x"].to_numpy())
    assert np.array_equal(data.xyzt[:, 3], df["t"].to_numpy())
    assert np.array_equal(data.T[:, 0], df["T_measured"].to_numpy())


def test_sensor_numbers_follow_position(data):
    for s in np.unique(data.sensor):
        pos = data.xyzt[data.sensor == s][:, :3]
        assert (pos == pos[0]).all()          # one sensor = one position
    assert len(np.unique(data.xyzt[:, :3], axis=0)) == data.n_sensors


def test_data_agrees_with_the_physics_but_is_not_perfect(data):
    x, y, z, t = data.xyzt.T
    exact = np.exp(-3 * np.pi**2 * 0.05 * t) * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
    rmse = np.sqrt(np.mean((data.T[:, 0] - exact) ** 2))
    assert 0.01 < rmse < 0.05     # about the 0.02 noise level, plus bias and drift


def test_to_torch_default_and_custom_dtype(data):
    xyzt, T = data.to_torch()
    assert xyzt.shape == (407, 4) and T.shape == (407, 1)
    assert xyzt.dtype == T.dtype == torch.float32
    assert not xyzt.requires_grad
    assert data.to_torch(torch.float64)[0].dtype == torch.float64


def test_split_holds_out_whole_sensors(data):
    train, val = sensors.split_by_sensor(data, n_val=4, seed=0)
    assert val.n_sensors == 4 and train.n_sensors == 16
    assert not set(train.sensor) & set(val.sensor)
    assert len(train) + len(val) == len(data)


def test_split_is_reproducible_and_seed_dependent(data):
    a = sensors.split_by_sensor(data, 4, seed=1)[1].sensor
    assert np.array_equal(a, sensors.split_by_sensor(data, 4, seed=1)[1].sensor)
    assert set(a) != set(sensors.split_by_sensor(data, 4, seed=2)[1].sensor)


@pytest.mark.parametrize("n_val", [0, 20, 25])
def test_split_rejects_bad_sizes(data, n_val):
    with pytest.raises(ValueError):
        sensors.split_by_sensor(data, n_val)


def _write(tmp_path, df):
    p = tmp_path / "s.csv"
    df.to_csv(p, index=False)
    return p


GOOD = pd.DataFrame({"x": [0.2, 0.5], "y": [0.3, 0.5], "z": [0.4, 0.5], "t": [0.0, 0.5], "T_measured": [0.3, 0.1]})


def test_accepts_a_minimal_valid_file(tmp_path):
    d = sensors.load_sensors(_write(tmp_path, GOOD))
    assert len(d) == 2 and d.n_sensors == 2


def test_rejects_ground_truth_columns(tmp_path):
    with pytest.raises(ValueError, match="ground-truth"):
        sensors.load_sensors(_write(tmp_path, GOOD.assign(T_true=[0.3, 0.1])))
    with pytest.raises(ValueError, match="ground-truth"):
        sensors.load_sensors(sensors.ROOT / "data" / "sensor_data.csv")  # the raw file


def test_rejects_missing_column_nan_range_and_empty(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        sensors.load_sensors(_write(tmp_path, GOOD.drop(columns="z")))
    with pytest.raises(ValueError, match="NaN"):
        sensors.load_sensors(_write(tmp_path, GOOD.assign(T_measured=[0.3, np.nan])))
    with pytest.raises(ValueError, match="lie in"):
        sensors.load_sensors(_write(tmp_path, GOOD.assign(t=[0.0, 1.5])))
    with pytest.raises(ValueError, match="no rows"):
        sensors.load_sensors(_write(tmp_path, GOOD.iloc[:0]))


def test_true_alpha_matches_config():
    assert sensors.true_alpha() == 0.05


def test_fits_the_loss_and_the_network(data):
    """The arrays plug straight into the model and loss: a data term next to total_loss."""
    xyzt, T = data.to_torch()
    model = TemperatureNet(16, 2)
    data_mse = (model(xyzt) - T).pow(2).mean()
    pts = to_torch(generate(64, 30, 30, "sobol", seed=0))
    total, _ = L.total_loss(model, pts, 0.05)
    (total + data_mse).backward()
    assert all(p.grad is not None for p in model.parameters())
