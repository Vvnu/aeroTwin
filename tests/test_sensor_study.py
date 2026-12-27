"""Tests for ml.sensor_study helpers (fast: no training)."""
import numpy as np

from ml.sensor_study import SETTINGS, table, thin
from ml.sensors import SensorData


def _data(n_sensors=6, per=5):
    sensor = np.repeat(np.arange(n_sensors), per)
    return SensorData(np.random.default_rng(0).random((len(sensor), 4)), np.zeros((len(sensor), 1)), sensor)


def test_thin_keeps_whole_sensors():
    d = _data()
    t = thin(d, 3, seed=0)
    assert t.n_sensors == 3
    assert len(t) == 3 * 5


def test_thin_all_returns_same_data():
    d = _data()
    assert thin(d, 6, seed=0) is d
    assert thin(d, 99, seed=0) is d


def test_thin_is_reproducible_and_seed_dependent():
    d = _data(10)
    a, b = thin(d, 4, 0), thin(d, 4, 0)
    assert np.array_equal(np.unique(a.sensor), np.unique(b.sensor))
    assert any(not np.array_equal(np.unique(thin(d, 4, s).sensor), np.unique(a.sensor)) for s in range(1, 6))


def test_settings_are_valid():
    assert len({s[0] for s in SETTINGS}) == len(SETTINGS)
    assert all(keep >= 1 and noise >= 0 and a0 > 0 for _, keep, noise, a0 in SETTINGS)


def test_table_formats_rows():
    run = {"alpha_final": 0.05, "alpha_rel_error": 0.1, "field_rel_l2": 0.2, "heldout_sensor_rmse": 0.03}
    md = table([{"label": "x", "runs": [run, run]}])
    assert "| x | 2 | 0.0500 | 10.0, 10.0 | 0.200 | 0.0300 |" in md