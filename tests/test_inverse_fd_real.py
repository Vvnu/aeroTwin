"""Tests for the FD fit on V's real-file cases (ml/inverse_fd_real.py). A small grid keeps them fast."""
import json

import numpy as np
import pytest

from ml import inverse_fd_real as R
from ml.sensor_study import SETTINGS, thin
from ml.sensors import load_sensors, split_by_sensor, true_alpha

G = 11


@pytest.mark.parametrize("index,keep", [(0, 16), (1, 8), (2, 4), (3, 2)])
def test_sensor_counts_and_heldout_sensors(index, keep):
    data, val = R.case_arrays(SETTINGS[index][1], SETTINGS[index][2], seed=0)
    assert data.n_sensors == keep and val.n_sensors == 4
    assert not {tuple(p) for p in np.unique(data.xyzt[:, :3], axis=0)} & {tuple(p) for p in np.unique(val.xyzt[:, :3], axis=0)}


def test_same_sensors_as_v_study():
    train, _ = split_by_sensor(load_sensors(), n_val=4, seed=0)
    theirs = thin(train, 4, 0)
    mine, _ = R.case_arrays(4, 0.0, 0)
    assert np.array_equal(mine.xyzt, theirs.xyzt)


def test_extra_noise_has_the_requested_size_and_is_reproducible():
    clean, _ = R.case_arrays(16, 0.0, 0)
    a, _ = R.case_arrays(16, 0.10, 0)
    b, _ = R.case_arrays(16, 0.10, 0)
    c, _ = R.case_arrays(16, 0.10, 1)
    assert np.array_equal(a.T, b.T) and not np.array_equal(a.T, c.T)
    assert (a.T - clean.T).std() == pytest.approx(0.10, rel=0.15)


def test_a_setting_gives_a_finite_score_computed_from_the_truth():
    r = R.run_setting(0, 0, grid=G)
    assert r["error_percent"] == pytest.approx(100 * (r["alpha"] / true_alpha() - 1))
    assert np.isfinite(r["heldout_rmse"]) and 0 < r["heldout_rmse"] < 0.1
    assert r["success"] and not r["hit_bound"] and r["sensors"] == 16


def test_table_groups_seeds_and_shows_mean_and_worst():
    rows = [{"setting": "s", "index": 0, "seed": k, "alpha": 0.047 + 0.001 * k, "error_percent": e, "heldout_rmse": 0.02, "seconds": 5.0}
            for k, e in enumerate((-4.0, -6.0, -5.0))]
    line = R.table(rows).splitlines()[2]
    assert "| 3 |" in line and "-5.0, -6.0" in line


def test_command_line_writes_json(tmp_path, monkeypatch, capsys):
    fake = [{"setting": "16 sensors (baseline)", "index": 0, "seed": 0, "alpha": 0.0477, "error_percent": -4.6,
             "heldout_rmse": 0.0225, "seconds": 4.8}]
    monkeypatch.setattr(R, "run_setting", lambda i, s, g: {**fake[0], "index": i})
    monkeypatch.setattr(R, "SETTINGS", SETTINGS[:1])
    out = tmp_path / "r.json"
    assert R.main(["--seeds", "1", "--out", str(out)]) == 0
    assert json.loads(out.read_text())[0]["alpha"] == 0.0477
    assert "| Setting | Runs |" in capsys.readouterr().out
