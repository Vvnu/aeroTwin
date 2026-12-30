"""Tests for the FD baseline study (ml/inverse_fd_study.py). Small grids and few repeats keep them fast."""
import json
from pathlib import Path

import numpy as np
import pytest

from data.make_inverse_data import file_name, load_inverse, select_sensors
from ml import inverse_fd_study as S

DATA = Path(S.__file__).resolve().parents[1] / "data"
G = 11  # small grid for speed


def test_case_data_has_the_right_number_of_readings_and_sensors():
    for n, rows in ((20, 420), (10, 210), (5, 105)):
        d = S.case_data(0.05, 2, n)
        assert len(d) == rows and d.n_sensors == n


def test_case_data_is_the_committed_file_subset():
    ds = load_inverse(DATA / file_name(0.08, 5))
    mine = S.case_data(0.08, 5, 10)
    theirs = select_sensors(ds.data, 10, ds.sensor_order)
    assert np.allclose(mine.xyzt, theirs.xyzt) and np.allclose(mine.T, theirs.T, atol=1e-12)


def test_run_case_reports_a_correct_error_and_is_repeatable():
    a = S.run_case(0.05, 2, 20, grid=G)
    b = S.run_case(0.05, 2, 20, grid=G)
    assert a["alpha"] == pytest.approx(b["alpha"], rel=1e-9)
    assert a["error_percent"] == pytest.approx(100 * (a["alpha"] / 0.05 - 1))
    assert a["readings"] == 420 and a["success"] and not a["hit_bound"]
    assert a["seconds"] > 0 and a["solves"] >= 3
    assert abs(a["error_percent"]) < 5


def test_run_time_barely_depends_on_the_number_of_sensors():
    # the cost is the number of FD solver runs, not the number of readings
    runs = [S.run_case(0.05, 0, n, grid=G)["solves"] for n in (20, 5)]
    assert max(runs) <= min(runs) + 4


def test_main_study_has_one_row_per_case_in_a_stable_order():
    rows = S.main_study(alphas=(0.05,), noises=(0, 2), sensor_counts=(20, 5), grid=G)
    assert [(r["sensors"], r["noise_percent"]) for r in rows] == [(20, 0), (20, 2), (5, 0), (5, 2)]
    assert all(r["alpha_true"] == 0.05 for r in rows)


def test_spread_matches_the_individual_fits():
    rows = S.spread_study(0.05, noises=(2,), sensor_counts=(5,), repeats=3, grid=G)
    assert len(rows) == 1
    r = rows[0]
    est = np.array([S.run_case(0.05, 2, 5, grid=G, seed=S.BASE_SEED + k)["alpha"] for k in range(3)])
    assert r["mean_alpha"] == pytest.approx(est.mean(), rel=1e-9)
    assert r["std_alpha"] == pytest.approx(est.std(ddof=1), rel=1e-6)
    assert r["repeats"] == 3 and r["failures"] == 0


def test_noise_draws_differ_but_the_noise_free_case_does_not():
    noisy = S.spread_study(0.05, noises=(5,), sensor_counts=(5,), repeats=3, grid=G)[0]
    clean = S.spread_study(0.05, noises=(0,), sensor_counts=(5,), repeats=3, grid=G)[0]
    assert noisy["std_alpha"] > 1e-4
    assert clean["std_alpha"] < 1e-6


def test_failures_are_counted_against_the_ten_percent_limit(monkeypatch):
    fake = iter([0.0400, 0.0500, 0.0560])     # errors -20%, 0%, +12%
    monkeypatch.setattr(S, "run_case", lambda *a, **k: {"alpha": next(fake), "seconds": 1.0, "success": True})
    r = S.spread_study(0.05, noises=(2,), sensor_counts=(5,), repeats=3)[0]
    assert r["failures"] == 2
    assert r["worst_error_percent"] == pytest.approx(-20.0)
    assert r["mean_error_percent"] == pytest.approx((-20 + 0 + 12) / 3)


def test_tables_have_a_header_and_one_row_per_case():
    rows = S.main_study(alphas=(0.05,), noises=(0, 2), sensor_counts=(20,), grid=G)
    lines = S.main_table(rows).splitlines()
    assert len(lines) == 2 + len(rows)
    assert lines[0].startswith("| Sensors | Noise | alpha |") and lines[2].startswith("| 20 | 0% |")
    spread = S.spread_table(S.spread_study(0.05, noises=(2,), sensor_counts=(5,), repeats=2, grid=G))
    assert "Failures (>10%)" in spread and "0 of 2" in spread


def test_command_line_writes_a_json_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    fake = [{"alpha_true": 0.05, "noise_percent": 0, "sensors": 20, "alpha": 0.0501, "alpha_std": 0.0, "error_percent": 0.2,
             "seconds": 5.0, "solves": 10}]
    monkeypatch.setattr(S, "main_study", lambda alphas, **k: fake)
    assert S.main(["main", "--alphas", "0.05"]) == 0
    assert "| 20 | 0% | 0.0501 |" in capsys.readouterr().out
    saved = json.loads((tmp_path / "outputs" / "inverse_fd_main_0.05_start0.02.json").read_text())
    assert saved == fake
