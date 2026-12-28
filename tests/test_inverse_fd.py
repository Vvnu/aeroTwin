"""Tests for the finite difference least-squares baseline (ml/inverse_fd.py).

Most fits use an 11-point grid to keep the tests fast (error below 1% on clean data);
one test uses the default 21-point grid and checks 0.5%.
"""
from pathlib import Path

import numpy as np
import pytest

from data.make_inverse_data import exact_solution, file_name, load_inverse, select_sensors
from ml import inverse_fd as F
from ml.sensors import SensorData

DATA = Path(F.ROOT) / "data"
FAST = 11


def clean(alpha):
    return load_inverse(DATA / file_name(alpha, 0))


# ------------------------------------------------------------------ the simulation
def test_simulation_matches_the_exact_solution():
    ds = clean(0.05)
    sim = F.simulate(0.05, ds.data.xyzt)
    assert np.abs(sim - ds.T_clean[:, 0]).max() < 1.5e-3    # FD error plus interpolation to the sensor points


def test_sensor_times_between_snapshots_are_interpolated():
    xyzt = clean(0.05).data.xyzt.copy()
    xyzt[:, 3] = np.clip(xyzt[:, 3] * 0.97 + 0.011, 0.0, 1.0)      # times that miss the 0.05 snapshots
    assert np.abs(F.simulate(0.05, xyzt) - exact_solution(xyzt, 0.05)).max() < 2e-3


def test_larger_alpha_decays_faster():
    xyzt = clean(0.05).data.xyzt
    late = xyzt[:, 3] == 1.0
    a, b, c = (F.simulate(al, xyzt, n=FAST)[late].mean() for al in (0.03, 0.05, 0.08))
    assert a > b > c


def test_simulation_rejects_bad_input():
    xyzt = clean(0.05).data.xyzt
    with pytest.raises(ValueError):
        F.simulate(0.0, xyzt)
    with pytest.raises(ValueError):
        F.simulate(0.05, xyzt[:, :3])
    late = xyzt.copy()
    late[:, 3] += 0.5
    with pytest.raises(ValueError):
        F.simulate(0.05, late)


# ------------------------------------------------------------------ recovering alpha
@pytest.mark.parametrize("alpha", [0.03, 0.05, 0.08])
@pytest.mark.parametrize("start", [0.02, 0.2])
def test_recovers_alpha_on_clean_data_from_both_starts(alpha, start):
    r = F.fit_alpha(clean(alpha).data, start, n=FAST)
    assert r.success and not r.hit_bound
    assert r.alpha == pytest.approx(alpha, rel=0.05)


def test_default_grid_is_within_half_a_percent_on_clean_data():
    r = F.fit_alpha(clean(0.05).data, 0.02)
    assert r.alpha == pytest.approx(0.05, rel=0.005)
    assert r.rmse < 1e-3


def test_both_starts_reach_the_same_answer_on_noisy_data():
    data = load_inverse(DATA / file_name(0.05, 2)).data
    a, b = F.fit_alpha(data, 0.02, n=FAST), F.fit_alpha(data, 0.2, n=FAST)
    assert a.alpha == pytest.approx(b.alpha, rel=1e-3)


def test_noisy_file_gives_a_sensible_number():
    ds = load_inverse(DATA / file_name(0.05, 2))
    r = F.fit_alpha(ds.data, 0.2, n=FAST)
    assert r.alpha == pytest.approx(ds.alpha_true, rel=0.10)
    assert r.alpha_std > 0 and np.isfinite(r.alpha_std)
    assert r.rmse == pytest.approx(ds.noise_std, rel=0.3)    # the misfit is about the noise level
    assert r.n_readings == 420


def test_few_noisy_sensors_still_give_a_finite_positive_number():
    ds = load_inverse(DATA / file_name(0.08, 5))
    data = select_sensors(ds.data, 5, ds.sensor_order)
    r = F.fit_alpha(data, 0.02, n=FAST)
    assert r.n_readings == 105 and np.isfinite(r.alpha) and r.alpha > 0
    assert 0.04 < r.alpha < 0.16                              # within a factor of two of the truth
    assert r.alpha_std > clean_std(0.08)                      # fewer readings and more noise: less certain


def clean_std(alpha):
    return F.fit_alpha(load_inverse(DATA / file_name(alpha, 2)).data, 0.1, n=FAST).alpha_std


def test_different_hidden_alphas_give_ordered_estimates():
    est = [F.fit_alpha(clean(a).data, 0.1, n=FAST).alpha for a in (0.03, 0.05, 0.08)]
    assert est[0] < est[1] < est[2]


# ------------------------------------------------------------------ failure cases
def test_alpha_stays_positive_and_data_without_decay_is_flagged():
    ds = clean(0.05)
    x, y, z, _ = ds.data.xyzt.T
    frozen = np.column_stack([x, y, z, np.zeros_like(x)])     # the t = 0 temperature, never decaying
    data = SensorData(ds.data.xyzt, exact_solution(frozen, 0.05)[:, None], ds.data.sensor)
    r = F.fit_alpha(data, 0.05, n=FAST)
    assert r.alpha >= F.ALPHA_MIN > 0
    assert r.alpha < 0.01                                     # pushed to the bottom of its range
    assert all(a > 0 for _, a in r.history)


def test_history_records_every_solver_run():
    r = F.fit_alpha(clean(0.05).data, 0.1, n=FAST)
    assert len(r.history) == r.n_solves
    assert r.history[0] == (1, pytest.approx(0.1))
    assert all(F.ALPHA_MIN <= a <= F.ALPHA_MAX for _, a in r.history)
    assert r.seconds > 0


def test_bad_arguments_are_rejected():
    data = clean(0.05).data
    for bad in (0.0, -0.1, 5.0):
        with pytest.raises(ValueError):
            F.fit_alpha(data, bad)
    with pytest.raises(ValueError):
        F.fit_alpha(data.subset(np.arange(len(data)) < 1), 0.05)


# ------------------------------------------------------------------ command line
def test_command_line_on_an_inverse_file(capsys):
    assert F.main(["--data", str(DATA / file_name(0.03, 2)), "--grid", "11", "--start", "0.1"]) == 0
    out = capsys.readouterr().out
    assert "readings: 420" in out and "true alpha (for scoring only): 0.03" in out


def test_command_line_on_the_week_2_sensor_file(capsys):
    assert F.main(["--data", str(DATA / "sensor_data_clean.csv"), "--grid", "11", "--start", "0.1"]) == 0
    assert "true alpha (for scoring only): 0.05" in capsys.readouterr().out


def test_sensors_option_only_works_with_inverse_files():
    with pytest.raises(ValueError):
        F.load_any(DATA / "sensor_data_clean.csv", sensors=5)
    data, truth = F.load_any(DATA / file_name(0.05, 0), sensors=10)
    assert data.n_sensors == 10 and truth == 0.05
