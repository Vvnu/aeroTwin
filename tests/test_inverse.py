"""Tests for ml/inverse.py (Week 3). Small networks and short runs, so they stay fast.

The idea: make sensor readings from the EXACT solution with a known alpha, hide alpha, and check that
training finds it again from a wrong starting guess. If the code, the loss or the sign of a derivative
is wrong, the recovered alpha ends up far from the truth.
"""
import math

import pytest
import torch
import yaml

from ml import collocation
from ml.inverse import (DEFAULT_WEIGHTS, evaluate, inverse_loss, make_synthetic_readings, train_inverse)
from ml.models.network import TemperatureNet
from ml.physics.loss import ExactSolutionModel
from ml.sensors import load_sensors, true_alpha



# Clean readings can be trusted strongly, so the data term gets weight 10 here. The default (1) is for noisy data.
CLEAN = {"data": 10.0}


def _cfg():
    from ml.inverse import CONFIG
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["model"] = {"width": 32, "depth": 3}          # small and fast
    return cfg


@pytest.fixture(scope="module")
def points():
    return collocation.to_torch(collocation.generate(512, 128, 128, "sobol", 0))


def test_synthetic_readings_come_from_the_exact_solution():
    x, T = make_synthetic_readings(0.05, n_sensors=5, n_times=7)
    assert x.shape == (35, 4) and T.shape == (35, 1)
    assert torch.allclose(T, ExactSolutionModel(0.05)(x))
    assert x[:, :3].min() >= 0.1 and x[:, :3].max() <= 0.9 and x[:, 3].max() == 1.0


def test_noise_has_the_requested_size():
    x, clean = make_synthetic_readings(0.05, noise=0.0)
    _, noisy = make_synthetic_readings(0.05, noise=0.03)
    assert (noisy - clean).std().item() == pytest.approx(0.03, rel=0.15)


def test_alpha_is_the_true_one_at_the_exact_solution(points):
    """With the exact solution as the model, the loss is ~0 only for the TRUE alpha."""
    x, T = make_synthetic_readings(0.05)
    model = ExactSolutionModel(0.05)
    pts = {k: v.double() for k, v in points.items()}
    def loss_for(a):
        la = torch.nn.Parameter(torch.tensor(math.log(a), dtype=torch.float64))
        return float(inverse_loss(model.double(), la, pts, x.double(), T.double(), DEFAULT_WEIGHTS)[0].detach())
    assert loss_for(0.05) < 1e-10      # ~0 (float rounding only)
    assert loss_for(0.03) > 1e-5 and loss_for(0.08) > 1e-5


def test_gradient_reaches_alpha(points):
    x, T = make_synthetic_readings(0.05)
    torch.manual_seed(0)
    la = torch.nn.Parameter(torch.tensor(math.log(0.1)))
    total, parts = inverse_loss(TemperatureNet(width=16, depth=2), la, points, x, T, DEFAULT_WEIGHTS)
    total.backward()
    assert la.grad is not None and torch.isfinite(la.grad) and la.grad.abs() > 0
    assert parts["alpha"] == pytest.approx(0.1, rel=1e-5)


@pytest.mark.parametrize("start", [0.02, 0.2])
def test_recovers_alpha_from_clean_data(points, start):
    """Wrong start (2.5 times too small, or 4 times too big): alpha must come back near 0.05."""
    x, T = make_synthetic_readings(0.05)
    model, log_alpha, hist = train_inverse(_cfg(), points, x, T, alpha0=start, steps=1500, seed=0, weights=CLEAN, verbose=False)
    est = float(log_alpha.detach().exp())
    assert abs(est - 0.05) / 0.05 < 0.12, est
    assert hist[0]["alpha"] == pytest.approx(start, rel=1e-3) and hist[-1]["step"] == 1500


def test_a_different_hidden_alpha_is_found_too(points):
    """Guards against a solver that just returns 0.05: hide alpha = 0.08."""
    x, T = make_synthetic_readings(0.08)
    _, log_alpha, _ = train_inverse(_cfg(), points, x, T, alpha0=0.03, steps=1500, seed=0, weights=CLEAN, verbose=False)
    assert abs(float(log_alpha.detach().exp()) - 0.08) / 0.08 < 0.15


@pytest.mark.parametrize("start", [0.001, 1.0])
def test_far_off_starts_still_recover_alpha(points, start):
    # Review by Soujanya (docs/inverse_review.md): 50 times too small and 20 times too big both end near 0.047.
    x, T = make_synthetic_readings(0.05)
    _, log_alpha, _ = train_inverse(_cfg(), points, x, T, alpha0=start, steps=1500, seed=0, weights=CLEAN, verbose=False)
    assert abs(float(log_alpha.detach().exp()) - 0.05) / 0.05 < 0.12


@pytest.mark.parametrize("bad", [0.0, -0.05, float("nan"), float("inf")])
def test_invalid_start_value_is_rejected(points, bad):
    x, T = make_synthetic_readings(0.05)
    with pytest.raises(ValueError, match="alpha0"):
        train_inverse(_cfg(), points, x, T, alpha0=bad, steps=5, verbose=False)


def test_nan_reading_stops_training_with_a_clear_message(points):
    x, T = make_synthetic_readings(0.05)
    T[3] = float("nan")
    with pytest.raises(FloatingPointError, match="NaN"):
        train_inverse(_cfg(), points, x, T, steps=5, verbose=False)


def test_misspelled_weight_name_is_rejected(points):
    x, T = make_synthetic_readings(0.05)
    with pytest.raises(ValueError, match="unknown loss weight"):
        train_inverse(_cfg(), points, x, T, steps=5, weights={"dat": 10}, verbose=False)


def test_without_the_data_term_alpha_is_not_recovered(points):
    # Only the data says how fast the heat decays. With weight 0 alpha drifts away from 0.05.
    x, T = make_synthetic_readings(0.05)
    _, log_alpha, _ = train_inverse(_cfg(), points, x, T, alpha0=0.02, steps=1500, seed=0,
                                    weights={**CLEAN, "data": 0.0}, verbose=False)
    assert abs(float(log_alpha.detach().exp()) - 0.05) / 0.05 > 0.3


def test_evaluate_reports_alpha_error():
    out = evaluate(ExactSolutionModel(0.05), alpha_est=0.045, alpha_true=0.05, n=2000)
    assert out["alpha_rel_error"] == pytest.approx(0.1) and out["field_rel_l2"] < 1e-6


def test_true_alpha_is_not_needed_for_training_inputs():
    """The sensor file the solver reads must not contain the answer."""
    data = load_sensors()
    assert data.xyzt.shape[1] == 4 and data.T.shape[1] == 1
    assert 0.0 < true_alpha() < 1.0          # only used for scoring