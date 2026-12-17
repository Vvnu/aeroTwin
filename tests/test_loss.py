"""Tests for ml/physics/loss.py.

The key idea: a loss is only trustworthy if it gives ~0 on a function that is KNOWN to solve the
equation and a large value on one that does not. Two of the tests also pin down the derivative
code on polynomials whose derivatives can be done by hand (this catches a mixed-derivative bug
such as T_xx + T_xy + T_xz, which once slipped into the DeepXDE starter script).
"""
import math

import pytest
import torch
from torch import nn

from ml.collocation import generate, to_torch
from ml.models.network import TemperatureNet
from ml.physics import loss as L

ALPHA = 0.05


@pytest.fixture(scope="module")
def points():
    pts = to_torch(generate(512, 240, 240, "random", seed=1))
    return {k: v.double() for k, v in pts.items()}


class Poly(nn.Module):
    """T = x^2 + 2 y^2 + 3 z^2 + 5 t + x y.   Laplacian = 2 + 4 + 6 = 12, T_t = 5, T_xy = 1."""

    def forward(self, p):
        x, y, z, t = p.split(1, dim=1)
        return x**2 + 2 * y**2 + 3 * z**2 + 5 * t + x * y


def test_derivatives_match_hand_calculation(points):
    T, T_t, lap = L.derivatives(Poly(), points["interior"])
    assert torch.allclose(T_t, torch.full_like(T_t, 5.0))
    # 12, not 13 (which would mean the mixed term x*y leaked in)
    assert torch.allclose(lap, torch.full_like(lap, 12.0))


def test_residual_of_polynomial(points):
    r = L.pde_residual(Poly(), points["interior"], ALPHA)
    assert torch.allclose(r, torch.full_like(r, 5.0 - ALPHA * 12.0))


def test_exact_solution_has_zero_loss(points):
    model = L.ExactSolutionModel(ALPHA).double()
    total, parts = L.total_loss(model, points, ALPHA)
    assert parts["pde"] < 1e-20
    assert parts["boundary"] < 1e-20
    assert parts["initial"] < 1e-20
    assert float(total.detach()) < 1e-19


def test_wrong_alpha_is_detected(points):
    """The exact solution for alpha = 0.05 must NOT satisfy the equation with alpha = 0.5."""
    model = L.ExactSolutionModel(ALPHA).double()
    assert L.pde_loss(model, points["interior"], 0.5) > 1e-2


def test_wrong_decay_is_detected(points):
    """Right spatial shape but no decay in time: the PDE term must catch it, the initial term must not."""

    class NoDecay(nn.Module):
        def forward(self, p):
            return L.initial_condition(p[:, :3])

    assert L.pde_loss(NoDecay(), points["interior"], ALPHA) > 1e-3
    assert L.initial_loss(NoDecay(), points["initial"]) < 1e-20


def test_hot_boundary_is_detected(points):
    class Hot(nn.Module):
        def forward(self, p):
            return torch.ones(p.shape[0], 1, dtype=p.dtype)

    assert L.boundary_loss(Hot(), points["boundary"]) == pytest.approx(1.0)


def test_random_network_has_large_loss(points):
    torch.manual_seed(0)
    _, parts = L.total_loss(TemperatureNet().double(), points, ALPHA)
    assert all(v > 1e-3 for v in parts.values())


def test_weights_scale_each_term(points):
    torch.manual_seed(0)
    net = TemperatureNet().double()
    _, p = L.total_loss(net, points, ALPHA)
    total, _ = L.total_loss(net, points, ALPHA, {"pde": 2.0, "boundary": 0.5, "initial": 0.0})
    assert float(total.detach()) == pytest.approx(2.0 * p["pde"] + 0.5 * p["boundary"], rel=1e-9)


def test_does_not_modify_input_points(points):
    before = points["interior"].clone()
    L.total_loss(TemperatureNet().double(), points, ALPHA)
    assert torch.equal(points["interior"], before)
    assert not points["interior"].requires_grad


def test_gradients_reach_every_parameter(points):
    torch.manual_seed(0)
    net = TemperatureNet(width=16, depth=3).double()
    total, _ = L.total_loss(net, points, ALPHA)
    total.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_training_reduces_the_loss(points):
    """Sanity check only: 150 Adam steps on a small network must lower the loss clearly."""
    torch.manual_seed(0)
    net = TemperatureNet(width=24, depth=3).double()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    first = float(L.total_loss(net, points, ALPHA)[0].detach())
    for _ in range(150):
        opt.zero_grad()
        L.total_loss(net, points, ALPHA)[0].backward()
        opt.step()
    assert float(L.total_loss(net, points, ALPHA)[0].detach()) < 0.5 * first


def test_works_in_float32():
    pts = to_torch(generate(64, 30, 30, "sobol", seed=0))
    total, parts = L.total_loss(TemperatureNet(), pts, ALPHA)
    assert total.dtype == torch.float32 and math.isfinite(float(total.detach()))