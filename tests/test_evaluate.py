import torch

from ml.evaluate import moving_average, pde_residual
from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution, sample_points
from ml.train import train

CFG = {"seed": 0, "alpha": 0.05, "model": {"width": 8, "depth": 2},
       "train": {"steps": 5, "batch_size": 16, "lr": 0.001}}


def test_exact_solution_has_zero_residual():
    pts = sample_points(100).double()
    res = pde_residual(lambda p: exact_solution(p, 0.05), pts, 0.05)
    assert res.abs().max() < 1e-8


def test_untrained_network_breaks_the_heat_equation():
    res = pde_residual(TemperatureNet(8, 2), sample_points(100), 0.05)
    assert res.abs().mean() > 1e-4


def test_train_returns_one_loss_per_step():
    model, losses = train(CFG, steps=7, verbose=False)
    assert len(losses) == 7 and all(l >= 0 for l in losses)


def test_moving_average_length():
    assert len(moving_average([1.0] * 10, 4)) == 7