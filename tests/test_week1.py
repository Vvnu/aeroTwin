import torch

from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution, sample_points


def test_model_output_shape():
    assert TemperatureNet()(sample_points(10)).shape == (10, 1)


def test_exact_solution_satisfies_heat_equation():
    alpha = 0.05
    p = sample_points(200).double().requires_grad_(True)
    T = exact_solution(p, alpha)
    grad = torch.autograd.grad(T.sum(), p, create_graph=True)[0]
    laplacian = sum(
        torch.autograd.grad(grad[:, i].sum(), p, create_graph=True)[0][:, i] for i in range(3)
    )
    residual = grad[:, 3] - alpha * laplacian
    assert residual.abs().max() < 1e-8


def test_boundary_is_zero():
    p = sample_points(50)
    p[:, 0] = 0.0
    assert exact_solution(p, 0.05).abs().max() < 1e-6
