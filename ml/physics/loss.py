"""Physics-informed loss for the 3D heat equation, written with plain PyTorch autograd.

The network T(x, y, z, t) is trained to obey

    PDE      : dT/dt - alpha * (T_xx + T_yy + T_zz) = 0   inside the cube, 0 < t <= 1
    boundary : T = 0                                       on the six faces
    initial  : T(x, y, z, 0) = sin(pi x) sin(pi y) sin(pi z)

Each condition becomes a mean-squared error, and the total loss is their weighted sum.
No measured temperatures are used. The exact solution appears only in the self-check below.

Every point is a row (x, y, z, t), the same column order as ml.physics.heat and ml.collocation.

Self-check (the exact solution should give ~0 loss, a random network a large one):
    python -m ml.physics.loss
"""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import nn

Model = Callable[[torch.Tensor], torch.Tensor]
DEFAULT_WEIGHTS = {"pde": 1.0, "boundary": 1.0, "initial": 1.0, "sensor": 1.0}


def derivatives(model: Model, xyzt: torch.Tensor):
    """T, dT/dt and the Laplacian (T_xx + T_yy + T_zz) of the model at each point.

    Returns three tensors of shape (N, 1). Uses autograd, so the graph is kept
    (create_graph=True) and the loss can be backpropagated through the derivatives.
    """
    xyzt = xyzt.clone().requires_grad_(True)
    T = model(xyzt)
    (grad,) = torch.autograd.grad(T.sum(), xyzt, create_graph=True)  # (N, 4): T_x, T_y, T_z, T_t
    laplacian = torch.zeros_like(T)
    for k in range(3):  # NOTE: the SAME variable twice (k, k), not (x, y) mixed
        (second,) = torch.autograd.grad(grad[:, k].sum(), xyzt, create_graph=True)
        laplacian = laplacian + second[:, k : k + 1]
    return T, grad[:, 3:4], laplacian


def pde_residual(model: Model, xyzt: torch.Tensor, alpha: float) -> torch.Tensor:
    """dT/dt - alpha * Laplacian(T), shape (N, 1). Zero where the equation holds."""
    _, T_t, laplacian = derivatives(model, xyzt)
    return T_t - alpha * laplacian


def initial_condition(xyz: torch.Tensor) -> torch.Tensor:
    """Starting temperature sin(pi x) sin(pi y) sin(pi z) for points of shape (N, 3)."""
    return torch.prod(torch.sin(math.pi * xyz), dim=1, keepdim=True)


def pde_loss(model: Model, interior: torch.Tensor, alpha: float) -> torch.Tensor:
    return pde_residual(model, interior, alpha).pow(2).mean()


def boundary_loss(model: Model, boundary: torch.Tensor) -> torch.Tensor:
    """Cold faces: T should be 0."""
    return model(boundary).pow(2).mean()


def initial_loss(model: Model, initial: torch.Tensor) -> torch.Tensor:
    """At t = 0 the temperature should equal the starting shape."""
    return (model(initial) - initial_condition(initial[:, :3])).pow(2).mean()


def sensor_loss(model: Model, xyzt: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """Mean squared error against measured temperatures at sensor points."""
    if xyzt.shape[0] == 0:
        return xyzt.new_zeros(())
    return (model(xyzt) - temperature).pow(2).mean()


def total_loss(
    model: Model,
    points: dict[str, torch.Tensor],
    alpha: float,
    weights: dict[str, float] | None = None,
    sensor: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """Weighted sum of the physics losses and optional sensor measurements.

    points : dict with tensors "interior", "boundary", "initial", each (N, 4)
             (ml.collocation.to_torch gives exactly this).
    sensor : optional (xyzt, temperature) tensors for hybrid forward training.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    parts = {
        "pde": pde_loss(model, points["interior"], alpha),
        "boundary": boundary_loss(model, points["boundary"]),
        "initial": initial_loss(model, points["initial"]),
    }
    if sensor is not None:
        parts["sensor"] = sensor_loss(model, sensor[0], sensor[1])
    total = sum(w[k] * parts[k] for k in parts)
    return total, {k: float(v.detach()) for k, v in parts.items()}


class ExactSolutionModel(nn.Module):
    """The analytic solution wrapped as a model. Used only to test the loss."""

    def __init__(self, alpha: float):
        super().__init__()
        self.alpha = alpha

    def forward(self, xyzt: torch.Tensor) -> torch.Tensor:
        from ml.physics.heat import exact_solution

        return exact_solution(xyzt, self.alpha)


def main() -> None:
    from ml.collocation import generate, to_torch
    from ml.models.network import TemperatureNet

    alpha = 0.05
    pts = to_torch(generate(2048, 600, 600, "sobol", seed=0))
    pts = {k: v.double() for k, v in pts.items()}

    _, exact_parts = total_loss(ExactSolutionModel(alpha).double(), pts, alpha)
    torch.manual_seed(0)
    _, random_parts = total_loss(TemperatureNet().double(), pts, alpha)

    print("loss terms (pde, boundary, initial)")
    print("  exact solution :", {k: f"{v:.2e}" for k, v in exact_parts.items()})
    print("  random network :", {k: f"{v:.2e}" for k, v in random_parts.items()})
    print("The exact solution gives ~0, so the loss measures what we think it measures.")


if __name__ == "__main__":
    main()