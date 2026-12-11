"""3D transient heat equation on the unit cube.

    dT/dt = alpha * (T_xx + T_yy + T_zz)

With T = 0 on all faces, the function below satisfies it exactly,
so it can be used to check any model we train.
"""
import math

import torch


def exact_solution(xyzt: torch.Tensor, alpha: float) -> torch.Tensor:
    """Input shape (N, 4) as x, y, z, t. Output shape (N, 1)."""
    x, y, z, t = xyzt.split(1, dim=1)
    decay = torch.exp(-3 * math.pi**2 * alpha * t)
    return decay * torch.sin(math.pi * x) * torch.sin(math.pi * y) * torch.sin(math.pi * z)


def sample_points(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Uniform random (x, y, z, t) points in [0, 1]^4."""
    return torch.rand(n, 4, generator=generator)


def sample_boundary(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random points on the six faces of the cube, at random times."""
    points = sample_points(n, generator)
    axis = torch.randint(0, 3, (n,), generator=generator)  # which of x, y, z
    side = torch.randint(0, 2, (n,), generator=generator).float()  # face at 0 or 1
    points[torch.arange(n), axis] = side
    return points


def sample_initial(n: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random points inside the cube at t = 0."""
    points = sample_points(n, generator)
    points[:, 3] = 0.0
    return points