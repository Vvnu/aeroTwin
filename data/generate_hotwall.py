"""Hot-wall reference solution (Week 2, Day 2).

A harder test than the smooth sin-sin-sin mode: the cube starts cold (T = 0) and one
face, x = 1, is held hot (T = 1) while the other five faces stay at T = 0. Heat flows in
from the hot wall. There is no exact formula for this case, so the finite difference
solver (solver/heat_fd.py) is the reference.

Conventions match ml/config.yaml: unit cube, t in [0, 1], alpha = 0.05, non-dimensional.

The explicit (FTCS) scheme is used on purpose. With r = alpha*dt*(1/dx^2+1/dy^2+1/dz^2) <= 1/2
every new value is a weighted average of old neighbours with non-negative weights, so the
discrete maximum principle holds exactly: 0 <= T <= 1 everywhere, always. (Crank-Nicolson is
more accurate in time but can overshoot near the sharp initial jump at the hot wall.)

Run from the repository root:  python data/generate_hotwall.py
Output: data/reference_hotwall.npz   (x, y, z, t, u[t, x, y, z], alpha, t_hot, t_cold, hot_face)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.heat_fd import solve_heat_3d  # noqa: E402

OUT = Path(__file__).resolve().parent / "reference_hotwall.npz"

ALPHA = 0.05
T_HOT = 1.0
T_COLD = 0.0
T_END = 1.0
GRID_N = 21  # same grid as data/reference_field.npz
N_SAVE = 21  # every 0.05 in time, same as data/reference_field.npz
DT = 0.005   # r = alpha*dt*(3/dx^2) = 0.3 <= 1/2 (stable) and 200 steps, so snapshots fall exactly on 0.05, 0.10, ...


def hot_wall_bc(T_hot: float = T_HOT):
    """Dirichlet values: T_hot on the face x = 1, 0 on the other five faces.

    The border of the hot face (where it meets a cold face) counts as cold, so the cold faces
    are exactly 0 everywhere, including their edges.
    """
    def bc(X, Y, Z, t):
        on_hot_face = (X == 1.0) & (Y > 0.0) & (Y < 1.0) & (Z > 0.0) & (Z < 1.0)
        return np.where(on_hot_face, T_hot, 0.0)

    return bc


def solve(n: int = GRID_N, alpha: float = ALPHA, T_hot: float = T_HOT, t_end: float = T_END,
          n_save: int = N_SAVE, scheme: str = "ftcs", dt: float | None = DT):
    """Finite difference solution on an n x n x n grid."""
    return solve_heat_3d(
        alpha, lambda X, Y, Z: np.zeros_like(X), t_end,
        nx=n, ny=n, nz=n, bc=hot_wall_bc(T_hot), scheme=scheme, dt=dt, n_save=n_save,
    )


def save(res, path: Path = OUT, T_hot: float = T_HOT) -> Path:
    np.savez_compressed(
        path, x=res.x, y=res.y, z=res.z, t=res.t, u=res.u.astype(np.float32),
        alpha=res.alpha, t_hot=T_hot, t_cold=T_COLD, hot_face="x=1",
    )
    return path


def main() -> None:
    res = solve()
    path = save(res)
    mid = len(res.y) // 2
    print(f"wrote {path.name}: grid {len(res.x)}^3, {len(res.t)} times, dt={res.dt:.2e}, scheme={res.scheme}")
    print(f"  T range over all times: [{res.u.min():.4f}, {res.u.max():.4f}]  (must stay in [0, {T_HOT}])")
    print(f"  centre line y=z=0.5 at t=1: x=0.9 -> {res.u[-1, -4, mid, mid]:.3f}, "
          f"x=0.5 -> {res.u[-1, len(res.x) // 2, mid, mid]:.3f}")


if __name__ == "__main__":
    main()
