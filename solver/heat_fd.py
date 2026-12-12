"""Finite difference solver for the 2D and 3D heat equation.

    u_t = alpha * (u_xx + u_yy)   on [0, Lx] x [0, Ly]

Dirichlet boundary conditions, two schemes:
    * "ftcs": explicit, first order in time, conditionally stable
    * "cn"  : Crank-Nicolson, second order in time, unconditionally stable

Arrays are indexed u[i, j] with i along x and j along y.
See docs/finite_difference_notes.md for the derivation.

solve_heat_2d is the 2D reference. solve_heat_3d is the 3D version used for the
turbine blade project, with arrays indexed u[i, j, k] (i along x, j along y, k along z).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

BC = Union[float, Callable[[np.ndarray, np.ndarray, float], np.ndarray]]


@dataclass
class HeatResult:
    x: np.ndarray          # (nx,)
    y: np.ndarray          # (ny,)
    t: np.ndarray          # (nt_saved,)
    u: np.ndarray          # (nt_saved, nx, ny)
    dt: float
    scheme: str
    alpha: float

    def interpolate(self, xs, ys, ts):
        """Linear interpolation of the saved solution at scattered (x, y, t)."""
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((self.t, self.x, self.y), self.u)
        pts = np.column_stack([np.atleast_1d(ts), np.atleast_1d(xs), np.atleast_1d(ys)])
        return f(pts)


def stable_dt_ftcs(alpha: float, dx: float, dy: float, safety: float = 0.9) -> float:
    """Largest stable FTCS time step (times a safety factor)."""
    return safety * 0.5 / (alpha * (1.0 / dx**2 + 1.0 / dy**2))


def _bc_values(bc: BC, X, Y, t):
    if callable(bc):
        return np.asarray(bc(X, Y, t), dtype=float)
    return np.full_like(X, float(bc))


def _apply_bc(u, bc: BC, X, Y, t):
    g = _bc_values(bc, X, Y, t)
    u[0, :], u[-1, :] = g[0, :], g[-1, :]
    u[:, 0], u[:, -1] = g[:, 0], g[:, -1]


def _laplacian_matrix(nx, ny, dx, dy):
    """5-point Laplacian on the interior nodes (Dirichlet, boundary excluded)."""
    mx, my = nx - 2, ny - 2
    Dx = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(mx, mx)) / dx**2
    Dy = sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(my, my)) / dy**2
    return (sp.kron(Dx, sp.identity(my)) + sp.kron(sp.identity(mx), Dy)).tocsc()


def _boundary_source(g, dx, dy):
    """Interior contribution of boundary values to the Laplacian: b = L_boundary @ g."""
    b = np.zeros((g.shape[0] - 2, g.shape[1] - 2))
    b[0, :] += g[0, 1:-1] / dx**2
    b[-1, :] += g[-1, 1:-1] / dx**2
    b[:, 0] += g[1:-1, 0] / dy**2
    b[:, -1] += g[1:-1, -1] / dy**2
    return b


def solve_heat_2d(
    alpha: float,
    u0: Callable[[np.ndarray, np.ndarray], np.ndarray],
    t_end: float,
    nx: int = 51,
    ny: int = 51,
    Lx: float = 1.0,
    Ly: float = 1.0,
    bc: BC = 0.0,
    dt: float | None = None,
    scheme: str = "ftcs",
    n_save: int = 21,
) -> HeatResult:
    """Solve u_t = alpha * Laplacian(u) up to t_end.

    Parameters
    ----------
    u0 : callable(X, Y) -> initial temperature on the meshgrid
    bc : float or callable(X, Y, t) giving Dirichlet values (only the boundary is used)
    dt : time step. Default: 90% of the FTCS limit (also used for CN).
    n_save : number of snapshots saved, evenly spaced in time including t=0 and t_end.
    """
    if scheme not in ("ftcs", "cn"):
        raise ValueError("scheme must be 'ftcs' or 'cn'")
    if alpha <= 0 or t_end <= 0:
        raise ValueError("alpha and t_end must be positive")

    x = np.linspace(0.0, Lx, nx)
    y = np.linspace(0.0, Ly, ny)
    dx, dy = x[1] - x[0], y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    if dt is None:
        dt = stable_dt_ftcs(alpha, dx, dy)
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps  # land exactly on t_end

    if scheme == "ftcs":
        limit = 0.5 / (alpha * (1.0 / dx**2 + 1.0 / dy**2))
        if dt > limit * (1 + 1e-12):
            raise ValueError(
                f"FTCS unstable: dt={dt:.3e} exceeds limit {limit:.3e}. "
                "Reduce dt or use scheme='cn'."
            )

    u = np.asarray(u0(X, Y), dtype=float).copy()
    _apply_bc(u, bc, X, Y, 0.0)

    save_steps = set(np.unique(np.linspace(0, n_steps, n_save).round().astype(int)))
    times, snaps = [0.0], [u.copy()]

    if scheme == "cn":
        L = _laplacian_matrix(nx, ny, dx, dy)
        I = sp.identity(L.shape[0], format="csc")
        A = splu((I - 0.5 * dt * alpha * L).tocsc())
        B = (I + 0.5 * dt * alpha * L).tocsr()

    rx, ry = alpha * dt / dx**2, alpha * dt / dy**2
    for n in range(1, n_steps + 1):
        t_new = n * dt
        if scheme == "ftcs":
            un = u.copy()
            u[1:-1, 1:-1] = (
                un[1:-1, 1:-1]
                + rx * (un[2:, 1:-1] - 2 * un[1:-1, 1:-1] + un[:-2, 1:-1])
                + ry * (un[1:-1, 2:] - 2 * un[1:-1, 1:-1] + un[1:-1, :-2])
            )
            _apply_bc(u, bc, X, Y, t_new)
        else:
            g_old = u.copy()
            g_new = np.empty_like(u)
            _apply_bc(g_new, bc, X, Y, t_new)
            rhs = B @ u[1:-1, 1:-1].ravel()
            rhs += 0.5 * dt * alpha * (
                _boundary_source(g_old, dx, dy) + _boundary_source(g_new, dx, dy)
            ).ravel()
            u[1:-1, 1:-1] = A.solve(rhs).reshape(nx - 2, ny - 2)
            _apply_bc(u, bc, X, Y, t_new)

        if n in save_steps:
            times.append(t_new)
            snaps.append(u.copy())

    return HeatResult(x, y, np.array(times), np.array(snaps), dt, scheme, alpha)


# ---------------------------------------------------------------- exact solution
def exact_sine_mode(X, Y, t, alpha, Lx=1.0, Ly=1.0, m=1, n=1):
    """u = exp(-alpha*pi^2*(m^2/Lx^2 + n^2/Ly^2) t) sin(m pi x/Lx) sin(n pi y/Ly)."""
    k2 = (m * np.pi / Lx) ** 2 + (n * np.pi / Ly) ** 2
    return np.exp(-alpha * k2 * t) * np.sin(m * np.pi * X / Lx) * np.sin(n * np.pi * Y / Ly)



# ------------------------------------------------------------------------- 3D
BC3 = Union[float, Callable[[np.ndarray, np.ndarray, np.ndarray, float], np.ndarray]]


@dataclass
class HeatResult3D:
    x: np.ndarray          # (nx,)
    y: np.ndarray          # (ny,)
    z: np.ndarray          # (nz,)
    t: np.ndarray          # (nt_saved,)
    u: np.ndarray          # (nt_saved, nx, ny, nz)
    dt: float
    scheme: str
    alpha: float

    def interpolate(self, xs, ys, zs, ts):
        """Linear interpolation of the saved solution at scattered (x, y, z, t)."""
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator((self.t, self.x, self.y, self.z), self.u)
        pts = np.column_stack(
            [np.atleast_1d(ts), np.atleast_1d(xs), np.atleast_1d(ys), np.atleast_1d(zs)]
        )
        return f(pts)


def stable_dt_ftcs_3d(alpha: float, dx: float, dy: float, dz: float, safety: float = 0.9) -> float:
    """Largest stable 3D FTCS time step (times a safety factor).

    Stability needs rx + ry + rz <= 1/2, so for dx = dy = dz: alpha*dt/dx^2 <= 1/6.
    """
    return safety * 0.5 / (alpha * (1.0 / dx**2 + 1.0 / dy**2 + 1.0 / dz**2))


def _apply_bc_3d(u, bc: BC3, X, Y, Z, t):
    if callable(bc):
        g = np.asarray(bc(X, Y, Z, t), dtype=float)
    else:
        g = np.full_like(X, float(bc))
    u[0], u[-1] = g[0], g[-1]
    u[:, 0], u[:, -1] = g[:, 0], g[:, -1]
    u[:, :, 0], u[:, :, -1] = g[:, :, 0], g[:, :, -1]


def _laplacian_matrix_3d(nx, ny, nz, dx, dy, dz):
    """7-point Laplacian on the interior nodes (Dirichlet, boundary excluded)."""
    mx, my, mz = nx - 2, ny - 2, nz - 2

    def second_diff(m, h):
        return sp.diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(m, m)) / h**2

    Ix, Iy, Iz = sp.identity(mx), sp.identity(my), sp.identity(mz)
    L = (
        sp.kron(sp.kron(second_diff(mx, dx), Iy), Iz)
        + sp.kron(sp.kron(Ix, second_diff(my, dy)), Iz)
        + sp.kron(sp.kron(Ix, Iy), second_diff(mz, dz))
    )
    return L.tocsc()


def _boundary_source_3d(g, dx, dy, dz):
    """Interior contribution of boundary values to the Laplacian."""
    b = np.zeros((g.shape[0] - 2, g.shape[1] - 2, g.shape[2] - 2))
    b[0] += g[0, 1:-1, 1:-1] / dx**2
    b[-1] += g[-1, 1:-1, 1:-1] / dx**2
    b[:, 0] += g[1:-1, 0, 1:-1] / dy**2
    b[:, -1] += g[1:-1, -1, 1:-1] / dy**2
    b[:, :, 0] += g[1:-1, 1:-1, 0] / dz**2
    b[:, :, -1] += g[1:-1, 1:-1, -1] / dz**2
    return b


def solve_heat_3d(
    alpha: float,
    u0: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    t_end: float,
    nx: int = 21,
    ny: int = 21,
    nz: int = 21,
    Lx: float = 1.0,
    Ly: float = 1.0,
    Lz: float = 1.0,
    bc: BC3 = 0.0,
    dt: float | None = None,
    scheme: str = "ftcs",
    n_save: int = 11,
) -> HeatResult3D:
    """Solve u_t = alpha * Laplacian(u) in 3D up to t_end (Dirichlet boundaries).

    u0 : callable(X, Y, Z) -> initial temperature on the meshgrid
    bc : float or callable(X, Y, Z, t) giving Dirichlet values (only the boundary is used)
    dt : time step. Default: 90% of the FTCS limit (also used for CN).
    Crank-Nicolson uses a direct sparse solve, so keep the grid near 21 to 31 points per side.
    """
    if scheme not in ("ftcs", "cn"):
        raise ValueError("scheme must be 'ftcs' or 'cn'")
    if alpha <= 0 or t_end <= 0:
        raise ValueError("alpha and t_end must be positive")

    x = np.linspace(0.0, Lx, nx)
    y = np.linspace(0.0, Ly, ny)
    z = np.linspace(0.0, Lz, nz)
    dx, dy, dz = x[1] - x[0], y[1] - y[0], z[1] - z[0]
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")

    if dt is None:
        dt = stable_dt_ftcs_3d(alpha, dx, dy, dz)
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps  # land exactly on t_end

    if scheme == "ftcs":
        limit = 0.5 / (alpha * (1.0 / dx**2 + 1.0 / dy**2 + 1.0 / dz**2))
        if dt > limit * (1 + 1e-12):
            raise ValueError(
                f"FTCS unstable: dt={dt:.3e} exceeds limit {limit:.3e}. "
                "Reduce dt or use scheme='cn'."
            )

    u = np.asarray(u0(X, Y, Z), dtype=float).copy()
    _apply_bc_3d(u, bc, X, Y, Z, 0.0)

    save_steps = set(np.unique(np.linspace(0, n_steps, n_save).round().astype(int)))
    times, snaps = [0.0], [u.copy()]

    if scheme == "cn":
        L = _laplacian_matrix_3d(nx, ny, nz, dx, dy, dz)
        I = sp.identity(L.shape[0], format="csc")
        A = splu((I - 0.5 * dt * alpha * L).tocsc())
        B = (I + 0.5 * dt * alpha * L).tocsr()

    rx, ry, rz = alpha * dt / dx**2, alpha * dt / dy**2, alpha * dt / dz**2
    for n in range(1, n_steps + 1):
        t_new = n * dt
        if scheme == "ftcs":
            un = u.copy()
            c = un[1:-1, 1:-1, 1:-1]
            u[1:-1, 1:-1, 1:-1] = (
                c
                + rx * (un[2:, 1:-1, 1:-1] - 2 * c + un[:-2, 1:-1, 1:-1])
                + ry * (un[1:-1, 2:, 1:-1] - 2 * c + un[1:-1, :-2, 1:-1])
                + rz * (un[1:-1, 1:-1, 2:] - 2 * c + un[1:-1, 1:-1, :-2])
            )
            _apply_bc_3d(u, bc, X, Y, Z, t_new)
        else:
            g_old = u.copy()
            g_new = np.empty_like(u)
            _apply_bc_3d(g_new, bc, X, Y, Z, t_new)
            rhs = B @ u[1:-1, 1:-1, 1:-1].ravel()
            rhs += 0.5 * dt * alpha * (
                _boundary_source_3d(g_old, dx, dy, dz) + _boundary_source_3d(g_new, dx, dy, dz)
            ).ravel()
            u[1:-1, 1:-1, 1:-1] = A.solve(rhs).reshape(nx - 2, ny - 2, nz - 2)
            _apply_bc_3d(u, bc, X, Y, Z, t_new)

        if n in save_steps:
            times.append(t_new)
            snaps.append(u.copy())

    return HeatResult3D(x, y, z, np.array(times), np.array(snaps), dt, scheme, alpha)


def exact_sine_mode_3d(X, Y, Z, t, alpha, Lx=1.0, Ly=1.0, Lz=1.0, m=1, n=1, p=1):
    """u = exp(-alpha*pi^2*(m^2/Lx^2 + n^2/Ly^2 + p^2/Lz^2) t) sin(m pi x/Lx) sin(n pi y/Ly) sin(p pi z/Lz)."""
    k2 = (m * np.pi / Lx) ** 2 + (n * np.pi / Ly) ** 2 + (p * np.pi / Lz) ** 2
    return (
        np.exp(-alpha * k2 * t)
        * np.sin(m * np.pi * X / Lx)
        * np.sin(n * np.pi * Y / Ly)
        * np.sin(p * np.pi * Z / Lz)
    )


if __name__ == "__main__":
    res = solve_heat_2d(0.01, lambda X, Y: exact_sine_mode(X, Y, 0.0, 0.01), t_end=1.0)
    err = np.abs(res.u[-1] - exact_sine_mode(*np.meshgrid(res.x, res.y, indexing="ij"), 1.0, 0.01)).max()
    print(f"scheme={res.scheme} dt={res.dt:.2e} max error={err:.2e}")