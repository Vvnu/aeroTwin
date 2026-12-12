import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.heat_fd import (  # noqa: E402
    exact_sine_mode,
    exact_sine_mode_3d,
    solve_heat_2d,
    solve_heat_3d,
    stable_dt_ftcs,
    stable_dt_ftcs_3d,
)

ALPHA = 0.05
T_END = 0.5


def _run(n, scheme="ftcs", dt=None):
    res = solve_heat_2d(
        ALPHA, lambda X, Y: exact_sine_mode(X, Y, 0.0, ALPHA), T_END,
        nx=n, ny=n, scheme=scheme, dt=dt,
    )
    X, Y = np.meshgrid(res.x, res.y, indexing="ij")
    return res, np.abs(res.u[-1] - exact_sine_mode(X, Y, T_END, ALPHA)).max()


@pytest.mark.parametrize("scheme", ["ftcs", "cn"])
def test_matches_exact_solution(scheme):
    _, err = _run(41, scheme)
    assert err < 2e-3


def test_ftcs_second_order_in_space():
    # dt ~ dx^2 automatically via the stability-based default
    errs = [_run(n)[1] for n in (11, 21, 41)]
    rates = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(r > 1.8 for r in rates), rates


def test_cn_second_order_with_large_dt():
    # dt ~ dx so that time error also shrinks at 2nd order
    errs = []
    for n in (11, 21, 41):
        dt = 0.5 / (n - 1)
        errs.append(_run(n, "cn", dt=dt)[1])
    rates = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(r > 1.8 for r in rates), rates


def test_ftcs_rejects_unstable_dt():
    with pytest.raises(ValueError, match="unstable"):
        _run(41, "ftcs", dt=10 * stable_dt_ftcs(ALPHA, 1 / 40, 1 / 40))


def test_cn_stable_with_huge_dt():
    res, err = _run(41, "cn", dt=0.25)
    assert np.isfinite(res.u).all()
    assert err < 5e-2


def test_maximum_principle_and_decay():
    res, _ = _run(31)
    peaks = res.u.reshape(len(res.t), -1).max(axis=1)
    assert peaks[0] <= 1 + 1e-12
    assert np.all(np.diff(peaks) < 0)
    assert res.u.min() > -1e-10  # no undershoot with this smooth data


def test_boundary_values_enforced():
    res = solve_heat_2d(0.1, lambda X, Y: np.zeros_like(X), 0.2, nx=21, ny=21, bc=5.0)
    u = res.u[-1]
    assert np.allclose(u[0, :], 5.0) and np.allclose(u[:, -1], 5.0)
    assert u[10, 10] > 0  # heat diffused inward


def test_steady_state_linear_profile():
    # u(0)=0, u(1)=1 in x, insulated-like linear solution is stationary
    g = lambda X, Y, t: X
    res = solve_heat_2d(0.5, lambda X, Y: X, 0.1, nx=21, ny=21, bc=g, scheme="cn")
    X, _ = np.meshgrid(res.x, res.y, indexing="ij")
    assert np.abs(res.u[-1] - X).max() < 1e-10


def test_interpolate_returns_values():
    res, _ = _run(31)
    val = res.interpolate([0.5], [0.5], [0.25])[0]
    assert abs(val - exact_sine_mode(0.5, 0.5, 0.25, ALPHA)) < 5e-3


# ------------------------------------------------------------------------- 3D
def _run3(n, scheme="ftcs", dt=None, t_end=0.2):
    res = solve_heat_3d(
        ALPHA, lambda X, Y, Z: exact_sine_mode_3d(X, Y, Z, 0.0, ALPHA), t_end,
        nx=n, ny=n, nz=n, scheme=scheme, dt=dt,
    )
    X, Y, Z = np.meshgrid(res.x, res.y, res.z, indexing="ij")
    return res, np.abs(res.u[-1] - exact_sine_mode_3d(X, Y, Z, t_end, ALPHA)).max()


@pytest.mark.parametrize("scheme", ["ftcs", "cn"])
def test_3d_matches_exact_solution(scheme):
    _, err = _run3(21, scheme)
    assert err < 2e-3


def test_3d_ftcs_second_order_in_space():
    errs = [_run3(n)[1] for n in (11, 21, 41)]
    rates = [np.log2(errs[i] / errs[i + 1]) for i in range(2)]
    assert all(r > 1.8 for r in rates), rates


def test_3d_stability_limit_is_one_sixth_for_equal_spacing():
    dx = 1 / 20
    # safety=1 gives the exact limit: alpha*dt/dx^2 = 1/6
    assert stable_dt_ftcs_3d(ALPHA, dx, dx, dx, safety=1.0) == pytest.approx(dx**2 / (6 * ALPHA))


def test_3d_ftcs_rejects_unstable_dt():
    with pytest.raises(ValueError, match="unstable"):
        _run3(21, "ftcs", dt=10 * stable_dt_ftcs_3d(ALPHA, 1 / 20, 1 / 20, 1 / 20))


def test_3d_cn_stable_with_large_dt():
    res, err = _run3(15, "cn", dt=0.05)
    assert np.isfinite(res.u).all()
    assert err < 5e-2


def test_3d_maximum_principle_and_decay():
    res, _ = _run3(15)
    peaks = res.u.reshape(len(res.t), -1).max(axis=1)
    assert peaks[0] <= 1 + 1e-12
    assert np.all(np.diff(peaks) < 0)
    assert res.u.min() > -1e-10


def test_3d_boundary_values_enforced():
    res = solve_heat_3d(0.1, lambda X, Y, Z: np.zeros_like(X), 0.1, nx=11, ny=11, nz=11, bc=5.0)
    u = res.u[-1]
    assert np.allclose(u[0], 5.0) and np.allclose(u[:, :, -1], 5.0)
    assert u[5, 5, 5] > 0  # heat diffused inward


def test_3d_interpolate_returns_values():
    res, _ = _run3(15)
    val = res.interpolate([0.5], [0.5], [0.5], [0.1])[0]
    assert abs(val - exact_sine_mode_3d(0.5, 0.5, 0.5, 0.1, ALPHA)) < 5e-3