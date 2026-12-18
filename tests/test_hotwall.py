"""Tests for the hot-wall finite difference reference (data/generate_hotwall.py).

There is no exact formula for this case, so the tests check properties that any correct
solution must have: the maximum principle, monotone heating, symmetry, correct boundary
values, convergence under grid refinement and agreement between two different schemes.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.generate_hotwall import ALPHA, T_HOT, save, solve  # noqa: E402

TOL = 1e-12


@pytest.fixture(scope="module")
def res():
    return solve(n=21, n_save=11)


def test_maximum_principle(res):
    # With zero start and boundary values in [0, T_hot] the temperature can never leave [0, T_hot].
    assert res.u.min() >= -TOL
    assert res.u.max() <= T_HOT + TOL


def test_boundary_and_initial_values(res):
    u = res.u
    assert np.all(u[:, -1, 1:-1, 1:-1] == T_HOT)                # hot face x = 1 (its interior)
    assert np.all(u[:, 0] == 0)                                 # cold face x = 0
    assert np.all(u[:, :, 0] == 0) and np.all(u[:, :, -1] == 0)  # cold faces y = 0, y = 1
    assert np.all(u[:, :, :, 0] == 0) and np.all(u[:, :, :, -1] == 0)  # cold faces z = 0, z = 1
    assert np.all(u[0, :-1] == 0)                               # cold start everywhere except the hot face


def test_snapshots_fall_on_multiples_of_0_05(res):
    full = solve(n=21)
    assert np.allclose(full.t, np.arange(21) * 0.05)


def test_inside_heats_up_monotonically_in_time(res):
    # Starting cold with a hot wall, no point may ever cool down.
    assert np.all(np.diff(res.u, axis=0) >= -TOL)
    total_heat = res.u.sum(axis=(1, 2, 3))
    assert np.all(np.diff(total_heat) > 0)


def test_temperature_falls_with_distance_from_hot_wall(res):
    mid = len(res.y) // 2
    line = res.u[-1, :, mid, mid]
    assert np.all(np.diff(line) > 0)  # rises towards the hot face at x = 1


def test_symmetry_in_y_and_z(res):
    u = res.u
    assert np.allclose(u, u[:, :, ::-1, :], atol=1e-12)          # y -> 1 - y
    assert np.allclose(u, u[:, :, :, ::-1], atol=1e-12)          # z -> 1 - z
    assert np.allclose(u, u.transpose(0, 1, 3, 2), atol=1e-12)   # swap y and z


def test_grid_refinement_converges():
    # The solution at a few interior points must settle as the grid is refined.
    pts = [(0.75, 0.5, 0.5), (0.5, 0.5, 0.5), (0.7, 0.3, 0.6)]
    vals = {}
    for n in (11, 21, 41):
        r = solve(n=n, n_save=11, dt=None)  # let the solver pick a stable step for each grid
        vals[n] = np.array([r.interpolate(*p, 0.5)[0] for p in pts])
    coarse = np.abs(vals[11] - vals[41]).max()
    medium = np.abs(vals[21] - vals[41]).max()
    assert medium < coarse            # refining gets closer to the finest grid
    assert medium < 0.02              # and is already close at 21 points


def test_two_schemes_agree():
    a = solve(n=21, n_save=11, scheme="ftcs")
    b = solve(n=21, n_save=11, scheme="cn", dt=0.005)
    # compare after the sharp start-up transient has smoothed out (t >= 0.3)
    assert np.abs(a.u[3:] - b.u[3:]).max() < 0.03


def test_save_round_trip(res, tmp_path):
    path = save(res, tmp_path / "hot.npz")
    f = np.load(path)
    assert f["u"].shape == res.u.shape and f["u"].dtype == np.float32
    assert float(f["alpha"]) == ALPHA and float(f["t_hot"]) == T_HOT
    assert str(f["hot_face"]) == "x=1"
    assert np.allclose(f["u"], res.u, atol=1e-6)
