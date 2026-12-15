import numpy as np
import pytest

from ml.collocation import FACES, discrepancy, generate, load, save

N_INT, N_BND, N_INI = 1024, 600, 256


@pytest.fixture(params=["random", "sobol"])
def pts(request):
    return generate(N_INT, N_BND, N_INI, method=request.param, seed=3)


def test_counts_and_shapes(pts):
    assert pts["interior"].shape == (N_INT, 4)
    assert pts["boundary"].shape == (N_BND, 4)
    assert pts["boundary_face"].shape == (N_BND,)
    assert pts["initial"].shape == (N_INI, 4)


def test_interior_is_strictly_inside_cube_and_after_t0(pts):
    xyz, t = pts["interior"][:, :3], pts["interior"][:, 3]
    assert (xyz > 0).all() and (xyz < 1).all()
    assert (t > 0).all() and (t <= 1).all()


def test_boundary_points_lie_on_a_face(pts):
    b = pts["boundary"]
    xyz = b[:, :3]
    assert ((xyz == 0) | (xyz == 1)).any(axis=1).all()
    # the recorded face agrees with the coordinates
    for face, (axis, side) in enumerate(FACES):
        on_face = b[pts["boundary_face"] == face]
        assert (on_face[:, axis] == side).all()
    assert (b[:, 3] >= 0).all() and (b[:, 3] <= 1).all()
    assert (b >= 0).all() and (b <= 1).all()


def test_boundary_covers_all_six_faces_evenly(pts):
    counts = np.bincount(pts["boundary_face"], minlength=6)
    assert (counts > 0).all()
    assert counts.max() - counts.min() <= 1


def test_initial_points_are_at_time_zero_inside_cube(pts):
    i = pts["initial"]
    assert (i[:, 3] == 0).all()
    assert (i[:, :3] > 0).all() and (i[:, :3] < 1).all()


@pytest.mark.parametrize("method", ["random", "sobol"])
def test_same_seed_reproduces_and_different_seed_differs(method):
    a = generate(64, 60, 32, method=method, seed=7)
    b = generate(64, 60, 32, method=method, seed=7)
    c = generate(64, 60, 32, method=method, seed=8)
    for k in ("interior", "boundary", "initial"):
        assert np.array_equal(a[k], b[k])
        assert not np.array_equal(a[k], c[k])


def test_changing_one_count_does_not_shift_other_groups():
    a = generate(64, 60, 32, seed=1)
    b = generate(128, 60, 32, seed=1)
    assert np.array_equal(a["boundary"], b["boundary"])
    assert np.array_equal(a["initial"], b["initial"])


def test_sobol_fills_space_more_evenly_than_random():
    r = generate(1024, 0, 0, method="random", seed=0)["interior"]
    s = generate(1024, 0, 0, method="sobol", seed=0)["interior"]
    assert discrepancy(s) < discrepancy(r) / 10


def test_zero_counts_are_allowed():
    p = generate(0, 0, 0)
    assert p["interior"].shape == (0, 4) and p["boundary"].shape == (0, 4)


def test_boundary_count_not_divisible_by_six():
    p = generate(8, 13, 8)
    assert p["boundary"].shape == (13, 4)
    assert np.bincount(p["boundary_face"], minlength=6).tolist() == [3, 2, 2, 2, 2, 2]


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        generate(8, 8, 8, method="grid")
    with pytest.raises(ValueError):
        generate(-1, 8, 8)


def test_save_and_load_round_trip(tmp_path):
    p = generate(64, 60, 32, method="sobol", seed=5)
    path = save(p, tmp_path / "sub" / "collocation.npz", "sobol", 5)
    q = load(path)
    for k in ("interior", "boundary", "boundary_face", "initial"):
        assert np.array_equal(p[k], q[k])
    assert q["method"] == "sobol" and q["seed"] == 5


def test_command_line_writes_file(tmp_path, monkeypatch):
    import sys

    from ml import collocation

    out = tmp_path / "c.npz"
    monkeypatch.setattr(sys, "argv", ["collocation", "--n-interior", "16", "--n-boundary", "12",
                                      "--n-initial", "8", "--method", "random", "--out", str(out)])
    collocation.main()
    assert load(out)["interior"].shape == (16, 4)


def test_exact_solution_vanishes_on_boundary_points(pts):
    # same formula as ml.physics.heat.exact_solution, written in numpy so no torch is needed
    x, y, z, t = pts["boundary"].T
    u = np.exp(-3 * np.pi**2 * 0.05 * t) * np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
    assert np.abs(u).max() < 1e-12
