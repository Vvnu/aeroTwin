"""Tests for ml/compare.py, using models whose right answer is known."""
import json
import sys

import numpy as np
import pytest
import torch

from ml import compare
from ml.models.network import TemperatureNet
from ml.physics import loss as L

REF_PATH = compare.DEFAULT_REFERENCE
ALPHA = 0.05
D = torch.float64


@pytest.fixture(scope="module")
def ref():
    """The real FD field, thinned out (every 4th time, every 2nd node) to keep the tests fast."""
    full = compare.load_reference(REF_PATH)
    return {
        "x": full["x"][::2], "y": full["y"][::2], "z": full["z"][::2], "t": full["t"][::4],
        "u": full["u"][::4, ::2, ::2, ::2], "alpha": full["alpha"],
    }


@pytest.fixture(scope="module")
def exact_out(ref):
    return compare.evaluate(L.ExactSolutionModel(ALPHA).double(), ref, dtype=D)


def test_reference_file_has_expected_shape():
    full = compare.load_reference(REF_PATH)
    assert full["u"].shape == (21, 21, 21, 21)
    assert full["alpha"] == ALPHA
    assert full["t"][0] == 0.0 and full["t"][-1] == 1.0


def test_exact_solution_matches_fd_field_and_has_zero_residual(ref, exact_out):
    # error = FD discretisation error only; residual = round-off only
    s = compare.summarise(exact_out, ref)
    assert s["max_abs_error"] < 2e-3
    assert s["relative_l2_error"] < 3e-3
    assert s["max_abs_residual"] < 1e-9


def test_random_network_gives_large_error_and_residual(ref, exact_out):
    torch.manual_seed(0)
    out = compare.evaluate(TemperatureNet().double(), ref, dtype=D)
    good, bad = compare.summarise(exact_out, ref), compare.summarise(out, ref)
    assert bad["relative_l2_error"] > 0.5
    assert bad["rms_residual"] > 100 * good["rms_residual"] + 1e-3


def test_constant_offset_shows_up_in_error_but_not_in_residual(ref):
    class Offset(L.ExactSolutionModel):
        def forward(self, p):
            return super().forward(p) + 0.1

    out = compare.evaluate(Offset(ALPHA).double(), ref, dtype=D)
    s = compare.summarise(out, ref)
    assert abs(s["mean_abs_error"] - 0.1) < 2e-3
    assert s["max_abs_residual"] < 1e-9  # adding a constant keeps the heat equation true


def test_residual_agrees_with_loss_py(ref):
    # compare.py has its own autograd code; it must agree with V's ml/physics/loss.py
    torch.manual_seed(1)
    model = TemperatureNet().double()
    pts = compare.grid_points(ref["x"][::4], ref["y"][::4], ref["z"][::4], 0.3, D)
    mine = compare.residual(model, pts, ALPHA)
    theirs = L.pde_residual(model, pts, ALPHA).detach().squeeze(1).numpy()
    assert np.allclose(mine, theirs, atol=1e-10)


def test_residual_matches_hand_calculation():
    class Poly(torch.nn.Module):  # T = x^2 + 2y^2 + 3z^2 + 5t + xy -> T_t = 5, Laplacian = 12
        def forward(self, p):
            x, y, z, t = p.split(1, dim=1)
            return x**2 + 2 * y**2 + 3 * z**2 + 5 * t + x * y

    pts = torch.rand(20, 4, dtype=D)
    r = compare.residual(Poly(), pts, ALPHA)
    assert np.allclose(r, 5.0 - ALPHA * 12.0)


def test_grid_points_order_and_time(ref):
    pts = compare.grid_points(ref["x"], ref["y"], ref["z"], 0.4)
    nx, ny, nz = len(ref["x"]), len(ref["y"]), len(ref["z"])
    assert pts.shape == (nx * ny * nz, 4)
    assert torch.all(pts[:, 3] == 0.4)
    # reshape(nx, ny, nz) must put x on axis 0
    assert torch.allclose(pts[:, 0].reshape(nx, ny, nz)[:, 0, 0].double(), torch.as_tensor(ref["x"]), atol=1e-6)


def test_infer_architecture_and_checkpoint_round_trip(tmp_path):
    model = TemperatureNet(width=24, depth=3)
    path = tmp_path / "m.pt"
    torch.save(model.state_dict(), path)
    assert compare.infer_architecture(model.state_dict()) == (24, 3)
    loaded = compare.load_model(path)
    x = torch.rand(5, 4)
    assert torch.allclose(model(x), loaded(x))


def test_infer_architecture_rejects_other_networks():
    with pytest.raises(ValueError):
        compare.infer_architecture(torch.nn.Linear(3, 3).state_dict())


def test_figures_are_written(ref, exact_out, tmp_path):
    err, res = compare.plot_all(exact_out, ref, "exact", tmp_path)
    for p in (err, res):
        assert p.exists() and p.stat().st_size > 5_000


def test_slices_and_times_snap_to_nearest_node():
    grid = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert compare._nearest(grid, 0.26) == 1
    assert compare._nearest(grid, 0.52) == 2
    assert compare._nearest(grid, 1.0) == 4


def test_command_line_end_to_end(tmp_path, monkeypatch):
    torch.manual_seed(0)
    path = tmp_path / "tiny.pt"
    torch.save(TemperatureNet(width=8, depth=2).state_dict(), path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["compare", "--model", str(path), "--out-dir", str(tmp_path / "figs")])
    compare.main()
    assert (tmp_path / "figs" / "compare_tiny_error.png").exists()
    assert (tmp_path / "figs" / "compare_tiny_residual.png").exists()
    metrics = json.loads((tmp_path / "outputs" / "compare_tiny.json").read_text())
    assert {"relative_l2_error", "rms_residual", "by_time"} <= metrics.keys()
    assert len(metrics["by_time"]) == 3
