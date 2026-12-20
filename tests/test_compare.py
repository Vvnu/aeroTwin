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


def test_analyse_finds_the_planted_error(ref):
    """Put a bump of known size and place into an exact model and check analyse() finds it."""
    bump = (0.5, 0.5, 0.5, 0.4)

    class Bumped(L.ExactSolutionModel):
        def forward(self, p):
            d2 = ((p - torch.tensor(bump, dtype=p.dtype)) ** 2).sum(1, keepdim=True)
            return super().forward(p) + 0.2 * torch.exp(-d2 / 0.01)

    out = compare.evaluate(Bumped(ALPHA).double(), ref, dtype=D)
    where = compare.analyse(out, ref)
    w = where["worst_point"]
    assert (w["x"], w["y"], w["z"]) == (0.5, 0.5, 0.5) and abs(w["t"] - 0.4) < 0.11
    assert 0.15 < w["error"] < 0.21
    assert where["shell_share_of_squared_error"] < 0.01   # the bump sits in the middle of the cube
    assert 0.5 < where["shell_share_of_nodes"] < 0.9


def test_report_contains_numbers_figures_and_target_verdicts(ref, exact_out):
    summary = compare.summarise(exact_out, ref)
    where = compare.analyse(exact_out, ref)
    text = compare.build_report(summary, where, "demo", "outputs/demo.pt", "reference_field.npz", ALPHA,
                                compare.DEFAULT_TIMES, compare.DEFAULT_SLICES)
    assert f"{summary['relative_l2_error']:.4f}" in text
    assert "![Error maps](compare_demo_error.png)" in text
    assert "target met" in text and "NOT met" not in text
    assert "> **Note:**" not in text          # no banner unless asked for
    bad = dict(summary, relative_l2_error=0.2, rms_residual=0.5)
    assert text.count("target met") == 2 and compare.build_report(
        bad, where, "demo", "m.pt", "r.npz", ALPHA, compare.DEFAULT_TIMES, compare.DEFAULT_SLICES
    ).count("NOT met") == 2


def test_report_note_banner(ref, exact_out):
    s, w = compare.summarise(exact_out, ref), compare.analyse(exact_out, ref)
    text = compare.build_report(s, w, "x", "m.pt", "r.npz", ALPHA, compare.DEFAULT_TIMES,
                                compare.DEFAULT_SLICES, note="stand-in model")
    assert "> **Note:** stand-in model" in text


def test_command_line_writes_report(tmp_path, monkeypatch):
    torch.manual_seed(0)
    path = tmp_path / "tiny.pt"
    torch.save(TemperatureNet(width=8, depth=2).state_dict(), path)
    monkeypatch.chdir(tmp_path)
    report = tmp_path / "docs" / "pinn_vs_fd.md"
    monkeypatch.setattr(sys, "argv", ["compare", "--model", str(path), "--out-dir", str(tmp_path / "docs"),
                                      "--report", str(report), "--note", "test note"])
    compare.main()
    text = report.read_text(encoding="utf-8")
    assert "test note" in text and "(compare_tiny_error.png)" in text and "## Where the error is" in text


def test_report_hints_follow_the_numbers(ref, exact_out):
    s = compare.summarise(exact_out, ref)
    w = compare.analyse(exact_out, ref)
    args = ("x", "m.pt", "r.npz", ALPHA, compare.DEFAULT_TIMES, compare.DEFAULT_SLICES)
    edge = compare.build_report(s, dict(w, shell_share_of_squared_error=0.95), *args)
    mid = compare.build_report(s, dict(w, shell_share_of_squared_error=0.10), *args)
    assert "Most of the error sits next to the faces" in edge
    assert "Most of the error sits next to the faces" not in mid
    s2 = dict(s, by_time=[dict(s["by_time"][0], relative_l2_error=0.01, max_abs_error=0.05),
                          dict(s["by_time"][-1], relative_l2_error=0.05, max_abs_error=0.03)])
    grows = compare.build_report(s2, dict(w, peak_last_over_first=0.23), *args)
    assert "relative error grows with time" in grows and "23%" in grows
    assert "relative error grows with time" not in compare.build_report(s2, dict(w, peak_last_over_first=1.5), *args)


def test_report_shows_the_random_point_audit_next_to_the_fd_node_numbers(ref, exact_out):
    s, w = compare.summarise(exact_out, ref), compare.analyse(exact_out, ref)
    args = ("x", "m.pt", "r.npz", ALPHA, compare.DEFAULT_TIMES, compare.DEFAULT_SLICES)
    good = compare.build_report(s, w, *args, audit=(0.0426, 0.0195))
    assert "0.0426 (meets the target)" in good and "0.0195 (meets the target)" in good
    bad = compare.build_report(s, w, *args, audit=(0.09, 0.03))
    assert "0.0900 (misses the target)" in bad and "0.0300 (misses the target)" in bad
    assert "random fresh points" not in compare.build_report(s, w, *args)
