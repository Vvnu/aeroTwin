"""Tests for ml/audit.py. The audit itself must be trustworthy: pass the exact solution, fail bad models."""
import torch
import yaml

from ml.audit import audit_model, hole_test, verdict
from ml.physics.loss import ExactSolutionModel
from ml.train_pinn import CONFIG, in_box, parse_box

ALPHA = yaml.safe_load(CONFIG.read_text())["alpha"]


class _Const(torch.nn.Module):
    def __init__(self, v):
        super().__init__()
        self.v = v

    def forward(self, p):
        return self.v + 0.0 * p[:, :1] ** 2   # differentiable constant


def test_exact_solution_passes_every_check():
    r = audit_model(ExactSolutionModel(ALPHA), ALPHA, n=4000)
    assert all(ok for _, ok, _ in verdict(r)), verdict(r)
    assert r["error_l2"] < 1e-6 and r["boundary_max_abs"] < 1e-6


def test_hot_constant_model_fails():
    r = audit_model(_Const(2.0), ALPHA, n=2000)
    failed = [name for name, ok, _ in verdict(r) if not ok]
    assert any("cold faces" in f for f in failed) and any("max principle" in f for f in failed)


def test_zero_model_fails_accuracy_and_start_shape():
    failed = [name for name, ok, _ in verdict(audit_model(_Const(0.0), ALPHA, n=2000)) if not ok]
    assert any("accuracy" in f for f in failed) and any("start shape" in f for f in failed)


def test_heating_model_is_caught():
    class Heats(torch.nn.Module):
        def forward(self, p):
            return p[:, 3:4] + 0.0 * (p[:, :3] ** 2).sum(1, keepdim=True)   # grows with time
    assert audit_model(Heats(), ALPHA, n=1000)["centre_rises_in_time"]


def test_hole_test_exact_model_has_zero_error():
    h = hole_test(ExactSolutionModel(ALPHA), ALPHA, n=4000)
    assert h["n_inside"] > 0 and h["error_inside"] < 1e-6 and h["error_outside"] < 1e-6


def test_box_helpers():
    assert parse_box("0.3,0.7,0.3,0.7,0.3,0.7") == (0.3, 0.7, 0.3, 0.7, 0.3, 0.7)
    for bad in ("1,2,3", "0.7,0.3,0,1,0,1"):
        try:
            parse_box(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    pts = torch.tensor([[0.5, 0.5, 0.5, 0.2], [0.1, 0.5, 0.5, 0.2]])
    assert in_box(pts, (0.3, 0.7, 0.3, 0.7, 0.3, 0.7)).tolist() == [True, False]