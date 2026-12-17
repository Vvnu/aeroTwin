"""Smoke tests for ml/train_pinn.py. Accuracy is checked by the real 3000-step run, not here."""
import numpy as np
import torch
import yaml

from ml import collocation
from ml.physics.loss import ExactSolutionModel
from ml.train_pinn import CONFIG, audit, train_pinn

CFG = yaml.safe_load(CONFIG.read_text())


def _points():
    return collocation.to_torch(collocation.generate(256, 64, 64, "sobol", 0))


def test_short_run_lowers_loss_and_logs_every_term():
    model, hist = train_pinn(CFG, _points(), steps=60, verbose=False)
    assert len(hist) == 60 and {"step", "total", "pde", "boundary", "initial"} <= set(hist[0])
    assert hist[-1]["total"] < hist[0]["total"]
    assert all(np.isfinite(h["total"]) for h in hist)


def test_same_seed_gives_same_result():
    _, a = train_pinn(CFG, _points(), steps=5, seed=3, verbose=False)
    _, b = train_pinn(CFG, _points(), steps=5, seed=3, verbose=False)
    assert a[-1]["total"] == b[-1]["total"]


def test_audit_accepts_the_exact_solution():
    err, rms = audit(ExactSolutionModel(CFG["alpha"]), CFG["alpha"], n=2000, n_res=200)
    assert err < 1e-6 and rms < 1e-6


def test_audit_rejects_an_untrained_network():
    model, _ = train_pinn(CFG, _points(), steps=1, verbose=False)
    err, _ = audit(model, CFG["alpha"], n=2000, n_res=200)
    assert err > 0.3