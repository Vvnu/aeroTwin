"""Smoke test for ml/pinn_deepxde.py: it must build, train a few steps and run without errors.

It does not check accuracy (40 steps cannot reach it). The real accuracy check is the 3000-step run.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("deepxde")
ROOT = Path(__file__).resolve().parents[1]


def test_short_run_prints_metrics():
    env = {**os.environ, "DDE_BACKEND": "pytorch"}
    result = subprocess.run(
        [sys.executable, "-m", "ml.pinn_deepxde", "--iterations", "40",
         "--num-domain", "200", "--num-boundary", "60", "--num-initial", "60"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    assert "Relative L2 error on 20000 fresh points" in result.stdout
    assert "RMS heat equation residual" in result.stdout