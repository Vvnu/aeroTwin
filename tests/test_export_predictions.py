"""Tests for ml/export_predictions.py: the file must match what frontend/src/App.jsx accepts."""
import json

import numpy as np
import pytest
import torch
import yaml

from ml.export_predictions import MESH, build, load_vertices, predict
from ml.models.network import TemperatureNet
from ml.physics.loss import ExactSolutionModel
from ml.train_pinn import CONFIG

CFG = yaml.safe_load(CONFIG.read_text())
VERTEX_COUNT = 1968  # same constant as frontend/src/App.jsx


def test_mesh_file_is_what_the_viewer_expects():
    v = load_vertices(MESH)
    assert v.shape == (VERTEX_COUNT, 3)
    assert v.min() >= 0 and v.max() <= 1


def test_prediction_shape_and_row_order():
    v = load_vertices(MESH)
    torch.manual_seed(0)
    model = TemperatureNet(**CFG["model"]).eval()
    times = [0.0, 0.5, 1.0]
    vals = predict(model, v, times)
    assert vals.shape == (3, VERTEX_COUNT)
    # row i belongs to times[i], column j to vertex j
    one = predict(model, v[7:8], [0.5])
    assert vals[1, 7] == pytest.approx(one[0, 0], abs=1e-6)


def test_exact_model_decays_in_time_at_every_vertex():
    v = load_vertices(MESH)
    vals = predict(ExactSolutionModel(CFG["alpha"]), v, [0.0, 0.5, 1.0])
    assert np.all(vals[1] <= vals[0] + 1e-7) and np.all(vals[2] <= vals[1] + 1e-7)


def test_payload_matches_app_jsx_checks():
    payload = build(np.zeros((3, VERTEX_COUNT)), [0.0, 0.5, 1.0], "m.pt")
    json.loads(json.dumps(payload))                      # serialisable
    assert len(payload["times"]) == len(payload["values"]) == 3
    assert all(len(row) == VERTEX_COUNT for row in payload["values"])
    assert payload["min"] == 0.0 and payload["max"] == 1.0


def test_display_range_is_labelled():
    payload = build(np.full((1, 4), 0.5), [0.0], "m.pt", (300, 1100))
    assert payload["values"][0][0] == pytest.approx(700.0)
    assert "not a real temperature" in payload["unit"] and payload["min"] == 300