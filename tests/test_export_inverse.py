"""Tests for ml.export_inverse (fast: a random small network, no training)."""
import json

import pytest
import torch
import yaml

from ml.export_inverse import CONFIG, check_result, export
from ml.models.network import TemperatureNet


def _result(**changes):
    r = {"alpha_true": 0.05, "alpha_final": 0.047, "alpha_start": 0.02,
         "history": [[0, 0.02], [50, 0.075], [100, 0.06]], "steps": 100, "seed": 0}
    r.update(changes)
    return r


@pytest.fixture()
def files(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    torch.manual_seed(0)
    model = tmp_path / "inverse.pt"
    torch.save(TemperatureNet(**cfg["model"]).state_dict(), model)
    result = tmp_path / "inverse_result.json"
    result.write_text(json.dumps(_result()))
    return result, model, tmp_path / "public"


def test_export_writes_both_files(files):
    result, model, out = files
    info = export(result, model, out)
    assert info["history_points"] == 3 and info["sensors"] == 20 and len(info["held_out"]) == 4
    assert (out / "inverse_result.json").exists() and (out / "sensor_compare.json").exists()


def test_inverse_result_keeps_what_the_panel_reads(files):
    result, model, out = files
    export(result, model, out)
    r = json.loads((out / "inverse_result.json").read_text())
    assert r["alpha_true"] == 0.05 and r["alpha_final"] == 0.047
    assert r["history"] == [[0, 0.02], [50, 0.075], [100, 0.06]]
    assert "synthetic" in r["note"].lower()


def test_sensor_compare_structure(files):
    result, model, out = files
    export(result, model, out)
    c = json.loads((out / "sensor_compare.json").read_text())
    assert len(c["sensors"]) == 20
    for s in c["sensors"]:
        assert len(s["times"]) == len(s["measured"]) == len(s["predicted"]) > 0
        assert s["times"] == sorted(s["times"])
        assert len(s["xyz"]) == 3 and s["role"] in ("train", "held-out")
    assert sum(s["role"] == "held-out" for s in c["sensors"]) == 4
    assert sum(len(s["times"]) for s in c["sensors"]) == 407
    assert c["sensors"][0]["id"] == "S01" and c["sensors"][-1]["id"] == "S20"


def test_no_held_out_when_n_val_is_zero(files):
    result, model, out = files
    export(result, model, out, n_val=0)
    c = json.loads((out / "sensor_compare.json").read_text())
    assert all(s["role"] == "train" for s in c["sensors"])


def test_missing_model_gives_a_clear_error(files):
    result, model, out = files
    with pytest.raises(FileNotFoundError, match="python -m ml.inverse"):
        export(result, model.parent / "nope.pt", out)


@pytest.mark.parametrize("bad", [
    {"history": [[0, 0.02]]},                         # too short
    {"history": [[0, 0.02], [1, float("nan")]]},      # not finite
    {"history": [[0, 0.02, 9], [1, 0.03, 9]]},        # wrong pair size
    {"alpha_final": float("inf")},
])
def test_bad_result_is_rejected(bad):
    with pytest.raises(ValueError):
        check_result(_result(**bad))


def test_missing_keys_are_named():
    r = _result()
    del r["alpha_true"]
    with pytest.raises(ValueError, match="alpha_true"):
        check_result(r)
