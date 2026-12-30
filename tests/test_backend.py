"""Tests for the FastAPI backend and its SQLite database (no training: a small random network is used)."""
import json
import math

import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from backend import db
from backend.app import CONFIG, create_app
from ml.models.network import TemperatureNet


@pytest.fixture(scope="module")
def model_file(tmp_path_factory):
    cfg = yaml.safe_load(CONFIG.read_text())
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "pinn.pt"
    torch.save(TemperatureNet(**cfg["model"]).state_dict(), path)
    return path


@pytest.fixture()
def client(tmp_path, model_file):
    out = tmp_path / "outputs"
    out.mkdir()
    app = create_app(db_path=tmp_path / "test.db", model_path=model_file, outputs_dir=out)
    return TestClient(app)


@pytest.fixture()
def client_no_model(tmp_path):
    app = create_app(db_path=tmp_path / "test.db", model_path=tmp_path / "missing.pt", outputs_dir=tmp_path)
    return TestClient(app)


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["model_loaded"] is True
    assert r["readings"] == 407


def test_meta(client):
    m = client.get("/api/meta").json()
    assert m["alpha"] == 0.05 and m["display_seconds"] == 10.0
    assert m["model_parameters"] == 12865
    assert set(m["sources"]) == {"pinn", "exact", "fd", "diff"}


@pytest.mark.parametrize("source", ["pinn", "exact", "fd", "diff"])
def test_frame_every_source(client, source):
    r = client.get("/api/frame", params={"t": 0.5, "source": source})
    assert r.status_code == 200
    f = r.json()
    assert f["n_vertices"] == len(f["values"]) == 1968
    assert f["seconds"] == 5.0
    assert all(math.isfinite(v) for v in f["values"])


def test_frame_ranges(client):
    assert client.get("/api/frame", params={"t": 0.2}).json()["range"] == [0.0, 1.0]
    lo, hi = client.get("/api/frame", params={"t": 0.2, "source": "diff"}).json()["range"]
    assert lo == -hi and hi > 0


def test_frame_exact_matches_formula(client):
    f = client.get("/api/frame", params={"t": 0.0, "source": "exact"}).json()
    # at t = 0 the exact field is sin(pi x) sin(pi y) sin(pi z): between 0 and 1
    assert min(f["values"]) >= -1e-6 and max(f["values"]) <= 1.0 + 1e-6


def test_fd_close_to_exact(client):
    """The finite-difference reference and the exact solution agree (checks the interpolation axis order)."""
    fd = client.get("/api/frame", params={"t": 0.5, "source": "fd"}).json()["values"]
    ex = client.get("/api/frame", params={"t": 0.5, "source": "exact"}).json()["values"]
    err = max(abs(a - b) for a, b in zip(fd, ex))
    assert err < 0.05   # linear interpolation on a 21-point grid


@pytest.mark.parametrize("params", [{"t": 1.5}, {"t": -0.1}, {"t": 0.5, "source": "bogus"}, {}])
def test_frame_rejects_bad_input(client, params):
    assert client.get("/api/frame", params=params).status_code == 422


def test_predict(client):
    r = client.post("/api/predict", json={"points": [[0.5, 0.5, 0.5, 0.0], [0.2, 0.3, 0.4, 1.0]]})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 2 and len(body["values"]) == 2 and len(body["exact"]) == 2
    assert body["exact"][0] == pytest.approx(1.0, abs=1e-5)
    assert body["max_abs_error"] >= 0


@pytest.mark.parametrize("points", [[], [[0.5, 0.5, 0.5]], [[0.5, 0.5, 0.5, 2.0]], [[-0.1, 0.5, 0.5, 0.5]],
                                    [[0.5, 0.5, 0.5, 0.5, 0.5]]])
def test_predict_rejects_bad_points(client, points):
    assert client.post("/api/predict", json={"points": points}).status_code == 422


def test_predict_rejects_too_many_points(client):
    big = [[0.5, 0.5, 0.5, 0.5]] * 100_001
    assert client.post("/api/predict", json={"points": big}).status_code == 422


def test_no_model_gives_503_not_a_crash(client_no_model):
    assert client_no_model.get("/api/health").json()["model_loaded"] is False
    assert client_no_model.get("/api/frame", params={"t": 0.5}).status_code == 503
    assert client_no_model.post("/api/predict", json={"points": [[0.5, 0.5, 0.5, 0.5]]}).status_code == 503


def test_sensors(client):
    s = client.get("/api/sensors").json()
    assert s["n_sensors"] == 20 == len(s["sensors"])
    assert sum(x["n_readings"] for x in s["sensors"]) == 407


def test_sensor_readings(client):
    first = client.get("/api/sensors").json()["sensors"][0]
    r = client.get(f"/api/sensors/{first['id']}/readings").json()
    assert len(r["t"]) == len(r["measured"]) == len(r["pinn"]) == first["n_readings"]
    assert r["t"] == sorted(r["t"])
    without = client.get(f"/api/sensors/{first['id']}/readings", params={"with_model": False}).json()
    assert "pinn" not in without


def test_unknown_sensor_is_404(client):
    assert client.get("/api/sensors/999/readings").status_code == 404


def test_readings_csv(client):
    r = client.get("/api/readings.csv")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    lines = r.text.strip().splitlines()
    assert lines[0] == "sensor,x,y,z,t,T_measured" and len(lines) == 408


def test_audit_missing_then_stored(client):
    assert client.get("/api/audit").status_code == 404
    assert client.post("/api/runs", json={"kind": "audit", "payload": {"verdict": "PASS", "error": 0.02}}).status_code == 201
    got = client.get("/api/audit").json()
    assert got["kind"] == "audit" and got["payload"]["verdict"] == "PASS"
    assert client.get("/api/inverse").status_code == 404


def test_audit_returns_pass_fail_checks(client):
    audit = {"error_l2": 0.02, "residual_rms": 0.01, "boundary_max_abs": 0.04, "initial_rms": 0.006,
             "T_min": -0.038, "T_max": 0.94, "frac_outside_0_1": 0.001, "centre_T_start": 1.0,
             "centre_T_end": 0.23, "centre_rises_in_time": False}
    client.post("/api/runs", json={"kind": "audit", "payload": audit})
    checks = client.get("/api/audit").json()["checks"]
    assert len(checks) == 6
    by_name = {c["name"]: c["pass"] for c in checks}
    assert by_name["accuracy (L2 error < 0.05)"] is True
    assert by_name["max principle: T in [-0.02, 1.02]"] is False   # T dips to -0.038


def test_audit_with_unknown_payload_has_no_checks(client):
    client.post("/api/runs", json={"kind": "audit", "payload": {"verdict": "PASS"}})
    assert client.get("/api/audit").json()["checks"] == []


def test_latest_run_wins_and_runs_list(client):
    client.post("/api/runs", json={"kind": "inverse", "payload": {"alpha_final": 0.04}})
    client.post("/api/runs", json={"kind": "inverse", "payload": {"alpha_final": 0.047}})
    assert client.get("/api/inverse").json()["payload"]["alpha_final"] == 0.047
    runs = client.get("/api/runs", params={"kind": "inverse"}).json()["runs"]
    assert [r["payload"]["alpha_final"] for r in runs] == [0.047, 0.04]


def test_runs_rejects_unknown_kind(client):
    assert client.post("/api/runs", json={"kind": "junk", "payload": {}}).status_code == 422
    assert client.get("/api/runs", params={"kind": "junk"}).status_code == 422


def test_seed_loads_result_files_and_is_idempotent(tmp_path):
    out = tmp_path / "outputs"
    out.mkdir()
    (out / "audit.json").write_text(json.dumps({"verdict": "PASS"}))
    (out / "inverse_result.json").write_text(json.dumps({"alpha_final": 0.047}))
    conn = db.connect(tmp_path / "x.db")
    first = db.seed(conn, out)
    assert first["readings"] == 407 and sorted(first["runs"]) == ["audit", "inverse"]
    second = db.seed(conn, out)
    assert second == {"readings": 0, "runs": []}
    assert db.count(conn, "readings") == 407 and db.count(conn, "runs") == 2


def test_database_survives_restart(tmp_path, model_file):
    path = tmp_path / "keep.db"
    app1 = create_app(db_path=path, model_path=model_file, outputs_dir=tmp_path)
    TestClient(app1).post("/api/runs", json={"kind": "benchmark", "payload": {"gpu": False}})
    app2 = create_app(db_path=path, model_path=model_file, outputs_dir=tmp_path)
    runs = TestClient(app2).get("/api/runs", params={"kind": "benchmark"}).json()["runs"]
    assert len(runs) == 1 and runs[0]["payload"] == {"gpu": False}


def test_add_run_rejects_unknown_kind_directly(tmp_path):
    conn = db.connect(tmp_path / "y.db")
    with pytest.raises(ValueError):
        db.add_run(conn, "junk", {})
