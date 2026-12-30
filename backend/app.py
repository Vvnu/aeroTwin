"""AeroTwin API: serves the trained PINN, the sensor data and the stored results to the dashboard.

Run from the repo root (after `pip install -r requirements.txt` and training a model):

    python -m backend.seed                                    # fill outputs/aerotwin.db
    uvicorn backend.app:create_app --factory --port 8000      # then open http://localhost:8000/docs

Endpoints (all under /api, interactive docs at /docs):
    GET  /api/health                  is the service up, is a model loaded, how many readings are stored
    GET  /api/meta                    the problem: alpha, domain, time window, model size
    GET  /api/frame?t=0.5&source=pinn   temperature at every blade vertex at one time.
                                      source: pinn | exact | fd | diff (pinn minus fd)
    POST /api/predict                 temperature at any (x, y, z, t) points you send
    GET  /api/predictions             the exported predictions.json (11 fixed time steps)
    GET  /api/sensors                 the sensors: position and number of readings
    GET  /api/sensors/{id}/readings   one sensor's measured series (+ the model's value at the same points)
    GET  /api/readings.csv            all stored readings as a CSV download
    GET  /api/audit, /api/inverse     the latest stored audit result (with pass/fail per check) / inverse result
    GET  /api/runs, POST /api/runs    list / store results of any run (audit, inverse, sensor_study, compare, benchmark)

Time: the model works on t in [0, 1]. The dashboard shows this as a 10 second window (t = 1 is 10 s).
All temperatures are dimensionless (the start shape peaks at 1), not kelvin.
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from backend import db
from ml.audit import load_model, verdict
from ml.export_predictions import load_vertices
from ml.physics.heat import exact_solution
from ml.sensors import true_alpha

ROOT = db.ROOT
CONFIG = ROOT / "ml" / "config.yaml"
DEFAULT_MODEL = ROOT / "outputs" / "pinn.pt"
DEFAULT_MESH = ROOT / "frontend" / "public" / "mesh_vertices.json"
DEFAULT_PREDICTIONS = ROOT / "frontend" / "public" / "predictions.json"
DEFAULT_REFERENCE = ROOT / "data" / "reference_field.npz"
DISPLAY_SECONDS = 10.0
MAX_POINTS = 100_000
SOURCES = ("pinn", "exact", "fd", "diff")


class PredictRequest(BaseModel):
    points: list[list[float]] = Field(..., description="rows of [x, y, z, t], each in [0, 1]")


class RunRequest(BaseModel):
    kind: str
    payload: dict


class _Service:
    """Holds the lazily loaded model, mesh and reference field."""

    def __init__(self, model_path, mesh_path, predictions_path, reference_path):
        self.model_path, self.mesh_path = Path(model_path), Path(mesh_path)
        self.predictions_path, self.reference_path = Path(predictions_path), Path(reference_path)
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self._model = self._mesh = self._fd = None

    @property
    def alpha(self) -> float:
        return float(self.cfg["alpha"])

    def model(self):
        if self._model is None:
            if not self.model_path.exists():
                raise HTTPException(503, f"no trained model at {self.model_path.name}; run python -m ml.train_pinn")
            self._model = load_model(self.model_path, self.cfg)
        return self._model

    def mesh(self) -> np.ndarray:
        if self._mesh is None:
            if not self.mesh_path.exists():
                raise HTTPException(503, f"blade mesh {self.mesh_path.name} not found")
            self._mesh = load_vertices(self.mesh_path)
        return self._mesh

    def fd(self):
        if self._fd is None:
            if not self.reference_path.exists():
                raise HTTPException(503, f"reference field {self.reference_path.name} not found")
            from scipy.interpolate import RegularGridInterpolator
            d = np.load(self.reference_path)
            self._fd = RegularGridInterpolator((d["t"], d["x"], d["y"], d["z"]), d["u"].astype(np.float64))
        return self._fd

    def pinn(self, pts: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model()(torch.as_tensor(pts, dtype=torch.float32)).squeeze(1).numpy()

    def exact(self, pts: np.ndarray) -> np.ndarray:
        return exact_solution(torch.as_tensor(pts, dtype=torch.float32), self.alpha).squeeze(1).numpy()

    def fd_values(self, pts: np.ndarray) -> np.ndarray:
        p = np.clip(pts, 0.0, 1.0)
        return self.fd()(np.column_stack([p[:, 3], p[:, 0], p[:, 1], p[:, 2]]))


def create_app(db_path=db.DEFAULT_DB, model_path=DEFAULT_MODEL, mesh_path=DEFAULT_MESH,
               predictions_path=DEFAULT_PREDICTIONS, reference_path=DEFAULT_REFERENCE,
               outputs_dir=None, seed_on_start: bool = True) -> FastAPI:
    app = FastAPI(title="AeroTwin API", version="1.0",
                  description="Physics-informed digital twin of a turbine blade: heat equation PINN.")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173",
                                                      "http://localhost:5175", "http://localhost:4173"],
                       allow_methods=["*"], allow_headers=["*"])
    svc = _Service(model_path, mesh_path, predictions_path, reference_path)
    db_path = Path(db_path)

    with db.connect(db_path) as conn:
        if seed_on_start:
            db.seed(conn, outputs_dir)

    def conn():
        return db.connect(db_path)

    @app.get("/api/health")
    def health():
        c = conn()
        try:
            return {"status": "ok", "model_loaded": svc.model_path.exists(), "model_file": svc.model_path.name,
                    "readings": db.count(c, "readings"), "runs": db.count(c, "runs")}
        finally:
            c.close()

    @app.get("/api/meta")
    def meta():
        n_params = None
        if svc.model_path.exists():
            n_params = sum(p.numel() for p in svc.model().parameters())
        return {"equation": "dT/dt = alpha * (T_xx + T_yy + T_zz)", "alpha": svc.alpha,
                "alpha_true_from_data": true_alpha(), "domain": "unit cube, x y z in [0, 1]",
                "time_window": [0.0, 1.0], "display_seconds": DISPLAY_SECONDS,
                "unit": "dimensionless (start shape peaks at 1)", "model_parameters": n_params,
                "model_width": svc.cfg["model"]["width"], "model_depth": svc.cfg["model"]["depth"],
                "sources": list(SOURCES)}

    @app.get("/api/frame")
    def frame(t: float = Query(..., ge=0.0, le=1.0), source: str = Query("pinn")):
        if source not in SOURCES:
            raise HTTPException(422, f"source must be one of {SOURCES}")
        v = svc.mesh()
        pts = np.column_stack([v, np.full(len(v), t)])
        t0 = time.perf_counter()
        if source == "pinn":
            vals = svc.pinn(pts)
        elif source == "exact":
            vals = svc.exact(pts)
        elif source == "fd":
            vals = svc.fd_values(pts)
        else:
            vals = svc.pinn(pts) - svc.fd_values(pts)
        ms = (time.perf_counter() - t0) * 1000
        if source == "diff":
            m = float(max(np.abs(vals).max(), 1e-6))
            rng = [-m, m]
        else:
            rng = [0.0, 1.0]
        return {"t": t, "seconds": t * DISPLAY_SECONDS, "source": source, "range": rng,
                "n_vertices": len(vals), "compute_ms": round(ms, 3), "values": np.round(vals, 5).tolist()}

    @app.post("/api/predict")
    def predict(req: PredictRequest):
        if not 0 < len(req.points) <= MAX_POINTS:
            raise HTTPException(422, f"send between 1 and {MAX_POINTS} points")
        pts = np.asarray(req.points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 4:
            raise HTTPException(422, "every point must be [x, y, z, t]")
        if not np.isfinite(pts).all() or pts.min() < 0.0 or pts.max() > 1.0:
            raise HTTPException(422, "x, y, z and t must be finite numbers in [0, 1]")
        t0 = time.perf_counter()
        vals = svc.pinn(pts)
        ms = (time.perf_counter() - t0) * 1000
        exact = svc.exact(pts)
        return {"n": len(vals), "compute_ms": round(ms, 3), "values": vals.tolist(), "exact": exact.tolist(),
                "max_abs_error": float(np.abs(vals - exact).max())}

    @app.get("/api/predictions")
    def predictions():
        if not svc.predictions_path.exists():
            raise HTTPException(404, "predictions.json not found; run python -m ml.export_predictions")
        return json.loads(svc.predictions_path.read_text())

    @app.get("/api/sensors")
    def sensors():
        c = conn()
        try:
            rows = c.execute("SELECT sensor, MIN(x) x, MIN(y) y, MIN(z) z, COUNT(*) n FROM readings "
                             "GROUP BY sensor ORDER BY sensor").fetchall()
            return {"n_sensors": len(rows),
                    "sensors": [{"id": r["sensor"], "x": r["x"], "y": r["y"], "z": r["z"], "n_readings": r["n"]}
                                for r in rows]}
        finally:
            c.close()

    @app.get("/api/sensors/{sensor_id}/readings")
    def sensor_readings(sensor_id: int, with_model: bool = True):
        c = conn()
        try:
            rows = c.execute("SELECT x, y, z, t, temperature FROM readings WHERE sensor = ? ORDER BY t",
                             (sensor_id,)).fetchall()
        finally:
            c.close()
        if not rows:
            raise HTTPException(404, f"no sensor {sensor_id}")
        arr = np.array([[r["x"], r["y"], r["z"], r["t"], r["temperature"]] for r in rows])
        out = {"sensor": sensor_id, "position": arr[0, :3].tolist(), "t": arr[:, 3].tolist(),
               "seconds": (arr[:, 3] * DISPLAY_SECONDS).tolist(), "measured": arr[:, 4].tolist()}
        if with_model and svc.model_path.exists():
            out["pinn"] = svc.pinn(arr[:, :4]).tolist()
        return out

    @app.get("/api/readings.csv", response_class=PlainTextResponse)
    def readings_csv():
        c = conn()
        try:
            rows = c.execute("SELECT sensor, x, y, z, t, temperature FROM readings ORDER BY sensor, t").fetchall()
        finally:
            c.close()
        buf = io.StringIO()
        buf.write("sensor,x,y,z,t,T_measured\n")
        for r in rows:
            buf.write(f"{r['sensor']},{r['x']:.6f},{r['y']:.6f},{r['z']:.6f},{r['t']:.6f},{r['temperature']:.6f}\n")
        return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=aerotwin_readings.csv"})

    def _latest(kind: str):
        c = conn()
        try:
            run = db.latest_run(c, kind)
        finally:
            c.close()
        if run is None:
            raise HTTPException(404, f"no {kind} result stored yet; run the script, then python -m backend.seed")
        return run

    @app.get("/api/audit")
    def audit():
        run = _latest("audit")
        try:   # pass/fail per check, computed with the same limits as python -m ml.audit
            checks = [{"name": n, "pass": bool(ok), "value": v} for n, ok, v in verdict(run["payload"])]
        except KeyError:
            checks = []
        return {**run, "checks": checks}

    @app.get("/api/inverse")
    def inverse():
        return _latest("inverse")

    @app.get("/api/runs")
    def runs(kind: str | None = None, limit: int = Query(50, ge=1, le=500)):
        if kind is not None and kind not in db.RUN_KINDS:
            raise HTTPException(422, f"kind must be one of {db.RUN_KINDS}")
        c = conn()
        try:
            return {"runs": db.list_runs(c, kind, limit)}
        finally:
            c.close()

    @app.post("/api/runs", status_code=201)
    def add_run(req: RunRequest = Body(...)):
        if req.kind not in db.RUN_KINDS:
            raise HTTPException(422, f"kind must be one of {db.RUN_KINDS}")
        c = conn()
        try:
            return {"id": db.add_run(c, req.kind, req.payload)}
        finally:
            c.close()

    return app
