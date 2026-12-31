# AeroTwin

Physics-informed neural network (PINN) digital twin of temperature in a turbine blade.
Infotact Solutions internship project, 10 Dec 2026 to 10 Jan 2027.

## Current status

Week 3 of 4, as of 31 Dec 2026. The PINN trains on the physics only, with no exact-solution labels,
its predictions are shown as a heatmap on the blade, and an inverse solver recovers alpha from the sensor
readings. A FastAPI backend with a SQLite database now serves the model, sensors and results. The blade is
still a generated placeholder shape, and the model is solved on a unit cube (see Known limitations).

| Part                                                   | Status                 |
| ------------------------------------------------------ | ---------------------- |
| 3D heat equation and exact test solution               | Done                   |
| Baseline PyTorch model (supervised, 3D)                | Done                   |
| Finite difference solver (2D and 3D) and hot-wall case | Done                   |
| Synthetic noisy sensor data and EDA                    | Done                   |
| PINN with DeepXDE (cross-check)                        | Done (3.3% error)      |
| Own physics loss (`ml/physics/loss.py`)                | Done                   |
| PINN training with own loss (`ml/train_pinn.py`)       | Done (2.2% at 6000 steps) |
| Physics audit with hole test                           | Done                   |
| 3-seed results                                         | Done                   |
| PINN against finite difference report                  | Done, uses a stand-in model |
| Temperature heatmap on the blade                       | Done (real predictions) |
| Time slider                                            | Done (21 Dec)          |
| Inverse problem (find alpha from sensors)              | Done, sensor and noise study (26 to 28 Dec) |
| GPU optimisation, comparison charts                    | Week 4                 |
| FastAPI backend and SQLite database                    | Done (29 Dec), dashboard not connected yet |
| Deployment                                             | Planned                |

## Team and branches

| Member   | Branch                    | Area                                  |
| -------- | ------------------------- | ------------------------------------- |
| V (lead) | `vini`                    | PINN model, sampling, experiments     |
| Soujanya | `feature/Intern_Soujanya` | Finite difference solver, sensor data |
| Praveen  | `Praveen`                 | React dashboard, 3D blade             |

Each member commits to their own branch every day. Changes reach `main` through pull
requests that the lead reviews.

## Setup

You need Git, Python 3.10 or newer, and Node.js 20.19 or newer.

```bash
git clone https://github.com/Vvnu/aeroTwin.git
cd aeroTwin
git switch <your-branch>
git pull origin main

pip install -r requirements.txt
```

## Run

Tests (expect 111 passed; about 1 minute):

```bash
python -m pytest -q
```

Train the PINN with our own physics loss (4 to 15 minutes on a CPU, depending on the machine; use
`--steps 3000` for a quicker run). Writes `outputs/pinn.pt` and `outputs/pinn_losses.csv`:

```bash
python -m ml.train_pinn --steps 6000
```

Audit the trained model on fresh points (writes `outputs/audit.json`):

```bash
python -m ml.audit
```

Hole test (train without interior points in a box, then audit):

```bash
python -m ml.train_pinn --steps 6000 --hole 0.3,0.7,0.3,0.7,0.3,0.7 --name pinn_hole
python -m ml.audit --hole-model outputs/pinn_hole.pt
```

Three seeds with mean and spread (about 3 times as long as one run):

```bash
python -m ml.seed_study --steps 6000
```

Write the predictions the dashboard shows (`frontend/public/predictions.json`):

```bash
python -m ml.export_predictions
```

Inverse problem: recover alpha from the sensor file (the true alpha is only used to score the result;
writes `outputs/inverse_result.json`):

```bash
python -m ml.inverse --alpha0 0.02 --steps 8000 --n-interior 4096
python -m ml.export_inverse        # writes frontend/public/inverse_result.json and sensor_compare.json for the dashboard
```

Backend API (needs `outputs/pinn.pt`; the SQLite database `outputs/aerotwin.db` is created and filled
automatically from `data/sensor_data_clean.csv` and the result files in `outputs/`):

```bash
python -m backend.seed                                  # optional: rebuild the database (add --reset)
uvicorn backend.app:create_app --factory --port 8000    # then open http://localhost:8000/docs
```

The main endpoints are `GET /api/frame?t=0.5&source=pinn` (temperature at every blade vertex; `source` is
`pinn`, `exact`, `fd` or `diff`), `POST /api/predict` (temperature at any points), `GET /api/sensors`,
`GET /api/sensors/{id}/readings`, `GET /api/readings.csv`, `GET /api/audit` and `GET /api/inverse`.
`/docs` lists them all and lets you try them.

Compare a model with the finite difference field (figures go to `docs/`):

```bash
python -m ml.compare --model outputs/pinn.pt
```

Other checks and the Week 1 baseline:

```bash
python -m ml.physics.loss            # exact solution gives ~0 loss, a random network does not
python -m ml.pinn_deepxde --iterations 3000   # DeepXDE version (cross-check)
python -m ml.train                   # supervised baseline (about 6.3% error)
python -m ml.evaluate                # loss curve and checks for the baseline
python -m ml.experiments             # network size comparison
python solver/heat_fd.py             # finite difference solver demo
```

Dashboard:

```bash
cd frontend
npm install
npm run dev
```

Open the address that `npm run dev` prints, usually http://localhost:5173. You should see the blade
coloured with the predicted temperature and a time dropdown. Drag to rotate and scroll to zoom. Stop
the server with Ctrl+C. The `ml/export_predictions.py` step must have been run (or `predictions.json`
pulled from `main`), otherwise the page shows an error message.

Troubleshooting:

- Windows, `OMP: Error #15 ... libiomp5md.dll` or `Fatal Python error: Aborted`: two copies of the OpenMP
  library are loaded (conda and PyTorch). `ml/__init__.py` and `tests/conftest.py` now set the workaround
  automatically. If it still happens, in PowerShell run `$env:KMP_DUPLICATE_LIB_OK="TRUE"` and repeat the command. Check that
  `ml.export_predictions` still prints a relative error near 0.015.
- Mac or GPU machine, many tests failing with device errors: update `tests/test_pinn_deepxde.py` (fixed
  on 20 Dec). It used `pytest.importorskip("deepxde")`, and importing DeepXDE switches PyTorch's default
  device to CUDA or Apple MPS for every test that runs afterwards.

## Structure

- `ml/physics/` 3D heat equation, exact solution, point sampling, and `loss.py` (the physics loss)
- `ml/models/` neural network
- `ml/collocation.py` training point generator (random and Sobol)
- `ml/train_pinn.py` PINN training with the physics loss; `ml/audit.py` physics audit; `ml/seed_study.py` seeds
- `ml/export_predictions.py` writes `frontend/public/predictions.json` for the dashboard
- `ml/compare.py` model against the finite difference field
- `ml/inverse.py` inverse problem: trains the network and alpha together from sensor readings
- `ml/export_inverse.py` writes `frontend/public/inverse_result.json` (alpha history) and `sensor_compare.json` (measured against model per sensor)
- `frontend/src/api.js` and `components/` `AnalyticsPanels`, `AlphaHistoryPanel`, `AuditPanel`, `SensorChart`, `charts/LineChart` backend-fed panels, and `frontend/analytics.html` for the page that shows them
- `backend/` FastAPI service (`app.py`), SQLite storage (`db.py`) and `seed.py` that fills the database
- `ml/pinn_deepxde.py` DeepXDE version of the PINN (cross-check)
- `ml/train.py`, `ml/evaluate.py`, `ml/experiments.py` Week 1 baseline, evaluation, size comparison
- `data/` synthetic sensor data and the finite difference reference fields
- `solver/heat_fd.py` finite difference solver (2D and 3D)
- `frontend/src/useFrames.js` loads the blade frames from the backend (`/api/frame`); `frontend/src/components/bladeExtras.css` styles the stats and alpha cards
- `frontend/` React and Three.js dashboard; `frontend/public/mesh_vertices.json` and `predictions.json`
- `tests/` automated checks
- `docs/` explanations, results, audit, viva preparation, plans (`project_guide.md` explains every file)

Analytics page (alpha recovery, physics audit, sensor chart): start the backend, run `npm run dev` in
`frontend/`, and open http://localhost:5173/analytics.html. It is a second page (`frontend/analytics.html`)
built from `components/AnalyticsPanels.jsx`, which reads from the backend (`frontend/src/api.js`, default
`http://localhost:8000`, override with `VITE_API_URL` in `frontend/.env.local`). The charts are plain SVG in
`components/charts/LineChart.jsx`, no chart library. If the backend is not running the panels show a message
with the command to start it. `AlphaPanel.jsx` (the compact panel for the blade page) is a separate component
that reads `inverse_result.json` from `frontend/public/`.

How the backend fits in: the dashboard can ask `backend/app.py` for a frame at any time `t` instead of
reading the 11 fixed frames in `predictions.json`. The API loads `outputs/pinn.pt`, reads sensors and results
from `outputs/aerotwin.db`, and answers in JSON. The dashboard does not call it yet.

How the model reaches the screen today: `train_pinn.py` -> `outputs/pinn.pt` -> `export_predictions.py` (reads
the blade vertices from `mesh_vertices.json`) -> `predictions.json` -> the dashboard colours each vertex.

## Known limitations

- The model solves heat conduction on a unit cube with cold faces. The blade is only scaled into that
  cube (each axis separately), so the heatmap is the model's field at the blade's positions, not a
  simulation of the real blade. Temperatures are dimensionless (the start shape peaks at 1), not kelvin.
- Only heat conduction is modelled. The brief also mentions airflow (Navier-Stokes); not started.
- The audit still has one failing check: the maximum principle (the model dips to about -0.038, the true
  solution never goes below 0). The cold faces check passes at 6000 steps but failed at 3000 steps.
- The audit judges against one smooth exact solution; it says nothing about sharp or moving heat sources.
- `docs/pinn_vs_fd.md` was made with a stand-in model; rerun it with `outputs/pinn.pt` to replace it.
- Sensor data is synthetic (made from the exact solution plus noise and faults). The inverse problem recovers
  alpha 5 to 13% too low in every run, and the cause is not known (`docs/inverse_results.md`). The noise and
  sensor-count study has 3 seeds for only 3 of its 7 settings.
- The backend has no login, and the database is rebuilt from files, so it is a development service, not a
  deployed one.

## Progress log

### 10 Dec 2026

- V: set up the repository and the 3D heat equation with an exact solution
- V: built the baseline network (4 inputs, 4 tanh layers of 64, 1 output); relative L2 error 0.0629
- V: added 3 tests, viva notes and the Week 1 task split
- Soujanya: wrote the finite difference method notes

### 11 Dec 2026

- V: added boundary and initial point sampling with 3 tests
- Soujanya: wrote the finite difference heat solver (FTCS and Crank-Nicolson)
- Praveen: created the React dashboard skeleton

### 12 Dec 2026

- V: compared three network sizes (`docs/experiments.md`); kept depth 4, width 64
- Soujanya: tested the solver against the exact solution
- Praveen: added the procedural blade geometry
- Extended the solver to 3D (`solve_heat_3d`) with 8 new tests, corrected the finite difference notes, and displayed the blade in the viewer (committed on `vini`, to be reviewed by Soujanya and Praveen)
- 25 tests pass

### 13 Dec 2026

- V: turned training into a reusable `train()` function that records the loss at every step
- V: added `ml/evaluate.py`, which saves the loss curve (`docs/loss_curve.png`) and reports accuracy, error over time and the heat equation residual (`docs/evaluation.md`)
- V: added 4 tests and new viva questions
- V: changed `data/generate_sensor_data.py` so it also writes `data/sensor_data_clean.csv` (the committed file was one row short and had no generator), added 2 tests, and removed duplicate entries from `requirements.txt`
- Soujanya: generated 3D synthetic noisy sensor data and the finite difference reference field (`data/`)
- Praveen: improved the 3D blade viewer
- 36 tests pass

### 14 Dec 2026

- V: added the team work distribution document
- Soujanya: EDA notebook on the sensor data (`notebooks/eda_sensor_data.ipynb`)
- Praveen: wireframe and reset view buttons, frontend README with screenshot

### 15 Dec 2026

- V: re-checked all Week 1 work (36 tests pass, frontend lint and build clean) and wrote the Week 2 plan (`docs/week2_plan.md`); replaced `docs/work_distribution.md` with week-wise tasks for all weeks
- V: added the DeepXDE PINN (`ml/pinn_deepxde.py`) with a smoke test; 3000 steps gave 3.3% error and 0.012 residual on fresh points without the exact solution. The audit against the exact solution also caught a wrong Laplacian in the first version (error 0.61), now fixed
- Soujanya: collocation point generator (`ml/collocation.py`, random and Sobol) with tests
- Praveen: blade colour mapping (`colorMap.js`) and a fake temperature field to test it

### 16 Dec 2026

- V: physics loss `ml/physics/loss.py` (PDE, cold faces, start shape, written with autograd) and 12 tests; the exact solution gives zero loss and a wrong Laplacian fails the tests (70 tests pass)
- Praveen: `frontend/scripts/exportMesh.mjs` and `mesh_vertices.json` (1968 blade vertices scaled to the unit cube)

### 17 Dec 2026

- V: `ml/train_pinn.py` trains with the physics loss only; 3000 steps gave 4.2% error and 0.019 residual. A cosine learning-rate decay was added after an early run spiked on the last step (error 0.44). Wrote `docs/project_guide.md` (what every file does and how the parts connect)
- Soujanya: hot-wall finite difference reference (`data/generate_hotwall.py`, `data/reference_hotwall.npz`) with tests
- Praveen: colour legend and a loader for `predictions.json`

### 18 Dec 2026

- V: `ml/audit.py` and `docs/physics_audit.md`: checks on 20,000 fresh points (accuracy, residual, cold faces, start shape, maximum principle, cooling) and a hole test with no training points inside a box (penalty 1.1x for a small box, 1.7x for a large one). Two checks failed slightly at 3000 steps; raising the boundary weight did not fix it
- Soujanya: `ml/compare.py` (error and residual maps against the finite difference field)
- Praveen: demo data, time dropdown and a heatmap screenshot

### 19 Dec 2026

- V: `ml/export_predictions.py`, `ml/seed_study.py` and `docs/pinn_results.md`. Three seeds at 6000 steps: mean error 0.0217, residual 0.0104 (3000 steps: 0.0455 and 0.0197). The cold faces check now passes; the maximum principle still fails slightly
- V: wrote `frontend/public/predictions.json` (11 times x 1968 vertices) from the 6000-step model
- Soujanya: PINN against finite difference report (`docs/pinn_vs_fd.md`, made with a stand-in model)
- Praveen: real predictions shown on the blade

### 20 Dec 2026 (mid review dry run)

- V: ran everything from a clean clone of `main`; found why `pytest` failed on Praveen's Mac (27 failures): `tests/test_pinn_deepxde.py` imported DeepXDE inside the test process, which switches PyTorch's default device to Apple MPS or CUDA for the tests after it. Replaced `importorskip` with `importlib.util.find_spec`; wrote the Week 2 viva answers and the mid review checklist
- Praveen: removed the demo fallback, the viewer shows scaled time, viva answers (`docs/viva_praveen.md`) and a clean-clone check

### 26 Dec 2026 (Week 3)

- V: first inverse solver `ml/inverse.py` (alpha is trained together with the network, stored as log alpha) with 10 tests. On clean synthetic readings it recovers alpha from starts 2.5 times too low and 4 times too high. On the real noisy sensor file it gives alpha = 0.0476 against the true 0.05 (4.9% low) with 8000 steps; shorter runs gave 6 to 8% low. One seed, see `docs/inverse_results.md`

### 28 Dec 2026 (Week 3)

- V: `ml/sensor_study.py` (with `tests/test_sensor_study.py`) runs the inverse solver with 16, 8, 4 and 2 training sensors, extra noise (+0.05, +0.10) and a start guess of 0.2. One seed each: alpha stays 8 to 13% below the true 0.05 in every setting, with no clear trend over sensor count, so the low bias is not caused by too few sensors. Three seeds are still to run, see `docs/inverse_results.md`

### 29 Dec 2026 (Week 3)

- V: read the brief, handbook and assignment letter again and listed what is missing (`docs/upgrade_plan.md`). Built the backend: `backend/app.py` (FastAPI), `backend/db.py` (SQLite) and `backend/seed.py`, with 31 tests in `tests/test_backend.py`. It serves a frame at any time for four sources (PINN, exact, finite difference, PINN minus finite difference), predictions at any points, sensors with their readings, a CSV download, and the stored audit and inverse results. Checked against the real model: 20000 points are predicted in about 12 ms on the CPU of the machine used for the check (not a CFD comparison). The dashboard blade is not connected to it yet. Also added backend-fed analytics panels (alpha recovery with the true value, audit pass/fail per check, measured against model for any sensor) as dependency-free SVG components with hover, keyboard and table view, on their own page `analytics.html`; checked in a headless browser against the real backend

### 30 and 31 Dec 2026 (Week 3)

- V: pushed the backend and the analytics page (pull request 43). Added `ml/export_inverse.py` (with 10 tests): after `python -m ml.inverse` it writes `frontend/public/inverse_result.json` and `sensor_compare.json`, the files the alpha panel reads. Put fastapi, uvicorn and httpx into `requirements.txt` and the analytics page into the Vite build, which the first push had left out. Followed Soujanya's review of `ml/inverse.py` (`docs/inverse_review.md`): a NaN reading now stops training with a message, `alpha0` must be a positive number, a misspelled weight name is rejected, and five new tests cover these and the far-off starts. The data weight question is still open (her runs and mine disagree)
- Soujanya: review of `ml/inverse.py` (`docs/inverse_review.md`, five comments); finite difference baseline for alpha (`docs/inverse_fd_baseline.md`, `ml/inverse_fd_study.py`)
- V: the blade page now reads its frames from the backend (`/api/frame`, 21 time steps) with a data source choice (PINN, exact solution, finite difference, PINN minus finite difference), a statistics card for the current frame (hottest, coolest, mean), a link to the analytics page and a sensor CSV download. If the backend is not running it falls back to `predictions.json`, as before. Praveen's `AlphaPanel` is now on the page (bottom left) and shows the real `inverse_result.json`. Checked in a headless browser against the real backend and with the backend switched off, no console errors. Clicking a sensor marker does not yet choose the sensor on the analytics page
