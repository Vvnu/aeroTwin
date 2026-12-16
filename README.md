# AeroTwin

Physics-informed neural network (PINN) digital twin of temperature in a turbine blade.
Infotact Solutions internship project, 10 Dec 2026 to 10 Jan 2027.

## Current status

Week 1 of 4, as of 13 Dec 2026. The model does **not** use a physics loss yet, and the
blade is a generated placeholder shape that is not connected to the model.

| Part                                          | Status               |
| --------------------------------------------- | -------------------- |
| 3D heat equation and exact test solution      | Done                 |
| Baseline PyTorch model (supervised, 3D)       | Done                 |
| Boundary and initial point sampling           | Done                 |
| Finite difference solver (2D and 3D)          | Done                 |
| Training loss curve and evaluation script     | Done                 |
| Synthetic noisy sensor data                   | Done                 |
| 3D blade viewer (React + Three.js)            | Done, no heatmap yet |
| Physics loss with DeepXDE, collocation points | Week 2               |
| Temperature heatmap on the blade              | Mid review           |
| Inverse problem, time slider                  | Week 3               |
| GPU optimisation, comparison charts           | Week 4               |
| FastAPI backend, SQLite, deployment           | Planned              |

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

Tests (expect 25 passed):

```bash
python -m pytest
```

Baseline model (about 6.3% relative L2 error):

```bash
python -m ml.train
```

Evaluation (saves `docs/loss_curve.png` and prints accuracy and heat equation checks):

```bash
python -m ml.evaluate
```

Network size comparison (writes nothing, prints a table):

```bash
python -m ml.experiments
```

Finite difference solver demo:

```bash
python solver/heat_fd.py
```

Dashboard:

```bash
cd frontend
npm install
npm run dev
```

Open the address that `npm run dev` prints, usually http://localhost:5173. You should see
the blade. Drag to rotate and scroll to zoom. Stop the server with Ctrl+C.

## Structure

- `ml/physics/` 3D heat equation, exact solution, point sampling
- `ml/models/` neural network
- `ml/train.py` baseline training script
- `ml/evaluate.py` loss curve and evaluation of the baseline
- `ml/experiments.py` network size comparison
- `data/` synthetic sensor data and the finite difference reference field
- `solver/heat_fd.py` finite difference solver (2D and 3D)
- `frontend/` React and Three.js dashboard
- `tests/` automated checks
- `docs/` explanations, experiment results, viva preparation, task split

## Known limitations

- The solver and model use a unit cube, not the real blade geometry.
- Sensor data will be synthetic.
- The model learns from known answers; the physics loss is Week 2.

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

- V: reviewed merged data and frontend work and added the team work distribution document
- Soujanya: continued preparation of the data analysis and final sensor-data review
- Praveen: prepared the frontend README and dashboard screenshot for review

