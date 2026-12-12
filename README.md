# AeroTwin

Physics-informed neural network (PINN) digital twin of temperature in a turbine blade.
Infotact Solutions internship project, 10 Dec 2026 to 10 Jan 2027.

## Current status

Week 1 of 4. The model does **not** use a physics loss yet, and the blade is a
generated placeholder shape that is not connected to the model.

| Part | Status |
|---|---|
| Heat equation and exact test solution | Done |
| Baseline PyTorch model (supervised) | Done |
| 3D blade viewer (React + Three.js) | In progress (Member 3) |
| Physics loss with DeepXDE, collocation points | Week 2 |
| Temperature heatmap | Mid review |
| Inverse problem, time slider | Week 3 |
| GPU optimisation, comparison charts | Week 4 |
| FastAPI backend, SQLite, deployment | Planned |

## Run

```bash
pip install -r requirements.txt
python -m pytest
python -m ml.train

cd frontend
npm install
npm run dev
```

## Structure

- `ml/physics/` heat equation
- `ml/models/` neural network
- `ml/train.py` training script
- `frontend/` 3D dashboard
- `tests/` automated checks
- `docs/` explanations

## Progress log

### 10 Dec 2026
- Set up the repository structure
- Added the 3D heat equation with an exact solution for validation
- Built the baseline network (4 inputs, 4 tanh layers of 64, 1 output)
- Trained it for 3000 steps on CPU: relative L2 error 0.0629 (about 6.3%)
- Added 3 tests, all passing
- Added viva questions and reading list in `docs/viva_prep.md`
- Split Week 1 tasks across the three members (`docs/week1_tasks.md`)
- Reassigned the 3D viewer to Member 3 and updated the Week 1 task split
- Prepared the day-wise Week 1 task sheet for all three members

### 11 Dec 2026
- Added boundary and initial point sampling with 3 tests (6 tests passing)

### 12 Dec 2026
- Compared three network sizes (`ml/experiments.py`); results in `docs/experiments.md`. Kept 4 x 64.