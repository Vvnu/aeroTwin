# PINN results: 3 seeds, 3000 and 6000 steps

Date: 19 Dec 2026 (Week 2, Day 5). Author: V. Code: `ml/seed_study.py`, `ml/audit.py`, `ml/export_predictions.py`.

## Setup
- Network 4 x 64 tanh (12,865 weights), Adam with cosine learning-rate decay, learning rate 0.001, full batch.
- Points per run: 4096 interior, 1024 boundary, 1024 initial (Sobol). The seed changes the network start AND the points.
- Loss weights all 1. No exact-solution labels are used for training.
- Every model is audited on the same 20,000 fresh points (`ml/audit.py`).
- Command: `python -m ml.seed_study --seeds 42 1 2 --steps 3000` (about 4 minutes per seed on a CPU), or `--steps 6000`.

## Result A: 3000 steps
| Seed | L2 error | Residual RMS | Faces max abs T | Start-shape RMS | T min |
|---|---|---|---|---|---|
| 42 | 0.0412 | 0.0188 | 0.0559 | 0.0115 | -0.0537 |
| 1 | 0.0449 | 0.0182 | 0.0579 | 0.0142 | -0.0559 |
| 2 | 0.0505 | 0.0220 | 0.0586 | 0.0159 | -0.0487 |
| **mean** | **0.0455** | **0.0197** | **0.0575** | **0.0139** | **-0.0528** |
| std | 0.0047 | 0.0021 | 0.0014 | 0.0022 | 0.0037 |

- Week 2 target (mean error below 0.05, mean residual below 0.02): met, but the residual only barely (0.0197).
- Seed 2 alone misses both targets (0.0505 and 0.0220). One seed can mislead, which is why we report three.
- The faces check (limit 0.05) fails on every seed, so it is systematic, not bad luck.

## Result B: 6000 steps
| Seed | L2 error | Residual RMS | Faces max abs T | Start-shape RMS | T min |
|---|---|---|---|---|---|
| 42 | 0.0227 | 0.0102 | 0.0408 | 0.0061 | -0.0383 |
| 1 | 0.0214 | 0.0093 | 0.0322 | 0.0059 | -0.0300 |
| 2 | 0.0209 | 0.0116 | 0.0345 | 0.0066 | -0.0246 |
| **mean** | **0.0217** | **0.0104** | **0.0358** | **0.0062** | **-0.0310** |
| std | 0.0009 | 0.0012 | 0.0045 | 0.0004 | 0.0069 |

## What this tells us
- Doubling the steps halves the error (0.0455 to 0.0217) and the residual (0.0197 to 0.0104). Every seed now meets both targets with margin.
- The spread between seeds also shrinks (error std 0.0047 to 0.0009).
- The faces check now passes on all three seeds (largest 0.0408, limit 0.05). This answers the Friday audit: the face error was under-training, not a wrong loss weight (raising the boundary weight to 5 did not help).
- The maximum-principle check still fails slightly: T min is -0.031 on average, while the check allows -0.02. The model still dips a little below zero somewhere.
- The loss was still falling at 3000 steps, so we do not know where 6000 stops improving. This was not tested.
- Cost: 6000 steps take about twice as long (about 4 minutes on my machine, 8 on a slower laptop).

## Honest limits
- Three seeds is a small sample. The std values are rough.
- The audit uses the exact solution of one smooth case (unit cube, cold faces, one sine mode). It says nothing about the real blade.
- The 0.05 limit on the faces and the -0.02 limit on T are my own choices, not from the brief.
- The numbers in Result B come from my session. Your machine will give close but not identical values.

## What the frontend shows
- `python -m ml.export_predictions` evaluates the model at the 1968 blade vertices (from `frontend/public/mesh_vertices.json`) at 11 times (0 to 1) and writes `frontend/public/predictions.json`.
- The file has `times`, `values` (one row per time, one number per vertex), `min`, `max`, plus a unit note. `frontend/src/App.jsx` checks `times` and `values`.
- At those vertices the model's error against the exact solution is 0.015 (6000-step model).
- T is dimensionless (the start shape peaks at 1). It is not a temperature in kelvin. `--display-range 300 1100` maps it to the demo scale for display only, and the file says so.
- The blade vertices are only scaled into the unit cube. The picture is the model's field at the blade's positions, not a simulation of the blade.

## Viva answers
- **Why 3 seeds?** One run can be lucky or unlucky. The mean and spread show whether the result is reliable.
- **What changed with more steps?** The error halved and the face error dropped under the limit. The model was under-trained at 3000 steps.
- **What does the seed change?** Both the starting weights and the random training points.
- **Is the blade physics real?** No. The model solves heat on a cube. The blade is a display surface for it. Real blade geometry and boundary conditions are later work.