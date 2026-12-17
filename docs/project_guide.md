# AeroTwin: what each file does and how the parts connect

## The big picture
- Goal: a neural network that predicts temperature T(x, y, z, t) in a turbine blade, trained from the heat equation, and shown as a colour map on a 3D blade.
- Data flow: `ml/` trains a model -> predictions at the blade vertices -> `predictions.json` -> `frontend/` colours the blade.
- `solver/` and `data/` give an independent answer (finite differences, sensors) to check the network against.

## V: ml/ (the model)
| File | Purpose | Used by |
|---|---|---|
| `ml/physics/heat.py` | Exact solution of the heat equation and simple point samplers | Every error check; `loss.py` self-test; `train.py` |
| `ml/models/network.py` | `TemperatureNet`, the MLP (4 inputs, 4x64 tanh, 1 output) | `train.py`, `train_pinn.py`, tests |
| `ml/physics/loss.py` | Our own autograd loss: PDE, cold faces, start shape | `train_pinn.py` (Thu), `audit.py` (Fri) |
| `ml/collocation.py` (Soujanya) | Sobol/random training points, saved as `outputs/collocation.npz` | `train_pinn.py` reads it |
| `ml/train_pinn.py` | Trains with the physics loss only, audits on fresh points, saves `outputs/pinn.pt` | `compare.py`, `export_predictions.py` (Sat) |
| `ml/pinn_deepxde.py` | Same problem with the DeepXDE library; the reference to cross-check our own loss | `docs/pinn_deepxde.md` |
| `ml/train.py`, `ml/evaluate.py`, `ml/experiments.py` | Week 1 supervised baseline, plots and size comparison | Baseline numbers (0.063) |
| `ml/config.yaml` | Seed, alpha, network size, learning rate | All training scripts |

## Soujanya: solver/, data/, notebooks/
| File | Purpose | Used by |
|---|---|---|
| `solver/heat_fd.py` | Finite difference solver (2D and 3D). A non-neural reference answer | `compare.py` error maps; hot-wall reference |
| `data/generate_sensor_data.py` and the CSVs | 20 noisy virtual sensors, cleaned copy | Week 3 sensor fusion; `ml/sensors.py` |
| `data/reference_field.npz` | Reference temperature field | Comparing PINN and FD |
| `notebooks/eda_sensor_data.ipynb` | Looks at noise, dropouts and outliers | Decides how to clean data |
| `ml/collocation.py` | Training point generator | V's training |

## Praveen: frontend/
| File | Purpose |
|---|---|
| `src/components/bladeGeometry.js` | Builds the 3D blade shape: 41 rings x 48 points = 1968 vertices |
| `src/components/Blade3D.jsx` | The Three.js viewer: lights, camera, orbit, blade mesh |
| `src/components/colorMap.js` | Turns a temperature number into a blue-to-red colour per vertex |
| `src/App.jsx` | Page layout and buttons (wireframe, reset view) |
| `scripts/exportMesh.mjs` | Writes `public/mesh_vertices.json`: the 1968 vertices scaled to the unit cube |
| `public/mesh_vertices.json` | The list of points the model must predict at |

## How the model reaches the frontend (the handoff)
1. Praveen exports `mesh_vertices.json`: vertex i has position (x, y, z) in [0, 1].
2. V loads that file in `ml/export_predictions.py` (Sat), builds inputs (x, y, z, t) for each vertex and time, and runs `outputs/pinn.pt`.
3. V writes `frontend/public/predictions.json`: temperatures per time per vertex, same order as the vertices.
4. Praveen's viewer reads it and calls `applyVertexColors(geometry, values, min, max)`. Today the colours come from `fakeField`, a placeholder.
- Everything depends on the vertex order matching, which is why `bladeGeometry.js` order is fixed.
- Honest limit: the model is trained on a unit cube, and the blade is only scaled into that cube. It is a demo link, not blade physics.

## How your files help the others
- **Soujanya:** `exact_solution` is her ground truth for checking the FD solver, and `compare.py` (today) turns her FD field into error maps. Her points file feeds your training.
- **Praveen:** `predictions.json` replaces his fake field with real values. He needs from you: the format `{"n_vertices","times","unit","T"}`.
- **Whole team:** `loss.py` tests and the audit show the numbers are right. This is the evidence for the mid review.

## Viva answers
- **How does the frontend show the model?** The mesh vertices go in as (x, y, z, t), the network returns T, and each T becomes a colour on that vertex.
- **Why a unit cube?** The network trains on normalised inputs. Blade coordinates are scaled to 0..1 and scaled back for display.
- **Why keep the FD solver?** It is an independent check. If PINN and FD agree, neither is likely wrong.
- **Why two PINN implementations?** DeepXDE is a cross-check on our own loss. A bug in one shows up as disagreement.