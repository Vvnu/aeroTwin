# Week 2 plan (15 to 21 December 2026)

Written on 15 Dec 2026 after re-checking the whole repository (36 tests pass, frontend lint and build are clean).

## 1. Week 1 check

| Brief requirement | Status | Where |
|---|---|---|
| Define the 3D heat equation | Done | `docs/heat_equation.md`, `ml/physics/heat.py` |
| Basic PyTorch network, T from (x, y, z, t) | Done, supervised only | `ml/models/network.py`, 6.3% error |
| React app with a 3D canvas and a base blade mesh | Done | `frontend/`, procedural blade, wireframe and reset buttons |
| Extras | Done | 3D finite difference solver, 420 synthetic sensor readings, EDA notebook, loss curve and evaluation, 36 tests |

## 2. Problems found

1. **Commit attribution.** The 14 Dec commit on `vini` (`docs: add work distribution`) is authored by `GitHub Copilot <copilot@github.com>`, not by V's email. If the SOP count goes by author, V has no commit for 14 Dec.
2. **Lead does not merge yet.** Pull requests #12 to #14 were merged by their own authors. The SOP says the Team Lead reviews and merges.
3. **Work Distribution Document** covered Week 1 only. The SOP asks for week-wise tasks. It is replaced by the new `docs/work_distribution.md`.
4. **README log** had vague 14 Dec lines. They now name the real commits.
5. **Scope gaps to state openly:** heat conduction only (the brief also mentions Navier-Stokes), a unit cube instead of the real blade, a procedural blade instead of CAD, and the model is not yet connected to the viewer.

## 3. Goal and targets

Goal: a PINN trained from the physics only, and its temperatures shown as a heatmap on the blade.

Feasibility test on 15 Dec (DeepXDE 1.15.1, PyTorch backend, 3D heat equation, 3000 Adam iterations, 2000 interior, 600 boundary and 600 initial points, CPU):

| | Supervised baseline | PINN test run |
|---|---|---|
| Training data used | exact answers | none, physics only |
| Relative L2 error on fresh points | 0.063 | 0.036 |
| RMS heat equation residual | 0.1055 | 0.013 |
| Training time | seconds | 187 s |

This is one run, so treat it as a sign that Week 2 is feasible, not as a result.
Targets for the mid review (set from this run): error below 5% and residual RMS below 0.02 on fresh points, as mean over 3 seeds.

## 4. Daily plan

Each cell is one real commit on the member's own branch.

| Day | V (`vini`): PINN | Soujanya (`feature/Intern_Soujanya`): physics and data | Praveen (`Praveen`): dashboard |
|---|---|---|---|
| Tue 15 | Install DeepXDE, run `python -m ml.pinn_deepxde`, record results in `docs/pinn_deepxde.md`, add a 40-iteration smoke test | `ml/collocation.py`: generate interior, boundary and initial points (random and Sobol), save `outputs/collocation.npz`, with tests | `colorMap.js`: map a scalar to colours and set vertex colours; show a fake field on the blade |
| Wed 16 | `ml/physics/loss.py`: the physics loss written in plain PyTorch autograd (PDE, boundary and initial terms), with tests | Hot-wall reference: one hot face, FD solution saved to `data/reference_hotwall.npz`, with tests | Export blade vertices, scaled to the unit cube, to `frontend/public/mesh_vertices.json` |
| Thu 17 | `ml/train_pinn.py`: train with your own loss and Soujanya's collocation file, log each loss term | `ml/compare.py`: error and residual maps against the FD field at 3 slices and 3 times | Colour legend with min and max, and a loader for `predictions.json` with loading and error states |
| Fri 18 | `ml/audit.py` and `docs/physics_audit.md`: residual, boundary and initial error, maximum principle, and error inside an interior box that had no collocation points | Run `compare.py` on V's model, write `docs/pinn_vs_fd.md`, review V's `loss.py` in the pull request | Demo data at 3 times, time dropdown, smooth gradient check, `docs/heatmap_demo.png` |
| Sat 19 | `ml/export_predictions.py` writes `frontend/public/predictions.json`, 3-seed table in `docs/pinn_results.md` | `ml/sensors.py` loads the cleaned sensor CSV for Week 3, and `docs/week2_data_notes.md` | Use the real `predictions.json`, update the frontend README and screenshot |
| Sun 20 | Mid review dry run: run everything end to end, add your Week 2 viva answers | Same dry run, add your viva answers | Same dry run, add your viva answers |

The days that matter for the SOP are every day from 15 to 20.

## 5. Handoffs between members

1. **Collocation file** `outputs/collocation.npz` (Soujanya to V): arrays `domain`, `boundary`, `initial`, each shaped (N, 4) with columns x, y, z, t in [0, 1]. Boundary points have a coordinate equal to 0 or 1. Initial points have t = 0.
2. **Mesh vertices** `frontend/public/mesh_vertices.json` (Praveen to V): `{"n_vertices": N, "vertices": [[x, y, z], ...]}` in the same order as the geometry's position array, each axis scaled to [0, 1]. Write the scale factors in the frontend README.
3. **Predictions** `frontend/public/predictions.json` (V to Praveen): `{"n_vertices": N, "times": [...], "unit": "non-dimensional", "T": [[N values for each time], ...]}`.

The blade is a thin surface, and the model solves heat in a cube. Mapping the blade into the cube makes the heatmap a stand-in, not a physical result. Say that in the review.

## 6. Mid review checklist

- Physics audit with numbers: residual, held-out region, boundary and initial error, maximum principle, comparison with the FD field
- Heatmap on the blade from real predictions, with a legend
- 3-seed results table
- `python -m pytest` passes, `npm run build` passes, README log is current
- Work Distribution Document submitted before the review
- Social media video prepared (the SOP scores it)
- All three members attend

## 7. Commit-day plan

The mid review is between 20 and 27 Dec. For a review on the 20th, the 14-day window is 7 to 20 Dec, and each member needs commits on 10 different days of it. The project days in that window are 10 to 20 Dec, so only 1 missed day is allowed.

| Member | Own commit days so far | Needs by the 20th | Slack |
|---|---|---|---|
| V | 10, 11, 12, 13 (14 is the Copilot commit) | all of 15 to 20 | 0, or 1 if the Copilot commit counts |
| Soujanya | 10, 11, 12, 13, 14 | 5 of 15 to 20 | 1 |
| Praveen | 11, 12, 13, 14 | all of 15 to 20 | 0 |

Rules:

- Check `git config user.email` is your GitHub email, and check the commit shows your avatar on GitHub
- Do not let an AI tool commit for you
- One real commit a day on your own branch, no empty or one-character commits
- Open a pull request when a task works. Only V merges, after tests pass

## 8. Ask the mentor

1. The exact date and time of the mid review
2. Is heat conduction alone acceptable, or must Navier-Stokes or thermal stress appear?
3. Is a procedural blade acceptable, or is a CAD mesh expected?
4. How does the dashboard count commits: by author email or by branch?

## 9. Viva questions for Week 2

- What is a collocation point, and why are there no labels at them?
- How does autograd give T_t and T_xx?
- Why does the loss have a PDE term, a boundary term and an initial term, and what happens if one dominates?
- How does DeepXDE differ from your own loss?
- What does the physics audit prove, and what does it not prove?
- Why can the error be small while the residual is large (and the reverse)?

## 10. Resources

- DeepXDE docs and demos: https://deepxde.readthedocs.io/
- DeepXDE paper: https://arxiv.org/abs/1907.04502
- Raissi, Perdikaris and Karniadakis, PINNs: https://arxiv.org/abs/1711.10561
- Wang, Teng and Perdikaris, why PINN losses need balancing: https://arxiv.org/abs/2001.04536