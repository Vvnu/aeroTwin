# Mid review checklist

Prepared 20 Dec 2026 (Week 2, Day 6). Verified on a fresh clone of `main` on 20 Dec, except where marked.

## 1. Before the review (SOP)
- [ ] Ask the mentor for the exact review date and time (the SOP says between 20 and 27 Dec).
- [ ] Work Distribution Document is on `main`: `docs/work_distribution.md` (done, replaced on 16 Dec).
- [ ] Every member has commits on at least 10 different days in the 14 days before the review, in their own branch, under their own email. See section 5.
- [ ] Everything is merged into `main` by the lead (PRs, not direct pushes).
- [ ] Each member can answer the viva questions for their own part and the whole chain: `docs/viva_prep.md` (V), `docs/viva_praveen.md`, and Soujanya's file (missing on 20 Dec).

## 2. Demo script (about 10 minutes, all commands from the repo root)
| Step | Command | What you should see |
|---|---|---|
| 1 | `python -m pytest -q` | 111 passed |
| 2 | `python -m ml.physics.loss` | exact solution gives about 1e-33, a random network 0.07 to 0.2 |
| 3 | `python -m ml.train_pinn --steps 6000` | falls to about 2e-4; error 0.023, residual 0.011 |
| 4 | `python -m ml.audit` | 5 of 6 checks PASS; max principle FAIL (min about -0.038) |
| 5 | `python -m ml.export_predictions` | 11 times x 1968 vertices; error vs exact at vertices about 0.015 |
| 6 | `python -m ml.compare --model outputs/pinn.pt` | error against the finite difference field about 0.030 |
| 7 | `cd frontend && npm run dev` | blade with heatmap, legend 0 to 1, time dropdown cools the blade |
- Step 3 takes 4 to 15 minutes depending on the machine. Train beforehand and show the log, or use `--steps 3000` live.
- Windows only: if step 5 prints `OMP: Error #15`, run `$env:KMP_DUPLICATE_LIB_OK="TRUE"` first.

## 3. Numbers to quote (all from our own runs)
| Claim | Value | Where |
|---|---|---|
| Supervised baseline (Week 1, uses exact labels) | 0.063 | `docs/evaluation.md` |
| DeepXDE PINN, 3000 steps, seed 42 | 0.0327, residual 0.0124 | `docs/pinn_deepxde.md` |
| Own PINN, 3000 steps, 3 seeds (mean) | 0.0455, residual 0.0197 | `docs/pinn_results.md` |
| Own PINN, 6000 steps, 3 seeds (mean) | 0.0217, residual 0.0104 | `docs/pinn_results.md` |
| Own PINN 6000 steps against the finite difference field | 0.0299 | `ml.compare` (20 Dec) |
| Hole test penalty, small / large box | 1.1x / 1.7x | `docs/physics_audit.md` |
| Targets | error < 0.05, residual < 0.02 | `docs/week2_plan.md` |
- The 6000-step 3-seed numbers come from V's session (Claude's environment); V's own machine matched for seed 42 (0.0232 / 0.0106 training, 0.0227 audit).

## 4. Say these limits yourself before they are asked
- The model solves heat on a unit cube with cold faces. The blade is only scaled into the cube, so the heatmap is the model's field at the blade's positions, not a simulation of the blade. Values are dimensionless.
- One check still fails: the maximum principle (the model dips to about -0.038; the true value never goes below 0).
- Heat conduction only; the brief also mentions airflow (Navier-Stokes), not started.
- The audit uses one smooth exact solution; it does not cover sharp or moving heat sources.
- `docs/pinn_vs_fd.md` used a stand-in model; the same script with our model gives 0.0299 (see step 6).
- Sensor data is synthetic. The inverse problem is Week 3.
- The 14 Dec commit on `vini` was authored by GitHub Copilot, not V.

## 5. Commit days (own branch, own email, 10 to 19 Dec, checked on GitHub)
| Member | Days with a commit | Count | Needed |
|---|---|---|---|
| V (`vini`) | 10, 11, 12, 13, 15, 16, 17, 18, 19 | 9 (+ 20 Dec commit = 10) | 10 |
| Soujanya | 10 to 19 | 10 | 10 |
| Praveen | 10 to 19 (and 20) | 10 (11 with 20 Dec) | 10 |
- V has no slack: the 20 Dec commit must land before midnight. The 14 Dec Copilot commit is not counted.
- If the review is later than 20 Dec, the window moves and more days are available.

## 6. Open items
- [ ] Soujanya: `ml/sensors.py`, `docs/week2_data_notes.md` and her viva file were not on GitHub on 20 Dec evening.
- [ ] Rerun `docs/pinn_vs_fd.md` with `outputs/pinn.pt` (command in that file, remove `--note`) so the report uses the real model.
- [ ] Mac / GPU machines: pull `tests/test_pinn_deepxde.py` (fixed on 20 Dec) and rerun `pytest`. I could not run it on a Mac; the cause was confirmed on Linux (DeepXDE was being imported into the test process), but the full fix is not yet verified on the Mac.
- [ ] Longer training (more than 6000 steps) was not tested; the max principle check might pass.

## 7. Questions for the mentor
1. What is the exact date and time of the mid review?
2. Is heat conduction alone enough for the mid review, or must airflow be included?
3. Is the procedural blade acceptable, or do you expect a CAD blade?
4. How are commits counted: by author email, or by branch? Does a commit made through GitHub Copilot count?

## 8. Plan after the review (Week 3, 20 to 27 Dec)
- Inverse problem: recover an unknown parameter (for example alpha) from the noisy sensor data.
- Time slider on the dashboard, the sensor loader (`ml/sensors.py`).
- Try the extra training and weight ideas to fix the maximum principle check.