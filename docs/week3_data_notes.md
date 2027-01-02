# Week 3 data notes (Soujanya)

Every data file added in Week 3, how it was made, and what it can and cannot be used for. Week 2 files are in `docs/week2_data_notes.md`.
All quantities are non-dimensional: unit cube, t in [0, 1], the start shape sin(pi x) sin(pi y) sin(pi z), zero temperature on the faces.

## 1. What I added this week

| File | What it is | How it was made |
|---|---|---|
| `data/make_inverse_data.py` | Generator and loader for the hidden-alpha datasets | Written by me. `python data/make_inverse_data.py` rewrites the nine files below |
| `data/inverse_alpha<a>_noise<p>.npz` (9 files, about 10 KB each) | Sensor readings where the diffusivity alpha is known but hidden from the model | See section 2 |
| `ml/inverse_fd.py` | Finite difference least-squares fit of alpha (the classical baseline) | Written by me |
| `ml/inverse_fd_study.py` | The baseline on 3 alphas x 3 sensor counts x 3 noise levels, plus a 20-noise-draw spread | Written by me. Writes `outputs/inverse_fd_*.json` |
| `ml/inverse_pinn_study.py` | V's `train_inverse` run on the same datasets | Written by me. Writes `outputs/inverse_pinn_*.json` |
| `ml/inverse_vs_fd.py` | The comparison table and the two figures `docs/inverse_vs_fd_errors.png` and `docs/inverse_vs_fd_time.png` | Written by me |
| `ml/inverse_fd_real.py` | The FD fit on V's real-file cases (16, 8, 4 and 2 sensors, extra noise) | Written by me. Writes `outputs/inverse_fd_real.json` |
| `docs/inverse_fd_baseline.md`, `docs/inverse_vs_fd.md`, `docs/inverse_review.md` | Results and review | Written from the outputs above |

Everything under `outputs/` is generated and git-ignored. Regenerate it with the commands at the bottom of each report.

## 2. The hidden-alpha files
**Names:** `inverse_alpha0.03_noise0.npz` ... `inverse_alpha0.08_noise5.npz`: hidden alpha 0.03, 0.05 or 0.08, with 0, 2 or 5 percent noise.
**Truth:** the exact solution `exp(-3 pi^2 alpha t) sin(pi x) sin(pi y) sin(pi z)` at the chosen alpha, so there is no solver error in the data.
**Noise:** Gaussian with standard deviation `percent / 100 x 1.0`, where 1.0 is the largest temperature the solution can reach. So 2% is 0.02, the same level as `data/sensor_data.csv`. Noisy readings can be slightly negative; nothing is clipped.
**Sensors:** the same 20 positions as `data/sensor_data.csv` (S01 to S20, at least 0.1 from every face), read at 21 times (t = 0, 0.05, ..., 1): 420 readings per file.
**Sensor order:** `sensor_order` lists the sensors so the first 10 and the first 5 are spread through the cube (farthest-point order). `select_sensors(data, n, order)` picks them. The 5-sensor set has a minimum spacing of 0.46, against 0.20 for the first five by name.
**Seeds:** one independent noise draw per file, from the seed 2026 and the file's alpha and noise level.

What is inside each file:

| Key | Shape | Use |
|---|---|---|
| `xyzt` | (420, 4) | Input points (x, y, z, t) |
| `T_measured` | (420, 1) | The noisy readings. **This is what a model may train on** |
| `sensor`, `sensor_id`, `sensor_order` | (420,), (20,), (20,) | Sensor number per reading, names S01 to S20, spread-out order |
| `alpha_true` | scalar | **For scoring only** |
| `T_clean` | (420, 1) | **For scoring only**: the exact temperature at the same points |
| `noise_percent`, `noise_std`, `seed` | scalars | How the file was made |

`load_inverse(path)` returns the readings (`.data`) and the truth (`.alpha_true`, `.T_clean`) in separate fields, so the object a model receives has no alpha in it.
The committed files are reproduced by the generator (a test compares every array to 1e-12).

## 3. Data files added by others this week
Described from the file headers; ask the author for details.
- `ml/sensor_study.py` (V): thins the real file to 16, 8, 4 or 2 training sensors and can add extra noise. Results are in `docs/inverse_results.md`.
- `ml/export_inverse.py` (V): writes `frontend/public/inverse_result.json` and `frontend/public/sensor_compare.json` (measured and predicted values at every sensor, marked train or held-out).
- `backend/db.py` and `backend/seed.py` (V): an SQLite database `outputs/aerotwin.db` built from `data/sensor_data_clean.csv` and the result files. It is generated and never committed.

## 4. The real sensor file, and why alpha comes out low
`data/sensor_data_clean.csv` (407 readings) has Gaussian noise plus a per-sensor bias and a slow drift. V's PINN recovers alpha 7.6 to 12.5% low on it, in every setting. The cause was listed as unknown.
I ran the FD fit on V's exact seven settings (same held-out sensors, same thinned sensors, same extra noise), 3 seeds each, 21 grid points:

| Setting | PINN alpha (V, seed 0) | PINN error | FD alpha (seed 0) | FD error | FD error over 3 seeds (mean, worst) | Held-out RMSE: PINN / FD |
|---|---|---|---|---|---|---|
| 16 sensors (baseline) | 0.0461 | -7.7% | 0.0477 | -4.6% | -4.6%, -4.6% | 0.0241 / 0.0225 |
| 8 sensors | 0.0462 | -7.6% | 0.0481 | -3.8% | -4.7%, -6.3% | 0.0232 / 0.0221 |
| 4 sensors | 0.0449 | -10.1% | 0.0468 | -6.5% | -5.1%, -6.5% | 0.0267 / 0.0239 |
| 2 sensors | 0.0455 | -9.0% | 0.0498 | -0.4% | -3.4%, -6.0% | 0.0273 / 0.0214 |
| 16 sensors, +0.05 extra noise | 0.0449 | -10.2% | 0.0470 | -5.9% | -5.0%, -5.9% | 0.0255 / 0.0234 |
| 16 sensors, +0.10 extra noise | 0.0437 | -12.5% | 0.0464 | -7.2% | -5.4%, -7.2% | 0.0274 / 0.0246 |
| 16 sensors, start 0.2 | 0.0455 | -9.0% | 0.0477 | -4.6% | -4.6%, -4.6% | 0.0260 / 0.0225 |

- The FD fit is **3.4 to 5.4% low on average in every setting** (mean -4.7% over 21 fits, range -7.2% to -0.4%). Fewer sensors and extra noise move it a little, not a lot.
- A classical fit with no training at all is also low, so about 4 to 5 points of the PINN's error come from the data. Earlier I showed the cause is the sensor **drift**: regenerating the file without drift gives +1.1%, without bias -4.8%, noise only +0.2% (`docs/inverse_fd_baseline.md`).
- The PINN is 3 to 9 points lower than FD in each setting (mean 4.7 points). That part is the PINN: its alpha was still rising at the end of training (`docs/inverse_vs_fd.md`).
- Caution: the PINN numbers are V's seed 0 only, and the FD seed-0 column can differ a lot from its 3-seed mean (2 sensors: -0.4% against -3.4%).

## 5. Rules for using these files
1. Train only on `xyzt` and `T_measured`. `alpha_true` and `T_clean` are for scoring after training.
2. Split by sensor, never by row (`ml/sensors.py::split_by_sensor`).
3. Report the error as estimate / true - 1, and say which file and settings.
4. The "+/-" from the FD fit covers random noise only. It says nothing about drift or other faults the model does not contain.

## 6. Limits
- The hidden-alpha data has Gaussian noise only (no bias, drift, spikes or gaps), and comes from the same equation the models use. It is the easy case.
- One noise draw per file. The FD spread over 20 draws is in `docs/inverse_fd_baseline.md`; the PINN has no such study.
- The unit cube, not the real blade. No CAD or mesh file is read yet.
