# Finite difference baseline for alpha

Date: 28 Dec 2026 (Week 3, Day 3). Author: Soujanya. Code: `ml/inverse_fd.py`, `ml/inverse_fd_study.py`.
Tests: `tests/test_inverse_fd.py`, `tests/test_inverse_fd_study.py`. Data: `data/inverse_*.npz` (`data/make_inverse_data.py`).

## What this is
The classical answer to the inverse problem, to compare with the PINN. Guess an alpha, run the finite difference solver,
compare the simulated temperature with the sensor readings, and let scipy (`least_squares`) change alpha until the misfit is smallest.
It is told exactly what the PINN is told: the starting shape, zero faces and the readings. Only alpha is unknown, and the true alpha is
used only afterwards, to score the answer.

## The cases (the same grid as V's study)
- Hidden alpha: 0.03, 0.05 and 0.08. Noise: 0, 2 and 5 percent (Gaussian, standard deviation 0.00, 0.02 and 0.05). Sensors: 20, 10 and 5.
- The 10 and 5 sensor cases keep the first sensors of a spread-out order, so they cover the cube.
- Start guess 0.02 (the one V uses). FD grid 21 x 21 x 21. Each fit reads 420, 210 or 105 readings.
- The layout below is the one in the task sheet (alpha, error, time). V's own table was not pushed when this was written, so if
  his columns differ, change these to match.

## Result 1: one fit per case
One noise draw per case, the committed files. "+/-" is the fit's standard error from the random noise only.

**Hidden alpha = 0.05**

| Sensors | Noise | alpha | +/- | Error | Run time (s) | FD solver runs |
|---|---|---|---|---|---|---|
| 20 | 0% | 0.0501 | 0.0000 | +0.2% | 6.9 | 10 |
| 20 | 2% | 0.0499 | 0.0003 | -0.2% | 6.9 | 10 |
| 20 | 5% | 0.0503 | 0.0006 | +0.5% | 6.9 | 10 |
| 10 | 0% | 0.0501 | 0.0000 | +0.2% | 6.9 | 10 |
| 10 | 2% | 0.0499 | 0.0004 | -0.2% | 5.5 | 8 |
| 10 | 5% | 0.0491 | 0.0010 | -1.7% | 7.0 | 10 |
| 5 | 0% | 0.0501 | 0.0000 | +0.2% | 6.6 | 10 |
| 5 | 2% | 0.0499 | 0.0006 | -0.2% | 6.6 | 10 |
| 5 | 5% | 0.0497 | 0.0016 | -0.7% | 6.7 | 10 |

**Hidden alpha = 0.03**

| Sensors | Noise | alpha | +/- | Error | Run time (s) | FD solver runs |
|---|---|---|---|---|---|---|
| 20 | 0% | 0.0301 | 0.0000 | +0.2% | 5.4 | 8 |
| 20 | 2% | 0.0302 | 0.0002 | +0.5% | 7.0 | 10 |
| 20 | 5% | 0.0307 | 0.0004 | +2.3% | 5.4 | 8 |
| 10 | 0% | 0.0301 | 0.0000 | +0.2% | 5.5 | 8 |
| 10 | 2% | 0.0300 | 0.0003 | +0.1% | 5.3 | 8 |
| 10 | 5% | 0.0309 | 0.0007 | +3.0% | 6.9 | 10 |
| 5 | 0% | 0.0300 | 0.0000 | +0.2% | 5.5 | 8 |
| 5 | 2% | 0.0305 | 0.0004 | +1.6% | 5.4 | 8 |
| 5 | 5% | 0.0315 | 0.0012 | +4.9% | 6.7 | 10 |

**Hidden alpha = 0.08**

| Sensors | Noise | alpha | +/- | Error | Run time (s) | FD solver runs |
|---|---|---|---|---|---|---|
| 20 | 0% | 0.0802 | 0.0000 | +0.2% | 6.8 | 10 |
| 20 | 2% | 0.0801 | 0.0004 | +0.1% | 6.8 | 10 |
| 20 | 5% | 0.0805 | 0.0010 | +0.6% | 6.8 | 10 |
| 10 | 0% | 0.0801 | 0.0000 | +0.2% | 8.3 | 12 |
| 10 | 2% | 0.0806 | 0.0007 | +0.8% | 8.3 | 12 |
| 10 | 5% | 0.0836 | 0.0018 | +4.5% | 6.5 | 10 |
| 5 | 0% | 0.0801 | 0.0000 | +0.2% | 7.6 | 12 |
| 5 | 2% | 0.0809 | 0.0012 | +1.2% | 6.7 | 10 |
| 5 | 5% | 0.0836 | 0.0030 | +4.5% | 8.2 | 12 |

- All 27 fits converged, and none ended on the edge of the allowed range.
- The largest error is 4.9% (alpha 0.03, 5 sensors, 5% noise). With 20 sensors it is 2.3% or less.
- A start of 0.2 (four times the true alpha of 0.05) gives the same answer: over the nine alpha = 0.05 cases the two starts differ by 0.0000%. Clean data at all three alphas was also checked from both starts in `tests/test_inverse_fd.py`. So there is no sign of the fit getting stuck in a wrong minimum.

## Result 2: how much does the answer vary? (20 noise draws per case)
One draw can be lucky. Each case was repeated with 20 different noise draws (540 fits in all). Cells show the RMS error / the worst error.
These runs use an 11-point FD grid to keep them fast, which adds a small upward bias of about +1% (it is the +0.8 to +1.3% on the 0% rows).

| Sensors | Noise | alpha = 0.03 | alpha = 0.05 | alpha = 0.08 |
|---|---|---|---|---|
| 20 | 0% | 0.9% / +0.9% | 0.8% / +0.8% | 0.8% / +0.8% |
| 20 | 2% | 1.0% / +1.7% | 1.0% / +1.7% | 1.1% / +1.7% |
| 20 | 5% | 1.6% / +3.5% | 1.7% / +3.4% | 1.6% / +3.6% |
| 10 | 0% | 1.0% / +1.0% | 0.9% / +0.9% | 0.9% / +0.9% |
| 10 | 2% | 1.1% / +2.1% | 1.1% / +1.9% | 1.4% / +3.2% |
| 10 | 5% | 2.0% / +3.8% | 2.0% / +3.9% | 2.6% / +5.6% |
| 5 | 0% | 1.3% / +1.3% | 1.1% / +1.1% | 1.1% / +1.1% |
| 5 | 2% | 1.9% / +5.3% | 1.3% / +2.4% | 1.5% / +3.2% |
| 5 | 5% | 3.4% / -7.0% | 2.9% / -6.8% | 4.3% / +9.2% |

- **No failures.** 0 of 540 fits ended more than 10% from the truth, and every fit converged.
- The worst single error is +9.2% (alpha 0.08, 5 sensors, 5% noise).
- Error grows with noise and as sensors are removed. At 20 sensors the RMS error stays at 1.7% or less, even at 5% noise. At 5 sensors and
  5% noise it is 2.9 to 4.3%.
- The spread of the estimate at 5 sensors and 5% noise is 3 to 4% of alpha. It is a little larger for the fast alpha = 0.08, where the
  signal has decayed to about 0.09 of its start by t = 1, so late readings carry little information.

## Run time
- A fit takes **5.3 to 8.3 s** (mean 6.6 s) on 8 to 12 solver runs. One solver run is about 0.5 s.
- The time **does not depend on the number of sensors** (6.6, 6.7 and 6.7 s for 20, 10 and 5 sensors): the cost is the solver runs.
- These times are from one machine (a Linux server CPU). Run the commands below to get your own.
- V's table has no training times yet, so the comparison with the PINN goes in `docs/inverse_vs_fd.md` (Wed 30 Dec).

## Result 3: the real sensor file (`data/sensor_data_clean.csv`)
The Week 2 file has noise, a per-sensor bias and a slow drift on top of the physics. Both methods end up low on it:

| Method | alpha | Error |
|---|---|---|
| FD fit (this document, 10 solver runs, about 5 s) | 0.0480 | -4.0% |
| PINN (`docs/inverse_results.md`, data weight 1, 8000 steps, 4096 points) | 0.0476 | -4.9% |

Two different methods land 4 to 5% low, so the cause is probably in the data. To test that I regenerated the same file with the faults switched off
one at a time (same sensors, spikes and gaps removed as in the committed file) and fitted it with the FD baseline:

| Faults in the data | alpha | Error |
|---|---|---|
| noise + bias + drift (as committed) | 0.0480 | -4.0% |
| noise + bias (drift removed) | 0.0505 | +1.1% |
| noise + drift (bias removed) | 0.0476 | -4.8% |
| noise only | 0.0501 | +0.2% |

The drift is the cause. An upward drift makes the temperature look as if it decays more slowly, so the fitted alpha is too small. The per-sensor
bias hardly matters. This explains the "+/- 0.0003" printed for the real file: it counts random noise only and says nothing about a drift that
the model does not contain.

## What this shows
- **Recovery does not break down in the range tested.** With the true model and Gaussian noise, 5 sensors and 5% noise are still enough for the
  FD fit to get alpha to within about 3 to 4% (RMS), and about 9% in the worst of 540 fits.
- **The FD fit's weak point is the model, not the noise.** A sensor drift averaging 0.02 per unit time (up to 0.04) costs 4% on the real file, as much as 5% noise does with only 5 sensors.
  If the data have faults the model does not describe, the fit is biased and the error bar does not show it.
- The FD fit is cheap (about 5 s) and shows no sign of getting stuck, so it is a strong baseline. The PINN has to beat it on something other than accuracy
  on this clean setup, for example not needing a solver, or handling a problem with no fast solver.

## Limits
- The FD fit is given the exact start shape, faces and equation, as the PINN is. A real problem may not provide these.
- The synthetic readings have Gaussian noise only (no bias, drift or spikes), except in the real-file table.
- 20 noise draws per case (so the RMS errors have an uncertainty of roughly 15%), and the spread study uses the coarser 11-point grid.
- One hidden alpha per file, a unit cube and synthetic data from the same equation: this is the easy case for any method.

## Reproduce
```
python -m ml.inverse_fd_study main --alphas 0.03 0.05 0.08        # about 3 minutes
python -m ml.inverse_fd_study spread --alpha 0.05 --repeats 20    # about 70 s per alpha
python -m ml.inverse_fd --data data/sensor_data_clean.csv         # the real-file row
```
