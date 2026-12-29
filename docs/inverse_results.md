# Inverse problem: results so far

Date: 26 Dec 2026 (Week 3, Day 1). Author: V. Code: `ml/inverse.py`, tests: `tests/test_inverse.py`.

## The question
- Forward problem: alpha is known, find the temperature field.
- Inverse problem: alpha is unknown. Given 20 noisy sensor readings, find alpha. This is "Inverse Discovery" in the project brief.
- The true alpha (0.05) is never used for training. It is used only to score the result.

## Method
- alpha is a trainable number stored as log(alpha), so it can never become zero or negative.
- The network and alpha are trained together. The loss has four terms: PDE residual (using the current alpha), cold faces, start shape, and the squared difference to the sensor readings.
- Data: `data/sensor_data_clean.csv` (407 readings from 20 sensors, noise std about 0.024). Four sensors are held out for scoring (`split_by_sensor`).
- Start guess: alpha = 0.02, which is 2.5 times too small.

## Test on clean synthetic data (tests/test_inverse.py)
- Readings made from the exact solution, no noise, small network, 1500 steps, data weight 10.
- Both starts (0.02, 2.5 times too small, and 0.2, 4 times too big) recover alpha within 12% in the tests; in my first check both reached 0.047. A hidden alpha of 0.08 is also found (within 15%).
- The loss is zero (rounding only) at the true alpha for the exact solution, and large for 0.03 or 0.08. So the loss really does point to the right value.

## Real noisy sensor file (one seed, start 0.02)
| Setting | alpha | Error | Field error vs exact | Held-out sensor RMSE |
|---|---|---|---|---|
| data weight 10, 4000 steps, 2048 points | 0.0470 | 6.0% | 0.173 | 0.0358 |
| data weight 1, 4000 steps, 2048 points | 0.0461 | 7.7% | 0.072 | 0.0241 |
| data weight 0.1, 4000 steps, 2048 points | 0.0397 | 20.6% | 0.121 | 0.0417 |
| **data weight 1, 8000 steps, 4096 points** | **0.0476** | **4.9%** | **0.042** | **0.0227** |

## What this shows
- Every run finds alpha within 5 to 8% of the truth (except the weak data weight, 21%). It starts from a guess that is 2.5 times too small.
- A strong data weight (10) gives the best alpha but a worse field: the network chases the noise (field error 0.17).
- Data weight 1 fits better overall. Its held-out RMSE (0.0227 to 0.0241) is about the noise level (0.024), which is the best a model can do on noisy readings.
- Longer training with more points shrinks the alpha error (7.7% to 4.9%) and the field error (0.072 to 0.042).
- All runs give alpha slightly too low. We do not know why yet. A guess is under-training, but a longer run than 8000 steps was not tested, so this is not shown.

## Sensor-count and noise study (28 Dec)
Run with `python -m ml.sensor_study`. Real sensor file, 4000 steps, data weight 1, 2048 interior points, start guess 0.02 unless stated. The same 4 sensors are held out for scoring. ONE seed (0) per setting.

| Setting | alpha | alpha error % | Field L2 | Held-out RMSE |
|---|---|---|---|---|
| 16 sensors (baseline) | 0.0461 | 7.7 | 0.072 | 0.0241 |
| 8 sensors | 0.0462 | 7.6 | 0.069 | 0.0232 |
| 4 sensors | 0.0449 | 10.1 | 0.077 | 0.0267 |
| 2 sensors | 0.0455 | 9.0 | 0.079 | 0.0273 |
| 16 sensors, +0.05 extra noise | 0.0449 | 10.2 | 0.080 | 0.0255 |
| 16 sensors, +0.10 extra noise | 0.0437 | 12.5 | 0.088 | 0.0274 |
| 16 sensors, start 0.2 | 0.0455 | 9.0 | 0.085 | 0.0260 |

What the numbers show
- Alpha stays within 8 to 13% of the truth in every setting, even with only 2 sensors or with extra noise 4 times the file's own noise (0.024 plus 0.10).
- Fewer sensors and more noise make it a little worse (7.6% to 10 to 12.5%), but the steps are small.
- Starting from 0.2 (4 times too high) or 0.02 (2.5 times too low) both end near 0.045 to 0.046, so the start guess does not matter here.
- Every setting is again slightly below 0.05. The error is about the same with 2 and 16 sensors, so the low bias is NOT a sensor-count problem. The cause is still unknown.

Limits of this study
- One seed per setting. Differences of 1 to 3 percentage points (for example 9.0% with 2 sensors against 10.1% with 4) are probably within seed-to-seed spread, so no ranking of those settings should be claimed.
- The 2-sensor and 4-sensor sets are random picks of whole sensors, so a different pick could give a different result.
- The full 3-seed version (`python -m ml.sensor_study`, about 70 minutes) has not been run yet.

## Honest limits
- One seed and one noise level. No spread is known yet.
- Only the start 0.02 was run on the real file. Start 0.2 was tried on clean data only.
- Data is synthetic and made from the same equation, so alpha recovery here is the easy case.
- The 4.9% error is not "proved to vanish with more steps". More runs are needed (Mon 28 Dec: noise and sensor-count study).
- Data weight 1 is the default and the clean-data tests use 10. The best weight for noisy data was chosen from three values only.

## Next
- Other starts (0.2) and 3 seeds on the real file.
- 3 seeds for the sensor-count and noise study (1 seed done on 28 Dec).
- Compare with Soujanya's finite difference baseline for alpha.

## Viva answers
- **How does the network learn alpha?** alpha is a parameter inside the PDE term of the loss. Its gradient flows from the residual, so training moves alpha to the value that makes the equation agree with the sensor data.
- **Why log(alpha)?** It keeps alpha positive and lets the optimiser take steps in relative terms.
- **Why not use the true alpha?** That would be cheating. It is only used afterwards to judge the result.
- **Why not fit the data only?** With 20 noisy sensors the network would memorise the noise. The physics terms keep the field smooth and make alpha meaningful.
- **What does the data weight do?** It trades fitting the sensors against obeying the physics. Too high: it follows noise. Too low: alpha is not pinned down (21% error at 0.1).
- **How do you know it works?** Clean synthetic data with a known alpha (two different values, two starts) comes back right, and held-out sensors give an error near the noise level.