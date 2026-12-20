# Week 2 data notes (Soujanya)

What the data files are, how they were made, and what to watch out for in Week 3.
All quantities are non-dimensional: unit cube, t in [0, 1], alpha = 0.05 (same as `ml/config.yaml`).

## Files

| File | What it is | Made by |
|---|---|---|
| `data/sensor_data.csv` | 20 sensors x 21 times = 420 raw readings, with ground-truth columns | `data/generate_sensor_data.py` |
| `data/sensor_data_clean.csv` | 407 readings after dropping the gaps and the injected spikes; only `x, y, z, t, T_measured` | `data/generate_sensor_data.py` |
| `data/sensor_metadata.json` | true alpha, noise settings, FD accuracy | `data/generate_sensor_data.py` |
| `data/reference_field.npz` | FD solution of the sin-sin-sin case, 21 x 21 x 21 grid, 21 times | `data/generate_sensor_data.py` |
| `data/reference_hotwall.npz` | FD solution with one hot face (x = 1), cold start | `data/generate_hotwall.py` |
| `outputs/collocation.npz` | collocation points (git-ignored, regenerate with `python -m ml.collocation`) | `ml/collocation.py` |

Load the sensor data with `ml/sensors.py`:

```python
from ml.sensors import load_sensors, split_by_sensor, true_alpha
data = load_sensors()                      # 407 readings, 20 sensors
train, val = split_by_sensor(data, n_val=4, seed=0)
xyzt, T = train.to_torch()                 # float32, shapes (N, 4) and (N, 1)
```

## What was done to the readings

- **Truth:** `T = exp(-3 pi^2 alpha t) sin(pi x) sin(pi y) sin(pi z)`.
- **Noise added:** Gaussian, std 0.02. A per-sensor constant bias (std 0.01) and a slow drift (up to 0.04 per unit time) are added on top.
- **Faults injected:** 6 spike outliers of size 0.3 and 7 dropouts (NaN) among the 420 readings.
- **Cleaning, as committed:** `data/generate_sensor_data.py` drops the 7 NaN rows and the 6 injected spikes, using the generator's own `is_outlier` flag, which leaves **407**. This is a best case: a real pipeline does not know which readings are spikes.
- **Cleaning, as a real pipeline would do it:** the notebook's leave-one-out straight-line test does not know the flags. It finds the same 6 spikes and also removes 1 valid reading (sensor S03 at t = 0, right next to a spike), leaving 406. That version is saved by the notebook to `outputs/sensor_data_detected.csv`, not to `data/`.
- **Error that remains:** the cleaned readings differ from the exact solution by an RMS of 0.026. This includes the noise, the bias and the drift.

## What to watch out for

1. **Train only on the cleaned file.** `ml/sensors.py` refuses any file with `T_true` or `is_outlier` columns. Those columns hold the answer.
2. **Split by sensor, not by row.** Readings from one sensor are nearly identical, so a row split leaks. Use `split_by_sensor`.
3. **The signal fades.** Mean |T| over the sensors is 0.58 at t = 0, 0.29 at t = 0.5 and 0.14 at t = 1, against noise of 0.02. Late readings carry less information.
4. **Bias and drift limit what the data can tell us.** A simple fit of alpha to the committed cleaned data (sin-sin-sin shape assumed known) gives 0.0475 when sensor bias and drift are ignored and 0.0525 when one shared offset and drift are fitted. Both are 5% from the true 0.05, further than their printed standard errors (0.0004 and 0.0009). So expect the Week 3 inverse problem to land within a few percent at best, and compare the recovered alpha with `true_alpha()` using that tolerance.
5. **The sensors never touch the faces.** They sit at least 0.1 from every face, so the zero-temperature faces come from the physics loss, not from data.
6. **The detector was tuned on this dataset.** Its settings were chosen on data where the answer is known, so "6 of 6 spikes found" is optimistic for real data. The committed 407-row file does not depend on it.

## Reference fields for validating the PINN

- `reference_field.npz` matches the exact solution to 7.5e-4 (`data/sensor_metadata.json`). Use it for the main comparison with `python -m ml.compare`.
- `reference_hotwall.npz` has no exact formula. Its checks are the maximum principle (0 <= T <= 1), monotone heating, symmetry in y and z, and grid refinement (`tests/test_hotwall.py`). The current `ml/physics/loss.py` has the sin-sin-sin start and zero faces built in, so it cannot train on this case without a change (see the review of that file).

## Hand-off to Week 3

- Training data: `load_sensors()` then `split_by_sensor(...)`.
- Score the inverse problem against `true_alpha()` (0.05).
- Collocation points: `python -m ml.collocation` (Sobol, 8192 interior, 2048 boundary, 1024 initial by default).
