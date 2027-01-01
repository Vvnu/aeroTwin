# Hybrid forward PINN study

## Setup

The forward PINN was trained with the known diffusivity `alpha = 0.05` and the existing
measured-temperature file `data/sensor_data_clean.csv`. The sensor term is a mean squared
error at sensor locations. Sensors are selected as whole positions, never as individual rows.

Command used:

```powershell
python -m ml.train_pinn --sensors 0 --steps 3000 --n-interior 4096 --name hybrid_0_sensor --seed 42
python -m ml.train_pinn --sensors 5 --steps 3000 --n-interior 4096 --name hybrid_5_sensor --seed 42
python -m ml.train_pinn --sensors 20 --steps 3000 --n-interior 4096 --name hybrid_20_sensor --seed 42
python -m ml.train_pinn --sensors 5 --steps 3000 --n-interior 1024 --name hybrid_5_sensor_1024 --seed 42
```

## Results

| Sensors | Interior collocation | Sensor readings | Relative L2 error | RMS PDE residual | 3000-step total loss |
| ------- | -------------------: | --------------: | ----------------: | ---------------: | -------------------: |
| 0       |                 4096 |               0 |            0.0423 |           0.0194 |              7.23e-4 |
| 5       |                 4096 |             104 |            0.0638 |           0.0255 |              1.85e-3 |
| 20      |                 4096 |             407 |            0.0714 |           0.0271 |              2.13e-3 |
| 5       |                 1024 |             104 |            0.0621 |           0.0264 |              1.75e-3 |

## Findings

- The physics-only run was the only run that met both target checks (relative L2 `< 0.05`
  and residual RMS `< 0.02`) in this one-seed run.
- The real cleaned sensor file contains noise, per-sensor bias, drift, and missing/outlier
  cleanup. Equal-weight measurements move the network away from the exact-physics field.
- Five sensors reduced the sensor-reading RMS to about `4.3e-4` and ten times fewer
  collocation points did not materially change the field error.
- This result is a sign that hybrid loss weighting and sensor filtering need a second study;
  the implementation is complete, but a weight smaller than `1.0` may be needed for noisy data.

Generated model and loss outputs:

- `outputs/hybrid_0_sensor.pt`
- `outputs/hybrid_5_sensor.pt`
- `outputs/hybrid_20_sensor.pt`
- `outputs/hybrid_5_sensor_1024.pt`
