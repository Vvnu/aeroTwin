# PINN against the finite difference field

> **Note:** Model made by running `python -m ml.train_pinn` (V's script, default settings, seed 42) on a clean clone, CPU, 231 s. The earlier version of this report used a stand-in model trained before that script was pushed.

Model: `outputs/pinn.pt`. Reference: `reference_field.npz` (finite difference solution, alpha = 0.05). Produced by `ml/compare.py`; every number below comes from that script.

## Result

| Metric | Value |
|---|---|
| Relative L2 error (all FD nodes, all times) | 0.0531 |
| Mean absolute error | 0.0072 |
| Max absolute error | 0.0624 |
| RMS heat equation residual | 0.0239 |
| Max absolute residual | 0.2500 |
| Size of dT/dt for scale (RMS, from the FD field) | 0.2782 |

| Time | Relative L2 error | Max abs error | RMS residual |
|---|---|---|---|
| 0.10 | 0.0388 | 0.0608 | 0.0354 |
| 0.50 | 0.0647 | 0.0486 | 0.0138 |
| 1.00 | 0.1111 | 0.0479 | 0.0149 |

Week 2 targets (from `docs/week2_plan.md`): relative L2 error below 5% and RMS residual below 0.02.
- Relative L2 error 0.0531 on the FD nodes: target NOT met.
- RMS residual 0.0239 on the FD nodes: target NOT met.
- Same model on 20,000 random fresh points (the audit in `ml/train_pinn.py`): relative L2 error 0.0426 (meets the target), RMS residual 0.0195 (meets the target). The Week 2 targets were written for that point set.
- This is **one run of one seed**. The targets are defined as a mean over 3 seeds, so this does not settle them (see `docs/week2_plan.md`).

The error here is measured on every node of the FD grid, including the cold faces where the true temperature is 0, so it is stricter than the 20,000 random points used in `ml/train_pinn.py`, `docs/pinn_deepxde.md` and `ml/evaluate.py`. Compare models with each other using one script, not these numbers with those.

## Figures

![Error maps](compare_pinn_error.png)

*Error = model minus FD field, for z = 0.25, 0.5, 0.75 (columns) and t = 0.1, 0.5, 1 (rows). Red means the model is too hot, blue too cold. One colour scale is shared by all nine panels.*

![Residual maps](compare_pinn_residual.png)

*Residual = |dT/dt - alpha * Laplacian(T)| of the model, same slices and times. Zero means the model obeys the heat equation at that point, whether or not its temperature is right.*

## Where the error is

- Largest single error: -0.0624 at x = 0.40, y = 1.00, z = 1.00, t = 0.00.
- The outer shell (closer than 0.1 to a face) holds 64% of the nodes and 89% of the squared error.
- Away from the faces the relative L2 error is 0.0179 and the RMS residual 0.0176.
- The relative error is largest at t = 1.00 (0.1111).
- Most of the error sits next to the faces. The faces are enforced only through the boundary loss (a soft penalty). V's seed study (`docs/pinn_results.md`) found that training twice as long brought the face error under its limit while a larger boundary weight did not help, so under-training is the likely cause.
- The relative error grows with time while the largest absolute error shrinks. The temperature decays (its peak at the last time is 23% of the peak at the start), so the same absolute error is a bigger fraction of a smaller signal.

## What this does and does not show

- A small error means the temperatures match the FD field. A small residual means the model obeys the heat equation. They can disagree, so both are reported. A model can have a small residual and a wrong answer if the boundary or initial conditions are poorly enforced, and the reverse is also possible.
- The FD field is a reference, not the exact truth. On this grid it differs from the exact solution by about 1e-3 at most (`data/sensor_metadata.json`), far below the errors above.
- The model is for a unit cube, not the turbine blade, so the heatmap on the blade is a stand-in for a real blade result.

## Reproduce

```
python -m ml.compare --model outputs/pinn.pt --report docs/pinn_vs_fd.md
```
