# PINN against the finite difference field

> **Note:** This report was generated from a stand-in PINN (outputs/pinn_standin.pt), trained by Soujanya with V's ml/physics/loss.py on the Sobol points from ml/collocation.py (64 x 4 network, Adam 1e-3, 3000 steps, seed 42), because V's ml/train_pinn.py and pinn.pt were not available on 18 Dec. To replace it with V's model, run the command under Reproduce with --model outputs/pinn.pt and without --note.

Model: `outputs/pinn_standin.pt`. Reference: `reference_field.npz` (finite difference solution, alpha = 0.05). Produced by `ml/compare.py`; every number below comes from that script.

## Result

| Metric | Value |
|---|---|
| Relative L2 error (all FD nodes, all times) | 0.0369 |
| Mean absolute error | 0.0049 |
| Max absolute error | 0.0501 |
| RMS heat equation residual | 0.0170 |
| Max absolute residual | 0.2493 |
| Size of dT/dt for scale (RMS, from the FD field) | 0.2782 |

| Time | Relative L2 error | Max abs error | RMS residual |
|---|---|---|---|
| 0.10 | 0.0269 | 0.0481 | 0.0257 |
| 0.50 | 0.0461 | 0.0359 | 0.0103 |
| 1.00 | 0.0687 | 0.0334 | 0.0087 |

Week 2 targets (from `docs/week2_plan.md`): relative L2 error below 5% and RMS residual below 0.02.
- Relative L2 error 0.0369: target met.
- RMS residual 0.0170: target met.
- This is **one run of one seed**. The targets are defined as a mean over 3 seeds, so this does not settle them; `docs/pinn_results.md` holds the 3-seed table.

The error here is measured on every node of the FD grid, including the cold faces where the true temperature is 0, so it is not the same point set as the 20,000 random points used in `docs/pinn_deepxde.md` and `ml/evaluate.py`. Compare the models with each other using this script, not these numbers with those.

## Figures

![Error maps](compare_pinn_standin_error.png)

*Error = model minus FD field, for z = 0.25, 0.5, 0.75 (columns) and t = 0.1, 0.5, 1 (rows). Red means the model is too hot, blue too cold. One colour scale is shared by all nine panels.*

![Residual maps](compare_pinn_standin_residual.png)

*Residual = |dT/dt - alpha * Laplacian(T)| of the model, same slices and times. Zero means the model obeys the heat equation at that point, whether or not its temperature is right.*

## Where the error is

- Largest single error: -0.0501 at x = 1.00, y = 0.60, z = 1.00, t = 0.00.
- The outer shell (closer than 0.1 to a face) holds 64% of the nodes and 91% of the squared error.
- Away from the faces the relative L2 error is 0.0113 and the RMS residual 0.0114.
- The relative error is largest at t = 1.00 (0.0687).
- Most of the error sits next to the faces. The faces are enforced only through the boundary loss (a soft penalty), so more boundary points or a larger boundary weight is the first thing to try. This is a suggestion from the pattern, not something these runs tested.
- The relative error grows with time while the largest absolute error shrinks. The temperature decays (its peak at the last time is 23% of the peak at the start), so the same absolute error is a bigger fraction of a smaller signal.

## What this does and does not show

- A small error means the temperatures match the FD field. A small residual means the model obeys the heat equation. They can disagree, so both are reported. A model can have a small residual and a wrong answer if the boundary or initial conditions are poorly enforced, and the reverse is also possible.
- The FD field is a reference, not the exact truth. On this grid it differs from the exact solution by about 1e-3 at most (`data/sensor_metadata.json`), far below the errors above.
- The model is for a unit cube, not the turbine blade, so the heatmap on the blade is a stand-in for a real blade result.

## Reproduce

```
python -m ml.compare --model outputs/pinn_standin.pt --report docs/pinn_vs_fd.md
```
