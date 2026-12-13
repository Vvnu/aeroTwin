# Evaluation: baseline model

Supervised baseline (no physics loss), depth 4, width 64, 3000 steps, batch size 1024,
Adam, learning rate 0.001, seed 42, CPU. All numbers use 20,000 fresh random points unless
stated. Reproduce with `python -m ml.evaluate`, which also saves `docs/loss_curve.png`.

![Training loss](loss_curve.png)

## Overall accuracy

| Metric | Value |
|---|---|
| Final loss (mean of last 100 steps) | 1.78e-04 |
| Relative L2 error | 0.0629 |
| Mean absolute error | 0.0089 |
| Max absolute error | 0.0981 |

## Error over time

| Time range | Relative error |
|---|---|
| 0.0 to 0.2 | 0.0652 |
| 0.2 to 0.4 | 0.0589 |
| 0.4 to 0.6 | 0.0574 |
| 0.6 to 0.8 | 0.0615 |
| 0.8 to 1.0 | 0.0774 |

## Does the model obey the heat equation?

| Check (2000 points) | Value |
|---|---|
| RMS residual of the trained model | 0.1055 |
| Typical size of dT/dt (RMS) | 0.2943 |

## Observations

- The loss falls by about two orders of magnitude and flattens near 1e-4. The spikes late in
  training come from random batches, not from the model getting worse.
- The error is about the same at every time, with a slight rise near t = 1.
- The temperature error is only 6%, but the heat equation residual is about 36% of the size
  of dT/dt. Taking derivatives of a network amplifies small errors, and this model was never
  trained on the equation. This is the reason for the physics loss in Week 2.
- The model is trained on the exact answer, so these numbers show how well a network can
  fit a known function. They do not show that it can solve the problem without answers.