# Inverse PINN against the finite difference fit

Date: 30 Dec 2026 (Week 3, Day 5). Author: Soujanya.
Code: `ml/inverse_pinn_study.py` (runs V's `train_inverse` on the hidden-alpha data), `ml/inverse_vs_fd.py` (this table and the figures),
`ml/inverse_fd.py` and `ml/inverse_fd_study.py` (the finite difference fit). Tests: `tests/test_inverse_vs_fd.py`.

## The question
Both methods are asked for the same thing: the thermal diffusivity alpha, from temperature readings at a few sensors. The finite difference (FD) fit
runs the solver for trial values of alpha and keeps the one that matches the readings. The PINN makes alpha a trainable number next to the network.
How do they compare in accuracy and run time, and what happens with few or noisy sensors?

## Setup
- Data: `data/inverse_alpha0.05_noise*.npz`, hidden alpha = 0.05. Sensor counts 20, 10 and 5 (spread-out order); noise 0, 2 and 5 percent (Gaussian).
- The same readings for both methods, the same start guess (0.02). The true alpha is used only to score the result afterwards.
- FD fit: 21-point grid, 8 to 12 solver runs per fit (`docs/inverse_fd_baseline.md`).
- PINN: V's `train_inverse`. **Small** setting: a 32 x 3 network, 2500 steps, 1024 collocation points, about 20 s. **Large** setting: 64 x 4, 4000 steps, 2048 points, about
  160 to 180 s. V's full setting (64 x 4, 8000 steps, 4096 points) would take an estimated ten minutes per case (I did not time it), too long for 18 cases, so it was not run. Data weight 1 is V's default; weight 10 is the alternative.
- One seed, one CPU. Times are from one machine and will differ on yours.

## Table: estimate of alpha (error, run time)
Each cell is the estimate of alpha, then in brackets its error (estimate / true - 1) and the run time. The true alpha is 0.05. A dash means that case was not run.

| Sensors | Noise | FD fit | PINN small, data weight 1 | PINN small, data weight 10 | PINN large, data weight 1 | PINN large, data weight 10 |
|---|---|---|---|---|---|---|
| 20 | 0% | 0.0501 (+0.2%, 7 s) | 0.0448 (-10.4%, 22 s) | 0.0466 (-6.9%, 22 s) | - | - |
| 20 | 2% | 0.0499 (-0.2%, 7 s) | 0.0445 (-11.0%, 20 s) | 0.0462 (-7.6%, 20 s) | 0.0485 (-3.0%, 159 s) | - |
| 20 | 5% | 0.0503 (+0.5%, 7 s) | 0.0448 (-10.3%, 17 s) | 0.0463 (-7.5%, 19 s) | - | - |
| 10 | 0% | 0.0501 (+0.2%, 7 s) | 0.0437 (-12.6%, 19 s) | 0.0463 (-7.3%, 23 s) | - | - |
| 10 | 2% | 0.0499 (-0.2%, 6 s) | 0.0435 (-13.0%, 19 s) | 0.0464 (-7.3%, 21 s) | - | - |
| 10 | 5% | 0.0491 (-1.7%, 7 s) | 0.0428 (-14.4%, 17 s) | 0.0452 (-9.6%, 18 s) | - | - |
| 5 | 0% | 0.0501 (+0.2%, 7 s) | 0.0397 (-20.7%, 20 s) | 0.0444 (-11.1%, 17 s) | - | - |
| 5 | 2% | 0.0499 (-0.2%, 7 s) | 0.0396 (-20.7%, 28 s) | 0.0440 (-12.0%, 17 s) | - | - |
| 5 | 5% | 0.0497 (-0.7%, 7 s) | 0.0400 (-20.0%, 25 s) | 0.0439 (-12.3%, 17 s) | 0.0461 (-7.8%, 164 s) | 0.0458 (-8.5%, 184 s) |

## Figures

![Error by sensor count and noise](inverse_vs_fd_errors.png)

*The error of each method in every case. The FD fit is the blue bar; the small PINN is orange (weight 1) and green (weight 10); the black markers are the large PINN.*

![Estimate against run time](inverse_vs_fd_time.png)

*The estimate of alpha as the run goes on, for 20 sensors and 2% noise. The PINN curves use step number scaled to the run time. The FD curve is one point per solver run.*

## What the results show
- **FD fit:** within 1.7% of the truth in all nine cases, in 5.5 to 7 s. Neither the sensor count nor the noise changes its time, because the cost is the solver runs, not the readings.
- **Small PINN:** always too low, by 10 to 21% with weight 1 and 7 to 12% with weight 10, in 17 to 28 s.
- **Few sensors hurt the PINN more than noise does.** With weight 1 its error goes from -10.6% (20 sensors) to -13.3% (10) to -20.5% (5). Across noise levels the mean error is almost flat
  (-14.6%, -14.9% and -14.9% at 0, 2 and 5% noise). The PINN's error here looks mostly like a training error, not a noise error. The FD fit barely notices either change: -0.7% with 5 sensors and 5% noise.
- **A bigger network and longer training help, but cost 8 times the time.** For 20 sensors and 2% noise the error falls from -11.0% (20 s) to -3.0% (159 s). In the hardest case (5 sensors, 5% noise) it is -7.8% with weight 1 and -8.5% with weight 10, in 164 and 184 s, and still much worse than the FD fit's -0.7% in 7 s.
- **Part of the PINN's error is unfinished training.** In the weight-1 runs alpha is still creeping up as the learning rate decays to zero. In the hardest large run it goes 0.0366, 0.0426, 0.0453 and 0.0461 at a quarter, half, three quarters and the end of the run. I did not run longer to see where it stops. The time figure also shows the small PINN overshooting to 0.076 early before settling.
- **Data weight:** weight 10 helps the small PINN a lot (for example 5 sensors and 5% noise: -20.0% to -12.3%) but not the large one in the hardest case (-7.8% against -8.5%, one seed each). So the case for a larger weight is not settled. My Day 4 review said the default of 1 was too small for sparse data. It is too small for the small network. The large-network result does not show it, and a weight study over several seeds has to decide.
- **The real sensor file** (Week 2, with bias and drift): FD 0.0480 (-4.0%) and V's PINN 0.0476 (-4.9%). For the FD fit I showed the cause is the sensor drift (see `docs/inverse_fd_baseline.md`). The PINN ends in the same place, which suggests the same cause, but I did not test the PINN on data without drift.

## Conclusion
On this problem, the finite difference fit is both more accurate and much faster than the PINN, in every case I ran: within 2% in about 7 s, against 3 to 21% low in 20 to 180 s. The PINN's error
appears to come mainly from training: it shrinks with a larger network and longer training, and it depends on the number of sensors far more than on the noise. In the hardest case (5 sensors, 5% noise) it was still about 8% off after three minutes.
This does not show the PINN is a bad method. The cube, the equation, the start shape and the faces are all known exactly, which is the easy case for a solver. A PINN may pay off where there is no fast solver, or the geometry is awkward (the real blade); this study does not test that.
For this project, use the FD fit as the reference answer and the PINN as the neural method to be judged against it.

## Limits
- The PINN was run with reduced settings, one seed, and at alpha = 0.05 only. The "large" setting has three runs. With V's full setting and three seeds it would likely do better, and I do not know by how much.
- The FD fit assumes the exact solver for the same equation that made the data. The synthetic readings have Gaussian noise only.
- Run times come from one CPU, and the FD times vary by 1 or 2 s between runs.
- The noise draws are one per case. `docs/inverse_fd_baseline.md` shows the spread of the FD fit over 20 draws. The PINN has no such study yet.

## Reproduce
```
python -m ml.inverse_fd_study main --alphas 0.05                                  # FD, about 1 minute
python -m ml.inverse_pinn_study --alpha 0.05 --weights 1 --steps 2500 --out outputs/inverse_pinn_a0.05_w1.json     # about 3 minutes
python -m ml.inverse_pinn_study --alpha 0.05 --weights 10 --steps 2500 --out outputs/inverse_pinn_a0.05_w10.json   # about 3 minutes
python -m ml.inverse_pinn_study --alpha 0.05 --sensors 20 --noise 2 --weights 1 --steps 4000 --width 64 --depth 4 --points 2048 --out outputs/inverse_pinn_big_a.json
python -m ml.inverse_pinn_study --alpha 0.05 --sensors 5 --noise 5 --weights 1 --steps 4000 --width 64 --depth 4 --points 2048 --out outputs/inverse_pinn_big_b.json
python -m ml.inverse_pinn_study --alpha 0.05 --sensors 5 --noise 5 --weights 10 --steps 4000 --width 64 --depth 4 --points 2048 --out outputs/inverse_pinn_big_c.json
python -m ml.inverse_vs_fd --fd outputs/inverse_fd_main_0.05_start0.02.json --pinn outputs/inverse_pinn_a0.05_w1.json outputs/inverse_pinn_a0.05_w10.json outputs/inverse_pinn_big_a.json outputs/inverse_pinn_big_b.json outputs/inverse_pinn_big_c.json
```
