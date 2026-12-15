# DeepXDE PINN for the 3D heat equation

Date: 15 Dec 2026 (Week 2, Day 1). Author: V.

## What it does
- Solves dT/dt = alpha (T_xx + T_yy + T_zz) on the unit cube, alpha = 0.05, inputs (x, y, z, t).
- Trains on the physics only. It never sees the exact solution.
  - PDE residual at 2000 random interior points.
  - T = 0 on the six faces (600 points).
  - T = sin(pi x) sin(pi y) sin(pi z) at t = 0 (600 points).
- Network: 4 hidden layers of 64 tanh units. Adam, learning rate 0.001, 3000 steps, seed 42.
- The exact solution is used only afterwards, to measure the error on 20,000 fresh points.

## Command
```
python -m ml.pinn_deepxde --iterations 3000
```
Takes about 4 minutes on a CPU.

## Result (seed 42, one run)

| Metric | Value |
|---|---|
| Relative L2 error, 20,000 fresh points | 0.0327 (3.3%) |
| RMS PDE residual, 2000 fresh points | 0.0124 |
| Final loss [PDE, cold faces, start shape] | 2.5e-4, 1.4e-4, 7.6e-5 |
| Training time | 230 s |

- Week 2 targets: error below 5% and residual RMS below 0.02. Both are met on this run.
- The supervised baseline from Week 1 got 0.063, but it was trained on exact labels. The PINN does better without any labels.
- Limits: this is one seed on one run. The 3-seed table comes on Sat 19 Dec in `docs/pinn_results.md`.

## A bug caught by the audit
- The first version of this script had a wrong Laplacian. It used the mixed derivatives (T_xx + T_xy + T_xz) instead of T_xx + T_yy + T_zz.
- Training looked fine: the loss and the PDE residual were small.
- The audit against the exact solution gave an error of 0.61, which exposed it.
- Fix: `hessian(y, x, i=k, j=k)` for k = 0, 1, 2.
- Lesson: a small loss only means the network satisfies the equation you wrote. If the equation is wrong, the loss can still be small. Always check against a known answer.

## Viva answers
- **Why can a PINN train without data?** The loss measures how badly the equation, boundaries and start shape are broken. No measured values are needed.
- **What is the residual?** dT/dt minus alpha times the Laplacian of the network output at a point. Zero means the equation holds there.
- **How are the derivatives computed?** By automatic differentiation of the network (DeepXDE `jacobian` and `hessian`).
- **Why test on fresh points?** Low loss on training points could mean the network only memorised them.
- **Why 0.0327 and not lower?** Only 3000 Adam steps and 2000 interior points. More steps, more points and an L-BFGS polish would reduce it.