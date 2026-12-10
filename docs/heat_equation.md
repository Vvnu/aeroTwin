# Heat equation

    dT/dt = alpha * (T_xx + T_yy + T_zz)

- T: temperature
- alpha: thermal diffusivity = k / (density * specific heat)
- Left side: how fast a point warms or cools
- Right side: how different it is from its surroundings

## Test case

Unit cube, T = 0 on all faces, starting shape sin(pi x) sin(pi y) sin(pi z).

    T = exp(-3 pi^2 alpha t) sin(pi x) sin(pi y) sin(pi z)

All values are non-dimensional.

## Why the Week 1 model is not a PINN yet

It learns from known answers. In Week 2 the loss also includes the equation
residual (computed with automatic differentiation) plus boundary and initial
conditions, so the answers are no longer needed inside the domain.
