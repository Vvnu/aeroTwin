# Finite Difference Method Notes (AeroTwin)

Purpose: explain the numerical method behind our reference heat solver. This
solver is the "ground truth" generator for the PINN (training data, validation,
and the inverse problem for thermal diffusivity).

## 1. The PDE

Heat (diffusion) equation in 3D, constant diffusivity `alpha` (m^2/s):

    du/dt = alpha * (d2u/dx2 + d2u/dy2 + d2u/dz2)    on (x, y, z) in [0, Lx] x [0, Ly] x [0, Lz], t > 0

`u(x, y, t)` is temperature. Here `alpha = k / (rho * c_p)`, where `k` is
thermal conductivity, `rho` density and `c_p` specific heat. In the Week 3
inverse problem the PINN has to recover `alpha` (or `k`) from sensor data.

Needed to make the problem well posed:

- Initial condition: `u(x, y, 0) = u0(x, y)`
- Boundary condition (we use Dirichlet): `u = g(x, y, t)` on the boundary

Note: a full blade model would add convection (Navier-Stokes) and the real
blade geometry. Week 1 solves 3D conduction on a unit cube. The 2D solver
(`solve_heat_2d`) is kept as a simpler reference, and `solve_heat_3d` is the
version used for the project.

## 2. Grid

Uniform grid with `nx` x `ny` x `nz` points:

    x_i = i * dx,   dx = Lx / (nx - 1),   i = 0..nx-1
    y_j = j * dy,   dy = Ly / (ny - 1),   j = 0..ny-1
    z_k = k * dz,   dz = Lz / (nz - 1),   k = 0..nz-1
    t_n = n * dt

`u[i, j, k]^n` approximates `u(x_i, y_j, z_k, t_n)`. Index order in code is
`u[i, j, k]` with `i` along x, `j` along y, `k` along z (`indexing="ij"`).
The 2D solver uses `u[i, j]`.

## 3. Discretising the derivatives (Taylor series)

Expand `u(x +/- dx)` about `x`:

    u(x+dx) = u + dx u_x + dx^2/2 u_xx + dx^3/6 u_xxx + O(dx^4)
    u(x-dx) = u - dx u_x + dx^2/2 u_xx - dx^3/6 u_xxx + O(dx^4)

Adding the two and rearranging gives the **central second difference**:

    u_xx ~= (u[i+1] - 2 u[i] + u[i-1]) / dx^2        error O(dx^2)

Time derivative, forward difference:

    u_t ~= (u^{n+1} - u^n) / dt                      error O(dt)

## 4. Scheme A: FTCS (explicit)

Forward Time, Centered Space:

    u^{n+1}[i,j,k] = u^n[i,j,k]
                   + rx * (u^n[i+1,j,k] - 2u^n[i,j,k] + u^n[i-1,j,k])
                   + ry * (u^n[i,j+1,k] - 2u^n[i,j,k] + u^n[i,j-1,k])
                   + rz * (u^n[i,j,k+1] - 2u^n[i,j,k] + u^n[i,j,k-1])

with `rx = alpha*dt/dx^2`, `ry = alpha*dt/dy^2`, `rz = alpha*dt/dz^2`.

- Order: first order in time, second in space.
- Cheap per step, trivial to vectorise with NumPy slicing.
- **Conditionally stable** (von Neumann analysis, see section 6):

      rx + ry + rz <= 1/2   (for dx = dy = dz: r = alpha*dt/dx^2 <= 1/6)

  In 2D the limit is `rx + ry <= 1/2`, which is `r <= 1/4` for equal spacing.
  Each extra dimension adds one more positive term to the sum, so the allowed
  time step gets smaller.

  Violating this makes errors grow exponentially (checkerboard blow-up). The
  solver checks this condition and raises an error rather than silently
  producing garbage.

## 5. Scheme B: Crank-Nicolson (implicit)

Average the spatial operator at levels `n` and `n+1`:

    (I - dt/2 * alpha * L) u^{n+1} = (I + dt/2 * alpha * L) u^n

where `L` is the sparse Laplacian matrix (5-point in 2D, 7-point in 3D). Each step solves a sparse
linear system (we factorise once with `scipy.sparse.linalg.splu` and reuse it,
because the matrix is constant in time).

- Order: second in time **and** space.
- **Unconditionally stable** for the heat equation, so `dt` can be much larger.
- Costs a sparse solve per step; with Dirichlet BC the boundary values are
  moved to the right-hand side.

## 6. Stability in short (von Neumann)

Insert a Fourier mode `u = xi^n * exp(i(kx*x + ky*y + kz*z))` into FTCS. The
amplification factor is

    xi = 1 - 4 rx sin^2(kx dx / 2) - 4 ry sin^2(ky dy / 2) - 4 rz sin^2(kz dz / 2)

Stability needs `|xi| <= 1` for all modes. The worst case is `sin^2 = 1`,
giving `1 - 4(rx + ry + rz) >= -1`, so `rx + ry + rz <= 1/2`.

For Crank-Nicolson `xi = (1 - a)/(1 + a)` with `a >= 0`, so `|xi| <= 1` always.

## 7. Verification plan (Day 12)

Method of exact solutions. With `u = 0` on the boundary of the unit square and

    u0(x, y) = sin(pi x) sin(pi y)

the exact solution in 2D is

    u(x, y, t) = exp(-2 alpha pi^2 t) * sin(pi x) * sin(pi y)

In 3D, with `u0(x, y, z) = sin(pi x) sin(pi y) sin(pi z)` on the unit cube:

    u(x, y, z, t) = exp(-3 alpha pi^2 t) * sin(pi x) * sin(pi y) * sin(pi z)

This is the same function the PINN code uses in `ml/physics/heat.py`.

We check:

1. Max error is small at final time.
2. **Convergence order**: halve `dx` (and keep `r` fixed for FTCS so that
   `dt ~ dx^2`) and confirm the error drops by about 4x (order 2).
3. FTCS refuses unstable `dt`.
4. Crank-Nicolson stays accurate with a large `dt`.
5. Maximum principle: with zero BC the solution never exceeds the initial
   maximum and decays monotonically.

## 8. How this feeds the PINN

| Use                       | How                                                      |
|---------------------------|----------------------------------------------------------|
| Synthetic sensor data     | Sample solver output at sensor points, add noise (Day 13) |
| PINN validation           | Compare PINN prediction with the FD field on the grid    |
| Inverse problem (Week 3)  | True `alpha` is known, so recovered `alpha` can be scored |
| CFD benchmark chart (Wk 4)| Time the FD solver vs PINN inference                      |

## 9. Reading list

- LeVeque, *Finite Difference Methods for Ordinary and Partial Differential Equations*
- Strikwerda, *Finite Difference Schemes and Partial Differential Equations*
- Raissi, Perdikaris, Karniadakis (2019), *Physics-informed neural networks*