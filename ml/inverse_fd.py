"""Classical (non-neural) estimate of the thermal diffusivity alpha .

The inverse problem: sensors give temperatures, alpha is unknown, find it. The PINN does this by
making alpha a trainable number. This file does it the old way, as the answer to compare against:

    1. pick a trial alpha
    2. run the finite difference solver (solver/heat_fd.py) with that alpha
    3. read the simulated temperature at every sensor point and compare with the readings
    4. let scipy change alpha to make the misfit smaller, and repeat

Step 4 is nonlinear least squares (scipy.optimize.least_squares): it minimises the sum of
(simulated - measured)^2. As in the PINN, the fitted number is log(alpha), so alpha stays positive.

What the baseline is given, exactly as the PINN is: the starting shape sin(pi x) sin(pi y) sin(pi z),
zero temperature on the faces, and the sensor readings. Only alpha is unknown.

Typical cost: one solver run takes about 0.5 s on the default 21-point grid, and a fit needs about
8 to 12 runs, so a fit takes around 5 seconds. That count of runs is the cost to compare with the
PINN's training time.

Accuracy floor: on noise-free data the fit lands within 0.2% of the true alpha on the default grid
(within 0.9% even on an 11-point grid). Solver and interpolation errors at the sensors are below 0.001.
Real sensors are less kind. The Week 2 sensor file has a per-sensor bias and drift that the model does not
include, so its fit is about 4% low (0.0480 against a true 0.05), and the "+/-" printed for it (0.0003) is far smaller than that error.
The "+/-" only covers random noise, never an error in the model or the data.

Run from the repository root:
    python -m ml.inverse_fd --data data/inverse_alpha0.05_noise0.npz
    python -m ml.inverse_fd --data data/inverse_alpha0.03_noise5.npz --sensors 5 --start 0.2
    python -m ml.inverse_fd --data data/sensor_data_clean.csv          # the Week 2 sensor file
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from ml.sensors import SensorData
from solver.heat_fd import solve_heat_3d

ROOT = Path(__file__).resolve().parents[1]
T_END = 1.0
SAVE_DT = 0.05            # snapshots every 0.05, the same times the sensors read
DEFAULT_GRID = 21
DEFAULT_DT = 0.0125       # 4 Crank-Nicolson steps per snapshot
ALPHA_MIN, ALPHA_MAX = 1e-3, 2.0


def _initial_shape(X, Y, Z):
    return np.sin(np.pi * X) * np.sin(np.pi * Y) * np.sin(np.pi * Z)


def simulate(alpha: float, xyzt: np.ndarray, n: int = DEFAULT_GRID, dt: float = DEFAULT_DT,
             t_end: float = T_END) -> np.ndarray:
    """Temperature at the rows (x, y, z, t) of `xyzt` from one FD run with this alpha; shape (N,)."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if xyzt.shape[1] != 4:
        raise ValueError("xyzt must have 4 columns: x, y, z, t")
    if xyzt[:, 3].min() < -1e-9 or xyzt[:, 3].max() > t_end + 1e-9:
        raise ValueError(f"sensor times must lie in [0, {t_end}]")
    n_save = int(round(t_end / SAVE_DT)) + 1
    res = solve_heat_3d(alpha, _initial_shape, t_end, nx=n, ny=n, nz=n, scheme="cn", dt=dt, n_save=n_save)
    return _read_at_sensors(res.u, xyzt, t_end)


def _read_at_sensors(u: np.ndarray, xyzt: np.ndarray, t_end: float) -> np.ndarray:
    """Read the saved snapshots u[time, x, y, z] at sensor points.

    In space: cubic spline between grid nodes. (Linear interpolation was tried first: it
    adds an error of up to 0.008, ten times the FD error itself, and biases alpha low by up to 1%.)
    In time: linear between the two nearest snapshots; sensor times that fall exactly on a
    snapshot (0, 0.05, 0.10, ...) need no time interpolation at all.
    """
    n_t, n = u.shape[0], u.shape[1]
    tau = np.clip(xyzt[:, 3], 0.0, t_end) / t_end * (n_t - 1)     # time as a snapshot number
    i0 = np.clip(np.floor(tau + 1e-9).astype(int), 0, n_t - 2)
    w = np.clip(tau - i0, 0.0, 1.0)
    w[w < 1e-9] = 0.0
    coords = xyzt[:, :3] * (n - 1)                                  # position as a grid-node number
    out = np.zeros(len(xyzt))
    for shift, weight in ((0, 1.0 - w), (1, w)):
        for i in np.unique(i0[weight > 0]):
            pick = (i0 == i) & (weight > 0)
            vals = map_coordinates(u[i + shift], coords[pick].T, order=3, mode="nearest")
            out[pick] += weight[pick] * vals
    return out


@dataclass
class FitResult:
    alpha: float                      # the estimate
    alpha_std: float                  # standard error from the fit (random noise only, not solver error)
    start: float                      # the starting guess
    rmse: float                       # root mean square misfit at the optimum
    n_solves: int                     # FD runs used, including those for the Jacobian
    seconds: float
    success: bool                     # did the optimiser report convergence
    hit_bound: bool                   # True if alpha ended on its allowed limit: the data carry no usable signal
    message: str = ""
    n_readings: int = 0
    history: list = field(default_factory=list)   # (solve number, alpha) for every FD run


def fit_alpha(data: SensorData, start: float = 0.05, n: int = DEFAULT_GRID, dt: float = DEFAULT_DT,
              t_end: float = T_END) -> FitResult:
    """Least-squares fit of alpha to the readings in `data` (a SensorData)."""
    if not ALPHA_MIN < start < ALPHA_MAX:
        raise ValueError(f"start must lie between {ALPHA_MIN} and {ALPHA_MAX}")
    if len(data) < 2:
        raise ValueError("need at least 2 readings")
    measured = data.T[:, 0]
    history: list[tuple[int, float]] = []

    def residual(theta: np.ndarray) -> np.ndarray:
        alpha = float(np.exp(theta[0]))
        history.append((len(history) + 1, alpha))
        return simulate(alpha, data.xyzt, n, dt, t_end) - measured

    t0 = time.perf_counter()
    sol = least_squares(residual, x0=[np.log(start)], bounds=(np.log(ALPHA_MIN), np.log(ALPHA_MAX)))
    seconds = time.perf_counter() - t0

    alpha = float(np.exp(sol.x[0]))
    rss = float(np.sum(sol.fun**2))
    dof = max(len(measured) - 1, 1)
    jtj = float((sol.jac**2).sum())
    var_log = (rss / dof) / jtj if jtj > 0 else float("nan")        # variance of log(alpha)
    hit_bound = bool(np.isclose(alpha, ALPHA_MIN, rtol=1e-3) or np.isclose(alpha, ALPHA_MAX, rtol=1e-3))
    return FitResult(
        alpha=alpha, alpha_std=alpha * float(np.sqrt(var_log)), start=start,
        rmse=float(np.sqrt(rss / len(measured))), n_solves=len(history), seconds=seconds,
        success=bool(sol.success), hit_bound=hit_bound, message=str(sol.message),
        n_readings=len(measured), history=history,
    )


# ---------------------------------------------------------------------- command line
def load_any(path: str | Path, sensors: int | None = None) -> tuple[SensorData, float | None]:
    """Read a data/inverse_*.npz or a cleaned sensor CSV. Returns (data, true alpha or None)."""
    path = Path(path)
    if path.suffix == ".npz":
        from data.make_inverse_data import load_inverse, select_sensors

        ds = load_inverse(path)
        data = select_sensors(ds.data, sensors, ds.sensor_order) if sensors else ds.data
        return data, ds.alpha_true
    from ml.sensors import load_sensors, true_alpha

    if sensors:
        raise ValueError("--sensors only works with the data/inverse_*.npz files")
    return load_sensors(path), true_alpha()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", default="data/inverse_alpha0.05_noise2.npz", help="inverse_*.npz or cleaned sensor CSV")
    p.add_argument("--start", type=float, nargs="+", default=[0.02, 0.2], help="starting guesses for alpha")
    p.add_argument("--sensors", type=int, default=None, help="use only the first N spread-out sensors")
    p.add_argument("--grid", type=int, default=DEFAULT_GRID, help="FD grid points per side")
    a = p.parse_args(argv)

    data, truth = load_any(a.data, a.sensors)
    print(f"data: {a.data}   readings: {len(data)}   sensors: {data.n_sensors}   grid: {a.grid}^3")
    print(f"{'start':>7} {'alpha':>9} {'+/-':>8} {'error':>8} {'rmse':>8} {'solves':>7} {'seconds':>8}  converged")
    for s in a.start:
        r = fit_alpha(data, s, n=a.grid)
        err = f"{100 * (r.alpha / truth - 1):+.2f}%" if truth else "n/a"
        flag = "" if r.success and not r.hit_bound else "   <-- check: " + ("alpha on its limit" if r.hit_bound else r.message)
        print(f"{s:7.3f} {r.alpha:9.4f} {r.alpha_std:8.4f} {err:>8} {r.rmse:8.4f} {r.n_solves:7d} {r.seconds:8.1f}  "
              f"{'yes' if r.success else 'NO'}{flag}")
    if truth:
        print(f"true alpha (for scoring only): {truth}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
