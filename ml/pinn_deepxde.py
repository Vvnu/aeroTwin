"""Week 2 starter: a 3D heat-equation PINN built with DeepXDE (PyTorch backend).

The network is trained ONLY on the physics: the PDE at random interior points, the cold faces
(T = 0) and the starting shape at t = 0. It never sees the exact solution. The exact solution
is used afterwards, only to measure the error.

Run from the repo root:  python -m ml.pinn_deepxde --iterations 3000
Takes about 3 minutes on a 2-core CPU.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("DDE_BACKEND", "pytorch")  # must be set before deepxde is imported

import deepxde as dde  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

CONFIG = Path(__file__).with_name("config.yaml")


def build(cfg: dict, num_domain: int, num_boundary: int, num_initial: int):
    alpha = cfg["alpha"]
    geometry = dde.geometry.Cuboid([0, 0, 0], [1, 1, 1])
    domain = dde.geometry.GeometryXTime(geometry, dde.geometry.TimeDomain(0, 1))

    def pde(x, y):
        """Residual of dT/dt = alpha * (T_xx + T_yy + T_zz); columns of x are (x, y, z, t)."""
        dT_dt = dde.grad.jacobian(y, x, i=0, j=3)
        laplacian = sum(dde.grad.hessian(y, x, i=k, j=k) for k in range(3))
        return dT_dt - alpha * laplacian

    def start_shape(x):
        return np.sin(np.pi * x[:, 0:1]) * np.sin(np.pi * x[:, 1:2]) * np.sin(np.pi * x[:, 2:3])

    def exact(x):
        return np.exp(-3 * np.pi**2 * alpha * x[:, 3:4]) * start_shape(x)

    cold_faces = dde.icbc.DirichletBC(domain, lambda x: 0, lambda _, on_boundary: on_boundary)
    initial = dde.icbc.IC(domain, start_shape, lambda _, on_initial: on_initial)
    data = dde.data.TimePDE(
        domain, pde, [cold_faces, initial],
        num_domain=num_domain, num_boundary=num_boundary, num_initial=num_initial,
        solution=exact, num_test=5000,
    )
    layers = [4] + [cfg["model"]["width"]] * cfg["model"]["depth"] + [1]
    return dde.Model(data, dde.nn.FNN(layers, "tanh", "Glorot normal")), pde, exact


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--num-domain", type=int, default=2000)
    parser.add_argument("--num-boundary", type=int, default=600)
    parser.add_argument("--num-initial", type=int, default=600)
    parser.add_argument("--lbfgs-iterations", type=int, default=0,
                        help="L-BFGS polish after Adam (0 = off)")
    parser.add_argument("--seed", type=int, default=None, help="default: seed in config.yaml")
    args = parser.parse_args()

    seed = cfg["seed"] if args.seed is None else args.seed
    print(f"seed = {seed}")
    dde.config.set_random_seed(seed)
    model, pde, exact = build(cfg, args.num_domain, args.num_boundary, args.num_initial)
    model.compile("adam", lr=cfg["train"]["lr"], metrics=["l2 relative error"])
    history, _ = model.train(iterations=args.iterations, display_every=500)
    if args.lbfgs_iterations > 0:
        # Adam alone can sit on a plateau (the network outputs ~0 and the loss looks small).
        # L-BFGS is a second-order optimiser that usually gets out of it.
        dde.optimizers.set_LBFGS_options(maxiter=args.lbfgs_iterations)
        model.compile("L-BFGS", metrics=["l2 relative error"])
        history, _ = model.train(display_every=250)

    # Audit on fresh random points the model never trained on
    rng = np.random.default_rng(1)
    pts = rng.random((20000, 4))
    true = exact(pts)
    error = np.linalg.norm(model.predict(pts) - true) / np.linalg.norm(true)
    residual = model.predict(pts[:2000], operator=pde)
    print(f"\nLoss components at the end [pde, cold faces, start shape]: {history.loss_train[-1]}")
    print(f"Relative L2 error on 20000 fresh points: {error:.4f}")
    print(f"RMS heat equation residual on 2000 fresh points: {np.sqrt(np.mean(residual**2)):.4f}")


if __name__ == "__main__":
    main()