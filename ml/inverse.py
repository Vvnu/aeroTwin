"""Inverse problem: find the thermal diffusivity alpha from sensor readings (Week 3).

Forward problem (Week 2): alpha is known, find T(x, y, z, t).
Inverse problem (here):   alpha is UNKNOWN, a few noisy sensor readings are given, find alpha.

How it works
  * alpha is a trainable number, stored as log(alpha) so it can never become negative or zero.
  * The network is trained on four terms at once:
      PDE residual   dT/dt - alpha * Laplacian(T)  at collocation points (uses the CURRENT alpha)
      cold faces     T = 0 on the six faces        (known physics)
      start shape    T(x, y, z, 0) = sin sin sin   (known physics)
      data           (model - measured)^2 at the sensor readings
  * Only the data term tells the model how fast the heat really decays, so alpha is pulled to the value
    that makes the equation agree with the sensors.
  * The true alpha is NEVER used for training. It is used only to score the result.

Run from the repo root:
    python -m ml.inverse                          # real sensor file, start guess 0.02, 4000 steps
    python -m ml.inverse --alpha0 0.2 --seed 1
Writes outputs/inverse_result.json (format shared with the dashboard) and outputs/inverse.pt.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from ml import collocation
from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution
from ml.physics.loss import total_loss
from ml.sensors import load_sensors, split_by_sensor, true_alpha

CONFIG = Path(__file__).with_name("config.yaml")
DEFAULT_WEIGHTS = {"pde": 1.0, "boundary": 1.0, "initial": 1.0, "data": 1.0}


def make_synthetic_readings(alpha: float, n_sensors: int = 20, n_times: int = 21, noise: float = 0.0,
                            seed: int = 0):
    """Readings made from the exact solution: (xyzt (N, 4), T (N, 1)) as float32 tensors.

    Sensors are random points strictly inside the cube; noise is Gaussian with the given std.
    For tests and studies only: real data comes from ml.sensors.
    """
    g = torch.Generator().manual_seed(seed)
    pos = 0.1 + 0.8 * torch.rand(n_sensors, 3, generator=g)
    times = torch.linspace(0, 1, n_times)
    xyzt = torch.cat([pos.repeat_interleave(n_times, 0), times.repeat(n_sensors).unsqueeze(1)], dim=1)
    T = exact_solution(xyzt, alpha)
    if noise > 0:
        T = T + noise * torch.randn(T.shape, generator=g)
    return xyzt, T


def inverse_loss(model, log_alpha, points, data_xyzt, data_T, weights):
    """Total loss and a dict with every term as a float (including the current alpha)."""
    alpha = log_alpha.exp()
    total, parts = total_loss(model, points, alpha, weights)   # pde + boundary + initial
    data = (model(data_xyzt) - data_T).pow(2).mean()
    total = total + weights["data"] * data
    parts["data"] = float(data.detach())
    parts["alpha"] = float(alpha.detach())
    return total, parts


def train_inverse(cfg: dict, points: dict, data_xyzt, data_T, alpha0: float = 0.02, steps: int = 4000,
                  seed: int = 0, weights: dict | None = None, lr_alpha: float = 0.01,
                  record_every: int = 50, verbose: bool = True):
    """Train network and alpha together. Returns (model, log_alpha, history)."""
    if not (math.isfinite(alpha0) and alpha0 > 0):
        raise ValueError(f"alpha0 must be a positive number, got {alpha0}")
    unknown = set(weights or {}) - set(DEFAULT_WEIGHTS)
    if unknown:
        raise ValueError(f"unknown loss weight(s) {sorted(unknown)}; allowed: {sorted(DEFAULT_WEIGHTS)}")
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    torch.manual_seed(seed)
    model = TemperatureNet(**cfg["model"])
    log_alpha = torch.nn.Parameter(torch.tensor(math.log(alpha0)))
    lr = cfg["train"]["lr"]
    opt = torch.optim.Adam([{"params": model.parameters(), "lr": lr}, {"params": [log_alpha], "lr": lr_alpha}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.01)
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        total, parts = inverse_loss(model, log_alpha, points, data_xyzt, data_T, w)
        if not torch.isfinite(total):
            raise FloatingPointError(f"loss is {float(total.detach())} at step {step}; check the readings for NaN")
        total.backward()
        opt.step()
        sched.step()
        if step == 1 or step % record_every == 0 or step == steps:
            history.append({"step": step, "total": float(total.detach()), **parts})
            if verbose and (step == 1 or step % 500 == 0 or step == steps):
                print(f"step {step:5d}  alpha {parts['alpha']:.4f}  total {history[-1]['total']:.2e}  "
                      f"pde {parts['pde']:.2e}  data {parts['data']:.2e}")
    return model, log_alpha, history


def evaluate(model, alpha_est: float, alpha_true: float, val=None, n: int = 20000, seed: int = 99) -> dict:
    """Score the result. Uses the TRUE alpha, so call it only after training."""
    out = {"alpha_true": alpha_true, "alpha_final": alpha_est,
           "alpha_rel_error": abs(alpha_est - alpha_true) / alpha_true}
    pts = torch.rand(n, 4, generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        true = exact_solution(pts, alpha_true)
        out["field_rel_l2"] = (torch.linalg.norm(model(pts) - true) / torch.linalg.norm(true)).item()
        if val is not None and len(val):
            vx, vT = val.to_torch()
            out["heldout_sensor_rmse"] = (model(vx) - vT).pow(2).mean().sqrt().item()
    return out


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--alpha0", type=float, default=0.02, help="starting guess for alpha")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-interior", type=int, default=2048)
    p.add_argument("--w-data", type=float, default=DEFAULT_WEIGHTS["data"])
    p.add_argument("--n-val", type=int, default=4, help="sensors held out for scoring (0 = use all)")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()

    data = load_sensors()
    train, val = split_by_sensor(data, n_val=a.n_val, seed=0) if a.n_val else (data, None)
    xyzt, T = train.to_torch()
    pts = collocation.to_torch(collocation.generate(a.n_interior, 512, 512, "sobol", a.seed))
    print(f"{len(train)} readings from {train.n_sensors} sensors" + (f", {val.n_sensors} held out" if val else ""))
    print(f"start guess alpha = {a.alpha0} (the true value is not used for training)\n")

    model, log_alpha, history = train_inverse(cfg, pts, xyzt, T, a.alpha0, a.steps, a.seed,
                                              {"data": a.w_data})
    est = float(log_alpha.detach().exp())
    res = evaluate(model, est, true_alpha(), val)
    print(f"\nrecovered alpha = {est:.4f}   true alpha = {res['alpha_true']}   "
          f"error {100 * res['alpha_rel_error']:.1f}%")
    print(f"field error against the exact solution: {res['field_rel_l2']:.4f}")
    if "heldout_sensor_rmse" in res:
        print(f"held-out sensor RMSE: {res['heldout_sensor_rmse']:.4f}")

    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "inverse.pt")
    payload = {"alpha_true": res["alpha_true"], "alpha_final": est, "alpha_start": a.alpha0,
               "history": [[h["step"], h["alpha"]] for h in history], "steps": a.steps, "seed": a.seed,
               "scores": res}
    (a.out / "inverse_result.json").write_text(json.dumps(payload))
    print(f"saved {a.out / 'inverse_result.json'}")


if __name__ == "__main__":
    main()