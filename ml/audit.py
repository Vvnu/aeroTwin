"""Physics audit of a trained PINN: does it really obey the physics, or only look good on its training set?

Every check uses FRESH random points (never the training points) and the exact solution as the judge.

Checks
  1. accuracy      relative L2 error against the exact solution
  2. PDE residual  RMS of dT/dt - alpha * Laplacian(T)
  3. boundary      |T| on the six cold faces
  4. initial       error of T(x, y, z, 0) against sin(pi x) sin(pi y) sin(pi z)
  5. max principle T must stay between 0 and 1 (faces are 0, start shape peaks at 1) and
                   the centre temperature must only fall with time
  6. hole          (optional) error inside a box where the model was trained WITHOUT interior points

Run from the repo root:
    python -m ml.audit                                   # audit outputs/pinn.pt
    python -m ml.audit --hole-model outputs/pinn_hole.pt # also the hole test
The hole model comes from:  python -m ml.train_pinn --hole 0.3,0.7,0.3,0.7,0.3,0.7 --name pinn_hole
Writes outputs/audit.json.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from ml.models.network import TemperatureNet
from ml.physics.heat import exact_solution
from ml.physics.loss import initial_condition, pde_residual
from ml.train_pinn import CONFIG, in_box, parse_box

DEFAULT_BOX = (0.3, 0.7, 0.3, 0.7, 0.3, 0.7)
LIMITS = {"error": 0.05, "residual": 0.02}   # Week 2 targets


def load_model(path: Path, cfg: dict) -> TemperatureNet:
    model = TemperatureNet(**cfg["model"])
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def _rel_l2(model, pts, alpha) -> float:
    with torch.no_grad():
        true = exact_solution(pts, alpha)
        return (torch.linalg.norm(model(pts) - true) / torch.linalg.norm(true)).item()


def audit_model(model, alpha: float, n: int = 20000, seed: int = 2024) -> dict:
    """Run checks 1-5 on n fresh points. Returns plain floats."""
    g = torch.Generator().manual_seed(seed)
    pts = torch.rand(n, 4, generator=g)
    out = {"n_points": n, "error_l2": _rel_l2(model, pts, alpha)}

    out["residual_rms"] = pde_residual(model, pts[:3000], alpha).detach().pow(2).mean().sqrt().item()

    # faces: pick a random face for every point, put that coordinate at 0 or 1
    bpts = torch.rand(n // 4, 4, generator=g)
    axis = torch.randint(0, 3, (len(bpts),), generator=g)
    side = torch.randint(0, 2, (len(bpts),), generator=g).float()
    bpts[torch.arange(len(bpts)), axis] = side
    with torch.no_grad():
        tb = model(bpts)
    out["boundary_max_abs"] = tb.abs().max().item()
    out["boundary_rms"] = tb.pow(2).mean().sqrt().item()

    ipts = torch.rand(n // 4, 4, generator=g)
    ipts[:, 3] = 0.0
    with torch.no_grad():
        out["initial_rms"] = (model(ipts) - initial_condition(ipts[:, :3])).pow(2).mean().sqrt().item()

    with torch.no_grad():
        t = model(pts)
        out["T_min"], out["T_max"] = t.min().item(), t.max().item()
        out["frac_outside_0_1"] = ((t < -0.02) | (t > 1.02)).float().mean().item()
        ts = torch.linspace(0, 1, 101)
        centre = model(torch.stack([torch.full_like(ts, 0.5)] * 3 + [ts], dim=1)).squeeze()
        out["centre_T_start"], out["centre_T_end"] = centre[0].item(), centre[-1].item()
        out["centre_rises_in_time"] = bool((centre.diff() > 0.01).any())
    return out


def hole_test(model, alpha: float, box=DEFAULT_BOX, n: int = 40000, seed: int = 7) -> dict:
    """Error inside the box (any time) versus outside it, for one model."""
    pts = torch.rand(n, 4, generator=torch.Generator().manual_seed(seed))
    inside = in_box(pts, box)
    return {"box": list(box), "n_inside": int(inside.sum()),
            "error_inside": _rel_l2(model, pts[inside], alpha),
            "error_outside": _rel_l2(model, pts[~inside], alpha)}


def verdict(r: dict) -> list[tuple[str, bool, str]]:
    return [
        ("accuracy (L2 error < 0.05)", r["error_l2"] < LIMITS["error"], f"{r['error_l2']:.4f}"),
        ("PDE residual RMS < 0.02", r["residual_rms"] < LIMITS["residual"], f"{r['residual_rms']:.4f}"),
        ("cold faces |T| < 0.05", r["boundary_max_abs"] < 0.05, f"max {r['boundary_max_abs']:.4f}"),
        ("start shape RMS < 0.05", r["initial_rms"] < 0.05, f"{r['initial_rms']:.4f}"),
        ("max principle: T in [-0.02, 1.02]", r["frac_outside_0_1"] == 0.0,
         f"min {r['T_min']:.3f}, max {r['T_max']:.3f}"),
        ("centre only cools with time", not r["centre_rises_in_time"],
         f"{r['centre_T_start']:.3f} -> {r['centre_T_end']:.3f}"),
    ]


def main() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", type=Path, default=Path("outputs/pinn.pt"))
    p.add_argument("--hole-model", type=Path, default=None, help="model trained with ml.train_pinn --hole")
    p.add_argument("--box", type=parse_box, default=DEFAULT_BOX)
    p.add_argument("--out", type=Path, default=Path("outputs/audit.json"))
    args = p.parse_args()
    alpha = cfg["alpha"]

    if not args.model.exists():
        raise SystemExit(f"{args.model} not found. Train first: python -m ml.train_pinn")
    result = {"model": str(args.model), **audit_model(load_model(args.model, cfg), alpha)}

    print(f"Audit of {args.model} on {result['n_points']} fresh points\n")
    for name, ok, value in verdict(result):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:38s} {value}")

    if args.hole_model:
        if not args.hole_model.exists():
            raise SystemExit(f"{args.hole_model} not found. Train it with --hole ... --name pinn_hole")
        h = hole_test(load_model(args.hole_model, cfg), alpha, args.box)
        n = hole_test(load_model(args.model, cfg), alpha, args.box)
        result["hole"] = {"hole_model": h, "normal_model": n}
        penalty = h["error_inside"] / max(n["error_inside"], 1e-12)
        result["hole"]["penalty"] = penalty
        print(f"\nHole test, box {args.box}")
        print(f"  hole model   (no interior points in the box): error inside {h['error_inside']:.4f}, outside {h['error_outside']:.4f}")
        print(f"  normal model (points everywhere)            : error inside {n['error_inside']:.4f}, outside {n['error_outside']:.4f}")
        print(f"  hole penalty = hole inside / normal inside = {penalty:.2f}x")
        print("  near 1x -> the physics loss fills the empty box; much larger -> the model only fits where it saw points")
        print("  (do not compare inside with outside: the same relative error is smaller where T is large)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()