"""Collocation points for the PINN (Week 2, Day 1).

A PINN enforces the physics at a cloud of "collocation points" instead of on a
mesh. Three groups are needed for the 3D heat equation on the unit cube:

    interior : (x, y, z) strictly inside the cube, 0 < t <= 1   -> PDE residual
    boundary : on one of the six faces, 0 <= t <= 1             -> T = 0 (Dirichlet)
    initial  : (x, y, z) inside the cube, t = 0                 -> T = T0(x, y, z)

Every point is a row (x, y, z, t), the same column order as
ml.physics.heat.exact_solution.

Two sampling methods:
    "random" : independent uniform points (what ml.physics.heat uses)
    "sobol"  : scrambled Sobol low-discrepancy sequence; fills the space more
               evenly, so the same number of points covers it better.

Run from the repo root:
    python -m ml.collocation                          # Sobol, default sizes
    python -m ml.collocation --method random --seed 1
The result is written to outputs/collocation.npz (outputs/ is git-ignored).
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import qmc

METHODS = ("random", "sobol")
EPS = 1e-6  # keeps "interior" coordinates strictly away from the faces

# face index -> (axis, side): 0:x=0 1:x=1 2:y=0 3:y=1 4:z=0 5:z=1
FACES = [(axis, side) for axis in range(3) for side in (0, 1)]


def _unit_samples(n: int, dim: int, method: str, rng: np.random.Generator) -> np.ndarray:
    """n points in [0, 1)^dim."""
    if n == 0:
        return np.empty((0, dim))
    if method == "random":
        return rng.random((n, dim))
    sampler = qmc.Sobol(d=dim, scramble=True, seed=rng)
    with warnings.catch_warnings():
        # Sobol balance properties are best for n = 2^m; other n still work.
        warnings.simplefilter("ignore", UserWarning)
        return sampler.random(n)


def _inside(u: np.ndarray) -> np.ndarray:
    """Map [0, 1) to the open interval (0, 1)."""
    return EPS + (1.0 - 2.0 * EPS) * u


def sample_interior(n: int, method: str = "sobol", rng: np.random.Generator | None = None) -> np.ndarray:
    """(n, 4) points with 0 < x, y, z < 1 and 0 < t <= 1."""
    rng = rng or np.random.default_rng()
    u = _unit_samples(n, 4, method, rng)
    pts = _inside(u)
    pts[:, 3] = 1.0 - u[:, 3]  # t in (0, 1]
    return pts


def sample_boundary(n: int, method: str = "sobol", rng: np.random.Generator | None = None):
    """Points on the six faces, split as evenly as possible between them.

    Returns (points (n, 4), face (n,)) where face[i] is the face index 0..5
    (see FACES). Two coordinates in the face and t are sampled, the third
    coordinate is fixed to 0 or 1.
    """
    rng = rng or np.random.default_rng()
    counts = [n // 6 + (1 if i < n % 6 else 0) for i in range(6)]
    pts, faces = [], []
    for face, (axis, side) in enumerate(FACES):
        m = counts[face]
        u = _unit_samples(m, 3, method, rng)  # two in-face coordinates and t
        p = np.empty((m, 4))
        free = [a for a in range(3) if a != axis]
        p[:, free[0]] = _inside(u[:, 0])
        p[:, free[1]] = _inside(u[:, 1])
        p[:, axis] = float(side)
        p[:, 3] = u[:, 2]  # t in [0, 1)
        pts.append(p)
        faces.append(np.full(m, face, dtype=np.int8))
    return np.vstack(pts), np.concatenate(faces)


def sample_initial(n: int, method: str = "sobol", rng: np.random.Generator | None = None) -> np.ndarray:
    """(n, 4) points inside the cube at t = 0."""
    rng = rng or np.random.default_rng()
    u = _unit_samples(n, 3, method, rng)
    pts = np.zeros((n, 4))
    pts[:, :3] = _inside(u)
    return pts


def generate(
    n_interior: int = 8192,
    n_boundary: int = 2048,
    n_initial: int = 1024,
    method: str = "sobol",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """All three groups with one seed. Arrays are float64, columns x, y, z, t."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    for name, n in (("n_interior", n_interior), ("n_boundary", n_boundary), ("n_initial", n_initial)):
        if n < 0:
            raise ValueError(f"{name} must be >= 0")
    # independent streams per group so changing one count does not shift the others
    r_int, r_bnd, r_ini = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    boundary, face = sample_boundary(n_boundary, method, r_bnd)
    return {
        "interior": sample_interior(n_interior, method, r_int),
        "boundary": boundary,
        "boundary_face": face,
        "initial": sample_initial(n_initial, method, r_ini),
    }


def save(points: dict[str, np.ndarray], path: str | Path, method: str, seed: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, method=method, seed=seed, **points)
    return path


def load(path: str | Path) -> dict[str, np.ndarray]:
    """Load a saved file into a plain dict of arrays."""
    with np.load(path) as f:
        out = {k: f[k] for k in ("interior", "boundary", "boundary_face", "initial")}
        out["method"] = str(f["method"])
        out["seed"] = int(f["seed"])
    return out


def to_torch(points: dict[str, np.ndarray], device: str = "cpu", requires_grad: bool = False):
    """float32 tensors for the point groups (torch is imported only here)."""
    import torch

    return {
        k: torch.as_tensor(points[k], dtype=torch.float32, device=device).requires_grad_(requires_grad)
        for k in ("interior", "boundary", "initial")
    }


def discrepancy(points: np.ndarray) -> float:
    """Centered L2 discrepancy in the (x, y, z, t) unit hypercube; lower = more even."""
    return float(qmc.discrepancy(np.clip(points, 0.0, 1.0)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--method", choices=METHODS, default="sobol")
    p.add_argument("--n-interior", type=int, default=8192)
    p.add_argument("--n-boundary", type=int, default=2048)
    p.add_argument("--n-initial", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="outputs/collocation.npz")
    a = p.parse_args()

    pts = generate(a.n_interior, a.n_boundary, a.n_initial, a.method, a.seed)
    path = save(pts, a.out, a.method, a.seed)
    print(f"method={a.method} seed={a.seed} -> {path}")
    for k in ("interior", "boundary", "initial"):
        print(f"  {k:9s} {pts[k].shape}")
    # discrepancy is only meaningful for the interior cloud (the others have a fixed coordinate)
    print(f"  interior discrepancy = {discrepancy(pts['interior']):.2e}  (lower = more even)")
    print("  boundary points per face:", np.bincount(pts["boundary_face"], minlength=6).tolist())


if __name__ == "__main__":
    main()
