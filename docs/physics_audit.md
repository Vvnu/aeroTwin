# Physics audit of the PINN

Date: 18 Dec 2026 (Week 2, Day 4). Author: V. Code: `ml/audit.py`, tests: `tests/test_audit.py`.

## Why an audit
- A small training loss only says the network satisfies the equation we wrote, at the points we gave it.
- Week 2 already showed the danger: the DeepXDE script had a wrong Laplacian, the loss looked fine, and the error was 0.61.
- The audit judges the model on fresh points with the exact solution, so it cannot be fooled by its own training set.

## How to run
```
python -m ml.train_pinn --steps 3000                                              # outputs/pinn.pt
python -m ml.train_pinn --steps 3000 --hole 0.3,0.7,0.3,0.7,0.3,0.7 --name pinn_hole
python -m ml.audit --hole-model outputs/pinn_hole.pt                              # outputs/audit.json
```

## Checks (20,000 fresh points, seed 2024)
| Check | Rule | Result (seed 42) | Verdict |
|---|---|---|---|
| Accuracy | relative L2 error < 0.05 | 0.0412 | PASS |
| PDE residual | RMS < 0.02 | 0.0188 | PASS |
| Cold faces | max abs T < 0.05 | 0.0559 | FAIL (just) |
| Start shape | RMS error < 0.05 | 0.0115 | PASS |
| Maximum principle | T stays in [-0.02, 1.02] | min -0.054, max 0.946 | FAIL (just) |
| Cooling | centre only falls with time | 1.020 to 0.234 | PASS |

- The limits 0.05 and 0.02 for accuracy and residual are the Week 2 targets. The other limits (0.05 on the faces, the 0.02 margin on T) are my choice and can be tightened or relaxed by the team.
- The two failures are small but real. The network is slightly warm or cold near the faces (up to 0.056) and dips to -0.054 somewhere, where the true T never goes below 0.
- I first suspected the boundary weight. Test: `--w-boundary 5`. Result: it did NOT help. Face error stayed at 0.058, the PDE residual doubled to 0.038 and the max principle still failed. So the cause is something else.
- Untested ideas for Saturday and after: more training steps (the loss was still falling at 3000), more boundary points than 1024, a wider network, or an L-BFGS polish. Do not claim a cause until one of these is tested.

## Hole test: an interior box with no training points
- Idea: remove every interior training point inside a box (all times), train again, and measure the error inside the box.
- Boundary and start-shape points are untouched, because they lie on the faces and at t = 0, not inside the box.
- Compare the hole model with the normal model inside the same box (the "hole penalty").

| Box (x, y, z) | Points removed | Hole model inside | Normal model inside | Penalty |
|---|---|---|---|---|
| 0.3 to 0.7 (6% of the volume) | 258 of 4096 | 0.0105 | 0.0094 | 1.1x |
| 0.15 to 0.85 (34% of the volume) | 1408 of 4096 | 0.0281 | 0.0161 | 1.7x |

- Reading: a small hole costs almost nothing. The physics loss around the box and the smooth solution fill the gap.
- A large hole costs 1.7x, so the model does depend on seeing points, but it still stays under 3% error inside the empty region.
- Do not compare "inside" with "outside" errors directly. The same absolute error gives a smaller relative error where T is large, so inside always looks better.
- Limits: one seed, one box shape, and the solution here is very smooth. A real blade with sharp features would show a bigger penalty.

## What the audit proves and does not prove
- Proves: on this smooth cube problem, the model satisfies the PDE, start shape and (nearly) the faces on points it never trained on.
- Does not prove: anything about the real blade, other materials, or sharp or moving heat sources. The exact solution exists only for this simple case.

## Viva answers
- **Why audit on fresh points?** Low loss on training points could mean memorising them.
- **What is the maximum principle?** With cold faces and a start shape between 0 and 1, heat conduction cannot create temperatures outside 0 to 1. A model that does has broken the physics.
- **What did the hole test show?** Removing the points in a box barely hurt a small box (1.1x) and hurt a large box more (1.7x). The physics loss generalises, but not for free.
- **Why did the audit fail on faces?** We do not know yet. Raising the boundary weight to 5 made the PDE residual worse and did not fix the faces. Next we test more steps and more boundary points.