# Experiment 1: network size

Supervised baseline (no physics loss), 3000 steps, batch size 1024, Adam, learning rate 0.001,
seed 42, CPU. Error is the relative L2 error on 20,000 fresh random points.
Reproduce with `python -m ml.experiments`.

| Depth | Width | Parameters | Relative L2 error | Time (s) |
|---|---|---|---|---|
| 2 | 16 | 369 | 0.3299 | 4 |
| 4 | 64 | 12865 | 0.0629 | 9 |
| 6 | 128 | 83329 | 0.0408 | 21 |

## Observations

- The smallest network is too small to represent the solution (33% error).
- Going from 369 to 12,865 parameters cut the error about five times.
- Going from 12,865 to 83,329 parameters (6.5 times more) improved the error only from 6.3% to 4.1%, and took about 2.3 times longer.
- Each size was run once with one seed, so differences of a few percent may be noise.

## Decision

Keep depth 4, width 64 for now. It is a good balance of accuracy and speed.
Revisit in Week 2, because a physics loss can need a different size.