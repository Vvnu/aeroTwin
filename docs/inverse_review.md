# Review of the inverse solver (`ml/inverse.py`)

Reviewer: Soujanya. Date: 29 Dec 2026 (Week 3, Day 4).
Reviewed: pull request #37, "Add inverse solver with trainable alpha" (commit 705e701), `ml/inverse.py` and `tests/test_inverse.py`.

## Verdict
**Approve, with five comments.** The method is correct and the clean-data case is well tested. The comments are about failure cases and the
data-term weight, which matter for the noise and sensor-count study (Day 3) and the seed and weight study (Day 4).

## The three questions from the task sheet

**Is alpha kept positive?** Yes. Alpha is stored as `log_alpha` and used as `exp(log_alpha)`, so it cannot be zero or negative.
I also tried far-off starts: from 0.001 (50 times too small) and from 1.0 (20 times too big) the fit still ends at 0.0470 on clean data, the same as from
the normal starts. What is not guarded is a bad *input*: a start of 0 or a negative number raises an unhelpful "math domain error", and a start of NaN
runs to the end and returns NaN (comment 2).

**Is the data term scaled sensibly?** The form is right: a mean squared error per reading, so it is comparable in size to the other three terms, which are also means.
The default weight of 1 may not be safe for every setting. With few, noisy sensors and a small network it under-weights the data. With a larger network the evidence is mixed (comment 3).

**Are there tests for failure cases?** Only partly. There is a positivity test and a bad-start test, but the positivity test cannot fail (it passes by
construction, since `exp` is always positive) and no test covers NaN readings, invalid starts, noisy readings or few sensors (comments 1, 2 and 4).

## Comments

**1. NaN readings are not caught (`ml/inverse.py`, line 86, `total.backward()`). Medium.**
With one NaN reading the loss is NaN from the first step. Training runs to the end without any message and returns `alpha = nan`.
Suggested fix, before `total.backward()`:
```python
if not torch.isfinite(total):
    raise FloatingPointError(f"loss is {float(total)} at step {step}; check the readings for NaN")
```

**2. Invalid start values (`ml/inverse.py`, line 78, `math.log(alpha0)`). Low to medium.**
`alpha0 = 0` or `-0.05` raises `ValueError: math domain error`, which does not say what is wrong. `alpha0 = nan` is accepted and gives `alpha = nan`.
Suggested fix, at the top of `train_inverse`:
```python
if not (math.isfinite(alpha0) and alpha0 > 0):
    raise ValueError(f"alpha0 must be a positive number, got {alpha0}")
```

**3. The default data weight of 1 may be too small for sparse noisy data (`ml/inverse.py`, line 40 `DEFAULT_WEIGHTS` and line 64). Medium, and not settled.**
I used `train_inverse` on the noisy datasets from `data/make_inverse_data.py` with 5 sensors and 5% noise, from a start of 0.02. With the test-sized network
(32 x 3, 1500 steps):

| Hidden alpha | Data weight 1 (default) | Data weight 10 |
|---|---|---|
| 0.05 | 0.0368 (-26%) | 0.0441 (-12%) |
| 0.08 | 0.0629 (-21%) | 0.0743 (-7%) |

The finite difference fit gets these cases within 1% (`docs/inverse_fd_baseline.md`). The reason is that the data term is a mean over only 105 readings and has a
floor equal to the noise variance (0.0025 at 5% noise), so with weight 1 it can be outvoted by the physics terms. The default of 1 was chosen on the real file
(16 training sensors, about 2% noise).
**Update, 30 Dec:** a later run with a larger network (64 x 4, 4000 steps, 2048 points, one seed) did not confirm this. On the hardest case (5 sensors, 5% noise,
hidden alpha 0.05) weight 10 was no better than weight 1: -8.5% against -7.8%. In those runs alpha was also still rising at the end of training with weight 1
(0.0366, 0.0426, 0.0453 and 0.0461 at a quarter, half, three quarters and the end), so part of the low estimate is unfinished training. So the weight question is
open. Suggestions: print the data term next to the noise variance in the log (a ratio near 1 means the fit has reached the noise level), and decide the weight in the
Day 4 study with several seeds, on the 5-sensor, 5%-noise case as well as the real file. See `docs/inverse_vs_fd.md`.

**4. The tests cover only clean data and the tolerance is loose (`tests/test_inverse.py`). Medium.**
All recovery tests use noise-free readings from 20 sensors, and they allow a 12% error. The actual error in that setup is -5.9%
(0.0471 and 0.0470 from starts of 0.02 and 0.2), so the test would still pass if the code got twice as bad. The finite difference fit gets 0.2% on
the same data. Suggested additions, all of which I ran against a patched copy and which pass (9 new tests, and V's 10 still pass):
- a NaN reading raises `FloatingPointError` (comment 1) and invalid starts raise `ValueError` (comment 2);
- far-off starts 0.001 and 1.0 recover alpha within 12% (this documents the good behaviour above);
- with the data weight set to 0, alpha is *not* recovered. It drifted to 0.0047 from a start of 0.02, because only the data term tells the model how fast the heat decays;
- a misspelled weight name is rejected (comment 5);
- replace `test_alpha_stays_positive_even_from_a_bad_start`, which cannot fail, with the far-off-start test.

**5. Misspelled weight names are ignored (`ml/inverse.py`, line 75). Low.**
`weights={"dat": 10}` gives exactly the same alpha as the default (0.05668 both), so a typo trains with the wrong balance and says nothing. This is the
same pattern as in `ml/physics/loss.py`. Suggested fix, a shared check:
```python
unknown = set(weights or {}) - set(DEFAULT_WEIGHTS)
if unknown:
    raise ValueError(f"unknown loss weight(s) {sorted(unknown)}; allowed: {sorted(DEFAULT_WEIGHTS)}")
```

## What is good
- `log_alpha` keeps alpha positive and gives alpha its own learning rate.
- The true alpha is used only in `evaluate`, after training, and the sensors are split by sensor for the held-out score.
- `test_alpha_is_the_true_one_at_the_exact_solution` is a strong test: the loss is about zero only at the true alpha.
- `test_a_different_hidden_alpha_is_found_too` guards against a solver that always returns 0.05.
- The start guess does not matter: 0.001, 0.02, 0.2 and 1.0 all end near 0.047 on clean data.

## How I checked
- Read the code and ran `python -m pytest tests/test_inverse.py` (10 passed).
- Ran the solver in the test setup and printed the recovered alpha instead of only the pass/fail.
- Probed: start values 0, -0.05 and NaN; one NaN reading; data weight 0; a misspelled weight; starts of 0.001 and 1.0; and noisy 5-sensor data from `data/inverse_*.npz`.
- Applied the suggested fixes to a scratch copy and ran the proposed tests. `ml/inverse.py` itself was not changed.

## Limits of this review
One seed, the test-sized network for the noisy probes, and CPU only. I reviewed `ml/inverse.py` and its tests, not the frontend or the earlier files.
