# Soujanya: Week 2 and Week 3 viva answers

My part of AeroTwin: the finite difference solver, the synthetic sensor data, the collocation points, the
hot-wall reference, the comparison of the PINN with the finite difference field, the sensor loader, and a
review of the physics loss. Numbers below come from files in this repository; the file is named where it matters.

## Dry run from a clean clone

Checked on a fresh clone of the repository on 20 Dec (Python 3.12, CPU), after pulling V's latest changes to `main`. On Windows with Python 3.13, run the same
commands once and write down anything that differs.

| Step | Command | Result |
|---|---|---|
| 1 | `pip install -r requirements.txt` | installs, including `deepxde` 1.15.1 and PyTorch |
| 2 | `python -m pytest` | **127 passed** in about 19 s |
| 3 | `python -m ml.collocation` | writes `outputs/collocation.npz`: 8192 interior, 2048 boundary, 1024 initial points |
| 4 | `python data/generate_hotwall.py` | same numbers as the committed file (largest difference 0.0) |
| 5 | `python data/generate_sensor_data.py` | 420 rows, 7 missing, 6 outliers; the committed data files are reproduced (the clean CSV differs only by a final newline) |
| 6 | `python -m ml.train_pinn` | 231 s; error 0.0426 and residual 0.0195 on 20,000 fresh points |
| 7 | `python -m ml.compare --model outputs/pinn.pt --report docs/pinn_vs_fd.md` | writes two figures and the report |
| 8 | `python -m ml.train_pinn --steps 1000 --hole 0.3,0.7,0.3,0.7,0.3,0.7 --name pinn_hole` | runs; a short smoke run to make the model the audit's hole test needs |
| 9 | `python -m ml.audit --hole-model outputs/pinn_hole.pt` | runs and writes `outputs/audit.json`; on the 3000-step model: accuracy 0.0418 and residual 0.0191 pass, cold faces (max 0.0565) and maximum principle (min -0.054) fail narrowly, as in `docs/physics_audit.md` |
| 10 | `cd frontend && npm ci && npm run build` | builds (one warning about chunk size, no errors) |

The hole test in step 9 used a 1,000-step model only to check that the command chain works, so its numbers mean nothing. The full 3,000-step hole model takes about 5 minutes on a CPU, longer than the 5-minute limit of the tool I used for the check. V's results are in `docs/physics_audit.md` and `docs/pinn_results.md`.

Things the dry run turned up, and what was done:

- Regenerating `data/reference_hotwall.npz` changes the file's bytes but not its numbers, so `git status` shows it as modified. Restore it with `git restore data/`.
- The EDA notebook used to overwrite `data/sensor_data_clean.csv` with a 406-row version, so running it from a clean clone changed a data file the tests depend on. It now saves to `outputs/sensor_data_detected.csv`.
- `README.md` still says "expect 25 passed" for the tests. The real number is 127. To tell V.

## Finite difference solver

**What is the finite difference method?**
It replaces derivatives by differences between neighbouring grid values. The second derivative becomes (u[i+1] - 2u[i] + u[i-1]) / dx squared, and the time derivative a forward difference.

**What are FTCS and Crank-Nicolson?**
FTCS (forward time, centred space) computes each new value directly from the old ones. It is first order in time and second order in space. Crank-Nicolson averages the old and new time levels, so each step solves a sparse linear system. It is second order in both and does not blow up for large time steps.

**What is the stability limit of FTCS?**
In 3D, alpha * dt * (1/dx squared + 1/dy squared + 1/dz squared) must be at most 1/2. With equal spacing that is alpha * dt / dx squared at most 1/6. The solver raises an error for a larger time step instead of returning garbage. The hot-wall run uses dt = 0.005 on a 21-point grid, which gives 0.3 against the limit of 0.5.

**How do you know the solver is right?**
I compare it with the exact solution exp(-3 pi squared alpha t) * sin(pi x) * sin(pi y) * sin(pi z), and check the error falls about four times each time the grid spacing is halved, which is second order. On the 21-point grid the largest difference from the exact solution is 7.5e-4 (`data/sensor_metadata.json`). There are 19 solver tests.

**Why a second reference, the hot wall?**
The sine case is smooth and has a formula. The hot wall has one face at temperature 1 and a cold start, so the solution has a sharp front and no formula. I check it with properties any correct solution must have: the temperature stays between 0 and 1 (maximum principle), every point only heats up, the solution is symmetric in y and z, and it settles as the grid is refined (`tests/test_hotwall.py`).

**What is the maximum principle, and why use FTCS for the hot wall?**
With no heat source, the temperature cannot go above the largest or below the smallest boundary or starting value. FTCS under its stability limit builds each new value as a weighted average of old neighbours with non-negative weights, so it keeps this property exactly. Crank-Nicolson can overshoot next to a sharp jump.

## Sensor data

**How was the sensor data made?**
From the exact solution at 20 random interior sensors, 21 times each (420 readings). I added Gaussian noise with standard deviation 0.02, a constant error per sensor (std 0.01), a slow drift, 6 spike outliers of size 0.3, and 7 dropouts. The sensors sit at least 0.1 away from every face.

**Why keep the true temperature in the file?**
For checking only. `data/sensor_data.csv` has the columns `T_true` and `is_outlier`. `ml/sensors.py` refuses any file that contains them, so the answer cannot leak into training.

**How was the data cleaned?**
Two ways, and they differ by one reading. The committed `data/sensor_data_clean.csv` (407 rows) is made by the generator, which drops the 7 missing readings and the 6 spikes using its own flags. That is a best case. The notebook uses a detector that does not know the flags: it compares each reading with a straight line through its neighbours. It finds the same 6 spikes and also removes one good reading, leaving 406.

**Is the noise Gaussian?**
Close to it. After removing spikes the residual spread is 0.024 (0.02 noise plus bias and drift) and a Shapiro-Wilk test gives p = 0.35, so there is no sign of non-Gaussian noise.

**Why split by sensor and not by row?**
Readings from one sensor are almost the same from one time to the next. If rows are split at random, the model sees nearly the same readings in training and validation and the score looks better than it is. `split_by_sensor` keeps all the readings of a sensor on one side.

**Can the data recover the diffusivity alpha?**
Roughly. A simple fit of alpha, assuming the sin-sin-sin shape is known, gives 0.0475 if sensor bias and drift are ignored and 0.0525 if one shared offset and drift are fitted. Both are 5% from the true 0.05, and the error is larger than the fit's own standard error, because the sensor faults are systematic. So the Week 3 result should be judged with a few percent tolerance. The PINN also has to learn the shape, so its error will likely be larger.

**Why do late readings matter less?**
The temperature decays to about 23% of its starting value by t = 1, while the noise stays at 0.02. The average temperature over the sensors is 0.58 at t = 0, 0.29 at t = 0.5 and 0.14 at t = 1.

## Collocation points

**What is a collocation point?**
A point (x, y, z, t) where the equation is checked. It needs no measured value, only a place to evaluate the residual. `ml/collocation.py` makes three groups: interior points (the heat equation), points on the six faces (temperature 0) and points at t = 0 (the starting shape).

**Why Sobol points and not random ones?**
A scrambled Sobol sequence spreads points more evenly, with fewer gaps and clumps. At 1,024 points its discrepancy (a measure of unevenness) is about 100 times lower than for random points, and a test checks that it is at least 10 times lower. The same number of points then covers the space better.

**Why are the boundary points split evenly over the faces?**
So no face is under-sampled. With 2048 points the six faces get 342, 342, 341, 341, 341 and 341.

## Comparing the PINN with the finite difference field

**What do the error and residual maps show?**
The error map is the model minus the finite difference field, in nine panels (three heights z, three times). The residual map is |dT/dt - alpha * (T_xx + T_yy + T_zz)| for the model. The error says whether the temperature is right. The residual says whether the model obeys the heat equation, whatever its answer.

**What are the results?**
For the model from `python -m ml.train_pinn` (default settings, seed 42): on 20,000 random fresh points, relative L2 error 0.0426 and RMS residual 0.0195. On every node of the finite difference grid, 0.0531 and 0.0239. The target is below 5% and below 0.02. See `docs/pinn_vs_fd.md`.

**Why are the two sets of numbers different?**
The finite difference grid includes the faces, where the true temperature is 0 and the model is least accurate. About 64% of the nodes lie within 0.1 of a face and they hold 89% of the squared error. Random points have far fewer near the faces. The targets were set for the random points.

**Why is the error largest near the faces?**
The faces are enforced only by a penalty in the loss (a soft constraint), so the model can miss zero by a small amount there. V's audit saw the same thing from another side: on the 3000-step model the largest temperature on a cold face is 0.056 against a limit of 0.05. V's seed study (`docs/pinn_results.md`) tested a larger boundary weight and it did not help. Training twice as long (6000 steps) brought the face error under the limit on all three seeds, so the likely cause is under-training. I had guessed a larger boundary weight would help; V's test shows it does not.

**Does the physics audit agree with your maps?**
Yes. The audit judges the model on 20,000 fresh random points with the exact solution. It passes accuracy (0.042) and residual (0.019), and fails narrowly on the cold faces and on the maximum principle, because the model dips slightly below zero (minimum -0.054, limit -0.02). My maps show where: the error sits next to the faces. The audit gives pass or fail; the maps show the location.

**The relative error is biggest at t = 1, but the absolute error is not. Why?**
The temperature has decayed to about 23% of its start, so the same absolute error is a bigger share of a smaller signal.

**Is 4.3% good?**
It meets the Week 2 target on the random points, but it is one run of one seed and the target is defined as a mean over three seeds. It is also for a unit cube with synthetic data, not for the real blade.

## Review of the physics loss

**What did you check in `ml/physics/loss.py`?**
I compared its derivatives with finite differences (they agree to 1e-10 for the time derivative and 1e-7 for the Laplacian), and compared it with my own independent code in `ml/compare.py`. I found no error. I suggested three small changes: a misspelled loss-weight name is silently ignored, a model that is linear in its inputs crashes the derivative code, and the starting shape and boundary values are fixed to one problem, so the hot-wall case cannot be trained.

**What is the difference between a soft and a hard boundary condition?**
A soft one is a penalty term in the loss, which the model can violate slightly. A hard one is built into the model's form so it is always satisfied. We use soft conditions.

## Limits and honest answers

**What are the limits of your work?**
The cube is not the blade. The sensor data is synthetic. The finite difference field is a reference with its own small error (7.5e-4), not the exact truth. The PINN results are one seed on a CPU. The detector that cleans the data was tuned on data where the answer is known, so its "6 of 6" is optimistic for real data.

**Why a PINN if a finite difference solver already gives the answer?**
For the forward problem on a simple cube, the solver is simpler and accurate, which is why I use it as the reference. A PINN is interesting when the diffusivity is unknown and has to be found from a few sensor readings (the Week 3 inverse problem), and later for fast evaluation. Week 4 compares their speeds.

**What would you do next?**
Train longer, since V's results show that fixes the face error, and use `ml/sensors.py` for the inverse problem, scoring the recovered alpha against 0.05 with a tolerance of a few percent.

---

# Week 3: the inverse problem

In Week 3 the question is turned round: given temperatures at a few sensors, find the diffusivity alpha. My part: datasets with a known hidden
alpha, a classical finite difference fit as the baseline, the comparison with V's PINN, and a review of V's inverse solver.

**What is the inverse problem?**
Normally we know alpha and compute the temperature. Here we measure the temperature at a few sensors and must find alpha. The PINN does it by making alpha a trainable number. The classical way is to try values of alpha, run the solver, and keep the one whose simulated temperature matches the readings best.

**How did you make data where the answer is hidden?**
From the exact solution with a chosen alpha: 0.03, 0.05 and 0.08, not only the project's 0.05, because a method that works at one value may have memorised it. I added Gaussian noise of 0, 2 and 5 percent, where 2 percent means a standard deviation of 0.02. The files keep the true alpha in a separate field for scoring, and the loader keeps it away from the model. There are 9 files, each with 20 sensors and 420 readings.

**How does the finite difference baseline work?**
A loop: pick a trial alpha, run the finite difference solver, compare with the readings, and let scipy's least squares adjust alpha. It uses the same information as the PINN: the start shape, zero faces, and the readings. A fit takes 8 to 12 solver runs, about 5 to 7 seconds. Starting from 0.02 or 0.2 gives the same answer.

**How accurate is it?**
On clean data within 0.2%. On the nine noisy cases within 1.7% (hidden alpha 0.05), and over 540 fits with different noise draws none ended more than 10% off; the worst single error was 9.2%, with 5 sensors, 5% noise and the fast alpha of 0.08.

**How does the PINN compare?**
On the same readings (`docs/inverse_vs_fd.md`): the small PINN (32 x 3, 2500 steps, about 20 s) is 10 to 21% low with data weight 1 and 7 to 12% low with weight 10. A larger PINN (64 x 4, 4000 steps, about 160 s) is 3.0% low on 20 sensors with 2% noise and 7.8% low on 5 sensors with 5% noise. The FD fit is better and faster in every case I ran.

**Does noise or the number of sensors matter more?**
For the PINN, the number of sensors: with weight 1 its error goes from -10.6% (20 sensors) to -13.3% (10) to -20.5% (5), and is almost the same at 0, 2 and 5% noise. The FD fit hardly changes with either. So the PINN's error looks like a training error, not a noise error.

**Does that show the PINN is a bad method?**
No. The cube, the equation, the start shape and the faces are all known exactly, which is the easy case for a solver. A PINN may pay off where there is no fast solver or the geometry is awkward. I did not test that. I also used smaller settings than V's full run, and one seed.

**Why is alpha low on the real sensor file?**
Two causes. About 4 to 5 percent is in the data: the sensors drift upward, so the temperature looks as if it decays more slowly and alpha comes out too small. The FD fit, with no training, is also low there: 4.7% on average over 21 fits on V's seven cases. The rest, 3 to 9 points, is the PINN, which had not finished converging. I proved the drift on the FD fit by regenerating the file without it (+1.1% without drift, -4.8% without bias, +0.2% with noise only). I did not test the PINN without drift.

**What does the "+/-" on the FD result mean?**
The standard error from the random noise only. On the real file it is 0.0003, far smaller than the real 4% error, because the error comes from drift, which the model does not contain. An error bar never covers an error in the model.

**What did you find in the review of V's inverse solver?**
Five comments (`docs/inverse_review.md`). Alpha is kept positive by `exp(log_alpha)`, and starts from 0.001 or 1.0 still recover it. But NaN readings run silently to an alpha of NaN, invalid start values give an unclear error, misspelled loss-weight names are ignored, and the tests use only clean data with a loose 12% tolerance. On the data weight I first said the default of 1 was too small. That held for a small network, but a larger network showed no gain from weight 10, so I changed the comment to "not settled".

**Was your first claim about the data weight wrong?**
Partly. It was true for the small network (for example 5 sensors, 5% noise: -20% with weight 1, -12% with weight 10). With the larger network the difference disappeared (-7.8% against -8.5%, one seed each). I corrected the review instead of leaving it.

**What are the limits of your Week 3 work?**
The PINN ran with reduced settings, one seed and hidden alpha 0.05 only. The hidden-alpha data has Gaussian noise and no other faults. The FD fit is given the exact equation. Run times are from one CPU. And this is still a unit cube, not the blade.

**A note on the Week 2 numbers.**
The error figures in my Week 2 answers (4.3%, and 5.3% on the grid nodes) are for the 3000-step model. The task sheet says V's newer 6000-step model gives 0.0299 on the grid nodes, but I have not checked that number myself. I still have to re-run `docs/pinn_vs_fd.md` with that model, so quote the new figure only after I have.

**What would you do next?**
Re-run the report with the 6000-step model, run the PINN with three seeds at V's full setting, and read a real blade mesh (STL or OBJ) instead of a generated one. That last part is planned, not done.
