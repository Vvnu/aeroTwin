# Viva preparation

## Questions and answers

**What is AeroTwin?**
A digital twin that will predict temperature in a turbine blade and show it in 3D. It is still being built.

**What is a digital twin?**
A software model of a physical object, kept in step with it using its sensor data. Ours uses synthetic data, so it is a prototype.

**What is a PINN?**
A neural network whose training loss includes the governing differential equation.

**What model have you used?**
A fully connected network: 4 inputs, 4 hidden layers of 64, 1 output, 12,865 parameters.

**Why tanh and not ReLU?**
The heat equation needs second derivatives. ReLU's second derivative is zero almost everywhere.

**How are the derivatives calculated?**
Automatic differentiation (torch.autograd), not finite differences.

**What is a collocation point?**
A point in space and time where the equation residual is checked. It needs no measured value.

**What is the Adam optimiser?**
Gradient descent that adapts the step size for each weight using running averages of the gradients.

**What does relative L2 error 0.0629 mean?**
The size of the error is about 6.3% of the size of the true solution, over 20,000 random points.

**Forward and inverse problem?**
Forward: material property known, find temperature. Inverse: temperature readings known, find the property.

**Why not a normal numerical solver?**
For forward problems, finite difference or finite element solvers are often faster and more accurate. PINNs are attractive for inverse problems and sparse data.

**Limitations?**
Simple cube geometry so far, synthetic data, no physics loss yet, no validation against real measurements.

## Resources, in order

1. DeepXDE heat equation demo: https://deepxde.readthedocs.io/en/latest/demos/pinn_forward/heat.html
2. DeepXDE inverse diffusion demo: https://deepxde.readthedocs.io/en/latest/demos/pinn_inverse/diffusion.1d.inverse.html
3. Raissi et al., PINNs part I: https://arxiv.org/abs/1711.10561
4. Raissi et al., PINNs part II (discovering equations): https://arxiv.org/abs/1711.10566
5. Karniadakis et al., Physics-informed machine learning (review): https://doi.org/10.1038/s42254-021-00314-5

## Added on 13 Dec: training and evaluation

**What is a loss curve?**
A plot of the training loss against the step number. A falling curve means the model is learning.

**Why is the y axis logarithmic?**
The loss falls by two orders of magnitude. A log scale keeps both the early and the late progress visible.

**Why does the curve have spikes?**
Each step uses a different random batch, so the loss at a single step is noisy. The moving average shows the trend.

**Your temperature error is 6%. Why is the heat equation residual 36%?**
The residual uses derivatives of the network, and derivatives amplify small errors. The model was trained on answers, not on the equation.

**What is the PDE residual?**
dT/dt - alpha * (T_xx + T_yy + T_zz). It is zero when T obeys the heat equation.

**Is 6% error good?**
For a 3000 step baseline on a known smooth function, it is a start. It is not a result about the real problem, because the model was shown the answers.

## Added on 20 Dec: Week 2 (PINN, audit, dashboard link)

**What changed from the baseline to the PINN?**
The baseline learned from exact answers. The PINN learns from the physics only: its loss measures how badly the heat equation, the cold faces and the starting shape are broken. It never sees the exact solution during training.

**What are the three loss terms?**
PDE residual inside the cube, T = 0 on the six faces, and T = sin(pi x) sin(pi y) sin(pi z) at t = 0. Each is a mean squared error, and the total is their weighted sum (weights all 1).

**How do you get the second derivatives?**
Differentiate the network output once with autograd and `create_graph=True`, then differentiate each first derivative again. The graph is kept so the loss can still be back-propagated.

**You used DeepXDE and your own loss. Why both?**
They are a cross-check. DeepXDE gave 3.3% error, our own loss 4.2% at 3000 steps. If a bug is in one, the two disagree.

**What bug did the audit catch?**
The first DeepXDE script used hessian(i=0, j=k), which gives T_xx + T_xy + T_xz, not T_xx + T_yy + T_zz. The loss was small, but the error against the exact solution was 0.61. A small loss only says the network obeys the equation you wrote.

**Why did you add a learning-rate decay?**
A constant rate gave a spike on the last step (error 0.44). Cosine decay takes smaller steps near the end.

**What does the audit check, and why on fresh points?**
Accuracy, PDE residual, cold faces, start shape, maximum principle and cooling in time, on 20,000 points that were never used for training. A low loss on training points could mean the network only memorised them.

**What is the maximum principle?**
With cold faces and a start shape between 0 and 1, heat conduction cannot create a temperature outside 0 to 1. Our model dips to about -0.038, so that check still fails slightly.

**What did the hole test show?**
We removed all interior training points inside a box and compared with the normal model inside that box. A small box (6% of the volume) cost 1.1 times the error, a large box (34%) cost 1.7 times. The physics loss fills gaps, but not for free.

**What did the 3 seeds show?**
At 3000 steps the mean error was 0.0455 (seed 2 alone failed with 0.0505). At 6000 steps it was 0.0217, with every seed passing and a smaller spread. The model was under-trained at 3000 steps. We did not test beyond 6000.

**Raising the boundary weight, did it help?**
No. It made the PDE residual worse (0.038) and did not fix the faces. More training steps did.

**How do the predictions reach the dashboard?**
`export_predictions.py` reads the 1968 blade vertices (scaled into the unit cube), runs the model at 11 times, and writes `predictions.json`. The viewer turns each value into a colour at its vertex.

**Is the blade picture real physics?**
No. The model solves heat on a cube; the blade is only scaled into it, and the values are dimensionless. It shows that the chain model -> file -> viewer works. Real blade geometry and boundary conditions are later work.

**Why does a test failure on one machine matter?**
Praveen's Mac showed 27 failures. The cause was a test that imported DeepXDE, which sets PyTorch's default device to Apple MPS or CUDA, so later tests mixed devices. We replaced the import with a check that only looks whether the package is installed. A clean-clone run on a different machine found what ours had not.

**Limits of what we have shown?**
One smooth exact solution, a unit cube, three seeds, synthetic data, heat conduction only. No validation on real sensor data or on the real blade.