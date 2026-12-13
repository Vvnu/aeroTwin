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