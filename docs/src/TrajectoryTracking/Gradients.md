# Training

Gradient utilities for supervised training of tracking networks.

The functions on this page compute gradients for the nominal and residual branches
separately:
- the nominal branch is supervised directly against the ground-truth control target
- the residual branch is supervised against the residual target
  `u_true - u_nom`, formed outside automatic differentiation

Use the 4-argument method for:
- nominal-only tracking networks
- state-residual tracking networks

Use the 5-argument method for:
- predictive residual tracking networks
- predictive difference residual tracking networks
- predictive gain residual tracking networks
- predictive trajectory-difference residual tracking networks

For predictive residual-style training, `y_nom` is treated as fixed input data and the
predictive auxiliary error `e_pred = y_ref - y_nom` is derived inside the predictive
residual forward pass. Rollout and prediction still stay outside automatic
differentiation.

```@docs
ResidualTracking.TrajectoryTracking.Training.gradients
```
