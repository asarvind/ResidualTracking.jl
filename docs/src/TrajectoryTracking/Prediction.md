# Prediction

Closed-loop prediction utilities for trajectory-tracking networks.

`predicttrajectory` rolls out a controller on a `DiscreteSystem` and returns the full
predicted state, output, and control trajectories. For predictive residual tracking
networks, the prediction at each control step is recomputed from the current state using
a fresh nominal future rollout `y_nom` over the remaining reference horizon. The
predictive auxiliary signal passed to the residual branch is then derived internally as
the nominal future output error `e_pred = y_ref - y_nom`.

This same predictive rollout path is used for:

- `PredictiveResidualNet`
- `PredictiveDifferenceResidualNet`
- `PredictiveGainResidualNet`
- `PredictiveTrajectoryDifferenceResidualNet`

Rollout truncation can use two independent criteria:

- state-space bounds via `bounds`
- output-deviation bounds via `output_deviation_bounds`, applied to `y_k - y_ref_k`

The same options apply to the inner nominal rollout used by predictive residual and
predictive difference residual tracking networks.

`collectresidualdata` augments iterator samples of the form `(x_0, y_ref, u_true)` with
the predicted future output trajectory `y_nom`, producing `(x_0, y_ref, y_nom, u_true)`
for predictive residual training workflows. The predictive auxiliary error
`e_pred = y_ref - y_nom` is derived later during training or controller evaluation.
The controller argument, system model, `outputmap`, item format, and return structure
are documented explicitly below so the prediction/data-collection interface can be used
without reading the source.

```@docs
ResidualTracking.TrajectoryTracking.Prediction.predicttrajectory
ResidualTracking.TrajectoryTracking.Prediction.collectresidualdata
```
