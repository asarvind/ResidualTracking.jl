# train!

In-place training loop for trajectory-tracking networks.

The training loop consumes an iterator that yields either:
- `(x_0, y_ref, u_true)` for nominal-only and state-residual training
- `(x_0, y_ref, y_nom, u_true)` for predictive residual-style training

Each iterator item may contain a single sample or a full batch. The loop uses
separate optimiser states for the nominal and residual branches, even when the
same optimiser rule is used for both.

For predictive residual-style training, `y_nom` is expected to be precomputed, for
example with `Prediction.collectresidualdata`. The training loop then derives
`e_pred = y_ref - y_nom` internally and does not perform rollout or prediction inside
the optimisation loop. This applies to:

- `PredictiveResidualNet`
- `PredictiveDifferenceResidualNet`
- `PredictiveGainResidualNet`
- `PredictiveTrajectoryDifferenceResidualNet`

```@docs
ResidualTracking.TrajectoryTracking.Training.train!
```
