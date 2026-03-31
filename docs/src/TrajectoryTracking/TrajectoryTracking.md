# TrajectoryTracking

Neural network models for computing control inputs that track future output
trajectories from an initial state.

Exports
- `NominalTrackingNet`
- `StateResidualNet`
- `PredictiveResidualNet`
- `PredictiveDifferenceResidualNet`
- `PredictiveGainResidualNet`
- `PredictiveTrajectoryDifferenceResidualNet`
- `TrackingNet`
- `nominalnet`
- `residualnet`

Residual formulations
- `StateResidualNet` learns the conventional residual correction from `(x_0, y_ref)`.
- `PredictiveResidualNet` learns the correction map from `(x_0, y_ref, y_nom)`,
  where the predictive auxiliary signal is the internally derived error
  `e_pred = y_ref - y_nom`.
- `PredictiveDifferenceResidualNet` learns a shared comparison model and defines the
  correction as a difference of two evaluations,
  `f(x_0, y_ref, y_nom, e_pred) - f(x_0, y_ref, y_nom, 0)`.
- `PredictiveGainResidualNet` learns a context-conditioned gain matrix
  `K(x_0, y_ref, y_nom)` and applies it to pooled predictive-error features, so the
  residual correction is structurally zero whenever the predictive error is zero.
- `PredictiveTrajectoryDifferenceResidualNet` learns a shared comparison model and
  defines the correction as
  `f(x_0, y_ref, y_nom, y_ref[:, 1:H_nom, :]) - f(x_0, y_ref, y_nom, y_nom)`.

Intended use
- `NominalTrackingNet` predicts the nominal control from the initial state and the
  future reference trajectory.
- A residual network refines that nominal control either from the current tracking setup
  alone or from a predictive auxiliary trajectory derived from the nominal future
  rollout and its tracking error.
- `TrackingNet` wraps the nominal branch together with either residual formulation.

## NominalTrackingNet

```@docs
ResidualTracking.TrajectoryTracking.NominalTrackingNet
```

## StateResidualNet

```@docs
ResidualTracking.TrajectoryTracking.StateResidualNet
```

## PredictiveResidualNet

```@docs
ResidualTracking.TrajectoryTracking.PredictiveResidualNet
```

## PredictiveDifferenceResidualNet

```@docs
ResidualTracking.TrajectoryTracking.PredictiveDifferenceResidualNet
```

## PredictiveGainResidualNet

```@docs
ResidualTracking.TrajectoryTracking.PredictiveGainResidualNet
```

## PredictiveTrajectoryDifferenceResidualNet

```@docs
ResidualTracking.TrajectoryTracking.PredictiveTrajectoryDifferenceResidualNet
```

## TrackingNet

```@docs
ResidualTracking.TrajectoryTracking.TrackingNet
```

## Accessors

```@docs
ResidualTracking.TrajectoryTracking.nominalnet
ResidualTracking.TrajectoryTracking.residualnet
```
