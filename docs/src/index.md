# ResidualTracking

`ResidualTracking.jl` is a compact public code release for neural-network residual control in nonlinear trajectory tracking.

The package exposes:
- transformer components used by the tracking networks
- discrete control-system utilities
- nominal, state-residual, predictive-residual, and predictive-gain tracking models

## Recommended reading order

1. `Tutorials/TrajectoryTracking/Setup.md`
2. the system-specific tutorial page for car, robot arm, or quadcopter
3. the iterator pages if you want the data pipeline details

## Tutorials

Reference scripts:
- `examples/trajectorytracking/car/car_tracking.jl`
- `examples/trajectorytracking/robotarm/robotarm_tracking.jl`
- `examples/trajectorytracking/quadcopter/quadcopter_tracking.jl`

All tutorial scripts are written to reuse cached checkpoints and evaluation artifacts on reruns.
