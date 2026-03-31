# Quadcopter Tracking

## Data and setup

The quadcopter tutorial uses the same rollout dataset as the ICML quadcopter experiments.

Expected file:

- `examples/data/trajectorytracking/quadcopter/quadcopter_tracking_data.jld2`

Download link:

- <https://drive.google.com/uc?export=download&id=1FF2ytX9O3tr0e1HbXtDUgiVnzzn2uVl9>

Reference script:

- `examples/trajectorytracking/quadcopter/quadcopter_tracking.jl`

## System architecture

The quadcopter tutorial keeps the full 12D state used in the stored dataset:

- `x = [p_x, p_y, p_z, v_x, v_y, v_z, phi, theta, psi, p, q, r]`

with:

- `state_dim = 12`
- `output_dim = 3`
- `control_dim = 3`

The discrete system and output map are defined in:

- `examples/controlsystems/quadcopter/QuadcopterRef.jl`

The tracked output is the 3D position `x[1:3]`. The tutorial uses:

- sampling period `tau = 0.05`
- integration step `dt = 0.01`

## Training setup

The tutorial keeps the same four model families as the car and robot-arm tutorials:

- nominal
- state residual
- predictive residual
- predictive gain

The default training choices are:

- `seed = 1`
- `train_fraction = 0.8`
- `nominal_max_horizon = 40`
- `control_loss_scale = Float32[1, 1, 1]`
- `optimizer = Adam(1f-3)`
- `predictive_gain_error_feature_dim = 3`
- `predictive_gain_aux_reg_lambda = 1f-3`

## Cached artifacts

The script caches:

- nominal checkpoint
- predictive residual dataset
- state residual checkpoint
- predictive residual checkpoint
- predictive gain checkpoint
- held-out tracking results
- held-out initial-control timing results

All are stored under:

- `examples/data/trajectorytracking/quadcopter/cache/`

## Held-out evaluation

The held-out evaluation stores the full predicted output trajectory `y_pred` for each model on each evaluated test rollout.

The script also stores a separate cached measurement of initial control-input latency for:

- `nominal`
- `state_residual`
- `predictive_residual`
- `predictive_gain`

so the controller-time comparison is kept separate from full rollout evaluation time.
