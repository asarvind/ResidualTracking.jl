# Robot Arm Nominal Data Iterator

The nominal robot-arm iterator is implemented in:

- `examples/trajectorytracking/robotarm/robotarm_nominal_iterator.jl`

Its job is to convert the raw rollout dataset into nominal training tuples of the form:

- `(x_0, y_ref, u_true)`

## Raw stored rollout format

Each element loaded from `robotarm_tracking_data.jld2` is a named tuple containing at
least:

- `state_trajectory`
- `input_signal`

The raw stored state is 14D, but the tutorial strips it to the arm state only:

- `x = [q1, q2, q3, qd1, qd2, qd3]`

using:

```julia
strip_arm_state(X::AbstractMatrix{<:Real}) = Float32.(X[1:6, :])
```

The tracked output is the 2D end-effector position computed from the stripped arm state:

```julia
function rollout_output_trajectory(X_arm::AbstractMatrix{<:Real})
    return reduce(hcat, (Float32.(RobotArm3DOF.outputmap(Vector(X_arm[:, k]))) for k in axes(X_arm, 2)))
end
```

## Rollout-level split

The iterator is built only on `train_rollouts`, obtained from a rollout-level shuffled
split:

```julia
train_indices, test_indices = split_rollout_indices(length(rollouts), seed; train_fraction=0.8)
train_rollouts = rollouts[train_indices]
```

This prevents train/test leakage between windows from the same original rollout.

## Sampling logic

The iterator samples a horizon first, then samples one rollout and one valid start index
for that horizon. Each yielded nominal training batch contains:

- `x_batch :: (6, batch_size)`
- `y_ref_batch :: (2, horizon, batch_size)`
- `u_batch :: (3, batch_size)`

Unlike the car tutorial, the robot-arm iterator does not need a special `:turn` pool.
The stored arm trajectories are already nontrivial, so uniform rollout-window sampling
is sufficient.

Horizons are sampled from `1:max_horizon`, with weights proportional to `sqrt(horizon)`.
Only horizons with at least `batch_size` valid windows are retained.

## Reference configuration

The main tutorial uses:

```julia
nominal_iter = NominalRobotArmBatchIterator(
    train_rollouts;
    max_horizon=20,
    batch_size=16,
    num_batches=3000,
    rng=MersenneTwister(seed),
)
```

with first-batch shapes:

- `x_0 = (6, 16)`
- `y_ref = (2, 4, 16)`
- `u_true = (3, 16)`

So one nominal epoch is fixed to `3000` batches.
