# Quadcopter Nominal Data Iterator

Source file:

- `examples/trajectorytracking/quadcopter/quadcopter_nominal_iterator.jl`

The nominal iterator samples rollout windows from the shuffled training split only and emits batched tuples:

- `(x_0, y_ref, u_true)`

For the quadcopter tutorial:

- `x_0` has shape `(12, batch)`
- `y_ref` has shape `(3, horizon, batch)`
- `u_true` has shape `(3, batch)`

The tracked output is position, so `y_ref` is built from the first three state coordinates over the sampled window.
