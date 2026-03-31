# Quadcopter Residual Data Iterator

Source file:

- `examples/trajectorytracking/quadcopter/quadcopter_residual_iterator.jl`

The residual iterator rebatches the cached singleton predictive samples collected from the trained nominal controller. Each cached sample has the form:

- `(x_0, y_ref, y_nom, u_true)`

where:

- `y_ref` is the output reference window
- `y_nom` is the nominal predicted output rollout over the same surviving horizon

The iterator buckets samples by horizon so residual training can use efficiently batched tuples with a consistent `(horizon_ref, horizon_nom)` pair within each batch.
