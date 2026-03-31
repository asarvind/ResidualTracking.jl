# Robot Arm Residual Data Iterator

The residual robot-arm iterator is implemented in:

- `examples/trajectorytracking/robotarm/robotarm_residual_iterator.jl`

It rebatches cached singleton predictive samples into fixed-size residual-training
batches.

## Cached predictive residual sample format

After nominal training, the tutorial collects predictive residual samples and stores each
item as:

- `(x_0, y_ref, y_nom, u_true)`

with singleton batch size `1`.

Here:

- `x_0` is the current 6D arm state
- `y_ref` is the reference end-effector trajectory window
- `y_nom` is the nominal predicted end-effector rollout
- `u_true` is the true 3D control at the current state

The predictive auxiliary error used later by the residual networks is derived from this
cached data as:

- `e_pred = y_ref - y_nom`

so the file does not store `e_pred` separately.

## Singleton normalization

Because the collection stage uses `batch_size = 1`, the iterator first strips the
singleton batch dimension from each sample before rebatching. This normalization is done
by `_singleton_robotarm_residual_sample`.

## Bucketed rebatching

Residual samples can have different horizons, so the iterator groups them by:

- `(size(y_ref, 2), size(y_nom, 2))`

That lets both trajectories stack without padding inside one batch.

Each iteration then:

1. samples a horizon bucket with probability proportional to bucket size
2. samples `batch_size` examples from that bucket with replacement
3. stacks them into one residual-training batch

The yielded batch has the form:

- `x_batch :: (6, batch_size)`
- `y_ref_batch :: (2, H_ref, batch_size)`
- `y_nom_batch :: (2, H_nom, batch_size)`
- `u_batch :: (3, batch_size)`

## Reference configuration

The main tutorial uses:

```julia
residual_train_iter = ResidualRobotArmBatchIterator(
    predictive_residual_data;
    batch_size=16,
    num_batches=750,
    rng=MersenneTwister(seed),
)
```

with first-batch shapes:

- `x_0 = (6, 16)`
- `y_ref = (2, 5, 16)`
- `y_nom = (2, 5, 16)`
- `u_true = (3, 16)`

The state-residual model also uses this iterator. In that case the cached `y_nom` entry
is simply ignored by the state-residual training path.
