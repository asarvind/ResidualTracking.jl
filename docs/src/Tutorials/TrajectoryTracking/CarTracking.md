# Car Tracking

## System architecture

For the car tutorial, we first construct the discrete-time plant and then define the
tracking network around it. This keeps the controller dimensions tied directly to the
plant model.

We use the 7D single-car model from the example file:

- `examples/controlsystems/singlecar/SingleCar.jl`

The discrete model uses:

- sampling period `tau = 0.25` seconds
- forward-Euler integration substep `dt = 0.01`

For this tutorial, the tracked output is the 2D position component of the state, so the
output map is `x -> x[1:2]`.

```julia
using ResidualTracking

include(joinpath(pkgdir(ResidualTracking), "examples", "controlsystems", "singlecar", "SingleCar.jl"))
using .SingleCar

sys = SingleCar.system(
    0.25;    # discrete sampling period tau in seconds
    dt=0.01, # forward-Euler integration substep
)

outputmap = x -> x[1:2]
```

This gives:

- `state_dim = 7`
- `output_dim = 2`
- `control_dim = 2`

## Tracking network architecture

For the experiment, we instantiate five models with shared architecture settings:

- nominal-only
- state residual
- predictive residual
- predictive difference residual
- predictive gain residual

```julia
using Random

state_dim = 7
output_dim = 2
control_dim = 2
d_model = 128
n_heads = 1
t_depth = 2
seed = 1

common_kwargs = (
    nominal_head_hidden=128,   # nominal head width
    residual_head_hidden=128,  # residual head width
    head_activation=Flux.gelu,
    d_ff=256,                  # transformer feedforward width
    max_len=32,                # positional-encoding horizon scale
)

nominal_net = TrackingNet(
    state_dim,
    output_dim,
    control_dim,
    d_model,
    n_heads,
    t_depth;
    use_residual=false,
    rng=MersenneTwister(seed),
    common_kwargs...,
)

state_residual_net = TrackingNet(
    state_dim,
    output_dim,
    control_dim,
    d_model,
    n_heads,
    t_depth;
    residual_type=StateResidualNet,
    rng=MersenneTwister(seed),
    common_kwargs...,
)

predictive_residual_net = TrackingNet(
    state_dim,
    output_dim,
    control_dim,
    d_model,
    n_heads,
    t_depth;
    residual_type=PredictiveResidualNet,
    rng=MersenneTwister(seed),
    common_kwargs...,
)

predictive_gain_net = TrackingNet(
    state_dim,
    output_dim,
    control_dim,
    d_model,
    n_heads,
    t_depth;
    residual_type=PredictiveGainResidualNet,
    error_feature_dim=3,
    rng=MersenneTwister(seed),
    common_kwargs...,
)
```

## Nominal training handle

We train the common nominal branch through one chosen wrapper model. This handle can be
reassigned to any of the other three models because the nominal architecture is shared
across all four retained variants.

```julia
nominal_training_model = nominal_net

# Equivalent choices if you want to train the same nominal branch through a
# different wrapper:
# nominal_training_model = state_residual_net
# nominal_training_model = predictive_residual_net
# nominal_training_model = predictive_gain_net
```

## Train/test split

We split the stored rollouts once at the rollout level, after shuffling with the
experiment seed. This avoids train/test leakage between sampled windows taken from the
same original rollout.

The reference script uses:

- `seed = 1`
- `train_fraction = 0.8`
- a shuffled permutation `randperm(MersenneTwister(seed), length(rollouts))`

so the split is random but reproducible for a fixed seed.

```julia
rollouts = load_car_rollouts(data_file)
train_indices, test_indices = split_rollout_indices(length(rollouts), seed; train_fraction=0.8)
train_rollouts = rollouts[train_indices]
```

All training and residual-data collection stages use only `train_rollouts`. The
held-out evaluation later reuses `test_indices`.

## Nominal data iterator

The nominal iterator is long enough to deserve its own page. It is implemented in:

- `examples/trajectorytracking/car/car_nominal_iterator.jl`

and documented in:

- [`Nominal Data Iterator`](NominalDataIterator.md)

That iterator:

- extracts the first 7 state coordinates from the augmented rollout data
- alternates `:uniform` and `:turn` batches
- varies the batch horizon from `1` to `20`
- samples horizons with weights proportional to `sqrt(horizon)`
- stops after a fixed `num_batches`, so one epoch has a fixed number of updates

With `batch_size = 16`, using `num_batches = 7500` gives roughly one broad pass over
the available nominal-training samples.

In the car example, we instantiate it as:

```julia
# `rollouts` is a Julia `Vector` returned by `load_car_rollouts(data_file)`.
# It is a container of rollout samples, not a Euclidean state/control vector.
# Each element is a named tuple with at least:
# - `state_trajectory`: the augmented rollout state history
# - `input_signal`: the applied 2D control history
# The iterator keeps only the first 7 state coordinates for the car model.
nominal_iter = NominalCarBatchIterator(
    train_rollouts;           # rollout-level training split
    max_horizon=20,           # largest reference-window length
    batch_size=16,            # number of samples per training batch
    num_batches=7500,         # one broad nominal-training epoch
    steering_threshold=0.09,  # minimum steering magnitude for `:turn` batches
    rng=MersenneTwister(seed),# reproducible iterator sampling
)
```

The main arguments are:

- `train_rollouts`: Julia `Vector` of stored rollout samples in the rollout-level training split
- `max_horizon`: upper bound on the sampled reference-window length
- `batch_size`: number of training samples per batch
- `num_batches`: number of batches yielded before the iterator resets at the next epoch
- `steering_threshold`: threshold used to define the steering-biased `:turn` pool
- `rng`: random-number generator used for horizon, trajectory, and start-index sampling

## Nominal checkpoint and training

We save only the nominal branch weights. The checkpoint filename includes the seed so
that runs with different seeds remain separated cleanly.

This step trains only the common nominal controller. The residual branch, if present in
the chosen wrapper, is not updated here. The optimization target is the supervised map

- `(x_0, y_ref) -> u_true`

so after this stage we have one trained nominal branch that can later be reused inside
all four retained tracking-network variants. The final object in this section is therefore the
nominal network itself, not the tracking wrapper.

For the full reproducible run, we keep the control loss unweighted:

- `control_loss_scale = Float32[1, 1]`

and use the same optimizer across nominal and residual stages:

- `training_opt = Flux.Adam(1f-3)`

```julia
using JLD2
using ResidualTracking.TrajectoryTracking.Training: train!

# `CACHE_DIR` is the cache folder defined in the reference script.
nominal_checkpoint = joinpath(CACHE_DIR, "CarNominalNetSeed$(seed).jld2")
control_loss_scale = Float32[1, 1]
training_opt = Flux.Adam(1f-3)
trained_nominal_net = nominalnet(nominal_training_model)

if isfile(nominal_checkpoint)
    @warn "Nominal checkpoint already exists; skipping nominal training and loading saved weights." nominal_checkpoint
    model_state = JLD2.load(nominal_checkpoint, "model_state")
    Flux.loadmodel!(trained_nominal_net, model_state)
else
    _, nominal_history = train!(
        nominal_training_model,
        nominal_iter;
        epochs=4,
        loss_scale=control_loss_scale,
        mode=:nominal,
        opt=training_opt,
    )

    model_state = Flux.state(trained_nominal_net)
    jldsave(nominal_checkpoint; model_state)
end
```

This tutorial does not implement intermediate checkpointing. If the checkpoint file is
already present, training is skipped and the saved nominal weights are loaded instead.
The nominal stage is run for `4` epochs with the current settings.

## Predictive residual data collection

Once `trained_nominal_net` is available, we reuse the same iterator type to collect
predictive residual data. No new iterator design is needed. The important change is
that residual-data collection uses `batch_size = 1`, so each nominal rollout can
truncate independently when it leaves the admissible state bounds.

The collection budget is:

- `batch_size = 1`
- `num_batches = 120000`

This stage is still worth caching because each sample requires a nominal closed-loop
rollout. Under the predictive architecture used here, we store the nominal future
output trajectory itself:

- `y_nom`

over the surviving nominal rollout horizon. The predictive auxiliary error is then
derived later as:

- `e_pred = y_ref - y_nom`

```julia
using ResidualTracking.TrajectoryTracking.Prediction: collectresidualdata

residual_collect_iter = NominalCarBatchIterator(
    train_rollouts;
    max_horizon=20,
    batch_size=1,
    num_batches=120000,
    steering_threshold=0.09,
    rng=MersenneTwister(seed),
)

# Large finite position bounds keep the rollout rectangle compatible with the
# ControlSystems bounds semantics, while the remaining coordinates use the car's
# admissible operating limits:
# x = [p_x, p_y, delta, v, psi, r, beta]
collection_bounds = Hyperrectangle(
    low=Float32[-1000, -1000, -1.0, 2.0, -1.0, -1.0, -0.2],
    high=Float32[1000, 1000, 1.0, 20.0, 1.0, 1.0, 0.2],
)

predictive_residual_data_file = joinpath(
    CACHE_DIR,
    "CarPredictiveResidualNominalDataSeed$(seed).jld2",
)

if isfile(predictive_residual_data_file)
    @warn "Predictive residual data file already exists; skipping collection and loading saved batches." predictive_residual_data_file
    predictive_residual_data = JLD2.load(predictive_residual_data_file, "residual_data")
else
    predictive_residual_data = @time collectresidualdata(
        residual_collect_iter,
        trained_nominal_net,
        sys,
        outputmap;
        bounds=collection_bounds,
    )

    jldsave(predictive_residual_data_file; residual_data=predictive_residual_data)
    @warn "Reloading predictive residual data from the saved file so downstream stages always use the cached artifact." predictive_residual_data_file
    predictive_residual_data = JLD2.load(predictive_residual_data_file, "residual_data")
end
```

The collected object is a Julia `Vector` of tuples of the form:

- `(x_0, y_ref, y_nom, u_true)`

Here `y_nom` is the nominal future output rollout over the surviving nominal horizon.
Since residual-data collection truncates only on state bounds, `y_nom` may be shorter
than `y_ref` when the nominal rollout leaves the admissible set early.

## Residual training iterator

The residual-training iterator is documented separately in:

- [`Residual Data Iterator`](ResidualDataIterator.md)

and implemented in:

- `examples/trajectorytracking/car/car_residual_iterator.jl`

Unlike the nominal iterator, the residual iterator does not need to alternate between
turn and uniform samples. That distribution is already baked into the collected
residual dataset. The batching challenge here is different:

- `y_ref` and `y_nom` can have different horizons
- both horizons can vary across collected samples

So the iterator groups samples by the pair:

- `(reference horizon, nominal horizon)`

and draws each batch from one such bucket. Samples are drawn with replacement inside
the bucket so the batch size stays fixed.

In the car example, we instantiate it as:

```julia
residual_train_iter = ResidualCarBatchIterator(
    predictive_residual_data;
    batch_size=16,
    num_batches=7500,
    rng=MersenneTwister(seed),
)
```

This gives a residual-training iterator whose batches have the form:

- `(x_0, y_ref, y_nom, u_true)`

with `batch_size = 16`, ready to pass into residual training later. With
`120000` collected residual samples, `num_batches = 7500` is roughly one broad pass
through that saved dataset.

## Residual training

We now reconstruct the four residual variants by pairing the common
`trained_nominal_net` with each residual branch. This ensures all four residual
experiments use the same trained nominal controller.

```julia
state_residual_model = TrackingNet(
    trained_nominal_net,
    residualnet(state_residual_net),
)

predictive_residual_model = TrackingNet(
    trained_nominal_net,
    residualnet(predictive_residual_net),
)

predictive_gain_model = TrackingNet(
    trained_nominal_net,
    residualnet(predictive_gain_net),
)
```

For `PredictiveGainResidualNet`, the context branch outputs a sample-dependent gain
matrix `K(c) \in \mathbb{R}^{2 \times 3}`, because the car control dimension is `2` and we choose an
error-feature dimension of `3`. The error branch itself is a bias-free linear
projection of the predictive error trajectory followed by temporal mean pooling.

Each residual branch gets its own seed-specific checkpoint:

- `CarStateResidualNetSeed$(seed).jld2`
- `CarPredictiveResidualNominalNetSeed$(seed).jld2`
- `CarPredictiveGainResidualNominalNetErrorDim3Seed$(seed).jld2`

If a residual checkpoint already exists, we warn and load it instead of retraining.
Otherwise, we train for four epochs in `mode = :residual`, again using
`control_loss_scale = Float32[1, 1]` and `Flux.Adam(1f-3)`, and save only the residual
branch weights. For `PredictiveGainResidualNet`, the tutorial adds a gain-matrix
penalty with `aux_reg_lambda = 1f-2`.

The same `residual_train_iter` can be reused for all three residual variants. For the state
residual network, the extra `y_nom` entry is ignored by `train!`. For the predictive
residual variants, `e_pred = y_ref - y_nom` is derived inside the training code.

```julia
state_residual_checkpoint = joinpath(CACHE_DIR, "CarStateResidualNetSeed$(seed).jld2")
predictive_residual_checkpoint = joinpath(
    CACHE_DIR,
    "CarPredictiveResidualNominalNetSeed$(seed).jld2",
)
predictive_gain_checkpoint = joinpath(
    CACHE_DIR,
    "CarPredictiveGainResidualNominalNetErrorDim3Seed$(seed).jld2",
)

state_residual_model, state_residual_history = load_or_train_residual!(
    state_residual_model,
    residual_train_iter,
    state_residual_checkpoint;
    epochs=4,
    loss_scale=control_loss_scale,
    opt=training_opt,
)

predictive_residual_model, predictive_residual_history = load_or_train_residual!(
    predictive_residual_model,
    residual_train_iter,
    predictive_residual_checkpoint;
    epochs=4,
    loss_scale=control_loss_scale,
    opt=training_opt,
)

predictive_gain_model, predictive_gain_history = load_or_train_residual!(
    predictive_gain_model,
    residual_train_iter,
    predictive_gain_checkpoint;
    epochs=4,
    loss_scale=control_loss_scale,
    opt=training_opt,
    aux_reg_lambda=1f-2,
)
```

This gives three residual-trained tracking networks that share one common trained
nominal branch. The same workflow extends directly to larger epoch counts later if
needed.

## Held-out evaluation and cached results

After training, we evaluate on a shuffled held-out subset taken from the rollout-level
test split. The reference script keeps the test split reproducible with the same seed
and evaluates the first `1000` indices from the shuffled test permutation:

- `n_eval = 1000`
- `evaluation_indices = select_evaluation_indices(test_indices, n_eval)`

For each held-out rollout, the script stores the common reference data once:

- `rollout_index`
- `x_0`
- `y_ref`

and then stores one `y_pred` trajectory for each model:

- `nominal`
- `state_residual`
- `predictive_residual`
- `predictive_gain`

The results file is cached in:

- `CarHeldoutTrackingResultsPredictiveGainRegularizedDim3Seed$(seed)N$(n_eval).jld2`

so later analysis and plotting do not require rerunning the closed-loop evaluation.
The saved artifact also includes:

- `train_indices`
- `test_indices`
- `evaluated_test_indices`
- total and per-model evaluation timings

```julia
tracking_results_path = joinpath(
    CACHE_DIR,
    "CarHeldoutTrackingResultsPredictiveGainRegularizedDim3Seed$(seed)N$(length(evaluation_indices)).jld2",
)

tracking_results = load_or_evaluate_tracking_results(
    seed,
    evaluation_models,
    rollouts,
    train_indices,
    test_indices,
    evaluation_indices,
    sys,
    outputmap,
    collection_bounds,
    tracking_results_path;
    truncation_penalty=1000.0,
)
```

The rollout metric is computed from the stored trajectories afterward. For each test
case and each model:

- if `size(y_pred, 2) < size(y_ref, 2)`, the rollout is marked truncated and gets the
  penalty `1000.0`
- otherwise, the error is the maximum over time of the Euclidean position-tracking
  error

```julia
using LinearAlgebra

function tracking_accuracy_metric(y_ref, y_pred; truncation_penalty=1000.0)
    if size(y_pred, 2) < size(y_ref, 2)
        return truncation_penalty
    end
    return maximum(norm(y_pred[:, k] - y_ref[:, k]) for k in 1:size(y_ref, 2))
end
```

The script then summarizes the cached held-out results with:

- median error over all `1000` evaluated test rollouts
- truncation count
- completion count
- total and per-model evaluation times

This keeps the experiment reproducible in three places at once:

- the rollout-level train/test split
- all training and residual-data iterators
- the stored held-out evaluation artifact used later for plotting and paper analysis
