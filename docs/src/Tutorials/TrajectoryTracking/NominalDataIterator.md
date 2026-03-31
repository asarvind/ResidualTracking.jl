# Nominal Data Iterator

This page documents the iterator used to train the nominal network in the car
trajectory-tracking example.

The corresponding example implementation lives in:

- `examples/trajectorytracking/car/car_nominal_iterator.jl`

The stored rollout data contains additional environment state, such as traffic
information, but the car state itself is stored in the first seven coordinates. The
iterator therefore extracts the plant state from those first seven rows and builds
nominal-training samples from that part of the trajectory data.

For a rollout sample with state trajectory `X` and control sequence `U`, we use the
window

- `x_0 = X[1:7, k]`
- `y_ref = X[1:2, k:k+horizon-1]`
- `u_true = U[:, k]`

All samples in one batch share the same horizon, so they can be stacked without
padding.

To avoid overrepresenting nearly straight driving, the iterator alternates batch modes:

- odd-numbered batches are `:uniform`
- even-numbered batches are `:turn`

Uniform batches may use any valid start index. Turn batches may use only start indices
where `abs(U[1, k]) > steering_threshold`.

The batch horizon is also varied. For each batch, the iterator samples one feasible
horizon from `1:max_horizon` with probability proportional to `sqrt(horizon)`. This
keeps short contexts in the training distribution without letting them dominate.

```julia
using JLD2
using Random

# Load the stored rollout samples. Each element contains an augmented state trajectory
# and the corresponding applied 2D control sequence.
rollouts = JLD2.load(DATA_FILE, "data")

# For a fixed horizon, the start index k must leave enough future output samples for
# y_ref = X[1:2, k:k+horizon-1], while also keeping u_true = U[:, k] valid.
function max_nominal_start(sample, horizon)
    return min(size(sample.input_signal, 2), size(sample.state_trajectory, 2) - horizon + 1)
end

# The iterator stores the raw rollouts together with the start-index information cached
# for every horizon in 1:max_horizon.
struct NominalCarBatchIterator{D,R}
    rollouts::D
    uniform_max_start::Vector{Vector{Int}}
    turn_starts::Vector{Vector{Vector{Int}}}
    uniform_eligible::Vector{Vector{Int}}
    turn_eligible::Vector{Vector{Int}}
    uniform_horizons::Vector{Int}
    turn_horizons::Vector{Int}
    max_horizon::Int
    batch_size::Int
    num_batches::Int
    rng::R
end

# Precompute valid uniform starts and steering-biased starts for every trajectory and
# every horizon in 1:max_horizon.
function NominalCarBatchIterator(
    rollouts;
    max_horizon=20,
    batch_size,
    num_batches,
    steering_threshold=0.09,
    rng=MersenneTwister(1),
)
    n_rollouts = length(rollouts)
    uniform_max_start = [zeros(Int, n_rollouts) for _ in 1:max_horizon]
    turn_starts = [[Int[] for _ in 1:n_rollouts] for _ in 1:max_horizon]
    uniform_eligible = [Int[] for _ in 1:max_horizon]
    turn_eligible = [Int[] for _ in 1:max_horizon]
    uniform_horizons = Int[]
    turn_horizons = Int[]

    for horizon in 1:max_horizon
        total_uniform_windows = 0
        total_turn_windows = 0

        for (traj_idx, sample) in pairs(rollouts)
            kmax = max_nominal_start(sample, horizon)
            kmax < 1 && continue

            uniform_max_start[horizon][traj_idx] = kmax
            push!(uniform_eligible[horizon], traj_idx)
            total_uniform_windows += kmax

            starts = Int[]
            for k in 1:kmax
                abs(sample.input_signal[1, k]) > steering_threshold && push!(starts, k)
            end

            turn_starts[horizon][traj_idx] = starts
            if !isempty(starts)
                push!(turn_eligible[horizon], traj_idx)
                total_turn_windows += length(starts)
            end
        end

        total_uniform_windows >= batch_size && push!(uniform_horizons, horizon)
        total_turn_windows >= batch_size && push!(turn_horizons, horizon)
    end

    return NominalCarBatchIterator(
        rollouts,
        uniform_max_start,
        turn_starts,
        uniform_eligible,
        turn_eligible,
        uniform_horizons,
        turn_horizons,
        max_horizon,
        batch_size,
        num_batches,
        rng,
    )
end

# Sample one feasible horizon with probability proportional to sqrt(horizon).
function sample_horizon(horizons, rng)
    total_weight = sum(sqrt(Float64(h)) for h in horizons)
    target = rand(rng) * total_weight
    cumulative = 0.0

    for h in horizons
        cumulative += sqrt(Float64(h))
        target <= cumulative && return h
    end

    return horizons[end]
end

function Base.iterate(iter::NominalCarBatchIterator, batch_idx=1)
    # Stop after num_batches so that one epoch has a fixed number of updates.
    batch_idx > iter.num_batches && return nothing

    # Alternate between uniform and turn batches.
    mode = isodd(batch_idx) ? :uniform : :turn
    horizons = mode === :uniform ? iter.uniform_horizons : iter.turn_horizons
    horizon = sample_horizon(horizons, iter.rng)
    eligible = mode === :uniform ? iter.uniform_eligible[horizon] : iter.turn_eligible[horizon]

    # Materialize one training batch with the shapes expected by train! and gradients.
    x_batch = Matrix{Float32}(undef, 7, iter.batch_size)
    y_ref_batch = Array{Float32}(undef, 2, horizon, iter.batch_size)
    u_batch = Matrix{Float32}(undef, 2, iter.batch_size)

    for b in 1:iter.batch_size
        traj_idx = eligible[rand(iter.rng, 1:length(eligible))]
        sample = iter.rollouts[traj_idx]
        X = sample.state_trajectory[1:7, :]
        Y = X[1:2, :]
        U = sample.input_signal

        # Uniform batches can use any valid start. Turn batches can use only starts
        # whose steering reference is larger than the threshold.
        k = if mode === :uniform
            rand(iter.rng, 1:iter.uniform_max_start[horizon][traj_idx])
        else
            starts = iter.turn_starts[horizon][traj_idx]
            starts[rand(iter.rng, 1:length(starts))]
        end

        # x_0 is the current 7D car state, y_ref is the future 2D position window, and
        # u_true is the control to be learned at that same start index.
        x_batch[:, b] = Float32.(X[:, k])
        y_ref_batch[:, :, b] = Float32.(Y[:, k:(k + horizon - 1)])
        u_batch[:, b] = Float32.(U[:, k])
    end

    return (x_batch, y_ref_batch, u_batch), batch_idx + 1
end

# Example iterator configuration used for the nominal-training stage.
seed = 1

nominal_iter = NominalCarBatchIterator(
    rollouts;
    max_horizon=20,
    batch_size=16,
    num_batches=7500,
    steering_threshold=0.09,
    rng=MersenneTwister(seed),
)
```
