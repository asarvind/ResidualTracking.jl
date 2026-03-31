using JLD2
using Random

# Load the stored car rollouts used in the tutorial. Each sample is a named tuple that
# contains the augmented state trajectory and the applied 2D input signal.
function load_car_rollouts(path::AbstractString)
    return JLD2.load(path, "data")
end

# Return the largest valid nominal-training start index for a fixed reference horizon.
# The slice uses x_0 = X[:, k], y_ref = Y[:, k:k+horizon-1], and u_true = U[:, k].
function max_nominal_start(sample, horizon::Integer)
    horizon > 0 || throw(ArgumentError("horizon must be positive"))
    return min(size(sample.input_signal, 2), size(sample.state_trajectory, 2) - horizon + 1)
end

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

# Precompute the valid start information needed by the nominal iterator for every
# horizon in 1:max_horizon. Uniform batches use any valid start, while turn batches use
# only starts whose steering input magnitude exceeds the threshold.
function NominalCarBatchIterator(
    rollouts;
    max_horizon::Integer=20,
    batch_size::Integer,
    num_batches::Integer,
    steering_threshold::Real=0.1,
    rng::AbstractRNG=MersenneTwister(1),
)
    max_horizon > 0 || throw(ArgumentError("max_horizon must be positive"))
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    num_batches > 0 || throw(ArgumentError("num_batches must be positive"))
    steering_threshold >= 0 || throw(ArgumentError("steering_threshold must be nonnegative"))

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

    isempty(uniform_horizons) && throw(ArgumentError("no feasible uniform horizons found"))
    isempty(turn_horizons) && throw(ArgumentError("no feasible turn horizons found; lower steering_threshold or batch_size"))

    return NominalCarBatchIterator(
        rollouts,
        uniform_max_start,
        turn_starts,
        uniform_eligible,
        turn_eligible,
        uniform_horizons,
        turn_horizons,
        Int(max_horizon),
        Int(batch_size),
        Int(num_batches),
        rng,
    )
end

Base.length(iter::NominalCarBatchIterator) = iter.num_batches

# Sample one feasible horizon with probability proportional to sqrt(horizon). This
# keeps short contexts in the training distribution without overemphasizing them.
function _sample_horizon(horizons::Vector{Int}, rng::AbstractRNG)
    total_weight = sum(sqrt(Float64(h)) for h in horizons)
    target = rand(rng) * total_weight
    cumulative = 0.0

    for h in horizons
        cumulative += sqrt(Float64(h))
        target <= cumulative && return h
    end

    return horizons[end]
end

_batch_mode(batch_idx::Integer) = isodd(batch_idx) ? :uniform : :turn

# Draw a single training batch. The batch mode alternates between uniform and turn
# batches, and each batch samples one horizon that is feasible for that mode.
function _sample_nominal_batch(iter::NominalCarBatchIterator, batch_idx::Integer)
    mode = _batch_mode(batch_idx)
    horizons = mode === :uniform ? iter.uniform_horizons : iter.turn_horizons
    horizon = _sample_horizon(horizons, iter.rng)
    eligible = mode === :uniform ? iter.uniform_eligible[horizon] : iter.turn_eligible[horizon]

    x_batch = Matrix{Float32}(undef, 7, iter.batch_size)
    y_ref_batch = Array{Float32}(undef, 2, horizon, iter.batch_size)
    u_batch = Matrix{Float32}(undef, 2, iter.batch_size)

    for b in 1:iter.batch_size
        traj_idx = eligible[rand(iter.rng, 1:length(eligible))]
        sample = iter.rollouts[traj_idx]
        X = sample.state_trajectory[1:7, :]
        Y = X[1:2, :]
        U = sample.input_signal

        # Uniform batches choose any valid start for the sampled trajectory and horizon.
        # Turn batches choose only starts whose steering reference is sufficiently large.
        k = if mode === :uniform
            rand(iter.rng, 1:iter.uniform_max_start[horizon][traj_idx])
        else
            starts = iter.turn_starts[horizon][traj_idx]
            starts[rand(iter.rng, 1:length(starts))]
        end

        # Materialize the training tuple expected by train! and gradients:
        # x_0 = current 7D state, y_ref = future 2D position window, u_true = current input.
        x_batch[:, b] = Float32.(X[:, k])
        y_ref_batch[:, :, b] = Float32.(Y[:, k:(k + horizon - 1)])
        u_batch[:, b] = Float32.(U[:, k])
    end

    return x_batch, y_ref_batch, u_batch
end

function Base.iterate(iter::NominalCarBatchIterator, batch_idx::Int=1)
    batch_idx > iter.num_batches && return nothing
    return _sample_nominal_batch(iter, batch_idx), batch_idx + 1
end
