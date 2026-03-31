using JLD2
using Random

# Load the stored robot-arm rollouts used in the tutorial. Each sample is a named tuple
# containing the raw 14D `state_trajectory` and the applied 3D `input_signal`.
function load_robotarm_rollouts(path::AbstractString)
    return JLD2.load(path, "trajectories")
end

# Strip away the moving-box coordinates from the raw ICML dataset and keep only the
# 6D arm state `[q1, q2, q3, qd1, qd2, qd3]`.
strip_arm_state(X::AbstractMatrix{<:Real}) = Float32.(X[1:6, :])

# Convert one stripped arm-state rollout into the 2D end-effector reference trajectory
# used for trajectory tracking.
function rollout_output_trajectory(X_arm::AbstractMatrix{<:Real})
    return reduce(hcat, (Float32.(RobotArm3DOF.outputmap(Vector(X_arm[:, k]))) for k in axes(X_arm, 2)))
end

# Shuffle rollout indices reproducibly with the experiment seed, then take a rollout-
# level train/test split to avoid leakage between sampled windows from the same rollout.
function split_rollout_indices(n_rollouts::Integer, seed::Integer; train_fraction::Real=0.8)
    0 < train_fraction < 1 || throw(ArgumentError("train_fraction must lie strictly between 0 and 1"))
    perm = randperm(MersenneTwister(seed), n_rollouts)
    n_train = floor(Int, train_fraction * n_rollouts)
    0 < n_train < n_rollouts || throw(ArgumentError("train_fraction produced an empty train or test split"))
    return perm[1:n_train], perm[n_train+1:end]
end

# Largest valid start index for the nominal tuple
# `(x_0, y_ref, u_true) = (X[:, k], Y[:, k:k+horizon-1], U[:, k])`.
function max_nominal_start(sample, horizon::Integer)
    horizon > 0 || throw(ArgumentError("horizon must be positive"))
    return min(size(sample.input_signal, 2), size(sample.state_trajectory, 2) - horizon + 1)
end

struct NominalRobotArmBatchIterator{D,S,Y,R}
    rollouts::D
    arm_states::S
    outputs::Y
    max_start::Vector{Vector{Int}}
    eligible::Vector{Vector{Int}}
    horizons::Vector{Int}
    max_horizon::Int
    batch_size::Int
    num_batches::Int
    rng::R
end

# Precompute stripped states, end-effector outputs, and the valid start indices needed
# to sample nominal robot-arm training tuples efficiently.
function NominalRobotArmBatchIterator(
    rollouts;
    max_horizon::Integer=20,
    batch_size::Integer,
    num_batches::Integer,
    rng::AbstractRNG=MersenneTwister(1),
)
    max_horizon > 0 || throw(ArgumentError("max_horizon must be positive"))
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    num_batches > 0 || throw(ArgumentError("num_batches must be positive"))

    n_rollouts = length(rollouts)
    arm_states = Vector{Matrix{Float32}}(undef, n_rollouts)
    outputs = Vector{Matrix{Float32}}(undef, n_rollouts)
    max_start = [zeros(Int, n_rollouts) for _ in 1:max_horizon]
    eligible = [Int[] for _ in 1:max_horizon]
    horizons = Int[]

    for (traj_idx, sample) in pairs(rollouts)
        X_arm = strip_arm_state(sample.state_trajectory)
        Y = rollout_output_trajectory(X_arm)
        arm_states[traj_idx] = X_arm
        outputs[traj_idx] = Y
    end

    for horizon in 1:max_horizon
        total_windows = 0
        for (traj_idx, sample) in pairs(rollouts)
            kmax = max_nominal_start(sample, horizon)
            kmax < 1 && continue
            max_start[horizon][traj_idx] = kmax
            push!(eligible[horizon], traj_idx)
            total_windows += kmax
        end
        total_windows >= batch_size && push!(horizons, horizon)
    end

    isempty(horizons) && throw(ArgumentError("no feasible nominal horizons found"))

    return NominalRobotArmBatchIterator(
        rollouts,
        arm_states,
        outputs,
        max_start,
        eligible,
        horizons,
        Int(max_horizon),
        Int(batch_size),
        Int(num_batches),
        rng,
    )
end

Base.length(iter::NominalRobotArmBatchIterator) = iter.num_batches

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

function _sample_nominal_batch(iter::NominalRobotArmBatchIterator)
    horizon = _sample_horizon(iter.horizons, iter.rng)
    eligible = iter.eligible[horizon]

    x_batch = Matrix{Float32}(undef, 6, iter.batch_size)
    y_ref_batch = Array{Float32}(undef, 2, horizon, iter.batch_size)
    u_batch = Matrix{Float32}(undef, 3, iter.batch_size)

    for b in 1:iter.batch_size
        traj_idx = eligible[rand(iter.rng, 1:length(eligible))]
        sample = iter.rollouts[traj_idx]
        X = iter.arm_states[traj_idx]
        Y = iter.outputs[traj_idx]
        U = sample.input_signal
        k = rand(iter.rng, 1:iter.max_start[horizon][traj_idx])

        x_batch[:, b] = X[:, k]
        y_ref_batch[:, :, b] = Y[:, k:(k + horizon - 1)]
        u_batch[:, b] = Float32.(U[:, k])
    end

    return x_batch, y_ref_batch, u_batch
end

function Base.iterate(iter::NominalRobotArmBatchIterator, batch_idx::Int=1)
    batch_idx > iter.num_batches && return nothing
    return _sample_nominal_batch(iter), batch_idx + 1
end
