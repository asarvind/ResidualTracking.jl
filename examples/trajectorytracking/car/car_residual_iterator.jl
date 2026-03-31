using Random

# Normalize one collected residual sample to the singleton shapes used by the iterator.
# The collected residual-data file stores samples with batch size 1, so this helper
# removes that singleton batch dimension before rebatching.
function _singleton_residual_sample(sample)
    length(sample) == 4 ||
        throw(ArgumentError("each residual-data item must contain (x_0, y_ref, y_nom, u_true)"))

    x_0, y_ref, y_nom, u_true = sample

    x_single = if ndims(x_0) == 1
        x_0
    elseif ndims(x_0) == 2 && size(x_0, 2) == 1
        vec(x_0[:, 1])
    else
        throw(ArgumentError("x_0 must be a singleton sample, not a batched matrix"))
    end

    y_ref_single = if ndims(y_ref) == 2
        y_ref
    elseif ndims(y_ref) == 3 && size(y_ref, 3) == 1
        y_ref[:, :, 1]
    else
        throw(ArgumentError("y_ref must be a singleton trajectory sample"))
    end

    y_nom_single = if ndims(y_nom) == 2
        y_nom
    elseif ndims(y_nom) == 3 && size(y_nom, 3) == 1
        y_nom[:, :, 1]
    else
        throw(ArgumentError("y_nom must be a singleton trajectory sample"))
    end

    u_true_single = if ndims(u_true) == 1
        u_true
    elseif ndims(u_true) == 2 && size(u_true, 2) == 1
        vec(u_true[:, 1])
    else
        throw(ArgumentError("u_true must be a singleton control sample"))
    end

    return x_single, y_ref_single, y_nom_single, u_true_single
end

struct ResidualCarBatchIterator{D,R}
    residual_data::D
    bucket_keys::Vector{Tuple{Int, Int}}
    bucket_indices::Vector{Vector{Int}}
    bucket_weights::Vector{Float64}
    batch_size::Int
    num_batches::Int
    rng::R
end

# Group residual samples by `(reference horizon, nominal horizon)` so both
# trajectories can be stacked without padding inside one batch. Buckets are sampled in
# proportion to their size, and samples inside each bucket are drawn with replacement.
function ResidualCarBatchIterator(
    residual_data;
    batch_size::Integer,
    num_batches::Integer,
    rng::AbstractRNG=MersenneTwister(1),
)
    batch_size > 0 || throw(ArgumentError("batch_size must be positive"))
    num_batches > 0 || throw(ArgumentError("num_batches must be positive"))
    isempty(residual_data) && throw(ArgumentError("residual_data must be nonempty"))

    buckets = Dict{Tuple{Int, Int}, Vector{Int}}()
    for (idx, sample) in pairs(residual_data)
        _, y_ref, y_nom, _ = _singleton_residual_sample(sample)
        key = (size(y_ref, 2), size(y_nom, 2))
        push!(get!(buckets, key, Int[]), idx)
    end

    bucket_keys = sort!(collect(keys(buckets)))
    bucket_indices = [buckets[key] for key in bucket_keys]
    bucket_weights = Float64[length(indices) for indices in bucket_indices]

    return ResidualCarBatchIterator(
        residual_data,
        bucket_keys,
        bucket_indices,
        bucket_weights,
        Int(batch_size),
        Int(num_batches),
        rng,
    )
end

Base.length(iter::ResidualCarBatchIterator) = iter.num_batches

function _sample_bucket_index(iter::ResidualCarBatchIterator)
    total_weight = sum(iter.bucket_weights)
    target = rand(iter.rng) * total_weight
    cumulative = 0.0

    for (bucket_idx, weight) in pairs(iter.bucket_weights)
        cumulative += weight
        target <= cumulative && return bucket_idx
    end

    return length(iter.bucket_weights)
end

# Draw one residual-training batch from a single horizon bucket. Sampling with
# replacement keeps the batch size fixed even for smaller buckets.
function _sample_residual_batch(iter::ResidualCarBatchIterator)
    bucket_idx = _sample_bucket_index(iter)
    ref_horizon, nom_horizon = iter.bucket_keys[bucket_idx]
    sample_indices = iter.bucket_indices[bucket_idx]

    x_0_first, y_ref_first, y_nom_first, u_true_first = _singleton_residual_sample(
        iter.residual_data[first(sample_indices)],
    )
    state_dim = length(x_0_first)
    output_dim = size(y_ref_first, 1)
    control_dim = length(u_true_first)
    T = Float32

    x_batch = Matrix{T}(undef, state_dim, iter.batch_size)
    y_ref_batch = Array{T}(undef, output_dim, ref_horizon, iter.batch_size)
    y_nom_batch = Array{T}(undef, output_dim, nom_horizon, iter.batch_size)
    u_batch = Matrix{T}(undef, control_dim, iter.batch_size)

    for b in 1:iter.batch_size
        sample_idx = sample_indices[rand(iter.rng, 1:length(sample_indices))]
        x_0, y_ref, y_nom, u_true = _singleton_residual_sample(iter.residual_data[sample_idx])

        size(y_ref, 2) == ref_horizon ||
            throw(ArgumentError("inconsistent reference horizon inside residual bucket"))
        size(y_nom, 2) == nom_horizon ||
            throw(ArgumentError("inconsistent nominal horizon inside residual bucket"))

        x_batch[:, b] = T.(x_0)
        y_ref_batch[:, :, b] = T.(y_ref)
        y_nom_batch[:, :, b] = T.(y_nom)
        u_batch[:, b] = T.(u_true)
    end

    return x_batch, y_ref_batch, y_nom_batch, u_batch
end

function Base.iterate(iter::ResidualCarBatchIterator, batch_idx::Int=1)
    batch_idx > iter.num_batches && return nothing
    return _sample_residual_batch(iter), batch_idx + 1
end
