# Residual Data Iterator

This page documents the iterator used to train the predictive residual branch in the
car trajectory-tracking example.

The corresponding example implementation lives in:

- `examples/trajectorytracking/car/car_residual_iterator.jl`

The collected residual dataset is a Julia `Vector` of singleton samples of the form:

- `(x_0, y_ref, y_nom, u_true)`

where:

- `x_0` is the current 7D car state
- `y_ref` is the sampled 2D reference window
- `y_nom` is the nominal future output rollout over the surviving nominal horizon
- `u_true` is the ground-truth control at that state

Unlike the nominal iterator, the residual dataset already contains the turn/uniform
sampling policy inherited from the collection stage. The residual-training iterator
therefore focuses only on one batching problem:

- `y_ref` and `y_nom` have variable horizons across samples

To avoid padding, the iterator groups samples by the pair:

- `(size(y_ref, 2), size(y_nom, 2))`

That is, one bucket is defined by a common reference horizon and a common predictive-
error horizon. Each training batch is drawn from a single bucket.

Buckets are sampled in proportion to the number of stored samples they contain. Inside
each bucket, samples are drawn with replacement so the batch size stays fixed even when
some horizon combinations are relatively rare.

```julia
using Random

# Remove the singleton batch dimension introduced during residual-data collection.
function _singleton_residual_sample(sample)
    x_0, y_ref, y_nom, u_true = sample

    x_single = ndims(x_0) == 2 ? vec(x_0[:, 1]) : x_0
    y_ref_single = ndims(y_ref) == 3 ? y_ref[:, :, 1] : y_ref
    y_nom_single = ndims(y_nom) == 3 ? y_nom[:, :, 1] : y_nom
    u_true_single = ndims(u_true) == 2 ? vec(u_true[:, 1]) : u_true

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

# Build one bucket for every observed `(reference horizon, nominal horizon)` pair.
function ResidualCarBatchIterator(residual_data; batch_size, num_batches, rng=MersenneTwister(1))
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
        batch_size,
        num_batches,
        rng,
    )
end

# Sample one bucket proportionally to its size so the empirical horizon distribution is
# preserved approximately during training.
function _sample_bucket_index(iter)
    total_weight = sum(iter.bucket_weights)
    target = rand(iter.rng) * total_weight
    cumulative = 0.0

    for (bucket_idx, weight) in pairs(iter.bucket_weights)
        cumulative += weight
        target <= cumulative && return bucket_idx
    end

    return length(iter.bucket_weights)
end

function Base.iterate(iter::ResidualCarBatchIterator, batch_idx=1)
    batch_idx > iter.num_batches && return nothing

    bucket_idx = _sample_bucket_index(iter)
    ref_horizon, nom_horizon = iter.bucket_keys[bucket_idx]
    sample_indices = iter.bucket_indices[bucket_idx]

    x_batch = Matrix{Float32}(undef, 7, iter.batch_size)
    y_ref_batch = Array{Float32}(undef, 2, ref_horizon, iter.batch_size)
    y_nom_batch = Array{Float32}(undef, 2, nom_horizon, iter.batch_size)
    u_batch = Matrix{Float32}(undef, 2, iter.batch_size)

    for b in 1:iter.batch_size
        sample_idx = sample_indices[rand(iter.rng, 1:length(sample_indices))]
        x_0, y_ref, y_nom, u_true = _singleton_residual_sample(iter.residual_data[sample_idx])

        x_batch[:, b] = Float32.(x_0)
        y_ref_batch[:, :, b] = Float32.(y_ref)
        y_nom_batch[:, :, b] = Float32.(y_nom)
        u_batch[:, b] = Float32.(u_true)
    end

    return (x_batch, y_ref_batch, y_nom_batch, u_batch), batch_idx + 1
end
```

For the current car experiment, a natural first residual-training configuration is:

```julia
residual_train_iter = ResidualCarBatchIterator(
    predictive_residual_data;
    batch_size=16,
    num_batches=7500,
    rng=MersenneTwister(seed),
)
```

This uses:

- `batch_size = 16` residual samples per update
- `num_batches = 7500`, which is roughly a broad pass over `120000` collected residual
  samples
- `rng = MersenneTwister(seed)` to keep bucket and within-bucket sampling reproducible

Inside the predictive residual training code, the auxiliary error trajectory is then
derived on demand as:

- `e_pred = y_ref - y_nom`
