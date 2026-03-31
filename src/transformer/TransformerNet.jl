using Flux
using Random
using .Layers

"""
    TransformerNet(d_in, d_model, d_out, n_heads, n_layers;
                d_ff=4d_model, num_pos_freq=8, max_len=100, activation=Flux.gelu)

TransformerNet stack with input/output projections and a pre-norm transformer core.

Positional constructor arguments
- `d_in::Integer`: input feature dimension per token.
- `d_model::Integer`: internal model dimension per token.
- `d_out::Integer`: output feature dimension per token.
- `n_heads::Integer`: number of attention heads per layer.
- `n_layers::Integer`: number of transformer layers.

Keyword constructor arguments
- `d_ff::Integer`: hidden size of each layer's feedforward block (default: `4*d_model`).
- `num_pos_freq::Integer`: number of sinusoidal frequencies used for each positional feature family (default: `8`).
- `max_len::Integer`: reference horizon used for the absolute positional feature family (default: `100`).
- `activation::Function`: activation function for each layer's feedforward block (default: `Flux.gelu`).
- `rng::AbstractRNG`: RNG used to initialize weights (default: `Random.GLOBAL_RNG`).

# Examples
```@example
using Random, ResidualTracking, ResidualTracking.Transformers, Flux
Random.seed!(0)
model = TransformerNet(5, 16, 3, 2, 2)
typeof(model)
```

```@example
using Random, ResidualTracking, ResidualTracking.Transformers, Flux
Random.seed!(0)
model = TransformerNet(5, 16, 3, 2, 2; d_ff=32, num_pos_freq=4, max_len=32, activation=Flux.relu)
typeof(model)
```

Call signature
```julia
(model::TransformerNet)(x; pos=nothing)
```

Forward pass: append positional features → input projection → pre-norm transformer stack → output projection.
See [Figure 1](#transformer-net-forward-pass) in the docs page.

Positional forward pass arguments
- `model::TransformerNet`: model instance to apply.
- `x::AbstractArray{<:Real,3}` (or array-like): input sequence with shape `(d_in, seq_len, batch)`.

Keyword forward pass arguments
- `pos::AbstractArray{<:Real,2}` (or array-like): positional features with shape
  `(4*num_pos_freq, seq_len)`. If `nothing`, the model appends both relative
  and absolute sinusoidal features, each with `2*num_pos_freq` channels. The
  absolute feature family is scaled by `max_len`.

Output of forward pass
- `y::AbstractArray{<:Real,3}` with shape `(d_out, seq_len, batch)`.

# Forward pass examples
```@example
using Random, ResidualTracking, ResidualTracking.Transformers, Flux
Random.seed!(0)
x = rand(Float32, 5, 6, 2)
model = TransformerNet(5, 16, 3, 2, 2)
y = model(x)
size(y)
```

```@example
using Random, ResidualTracking, ResidualTracking.Transformers, Flux
Random.seed!(0)
x = rand(Float32, 5, 6, 2)
pos = rand(Float32, 8, 6)
model = TransformerNet(5, 16, 3, 2, 2; num_pos_freq=2, max_len=32)
y = model(x; pos=pos)
size(y)
```
"""
struct TransformerNet
    input_proj::Flux.Dense
    layers::Vector{TransformerLayer}
    output_proj::Flux.Dense
    num_pos_freq::Int
    max_len::Int
end

function _sinusoidal_positions(t, num_pos_freq::Integer)
    tvec = Float32.(collect(t))
    seq_len = length(tvec)
    blocks = [
        begin
            freq = Float32(k)
            angle = 2f0 * Float32(pi) * freq .* tvec
            vcat(reshape(sin.(angle), 1, seq_len), reshape(cos.(angle), 1, seq_len))
        end
        for k in 1:num_pos_freq
    ]
    return isempty(blocks) ? zeros(Float32, 0, seq_len) : reduce(vcat, blocks)
end

function _relative_sinusoidal_positions(seq_len::Integer, num_pos_freq::Integer)
    denom = max(seq_len - 1, 1)
    t = Float32.((0:(seq_len - 1)) ./ denom)
    return _sinusoidal_positions(t, num_pos_freq)
end

function _absolute_sinusoidal_positions(seq_len::Integer, num_pos_freq::Integer, max_len::Integer)
    scale = Float32(max_len)
    t = Float32.((0:(seq_len - 1)) ./ scale)
    return _sinusoidal_positions(t, num_pos_freq)
end

function TransformerNet(d_in::Integer, d_model::Integer, d_out::Integer,
                     n_heads::Integer, n_layers::Integer;
                     d_ff::Integer=4*d_model, num_pos_freq::Integer=8,
                     max_len::Integer=100,
                     activation=Flux.gelu, rng=Random.GLOBAL_RNG)
    num_pos_freq >= 0 || throw(ArgumentError("num_pos_freq must be >= 0"))
    max_len >= 1 || throw(ArgumentError("max_len must be >= 1"))
    pos_dim = 4 * num_pos_freq
    init = Flux.glorot_uniform(rng)
    input_proj = Flux.Dense(d_in + pos_dim => d_model; init=init)
    layers = [Layers.TransformerLayer(d_model, n_heads; d_ff=d_ff, activation=activation, rng=rng)
              for _ in 1:n_layers]
    output_proj = Flux.Dense(d_model => d_out; init=init)
    return TransformerNet(input_proj, layers, output_proj, Int(num_pos_freq), Int(max_len))
end

function (model::TransformerNet)(x; pos=nothing)
    d_in, seq_len, batch = size(x)
    default_pos = if pos === nothing
        relative = _relative_sinusoidal_positions(seq_len, model.num_pos_freq)
        absolute = _absolute_sinusoidal_positions(seq_len, model.num_pos_freq, model.max_len)
        vcat(relative, absolute)
    else
        pos
    end
    expected_pos_dim = 4 * model.num_pos_freq
    pos_mat = default_pos
    if ndims(pos_mat) != 2 || size(pos_mat, 1) != expected_pos_dim || size(pos_mat, 2) != seq_len
        throw(ArgumentError("pos must be a matrix of size ($(expected_pos_dim), seq_len)"))
    end
    pos_batched = reshape(pos_mat, size(pos_mat, 1), seq_len, 1)
    pos_batched = repeat(pos_batched, 1, 1, batch)
    xcat = vcat(x, pos_batched)
    y = model.input_proj(xcat)
    for layer in model.layers
        y = layer(y)
    end
    return model.output_proj(y)
end
