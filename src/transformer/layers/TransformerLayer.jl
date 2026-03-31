

using Flux
using Random

"""
    TransformerLayer(d_model, n_heads; d_ff=4d_model, activation=Flux.gelu)

Pre-norm Transformer layer with self-attention and a feedforward block.

Positional constructor arguments
- `d_model::Integer`: feature dimension of each token (input and output).
- `n_heads::Integer`: number of attention heads.

Keyword constructor arguments
- `d_ff::Integer`: hidden size of the feedforward block (default: `4*d_model`).
- `activation::Function`: activation function used in the feedforward block (default: `Flux.gelu`).
- `rng::AbstractRNG`: RNG used to initialize weights (default: `Random.GLOBAL_RNG`).

# Examples
```@example
using Random, ResidualTracking, ResidualTracking.Transformers.Layers, Flux
Random.seed!(0)
layer = TransformerLayer(8, 2)
typeof(layer)
```

```@example
using Random, ResidualTracking, ResidualTracking.Transformers.Layers, Flux
Random.seed!(0)
layer = TransformerLayer(8, 2; d_ff=16, activation=Flux.relu)
typeof(layer)
```

Call signature
```julia
(layer::TransformerLayer)(x)
```

Forward pass: layer norm → self-attention → residual → layer norm → feedforward → residual.
See [Figure 1](#transformer-layer-forward-pass) in the docs page.

Positional forward pass arguments
- `layer::TransformerLayer`: layer instance to apply.
- `x::AbstractArray{<:Real,3}` (or array-like): input sequence with shape `(d_model, seq_len, batch)`.

Output of forward pass
- `y::AbstractArray{<:Real,3}` with the same shape as `x`.

# Forward pass examples
```@example
using Random, ResidualTracking, ResidualTracking.Transformers.Layers, Flux
Random.seed!(0)
x = rand(Float32, 8, 4, 2)
layer = TransformerLayer(8, 2)
y = layer(x)
size(y)
```

```@example
using Random, ResidualTracking, ResidualTracking.Transformers.Layers, Flux
Random.seed!(0)
x = rand(Float32, 8, 4, 2)
layer = TransformerLayer(8, 2; d_ff=16, activation=Flux.relu)
y = layer(x)
size(y)
```
"""
struct TransformerLayer
    mha::Flux.MultiHeadAttention
    ln1::Flux.LayerNorm
    ln2::Flux.LayerNorm
    ffn::Flux.Chain
end

function TransformerLayer(d_model::Integer, n_heads::Integer; d_ff::Integer=4*d_model,
                                 activation=Flux.gelu, rng=Random.GLOBAL_RNG)
    init = Flux.glorot_uniform(rng)
    mha = Flux.MultiHeadAttention(d_model; nheads=n_heads, dropout_prob=0.0, init=init)
    ln1 = Flux.LayerNorm(d_model)
    ln2 = Flux.LayerNorm(d_model)
    ffn = Flux.Chain(
        Flux.Dense(d_model => d_ff, activation; init=init),
        Flux.Dense(d_ff => d_model; init=init),
    )
    return TransformerLayer(mha, ln1, ln2, ffn)
end

function (layer::TransformerLayer)(x)
    x1 = layer.ln1(x)
    attn, _ = layer.mha(x1, x1, x1)
    y = x .+ attn
    y1 = layer.ln2(y)
    ff = layer.ffn(y1)
    return y .+ ff
end
