"""
    NominalTrackingNet(state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
                       head_hidden=d_model, head_activation=Flux.gelu, rng=Random.GLOBAL_RNG, transformer_kwargs...)

Nominal trajectory-tracking network.

The network takes the initial state `x_0` and a future reference output trajectory
`y_ref`, encodes `y_ref` with a transformer backbone, mean-pools the encoded sequence,
concatenates the pooled embedding with `x_0`, and projects the result to a control
input.

Positional constructor arguments
- `state_dim::Integer`: state dimension.
- `output_dim::Integer`: output dimension of each trajectory token.
- `control_dim::Integer`: control input dimension.
- `d_model::Integer`: transformer embedding dimension and state embedding dimension.
- `n_heads::Integer`: number of attention heads in the transformer backbone.
- `t_depth::Integer`: number of transformer layers in the backbone.

Keyword constructor arguments
- `head_hidden::Integer`: hidden width of the final control head.
- `head_activation::Function`: activation function used in the control head.
- `rng::AbstractRNG`: RNG used to initialize the transformer backbone and dense layers.
- `transformer_kwargs...`: keyword arguments forwarded to the internal
  [`ResidualTracking.Transformers.TransformerNet`](@ref) constructor, including its positional-horizon keyword
  `max_len`.

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

net = NominalTrackingNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0))
typeof(net)
```

```@example
using Random, ResidualTracking, Flux
using ResidualTracking.TrajectoryTracking

net = NominalTrackingNet(4, 3, 2, 8, 2, 2;
    head_hidden=12, head_activation=Flux.relu, rng=MersenneTwister(0), num_pos_freq=4, max_len=32)
typeof(net)
```

Call signature
```julia
(net::NominalTrackingNet)(x_0, y_ref; pos=nothing)
```

Forward pass for the nominal trajectory-tracking network.

Forward pass: encode `y_ref` with the transformer backbone, mean-pool the sequence
embedding, fuse it with `x_0`, and project the fused representation to a control input.

Positional forward pass arguments
- `x_0::AbstractVector{<:Real}` or `x_0::AbstractMatrix{<:Real}`: initial state with
  shape `(state_dim,)` or `(state_dim, batch)`.
- `y_ref::AbstractArray{<:Real,3}`: future reference output trajectory with shape
  `(output_dim, horizon, batch)`.

Keyword forward pass arguments
- `pos::Union{Nothing, AbstractMatrix{<:Real}}`: optional positional feature matrix
  forwarded to the transformer backbone.

Output of forward pass
- `u::AbstractVector` or `u::AbstractMatrix`: control input with shape `(control_dim,)`
  for a single sample or `(control_dim, batch)` for batched input.

# Forward pass examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

Random.seed!(0)
x_0 = rand(Float32, 4)
y_ref = rand(Float32, 3, 5, 1)
net = NominalTrackingNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0))
u = net(x_0, y_ref)
size(u)
```

```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

Random.seed!(0)
x_0 = rand(Float32, 4, 2)
y_ref = rand(Float32, 3, 5, 2)
net = NominalTrackingNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0), num_pos_freq=4)
u = net(x_0, y_ref)
size(u)
```
"""
struct NominalTrackingNet{T,S,H1,H2}
    state_dim::Int
    output_dim::Int
    control_dim::Int
    transformer::T
    state_encoder::S
    head_hidden::H1
    head_out::H2
end

function NominalTrackingNet(
    state_dim::Integer,
    output_dim::Integer,
    control_dim::Integer,
    d_model::Integer,
    n_heads::Integer,
    t_depth::Integer;
    head_hidden::Integer=d_model,
    head_activation=Flux.gelu,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    transformer_kwargs...,
)
    tf_kwargs = _strip_rng(transformer_kwargs)
    transformer = TransformerNet(
        output_dim,
        d_model,
        d_model,
        n_heads,
        t_depth;
        rng=rng,
        tf_kwargs...,
    )
    state_encoder = _dense_with_rng(state_dim => d_model; rng=rng)
    hidden = _dense_with_rng(2d_model => head_hidden, head_activation; rng=rng)
    head_out = _dense_with_rng(head_hidden => control_dim; rng=rng)
    return NominalTrackingNet(
        Int(state_dim),
        Int(output_dim),
        Int(control_dim),
        transformer,
        state_encoder,
        hidden,
        head_out,
    )
end

function (net::NominalTrackingNet)(x_0::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
                                   y_ref::AbstractArray{<:Real,3}; pos=nothing)
    x_batch, squeeze_output = _state_batch(x_0)
    size(x_batch, 1) == net.state_dim ||
        throw(ArgumentError("x_0 must have $(net.state_dim) rows"))
    size(y_ref, 1) == net.output_dim ||
        throw(ArgumentError("y_ref must have $(net.output_dim) rows"))
    size(y_ref, 3) == size(x_batch, 2) ||
        throw(ArgumentError("x_0 and y_ref must have the same batch size"))

    h_state = net.state_encoder(x_batch)
    h_ref = _meanpool(net.transformer(y_ref; pos=pos))
    fused = vcat(h_state, h_ref)
    u = net.head_out(net.head_hidden(fused))
    return _restore_control(u, squeeze_output)
end
