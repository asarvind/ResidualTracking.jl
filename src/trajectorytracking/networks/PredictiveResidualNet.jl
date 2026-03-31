"""
    PredictiveResidualNet(state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
                          head_hidden=d_model, head_activation=Flux.gelu, rng=Random.GLOBAL_RNG, transformer_kwargs...)

Predictive residual trajectory-tracking network.

The network takes the initial state `x_0`, a future reference output trajectory `y_ref`,
and the nominal future rollout `y_nom` from the current state. It derives the
predictive error trajectory `e_pred = y_ref - y_nom` over the surviving nominal
horizon, encodes `y_ref`, `y_nom`, and `e_pred` with separate transformer backbones,
mean-pools the encoded sequences, concatenates the result with `x_0`, and projects the
fused representation to a residual control input.

Interpretation
- This is the predictive residual formulation.
- The residual correction depends on both the nominal future rollout and the nominal
  future tracking error, where the error is the predictive auxiliary signal used by the
  architecture.

Positional constructor arguments
- `state_dim::Integer`: state dimension.
- `output_dim::Integer`: output dimension of each trajectory token.
- `control_dim::Integer`: control input dimension.
- `d_model::Integer`: transformer embedding dimension and state embedding dimension.
- `n_heads::Integer`: number of attention heads in each transformer backbone.
- `t_depth::Integer`: number of transformer layers in each transformer backbone.

Keyword constructor arguments
- `head_hidden::Integer`: hidden width of the final residual control head.
- `head_activation::Function`: activation function used in the residual control head.
- `rng::AbstractRNG`: RNG used to initialize the transformer backbone and dense layers.
- `transformer_kwargs...`: keyword arguments forwarded to each internal
  [`ResidualTracking.Transformers.TransformerNet`](@ref) constructor, including its positional-horizon keyword
  `max_len`.

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

net = PredictiveResidualNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0))
typeof(net)
```

```@example
using Random, ResidualTracking, Flux
using ResidualTracking.TrajectoryTracking

net = PredictiveResidualNet(4, 3, 2, 8, 2, 2;
    head_hidden=12, head_activation=Flux.relu, rng=MersenneTwister(0), num_pos_freq=4, max_len=32)
typeof(net)
```

Call signature
```julia
(net::PredictiveResidualNet)(x_0, y_ref, y_nom; ref_pos=nothing, pred_pos=nothing)
```

Forward pass for the predictive residual trajectory-tracking network.

Forward pass: derive `e_pred = y_ref - y_nom` over the surviving nominal horizon,
encode `y_ref`, `y_nom`, and `e_pred` separately, mean-pool the three sequence
embeddings, fuse them with `x_0`, and project the fused representation to a residual
control input.

Positional forward pass arguments
- `x_0::AbstractVector{<:Real}` or `x_0::AbstractMatrix{<:Real}`: initial state with
  shape `(state_dim,)` or `(state_dim, batch)`.
- `y_ref::AbstractArray{<:Real,3}`: future reference output trajectory with shape
  `(output_dim, horizon_ref, batch)`.
- `y_nom::AbstractArray{<:Real,3}`: nominal future output rollout with shape
  `(output_dim, horizon_nom, batch)`.

Keyword forward pass arguments
- `ref_pos::Union{Nothing, AbstractMatrix{<:Real}}`: optional positional features for
  the reference transformer.
- `pred_pos::Union{Nothing, AbstractMatrix{<:Real}}`: optional positional features for
  the nominal-rollout and predictive-error transformers.

Output of forward pass
- `u_res::AbstractVector` or `u_res::AbstractMatrix`: residual control input with shape
  `(control_dim,)` for a single sample or `(control_dim, batch)` for batched input.
"""
struct PredictiveResidualNet{TR,TN,TA,S,H1,H2} <: AbstractResidualNet
    state_dim::Int
    output_dim::Int
    control_dim::Int
    ref_transformer::TR
    nom_transformer::TN
    aux_transformer::TA
    state_encoder::S
    head_hidden::H1
    head_out::H2
end

function PredictiveResidualNet(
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
    ref_transformer = TransformerNet(output_dim, d_model, d_model, n_heads, t_depth; rng=rng, tf_kwargs...)
    nom_transformer = TransformerNet(output_dim, d_model, d_model, n_heads, t_depth; rng=rng, tf_kwargs...)
    aux_transformer = TransformerNet(output_dim, d_model, d_model, n_heads, t_depth; rng=rng, tf_kwargs...)
    state_encoder = _dense_with_rng(state_dim => d_model; rng=rng)
    hidden = _dense_with_rng(4d_model => head_hidden, head_activation; rng=rng)
    head_out = _dense_with_rng(head_hidden => control_dim; rng=rng)
    return PredictiveResidualNet(Int(state_dim), Int(output_dim), Int(control_dim),
        ref_transformer, nom_transformer, aux_transformer, state_encoder, hidden, head_out)
end

function (net::PredictiveResidualNet)(
    x_0::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
    y_ref::AbstractArray{<:Real,3},
    y_nom::AbstractArray{<:Real,3};
    ref_pos=nothing,
    pred_pos=nothing,
)
    x_batch, squeeze_output = _state_batch(x_0)
    size(x_batch, 1) == net.state_dim || throw(ArgumentError("x_0 must have $(net.state_dim) rows"))
    size(y_ref, 1) == net.output_dim || throw(ArgumentError("y_ref must have $(net.output_dim) rows"))
    size(y_nom, 1) == net.output_dim || throw(ArgumentError("y_nom must have $(net.output_dim) rows"))
    size(y_ref, 2) >= size(y_nom, 2) || throw(ArgumentError("y_ref must be at least as long as y_nom"))
    size(y_ref, 3) == size(y_nom, 3) == size(x_batch, 2) ||
        throw(ArgumentError("x_0, y_ref, and y_nom must have the same batch size"))

    e_pred = _predictive_error_trajectory(y_ref, y_nom)
    h_state = net.state_encoder(x_batch)
    h_ref = _meanpool(net.ref_transformer(y_ref; pos=ref_pos))
    h_nom = _meanpool(net.nom_transformer(y_nom; pos=pred_pos))
    h_aux = _meanpool(net.aux_transformer(e_pred; pos=pred_pos))
    fused = vcat(h_state, h_ref, h_nom, h_aux)
    u = net.head_out(net.head_hidden(fused))
    return _restore_control(u, squeeze_output)
end

function _predictive_error_trajectory(y_ref::AbstractArray{<:Real,3}, y_nom::AbstractArray{<:Real,3})
    size(y_ref, 1) == size(y_nom, 1) ||
        throw(ArgumentError("y_ref and y_nom must have the same output dimension"))
    size(y_ref, 3) == size(y_nom, 3) ||
        throw(ArgumentError("y_ref and y_nom must have the same batch size"))
    size(y_ref, 2) >= size(y_nom, 2) ||
        throw(ArgumentError("y_ref must be at least as long as y_nom"))
    T = promote_type(eltype(y_ref), eltype(y_nom))
    return T.(y_ref[:, 1:size(y_nom, 2), :]) .- T.(y_nom)
end
