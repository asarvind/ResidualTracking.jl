"""
    PredictiveGainResidualNet(state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
                              error_feature_dim=2, head_hidden=d_model,
                              head_activation=Flux.gelu, rng=Random.GLOBAL_RNG, transformer_kwargs...)

Predictive residual trajectory-tracking network with a context-conditioned gain matrix.

The network takes the initial state `x_0`, a future reference output trajectory `y_ref`,
and the nominal future rollout `y_nom` from the current state. It derives the
predictive error trajectory `e_pred = y_ref - y_nom` over the surviving nominal
horizon, projects each error token through a learned bias-free linear map to an
`error_feature_dim`-dimensional feature space, mean-pools those features to obtain
`z_e`, and computes the residual control as:

`u_res = K(x_0, y_ref, y_nom) * z_e`

where `K(x_0, y_ref, y_nom)` is a context-conditioned gain matrix with shape
`(control_dim, error_feature_dim)`.

This structure guarantees that if `e_pred = 0`, then `z_e = 0` and therefore
`u_res = 0`.

Positional constructor arguments
- `state_dim::Integer`: state dimension.
- `output_dim::Integer`: output dimension of each trajectory token.
- `control_dim::Integer`: control input dimension.
- `d_model::Integer`: transformer embedding dimension and state embedding dimension.
- `n_heads::Integer`: number of attention heads in each transformer backbone.
- `t_depth::Integer`: number of transformer layers in each transformer backbone.

Keyword constructor arguments
- `error_feature_dim::Integer`: dimension of the pooled predictive-error feature used
  by the context-conditioned gain matrix.
- `head_hidden::Integer`: hidden width of the context head that outputs the gain matrix.
- `head_activation::Function`: activation function used in the context head.
- `rng::AbstractRNG`: RNG used to initialize the transformer backbone and dense layers.
- `transformer_kwargs...`: keyword arguments forwarded to each internal
  [`ResidualTracking.Transformers.TransformerNet`](@ref) constructor, including its positional-horizon keyword
  `max_len`.

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

net = PredictiveGainResidualNet(4, 3, 2, 8, 2, 2; error_feature_dim=2, rng=MersenneTwister(0))
typeof(net)
```

Call signature
```julia
(net::PredictiveGainResidualNet)(x_0, y_ref, y_nom; ref_pos=nothing, pred_pos=nothing)
```

Forward pass for the predictive gain residual trajectory-tracking network.

Forward pass: derive `e_pred = y_ref - y_nom` over the surviving nominal horizon,
project each error token through a learned bias-free map, mean-pool those projected
error features to obtain `z_e`, compute the context-dependent gain matrix
`K(x_0, y_ref, y_nom)`, and return the residual control `K * z_e`.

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
  the nominal-rollout transformer.

Output of forward pass
- `u_res::AbstractVector` or `u_res::AbstractMatrix`: residual control input with shape
  `(control_dim,)` for a single sample or `(control_dim, batch)` for batched input.
"""
struct PredictiveGainResidualNet{TR,TN,S,P,H1,H2} <: AbstractResidualNet
    state_dim::Int
    output_dim::Int
    control_dim::Int
    error_feature_dim::Int
    ref_transformer::TR
    nom_transformer::TN
    state_encoder::S
    error_projection::P
    head_hidden::H1
    head_out::H2
end

function PredictiveGainResidualNet(
    state_dim::Integer,
    output_dim::Integer,
    control_dim::Integer,
    d_model::Integer,
    n_heads::Integer,
    t_depth::Integer;
    error_feature_dim::Integer=2,
    head_hidden::Integer=d_model,
    head_activation=Flux.gelu,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    transformer_kwargs...,
)
    error_feature_dim >= 1 || throw(ArgumentError("error_feature_dim must be at least 1"))
    tf_kwargs = _strip_rng(transformer_kwargs)
    ref_transformer = TransformerNet(output_dim, d_model, d_model, n_heads, t_depth; rng=rng, tf_kwargs...)
    nom_transformer = TransformerNet(output_dim, d_model, d_model, n_heads, t_depth; rng=rng, tf_kwargs...)
    state_encoder = _dense_with_rng(state_dim => d_model; rng=rng)
    error_projection = Flux.Dense(
        output_dim => error_feature_dim;
        bias=false,
        init=Flux.glorot_uniform(rng),
    )
    hidden = _dense_with_rng(3d_model => head_hidden, head_activation; rng=rng)
    head_out = _dense_with_rng(head_hidden => control_dim * error_feature_dim; rng=rng)
    return PredictiveGainResidualNet(
        Int(state_dim),
        Int(output_dim),
        Int(control_dim),
        Int(error_feature_dim),
        ref_transformer,
        nom_transformer,
        state_encoder,
        error_projection,
        hidden,
        head_out,
    )
end

function (net::PredictiveGainResidualNet)(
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
    z_e = _pooled_error_features(net.error_projection, e_pred)
    gain_matrix = _predictive_gain_matrix(net, x_batch, y_ref, y_nom; ref_pos=ref_pos, pred_pos=pred_pos)
    u = _apply_context_gain(gain_matrix, z_e)
    return _restore_control(u, squeeze_output)
end

function _predictive_gain_matrix(
    net::PredictiveGainResidualNet,
    x_batch::AbstractMatrix{<:Real},
    y_ref::AbstractArray{<:Real,3},
    y_nom::AbstractArray{<:Real,3};
    ref_pos=nothing,
    pred_pos=nothing,
)
    h_state = net.state_encoder(x_batch)
    h_ref = _meanpool(net.ref_transformer(y_ref; pos=ref_pos))
    h_nom = _meanpool(net.nom_transformer(y_nom; pos=pred_pos))
    context = vcat(h_state, h_ref, h_nom)
    gain_flat = net.head_out(net.head_hidden(context))
    return reshape(gain_flat, net.control_dim, net.error_feature_dim, size(x_batch, 2))
end

function _pooled_error_features(error_projection, e_pred::AbstractArray{<:Real,3})
    d_out, horizon, batch = size(e_pred)
    e_flat = reshape(e_pred, d_out, horizon * batch)
    z_flat = error_projection(e_flat)
    z = reshape(z_flat, size(z_flat, 1), horizon, batch)
    return dropdims(mean(z; dims=2); dims=2)
end

function _apply_context_gain(gain_matrix::AbstractArray{<:Real,3}, z_e::AbstractMatrix{<:Real})
    control_dim, error_feature_dim, batch = size(gain_matrix)
    size(z_e, 1) == error_feature_dim || throw(ArgumentError("z_e must have $(error_feature_dim) rows"))
    size(z_e, 2) == batch || throw(ArgumentError("z_e must have batch size $(batch)"))
    weighted = gain_matrix .* reshape(z_e, 1, error_feature_dim, batch)
    return dropdims(sum(weighted; dims=2); dims=2)
end

function predictive_gain_matrix_penalty(
    net::PredictiveGainResidualNet,
    x_0::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
    y_ref::AbstractArray{<:Real,3},
    y_nom::AbstractArray{<:Real,3};
    ref_pos=nothing,
    pred_pos=nothing,
)
    x_batch, _ = _state_batch(x_0)
    gain_matrix = _predictive_gain_matrix(net, x_batch, y_ref, y_nom; ref_pos=ref_pos, pred_pos=pred_pos)
    return mean(abs2, gain_matrix)
end
