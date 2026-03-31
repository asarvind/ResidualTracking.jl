"""
    PredictiveTrajectoryDifferenceResidualNet(state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
                                              head_hidden=d_model, head_activation=Flux.gelu,
                                              rng=Random.GLOBAL_RNG, transformer_kwargs...)

Predictive residual trajectory-tracking network that compares the reference future
trajectory directly against the nominal future rollout through a shared comparison
model.

The network computes the residual control input as:

`u_res = f(x_0, y_ref, y_nom, y_ref_match) - f(x_0, y_ref, y_nom, y_nom)`

where `y_ref_match = y_ref[:, 1:H_nom, :]` is the reference trajectory truncated to the
surviving nominal rollout horizon. The auxiliary branch therefore compares the
reference future and the nominal predicted future directly instead of comparing
predictive error against zero.

Positional constructor arguments
- `state_dim::Integer`: state dimension.
- `output_dim::Integer`: output dimension of each trajectory token.
- `control_dim::Integer`: control input dimension.
- `d_model::Integer`: transformer embedding dimension and state embedding dimension.
- `n_heads::Integer`: number of attention heads in each transformer backbone.
- `t_depth::Integer`: number of transformer layers in each transformer backbone.

Keyword constructor arguments
- `head_hidden::Integer`: hidden width of the shared comparison-model head.
- `head_activation::Function`: activation function used in the shared comparison-model head.
- `rng::AbstractRNG`: RNG used to initialize the transformer backbones and dense layers.
- `transformer_kwargs...`: keyword arguments forwarded to each internal
  [`ResidualTracking.Transformers.TransformerNet`](@ref) constructor, including its positional-horizon keyword
  `max_len`.

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

net = PredictiveTrajectoryDifferenceResidualNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0))
typeof(net)
```
"""
struct PredictiveTrajectoryDifferenceResidualNet{TR,TN,TA,S,H1,H2} <: AbstractResidualNet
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

function PredictiveTrajectoryDifferenceResidualNet(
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
    return PredictiveTrajectoryDifferenceResidualNet(
        Int(state_dim),
        Int(output_dim),
        Int(control_dim),
        ref_transformer,
        nom_transformer,
        aux_transformer,
        state_encoder,
        hidden,
        head_out,
    )
end

function (net::PredictiveTrajectoryDifferenceResidualNet)(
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

    y_ref_match = _matched_reference_trajectory(y_ref, y_nom)
    u_ref = _predictive_trajectory_difference_eval(
        net,
        x_batch,
        y_ref,
        y_nom,
        y_ref_match;
        ref_pos=ref_pos,
        pred_pos=pred_pos,
        aux_pos=pred_pos,
    )
    u_nom = _predictive_trajectory_difference_eval(
        net,
        x_batch,
        y_ref,
        y_nom,
        y_nom;
        ref_pos=ref_pos,
        pred_pos=pred_pos,
        aux_pos=pred_pos,
    )
    return _restore_control(u_ref .- u_nom, squeeze_output)
end

function _matched_reference_trajectory(y_ref::AbstractArray{<:Real,3}, y_nom::AbstractArray{<:Real,3})
    size(y_ref, 1) == size(y_nom, 1) ||
        throw(ArgumentError("y_ref and y_nom must have the same output dimension"))
    size(y_ref, 3) == size(y_nom, 3) ||
        throw(ArgumentError("y_ref and y_nom must have the same batch size"))
    size(y_ref, 2) >= size(y_nom, 2) ||
        throw(ArgumentError("y_ref must be at least as long as y_nom"))
    T = promote_type(eltype(y_ref), eltype(y_nom))
    return T.(y_ref[:, 1:size(y_nom, 2), :])
end

function _predictive_trajectory_difference_eval(
    net::PredictiveTrajectoryDifferenceResidualNet,
    x_batch::AbstractMatrix{<:Real},
    y_ref::AbstractArray{<:Real,3},
    y_nom::AbstractArray{<:Real,3},
    y_aux::AbstractArray{<:Real,3};
    ref_pos=nothing,
    pred_pos=nothing,
    aux_pos=nothing,
)
    h_state = net.state_encoder(x_batch)
    h_ref = _meanpool(net.ref_transformer(y_ref; pos=ref_pos))
    h_nom = _meanpool(net.nom_transformer(y_nom; pos=pred_pos))
    h_aux = _meanpool(net.aux_transformer(y_aux; pos=aux_pos))
    fused = vcat(h_state, h_ref, h_nom, h_aux)
    return net.head_out(net.head_hidden(fused))
end

function predictive_trajectory_difference_aux_penalty(
    net::PredictiveTrajectoryDifferenceResidualNet,
    y_ref::AbstractArray{<:Real,3},
    y_nom::AbstractArray{<:Real,3};
    aux_pos=nothing,
)
    y_ref_match = _matched_reference_trajectory(y_ref, y_nom)
    h_aux_ref = _meanpool(net.aux_transformer(y_ref_match; pos=aux_pos))
    h_aux_nom = _meanpool(net.aux_transformer(y_nom; pos=aux_pos))
    return mean(abs2, h_aux_ref .- h_aux_nom)
end
