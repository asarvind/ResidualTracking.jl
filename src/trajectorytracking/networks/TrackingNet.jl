"""
    TrackingNet(nominal)
    TrackingNet(nominal, residual)
    TrackingNet(state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
                use_residual=true, nominal_head_hidden=d_model,
                residual_head_hidden=d_model, residual_type=StateResidualNet,
                head_activation=Flux.gelu, rng=Random.GLOBAL_RNG, transformer_kwargs...)

Wrapper around a nominal trajectory-tracking network and an optional residual network.

Constructor forms
- `TrackingNet(nominal)`: wrap a preconstructed nominal network and no residual branch.
- `TrackingNet(nominal, residual)`: wrap a preconstructed nominal network together with
  a preconstructed residual branch.
- `TrackingNet(state_dim, output_dim, control_dim, d_model, n_heads, t_depth; ...)`:
  build the nominal branch and, optionally, a residual branch from architecture
  dimensions and constructor keywords.

Residual formulations
- [`StateResidualNet`](@ref): conventional residual correction based on `x_0` and `y_ref`.
- [`PredictiveResidualNet`](@ref): predictive residual correction based on `x_0`,
  `y_ref`, the nominal future rollout `y_nom`, and the derived predictive error
  trajectory `e_pred = y_ref - y_nom`.
- [`PredictiveDifferenceResidualNet`](@ref): structured predictive residual correction based on a difference of shared-model evaluations.
- [`PredictiveGainResidualNet`](@ref): predictive residual correction based on a
  context-conditioned gain matrix multiplying pooled predictive-error features.
- [`PredictiveTrajectoryDifferenceResidualNet`](@ref): structured predictive residual
  correction based on a difference of shared-model evaluations that compare
  `y_ref[:, 1:H_nom, :]` directly against `y_nom`.

Positional constructor arguments
- `nominal::NominalTrackingNet`: preconstructed nominal branch.
- `residual::AbstractResidualNet`: preconstructed residual branch used together with a nominal branch.
- `state_dim::Integer`: state dimension for the convenience constructor.
- `output_dim::Integer`: output dimension of each trajectory token for the convenience constructor.
- `control_dim::Integer`: control input dimension for the convenience constructor.
- `d_model::Integer`: transformer embedding dimension and state embedding dimension.
- `n_heads::Integer`: number of attention heads in each transformer backbone.
- `t_depth::Integer`: number of transformer layers in each transformer backbone.

Keyword constructor arguments
- `use_residual::Bool`: whether to construct and store a residual branch.
- `nominal_head_hidden::Integer`: hidden width of the nominal control head.
- `residual_head_hidden::Integer`: hidden width of the residual control head.
- `residual_type::Type`: residual branch type used by the convenience constructor.
- `head_activation::Function`: activation function used in both control heads.
- `rng::AbstractRNG`: RNG used to initialize the nominal and residual branches.
- `transformer_kwargs...`: keyword arguments forwarded to the internal
  [`NominalTrackingNet`](@ref) and residual network constructors, including the
  transformer's positional-horizon keyword `max_len`.

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

nominal = NominalTrackingNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0))
net = TrackingNet(nominal)
typeof(net)
```

```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking

nominal = NominalTrackingNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(0))
residual = PredictiveResidualNet(4, 3, 2, 8, 2, 2; rng=MersenneTwister(1))
net = TrackingNet(nominal, residual)
typeof(net)
```

```@example
using Random, ResidualTracking, Flux
using ResidualTracking.TrajectoryTracking

net = TrackingNet(4, 3, 2, 8, 2, 2;
    use_residual=true,
    rng=MersenneTwister(0),
    residual_type=PredictiveDifferenceResidualNet,
    nominal_head_hidden=10,
    residual_head_hidden=12,
    head_activation=Flux.relu,
    num_pos_freq=4,
    max_len=32)
typeof(net)
```

Call signature
```julia
(net::TrackingNet)(x_0, y_ref; y_nom=nothing, y_pred=nothing, pos=nothing, ref_pos=pos, pred_pos=pos)
```

Forward pass for the full trajectory-tracking network.

Forward pass: compute the nominal control with the nominal branch and, when available,
add a residual correction produced by the configured residual branch.

Positional forward pass arguments
- `x_0::AbstractVector{<:Real}` or `x_0::AbstractMatrix{<:Real}`: initial state with
  shape `(state_dim,)` or `(state_dim, batch)`.
- `y_ref::AbstractArray{<:Real,3}`: future reference output trajectory with shape
  `(output_dim, horizon, batch)`.

Keyword forward pass arguments
- `y_nom::Union{Nothing, AbstractArray{<:Real,3}}`: nominal predicted output trajectory
  with shape `(output_dim, horizon_nom, batch)`. Required by predictive residual
  networks.
- `y_pred::Union{Nothing, AbstractArray{<:Real,3}}`: legacy alias for `y_nom`, kept for
  backward compatibility with older predictive APIs.
- `pos::Union{Nothing, AbstractMatrix{<:Real}}`: shared positional feature matrix used
  as the default for the trajectory transformers.
- `ref_pos::Union{Nothing, AbstractMatrix{<:Real}}`: positional feature matrix for
  reference-trajectory transformers.
- `pred_pos::Union{Nothing, AbstractMatrix{<:Real}}`: positional feature matrix for
  predictive-auxiliary transformers.

Output of forward pass
- `u::AbstractVector` or `u::AbstractMatrix`: control input with shape `(control_dim,)`
  for a single sample or `(control_dim, batch)` for batched input.
"""
struct TrackingNet{N,R}
    state_dim::Int
    output_dim::Int
    control_dim::Int
    nominal::N
    residual::R
end

"""
    nominalnet(net::TrackingNet)

Return the nominal branch stored inside `net`.
"""
nominalnet(net::TrackingNet) = net.nominal

"""
    residualnet(net::TrackingNet)

Return the residual branch stored inside `net`, or `nothing` if the tracking network
has no residual branch.
"""
residualnet(net::TrackingNet) = net.residual

function TrackingNet(nominal::NominalTrackingNet)
    TrackingNet(nominal.state_dim, nominal.output_dim, nominal.control_dim, nominal, nothing)
end

function TrackingNet(nominal::NominalTrackingNet, residual::AbstractResidualNet)
    nominal.state_dim == residual.state_dim || throw(ArgumentError("nominal and residual networks must have the same state_dim"))
    nominal.output_dim == residual.output_dim || throw(ArgumentError("nominal and residual networks must have the same output_dim"))
    nominal.control_dim == residual.control_dim || throw(ArgumentError("nominal and residual networks must have the same control_dim"))
    TrackingNet(nominal.state_dim, nominal.output_dim, nominal.control_dim, nominal, residual)
end

function TrackingNet(
    state_dim::Integer,
    output_dim::Integer,
    control_dim::Integer,
    d_model::Integer,
    n_heads::Integer,
    t_depth::Integer;
    use_residual::Bool=true,
    nominal_head_hidden::Integer=d_model,
    residual_head_hidden::Integer=d_model,
    residual_type::Type{<:AbstractResidualNet}=StateResidualNet,
    head_activation=Flux.gelu,
    rng::AbstractRNG=Random.GLOBAL_RNG,
    transformer_kwargs...,
)
    tf_kwargs = _strip_rng(transformer_kwargs)
    nominal_kwargs = residual_type === PredictiveGainResidualNet ? _drop_kwargs(tf_kwargs, (:error_feature_dim,)) : tf_kwargs
    nominal = NominalTrackingNet(
        state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
        head_hidden=nominal_head_hidden,
        head_activation=head_activation,
        rng=rng,
        nominal_kwargs...,
    )
    if !use_residual
        return TrackingNet(nominal)
    end
    residual = residual_type(
        state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
        head_hidden=residual_head_hidden,
        head_activation=head_activation,
        rng=rng,
        tf_kwargs...,
    )
    return TrackingNet(nominal, residual)
end

function (net::TrackingNet)(
    x_0::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
    y_ref::AbstractArray{<:Real,3};
    y_nom=nothing,
    y_pred=nothing,
    pos=nothing,
    ref_pos=pos,
    pred_pos=pos,
)
    pred_traj = isnothing(y_nom) ? y_pred : y_nom
    if !isnothing(y_nom) && !isnothing(y_pred)
        throw(ArgumentError("provide at most one of y_nom or y_pred"))
    end
    u_nom = net.nominal(x_0, y_ref; pos=ref_pos)
    isnothing(net.residual) && return u_nom
    u_res = _residual_control(net.residual, x_0, y_ref; y_nom=pred_traj, ref_pos=ref_pos, pred_pos=pred_pos)
    return u_nom .+ u_res
end

function _residual_control(residual::StateResidualNet, x_0, y_ref; y_nom=nothing, ref_pos=nothing, pred_pos=nothing)
    return residual(x_0, y_ref; pos=ref_pos)
end

function _residual_control(residual::Union{PredictiveResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet}, x_0, y_ref; y_nom=nothing, ref_pos=nothing, pred_pos=nothing)
    isnothing(y_nom) && throw(ArgumentError("y_nom must be provided for predictive residual networks"))
    return residual(x_0, y_ref, y_nom; ref_pos=ref_pos, pred_pos=pred_pos)
end

function _residual_control(residual::PredictiveDifferenceResidualNet, x_0, y_ref; y_nom=nothing, ref_pos=nothing, pred_pos=nothing)
    isnothing(y_nom) && throw(ArgumentError("y_nom must be provided for predictive residual networks"))
    return residual(x_0, y_ref, y_nom; ref_pos=ref_pos, pred_pos=pred_pos)
end
