using Flux
using Statistics
using ..Networks: TrackingNet, StateResidualNet, PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet, predictive_trajectory_difference_aux_penalty, predictive_gain_matrix_penalty

"""
    gradients(tracknet, x_0, y_ref, u_true; loss_scale=nothing, aux_reg_lambda=0)
    gradients(tracknet, x_0, y_ref, y_nom, u_true; loss_scale=nothing, aux_reg_lambda=0)

Compute branchwise gradients for a trajectory-tracking network using mean squared
control loss.

The nominal branch is always supervised directly against `u_true`. When a residual
branch is present, its target is formed outside automatic differentiation as
`u_true - u_nom`, where `u_nom` is the current nominal prediction.

For predictive residual networks, the nominal future rollout `y_nom` is treated as
precomputed input data. The predictive error trajectory `e_pred = y_ref - y_nom` is
derived inside the predictive residual forward pass, so rollout or prediction is still
kept outside the AD scope.

Positional arguments
- `tracknet::TrackingNet`: tracking network whose nominal and residual branches are to
  be differentiated.
- `x_0::AbstractVector{<:Real}` or `x_0::AbstractMatrix{<:Real}`: batch of initial
  states with shape `(state_dim,)` or `(state_dim, batch)`.
- `y_ref::AbstractMatrix{<:Real}` or `y_ref::AbstractArray{<:Real,3}`: future
  reference trajectories with shape `(output_dim, horizon)` for a single sample or
  `(output_dim, horizon, batch)` for batched input.
- `y_nom::AbstractMatrix{<:Real}` or `y_nom::AbstractArray{<:Real,3}`: nominal future
  output rollouts with shape `(output_dim, horizon_nom)` for a single sample or
  `(output_dim, horizon_nom, batch)` for batched input. Required only for predictive
  residual branches.
- `u_true::AbstractVector{<:Real}` or `u_true::AbstractMatrix{<:Real}`: ground-truth
  control targets with shape `(control_dim,)` or `(control_dim, batch)`.

Keyword arguments
- `loss_scale::Union{Nothing, AbstractVector{<:Real}}`: optional per-control scaling
  vector applied elementwise before computing the mean squared loss. If `nothing`,
  an all-ones vector is used.
- `aux_reg_lambda::Real`: optional nonnegative weight for the auxiliary latent
  regularization term used only by
  [`PredictiveTrajectoryDifferenceResidualNet`](@ref) and
  [`PredictiveGainResidualNet`](@ref). Other residual types ignore it.

Returns
- `nominal_grads`: gradient tree for `tracknet.nominal`.
- `residual_grads`: gradient tree for `tracknet.residual`, or `nothing` if no residual
  branch is present.
- `nominal_loss::Real`: scalar nominal mean squared loss.
- `residual_loss::Union{Nothing, Real}`: scalar residual mean squared loss, or
  `nothing` if no residual branch is present.

Notes
- The 4-argument method is intended for nominal-only and state-residual tracking
  networks.
- The 5-argument method is intended for predictive residual tracking networks; the
  predictive residual branch derives `e_pred = y_ref - y_nom` internally.

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking
using ResidualTracking.TrajectoryTracking.Training

Random.seed!(0)
tracknet = TrackingNet(4, 3, 2, 8, 2, 2; use_residual=false)
x_0 = rand(Float32, 4, 3)
y_ref = rand(Float32, 3, 5, 3)
u_true = rand(Float32, 2, 3)
nominal_grads, residual_grads, nominal_loss, residual_loss = gradients(tracknet, x_0, y_ref, u_true)
(typeof(nominal_grads), residual_grads, nominal_loss > 0, residual_loss)
```

```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking
using ResidualTracking.TrajectoryTracking.Training

Random.seed!(0)
tracknet = TrackingNet(4, 3, 2, 8, 2, 2; residual_type=PredictiveResidualNet)
x_0 = rand(Float32, 4, 3)
y_ref = rand(Float32, 3, 5, 3)
y_nom = rand(Float32, 3, 5, 3)
u_true = rand(Float32, 2, 3)
nominal_grads, residual_grads, nominal_loss, residual_loss =
    gradients(tracknet, x_0, y_ref, y_nom, u_true; loss_scale=[1.0f0, 2.0f0])
(typeof(nominal_grads), typeof(residual_grads), nominal_loss > 0, residual_loss > 0)
```
"""
function gradients(
    tracknet::TrackingNet,
    x_0::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
    y_ref::AbstractArray{<:Real},
    u_true::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}};
    loss_scale::Union{Nothing, AbstractVector{<:Real}}=nothing,
    aux_reg_lambda::Real=0,
)
    if tracknet.residual isa Union{PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet}
        throw(ArgumentError("predictive residual tracking networks require the y_nom argument"))
    end

    y_ref_batch = _trajectory_batch(y_ref, tracknet.output_dim, "y_ref")
    u_true_batch = _control_batch(u_true, tracknet.control_dim)
    scale = _loss_scale_vector(loss_scale, tracknet.control_dim, eltype(u_true_batch))

    nominal_grads, nominal_loss = _nominal_gradients_and_loss(
        tracknet.nominal,
        x_0,
        y_ref_batch,
        u_true_batch,
        scale,
        tracknet.control_dim,
    )

    if isnothing(tracknet.residual)
        return nominal_grads, nothing, nominal_loss, nothing
    end

    residual_grads, residual_loss = _state_residual_gradients_and_loss(
        tracknet.nominal,
        tracknet.residual,
        x_0,
        y_ref_batch,
        u_true_batch,
        scale,
        tracknet.control_dim,
    )
    return nominal_grads, residual_grads, nominal_loss, residual_loss
end

function gradients(
    tracknet::TrackingNet,
    x_0::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
    y_ref::AbstractArray{<:Real},
    y_nom::AbstractArray{<:Real},
    u_true::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}};
    loss_scale::Union{Nothing, AbstractVector{<:Real}}=nothing,
    aux_reg_lambda::Real=0,
)
    if isnothing(tracknet.residual) || tracknet.residual isa StateResidualNet
        throw(ArgumentError("the y_nom argument is only used for predictive residual tracking networks"))
    end

    y_ref_batch = _trajectory_batch(y_ref, tracknet.output_dim, "y_ref")
    y_nom_batch = _trajectory_batch(y_nom, tracknet.output_dim, "y_nom")
    size(y_ref_batch, 2) >= size(y_nom_batch, 2) ||
        throw(ArgumentError("y_ref must be at least as long as y_nom"))
    u_true_batch = _control_batch(u_true, tracknet.control_dim)
    scale = _loss_scale_vector(loss_scale, tracknet.control_dim, eltype(u_true_batch))

    nominal_grads, nominal_loss = _nominal_gradients_and_loss(
        tracknet.nominal,
        x_0,
        y_ref_batch,
        u_true_batch,
        scale,
        tracknet.control_dim,
    )
    residual_grads, residual_loss = _predictive_residual_gradients_and_loss(
        tracknet.nominal,
        tracknet.residual,
        x_0,
        y_ref_batch,
        y_nom_batch,
        u_true_batch,
        scale,
        tracknet.control_dim,
        aux_reg_lambda,
    )
    return nominal_grads, residual_grads, nominal_loss, residual_loss
end

# Differentiate the nominal branch and return both its gradient tree and current loss.
function _nominal_gradients_and_loss(nominal, x_0, y_ref_batch, u_true_batch, scale, control_dim::Integer)
    nominal_gradient = Flux.gradient(nominal) do m
        return _nominal_loss(m, x_0, y_ref_batch, u_true_batch, scale, control_dim)
    end
    nominal_loss = _nominal_loss(nominal, x_0, y_ref_batch, u_true_batch, scale, control_dim)
    return nominal_gradient[1], nominal_loss
end

# Form the residual supervision target outside AD from the current nominal prediction.
function _residual_target(nominal, x_0, y_ref_batch, u_true_batch, control_dim::Integer)
    u_nom = _control_batch(nominal(x_0, y_ref_batch), control_dim)
    return u_true_batch .- u_nom
end

# Differentiate a state residual branch against the residual target.
function _state_residual_gradients_and_loss(
    nominal,
    residual::StateResidualNet,
    x_0,
    y_ref_batch,
    u_true_batch,
    scale,
    control_dim::Integer,
)
    u_res_true = _residual_target(nominal, x_0, y_ref_batch, u_true_batch, control_dim)
    residual_gradient = Flux.gradient(residual) do m
        return _state_residual_loss(m, x_0, y_ref_batch, u_res_true, scale, control_dim)
    end
    residual_loss = _state_residual_loss(residual, x_0, y_ref_batch, u_res_true, scale, control_dim)
    return residual_gradient[1], residual_loss
end

# Differentiate a predictive residual branch against the residual target.
function _predictive_residual_gradients_and_loss(
    nominal,
    residual::Union{PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet},
    x_0,
    y_ref_batch,
    y_nom_batch,
    u_true_batch,
    scale,
    control_dim::Integer,
    aux_reg_lambda::Real,
)
    u_res_true = _residual_target(nominal, x_0, y_ref_batch, u_true_batch, control_dim)
    residual_gradient = Flux.gradient(residual) do m
        return _predictive_residual_loss(m, x_0, y_ref_batch, y_nom_batch, u_res_true, scale, control_dim, aux_reg_lambda)
    end
    residual_loss = _predictive_residual_loss(residual, x_0, y_ref_batch, y_nom_batch, u_res_true, scale, control_dim, aux_reg_lambda)
    return residual_gradient[1], residual_loss
end

# Nominal branch supervision uses the full control target directly.
function _nominal_loss(nominal, x_0, y_ref, u_true_batch, scale, control_dim::Integer)
    u_nom = _control_batch(nominal(x_0, y_ref), control_dim)
    return _scaled_mse(u_nom, u_true_batch, scale)
end

# State residual supervision uses the residual target formed outside AD.
function _state_residual_loss(residual::StateResidualNet, x_0, y_ref, u_res_true, scale, control_dim::Integer)
    u_res = _control_batch(residual(x_0, y_ref), control_dim)
    return _scaled_mse(u_res, u_res_true, scale)
end

# Predictive residual supervision additionally consumes the nominal future rollout and
# the derived predictive error trajectory.
function _predictive_residual_loss(
    residual::Union{PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet},
    x_0,
    y_ref,
    y_nom,
    u_res_true,
    scale,
    control_dim::Integer,
    aux_reg_lambda::Real,
)
    u_res = _predictive_residual_batch(residual, x_0, y_ref, y_nom, control_dim)
    return _scaled_mse(u_res, u_res_true, scale)
end

function _predictive_residual_loss(
    residual::PredictiveGainResidualNet,
    x_0,
    y_ref,
    y_nom,
    u_res_true,
    scale,
    control_dim::Integer,
    aux_reg_lambda::Real,
)
    aux_reg_lambda >= 0 || throw(ArgumentError("aux_reg_lambda must be nonnegative"))
    u_res = _predictive_residual_batch(residual, x_0, y_ref, y_nom, control_dim)
    loss = _scaled_mse(u_res, u_res_true, scale)
    if iszero(aux_reg_lambda)
        return loss
    end
    λ = convert(typeof(loss), aux_reg_lambda)
    return loss + λ * predictive_gain_matrix_penalty(residual, x_0, y_ref, y_nom)
end

function _predictive_residual_loss(
    residual::PredictiveTrajectoryDifferenceResidualNet,
    x_0,
    y_ref,
    y_nom,
    u_res_true,
    scale,
    control_dim::Integer,
    aux_reg_lambda::Real,
)
    aux_reg_lambda >= 0 || throw(ArgumentError("aux_reg_lambda must be nonnegative"))
    u_res = _predictive_residual_batch(residual, x_0, y_ref, y_nom, control_dim)
    loss = _scaled_mse(u_res, u_res_true, scale)
    if iszero(aux_reg_lambda)
        return loss
    end
    λ = convert(typeof(loss), aux_reg_lambda)
    return loss + λ * predictive_trajectory_difference_aux_penalty(residual, y_ref, y_nom)
end

# Normalize predictive residual outputs to a `(control_dim, batch)` matrix.
function _predictive_residual_batch(
    residual::Union{PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet},
    x_0,
    y_ref,
    y_nom,
    control_dim::Integer,
)
    return _control_batch(residual(x_0, y_ref, y_nom), control_dim)
end

# Normalize a single control vector to the batched matrix convention.
function _control_batch(u::AbstractVector{<:Real}, control_dim::Integer)
    length(u) == control_dim || throw(ArgumentError("control output must have length $(control_dim)"))
    return reshape(u, control_dim, 1)
end

# Validate a batched control matrix against the expected control dimension.
function _control_batch(u::AbstractMatrix{<:Real}, control_dim::Integer)
    size(u, 1) == control_dim || throw(ArgumentError("control output must have $(control_dim) rows"))
    return u
end

# Normalize a single trajectory sample to the batched `(d, horizon, batch)` convention.
function _trajectory_batch(y::AbstractMatrix{<:Real}, output_dim::Integer, name::AbstractString)
    size(y, 1) == output_dim || throw(ArgumentError("$(name) must have $(output_dim) rows"))
    return reshape(y, size(y, 1), size(y, 2), 1)
end

# Validate a batched trajectory tensor against the expected output dimension.
function _trajectory_batch(y::AbstractArray{<:Real,3}, output_dim::Integer, name::AbstractString)
    size(y, 1) == output_dim || throw(ArgumentError("$(name) must have $(output_dim) rows"))
    return y
end


# Convert the optional loss scaling keyword to a concrete vector used in MSE computation.
function _loss_scale_vector(loss_scale, control_dim::Integer, T)
    if isnothing(loss_scale)
        return ones(T, control_dim)
    end
    length(loss_scale) == control_dim || throw(ArgumentError("loss_scale must have length $(control_dim)"))
    return T.(collect(loss_scale))
end

# Mean squared error after applying per-control loss scaling.
function _scaled_mse(u_pred::AbstractMatrix{<:Real}, u_true::AbstractMatrix{<:Real}, scale::AbstractVector{<:Real})
    size(u_pred) == size(u_true) || throw(ArgumentError("predicted and true controls must have the same shape"))
    return mean(abs2, reshape(scale, :, 1) .* (u_pred .- u_true))
end
