using Flux
using Statistics
using ..Networks: TrackingNet, StateResidualNet, PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet

"""
    train!(tracknet, data; epochs=1, opt=Flux.Adam(), loss_scale=nothing, mode=:both, aux_reg_lambda=0)

Train a trajectory-tracking network in place using a batched or single-sample data
iterator.

The iterator may yield either single samples or batches. For nominal-only and
state-residual tracking networks, each iterator item must be:
- `(x_0, y_ref, u_true)`

For predictive residual tracking networks, each iterator item must be:
- `(x_0, y_ref, y_nom, u_true)`

The predictive quantity `y_nom` is assumed to be precomputed before training, typically
with [`ResidualTracking.TrajectoryTracking.Prediction.collectresidualdata`](@ref). The
predictive auxiliary error `e_pred = y_ref - y_nom` is then derived internally during
training.

If `mode=:nominal`, the nominal branch alone is updated. If `mode=:residual`, only
the residual branch is updated. If `mode=:both` (default), the nominal branch is
updated first on each batch, then the residual branch is updated using the refreshed
nominal prediction.

Keyword arguments
- `epochs::Integer`: number of passes over `data`.
- `opt`: optimiser rule passed to `Flux.setup` (default: `Flux.Adam()`).
- `loss_scale::Union{Nothing, AbstractVector{<:Real}}`: optional per-control scaling
  vector used by [`gradients`](@ref).
- `mode::Symbol`: one of `:nominal`, `:residual`, or `:both`.
- `aux_reg_lambda::Real`: optional nonnegative weight for the auxiliary latent
  regularization term used only by
  [`PredictiveTrajectoryDifferenceResidualNet`](@ref) and
  [`PredictiveGainResidualNet`](@ref). Other residual types ignore it.

Returns
- `(tracknet, history)`, where `history` is a named tuple with fields:
  - `nominal::Vector{Union{Nothing, Float64}}`: epoch-averaged nominal losses
  - `residual::Vector{Union{Nothing, Float64}}`: epoch-averaged residual losses

# Examples
```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking
using ResidualTracking.TrajectoryTracking.Training

Random.seed!(0)
tracknet = TrackingNet(4, 3, 2, 8, 2, 2; use_residual=false)
batch = (
    rand(Float32, 4, 3),
    rand(Float32, 3, 5, 3),
    rand(Float32, 2, 3),
)
tracknet, history = train!(tracknet, [batch]; epochs=2)
(length(history.nominal), history.residual)
```

```@example
using Random, ResidualTracking
using ResidualTracking.TrajectoryTracking
using ResidualTracking.TrajectoryTracking.Training

Random.seed!(0)
tracknet = TrackingNet(4, 3, 2, 8, 2, 2; residual_type=PredictiveResidualNet)
    batch = (
        rand(Float32, 4, 3),
        rand(Float32, 3, 5, 3),
        rand(Float32, 3, 5, 3),
        rand(Float32, 2, 3),
)
tracknet, history = train!(tracknet, [batch]; epochs=1, mode=:both)
(length(history.nominal), length(history.residual))
```
"""
function train!(
    tracknet::TrackingNet,
    data;
    epochs::Integer=1,
    opt=Flux.Adam(),
    loss_scale::Union{Nothing, AbstractVector{<:Real}}=nothing,
    mode::Symbol=:both,
    aux_reg_lambda::Real=0,
)
    epochs >= 1 || throw(ArgumentError("epochs must be >= 1"))
    mode in (:nominal, :residual, :both) ||
        throw(ArgumentError("mode must be one of :nominal, :residual, or :both"))
    aux_reg_lambda >= 0 || throw(ArgumentError("aux_reg_lambda must be nonnegative"))
    if isnothing(tracknet.residual) && mode == :residual
        throw(ArgumentError("cannot train residual mode when tracknet has no residual branch"))
    end

    nominal_state = Flux.setup(opt, tracknet.nominal)
    residual_state = isnothing(tracknet.residual) ? nothing : Flux.setup(opt, tracknet.residual)
    nominal_history = Union{Nothing, Float64}[]
    residual_history = Union{Nothing, Float64}[]

    for _ in 1:epochs
        nominal_losses = Float64[]
        residual_losses = Float64[]

        for sample in data
            if mode != :residual
                nominal_loss = _train_nominal_step!(tracknet, sample, nominal_state; loss_scale=loss_scale)
                push!(nominal_losses, nominal_loss)
            end

            if mode != :nominal && !isnothing(tracknet.residual)
                residual_loss = _train_residual_step!(
                    tracknet,
                    sample,
                    residual_state;
                    loss_scale=loss_scale,
                    aux_reg_lambda=aux_reg_lambda,
                )
                push!(residual_losses, residual_loss)
            end
        end

        push!(nominal_history, isempty(nominal_losses) ? nothing : mean(nominal_losses))
        if isnothing(tracknet.residual)
            push!(residual_history, nothing)
        elseif isempty(residual_losses)
            push!(residual_history, nothing)
        else
            push!(residual_history, mean(residual_losses))
        end
    end

    history = (nominal=nominal_history, residual=residual_history)
    return tracknet, history
end

# Update only the nominal branch for one iterator item.
function _train_nominal_step!(tracknet::TrackingNet, sample, nominal_state;
                              loss_scale::Union{Nothing, AbstractVector{<:Real}}=nothing)
    x_0, y_ref, u_true = _nominal_sample(sample)
    y_ref_batch = _trajectory_batch(y_ref, tracknet.output_dim, "y_ref")
    u_true_batch = _control_batch(u_true, tracknet.control_dim)
    scale = _loss_scale_vector(loss_scale, tracknet.control_dim, eltype(u_true_batch))
    nominal_gradient = Flux.gradient(tracknet.nominal) do m
        return _nominal_loss(m, x_0, y_ref_batch, u_true_batch, scale, tracknet.control_dim)
    end
    nominal_grads = nominal_gradient[1]
    nominal_loss = _nominal_loss(tracknet.nominal, x_0, y_ref_batch, u_true_batch, scale, tracknet.control_dim)
    Flux.update!(nominal_state, tracknet.nominal, nominal_grads)
    return Float64(nominal_loss)
end

# Update only the residual branch for one iterator item.
function _train_residual_step!(tracknet::TrackingNet, sample, residual_state;
                               loss_scale::Union{Nothing, AbstractVector{<:Real}}=nothing,
                               aux_reg_lambda::Real=0)
    if tracknet.residual isa Union{PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet}
        x_0, y_ref, y_nom, u_true = _predictive_sample(sample)
        y_ref_batch = _trajectory_batch(y_ref, tracknet.output_dim, "y_ref")
        y_nom_batch = _trajectory_batch(y_nom, tracknet.output_dim, "y_nom")
        size(y_ref_batch, 2) >= size(y_nom_batch, 2) ||
            throw(ArgumentError("y_ref must be at least as long as y_nom"))
        u_true_batch = _control_batch(u_true, tracknet.control_dim)
        scale = _loss_scale_vector(loss_scale, tracknet.control_dim, eltype(u_true_batch))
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
    else
        x_0, y_ref, u_true = _nominal_sample(sample)
        y_ref_batch = _trajectory_batch(y_ref, tracknet.output_dim, "y_ref")
        u_true_batch = _control_batch(u_true, tracknet.control_dim)
        scale = _loss_scale_vector(loss_scale, tracknet.control_dim, eltype(u_true_batch))
        residual_grads, residual_loss = _state_residual_gradients_and_loss(
            tracknet.nominal,
            tracknet.residual,
            x_0,
            y_ref_batch,
            u_true_batch,
            scale,
            tracknet.control_dim,
        )
    end
    Flux.update!(residual_state, tracknet.residual, residual_grads)
    return Float64(residual_loss)
end

# Extract the tuple needed for nominal-branch training. A predictive sample is also
# accepted here, and its precomputed rollout entry is ignored.
function _nominal_sample(sample)
    if length(sample) == 3
        return sample
    elseif length(sample) == 4
        return sample[1], sample[2], sample[4]
    end
    throw(ArgumentError("each iterator item must contain either 3 entries (x_0, y_ref, u_true) or 4 entries (x_0, y_ref, y_nom, u_true)"))
end

# Extract the tuple needed for predictive residual training.
function _predictive_sample(sample)
    length(sample) == 4 ||
        throw(ArgumentError("predictive residual training requires iterator items of the form (x_0, y_ref, y_nom, u_true); precompute y_nom with Prediction.collectresidualdata"))
    return sample
end
