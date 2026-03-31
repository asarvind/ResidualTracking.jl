using Dates
using Flux
using JLD2
using Logging
using LinearAlgebra
using Random
using Statistics
using ResidualTracking
using ResidualTracking.ControlSystems: trajectory
using ResidualTracking.TrajectoryTracking
using ResidualTracking.TrajectoryTracking.Prediction: predicttrajectory
using ResidualTracking.TrajectoryTracking.Prediction: collectresidualdata, _current_tracking_control
using ResidualTracking.TrajectoryTracking.Training: train!

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const DATA_DIR = joinpath(REPO_ROOT, "examples", "data", "trajectorytracking", "quadcopter")
const DATA_FILE = joinpath(DATA_DIR, "quadcopter_tracking_data.jld2")
const CACHE_DIR = joinpath(DATA_DIR, "cache")
const DOWNLOAD_URL = "https://drive.google.com/uc?export=download&id=1FF2ytX9O3tr0e1HbXtDUgiVnzzn2uVl9"

include(joinpath(REPO_ROOT, "examples", "controlsystems", "quadcopter", "QuadcopterRef.jl"))
include(joinpath(@__DIR__, "quadcopter_nominal_iterator.jl"))
include(joinpath(@__DIR__, "quadcopter_residual_iterator.jl"))
using .QuadcopterRef

function build_tracking_networks(seed::Integer; predictive_gain_error_feature_dim::Integer=3)
    state_dim = 12
    output_dim = 3
    control_dim = 3
    d_model = 128
    n_heads = 1
    t_depth = 2
    common_kwargs = (
        nominal_head_hidden=128,
        residual_head_hidden=128,
        head_activation=Flux.gelu,
        d_ff=256,
        max_len=64,
    )

    nominal = TrackingNet(
        state_dim,
        output_dim,
        control_dim,
        d_model,
        n_heads,
        t_depth;
        use_residual=false,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )
    state_residual = TrackingNet(
        state_dim,
        output_dim,
        control_dim,
        d_model,
        n_heads,
        t_depth;
        residual_type=StateResidualNet,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )
    predictive = TrackingNet(
        state_dim,
        output_dim,
        control_dim,
        d_model,
        n_heads,
        t_depth;
        residual_type=PredictiveResidualNet,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )
    predictive_gain = TrackingNet(
        state_dim,
        output_dim,
        control_dim,
        d_model,
        n_heads,
        t_depth;
        residual_type=PredictiveGainResidualNet,
        error_feature_dim=predictive_gain_error_feature_dim,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )

    return (
        nominal=nominal,
        state_residual=state_residual,
        predictive=predictive,
        predictive_gain=predictive_gain,
    )
end

nominal_checkpoint_file(seed::Integer) = joinpath(CACHE_DIR, "QuadcopterNominalNetSeed$(seed).jld2")
predictive_nominal_data_file(seed::Integer) = joinpath(CACHE_DIR, "QuadcopterPredictiveResidualNominalDataSeed$(seed).jld2")
tracking_results_file(seed::Integer, n_eval::Integer; predictive_gain_error_feature_dim::Integer=3) =
    joinpath(CACHE_DIR, "QuadcopterHeldoutTrackingResultsPredictiveGainRegularizedDim$(predictive_gain_error_feature_dim)Seed$(seed)N$(n_eval).jld2")
initial_control_timing_results_file(seed::Integer, n_eval::Integer; predictive_gain_error_feature_dim::Integer=3) =
    joinpath(CACHE_DIR, "QuadcopterHeldoutInitialControlTimingsPredictiveGainRegularizedDim$(predictive_gain_error_feature_dim)Seed$(seed)N$(n_eval).jld2")

function residual_checkpoint_file(seed::Integer, mode::Symbol; predictive_gain_error_feature_dim::Integer=3)
    stem = if mode === :state_residual
        "QuadcopterStateResidualNet"
    elseif mode === :predictive_residual
        "QuadcopterPredictiveResidualNominalNet"
    elseif mode === :predictive_gain_residual
        "QuadcopterPredictiveGainResidualNominalNetErrorDim$(predictive_gain_error_feature_dim)"
    else
        throw(ArgumentError("unsupported residual checkpoint mode: $(mode)"))
    end
    return joinpath(CACHE_DIR, "$(stem)Seed$(seed).jld2")
end

function ensure_data_file(path::AbstractString=DATA_FILE)
    if isfile(path)
        return path
    end

    println("Quadcopter tutorial data not found.")
    println("Expected file:")
    println("  " * path)
    println()
    println("Download:")
    println("  " * DOWNLOAD_URL)
    println()
    println("Then rerun:")
    println("  julia --project=. examples/trajectorytracking/quadcopter/quadcopter_tracking.jl")
    return nothing
end

function print_paths(data_file::AbstractString)
    println("timestamp: " * string(now()))
    println("repo root: " * REPO_ROOT)
    println("data file: " * data_file)
    println("cache dir: " * CACHE_DIR)
end

function sample_summary(rollouts)
    state_horizons = [size(r.state_trajectory, 2) for r in rollouts]
    input_horizons = [size(r.input_signal, 2) for r in rollouts]
    X = rollouts[1].state_trajectory
    U = rollouts[1].input_signal
    Y = position_trajectory(X)
    return (
        n_rollouts=length(rollouts),
        state_dim=size(X, 1),
        control_dim=size(U, 1),
        output_dim=size(Y, 1),
        state_horizon_min=minimum(state_horizons),
        state_horizon_median=median(state_horizons),
        state_horizon_max=maximum(state_horizons),
        input_horizon_min=minimum(input_horizons),
        input_horizon_median=median(input_horizons),
        input_horizon_max=maximum(input_horizons),
    )
end

function replay_error_metrics(sys, rollout)
    X_true = Float32.(rollout.state_trajectory)
    U = Float32.(rollout.input_signal)
    X_pred = trajectory(sys, X_true[:, 1], U)

    state_err = X_pred .- X_true
    state_rmse = sqrt(mean(abs2, state_err))
    state_max = maximum(abs.(state_err))

    Y_true = position_trajectory(X_true)
    Y_pred = position_trajectory(X_pred)
    output_err = Y_pred .- Y_true
    output_rmse = sqrt(mean(abs2, output_err))
    output_max = maximum(abs.(output_err))

    return (
        state_rmse=Float64(state_rmse),
        state_max=Float64(state_max),
        output_rmse=Float64(output_rmse),
        output_max=Float64(output_max),
        state_horizon=size(X_true, 2),
        input_horizon=size(U, 2),
    )
end

function check_dynamics_match(sys, rollouts; indices=[1, 2, 10, 100, 1000])
    valid_indices = [i for i in indices if i <= length(rollouts)]
    results = NamedTuple[]
    for idx in valid_indices
        metrics = replay_error_metrics(sys, rollouts[idx])
        push!(results, (; index=idx, metrics...))
    end
    return results
end

function load_or_train_nominal!(
    nominal_training_model::TrackingNet,
    nominal_iter,
    checkpoint_path::AbstractString;
    epochs::Integer=4,
    loss_scale::AbstractVector{<:Real}=Float32[1, 1, 1],
    opt=Flux.Adam(1f-3),
)
    trained_nominal_net = nominalnet(nominal_training_model)

    if isfile(checkpoint_path)
        @warn "Nominal checkpoint already exists; skipping nominal training and loading saved weights." checkpoint_path
        model_state = JLD2.load(checkpoint_path, "model_state")
        Flux.loadmodel!(trained_nominal_net, model_state)
        return trained_nominal_net, nothing
    end

    _, history = train!(
        nominal_training_model,
        nominal_iter;
        epochs=epochs,
        loss_scale=loss_scale,
        mode=:nominal,
        opt=opt,
    )
    mkpath(dirname(checkpoint_path))
    model_state = Flux.state(trained_nominal_net)
    JLD2.jldsave(checkpoint_path; model_state)
    println("saved nominal checkpoint: " * checkpoint_path)
    return trained_nominal_net, history
end

function load_or_collect_residual_data(
    trained_nominal_net::NominalTrackingNet,
    residual_collect_iter,
    sys,
    outputmap::Function,
    residual_data_path::AbstractString,
)
    if isfile(residual_data_path)
        @warn "Predictive residual data file already exists; skipping collection and loading saved batches." residual_data_path
        return JLD2.load(residual_data_path, "residual_data")
    end

    residual_data = @time collectresidualdata(
        residual_collect_iter,
        trained_nominal_net,
        sys,
        outputmap,
    )
    JLD2.jldsave(residual_data_path; residual_data)
    println("saved predictive residual data: " * residual_data_path)
    @warn "Reloading predictive residual data from the saved file so downstream stages always use the cached artifact." residual_data_path
    return JLD2.load(residual_data_path, "residual_data")
end

function load_or_train_residual!(
    residual_model::TrackingNet,
    residual_iter,
    checkpoint_path::AbstractString;
    epochs::Integer=4,
    loss_scale::AbstractVector{<:Real}=Float32[1, 1, 1],
    opt=Flux.Adam(1f-3),
    aux_reg_lambda::Real=0,
)
    trained_residual_net = residualnet(residual_model)
    isnothing(trained_residual_net) &&
        throw(ArgumentError("residual training requires a tracking network with a residual branch"))

    if isfile(checkpoint_path)
        @warn "Residual checkpoint already exists; skipping residual training and loading saved weights." checkpoint_path
        model_state = JLD2.load(checkpoint_path, "model_state")
        Flux.loadmodel!(trained_residual_net, model_state)
        return residual_model, nothing
    end

    _, history = train!(
        residual_model,
        residual_iter;
        epochs=epochs,
        loss_scale=loss_scale,
        mode=:residual,
        opt=opt,
        aux_reg_lambda=aux_reg_lambda,
    )
    model_state = Flux.state(trained_residual_net)
    JLD2.jldsave(checkpoint_path; model_state)
    println("saved residual checkpoint: " * checkpoint_path)
    return residual_model, history
end

function select_evaluation_indices(test_indices::AbstractVector{<:Integer}, n_eval::Integer)
    n_eval > 0 || throw(ArgumentError("n_eval must be positive"))
    return collect(test_indices[1:min(n_eval, length(test_indices))])
end

function predicted_output_trajectory(
    model,
    x_0::AbstractVector{<:Real},
    y_ref::AbstractMatrix{<:Real},
    sys,
    outputmap::Function,
)
    local y_pred
    elapsed_seconds = @elapsed begin
        _, y_pred, _ = predicttrajectory(model, sys, outputmap, x_0, y_ref)
    end
    return y_pred, elapsed_seconds
end

function timed_initial_control_input(
    model::NominalTrackingNet,
    x_0::AbstractVector{<:Real},
    y_ref::AbstractMatrix{<:Real},
    sys,
    outputmap::Function,
)
    y_ref_batch = reshape(y_ref, size(y_ref, 1), size(y_ref, 2), 1)
    t_start = time_ns()
    u = model(x_0, y_ref_batch)
    elapsed_seconds = (time_ns() - t_start) / 1e9
    return u, elapsed_seconds
end

function timed_initial_control_input(
    model::TrackingNet,
    x_0::AbstractVector{<:Real},
    y_ref::AbstractMatrix{<:Real},
    sys,
    outputmap::Function,
)
    t_start = time_ns()
    u = _current_tracking_control(model, sys, outputmap, x_0, y_ref)
    elapsed_seconds = (time_ns() - t_start) / 1e9
    return u, elapsed_seconds
end

function tracking_error_metrics(y_ref::AbstractMatrix{<:Real}, y_pred::AbstractMatrix{<:Real})
    horizon_ref = size(y_ref, 2)
    horizon_pred = size(y_pred, 2)
    truncated = horizon_pred < horizon_ref

    if truncated
        return (
            max_error=1000.0,
            rmse=1000.0,
            final_error=1000.0,
            truncated=true,
            horizon_ref=horizon_ref,
            horizon_pred=horizon_pred,
        )
    end

    step_errors = [norm(y_pred[:, k] - y_ref[:, k]) for k in 1:horizon_ref]
    return (
        max_error=Float64(maximum(step_errors)),
        rmse=Float64(sqrt(mean(abs2, y_pred[:, 1:horizon_ref] .- y_ref))),
        final_error=Float64(step_errors[end]),
        truncated=false,
        horizon_ref=horizon_ref,
        horizon_pred=horizon_pred,
    )
end

function evaluate_nominal_on_heldout(
    nominal_model,
    evaluation_indices::AbstractVector{<:Integer},
    rollouts,
    sys,
    outputmap::Function,
)
    results = NamedTuple[]
    total_elapsed_seconds = 0.0

    for rollout_index in evaluation_indices
        rollout = rollouts[rollout_index]
        x_0 = Float32.(rollout.state_trajectory[:, 1])
        y_ref = position_trajectory(Float32.(rollout.state_trajectory))
        y_pred, elapsed = predicted_output_trajectory(nominal_model, x_0, y_ref, sys, outputmap)
        metrics = tracking_error_metrics(y_ref, y_pred)
        total_elapsed_seconds += elapsed
        push!(results, (; rollout_index=rollout_index, elapsed_seconds=elapsed, metrics...))
    end

    return (
        cases=results,
        total_elapsed_seconds=total_elapsed_seconds,
    )
end

function evaluate_tracking_models(
    models::NamedTuple,
    evaluation_indices::AbstractVector{<:Integer},
    rollouts,
    sys,
    outputmap::Function;
    truncation_penalty::Real=1000.0,
)
    timings = Dict(name => 0.0 for name in keys(models))
    cases = Vector{Any}(undef, length(evaluation_indices))
    model_names = Tuple(keys(models))

    total_elapsed_seconds = @elapsed begin
        for (case_idx, rollout_index) in pairs(evaluation_indices)
            rollout = rollouts[rollout_index]
            x_0 = Float32.(rollout.state_trajectory[:, 1])
            y_ref = position_trajectory(Float32.(rollout.state_trajectory))
            predictions = NamedTuple()
            for name in model_names
                y_pred, elapsed = predicted_output_trajectory(getfield(models, name), x_0, y_ref, sys, outputmap)
                timings[name] += elapsed
                predictions = merge(predictions, NamedTuple{(name,)}((y_pred,)))
            end

            cases[case_idx] = (
                rollout_index=rollout_index,
                x_0=x_0,
                y_ref=y_ref,
                predictions=predictions,
            )
        end
    end

    return (
        cases=cases,
        timings=merge(
            (total_seconds=Float64(total_elapsed_seconds),),
            NamedTuple{Tuple(Symbol("$(name)_seconds") for name in model_names)}(
                Tuple(Float64(timings[name]) for name in model_names),
            ),
        ),
    )
end

function evaluate_initial_control_timings(
    models::NamedTuple,
    evaluation_indices::AbstractVector{<:Integer},
    rollouts,
    sys,
    outputmap::Function,
)
    model_names = Tuple(keys(models))
    first_rollout = rollouts[evaluation_indices[1]]
    x_0_warmup = Float32.(first_rollout.state_trajectory[:, 1])
    y_ref_warmup = position_trajectory(Float32.(first_rollout.state_trajectory))
    for name in model_names
        timed_initial_control_input(getfield(models, name), x_0_warmup, y_ref_warmup, sys, outputmap)
    end

    per_model_seconds = Dict(name => Float64[] for name in model_names)
    cases = Vector{Any}(undef, length(evaluation_indices))
    total_elapsed_seconds = @elapsed begin
        for (case_idx, rollout_index) in pairs(evaluation_indices)
            rollout = rollouts[rollout_index]
            x_0 = Float32.(rollout.state_trajectory[:, 1])
            y_ref = position_trajectory(Float32.(rollout.state_trajectory))
            case_timings = NamedTuple()
            for name in model_names
                _, elapsed_seconds = timed_initial_control_input(getfield(models, name), x_0, y_ref, sys, outputmap)
                push!(per_model_seconds[name], elapsed_seconds)
                case_timings = merge(case_timings, NamedTuple{(name,)}((elapsed_seconds,)))
            end
            cases[case_idx] = (
                rollout_index=rollout_index,
                horizon_ref=size(y_ref, 2),
                timings=case_timings,
            )
        end
    end

    return (
        cases=cases,
        timings=merge(
            (total_seconds=Float64(total_elapsed_seconds),),
            NamedTuple{Tuple(Symbol("$(name)_seconds") for name in model_names)}(
                Tuple(Float64(sum(per_model_seconds[name])) for name in model_names),
            ),
        ),
    )
end

function load_or_evaluate_tracking_results(
    seed::Integer,
    models::NamedTuple,
    rollouts,
    train_indices::AbstractVector{<:Integer},
    test_indices::AbstractVector{<:Integer},
    evaluation_indices::AbstractVector{<:Integer},
    sys,
    outputmap::Function,
    results_path::AbstractString;
    truncation_penalty::Real=1000.0,
)
    if isfile(results_path)
        @warn "Held-out tracking results file already exists; skipping evaluation and loading saved trajectories." results_path
        return JLD2.load(results_path, "results")
    end

    results = (
        seed=seed,
        train_indices=collect(train_indices),
        test_indices=collect(test_indices),
        evaluated_test_indices=collect(evaluation_indices),
        evaluation=evaluate_tracking_models(
            models,
            evaluation_indices,
            rollouts,
            sys,
            outputmap;
            truncation_penalty=truncation_penalty,
        ),
    )
    JLD2.jldsave(results_path; results)
    println("saved held-out tracking results: " * results_path)
    @warn "Reloading held-out tracking results from the saved file so downstream analysis uses the cached artifact." results_path
    return JLD2.load(results_path, "results")
end

function load_or_evaluate_initial_control_timings(
    seed::Integer,
    models::NamedTuple,
    rollouts,
    train_indices::AbstractVector{<:Integer},
    test_indices::AbstractVector{<:Integer},
    evaluation_indices::AbstractVector{<:Integer},
    sys,
    outputmap::Function,
    results_path::AbstractString,
)
    if isfile(results_path)
        @warn "Held-out initial control timing file already exists; skipping timing evaluation and loading saved results." results_path
        return JLD2.load(results_path, "results")
    end

    results = (
        seed=seed,
        train_indices=collect(train_indices),
        test_indices=collect(test_indices),
        evaluated_test_indices=collect(evaluation_indices),
        initial_control_timing=evaluate_initial_control_timings(
            models,
            evaluation_indices,
            rollouts,
            sys,
            outputmap,
        ),
    )
    JLD2.jldsave(results_path; results)
    println("saved held-out initial control timings: " * results_path)
    @warn "Reloading held-out initial control timings from the saved file so downstream analysis uses the cached artifact." results_path
    return JLD2.load(results_path, "results")
end

function summarize_tracking_results(results)
    model_names = propertynames(first(results.evaluation.cases).predictions)
    summaries = Dict{Symbol, NamedTuple}()
    for name in model_names
        metrics = [
            tracking_error_metrics(case.y_ref, getfield(case.predictions, name))
            for case in results.evaluation.cases
        ]
        errors = Float64[m.max_error for m in metrics]
        summaries[name] = (
            median_error=median(errors),
            truncations=count(m -> m.truncated, metrics),
            complete=count(m -> !m.truncated, metrics),
            errors=errors,
            horizons_pred=[m.horizon_pred for m in metrics],
            horizons_ref=[m.horizon_ref for m in metrics],
        )
    end
    return summaries
end

function summarize_initial_control_timings(results)
    model_names = propertynames(first(results.initial_control_timing.cases).timings)
    summaries = Dict{Symbol, NamedTuple}()
    for name in model_names
        samples = Float64[getfield(case.timings, name) for case in results.initial_control_timing.cases]
        summaries[name] = (
            mean_seconds=mean(samples),
            median_seconds=median(samples),
            lower_quartile_seconds=quantile(samples, 0.25),
            upper_quartile_seconds=quantile(samples, 0.75),
            n_cases=length(samples),
        )
    end
    return summaries
end

function main(;
    seed::Integer=1,
    train_fraction::Real=0.8,
    n_eval::Integer=1000,
    predictive_gain_error_feature_dim::Integer=3,
    predictive_gain_aux_reg_lambda::Real=1f-3,
)
    mkpath(DATA_DIR)
    mkpath(CACHE_DIR)
    data_file = ensure_data_file()
    isnothing(data_file) && return nothing

    tau = 0.05
    dt = 0.01
    nominal_max_horizon = 40
    nominal_batch_size = 16
    nominal_num_batches = 3000
    nominal_epochs = 4
    residual_collect_max_horizon = nominal_max_horizon
    residual_collect_batch_size = 1
    residual_collect_num_batches = 12000
    residual_train_batch_size = 16
    residual_train_num_batches = 750
    residual_epochs = 4
    control_loss_scale = Float32[1, 1, 1]
    training_opt = Flux.Adam(1f-3)

    print_paths(data_file)

    sys = QuadcopterRef.system(tau; dt=dt)
    outputmap = QuadcopterRef.outputmap
    models = build_tracking_networks(seed; predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)
    nominal_training_model = models.nominal
    rollouts = load_quadcopter_rollouts(data_file)
    train_indices, test_indices = split_rollout_indices(length(rollouts), seed; train_fraction=train_fraction)
    train_rollouts = rollouts[train_indices]
    evaluation_indices = select_evaluation_indices(test_indices, min(n_eval, length(test_indices)))
    summary = sample_summary(rollouts)
    matching = check_dynamics_match(sys, rollouts)
    nominal_iter = NominalQuadcopterBatchIterator(
        train_rollouts;
        max_horizon=nominal_max_horizon,
        batch_size=nominal_batch_size,
        num_batches=nominal_num_batches,
        rng=MersenneTwister(seed),
    )
    nominal_batch, _ = iterate(nominal_iter)
    x_batch, y_ref_batch, u_batch = nominal_batch

    nominal_checkpoint = nominal_checkpoint_file(seed)
    trained_nominal_net, nominal_history = load_or_train_nominal!(
        nominal_training_model,
        nominal_iter,
        nominal_checkpoint;
        epochs=nominal_epochs,
        loss_scale=control_loss_scale,
        opt=training_opt,
    )
    residual_collect_iter = NominalQuadcopterBatchIterator(
        train_rollouts;
        max_horizon=residual_collect_max_horizon,
        batch_size=residual_collect_batch_size,
        num_batches=residual_collect_num_batches,
        rng=MersenneTwister(seed),
    )
    predictive_residual_data_path = predictive_nominal_data_file(seed)
    predictive_residual_data = load_or_collect_residual_data(
        trained_nominal_net,
        residual_collect_iter,
        sys,
        outputmap,
        predictive_residual_data_path,
    )
    first_residual_sample = predictive_residual_data[1]
    x_residual, y_ref_residual, y_nom_residual, u_residual = first_residual_sample
    residual_train_iter = ResidualQuadcopterBatchIterator(
        predictive_residual_data;
        batch_size=residual_train_batch_size,
        num_batches=residual_train_num_batches,
        rng=MersenneTwister(seed),
    )
    residual_train_batch, _ = iterate(residual_train_iter)
    x_residual_train, y_ref_residual_train, y_nom_residual_train, u_residual_train = residual_train_batch

    state_residual_model = TrackingNet(trained_nominal_net, residualnet(models.state_residual))
    predictive_residual_model = TrackingNet(trained_nominal_net, residualnet(models.predictive))
    predictive_gain_model = TrackingNet(trained_nominal_net, residualnet(models.predictive_gain))

    state_residual_checkpoint = residual_checkpoint_file(seed, :state_residual; predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)
    predictive_residual_checkpoint = residual_checkpoint_file(seed, :predictive_residual; predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)
    predictive_gain_checkpoint = residual_checkpoint_file(seed, :predictive_gain_residual; predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)

    state_residual_model, state_residual_history = load_or_train_residual!(
        state_residual_model,
        residual_train_iter,
        state_residual_checkpoint;
        epochs=residual_epochs,
        loss_scale=control_loss_scale,
        opt=training_opt,
    )
    predictive_residual_model, predictive_residual_history = load_or_train_residual!(
        predictive_residual_model,
        residual_train_iter,
        predictive_residual_checkpoint;
        epochs=residual_epochs,
        loss_scale=control_loss_scale,
        opt=training_opt,
    )
    predictive_gain_model, predictive_gain_history = load_or_train_residual!(
        predictive_gain_model,
        residual_train_iter,
        predictive_gain_checkpoint;
        epochs=residual_epochs,
        loss_scale=control_loss_scale,
        opt=training_opt,
        aux_reg_lambda=predictive_gain_aux_reg_lambda,
    )

    evaluation_models = (
        nominal=trained_nominal_net,
        state_residual=state_residual_model,
        predictive_residual=predictive_residual_model,
        predictive_gain=predictive_gain_model,
    )
    tracking_results_path = tracking_results_file(seed, length(evaluation_indices); predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)
    tracking_results = load_or_evaluate_tracking_results(
        seed,
        evaluation_models,
        rollouts,
        train_indices,
        test_indices,
        evaluation_indices,
        sys,
        outputmap,
        tracking_results_path;
        truncation_penalty=1000.0,
    )
    tracking_summaries = summarize_tracking_results(tracking_results)
    initial_control_timing_path = initial_control_timing_results_file(seed, length(evaluation_indices); predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)
    initial_control_timing_results = load_or_evaluate_initial_control_timings(
        seed,
        evaluation_models,
        rollouts,
        train_indices,
        test_indices,
        evaluation_indices,
        sys,
        outputmap,
        initial_control_timing_path,
    )
    initial_control_timing_summaries = summarize_initial_control_timings(initial_control_timing_results)

    println("quadcopter system dims: nx=$(sys.nx), nu=$(sys.nu), nw=$(sys.nw)")
    println("loaded rollouts: ", summary.n_rollouts)
    println("state dimension in data: ", summary.state_dim)
    println("control dimension in data: ", summary.control_dim)
    println("tracked output dimension: ", summary.output_dim)
    println("state horizon min/median/max: ", (summary.state_horizon_min, summary.state_horizon_median, summary.state_horizon_max))
    println("input horizon min/median/max: ", (summary.input_horizon_min, summary.input_horizon_median, summary.input_horizon_max))
    println("tau: ", tau)
    println("dt: ", dt)
    println("seed: ", seed)
    println("train fraction: ", train_fraction)
    println("training rollouts: ", length(train_rollouts))
    println("held-out test rollouts: ", length(test_indices))
    println("nominal max horizon: ", nominal_max_horizon)
    println("nominal batch size: ", nominal_batch_size)
    println("nominal iterator batches per epoch: ", length(nominal_iter))
    println("nominal epochs: ", nominal_epochs)
    println("held-out evaluation rollouts: ", length(evaluation_indices))
    println("residual collection max horizon: ", residual_collect_max_horizon)
    println("residual collection batch size: ", residual_collect_batch_size)
    println("residual collection batches: ", residual_collect_num_batches)
    println("residual training batch size: ", residual_train_batch_size)
    println("residual training iterator batches per epoch: ", length(residual_train_iter))
    println("residual epochs: ", residual_epochs)
    println("control loss scale: ", control_loss_scale)
    println("optimizer: Adam(1f-3)")
    println("nominal checkpoint: ", nominal_checkpoint)
    println("predictive residual data path: ", predictive_residual_data_path)
    println("state residual checkpoint: ", state_residual_checkpoint)
    println("predictive residual checkpoint: ", predictive_residual_checkpoint)
    println("predictive gain checkpoint: ", predictive_gain_checkpoint)
    println("predictive gain error feature dim: ", predictive_gain_error_feature_dim)
    println("predictive gain gain-matrix regularization lambda: ", predictive_gain_aux_reg_lambda)
    println("held-out evaluation results file: ", tracking_results_path)
    println("held-out initial control timing file: ", initial_control_timing_path)
    println("first rollout initial state: ", rollouts[1].state_trajectory[:, 1])
    println("first rollout initial output: ", outputmap(rollouts[1].state_trajectory[:, 1]))
    println("first rollout first control: ", rollouts[1].input_signal[:, 1])
    println("train rollout indices (first 10): ", train_indices[1:min(10, length(train_indices))])
    println("test rollout indices (first 10): ", test_indices[1:min(10, length(test_indices))])
    println("held-out evaluation rollout indices (first 20): ", tracking_results.evaluated_test_indices[1:min(20, length(tracking_results.evaluated_test_indices))])
    println("held-out evaluation timing (seconds): ", tracking_results.evaluation.timings)
    println("first nominal batch shapes: x_0=$(size(x_batch)), y_ref=$(size(y_ref_batch)), u_true=$(size(u_batch))")
    println("predictive residual samples collected: ", length(predictive_residual_data))
    println("first predictive residual sample shapes: x_0=$(size(x_residual)), y_ref=$(size(y_ref_residual)), y_nom=$(size(y_nom_residual)), u_true=$(size(u_residual))")
    println("first residual training batch shapes: x_0=$(size(x_residual_train)), y_ref=$(size(y_ref_residual_train)), y_nom=$(size(y_nom_residual_train)), u_true=$(size(u_residual_train))")
    println("trained nominal network type: ", typeof(trained_nominal_net))
    !isnothing(nominal_history) && println("nominal loss history: ", nominal_history.nominal)
    !isnothing(state_residual_history) && println("state residual loss history: ", state_residual_history.residual)
    !isnothing(predictive_residual_history) && println("predictive residual loss history: ", predictive_residual_history.residual)
    !isnothing(predictive_gain_history) && println("predictive gain residual loss history: ", predictive_gain_history.residual)

    for name in propertynames(first(tracking_results.evaluation.cases).predictions)
        model_summary = tracking_summaries[name]
        println("$(name) tracking median error: ", model_summary.median_error)
        println("$(name) tracking truncations: ", model_summary.truncations)
        println("$(name) tracking completions: ", model_summary.complete)
        println("$(name) tracking errors (first 10): ", model_summary.errors[1:min(10, length(model_summary.errors))])
        println("$(name) tracking predicted horizons (first 10): ", model_summary.horizons_pred[1:min(10, length(model_summary.horizons_pred))])
    end

    for name in propertynames(first(initial_control_timing_results.initial_control_timing.cases).timings)
        timing_summary = initial_control_timing_summaries[name]
        println("$(name) initial control mean time (ms): ", 1000 * timing_summary.mean_seconds)
        println("$(name) initial control median time (ms): ", 1000 * timing_summary.median_seconds)
        println("$(name) initial control lower/upper quartile time (ms): ", (1000 * timing_summary.lower_quartile_seconds, 1000 * timing_summary.upper_quartile_seconds))
        println("$(name) initial control timed cases: ", timing_summary.n_cases)
    end

    for result in matching
        println("rollout $(result.index) replay state rmse: ", result.state_rmse)
        println("rollout $(result.index) replay state max error: ", result.state_max)
        println("rollout $(result.index) replay output rmse: ", result.output_rmse)
        println("rollout $(result.index) replay output max error: ", result.output_max)
        println("rollout $(result.index) state/input horizon: ", (result.state_horizon, result.input_horizon))
    end

    return (
        config=(
            seed=seed,
            train_fraction=train_fraction,
            n_eval=n_eval,
            predictive_gain_error_feature_dim=predictive_gain_error_feature_dim,
            predictive_gain_aux_reg_lambda=predictive_gain_aux_reg_lambda,
        ),
        tracking_results=tracking_results,
        tracking_summaries=tracking_summaries,
        initial_control_timing_results=initial_control_timing_results,
        initial_control_timing_summaries=initial_control_timing_summaries,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
