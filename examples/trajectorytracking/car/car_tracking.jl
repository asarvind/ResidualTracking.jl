using Dates
using Flux
using JLD2
using LazySets: Hyperrectangle, low, high
using LinearAlgebra
using Logging
using Random
using Statistics
using ResidualTracking
using ResidualTracking.TrajectoryTracking
using ResidualTracking.TrajectoryTracking.Prediction: collectresidualdata, predicttrajectory, _current_tracking_control
using ResidualTracking.TrajectoryTracking.Training: train!

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const DATA_DIR = joinpath(REPO_ROOT, "examples", "data", "trajectorytracking", "car")
const DATA_FILE = joinpath(DATA_DIR, "car_tracking_data.jld2")
const CACHE_DIR = joinpath(DATA_DIR, "cache")
const DOWNLOAD_URL = "https://drive.google.com/uc?export=download&id=12yyHvVRNr_1gBt6Gf4gMkVgmRmmG2zoM"

include(joinpath(REPO_ROOT, "examples", "controlsystems", "singlecar", "SingleCar.jl"))
include(joinpath(@__DIR__, "car_nominal_iterator.jl"))
include(joinpath(@__DIR__, "car_residual_iterator.jl"))
using .SingleCar

# Build the discrete single-car control system used in the tutorial. The tracked
# output is the 2D position extracted from the full 7D state.
function build_system()
    sys = SingleCar.system(
        0.25;    # discrete sampling period tau in seconds
        dt=0.01, # forward-Euler integration substep
    )
    outputmap = x -> x[1:2]
    return sys, outputmap
end

# Build the experiment models with shared architecture settings so that the
# baseline and retained residual variants can be trained and compared separately.
function build_tracking_networks(seed::Integer; predictive_gain_error_feature_dim::Integer=3)
    state_dim = 7
    output_dim = 2
    control_dim = 2
    d_model = 128
    n_heads = 1
    t_depth = 2
    common_kwargs = (
        nominal_head_hidden=128,
        residual_head_hidden=128,
        head_activation=Flux.gelu,
        d_ff=256,
        max_len=32,
    )

    nominal = TrackingNet(
        state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
        use_residual=false,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )
    state_residual = TrackingNet(
        state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
        residual_type=StateResidualNet,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )
    predictive = TrackingNet(
        state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
        residual_type=PredictiveResidualNet,
        rng=MersenneTwister(seed),
        common_kwargs...,
    )
    predictive_gain = TrackingNet(
        state_dim, output_dim, control_dim, d_model, n_heads, t_depth;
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

# Return the expected tutorial data file path if it exists. Otherwise, print setup
# instructions and stop early without failing interactively.
function ensure_data_file(path::AbstractString=DATA_FILE)
    if isfile(path)
        return path
    end

    println("Car tutorial data not found.")
    println("Expected file:")
    println("  " * path)
    println()
    println("Download:")
    println("  " * DOWNLOAD_URL)
    println()
    println("Then rerun:")
    println("  julia --project=. examples/trajectorytracking/car/car_tracking.jl")
    return nothing
end

# Print the paths used by the reference script once the data file is available.
function print_paths(data_file::AbstractString)
    println("timestamp: " * string(now()))
    println("repo root: " * REPO_ROOT)
    println("data file: " * data_file)
    println("cache dir: " * CACHE_DIR)
end

# Store checkpoints with the seed in the filename so different tutorial runs remain
# separated cleanly. Predictive residual artifacts use a `Nominal` stem because the
# cached predictive data now stores the nominal future output rollout `y_nom`.
nominal_checkpoint_file(seed::Integer) = joinpath(CACHE_DIR, "CarNominalNetSeed$(seed).jld2")
predictive_nominal_data_file(seed::Integer) = joinpath(CACHE_DIR, "CarPredictiveResidualNominalDataSeed$(seed).jld2")
tracking_results_file(seed::Integer, n_eval::Integer; predictive_gain_error_feature_dim::Integer=3) =
    joinpath(CACHE_DIR, "CarHeldoutTrackingResultsPredictiveGainRegularizedDim$(predictive_gain_error_feature_dim)Seed$(seed)N$(n_eval).jld2")
initial_control_timing_results_file(seed::Integer, n_eval::Integer; predictive_gain_error_feature_dim::Integer=3) =
    joinpath(CACHE_DIR, "CarHeldoutInitialControlTimingsPredictiveGainRegularizedDim$(predictive_gain_error_feature_dim)Seed$(seed)N$(n_eval).jld2")

function residual_checkpoint_file(seed::Integer, mode::Symbol; predictive_gain_error_feature_dim::Integer=3)
    stem = if mode === :state_residual
        "CarStateResidualNet"
    elseif mode === :predictive_residual
        "CarPredictiveResidualNominalNet"
    elseif mode === :predictive_gain_residual
        "CarPredictiveGainResidualNominalNetErrorDim$(predictive_gain_error_feature_dim)"
    else
        throw(ArgumentError("unsupported residual checkpoint mode: $(mode)"))
    end
    return joinpath(CACHE_DIR, "$(stem)Seed$(seed).jld2")
end

# Residual-data collection and evaluation stop when the rollout leaves the admissible
# operating set. Position is left effectively unbounded by using a very large box,
# while steering, velocity, yaw, yaw rate, and slip angle use physically meaningful
# bounds for the car example.
function residual_collection_bounds()
    return Hyperrectangle(
        low=Float32[-1000, -1000, -1.0, 2.0, -1.0, -1.0, -0.2],
        high=Float32[1000, 1000, 1.0, 20.0, 1.0, 1.0, 0.2],
    )
end

# Train the nominal branch unless a saved checkpoint already exists. If the file is
# present, load it and skip training entirely.
function load_or_train_nominal!(nominal_training_model::TrackingNet, nominal_iter, checkpoint_path::AbstractString;
                                epochs::Integer=4,
                                loss_scale::AbstractVector{<:Real}=Float32[1, 1],
                                opt=Flux.Adam())
    trained_nominal_net = nominalnet(nominal_training_model)

    if isfile(checkpoint_path)
        @warn "Nominal checkpoint already exists; skipping nominal training and loading saved weights." checkpoint_path
        model_state = JLD2.load(checkpoint_path, "model_state")
        Flux.loadmodel!(trained_nominal_net, model_state)
        return trained_nominal_net, nothing
    end

    # Train only the common nominal branch on (x_0, y_ref) -> u_true supervision.
    # Any residual branch carried by the wrapper is left untouched in this stage.
    _, history = train!(
        nominal_training_model,
        nominal_iter;
        epochs=epochs,
        loss_scale=loss_scale,
        mode=:nominal,
        opt=opt,
    )
    model_state = Flux.state(trained_nominal_net)
    JLD2.jldsave(checkpoint_path; model_state)
    println("saved nominal checkpoint: " * checkpoint_path)
    return trained_nominal_net, history
end

# Collect predictive residual data from the trained nominal controller unless a saved
# file already exists. The saved object is a Vector of iterator items of the form
# `(x_0, y_ref, y_nom, u_true)`, where `y_nom` is the surviving nominal rollout.
# The predictive auxiliary error `e_pred = y_ref - y_nom` is derived later during
# residual training and evaluation. For the car tutorial we use `batch_size = 1` during
# collection so each rollout can truncate independently when it leaves the admissible
# state bounds.
function load_or_collect_residual_data(
    trained_nominal_net::NominalTrackingNet,
    residual_collect_iter,
    sys,
    outputmap::Function,
    residual_data_path::AbstractString,
    bounds::Hyperrectangle,
)
    if isfile(residual_data_path)
        @warn "Predictive residual data file already exists; skipping collection and loading saved batches." residual_data_path
        return JLD2.load(residual_data_path, "residual_data")
    end

    residual_data = @time collectresidualdata(
        residual_collect_iter,
        trained_nominal_net,
        sys,
        outputmap;
        bounds=bounds,
    )
    JLD2.jldsave(residual_data_path; residual_data)
    println("saved predictive residual data: " * residual_data_path)
    @warn "Reloading predictive residual data from the saved file so downstream stages always use the cached artifact." residual_data_path
    return JLD2.load(residual_data_path, "residual_data")
end

# Train only the residual branch for one tracking-network variant unless a checkpoint
# already exists for that specific residual mode and seed.
function load_or_train_residual!(
    residual_model::TrackingNet,
    residual_iter,
    checkpoint_path::AbstractString;
    epochs::Integer=1,
    loss_scale::AbstractVector{<:Real}=Float32[1, 1],
    opt=Flux.Adam(),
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

# Shuffle the rollout indices reproducibly with the experiment seed, then use a
# rollout-level train/test split so that training windows and held-out evaluation
# trajectories never come from the same stored rollout.
function split_rollout_indices(n_rollouts::Integer, seed::Integer; train_fraction::Real=0.8)
    0 < train_fraction < 1 || throw(ArgumentError("train_fraction must lie strictly between 0 and 1"))
    perm = randperm(MersenneTwister(seed), n_rollouts)
    n_train = floor(Int, train_fraction * n_rollouts)
    0 < n_train < n_rollouts || throw(ArgumentError("train_fraction produced an empty train or test split"))
    return perm[1:n_train], perm[n_train+1:end]
end

# Select a reproducible held-out evaluation subset from the test split. The test
# indices are already shuffled by `split_rollout_indices`, so taking the first
# `n_eval` entries preserves that seeded randomization.
function select_evaluation_indices(test_indices::AbstractVector{<:Integer}, n_eval::Integer)
    n_eval > 0 || throw(ArgumentError("n_eval must be positive"))
    n_eval <= length(test_indices) || throw(ArgumentError("requested $(n_eval) evaluation rollouts, but only $(length(test_indices)) are available in the test split"))
    return collect(test_indices[1:n_eval])
end

# Roll out one model from the stored initial state along the stored output reference and
# return the predicted output trajectory together with the evaluation time.
function predicted_output_trajectory(
    model,
    x_0::AbstractVector{<:Real},
    y_ref::AbstractMatrix{<:Real},
    sys,
    outputmap::Function,
    bounds::Hyperrectangle,
)
    local y_pred
    elapsed_seconds = @elapsed begin
        _, y_pred, _ = predicttrajectory(
            model,
            sys,
            outputmap,
            x_0,
            y_ref;
            bounds=bounds,
        )
    end
    return y_pred, elapsed_seconds
end

function timed_initial_control_input(
    model::NominalTrackingNet,
    x_0::AbstractVector{<:Real},
    y_ref::AbstractMatrix{<:Real},
    sys,
    outputmap::Function,
    bounds::Hyperrectangle,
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
    bounds::Hyperrectangle,
)
    t_start = time_ns()
    u = _current_tracking_control(model, sys, outputmap, x_0, y_ref; bounds=bounds)
    elapsed_seconds = (time_ns() - t_start) / 1e9
    return u, elapsed_seconds
end

# Convert a stored predicted output trajectory into the scalar worst-case tracking
# metric used throughout the tutorial.
function tracking_accuracy_metric(
    y_ref::AbstractMatrix{<:Real},
    y_pred::AbstractMatrix{<:Real};
    truncation_penalty::Real=1000.0,
)
    horizon_ref = size(y_ref, 2)
    horizon_pred = size(y_pred, 2)
    truncated = horizon_pred < horizon_ref

    if truncated
        return (
            error=Float64(truncation_penalty),
            truncated=true,
            horizon_ref=horizon_ref,
            horizon_pred=horizon_pred,
        )
    end

    step_errors = [norm(y_pred[:, k] - y_ref[:, k]) for k in 1:horizon_ref]
    error = maximum(step_errors)
    return (
        error=Float64(error),
        truncated=false,
        horizon_ref=horizon_ref,
        horizon_pred=horizon_pred,
    )
end

# Evaluate all trained models on the same held-out rollouts and store the
# complete predicted output trajectories so later analysis and plotting can reuse the
# cached artifact directly.
function evaluate_tracking_models(
    models::NamedTuple,
    evaluation_indices::AbstractVector{<:Integer},
    rollouts,
    sys,
    outputmap::Function,
    bounds::Hyperrectangle;
    truncation_penalty::Real=1000.0,
)
    timings = Dict(name => 0.0 for name in keys(models))
    cases = Vector{Any}(undef, length(evaluation_indices))
    model_names = Tuple(keys(models))

    total_elapsed_seconds = @elapsed begin
        for (case_idx, rollout_index) in pairs(evaluation_indices)
            rollout = rollouts[rollout_index]
            x_0 = Float32.(rollout.state_trajectory[1:7, 1])
            y_ref = Float32.(rollout.state_trajectory[1:2, :])
            predictions = NamedTuple()
            for name in model_names
                y_pred, elapsed = predicted_output_trajectory(getfield(models, name), x_0, y_ref, sys, outputmap, bounds)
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
    bounds::Hyperrectangle,
)
    model_names = Tuple(keys(models))
    first_rollout = rollouts[evaluation_indices[1]]
    x_0_warmup = Float32.(first_rollout.state_trajectory[1:7, 1])
    y_ref_warmup = Float32.(first_rollout.state_trajectory[1:2, :])
    for name in model_names
        timed_initial_control_input(getfield(models, name), x_0_warmup, y_ref_warmup, sys, outputmap, bounds)
    end

    per_model_seconds = Dict(name => Float64[] for name in model_names)
    cases = Vector{Any}(undef, length(evaluation_indices))
    total_elapsed_seconds = @elapsed begin
        for (case_idx, rollout_index) in pairs(evaluation_indices)
            rollout = rollouts[rollout_index]
            x_0 = Float32.(rollout.state_trajectory[1:7, 1])
            y_ref = Float32.(rollout.state_trajectory[1:2, :])
            case_timings = NamedTuple()
            for name in model_names
                _, elapsed_seconds = timed_initial_control_input(getfield(models, name), x_0, y_ref, sys, outputmap, bounds)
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
    bounds::Hyperrectangle,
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
        bounds=(low=low(bounds), high=high(bounds)),
        evaluation=evaluate_tracking_models(
            models,
            evaluation_indices,
            rollouts,
            sys,
            outputmap,
            bounds;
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
    bounds::Hyperrectangle,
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
        bounds=(low=low(bounds), high=high(bounds)),
        initial_control_timing=evaluate_initial_control_timings(
            models,
            evaluation_indices,
            rollouts,
            sys,
            outputmap,
            bounds,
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
            tracking_accuracy_metric(case.y_ref, getfield(case.predictions, name))
            for case in results.evaluation.cases
        ]
        errors = Float64[m.error for m in metrics]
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
    predictive_gain_aux_reg_lambda::Real=1f-2,
)
    mkpath(CACHE_DIR)
    data_file = ensure_data_file()
    isnothing(data_file) && return nothing

    print_paths(data_file)

    sys, outputmap = build_system()
    training_opt = Flux.Adam(1f-3)
    models = build_tracking_networks(seed; predictive_gain_error_feature_dim=predictive_gain_error_feature_dim)
    # Train the common nominal branch through one chosen wrapper model. This can
    # be switched to any of the other three models because the nominal branch
    # architecture is shared across all four retained variants:
    # models.state_residual, models.predictive, or models.predictive_gain.
    nominal_training_model = models.nominal
    # `rollouts` is a Julia Vector loaded from the car JLD2 file. It is a container
    # of rollout samples; each element is a named tuple containing an augmented
    # `state_trajectory` and the corresponding applied 2D `input_signal`.
    rollouts = load_car_rollouts(data_file)
    train_indices, test_indices = split_rollout_indices(length(rollouts), seed; train_fraction=train_fraction)
    train_rollouts = rollouts[train_indices]
    evaluation_indices = select_evaluation_indices(test_indices, min(n_eval, length(test_indices)))
    # Build the nominal-training iterator:
    # - `max_horizon` bounds the sampled reference-window length,
    # - `batch_size` is the number of training samples per batch,
    # - `num_batches` fixes the number of batches in one epoch,
    #   here chosen to give roughly one broad pass over the nominal samples,
    # - `steering_threshold` defines the steering-biased `:turn` pool,
    # - `rng` keeps the iterator sampling reproducible across runs.
    nominal_iter = NominalCarBatchIterator(
        train_rollouts;
        max_horizon=20,
        batch_size=16,
        num_batches=7500,
        steering_threshold=0.09,
        rng=MersenneTwister(seed),
    )
    nominal_checkpoint = nominal_checkpoint_file(seed)
    control_loss_scale = Float32[1, 1]
    (uniform_batch, next_state) = iterate(nominal_iter)
    turn_batch, _ = iterate(nominal_iter, next_state)
    x_batch, y_ref_batch, u_batch = uniform_batch
    x_turn, y_ref_turn, u_turn = turn_batch
    trained_nominal_net, nominal_history = load_or_train_nominal!(
        nominal_training_model,
        nominal_iter,
        nominal_checkpoint;
        epochs=4,
        loss_scale=control_loss_scale,
        opt=training_opt,
    )
    residual_collect_iter = NominalCarBatchIterator(
        train_rollouts;
        max_horizon=20,
        batch_size=1,
        num_batches=120000,
        steering_threshold=0.09,
        rng=MersenneTwister(seed),
    )
    collection_bounds = residual_collection_bounds()
    predictive_residual_data_path = predictive_nominal_data_file(seed)
    predictive_residual_data = load_or_collect_residual_data(
        trained_nominal_net,
        residual_collect_iter,
        sys,
        outputmap,
        predictive_residual_data_path,
        collection_bounds,
    )
    first_residual_batch = predictive_residual_data[1]
    x_residual, y_ref_residual, y_nom_residual, u_residual = first_residual_batch
    residual_train_iter = ResidualCarBatchIterator(
        predictive_residual_data;
        batch_size=16,
        num_batches=7500,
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
        epochs=4,
        loss_scale=control_loss_scale,
        opt=training_opt,
    )
    predictive_residual_model, predictive_residual_history = load_or_train_residual!(
        predictive_residual_model,
        residual_train_iter,
        predictive_residual_checkpoint;
        epochs=4,
        loss_scale=control_loss_scale,
        opt=training_opt,
    )
    predictive_gain_model, predictive_gain_history = load_or_train_residual!(
        predictive_gain_model,
        residual_train_iter,
        predictive_gain_checkpoint;
        epochs=4,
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
        collection_bounds,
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
        collection_bounds,
        initial_control_timing_path,
    )
    initial_control_timing_summaries = summarize_initial_control_timings(initial_control_timing_results)

    println("system dims: nx=$(sys.nx), nu=$(sys.nu), nw=$(sys.nw)")
    println("tracking output dim: ", length(outputmap(zeros(7))))
    println("nominal residual branch: ", typeof(models.nominal.residual))
    println("state residual branch: ", typeof(models.state_residual.residual))
    println("predictive residual branch: ", typeof(models.predictive.residual))
    println("predictive gain residual branch: ", typeof(models.predictive_gain.residual))
    println("nominal training model residual branch: ", typeof(residualnet(nominal_training_model)))
    println("trained nominal net type: ", typeof(trained_nominal_net))
    println("loaded rollouts: ", length(rollouts))
    println("training rollouts: ", length(train_rollouts))
    println("held-out test rollouts: ", length(test_indices))
    println("nominal iterator batches per epoch: ", length(nominal_iter))
    println("nominal checkpoint file: ", nominal_checkpoint)
    println("nominal loss scale: ", control_loss_scale)
    println("predictive residual batches collected: ", length(predictive_residual_data))
    println("predictive residual data file: ", predictive_residual_data_path)
    println("predictive residual state bounds: ", collection_bounds)
    println("residual training iterator batches per epoch: ", length(residual_train_iter))
    println("state residual checkpoint file: ", state_residual_checkpoint)
    println("predictive residual checkpoint file: ", predictive_residual_checkpoint)
    println("predictive gain residual checkpoint file: ", predictive_gain_checkpoint)
    println("predictive gain error feature dim: ", predictive_gain_error_feature_dim)
    println("predictive gain gain-matrix regularization lambda: ", predictive_gain_aux_reg_lambda)
    println("held-out evaluation results file: ", tracking_results_path)
    println("held-out initial control timing file: ", initial_control_timing_path)
    println("train rollout indices (first 10): ", train_indices[1:min(10, length(train_indices))])
    println("test rollout indices (first 10): ", test_indices[1:min(10, length(test_indices))])
    println("held-out evaluation rollout indices (first 20): ", tracking_results.evaluated_test_indices[1:min(20, length(tracking_results.evaluated_test_indices))])
    println("held-out evaluation timing (seconds): ", tracking_results.evaluation.timings)
    println("first uniform batch shapes: x_0=$(size(x_batch)), y_ref=$(size(y_ref_batch)), u_true=$(size(u_batch))")
    println("first turn batch shapes: x_0=$(size(x_turn)), y_ref=$(size(y_ref_turn)), u_true=$(size(u_turn))")
    println("first predictive residual batch shapes: x_0=$(size(x_residual)), y_ref=$(size(y_ref_residual)), y_nom=$(size(y_nom_residual)), u_true=$(size(u_residual))")
    println("first residual training batch shapes: x_0=$(size(x_residual_train)), y_ref=$(size(y_ref_residual_train)), y_nom=$(size(y_nom_residual_train)), u_true=$(size(u_residual_train))")
    !isnothing(nominal_history) && println("nominal loss history: ", nominal_history.nominal)
    !isnothing(state_residual_history) && println("state residual loss history: ", state_residual_history.residual)
    !isnothing(predictive_residual_history) && println("predictive residual loss history: ", predictive_residual_history.residual)
    !isnothing(predictive_gain_history) && println("predictive gain residual loss history: ", predictive_gain_history.residual)
    for name in propertynames(first(tracking_results.evaluation.cases).predictions)
        summary = tracking_summaries[name]
        println("$(name) tracking median error: ", summary.median_error)
        println("$(name) tracking truncations: ", summary.truncations)
        println("$(name) tracking completions: ", summary.complete)
        println("$(name) tracking errors (first 10): ", summary.errors[1:min(10, length(summary.errors))])
        println("$(name) tracking predicted horizons (first 10): ", summary.horizons_pred[1:min(10, length(summary.horizons_pred))])
    end
    for name in propertynames(first(initial_control_timing_results.initial_control_timing.cases).timings)
        timing_summary = initial_control_timing_summaries[name]
        println("$(name) initial control mean time (ms): ", 1000 * timing_summary.mean_seconds)
        println("$(name) initial control median time (ms): ", 1000 * timing_summary.median_seconds)
        println("$(name) initial control lower/upper quartile time (ms): ", (1000 * timing_summary.lower_quartile_seconds, 1000 * timing_summary.upper_quartile_seconds))
        println("$(name) initial control timed cases: ", timing_summary.n_cases)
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
