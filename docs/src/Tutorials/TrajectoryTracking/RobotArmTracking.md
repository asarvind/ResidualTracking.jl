# Robot Arm Tracking

## Data and setup

The robot-arm tutorial uses the same rollout dataset as the ICML robot-arm experiments,
but downloads it into the tutorial data directory just like the car tutorial.

Expected file:

- `examples/data/trajectorytracking/robotarm/robotarm_tracking_data.jld2`

Download link:

- <https://drive.google.com/uc?export=download&id=11bGH9c5TCkylYp3gs3MlT4u7U6mkJvZG>

The reference script is:

- `examples/trajectorytracking/robotarm/robotarm_tracking.jl`

## System architecture

The stored dataset contains the full 14D state used in the original robot-arm
collection pipeline, including the moving-box coordinates. For this tutorial we strip the
state down to the arm coordinates only:

- `x = [q1, q2, q3, qd1, qd2, qd3]`

so the tracking controller uses:

- `state_dim = 6`
- `output_dim = 2`
- `control_dim = 3`

The discrete system and output map are defined in:

- `examples/controlsystems/robotarm/RobotArm3DOF.jl`

The output is the 2D end-effector position obtained by forward kinematics. The tutorial
uses the same timing as the stored data:

- sampling period `tau = 0.1`
- integration step `dt = 0.1`

```julia
using ResidualTracking

include(joinpath(pkgdir(ResidualTracking), "examples", "controlsystems", "robotarm", "RobotArm3DOF.jl"))
using .RobotArm3DOF

sys = RobotArm3DOF.system(0.1; dt=0.1)
outputmap = RobotArm3DOF.outputmap
```

The stripped discrete system matches the stored trajectories essentially exactly; the
reference script checks several rollouts and reports replay errors on the order of
`1e-8` in end-effector space.

## Tracking network architecture

The tutorial keeps the same four retained model families as the cleaned car tutorial:

- nominal only
- state residual
- predictive residual
- predictive gain residual

```julia
using Random
using Flux
using ResidualTracking.TrajectoryTracking

seed = 1
state_dim = 6
output_dim = 2
control_dim = 3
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

nominal_net = TrackingNet(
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

state_residual_net = TrackingNet(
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

predictive_residual_net = TrackingNet(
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

predictive_gain_net = TrackingNet(
    state_dim,
    output_dim,
    control_dim,
    d_model,
    n_heads,
    t_depth;
    residual_type=PredictiveGainResidualNet,
    error_feature_dim=3,
    rng=MersenneTwister(seed),
    common_kwargs...,
)
```

## Train/test split

As in the car tutorial, we split once at the rollout level after a seeded shuffle, so
sampled windows from one stored rollout never appear in both training and held-out
testing.

The reference run uses:

- `seed = 1`
- `train_fraction = 0.8`

which yields:

- `2556` training rollouts
- `640` held-out test rollouts

```julia
rollouts = load_robotarm_rollouts(data_file)
train_indices, test_indices = split_rollout_indices(length(rollouts), seed; train_fraction=0.8)
train_rollouts = rollouts[train_indices]
```

## Nominal data iterator

The nominal iterator is implemented in:

- `examples/trajectorytracking/robotarm/robotarm_nominal_iterator.jl`

and documented in:

- [`Robot Arm Nominal Data Iterator`](RobotArmNominalDataIterator.md)

The reference configuration is:

```julia
nominal_iter = NominalRobotArmBatchIterator(
    train_rollouts;
    max_horizon=20,
    batch_size=16,
    num_batches=3000,
    rng=MersenneTwister(seed),
)
```

## Nominal checkpoint and training

The nominal branch is trained first and saved separately:

- checkpoint: `examples/data/trajectorytracking/robotarm/cache/RobotArmNominalNetSeed1.jld2`

The tutorial keeps the control loss unweighted and uses the same optimizer across all
stages:

- `control_loss_scale = Float32[1, 1, 1]`
- `training_opt = Flux.Adam(1f-3)`

```julia
nominal_checkpoint = joinpath(CACHE_DIR, "RobotArmNominalNetSeed$(seed).jld2")
control_loss_scale = Float32[1, 1, 1]
training_opt = Flux.Adam(1f-3)
trained_nominal_net = nominalnet(nominal_net)

if isfile(nominal_checkpoint)
    @warn "Nominal checkpoint already exists; skipping nominal training and loading saved weights." nominal_checkpoint
    model_state = JLD2.load(nominal_checkpoint, "model_state")
    Flux.loadmodel!(trained_nominal_net, model_state)
else
    _, nominal_history = train!(
        nominal_net,
        nominal_iter;
        epochs=4,
        loss_scale=control_loss_scale,
        mode=:nominal,
        opt=training_opt,
    )

    jldsave(nominal_checkpoint; model_state=Flux.state(trained_nominal_net))
end
```

In the reference run, the nominal history was:

- `0.4777`
- `0.4332`
- `0.4547`
- `0.4566`

The nominal model is not the main result in this tutorial; it is the shared base branch
for the residual variants.

As in the car tutorial, rerunning the script reuses the saved checkpoint and skips
nominal retraining.

## Predictive residual data collection

After nominal training, we collect predictive residual samples from the nominal
controller on the rollout-level training split only. Each cached sample has the form:

- `(x_0, y_ref, y_nom, u_true)`

where `y_nom` is the nominal future output trajectory obtained from closed-loop rollout.
For robot arm we do not use extra state bounds or truncation rules in this tutorial.

The reference collection uses:

- `max_horizon = 20`
- `batch_size = 1`
- `num_batches = 12000`

and saves:

- `examples/data/trajectorytracking/robotarm/cache/RobotArmPredictiveResidualNominalDataSeed1.jld2`

```julia
residual_collect_iter = NominalRobotArmBatchIterator(
    train_rollouts;
    max_horizon=20,
    batch_size=1,
    num_batches=12000,
    rng=MersenneTwister(seed),
)

predictive_residual_data = collectresidualdata(
    residual_collect_iter,
    trained_nominal_net,
    sys,
    outputmap,
)
```

The cached reference run collected `12000` samples in about `19.2` seconds.

Reruns load this cached residual dataset directly.

## Residual data iterator

The residual rebatching logic is implemented in:

- `examples/trajectorytracking/robotarm/robotarm_residual_iterator.jl`

and documented in:

- [`Robot Arm Residual Data Iterator`](RobotArmResidualDataIterator.md)

The reference configuration is:

```julia
residual_train_iter = ResidualRobotArmBatchIterator(
    predictive_residual_data;
    batch_size=16,
    num_batches=750,
    rng=MersenneTwister(seed),
)
```

## Residual model reconstruction and training

All three residual variants reuse the same trained nominal branch:

```julia
state_residual_model = TrackingNet(trained_nominal_net, residualnet(state_residual_net))
predictive_residual_model = TrackingNet(trained_nominal_net, residualnet(predictive_residual_net))
predictive_gain_model = TrackingNet(trained_nominal_net, residualnet(predictive_gain_net))
```

The state and predictive residual models use the same residual-training settings as the
nominal model:

- `epochs = 4`
- `loss_scale = Float32[1, 1, 1]`
- `opt = Flux.Adam(1f-3)`

For the predictive gain model, the tutorial uses the improved gain-matrix regularization
weight:

- `error_feature_dim = 3`
- `aux_reg_lambda = 1f-3`

The cached residual checkpoints are:

- `examples/data/trajectorytracking/robotarm/cache/RobotArmStateResidualNetSeed1.jld2`
- `examples/data/trajectorytracking/robotarm/cache/RobotArmPredictiveResidualNominalNetSeed1.jld2`
- `examples/data/trajectorytracking/robotarm/cache/RobotArmPredictiveGainResidualNominalNetErrorDim3Seed1.jld2`

Residual loss histories from the reference run:

- state residual: `0.5731, 0.4498, 0.4389, 0.4416`
- predictive residual: `0.9179, 0.4393, 0.4079, 0.3884`
- predictive gain: `0.4200, 0.4132, 0.4077, 0.4132`

Reruns load these three residual checkpoints and skip retraining.

## Held-out evaluation and cached results

The tutorial evaluates all four models on the full held-out test split:

- `640` rollouts

and stores the held-out trajectories in:

- `examples/data/trajectorytracking/robotarm/cache/RobotArmHeldoutTrackingResultsPredictiveGainRegularizedDim3Seed1N640.jld2`

Each stored case contains:

- `rollout_index`
- `x_0`
- `y_ref`
- `predictions`, a named tuple containing `y_pred` for each of the four models

The tutorial uses the worst-case end-effector tracking error over time:

- `max_k norm(y_pred[:, k] - y_ref[:, k])`

There are no truncations in the reference run, so all four models complete all `640`
held-out rollouts.

Held-out median errors:

- nominal: `0.5284`
- state residual: `0.5562`
- predictive residual: `0.2027`
- predictive gain: `0.1365`

So the final robot-arm tutorial ranking is:

1. predictive gain
2. predictive residual
3. nominal
4. state residual

The predictive gain model also improves the interquartile range over the predictive
residual model:

- predictive residual: `Q1 = 0.1006`, `median = 0.2027`, `Q3 = 0.3985`
- predictive gain: `Q1 = 0.1009`, `median = 0.1365`, `Q3 = 0.2035`

This is the cleaned tutorial endpoint for the robot-arm example.

Once this held-out results file is present, reruns also skip evaluation and load the
cached trajectories directly.
