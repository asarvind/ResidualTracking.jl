# ResidualTracking.jl

`ResidualTracking.jl` is a compact public Julia package for learning neural-network residual controllers for nonlinear trajectory tracking.

The repository contains:
- the trajectory-tracking package code
- reference tutorials for car, robot arm, and quadcopter systems
- local docs that explain the package and tutorial workflows

## Quick start

Instantiate the package environment:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Build the documentation locally:

```bash
julia --project=docs docs/make.jl
```

Then open:

```text
docs/build/index.html
```

## Tutorials

Reference scripts:
- `examples/trajectorytracking/car/car_tracking.jl`
- `examples/trajectorytracking/robotarm/robotarm_tracking.jl`
- `examples/trajectorytracking/quadcopter/quadcopter_tracking.jl`

Each tutorial page in the docs explains:
- the expected dataset location
- the model and iterator setup
- the cached artifacts reused on reruns

The fastest way to read the workflow is:
1. build the docs
2. start from `docs/build/index.html`
3. open the trajectory-tracking tutorial pages

## Data

The tutorial datasets are not committed here. Each tutorial script prints the expected download path and URL if the dataset is missing.
