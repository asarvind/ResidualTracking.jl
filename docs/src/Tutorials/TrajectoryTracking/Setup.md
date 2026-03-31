# Setup

This page assumes you already have a local copy of `ResidualTracking.jl`. Let `<package-root>` denote the root of that checkout.

## Instantiate the package

If your shell is already in `<package-root>`:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Otherwise:

```bash
julia --project=/path/to/ResidualTracking.jl -e 'using Pkg; Pkg.instantiate()'
```

## Build the docs

```bash
julia --project=docs docs/make.jl
```

Open:

```text
docs/build/index.html
```

## Tutorial entry points

- `examples/trajectorytracking/car/car_tracking.jl`
- `examples/trajectorytracking/robotarm/robotarm_tracking.jl`
- `examples/trajectorytracking/quadcopter/quadcopter_tracking.jl`

Each script prints the expected dataset path and download URL if the corresponding tutorial data file is missing.
