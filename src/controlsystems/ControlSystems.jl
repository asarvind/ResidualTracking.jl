module ControlSystems

using LazySets: Hyperrectangle
using Random: AbstractRNG, default_rng

export DiscreteSystem, step, trajectory

"""
    DiscreteSystem(f, nx, nu, nw)

Discrete-time control system with disturbance input.

The wrapped transition map follows:

`x_next = f(x, u, w)`

Positional constructor arguments
- `f::Function`: transition function mapping state, control, and disturbance to next state.
- `nx::Integer`: expected state dimension.
- `nu::Integer`: expected control input dimension.
- `nw::Integer`: expected disturbance input dimension.

# Examples
```@example
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
typeof(sys)
```

```@example
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> [x[1] + 0.1 * (u[1] + w[1]), x[2] + 0.1 * (u[2] + w[2])]
sys = DiscreteSystem(f, 2, 2, 2)
typeof(sys)
```

Call signature
```julia
(sys::DiscreteSystem)(x, u, w)
```

Forward pass: one-step transition from state `x` under control `u` and disturbance `w`.

Positional forward pass arguments
- `sys::DiscreteSystem`: system instance to apply.
- `x::AbstractVector` (or array-like): current state of length `nx`.
- `u::AbstractVector` (or array-like): control input of length `nu`.
- `w::AbstractVector` (or array-like): disturbance input of length `nw`.

Output of forward pass
- `x_next::AbstractVector` (or array-like): next state produced by `f(x, u, w)`.

# Forward pass examples
```@example
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
x = [1.0, 2.0]
u = [0.5, -1.0]
w = [-0.25, 0.75]
x_next = sys(x, u, w)
x_next
```

```@example
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> [x[1] + 0.1 * (u[1] + w[1]), x[2] + 0.1 * (u[2] + w[2])]
sys = DiscreteSystem(f, 2, 2, 2)
x = [0.0, 0.0]
u = [1.0, -1.0]
w = [0.2, 0.1]
x_next = sys(x, u, w)
x_next
```
"""
struct DiscreteSystem{F}
    f::F
    nx::Int
    nu::Int
    nw::Int
end

"""
    step(sys, x, u, w)

Run one discrete transition:

`x_next = f(x, u, w)`
"""
function step(sys::DiscreteSystem, x, u, w)
    return sys.f(x, u, w)
end

"""
    trajectory(sys, x0, U; W=nothing, bounds=nothing, rng=default_rng())

Compute a state trajectory of a discrete-time control system from an initial state and
a sequence of control inputs.

The returned trajectory includes the initial state in the first column. If `bounds` is
provided, rollout stops before the first successor state that leaves the rectangular set,
and the truncated in-bounds trajectory is returned.

Positional arguments
- `sys::DiscreteSystem`: system instance to simulate.
- `x0::AbstractVector{<:Real}`: initial state with length `nx`.
- `U::AbstractMatrix{<:Real}`: control sequence with shape `(nu, T)`.

Keyword arguments
- `W::Union{Nothing, AbstractMatrix{<:Real}, Function}`: disturbance specification.
  If `W` is a matrix, it must have shape `(nw, T)` and column `k` is used at step `k`.
  If `W` is a function, it must have signature `W(k, x, u, rng) -> w`, where `k` is the
  step index, `x` is the current state, `u` is the current control input, `rng` is the
  random number generator passed to `trajectory`, and `w` is a disturbance vector of
  length `nw`. If omitted, a zero disturbance is used at every step.
- `bounds::Union{Nothing, Hyperrectangle}`: optional rectangular state bounds used to
  truncate the trajectory.
- `rng::AbstractRNG`: random number generator forwarded to a callable `W`.

Output
- `X::Matrix`: state trajectory with shape `(nx, K + 1)`, where `K <= T` is the number of
  executed steps. Column `1` is `x0`.

# Examples
```@example
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
x0 = [0.0, 0.0]
U = [1.0 1.0 1.0; 0.0 0.5 1.0]
X = trajectory(sys, x0, U)
size(X)
```

```@example
using Random
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
x0 = [0.0, 0.0]
U = [1.0 1.0 1.0; 0.0 0.5 1.0]
rng = MersenneTwister(0)
W = (k, x, u, rng) -> 0.1 .* randn(rng, 2)
X = trajectory(sys, x0, U; W=W, rng=rng)
size(X)
```

```@example
using LazySets
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
x0 = [0.0, 0.0]
U = [1.0 1.0 1.0; 0.0 0.0 0.0]
bounds = Hyperrectangle(low=[-0.5, -0.5], high=[1.5, 0.5])
X = trajectory(sys, x0, U; bounds=bounds)
X
```
"""
function trajectory(
    sys::DiscreteSystem,
    x0::AbstractVector{<:Real},
    U::AbstractMatrix{<:Real};
    W::Union{Nothing, AbstractMatrix{<:Real}, Function}=nothing,
    bounds::Union{Nothing, Hyperrectangle}=nothing,
    rng::AbstractRNG=default_rng(),
)
    length(x0) == sys.nx || throw(ArgumentError("x0 must have length $(sys.nx)"))
    size(U, 1) == sys.nu || throw(ArgumentError("U must have $(sys.nu) rows"))

    horizon = size(U, 2)
    if W isa AbstractMatrix
        size(W, 1) == sys.nw || throw(ArgumentError("W must have $(sys.nw) rows"))
        size(W, 2) == horizon || throw(ArgumentError("W must have the same number of columns as U"))
    end

    control = (k, x) -> U[:, k]
    return _rollout(sys, x0, horizon, control; W=W, bounds=bounds, rng=rng)
end

"""
    trajectory(sys, x0, policy, n_steps; W=nothing, bounds=nothing, rng=default_rng())

Compute a state trajectory of a discrete-time control system from an initial state and
a state-feedback policy.

The returned trajectory includes the initial state in the first column. At each step,
the control input is computed as `u = policy(x)`. If `bounds` is provided, rollout
stops before the first successor state that leaves the rectangular set, and the
truncated in-bounds trajectory is returned.

Positional arguments
- `sys::DiscreteSystem`: system instance to simulate.
- `x0::AbstractVector{<:Real}`: initial state with length `nx`.
- `policy::Function`: state-feedback map with signature `policy(x) -> u`, where `u`
  is a control input vector of length `nu`.
- `n_steps::Integer`: maximum number of rollout steps.

Keyword arguments
- `W::Union{Nothing, AbstractMatrix{<:Real}, Function}`: disturbance specification.
  If `W` is a matrix, it must have shape `(nw, n_steps)` and column `k` is used at
  step `k`. If `W` is a function, it must have signature `W(k, x, u, rng) -> w`,
  where `k` is the step index, `x` is the current state, `u` is the control input
  returned by `policy(x)`, `rng` is the random number generator passed to
  `trajectory`, and `w` is a disturbance vector of length `nw`. If omitted, a zero
  disturbance is used at every step.
- `bounds::Union{Nothing, Hyperrectangle}`: optional rectangular state bounds used to
  truncate the trajectory.
- `rng::AbstractRNG`: random number generator forwarded to a callable `W`.

Output
- `X::Matrix`: state trajectory with shape `(nx, K + 1)`, where `K <= n_steps` is the
  number of executed steps. Column `1` is `x0`.

# Examples
```@example
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
x0 = [0.0, 0.0]
policy = x -> [1.0, 0.5]
X = trajectory(sys, x0, policy, 3)
size(X)
```

```@example
using Random
using ResidualTracking
using ResidualTracking.ControlSystems

f = (x, u, w) -> x .+ u .+ w
sys = DiscreteSystem(f, 2, 2, 2)
x0 = [0.0, 0.0]
policy = x -> [1.0, 0.5]
rng = MersenneTwister(0)
W = (k, x, u, rng) -> 0.1 .* randn(rng, 2)
X = trajectory(sys, x0, policy, 3; W=W, rng=rng)
size(X)
```
"""
function trajectory(
    sys::DiscreteSystem,
    x0::AbstractVector{<:Real},
    policy::Function,
    n_steps::Integer;
    W::Union{Nothing, AbstractMatrix{<:Real}, Function}=nothing,
    bounds::Union{Nothing, Hyperrectangle}=nothing,
    rng::AbstractRNG=default_rng(),
)
    length(x0) == sys.nx || throw(ArgumentError("x0 must have length $(sys.nx)"))
    n_steps >= 0 || throw(ArgumentError("n_steps must be nonnegative"))

    if W isa AbstractMatrix
        size(W, 1) == sys.nw || throw(ArgumentError("W must have $(sys.nw) rows"))
        size(W, 2) == n_steps || throw(ArgumentError("W must have $(n_steps) columns"))
    end

    control = function (k, x)
        u = collect(policy(x))
        length(u) == sys.nu || throw(ArgumentError("policy(x) must return a control input of length $(sys.nu)"))
        return u
    end

    return _rollout(sys, x0, n_steps, control; W=W, bounds=bounds, rng=rng)
end

function _rollout(
    sys::DiscreteSystem,
    x0::AbstractVector{<:Real},
    horizon::Integer,
    control::Function;
    W::Union{Nothing, AbstractMatrix{<:Real}, Function}=nothing,
    bounds::Union{Nothing, Hyperrectangle}=nothing,
    rng::AbstractRNG=default_rng(),
)
    xinit = collect(x0)
    X = Matrix{eltype(xinit)}(undef, sys.nx, horizon + 1)
    X[:, 1] = xinit

    if bounds !== nothing && !(xinit in bounds)
        return X[:, 1:1]
    end

    steps_taken = 0
    xcurr = xinit

    for k in 1:horizon
        ucurr = control(k, xcurr)
        wcurr = _disturbance_at_step(W, k, xcurr, ucurr, rng, sys.nw)
        xnext = collect(step(sys, xcurr, ucurr, wcurr))
        length(xnext) == sys.nx || throw(ArgumentError("step(sys, x, u, w) must return a state of length $(sys.nx)"))

        if bounds !== nothing && !(xnext in bounds)
            break
        end

        steps_taken += 1
        X[:, steps_taken + 1] = xnext
        xcurr = xnext
    end

    return X[:, 1:(steps_taken + 1)]
end

function _disturbance_at_step(
    W::Nothing,
    k::Integer,
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    rng::AbstractRNG,
    nw::Integer,
)
    return zeros(promote_type(eltype(x), eltype(u)), nw)
end

function _disturbance_at_step(
    W::AbstractMatrix{<:Real},
    k::Integer,
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    rng::AbstractRNG,
    nw::Integer,
)
    return W[:, k]
end

function _disturbance_at_step(
    W::Function,
    k::Integer,
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    rng::AbstractRNG,
    nw::Integer,
)
    w = collect(W(k, x, u, rng))
    length(w) == nw || throw(ArgumentError("A callable W must return a disturbance of length $(nw)"))
    return w
end

"""
    (sys::DiscreteSystem)(x, u, w)

Call overload for one discrete transition. Equivalent to [`step`](@ref).
"""
(sys::DiscreteSystem)(x, u, w) = step(sys, x, u, w)


end # module ControlSystems
