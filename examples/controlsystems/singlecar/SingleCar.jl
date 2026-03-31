module SingleCar

using ResidualTracking.ControlSystems: DiscreteSystem

export changerate1, changerate2, carfield, steeringfeedback, transition, system

const LWB = 2.5789
const MASS = 1093.3
const MU = 1.0489
const LF = 1.156
const LR = 1.422
const HCG = 0.574
const IZ = 1791.6
const CSF = 20.89
const CSR = 20.89
const GRAVITY = 9.8
const STEERING_GAIN = 0.4

"""
    changerate1(x, u)

Continuous-time rate of change for the 7D single-car model when `abs(x[4]) < 0.1`.

State ordering:
`x = [p_x, p_y, delta, v, psi, r, beta]`

Internal continuous input ordering:
`u = [delta_dot, a]`
"""
function changerate1(x::AbstractVector{<:Real}, u::AbstractVector{<:Real})
    a1 = x[4] * cos(x[5] + x[7])
    a2 = x[4] * sin(x[5] + x[7])
    a3 = u[1]
    a4 = u[2]
    a5 = x[4] * cos(x[7]) / LWB * tan(x[3])
    a7 = (LR / (LWB * cos(x[3])^2) * u[1]) / (1 + (tan(x[3]) * LR / LWB)^2)
    a6 = (u[2] * cos(x[7]) * tan(x[3]) -
          x[4] * sin(x[7]) * tan(x[3]) * a7 +
          x[4] * cos(x[7]) * u[1] / cos(x[3])^2) / LWB
    return [a1, a2, a3, a4, a5, a6, a7]
end

"""
    changerate2(x, u)

Continuous-time rate of change for the 7D single-car model when `abs(x[4]) >= 0.1`.

State ordering:
`x = [p_x, p_y, delta, v, psi, r, beta]`

Internal continuous input ordering:
`u = [delta_dot, a]`
"""
function changerate2(x::AbstractVector{<:Real}, u::AbstractVector{<:Real})
    b1 = x[4] * cos(x[5] + x[7])
    b2 = x[4] * sin(x[5] + x[7])
    b3 = u[1]
    b4 = u[2]
    b5 = x[6]
    b6 = (MU * MASS / (IZ * (LR + LF))) * (
        LF * CSF * x[3] * (GRAVITY * LR - u[2] * HCG) +
        (LR * CSR * (GRAVITY * LF + u[2] * HCG) - LF * CSF * (GRAVITY * LR - u[2] * HCG)) * x[7] -
        (LF^2 * CSF * (GRAVITY * LR - u[2] * HCG) + LR^2 * CSR * (GRAVITY * LF + u[2] * HCG)) * x[6] / x[4]
    )
    b7 = (MU / (x[4] * (LR + LF))) * (
        CSF * (GRAVITY * LR - u[2] * HCG) * x[3] -
        (CSR * (GRAVITY * LF + u[2] * HCG) + CSF * (GRAVITY * LR - u[2] * HCG)) * x[7] -
        (LF * CSF * (GRAVITY * LR - u[2] * HCG) - LR * CSR * (GRAVITY * LF + u[2] * HCG)) * x[6] / x[4]
    ) - x[6]
    return [b1, b2, b3, b4, b5, b6, b7]
end

"""
    carfield(x, u, w=zeros(7))

Continuous-time 7D single-car dynamics.

State ordering:
`x = [p_x, p_y, delta, v, psi, r, beta]`

Internal continuous input ordering:
`u = [delta_dot, a]`

The disturbance argument `w` is present for interface compatibility and is currently unused.
"""
function carfield(
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(7),
)
    if abs(x[4]) < 0.1
        return changerate1(x, u)
    end
    return changerate2(x, u)
end

"""
    steeringfeedback(x, u)

Convert the external discrete-time control input
`u = [delta_ref, a]`
into the internal continuous input
`[delta_dot, a]`
using the hard-coded steering feedback from the original example.
"""
function steeringfeedback(x::AbstractVector{<:Real}, u::AbstractVector{<:Real})
    return [STEERING_GAIN * (u[1] - x[3]), u[2]]
end

function integrationsteps(tau::Real, dt::Real)
    tau > 0 || throw(ArgumentError("tau must be positive"))
    dt > 0 || throw(ArgumentError("dt must be positive"))
    ratio = tau / dt
    steps = round(Int, ratio)
    isapprox(ratio, steps; atol=1e-10, rtol=1e-10) ||
        throw(ArgumentError("tau/dt must be an integer, got tau=$(tau) and dt=$(dt)"))
    return steps
end

"""
    transition(x, u, w; tau, dt)

Discrete-time transition for the 7D single-car model.

The external control input is interpreted as:
`u = [delta_ref, a]`

The map integrates the continuous dynamics with forward Euler using substep `dt`
for a total discrete sampling period `tau`.
"""
function transition(
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(7);
    tau::Real,
    dt::Real,
)
    length(x) == 7 || throw(ArgumentError("x must have length 7"))
    length(u) == 2 || throw(ArgumentError("u must have length 2"))
    length(w) == 7 || throw(ArgumentError("w must have length 7"))

    steps = integrationsteps(tau, dt)
    xnext = Float64.(x)

    for _ in 1:steps
        ucont = steeringfeedback(xnext, u)
        xnext .+= dt .* carfield(xnext, ucont, w)
    end

    return xnext
end

"""
    system(tau; dt=0.001)

Build a discrete-time 7D single-car control system with disturbance input.

The returned object is a `DiscreteSystem` with:
- state dimension `7`
- control dimension `2`
- disturbance dimension `7`
"""
function system(tau::Real; dt::Real=0.001)
    f = (x, u, w) -> transition(x, u, w; tau=tau, dt=dt)
    return DiscreteSystem(f, 7, 2, 7)
end

end # module SingleCar
