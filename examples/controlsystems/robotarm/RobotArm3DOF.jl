module RobotArm3DOF

using ResidualTracking.ControlSystems: DiscreteSystem

export LINK_LENGTHS, accel_field, integrationsteps, transition, joint_positions,
       end_effector_position, outputmap, system

const LINK_LENGTHS = Float32[0.5, 0.4, 0.3]

"""
    accel_field(x, u, w=zeros(6))

Continuous-time acceleration-controlled dynamics for the stripped 3-DOF robot arm.

State ordering:
`x = [q1, q2, q3, qd1, qd2, qd3]`

Control ordering:
`u = [qdd1, qdd2, qdd3]`

The disturbance `w` is additive on the state derivative and is present only for
interface compatibility with `DiscreteSystem`.
"""
function accel_field(
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(6),
)
    length(x) == 6 || throw(ArgumentError("x must have length 6"))
    length(u) == 3 || throw(ArgumentError("u must have length 3"))
    length(w) == 6 || throw(ArgumentError("w must have length 6"))

    qd = x[4:6]
    qdd = u[1:3]
    return vcat(qd, qdd) .+ w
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
    transition(x, u, w=zeros(6); tau, dt)

Discrete-time transition for the stripped robot arm obtained by forward-Euler
integration of `accel_field`.
"""
function transition(
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(6);
    tau::Real,
    dt::Real,
)
    length(x) == 6 || throw(ArgumentError("x must have length 6"))
    length(u) == 3 || throw(ArgumentError("u must have length 3"))
    length(w) == 6 || throw(ArgumentError("w must have length 6"))

    steps = integrationsteps(tau, dt)
    xnext = Float64.(x)
    wvec = Float64.(w)

    for _ in 1:steps
        xnext .+= dt .* accel_field(xnext, u, wvec)
    end

    return xnext
end

"""
    joint_positions(x; link_lengths=LINK_LENGTHS)

Planar forward kinematics for the 3-link arm. Returns a `2x3` matrix whose columns are
joint positions `p1, p2, p3`, with `p3` the end effector.
"""
function joint_positions(x::AbstractVector{<:Real}; link_lengths::AbstractVector{<:Real}=LINK_LENGTHS)
    length(x) >= 3 || throw(ArgumentError("x must have at least 3 elements"))
    length(link_lengths) == 3 || throw(ArgumentError("link_lengths must have length 3"))

    T = promote_type(eltype(x), eltype(link_lengths), Float32)
    l = T.(link_lengths)
    q1, q2, q3 = T.(x[1:3])

    theta1 = q1
    theta2 = q1 + q2
    theta3 = q1 + q2 + q3

    p1 = T[l[1] * cos(theta1), l[1] * sin(theta1)]
    p2 = T[
        l[1] * cos(theta1) + l[2] * cos(theta2),
        l[1] * sin(theta1) + l[2] * sin(theta2),
    ]
    p3 = T[
        l[1] * cos(theta1) + l[2] * cos(theta2) + l[3] * cos(theta3),
        l[1] * sin(theta1) + l[2] * sin(theta2) + l[3] * sin(theta3),
    ]

    return hcat(p1, p2, p3)
end

"""
    end_effector_position(x; link_lengths=LINK_LENGTHS)

Return the 2D end-effector position corresponding to the first three joint angles in
`x`.
"""
function end_effector_position(x::AbstractVector{<:Real}; link_lengths::AbstractVector{<:Real}=LINK_LENGTHS)
    return vec(joint_positions(x; link_lengths=link_lengths)[:, 3])
end

"""
    outputmap(x)

Tracked output map used in the robot-arm trajectory-tracking tutorial. The output is the
2D end-effector position.
"""
outputmap(x::AbstractVector{<:Real}) = end_effector_position(x)

"""
    system(tau; dt=0.1)

Build the stripped discrete-time 3-DOF robot-arm control system.

The tutorial uses the same time settings as the data-generation block in the ICML
ReachabilityCascade robot-arm experiments:
- discrete sampling period `tau = 0.1`
- Euler integration step `dt = 0.1`
"""
function system(tau::Real; dt::Real=0.1)
    f = (x, u, w) -> transition(x, u, w; tau=tau, dt=dt)
    return DiscreteSystem(f, 6, 3, 6)
end

end # module RobotArm3DOF
