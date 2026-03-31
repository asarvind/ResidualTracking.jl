module QuadcopterRef

using ResidualTracking.ControlSystems: DiscreteSystem

export quadfield, reference_field, integrationsteps, transition, outputmap, system

"""
    quadfield(x, u, w=zeros(12))

Continuous-time 12D quadcopter dynamics with thrust/torque input

- `x = [px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r]`
- `u = [T, tau_phi, tau_theta, tau_psi]`

The disturbance `w` is additive on the state derivative and is included only for
compatibility with the `DiscreteSystem` interface.
"""
function quadfield(
    x::AbstractVector{<:Real},
    u::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(12),
)
    length(x) == 12 || throw(ArgumentError("x must have length 12"))
    length(u) == 4 || throw(ArgumentError("u must have length 4"))
    length(w) == 12 || throw(ArgumentError("w must have length 12"))

    m = 1.5
    Ix = 0.02
    Iy = 0.02
    Iz = 0.04
    g = 9.81

    px, py, pz = x[1], x[2], x[3]
    vx, vy, vz = x[4], x[5], x[6]
    phi, theta, psi = x[7], x[8], x[9]
    p, q, r = x[10], x[11], x[12]

    T, tau_phi, tau_theta, tau_psi = u

    dx = zeros(promote_type(eltype(x), eltype(u), eltype(w), Float64), 12)

    dx[1] = vx
    dx[2] = vy
    dx[3] = vz

    dx[4] = (T / m) * (cos(phi) * sin(theta) * cos(psi) + sin(phi) * sin(psi))
    dx[5] = (T / m) * (cos(phi) * sin(theta) * sin(psi) - sin(phi) * cos(psi))
    dx[6] = (T / m) * (cos(phi) * cos(theta)) - g

    dx[7] = p + sin(phi) * tan(theta) * q + cos(phi) * tan(theta) * r
    dx[8] = cos(phi) * q - sin(phi) * r
    dx[9] = (sin(phi) / cos(theta)) * q + (cos(phi) / cos(theta)) * r

    dx[10] = (tau_phi + (Iy - Iz) * q * r) / Ix
    dx[11] = (tau_theta + (Iz - Ix) * r * p) / Iy
    dx[12] = (tau_psi + (Ix - Iy) * p * q) / Iz

    return dx .+ w
end

"""
    reference_field(x, u_ref, w=zeros(12); kp_z=4.0, kd_z=2.5, kp_phi=4.0, kd_phi=1.5,
                    kp_theta=4.0, kd_theta=1.5, kp_psi=2.0, kd_psi=1.0)

Continuous-time quadcopter dynamics driven by the reference input used in the ICML
ReachabilityCascade experiments:

- `u_ref = [phi_ref, theta_ref, z_ref]`

The yaw reference is fixed to zero. A simple PD controller converts `u_ref` into thrust
and torques before calling `quadfield`.
"""
function reference_field(
    x::AbstractVector{<:Real},
    u_ref::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(12);
    kp_z::Real=4.0,
    kd_z::Real=2.5,
    kp_phi::Real=4.0,
    kd_phi::Real=1.5,
    kp_theta::Real=4.0,
    kd_theta::Real=1.5,
    kp_psi::Real=2.0,
    kd_psi::Real=1.0,
)
    length(x) == 12 || throw(ArgumentError("x must have length 12"))
    length(u_ref) == 3 || throw(ArgumentError("u_ref must have length 3"))
    length(w) == 12 || throw(ArgumentError("w must have length 12"))

    phi_ref = u_ref[1]
    theta_ref = u_ref[2]
    z_ref = u_ref[3]

    z = x[3]
    vz = x[6]
    phi = x[7]
    theta = x[8]
    psi = x[9]
    p = x[10]
    q = x[11]
    r = x[12]

    m = 1.5
    g = 9.81

    T = m * (g + kp_z * (z_ref - z) + kd_z * (0.0 - vz))
    tau_phi = kp_phi * (phi_ref - phi) + kd_phi * (0.0 - p)
    tau_theta = kp_theta * (theta_ref - theta) + kd_theta * (0.0 - q)
    tau_psi = kp_psi * (0.0 - psi) + kd_psi * (0.0 - r)

    return quadfield(x, [T, tau_phi, tau_theta, tau_psi], w)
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
    transition(x, u_ref, w=zeros(12); tau, dt, ...)

Discrete-time transition for the reference-input quadcopter obtained by forward-Euler
integration of `reference_field`.
"""
function transition(
    x::AbstractVector{<:Real},
    u_ref::AbstractVector{<:Real},
    w::AbstractVector{<:Real}=zeros(12);
    tau::Real,
    dt::Real,
    kp_z::Real=4.0,
    kd_z::Real=2.5,
    kp_phi::Real=4.0,
    kd_phi::Real=1.5,
    kp_theta::Real=4.0,
    kd_theta::Real=1.5,
    kp_psi::Real=2.0,
    kd_psi::Real=1.0,
)
    length(x) == 12 || throw(ArgumentError("x must have length 12"))
    length(u_ref) == 3 || throw(ArgumentError("u_ref must have length 3"))
    length(w) == 12 || throw(ArgumentError("w must have length 12"))

    steps = integrationsteps(tau, dt)
    xnext = Float64.(x)
    uref = Float64.(u_ref)
    wvec = Float64.(w)

    for _ in 1:steps
        xnext .+= dt .* reference_field(
            xnext,
            uref,
            wvec;
            kp_z=kp_z,
            kd_z=kd_z,
            kp_phi=kp_phi,
            kd_phi=kd_phi,
            kp_theta=kp_theta,
            kd_theta=kd_theta,
            kp_psi=kp_psi,
            kd_psi=kd_psi,
        )
    end

    return xnext
end

"""
    outputmap(x)

Tracked output map for the quadcopter tutorial. The output is the 3D position:
`[px, py, pz]`.
"""
outputmap(x::AbstractVector{<:Real}) = vec(Float32.(x[1:3]))

"""
    system(tau; dt=0.01, ...)

Build the discrete-time reference-input quadcopter used in the ICML ReachabilityCascade
experiments. The tutorial should use:

- `tau = 0.05`
- `dt = 0.01`
"""
function system(
    tau::Real;
    dt::Real=0.01,
    kp_z::Real=4.0,
    kd_z::Real=2.5,
    kp_phi::Real=4.0,
    kd_phi::Real=1.5,
    kp_theta::Real=4.0,
    kd_theta::Real=1.5,
    kp_psi::Real=2.0,
    kd_psi::Real=1.0,
)
    f = (x, u, w) -> transition(
        x,
        u,
        w;
        tau=tau,
        dt=dt,
        kp_z=kp_z,
        kd_z=kd_z,
        kp_phi=kp_phi,
        kd_phi=kd_phi,
        kp_theta=kp_theta,
        kd_theta=kd_theta,
        kp_psi=kp_psi,
        kd_psi=kd_psi,
    )
    return DiscreteSystem(f, 12, 3, 12)
end

end # module QuadcopterRef
