"""
    SteadyRotAxisTransformation(t0, ω, θ, axis)

Construct a steady rotation about the fixed direction `axis` through the origin.
The angle is `ω*(t - t0) + θ`, with positive angles following the right-hand
rule about `axis`. The axis is expressed in the same coordinates as the input
geometry; at zero angle the transformation is the identity.

`axis` must contain three finite real components and have nonzero length. It is
normalized and copied at construction, so its magnitude does not affect `ω`.
Like [`SteadyRotXTransformation`](@ref), this transformation supports position
and its first three time derivatives, and composition with other transformations.
It does not translate the origin or represent a time-varying axis direction.
"""
struct SteadyRotAxisTransformation{T0,TW,TT,TA} <: KinematicTransformation
    t0::T0
    ω::TW
    θ::TT
    axis::TA

    function SteadyRotAxisTransformation(t0, ω, θ, axis)
        length(axis) == 3 || throw(ArgumentError("axis must have three components"))
        all(x -> x isa Real && isfinite(x), axis) ||
            throw(ArgumentError("axis must contain finite real components"))
        # Scale before normalization to avoid overflow/underflow for very large
        # or small finite directions. Use floating-point division for integers.
        scale = maximum(abs, float.(axis))
        scale > zero(scale) || throw(ArgumentError("axis must be nonzero"))
        scaled = @SVector [axis[1]/scale, axis[2]/scale, axis[3]/scale]
        unit_axis = scaled / norm(scaled)
        return new{typeof(t0),typeof(ω),typeof(θ),typeof(unit_axis)}(t0, ω, θ, unit_axis)
    end
end

function ConstantAffineMap(t, trans::SteadyRotAxisTransformation)
    n = trans.axis
    angle = trans.ω*(t - trans.t0) + trans.θ
    s = sin(angle)
    z = zero(n[1])
    K = @SMatrix [z -n[3] n[2]; n[3] z -n[1]; -n[2] n[1] z]
    # Rodrigues' formula; this form is also well behaved at small angles.
    R = I + s*K + (2*sin(angle/2)^2)*(K*K)
    W = trans.ω*K
    Rdot = W*R
    Rddot = W*Rdot
    Rdddot = W*Rddot
    zvector = @SVector [zero(eltype(R)), zero(eltype(R)), zero(eltype(R))]

    return ConstantAffineMap(R, zvector,
        Rdot, R, zvector,
        Rddot, 2*Rdot, R, zvector,
        Rdddot, 3*Rddot, 3*Rdot, R, zvector)
end
