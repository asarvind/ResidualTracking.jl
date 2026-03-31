module Networks

using Flux
using Random
using Statistics: mean
using ...Transformers: TransformerNet

export NominalTrackingNet, StateResidualNet, PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet, TrackingNet, nominalnet, residualnet

abstract type AbstractResidualNet end

function _state_batch(x_0::AbstractVector{<:Real})
    return reshape(collect(x_0), :, 1), true
end

function _state_batch(x_0::AbstractMatrix{<:Real})
    return collect(x_0), false
end

function _restore_control(u::AbstractMatrix, squeeze_output::Bool)
    return squeeze_output ? vec(u) : u
end

function _meanpool(y::AbstractArray{<:Real,3})
    return dropdims(mean(y; dims=2); dims=2)
end

function _strip_rng(kwargs::NamedTuple)
    if haskey(kwargs, :rng)
        return (; (k => v for (k, v) in pairs(kwargs) if k != :rng)...)
    end
    return kwargs
end

_strip_rng(kwargs::Base.Pairs) = _strip_rng((; kwargs...))

function _drop_kwargs(kwargs::NamedTuple, keys_to_drop::Tuple)
    return (; (k => v for (k, v) in pairs(kwargs) if k ∉ keys_to_drop)...)
end

_drop_kwargs(kwargs::Base.Pairs, keys_to_drop::Tuple) = _drop_kwargs((; kwargs...), keys_to_drop)

function _dense_with_rng(spec, args...; rng=Random.GLOBAL_RNG)
    return Flux.Dense(spec, args...; init=Flux.glorot_uniform(rng))
end

include("NominalTrackingNet.jl")
include("StateResidualNet.jl")
include("PredictiveResidualNet.jl")
include("PredictiveDifferenceResidualNet.jl")
include("PredictiveGainResidualNet.jl")
include("PredictiveTrajectoryDifferenceResidualNet.jl")
include("TrackingNet.jl")

end # module Networks
