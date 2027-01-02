"""
    InverseDistanceSurrogate(x, y, lb, ub; p = 1.0)

Construct an inverse-distance-weighted (Shepard) interpolating surrogate. At an
existing sample point it returns the recorded response; elsewhere it returns the
response average weighted by inverse distance raised to `p`.

# Fields

  - `x`: sampled scalar points or multidimensional points.
  - `y`: responses corresponding to `x`.
  - `lb`: lower bound of the modeled domain.
  - `ub`: upper bound of the modeled domain.
  - `p`: positive inverse-distance power.

# Arguments

  - `x`: training inputs.
  - `y`: training responses, with one response per input.
  - `lb`: scalar or vector lower domain bound.
  - `ub`: scalar or vector upper domain bound matching `lb`.

# Keywords

  - `p::Number = 1.0`: positive exponent applied to inverse distances. Values
    greater than one give an interpolant that is differentiable at the sample
    points; `p <= 0` is rejected with an `ArgumentError`.

# Returns

A callable `InverseDistanceSurrogate` supporting
`update!(surrogate, x_new, y_new)`. A query point coinciding with one or more
sample points returns that response, or the mean over the coincident ones.

# Example

```julia
using Surrogates

x = [0.0, 1.0, 2.0]
y = x .^ 2
surrogate = InverseDistanceSurrogate(x, y, 0.0, 2.0; p = 2.0)
surrogate(0.5)
```
"""
mutable struct InverseDistanceSurrogate{X, Y, L, U, P} <: AbstractDeterministicSurrogate
    x::X
    y::Y
    lb::L
    ub::U
    p::P
end

function InverseDistanceSurrogate(x, y, lb, ub; p::Number = 1.0)
    if p <= 0
        throw(ArgumentError("Inverse-distance exponent p must be positive! Got: $p."))
    end
    return InverseDistanceSurrogate(x, y, lb, ub, p)
end

const _InverseDistanceCoords = Union{AbstractFloat, Tuple{AbstractFloat, Vararg{AbstractFloat}}, AbstractVector{<:AbstractFloat}}

@inline function _invdist_norm(point::_InverseDistanceCoords, xi::_InverseDistanceCoords)
    if isconcretetype(eltype(point)) && isconcretetype(eltype(xi)) &&
            firstindex(point) == firstindex(xi) == 1
        d = length(xi)
        length(point) == d || _invdist_dim_mismatch()
        d == 0 && return norm(point .- xi)
        dx = point[1] - xi[1]
        d == 1 && return abs(dx)
        squared = abs2(_widen_accum(dx))
        @inbounds for j in 2:d
            squared += abs2(_widen_accum(point[j] - xi[j]))
        end
        isfinite(squared) && squared >= floatmin(typeof(squared)) && return oftype(dx, sqrt(squared))
        distance = abs(_widen_accum(dx))
        @inbounds for j in 2:d
            distance = hypot(distance, _widen_accum(point[j] - xi[j]))
        end
        return oftype(dx, distance)
    end
    return norm(point .- xi)
end

@noinline _invdist_dim_mismatch() = throw(DimensionMismatch("Coordinate lengths must match"))
@inline _invdist_norm(point::AbstractFloat, xi::AbstractFloat) = norm(point - xi)
@inline _invdist_norm(point, xi) = norm(point .- xi)

@inline _widen_accum(x::Float16) = Float32(x)
@inline _widen_accum(x) = x
@inline _widen_hit(x::Union{Int8, Int16, Int32}) = Int64(x)
@inline _widen_hit(x::Union{UInt8, UInt16, UInt32}) = UInt64(x)
@inline _widen_hit(x) = _widen_accum(x)

function _invdist_eval_generic(x, y, point, p)
    d = [_invdist_norm(point, x[i]) for i in eachindex(x)]
    d_min = minimum(d)
    # A query on a sample point returns that response, averaged over ties,
    # instead of Inf / Inf. Tested through the weight rather than `d_min == 0`
    # because `norm` of a zero vector of duals is NaN, and a dual carrying a
    # nonzero derivative is not equal to zero.
    if !isfinite(d_min^(-p))
        hits = findall(dᵢ -> !isfinite(dᵢ^(-p)), d)
        return sum(y[i] for i in hits) / length(hits)
    end
    # (d / d_min)^(-p) is the same convex combination as d^(-p) with the
    # largest weight pinned at one, so nothing overflows or underflows.
    w = (d ./ d_min) .^ (-p)
    return sum(w[i] * y[i] for i in eachindex(w)) / sum(w)
end

function _invdist_eval(x, y::AbstractVector{T}, point, p) where {T <: Number}
    isconcretetype(T) || return _invdist_eval_generic(x, y, point, p)
    d_min = _invdist_norm(point, first(x))
    @inbounds for i in (firstindex(x) + 1):lastindex(x)
        d_min = min(d_min, _invdist_norm(point, x[i]))
    end
    # Keep the hit check in weight space for dual numbers at sample points.
    if !isfinite(d_min^(-p))
        total = zero(_widen_hit(first(y)))
        hits = 0
        for i in eachindex(x, y)
            if !isfinite(_invdist_norm(point, x[i])^(-p))
                total += _widen_hit(y[i])
                hits += 1
            end
        end
        return typeof(first(y) / 1)(total / hits)
    end
    w = (_invdist_norm(point, first(x)) / d_min)^(-p)
    num, den = _widen_accum(w * first(y)), _widen_accum(w)
    for i in (firstindex(x) + 1):lastindex(x)
        wi = (_invdist_norm(point, x[i]) / d_min)^(-p)
        num += _widen_accum(wi * y[i])
        den += _widen_accum(wi)
    end
    return typeof((w * first(y)) / w)(num / den)
end

_invdist_eval(x, y, point, p) = _invdist_eval_generic(x, y, point, p)

function (inverSurr::InverseDistanceSurrogate)(val)
    _check_dimension(inverSurr, val)
    # A row-matrix query would broadcast into a d x d outer difference.
    point = _as_point(val)
    # Keep the mutable surrogate out of the closures differentiated by Zygote.
    x, y = inverSurr.x, inverSurr.y
    p = inverSurr.p
    return _invdist_eval(x, y, point, p)
end

function SurrogatesBase.update!(inverSurr::InverseDistanceSurrogate, x_new, y_new)
    inverSurr.x, inverSurr.y = _append_samples(inverSurr.x, inverSurr.y, x_new, y_new)
    return nothing
end
