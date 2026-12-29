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

@inline _is_fast_float_coords(::T) where {T <: AbstractFloat} = isconcretetype(T)
@inline _is_fast_float_coords(::Tuple{T, Vararg{T}}) where {T <: AbstractFloat} =
    isconcretetype(T)
@inline _is_fast_float_coords(::Vector{T}) where {T <: AbstractFloat} = isconcretetype(T)
@inline _is_fast_float_coords(a::AbstractArray{T}) where {T <: AbstractFloat} =
    isconcretetype(T) && axes(a) == (Base.OneTo(length(a)),)
@inline _is_fast_float_coords(_) = false

@noinline function _invdist_dim_mismatch(lp, lx)
    throw(DimensionMismatch(lazy"Coordinate length $lp does not match sample length $lx"))
end

@inline _widen_accum(x::Float16) = Float32(x)
@inline _widen_accum(x) = x

@inline _widen_hit(x::Float16) = Float32(x)
@inline _widen_hit(x::Union{Int8, Int16, Int32}) = Int64(x)
@inline _widen_hit(x::Union{UInt8, UInt16, UInt32}) = UInt64(x)
@inline _widen_hit(x) = x

@inline _is_well_scaled_sq(s::AbstractFloat) = isfinite(s) && s >= floatmin(typeof(s))
@inline _is_well_scaled_sq(s) = isfinite(s) && s > zero(s)

@inline function _invdist_norm_scaled(point, xi, d)
    m = abs(_widen_accum(point[1] - xi[1]))
    @inbounds for j in 2:d
        aj = abs(_widen_accum(point[j] - xi[j]))
        if aj > m
            m = aj
        end
    end
    if m == 0 || !isfinite(m)
        return m
    end
    s = abs2(_widen_accum(point[1] - xi[1]) / m)
    @inbounds for j in 2:d
        s += abs2(_widen_accum(point[j] - xi[j]) / m)
    end
    return m * sqrt(s)
end

@inline function _invdist_norm(point, xi)
    if !(_is_fast_float_coords(point) && _is_fast_float_coords(xi))
        return norm(point .- xi)
    end
    d = length(xi)
    length(point) == d || _invdist_dim_mismatch(length(point), d)
    if d == 1
        return abs(point[1] - xi[1])
    end
    dx1_raw = point[1] - xi[1]
    T_out = typeof(dx1_raw)
    dx1 = _widen_accum(dx1_raw)
    s = abs2(dx1)
    @inbounds for j in 2:d
        dx = _widen_accum(point[j] - xi[j])
        s += abs2(dx)
    end
    if _is_well_scaled_sq(s)
        return T_out(sqrt(s))
    end
    return T_out(_invdist_norm_scaled(point, xi, d))
end

function _invdist_eval_generic(x, y, point, p)
    d = [_invdist_norm(point, x[i]) for i in eachindex(x)]
    d_min = minimum(d)
    if !isfinite(d_min^(-p))
        hits = findall(dᵢ -> !isfinite(dᵢ^(-p)), d)
        return sum(y[i] for i in hits) / length(hits)
    end
    w = [(d[i] / d_min)^(-p) for i in eachindex(d)]
    return sum(w[i] * y[i] for i in eachindex(w)) / sum(w)
end

function _invdist_eval(x, y::AbstractVector{T}, point, p) where {T <: Number}
    if !isconcretetype(T)
        return _invdist_eval_generic(x, y, point, p)
    end
    d_min = _invdist_norm(point, first(x))
    @inbounds for i in (firstindex(x) + 1):lastindex(x)
        d_min = min(d_min, _invdist_norm(point, x[i]))
    end
    # A query on a sample point returns that response, averaged over ties,
    # instead of Inf / Inf. Tested through the weight rather than `d_min == 0`
    # because `norm` of a zero vector of duals is NaN, and a dual carrying a
    # nonzero derivative is not equal to zero.
    if !isfinite(d_min^(-p))
        y1 = first(y)
        T_ret = typeof(y1 / 1)
        acc = zero(_widen_hit(y1))
        hits = 0
        @inbounds for i in eachindex(x, y)
            if !isfinite(_invdist_norm(point, x[i])^(-p))
                acc += _widen_hit(y[i])
                hits += 1
            end
        end
        return T_ret(acc / hits)
    end
    # (d / d_min)^(-p) is the same convex combination as d^(-p) with the
    # largest weight pinned at one, so nothing overflows or underflows.
    w1 = (_invdist_norm(point, first(x)) / d_min)^(-p)
    num1 = w1 * first(y)
    T_out = typeof(num1 / w1)
    num = _widen_accum(num1)
    den = _widen_accum(w1)
    @inbounds for i in (firstindex(x) + 1):lastindex(x)
        w = (_invdist_norm(point, x[i]) / d_min)^(-p)
        num += _widen_accum(w * y[i])
        den += _widen_accum(w)
    end
    return T_out(num / den)
end

function _invdist_eval(x, y, point, p)
    return _invdist_eval_generic(x, y, point, p)
end

function (inverSurr::InverseDistanceSurrogate)(val)
    _check_dimension(inverSurr, val)
    # A row-matrix query would broadcast into a d x d outer difference.
    point = _as_point(val)
    # Keep the mutable surrogate out of the closures differentiated by Zygote.
    return _invdist_eval(inverSurr.x, inverSurr.y, point, inverSurr.p)
end

function SurrogatesBase.update!(inverSurr::InverseDistanceSurrogate, x_new, y_new)
    inverSurr.x, inverSurr.y = _append_samples(inverSurr.x, inverSurr.y, x_new, y_new)
    return nothing
end
