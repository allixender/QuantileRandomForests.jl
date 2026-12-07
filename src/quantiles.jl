const INTERPOLATION_METHODS = (:linear, :lower, :higher, :midpoint, :nearest)

function _check_interpolation(method::Symbol)
    method in INTERPOLATION_METHODS || throw(ArgumentError(
        "interpolation must be one of $(INTERPOLATION_METHODS), got :$(method)"))
end

function _check_quantile(q::Real)
    (isfinite(q) && 0.0 <= q <= 1.0) || throw(ArgumentError(
        "quantiles must be finite and in [0, 1], got $q"))
end

@inline function _interp_quantile(lo::Float64, hi::Float64, frac::Float64, method::Symbol)
    method === :lower    && return lo
    method === :higher   && return hi
    method === :midpoint && return (lo + hi) / 2
    method === :nearest  && return frac < 0.5 ? lo : hi
    return lo + frac * (hi - lo) # :linear
end

function _prepare_weighted_pairs(vals::AbstractVector{<:Real}, wts::AbstractVector{<:Real})
    length(vals) == length(wts) || throw(DimensionMismatch(
        "vals has $(length(vals)) elements but wts has $(length(wts)) elements"))
    pairs = Tuple{Float64,Float64}[]
    sizehint!(pairs, length(vals))
    @inbounds for i in eachindex(vals, wts)
        w = wts[i]
        (isfinite(w) && w >= 0) || throw(ArgumentError(
            "weights must be finite and non-negative, got $w"))
        w == 0 && continue
        v = vals[i]
        isnan(v) && return pairs, true
        push!(pairs, (Float64(v), Float64(w)))
    end
    return pairs, false
end

function _fill_plotting_positions!(pbuf::Vector{Float64}, pairs::Vector{Tuple{Float64,Float64}})
    k = length(pairs)
    resize!(pbuf, k)
    cum = 0.0
    @inbounds for i in 1:k
        w = pairs[i][2]
        cum += w
        pbuf[i] = cum - 0.5 * w
    end
    cum <= 0.0 && return false
    # Divide (rather than multiply by 1/cum) so exact half/quarter positions match q bit-for-bit.
    @inbounds for i in 1:k
        pbuf[i] /= cum
    end
    return true
end

@inline function _eval_sorted_weighted_quantile(
    pairs::Vector{Tuple{Float64,Float64}},
    p::Vector{Float64},
    q::Float64,
    method::Symbol,
)
    k = length(pairs)
    start = searchsortedlast(p, q)
    @inbounds begin
        start == 0 && return pairs[1][1]
        start == k && return pairs[k][1]
        p[start] == q && return pairs[start][1]
        lo = pairs[start][1]
        hi = pairs[start + 1][1]
        denom = p[start + 1] - p[start]
        frac = denom == 0.0 ? 0.0 : (q - p[start]) / denom
        return _interp_quantile(lo, hi, frac, method)
    end
end

# Internal reusable-buffer paths used by `predict_quantiles` (zero per-sample heap allocs
# after warmup; `pairs` and `vb` are assumed to hold finite non-NaN values and w > 0).

function _weighted_quantiles_from_pairs!(
    out::Matrix{Float64},
    row::Int,
    pairs::Vector{Tuple{Float64,Float64}},
    pbuf::Vector{Float64},
    qs::Vector{Float64},
    method::Symbol,
)
    k = length(pairs)
    nq = length(qs)
    if k == 0
        @inbounds for j in 1:nq
            out[row, j] = NaN
        end
        return nothing
    elseif k == 1
        v1 = @inbounds pairs[1][1]
        @inbounds for j in 1:nq
            out[row, j] = v1
        end
        return nothing
    end

    sort!(pairs; alg = QuickSort)
    if !_fill_plotting_positions!(pbuf, pairs)
        @inbounds for j in 1:nq
            out[row, j] = NaN
        end
        return nothing
    end

    @inbounds for j in 1:nq
        out[row, j] = _eval_sorted_weighted_quantile(pairs, pbuf, qs[j], method)
    end
    return nothing
end

function _unweighted_quantiles_from_vals!(
    out::Matrix{Float64},
    row::Int,
    vb::Vector{Float64},
    qs::Vector{Float64},
    method::Symbol,
)
    k = length(vb)
    nq = length(qs)
    if k == 0
        @inbounds for j in 1:nq
            out[row, j] = NaN
        end
        return nothing
    elseif k == 1
        v1 = @inbounds vb[1]
        @inbounds for j in 1:nq
            out[row, j] = v1
        end
        return nothing
    end

    sort!(vb; alg = QuickSort)
    @inbounds for j in 1:nq
        pos = qs[j] * k + 0.5
        if pos <= 1.0
            out[row, j] = vb[1]
        elseif pos >= k
            out[row, j] = vb[k]
        else
            start = floor(Int, pos)
            frac = pos - start
            out[row, j] = frac == 0.0 ? vb[start] :
                _interp_quantile(vb[start], vb[start + 1], frac, method)
        end
    end
    return nothing
end

"""
    weighted_quantile(vals, wts, q; method=:linear) -> Float64
    weighted_quantile(vals, wts, qs::AbstractVector{<:Real}; method=:linear) -> Vector{Float64}

Weighted quantile(s) of `vals` with non-negative, finite weights `wts` at quantile level(s)
in `[0, 1]`.

Adapted from scikit-garden's `weighted_percentile` (Hazen-type plotting position,
`cumw - w/2`). Reduces to a standard percentile when weights are equal. This
intentionally differs slightly from numpy's type-7 quantile; it matches the
reference QRF implementations.

`method` controls interpolation between the two bracketing sorted values:
- `:linear`   — `lo + frac * (hi - lo)`
- `:lower`    — `lo`
- `:higher`   — `hi`
- `:midpoint` — `(lo + hi) / 2`
- `:nearest`  — `lo` if `frac < 0.5` else `hi`

Zero-weight entries are ignored. Returns `NaN` for empty input, when all weights are
zero, or if any positive-weight value is `NaN`. When `q` lands exactly on a plotting
position `p[k]`, `v[k]` is returned directly under all interpolation methods.

Passing a vector `qs` sorts `(vals, wts)` once and computes all requested quantiles.

# Examples
```julia
julia> weighted_quantile([1.0, 2, 3, 4], [1.0, 1, 1, 1], 0.5)   # equal weights
2.5

julia> weighted_quantile([10.0, 20.0], [1.0, 3.0], 0.5)         # 20.0 carries 3x weight
17.5

julia> weighted_quantile([1.0, 2, 3, 4], ones(4), 0.9; method=:higher)
4.0
```
"""
function weighted_quantile(
    vals::AbstractVector{<:Real},
    wts::AbstractVector{<:Real},
    q::Real;
    method::Symbol = :linear,
)
    _check_interpolation(method)
    _check_quantile(q)
    pairs, has_nan = _prepare_weighted_pairs(vals, wts)
    (has_nan || isempty(pairs)) && return NaN
    length(pairs) == 1 && return @inbounds pairs[1][1]

    sort!(pairs; alg = QuickSort)
    p = Vector{Float64}(undef, length(pairs))
    _fill_plotting_positions!(p, pairs) || return NaN
    return _eval_sorted_weighted_quantile(pairs, p, Float64(q), method)
end

function weighted_quantile(
    vals::AbstractVector{<:Real},
    wts::AbstractVector{<:Real},
    qs::AbstractVector{<:Real};
    method::Symbol = :linear,
)
    _check_interpolation(method)
    for q in qs
        _check_quantile(q)
    end
    pairs, has_nan = _prepare_weighted_pairs(vals, wts)
    nq = length(qs)
    out = Vector{Float64}(undef, nq)
    if has_nan || isempty(pairs)
        fill!(out, NaN)
        return out
    elseif length(pairs) == 1
        fill!(out, @inbounds pairs[1][1])
        return out
    end

    sort!(pairs; alg = QuickSort)
    p = Vector{Float64}(undef, length(pairs))
    if !_fill_plotting_positions!(p, pairs)
        fill!(out, NaN)
        return out
    end
    @inbounds for (j, q) in enumerate(qs)
        out[j] = _eval_sorted_weighted_quantile(pairs, p, Float64(q), method)
    end
    return out
end
