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

# ---- grouped evaluation used by `predict_quantiles` ---------------------------------
#
# A query gathers every in-bag leaf member of every tree, so the same training sample
# typically occurs many times (once per tree whose leaf it shares with the query, plus
# bootstrap duplicates). Sorting every occurrence is wasteful: on typical forests ~10x
# more entries than distinct samples. Instead, occurrences are first accumulated per
# training index, then per distinct target value ("group"), and only the groups are
# sorted.
#
# The result is the same as sorting every occurrence (per-occurrence plotting
# positions), because interpolation only ever looks at the *last* occurrence of one
# value and the *first* occurrence of the next; between occurrences of the same value
# every method returns that value. Occurrences of equal value sort by ascending weight,
# so a group needs only its total weight and its smallest and largest occurrence weight
# to reconstruct those two positions. Pooled (unweighted) results are bit-identical;
# weighted ones agree up to floating-point summation order.

const _WGroup = NTuple{4,Float64}   # (value, total weight, min weight, max weight)

@inline function _fill_row!(out::Matrix{Float64}, row::Int, v::Float64)
    @inbounds for j in axes(out, 2)
        out[row, j] = v
    end
    return nothing
end

# Sort groups by value and merge runs of equal values in place (`isequal`, matching the
# `isless` order of the sort, so `-0.0` and `0.0` stay separate as before).
function _sort_merge_wgroups!(groups::Vector{_WGroup})
    sort!(groups; alg = QuickSort)
    j = 1
    @inbounds for g in 2:length(groups)
        v, W, a, b = groups[g]
        gv, gW, ga, gb = groups[j]
        if isequal(v, gv)
            groups[j] = (gv, gW + W, min(ga, a), max(gb, b))
        else
            j += 1
            groups[j] = groups[g]
        end
    end
    resize!(groups, j)
    return groups
end

function _weighted_quantiles_from_groups!(
    out::Matrix{Float64},
    row::Int,
    groups::Vector{_WGroup},
    pfirst::Vector{Float64},
    plast::Vector{Float64},
    qs::Vector{Float64},
    method::Symbol,
)
    isempty(groups) && return _fill_row!(out, row, NaN)
    _sort_merge_wgroups!(groups)
    K = length(groups)
    K == 1 && return _fill_row!(out, row, @inbounds groups[1][1])

    # Plotting positions (cum - w/2) of each group's first and last occurrence.
    resize!(pfirst, K)
    resize!(plast, K)
    cum = 0.0
    @inbounds for g in 1:K
        _, W, a, b = groups[g]
        pfirst[g] = cum + 0.5 * a
        cum += W
        plast[g] = cum - 0.5 * b
    end
    cum <= 0.0 && return _fill_row!(out, row, NaN)
    @inbounds for g in 1:K
        pfirst[g] /= cum
        plast[g] /= cum
    end

    @inbounds for j in eachindex(qs)
        q = qs[j]
        g = searchsortedlast(pfirst, q)
        out[row, j] = if g == 0
            groups[1][1]
        elseif q <= plast[g] || g == K           # inside group g, or past the last one
            groups[g][1]
        else                                      # between group g and g + 1
            denom = pfirst[g + 1] - plast[g]
            frac = denom == 0.0 ? 0.0 : (q - plast[g]) / denom
            _interp_quantile(groups[g][1], groups[g + 1][1], frac, method)
        end
    end
    return nothing
end

# Pooled path: groups are (value, count). `cend` holds each group's last rank.
function _unweighted_quantiles_from_groups!(
    out::Matrix{Float64},
    row::Int,
    groups::Vector{Tuple{Float64,Int}},
    cend::Vector{Int},
    qs::Vector{Float64},
    method::Symbol,
)
    isempty(groups) && return _fill_row!(out, row, NaN)
    sort!(groups; alg = QuickSort)
    j = 1
    @inbounds for g in 2:length(groups)
        v, c = groups[g]
        if isequal(v, groups[j][1])
            groups[j] = (v, groups[j][2] + c)
        else
            j += 1
            groups[j] = groups[g]
        end
    end
    resize!(groups, j)
    K = j
    resize!(cend, K)
    k = 0
    @inbounds for g in 1:K
        k += groups[g][2]
        cend[g] = k
    end
    k == 1 && return _fill_row!(out, row, @inbounds groups[1][1])

    @inbounds for jq in eachindex(qs)
        pos = qs[jq] * k + 0.5
        out[row, jq] = if pos <= 1.0
            groups[1][1]
        elseif pos >= k
            groups[K][1]
        else
            start = floor(Int, pos)
            frac = pos - start
            g = searchsortedfirst(cend, start)    # group holding rank `start`
            lo = groups[g][1]
            if frac == 0.0
                lo
            elseif start < cend[g]                # rank start + 1 has the same value
                _interp_quantile(lo, lo, frac, method)
            else
                _interp_quantile(lo, groups[g + 1][1], frac, method)
            end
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
