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

# Sort-based reference kernels: gather every (value, weight) pair, sort, then evaluate.
# Prediction no longer uses them (see the slot kernels below). The test suite keeps them
# as the reference definition the slot kernels must reproduce. `pairs` and `vb` are assumed
# to hold finite non-NaN values and w > 0.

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

# ---------------------------------------------------------------------------------------
# Sort-free slot kernels used by prediction.
#
# Training targets are mapped once per predict call to "slots": the distinct values of
# `y_train` in ascending order. A query accumulates, per touched slot, what the sort-based
# kernels need from that slot's run of equal values in the (value, weight)-sorted pair list:
#   weighted:   total weight W, smallest weight wmin (first pair of the run), largest wmax (last)
#   unweighted: pair count
# One ascending pass over the touched slots then evaluates all quantiles. This reproduces
# the per-pair midpoint plotting-position definition of `_weighted_quantiles_from_pairs!` /
# `_unweighted_quantiles_from_vals!` without sorting per query. The unweighted path is exact
# (integer ranks). The weighted path sums weights per slot rather than per pair, so plotting
# positions agree only up to floating-point rounding. Divided by the narrow gaps between
# neighbouring positions, that typically leaves quantile values within ~1e-11 of the sort-based
# result. Methods that jump when q sits exactly on a plotting position (:lower, :higher,
# :nearest, and :midpoint, which returns `lo` there instead of `(lo + hi) / 2`) can then
# land on the neighbouring value. Symmetric leaf weights make q = 0.5 hit a position exactly,
# so rounding decides. The default :linear has no such jump.
# ---------------------------------------------------------------------------------------

struct _TargetSlots
    yu::Vector{Float64}        # distinct training targets, ascending (`isless` order)
    slot_of::Vector{Int32}     # training index -> slot in `yu`
end

function _target_slots(y::Vector{Float64})
    yu = sort!(unique(y))
    slot_of = Vector{Int32}(undef, length(y))
    @inbounds for i in eachindex(y)
        slot_of[i] = Int32(searchsortedfirst(yu, y[i]))
    end
    return _TargetSlots(yu, slot_of)
end

# Per-task scratch; every touched entry is reset after each query.
struct _SlotScratch
    W::Vector{Float64}
    wmin::Vector{Float64}
    wmax::Vector{Float64}
    cnt::Vector{Int}
    touched::Vector{Int32}
end

_SlotScratch(U::Int) = _SlotScratch(zeros(U), fill(Inf, U), zeros(U), zeros(Int, U), Int32[])

# Put the touched slot ids in ascending order: scan all U slots when that is cheap relative
# to the number touched, otherwise sort the (short) touched list. Both give the same order.
const _SCAN_FACTOR = 8

@inline function _order_touched!(touched::Vector{Int32}, marks::AbstractVector,
                                 factor::Int = _SCAN_FACTOR)
    U = length(marks)
    if U <= factor * length(touched)
        j = 0
        @inbounds for u in 1:U
            if !iszero(marks[u])
                j += 1
                touched[j] = Int32(u)
            end
        end
    else
        sort!(touched)
    end
    return touched
end

function _weighted_quantiles_from_slots!(
    out::Matrix{Float64},
    row::Int,
    sc::_SlotScratch,
    yu::Vector{Float64},
    qsorted::Vector{Float64},
    qperm::Vector{Int},
    method::Symbol,
)
    touched = sc.touched
    nq = length(qsorted)
    if isempty(touched)
        @inbounds for j in 1:nq
            out[row, j] = NaN
        end
        return nothing
    end
    _order_touched!(touched, sc.W)
    W, wmin, wmax = sc.W, sc.wmin, sc.wmax

    total = 0.0
    @inbounds for u in touched
        total += W[u]
    end

    @inbounds begin
        qi = 1
        B = 0.0                 # cumulative weight before the current slot
        prev_u = Int32(0)
        prev_pl = 0.0           # plotting position of the previous slot's last pair
        for u in touched
            # first pair of this run: cum = B + wmin, position = cum - wmin/2
            pf = ((B + wmin[u]) - 0.5 * wmin[u]) / total
            while qi <= nq && qsorted[qi] < pf
                q = qsorted[qi]
                if prev_u == 0
                    out[row, qperm[qi]] = yu[u]                   # below the first position
                else
                    denom = pf - prev_pl
                    frac = denom == 0.0 ? 0.0 : (q - prev_pl) / denom
                    out[row, qperm[qi]] = _interp_quantile(yu[prev_u], yu[u], frac, method)
                end
                qi += 1
            end
            B += W[u]
            pl = (B - 0.5 * wmax[u]) / total                     # last pair of this run
            while qi <= nq && qsorted[qi] <= pl
                out[row, qperm[qi]] = yu[u]                       # inside this run of equal values
                qi += 1
            end
            prev_u = u
            prev_pl = pl
        end
        while qi <= nq
            out[row, qperm[qi]] = yu[prev_u]                      # above the last position
            qi += 1
        end

        for u in touched
            W[u] = 0.0
            wmin[u] = Inf
            wmax[u] = 0.0
        end
    end
    return nothing
end

function _unweighted_quantiles_from_slots!(
    out::Matrix{Float64},
    row::Int,
    sc::_SlotScratch,
    yu::Vector{Float64},
    qsorted::Vector{Float64},
    qperm::Vector{Int},
    method::Symbol,
)
    touched = sc.touched
    nt = length(touched)
    nq = length(qsorted)
    if nt == 0
        @inbounds for j in 1:nq
            out[row, j] = NaN
        end
        return nothing
    end
    _order_touched!(touched, sc.cnt)
    cnt = sc.cnt

    @inbounds begin
        k = 0
        for u in touched
            k += cnt[u]
        end
        if k == 1
            v1 = yu[touched[1]]
            for j in 1:nq
                out[row, j] = v1
            end
        else
            p = 1                       # slot (index into `touched`) holding rank `start`
            cend = cnt[touched[1]]      # last rank inside slot `p`
            for j in 1:nq
                pos = qsorted[j] * k + 0.5
                if pos <= 1.0
                    out[row, qperm[j]] = yu[touched[1]]
                elseif pos >= k
                    out[row, qperm[j]] = yu[touched[nt]]
                else
                    start = floor(Int, pos)
                    frac = pos - start
                    while cend < start
                        p += 1
                        cend += cnt[touched[p]]
                    end
                    lo = yu[touched[p]]
                    if frac == 0.0
                        out[row, qperm[j]] = lo
                    else
                        hi = start + 1 <= cend ? lo : yu[touched[p + 1]]
                        out[row, qperm[j]] = _interp_quantile(lo, hi, frac, method)
                    end
                end
            end
        end
        for u in touched
            cnt[u] = 0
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
