"""
    QuantileRandomForestsMLJBaseExt

Loaded automatically when both `QuantileRandomForests` and `MLJBase` are in play
(so also under plain `using MLJ`, which re-exports MLJBase).

Adds machine-level methods so quantiles (and single-pass mean + quantiles) can be read
off a fitted machine directly, instead of reaching into `mach.fitresult` and converting
the table by hand:

```julia
predict_quantiles(mach, Xnew; quantiles=[0.05, 0.5, 0.95])
μ, qs = predict_mean_and_quantiles(mach, Xnew; quantiles=[0.05, 0.5, 0.95])
```

`predict` on the machine still returns the median — this is additive and does not
change the model's `Deterministic` contract.
"""
module QuantileRandomForestsMLJBaseExt

using QuantileRandomForests
using MLJBase
using Tables

using QuantileRandomForests: QRFitResult

# Pull the fit result out of a fitted machine, with an error message that names the
# actual problem rather than failing later inside the quantile code.
function _qrf_fitresult(mach::MLJBase.Machine)
    isdefined(mach, :fitresult) || throw(ArgumentError(
        "machine has not been fitted yet — call `fit!(mach)` first"))
    fr = mach.fitresult
    fr isa QRFitResult || throw(ArgumentError(
        "expected a machine wrapping a QuantileRandomForestRegressor, but its " *
        "fitresult is a $(typeof(fr)). Composite models (pipelines, tuned models) " *
        "do not expose the inner fit result; build the machine on the regressor " *
        "itself to use predict_quantiles or predict_mean_and_quantiles."))
    return fr
end

function _check_table_columns(mach::MLJBase.Machine, Xnew)
    Xnew isa AbstractMatrix && return nothing
    Tables.istable(Xnew) || return nothing
    isdefined(mach, :report) || return nothing
    rep = MLJBase.report(mach)
    (rep !== nothing && hasproperty(rep, :features)) || return nothing
    expected = collect(Symbol, rep.features)
    got = QuantileRandomForests._columnnames(Xnew)
    if got != expected
        if length(got) == length(expected) && Set(got) == Set(expected)
            throw(ArgumentError(
                "input table columns are in a different order than during training: " *
                "expected $(expected), got $(got)"))
        else
            throw(ArgumentError(
                "input table columns do not match training features: " *
                "expected $(expected), got $(got)"))
        end
    end
    return nothing
end

"""
    predict_quantiles(mach::Machine, Xnew; quantiles, interpolation, weighted)

Predict conditional quantiles from a fitted MLJ machine. `Xnew` is a table (or a real
matrix). Returns an `(n_samples, n_quantiles)` matrix. See
[`QuantileRandomForests.predict_quantiles`](@ref) for the keyword arguments.
"""
function QuantileRandomForests.predict_quantiles(mach::MLJBase.Machine, Xnew; kwargs...)
    fr = _qrf_fitresult(mach)
    _check_table_columns(mach, Xnew)
    return QuantileRandomForests.predict_quantiles(fr, Xnew; kwargs...)
end

"""
    predict_mean_and_quantiles(mach::Machine, Xnew; quantiles, interpolation, weighted)

Compute both the conditional mean and conditional quantiles from a fitted MLJ machine
in a single pass over the forest. Returns `(mean = ..., quantiles = ...)`. See
[`QuantileRandomForests.predict_mean_and_quantiles`](@ref) for details.
"""
function QuantileRandomForests.predict_mean_and_quantiles(
    mach::MLJBase.Machine,
    Xnew;
    kwargs...,
)
    fr = _qrf_fitresult(mach)
    _check_table_columns(mach, Xnew)
    return QuantileRandomForests.predict_mean_and_quantiles(fr, Xnew; kwargs...)
end

"""
    predict_median(mach::Machine{QuantileRandomForestRegressor}, Xnew;
                   interpolation, weighted) -> Vector{Float64}

Median prediction from a fitted MLJ machine. Supports `interpolation` and `weighted`
keyword overrides.
"""
function QuantileRandomForests.MMI.predict_median(
    mach::MLJBase.Machine{QuantileRandomForestRegressor},
    Xnew;
    kwargs...,
)
    fr = _qrf_fitresult(mach)
    _check_table_columns(mach, Xnew)
    return QuantileRandomForests.MMI.predict_median(fr, Xnew; kwargs...)
end

QuantileRandomForests.MMI.predict_median(
    mach::MLJBase.Machine{QuantileRandomForestRegressor},
    X::MLJBase.AbstractNode,
) = MLJBase.node(QuantileRandomForests.MMI.predict_median, mach, X)

"""
    predict_mean(mach::Machine{QuantileRandomForestRegressor}, Xnew;
                 weighted) -> Vector{Float64}

Fast conditional mean prediction (`E[Y | X = x]`) from a fitted MLJ machine. Supports
the `weighted` keyword override.
"""
function QuantileRandomForests.MMI.predict_mean(
    mach::MLJBase.Machine{QuantileRandomForestRegressor},
    Xnew;
    kwargs...,
)
    fr = _qrf_fitresult(mach)
    _check_table_columns(mach, Xnew)
    return QuantileRandomForests.MMI.predict_mean(fr, Xnew; kwargs...)
end

QuantileRandomForests.MMI.predict_mean(
    mach::MLJBase.Machine{QuantileRandomForestRegressor},
    X::MLJBase.AbstractNode,
) = MLJBase.node(QuantileRandomForests.MMI.predict_mean, mach, X)

end # module
