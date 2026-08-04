"""
    QuantileRandomForestsMLJBaseExt

Loaded automatically when both `QuantileRandomForests` and `MLJBase` are in play
(so also under plain `using MLJ`, which re-exports MLJBase).

Adds machine-level methods so quantiles can be read off a fitted machine directly,
instead of reaching into `mach.fitresult` and converting the table by hand:

```julia
predict_quantiles(mach, Xnew; quantiles=[0.05, 0.5, 0.95])   # instead of
predict_quantiles(mach.fitresult, Float64.(MLJ.matrix(Xnew)); quantiles=…)
```

`predict` on the machine still returns the median — this is additive and does not
change the model's `Deterministic` contract.
"""
module QuantileRandomForestsMLJBaseExt

using QuantileRandomForests
using MLJBase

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
        "itself to use predict_quantiles."))
    return fr
end

"""
    predict_quantiles(mach::Machine, Xnew; quantiles, interpolation, weighted)

Predict conditional quantiles from a fitted MLJ machine. `Xnew` is a table (or a real
matrix). Returns an `(n_samples, n_quantiles)` matrix. See
[`QuantileRandomForests.predict_quantiles`](@ref) for the keyword arguments.
"""
QuantileRandomForests.predict_quantiles(mach::MLJBase.Machine, Xnew; kwargs...) =
    QuantileRandomForests.predict_quantiles(_qrf_fitresult(mach), Xnew; kwargs...)

"""
    predict_median(mach::Machine, Xnew) -> Vector{Float64}

Median prediction from a fitted MLJ machine. Equivalent to `predict(mach, Xnew)` for
this model, provided for symmetry with `predict_quantiles`.
"""
QuantileRandomForests.predict_median(mach::MLJBase.Machine, Xnew) =
    QuantileRandomForests.predict_median(_qrf_fitresult(mach), Xnew)

end # module
