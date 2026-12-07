# QuantileRandomForests.jl — Improvement & Hardening Specification

This specification defines the bug fixes, robustness hardening, API polish, and performance improvements for `QuantileRandomForests.jl`, preserving the locked design decisions D1–D6 recorded in [`DESIGN.md`](DESIGN.md).

## 1. Preserved Invariants

- **D1–D6 unchanged**: `QuantileRandomForestRegressor` remains an `MLJModelInterface.Deterministic` model whose `predict` returns the median (or the single configured quantile when `length(quantiles) == 1`); weighted Meinshausen-exact quantiles remain the default; in-bag leaf membership with multiplicity is preserved; all five interpolation methods (`:linear`, `:lower`, `:higher`, `:midpoint`, `:nearest`) and Hazen plotting positions (`cumw - w/2`) are preserved.
- **`QRFitResult.y_train` ordering**: Stores training targets in original row order (required by `mach.fitresult.y_train == y[idx]`).
- **`fitted_params(mach).trees`**: Continues exposing the vector of `DecisionTree.Root` trees (used by `_impurity_importances` and downstream inspection).
- **`QuantileRandomForestRegressor` constructor**: Does *not* auto-clean invalid parameters on construction so `MLJModelInterface.clean!` continues returning non-empty correction messages when given out-of-range inputs.

## 2. Flat Routing Trees & Serialization Safety

- **Problem**: `QRFitResult.leaf_id_maps` keyed leaves by `objectid(leaf)`. Because `DecisionTree.Leaf` contains a mutable vector, its `objectid` changes across `Serialization.serialize`/`deserialize` (`MLJ.save`/`machine(path)`) and `deepcopy`, causing all predictions after deserialization or copying to silently return `NaN`.
- **Contract**:
  - Introduce `FlatTree`: contiguous arrays `featid::Vector{Int32}` (`0` for leaves, `> 0` for split feature index), `threshold::Vector{Float64}`, `left::Vector{Int32}` (left child index for internal nodes; `1`-based leaf ID for leaves), and `right::Vector{Int32}` (right child index for internal nodes; `0` for leaves).
  - Replace `leaf_id_maps` on `QRFitResult{R}` with `flat_trees::Vector{FlatTree}` and add `n_features::Int`.
  - Parameterize `QRFitResult{R}` so `trees::Vector{R}` is concretely typed when all trees share the same `Root{S,T}` type.
  - `Serialization.serialize`/`deserialize`, `MLJ.save`/`machine(path)`, and `deepcopy` must produce bit-identical predictions to the original fit result/machine.

## 3. `weighted_quantile` Contract

- **Signatures**:
  - `weighted_quantile(vals::AbstractVector{<:Real}, wts::AbstractVector{<:Real}, q::Real; method::Symbol=:linear) -> Float64`
  - `weighted_quantile(vals::AbstractVector{<:Real}, wts::AbstractVector{<:Real}, qs::AbstractVector{<:Real}; method::Symbol=:linear) -> Vector{Float64}`
- **Validation**:
  - `length(vals) == length(wts)` or throw `DimensionMismatch`.
  - `method in (:linear, :lower, :higher, :midpoint, :nearest)` or throw `ArgumentError`.
  - Every `q` must satisfy `isfinite(q) && 0.0 <= q <= 1.0` or throw `ArgumentError`.
  - Every weight `w` must satisfy `isfinite(w) && w >= 0` or throw `ArgumentError`.
- **Semantics & Edge Cases**:
  - **Zero-weight exclusion**: Entries with `w == 0` are ignored before checking values (so zero-weight entries, including zero-weight `NaN`s, cannot affect bounds or poison results).
  - **Empty / all-zero weights**: Returns `NaN` (including `n == 1` with `w[1] == 0`).
  - **Single positive-weight element**: Returns `Float64(v[1])`.
  - **`NaN` in positive-weight values**: Returns `NaN`.
  - **Exact plotting-position hit**: When `p[start] == q` for `1 <= start <= k`, returns `Float64(v[start])` directly for *all* five interpolation methods (fixing `:higher` and `:midpoint` overshooting on exact hits).
  - **Multi-quantile overload**: Sorts `(v, w)` pairs once and evaluates all `qs`, matching elementwise calls to `weighted_quantile(vals, wts, q; method)`.

## 4. Hyperparameter, Data & Schema Validation

- **`MMI.clean!` (`QuantileRandomForestRegressor`)**:
  - Guards `NaN`/`Inf` in `sampling_fraction` and `quantiles` using `isfinite`.
  - Validates and resets: `n_trees < 1 -> 100`, `max_depth < -1 -> -1`, `min_samples_leaf < 1 -> 5`, `min_samples_split < 2 -> 2`, `n_subfeatures < -1 -> 0`, `!isfinite(sampling_fraction) || sampling_fraction <= 0 -> 0.7`, invalid `interpolation -> :linear`, empty or invalid/non-finite `quantiles -> [0.1, 0.5, 0.9]`, negative `Int` `rng -> Random.default_rng()`.
- **Standalone `_fit_qrf` / `fit!`**:
  - Validates hyperparameters (via `_validate_model`, throwing `ArgumentError`), non-empty `X` (`n >= 1`, `p >= 1`), `length(y) == n` (`DimensionMismatch`), and all-finite `y` (`ArgumentError`).
  - Explicitly resolves `n_subfeatures == -1` to `max(1, round(Int, sqrt(p)))` before calling `DecisionTree.build_tree` (which rejects `-1` directly), and throws `ArgumentError` if `n_subfeatures > p`.
- **Input table coercion (`_matrix64`, `_columnnames`)**:
  - `_matrix64` gives explicit `ArgumentError` messages when a table contains `missing` or non-`Real` columns.
  - `_columnnames` uses `Tables.schema(X)` when available and safely handles empty row-tables (returning `Symbol[]`) without throwing on `first(Tables.rows(X))`.
- **Predict-time dimension & table schema checks**:
  - `predict_quantiles` checks `size(X, 2) == fr.n_features` (`DimensionMismatch`) before `@inbounds` traversal.
  - `QuantileRandomForestsMLJBaseExt` (`predict_quantiles(mach, Xnew)` and `predict_median(mach, Xnew)`) verifies that table column names and order in `Xnew` match `mach.report.features` (`ArgumentError` on mismatch/reordering).

## 5. Prediction Engine & Performance

- **Single sort per sample**: Within each worker chunk, gather `(y, w)` pairs once per sample (or `y` values once when `weighted=false`), sort once with `QuickSort`, and evaluate all requested quantiles via reusable scratch buffers (`pairs`, `pbuf`, `vb`, `x_buf`) — zero per-sample heap allocations after warmup.
- **L1 row buffer**: Copy each query row `X[s, :]` into a contiguous per-task `x_buf::Vector{Float64}` so inner tree traversal walks contiguous memory rather than strided column-major views.
- **True unweighted fast path**: When `weighted == false`, gather values into `vb::Vector{Float64}`, sort once, and evaluate at `pos = q * k + 0.5` without allocating or scanning weights.
- **Boundary cases & task overhead**: Early-return `Matrix{Float64}(undef, ns, nq)` when `ns == 0 || nq == 0` (fixes 0-row `StepRange` crash), and execute `_predict_chunk!` directly without spawning tasks when `nchunks == 1`.

## 6. API Ergonomics & Packaging Cleanup

- Relax `QuantileRandomForestRegressor` constructor kwargs: `sampling_fraction::Real = 0.7`, `quantiles = [0.1, 0.5, 0.9]` (any iterable of reals, converted to `Vector{Float64}`), and `rng::Union{Int,AbstractRNG} = Random.default_rng()`.
- Accept arbitrary real iterables (tuples, ranges, vectors) for `quantiles` in `predict_quantiles`.
- Add compact single-line `Base.show(io::IO, fr::QRFitResult)`.
- Forward `interpolation` and `weighted` kwargs in `predict_median` (for both `QRFitResult` and `Machine`) and return `vec(...)` instead of slicing `[:, 1]`.
- Move unused `Statistics` from `[deps]` to `[extras]` / `test` target in `Project.toml` and drop `using Statistics` from `src/QuantileRandomForests.jl`.

## 7. Deferred / Needs Explicit User Decision

The following items are documented here and intentionally *not* implemented without explicit user approval:

1. **Per-sample weight aggregation vs per-tree entries under Hazen plotting positions**: Currently `predict_quantiles(..., weighted=true)` pushes one `(y_train[i], 1/(T*m_t))` entry per tree occurrence rather than aggregating weights per unique training sample `i`. Under `cumw - w/2`, aggregating per sample (or by unique `y`) subtly alters interpolated quantiles when samples repeat across trees. Kept unchanged to preserve numerical parity until explicitly decided.
2. **`OrderedFactor` input support (G1 open work)**: Routing ordered factors through `MMI.int`.
3. **`:split` feature importance (G3 open work)**: Requires adding a new hyperparameter to `QuantileRandomForestRegressor`.
4. **Probabilistic companion model (G4b open work)**: Exporting a separate `MLJModelInterface.Probabilistic` regressor.
5. **`MMI.update` fast path**: Avoiding tree refit when only prediction-time fields (`quantiles`, `interpolation`, `weighted`) change on an MLJ machine.
6. **Standalone `feature_importances(fr)` & `predict_quantiles(mach, X; rows=...)`**: Convenience APIs beyond the current MLJ/fitresult split.

---

## 8. Single-Pass Mean + Quantiles Upgrade

- **`QRFitResult.leaf_means`**: Store `leaf_means::Vector{Vector{Float64}}` computed at fit time (`NaN` for empty leaves, otherwise mean of `y_train` over `leaf_indices[t][lid]`).
- **Public API**:
  - Export `predict_mean` (`MMI.predict_mean` extended directly) and `predict_mean_and_quantiles`.
  - Extend `MMI.predict_median` directly as well so `QuantileRandomForests.predict_mean === MLJBase.predict_mean === MMI.predict_mean` and `QuantileRandomForests.predict_median === MLJBase.predict_median === MMI.predict_median` with zero export collisions.
  - `predict_mean(fr_or_mach, X; weighted=fr.weighted) -> Vector{Float64}`: traverses `FlatTree`s in `O(T * depth)` without gathering leaf indices or sorting (`weighted=true` equals `(1/T) * sum_t mean(leaf_t(x))`, identical to standard RF; `weighted=false` averages all pooled leaf values).
  - `predict_mean_and_quantiles(fr_or_mach, X; quantiles=..., interpolation=..., weighted=...) -> (; mean, quantiles)`: accumulates leaf means in the same tree-traversal pass as `predict_quantiles`, returning `NamedTuple{(:mean, :quantiles), Tuple{Vector{Float64}, Matrix{Float64}}}`.
  - `MLJ.predict` remains median-only (preserving D6).
- **MLJ integration without piracy**:
  - Define `MMI.predict_mean(::QuantileRandomForestRegressor, fitresult::QRFitResult, Xmatrix)` and `MMI.predict_median(::QuantileRandomForestRegressor, fitresult::QRFitResult, Xmatrix)` in `src/mlj_interface.jl` (enabling `rows=...` and `evaluate(...; operation=predict_mean)`).
  - Specialize extension `predict_mean` and `predict_median` methods on `MLJBase.Machine{QuantileRandomForestRegressor}` (plus `AbstractNode` disambiguation methods) in `ext/QuantileRandomForestsMLJBaseExt.jl` so non-QRF models are untouched and `detect_ambiguities` is clean.
