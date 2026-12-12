# Design notes

Implementation rationale and interface planning for `QuantileRandomForests.jl` — why
the package looks the way it does, what was deliberately left out, and what is still
open. User-facing documentation lives in the [README](../README.md) and in `docs/`
(`julia --project=docs docs/make.jl`).

## Locked design decisions

These were settled before the first implementation and are not re-litigated;
everything below assumes them.

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | Full package with `src/` split into modules + a test suite. | Reusable via `using`, rather than a script. |
| D2 | **Weighted, Meinshausen-exact** quantiles are the default aggregation. | Faithful to the paper and to scikit-garden / sklearn-quantile. Correct under variable leaf sizes, which pooling is not. Pooling is kept as an option. |
| D3 | **In-bag leaf membership.** Each leaf stores the bootstrap (in-bag) training indices, with multiplicity. | Matches all three Python references, and reproduces bootstrap-count weighting. |
| D4 | **Integer leaf IDs + stored indices.** Per tree: contiguous `FlatTree` routing arrays (originally `Dict{UInt64,Int}` via `objectid`, replaced by `FlatTree` for serialization safety) plus `Vector{Vector{Int}}` (leaf id → original training indices). | Allocation-free array routing at predict; O(1) cache-friendly gather. Indices into a shared `y_train`, never copies of `y`. |
| D5 | **Five interpolation methods**: `:linear` (default), `:lower`, `:higher`, `:midpoint`, `:nearest`. | Parity with NumPy and quantile-forest. |
| D6 | The MLJ model is **`Deterministic`**; `predict` returns the median (`q = 0.5`). Arbitrary quantiles go through the exported `predict_quantiles`. | Drop-in for `RandomForestRegressor`; mirrors quantile-forest's `default_quantiles = 0.5`. |

Two consequences worth restating, because they surprise people:

- **The median is not the mean.** On a skewed target, `predict` (median, L1-optimal)
  will lose to a mean-predicting random forest on RMSE while beating it on MAE. That
  is D6 working as intended, not a defect — judge the model on MAE or pinball loss.
- **Weighted ≠ pooling** whenever leaf sizes vary. The difference is expected; the
  default is the exact one.

## MLJ interface hardening

*Status: **G1, G2, G3 and G4a implemented 2026-07-28**. G4b remains deliberately out of
scope. Kept here as the rationale for why the interface looks the way it does.*

The v0.1 MLJ interface worked — `machine` / `fit!` / `predict` / `evaluate` / `TunedModel`
all functioned — but implemented a thinner slice of `MLJModelInterface` than it should.
The four gaps below were found by comparing [`mlj_interface.jl`](../src/mlj_interface.jl)
against **`MLJDecisionTreeInterface` v0.4.4**
(`~/.julia/packages/MLJDecisionTreeInterface/CXTSl/src/MLJDecisionTreeInterface.jl`),
which wraps the same `DecisionTree.jl` backend and is therefore the natural reference
for what a correct interface looks like here.

**None of the locked decisions D1–D6 were touched.** `predict` still returns the median
and the model is still `Deterministic`. All predictions are bit-identical before and
after — verified on the SOC dataset (`sum(predict)`, per-quantile column sums, and the
5-fold CV measurement all matched to the last digit).

### G1 — `input_scitype` was narrower than what the model accepts ✅

We declared `input_scitype = MMI.Table(MMI.Continuous)`. The reference declares
`Table(Continuous, Count, OrderedFactor)`.

Consequence: MLJ emitted a scitype warning on every `machine(model, X, y)` whenever `X`
contained integer columns — which is exactly what a one-hot encoder produces. The same
data fed to `RandomForestRegressor pkg=DecisionTree` warned not at all. Cosmetic
(`fit` coerced to `Float64` regardless), but it made the model look broken next to its
drop-in counterpart.

**Now:** `input_scitype = MMI.Table(MMI.Continuous, MMI.Count)`.

`OrderedFactor` is deliberately **not** claimed: the internal `_matrix64` cannot convert
a `CategoricalValue`. Supporting ordered factors honestly means routing them through
`MMI.int` first — a separate piece of work, and until it is done, claiming the scitype
would be a lie that fails at `fit` instead of at the scitype check.

### G2 — No data front end (`reformat` / `selectrows`) ✅

`MMI.fit` used to convert the table itself:

```julia
X_mat = Float64.(MMI.matrix(X))     # inside fit — every call, every fold
```

This opted out of MLJ's data front end. Under `evaluate(..., resampling=CV(nfolds=5))`
MLJ row-subsets the **table** (e.g. a `DataFrame`) once per fold, and we rebuilt a matrix
from scratch inside every one of the five `fit` calls. Resampling and tuning are built
around the front end; a model that does not implement it pays the conversion on every
fold, every tuning candidate, every repeat.

The reference implements it as:

```julia
_columnnames(X) = _columnnames(X, Val(Tables.columnaccess(X))) |> collect
_columnnames(X, ::Val{true})  = Tables.columnnames(Tables.columns(X))
_columnnames(X, ::Val{false}) = Tables.columnnames(first(Tables.rows(X)))

# for fit:
MMI.reformat(::Regressor, X, y)                = (Tables.matrix(X), float(y), _columnnames(X))
MMI.selectrows(::TreeModel, I, Xm, y, meta...) = (view(Xm, I, :), view(y, I), meta...)
# for predict:
MMI.reformat(::TreeModel, X)          = (Tables.matrix(X),)
MMI.selectrows(::TreeModel, I, Xm)    = (view(Xm, I, :),)
```

Table→matrix now happens **once** per `evaluate`, and each fold is a cheap `view`.

**Consequence, done:** `selectrows` hands back `SubArray`s, so the concrete type
annotations were relaxed to `AbstractMatrix{<:Real}` / `AbstractVector{<:Real}` in
[`fit.jl`](../src/fit.jl), [`predict.jl`](../src/predict.jl) and
[`tree_utils.jl`](../src/tree_utils.jl). Only `y` is materialised (it is stored in the fit
result); the feature matrix is never copied per fold.

#### What G2 actually bought — measured, not assumed

On the SOC dataset this is **not a speedup**. `evaluate` with `CV(nfolds=5)` and 766
trees took 2.31 / 2.23 / 2.21 s before and 2.32 / 2.26 / 2.08 s after: unchanged, because
tree building dominates and the data handling is a rounding error at this size. What
the front end removes is the per-fold table subsetting and matrix rebuild:

| data (rows × cols) | table-subset per `evaluate` | front end | allocations |
|---|---|---|---|
| 969 × 16 (SOC) | 0.22 ms | 0.02 ms | 1.8 MB → 0.1 MB |
| 10 000 × 51 | 3.11 ms | 0.41 ms | 50.4 MB → 4.1 MB |
| 100 000 × 101 | 114.91 ms | 3.40 ms | 978 MB → 81 MB |

So G2 is primarily a **correctness / conformance** change — it makes the model honour
the interface contract that resampling and tuning are written against, and it is what
supplies the column names G3 needs. The allocation savings scale with the data and only
become interesting well above this dataset's size.

### G3 — Feature importances were not exposed ✅

`feature_importances(mach)` did not work because we never declared it. `DecisionTree.jl`
already computes the raw material: `impurity_importance=true` is its **default**, so
`Root.featim` was already populated on every tree we built — nothing about fitting had
to change.

```julia
using MLJ, QuantileRandomForests
mach = machine(model, X, y); fit!(mach)
feature_importances(mach)     # [:clay => 0.633, :slope => 0.077, :tri => 0.065, …]
```

Returns `Symbol => Float64` pairs sorted descending, summing to 1. Aggregation replicates
`DecisionTree._build_forest`: normalize each tree's `featim` to sum 1, add, divide by the
tree count — we hold a plain `Vector` of `Root`s rather than a `DecisionTree.Ensemble`, so
this is done in `_impurity_importances` rather than read off `Ensemble.featim`.

One deliberate divergence: a tree with no splits has `sum(featim) == 0`, and normalizing
it yields `NaN`s that would poison the whole vector. Such trees are skipped; DecisionTree
does not guard this. The divisor stays the full tree count, matching its convention.

Only `:impurity` importance is supported. The reference also offers `:split` via a
`feature_importance::Symbol` hyperparameter; adding that would mean adding a
hyperparameter to the model struct, which was out of scope here.

Feature **names** come from G2 (`_columnnames(X)` threaded through `reformat` into
`report`) — which is why G2 had to land first.

### G4a — Quantiles were only reachable through `mach.fitresult` ✅

Usage used to require reaching into machine internals *and* redoing the table conversion
by hand:

```julia
predict_quantiles(mach.fitresult, Float64.(MLJ.matrix(X)); quantiles=[0.05, 0.5, 0.95])
```

**Now** all of these work:

```julia
predict_quantiles(mach, X; quantiles=[0.05, 0.5, 0.95])            # machine + table
predict_quantiles(mach.fitresult, X; quantiles=[0.05, 0.5, 0.95])  # fitresult + table
predict_quantiles(mach.fitresult, Xmatrix; quantiles=…)            # as before
predict_median(mach, X)
```

The machine methods live in a **package extension**
([`ext/QuantileRandomForestsMLJBaseExt.jl`](../ext/QuantileRandomForestsMLJBaseExt.jl)),
loaded automatically when MLJBase is present — so the core package keeps its light
dependency set and `Machine` is dispatched on precisely, rather than via an `(Any, Any)`
catch-all method. Composite machines (pipelines, tuned models) do not expose an inner
`QRFitResult`; those raise a clear error naming the problem instead of failing deeper in.

`predict` still returns the median: **D6 untouched**.

### G4b — Probabilistic variant (NOT implemented, deliberately)

Making the model `MMI.Probabilistic` and returning a per-row empirical distribution would
let `predict_mean`, `predict_median` and `quantile.(ŷ, q)` all work through standard MLJ
verbs, and would unlock MLJ's probabilistic measures. It is the most idiomatic MLJ answer
for a quantile forest — but it **contradicts locked decision D6** and allocates one
distribution object per predicted row.

If it is ever wanted, the conventional pattern is to export it as a **second** model type
alongside the Deterministic one rather than converting this one — that keeps the
drop-in-for-`RandomForestRegressor` property that motivated D6.

### Not gaps (deliberate differences)

- `sampling_fraction` — the reference constrains it to `0 < _ ≤ 1`; we allow `≥ 1.0` to
  mean a full bootstrap with replacement. Intentional, see the hyperparameter table in
  the README.
- `clean!` written by hand rather than via `MMI.@mlj_model` field constraints. The macro
  would be terser, but it *throws* on an out-of-range value where our `clean!` resets it
  with a message. Current behaviour is the friendlier one; revisit only if we register
  the package.

## Implementation pitfalls

Recorded because each one cost time, and each is easy to reintroduce.

1. **Traverse `tree.node`, never `tree`.** `DecisionTree.build_tree` returns a
   `Root{S,T}` wrapping the node, with fields `(:node, :n_feat, :featim)`. Leaf ID
   assignment walks `tree.node` as well.
2. **`build_tree` is positional**: `(labels, features, n_subfeatures, max_depth,
   min_samples_leaf, min_samples_split, min_purity_increase; rng, impurity_importance)`.
   Pass `min_purity_increase = 0.0` explicitly when you also pass `rng`; feature
   subsampling RNG goes in the `rng` **keyword**.
3. **Store indices, not `y` copies** (D4); route in-bag draws with multiplicity (D3).
4. **Thread safety**: one independent `MersenneTwister` per tree, never a shared RNG.
5. **Per-*task* buffers** for `(values, weights)` at predict time. **Never** size buffers
   by `Threads.nthreads()` and index them with `Threads.threadid()`: under an interactive
   thread pool (`julia -t 3,1`) `threadid()` can exceed `nthreads()` → `BoundsError`, and
   tasks may migrate between threads mid-loop, so two tasks can share a buffer. Chunk the
   sample range, `Threads.@spawn` one task per chunk, allocate buffers inside the task.
   Fixed 2026-07-28.
6. **Empty leaf at predict** (query lands where no in-bag sample did): skip that tree; if
   a row ends up with no values at all, emit `NaN`.
6b. **Non-finite features**: `NaN < t` is always `false`, so a `NaN` feature takes the
   right branch of every split. Reject non-finite `X` at fit; at predict, emit a `NaN`
   row instead of routing (checked while copying the row into the per-task buffer).
6c. **MLJBase passes only `reformat(model, Xnew)[1]` to `predict`.** A second element in
   the predict-side front-end tuple is silently dropped, so column names travel inside a
   single `_NamedFeatures(matrix, names)` wrapper. Keep a plain-matrix `selectrows` too:
   `predict(mach; rows=...)` with cached data selects rows of the *training* matrix.
7. **`sampling_fraction ≥ 1.0`** ⇒ bootstrap *with* replacement; `< 1.0` ⇒ subsample
   *without* replacement.
8. Always operate in the local project environment (`julia --project=.`).

## Benchmark findings (SOC dataset, 2026-07-31)

From a tuned three-way comparison (`QuantileRandomForestRegressor` vs.
`RandomForestRegressor` vs. EvoTrees) on a soil-organic-carbon dataset, n = 969, a
727/242 outer split, 40 tuning evaluations per model. Recorded here because the
conclusions are about *this model*, not about that script.

- **QRF hit 0.9008 held-out coverage against a nominal 0.90**, with 0 quantile
  crossings. `EvoTreeGaussian` matched the coverage and was slightly sharper (mean width
  17.87 vs. 18.67) but lost on 2 of 3 pinball losses.
- **QRF had the best MAE (4.57) and the worst RMSE (9.58).** This is D6 on a
  right-skewed target (skewness 2.21, median 4.6, max 60): the median is L1-optimal, the
  mean L2-optimal. Expect the same split on any skewed target.
- **TPE tuning did not beat a Latin-hypercube baseline** on the 5-D forest spaces (RF
  6.706 LHC vs. 6.750 TPE; QRF 6.921 LHC vs. 6.906 TPE) — both differences within noise.
  Do not claim a tuner win on this evidence.

## Sort-free quantile prediction (0.2.2, 2026-12-11)

Prediction used to gather every (value, weight) pair over all trees and sort them per query.
On the SoilDggsRF production forest (500 trees, 3,014 training samples, 948 distinct targets,
~3,181 pairs per query) that sort was **74%** of `predict_mean_and_quantiles`, and tree
traversal 16%. It now accumulates weights into the distinct training targets, which are sorted
once per call (`_TargetSlots`), and evaluates the existing plotting-position definition from
per-slot `(W, w_min, w_max)` (weighted) or counts (pooled):

- Mean: identical. Pooled quantiles: bit-identical. Weighted quantiles: within 7.7e-11 for
  `:linear` on 60,000 production rows (0 of 180,000 values differ after a `Float32` cast).
- Speed: 1.88 s → 0.58 s for weighted mean + 3 quantiles over 60,000 rows (8 threads); pooled
  1.11 s → 0.45 s.
- `QRFitResult` is unchanged (the slot table is built per call), so results serialized by
  0.2.1 still load and predict.
- The sort-based kernels stay in `src/quantiles.jl` as the reference the test suite checks
  against.

A decomposition-invariant quantile rule and the Python-parity corrections are planned
separately in [PLAN.md](PLAN.md) (Phase 4).

## Open work

See [`SPEC.md`](SPEC.md), [`PLAN.md`](PLAN.md), and [`IMPLEMENTATION_LOG.md`](IMPLEMENTATION_LOG.md)
for the subsequent bug-fix, validation, and performance hardening pass (including replacing
`objectid` leaf maps with `FlatTree` routing for serialization safety and sorting once per
sample). Items remaining out of scope or needing explicit decisions:

- **`OrderedFactor` inputs** — needs `MMI.int` routing in `_matrix64` before the scitype
  can honestly be claimed (G1).
- **`:split` feature importance** — needs a `feature_importance::Symbol` hyperparameter
  on the model struct (G3).
- **Probabilistic variant** — only as a second model type, and only if D6 is explicitly
  reopened (G4b).
- **Python parity check** — fit both this package and `quantile-forest` on the same CSV
  and compare coverage and quantile ordering (not exact values; the RNGs differ). Use
  `max_samples_leaf=None`, `weighted_quantile=True`, `aggregate_leaves_first=True` **and
  `weighted_leaves=True`** on the Python side. `quantile-forest` defaults to
  `weighted_leaves=False`, which is pooling, not D2. Even then its quantile rule differs (see
  [PLAN.md](PLAN.md), Phase 4).
- **Registration** — would make `clean!`-vs-`@mlj_model` worth revisiting.
