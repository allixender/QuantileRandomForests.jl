# QuantileRandomForests.jl — Implementation Log

## Environment
- **Date**: 2026-12-07
- **Julia**: `1.12.7` (`x64.linux.gnu`)
- **Project environment**: `/home/akmoch/dev/build/QuantileRandomForests.jl` (local `Manifest.toml`, gitignored; global `@v1.12` untouched)
- **Resolved key packages**:
  - `DecisionTree v0.12.4`
  - `MLJModelInterface v1.12.2`
  - `StatsBase v0.34.14`
  - `Tables v1.14.0`
  - Test extras: `MLJBase v1.15.5`, `StatisticalMeasures v0.3.9`

---

## Step 1: Baseline Capture

### Baseline Test Run
Command: `JULIA_NUM_THREADS=2 julia --project=/home/akmoch/dev/build/QuantileRandomForests.jl -e 'using Pkg; Pkg.test()'`
- Result: **52 / 52 passed** in 34.5s (note: `Pkg.test()` uses a sandboxed temp test env; pre-existing tests do not exercise serialization, 0-row inputs, `n_subfeatures = -1`, or `weighted_quantile` exact-hit/zero-weight edge cases).

### Baseline Diagnostics
1. **`DecisionTree.build_tree` with `n_subfeatures = -1`**:
   - Confirmed failure: `DecisionTree.build_tree(y, X, -1, -1, 5, 2, 0.0)` throws `String`: `"number of features -1 must be >= zero "`.
   - `build_tree` return types: `Root{Float64, Float64}` (`Node{Float64, Float64}`) on `Matrix{Float64}`; `Root{Int64, Float64}` (`Node{Int64, Float64}`) on `Matrix{Int}`.
   - `Node` fieldnames: `(:featid, :featval, :left, :right)`.
2. **Serialization & `deepcopy` `objectid` bug**:
   - `orig all finite? true`
   - `after serialize all NaN? true` (100% `NaN`s after `Serialization.serialize`/`deserialize`)
   - `after deepcopy all NaN? true` (100% `NaN`s after `deepcopy`)
3. **Zero-row prediction crash**:
   - Confirmed `cld(0, 1) == 0` causes `1:0:0` -> `ArgumentError("step cannot be zero")`.
4. **Baseline prediction benchmark** (`n_train=500`, `n_test=200`, `p=5`, `n_trees=100`, `min_samples_leaf=10`, 10 quantiles `0.05:0.1:0.95`, `JULIA_NUM_THREADS=2`, after warmup):
   - `weighted = true`: **188.51 ms**, **138,461,464 bytes** (~132.0 MiB)
   - `weighted = false`: **113.91 ms**, **138,461,464 bytes** (~132.0 MiB)

---

## Step 2: Spec, Plan & Log Persisted
- Created `misc/SPEC.md`, `misc/PLAN.md`, and `misc/IMPLEMENTATION_LOG.md`.

---

## Steps 3–5: Core Fixes, Validation & API Polish

### Changes Implemented
- **`src/types.jl`**:
  - Relaxed `QuantileRandomForestRegressor` kwargs: `sampling_fraction::Real`, iterable `quantiles` (`collect(Float64, quantiles)`), and `rng = Random.default_rng()`.
  - Added `FlatTree` contiguous routing struct and updated `QRFitResult{R}` (`trees::Vector{R}`, `flat_trees::Vector{FlatTree}`, `n_features::Int`), plus compact single-line `Base.show`.
- **`src/tree_utils.jl`**:
  - Replaced `objectid` leaf dicts and `_find_leaf`/`assign_leaf_ids!` with `_flatten_tree` and `@inline _find_leaf_id`.
  - Added `_coerce_real_matrix` and explicit `ArgumentError` messages for `missing` values, non-numeric columns, and 0-column tables.
  - Updated `_columnnames` to prefer `Tables.schema(X)` and safely return `Symbol[]` on empty row-tables.
- **`src/quantiles.jl`**:
  - Fixed exact-hit plotting-position interpolation (`p[start] == q`), zero-weight entry exclusion (including zero-weight `NaN`s and `n == 1, w == 0`), and validation of lengths, finite non-negative weights, finite `q ∈ [0, 1]`, and `method ∈ INTERPOLATION_METHODS`.
  - Added multi-quantile `weighted_quantile(vals, wts, qs::AbstractVector{<:Real}; method=:linear)`.
  - Added reusable scratch-buffer kernels `_weighted_quantiles_from_pairs!` and `_unweighted_quantiles_from_vals!` using single `QuickSort` per sample.
- **`src/predict.jl`**:
  - Added `size(X, 2) == fr.n_features` check before `@inbounds` traversal, 0-row / 0-quantile early return, L1-contiguous per-task row buffer (`x_buf`), unweighted fast path, and direct execution when `nchunks == 1`.
  - Updated `predict_median` to forward `interpolation`/`weighted` kwargs and return `vec(...)`.
- **`src/fit.jl`**:
  - Added `_validate_model`, non-empty `X` / finite `y` checks, and explicit resolution of `n_subfeatures == -1` to `max(1, round(Int, sqrt(p)))` (plus bounds check for `n_subfeatures > p`).
  - Narrowed `trees` type in `QRFitResult{R}` (`typed_trees = [t for t in trees]`).
- **`src/mlj_interface.jl`**:
  - Hardened `MMI.clean!` against `NaN`/`Inf`, `max_depth < -1`, `n_subfeatures < -1`, empty `quantiles`, and negative `Int` `rng`; used `vec(...)` in single-quantile `MMI.predict`.
- **`ext/QuantileRandomForestsMLJBaseExt.jl`**:
  - Added `_check_table_columns(mach, Xnew)` using `MLJBase.report(mach).features` (catching reordered/missing columns when calling `predict_quantiles`/`predict_median` on a machine) and forwarded `kwargs...` in `predict_median`.
  - Note: Initially checked `mach.report` directly (which is MLJBase's internal `Dict`), caught by the new column-order tests and fixed to `MLJBase.report(mach)`.
- **`Project.toml` & `src/QuantileRandomForests.jl`**:
  - Moved unused `Statistics` from `[deps]` to `[extras]`/`[targets].test`, removed `using Statistics` from `src/QuantileRandomForests.jl`, and declared `Serialization` in `[extras]`/`[compat]`/`[targets].test` for the test suite.

---

## Step 6: Tests & Documentation
- Expanded `test/runtests.jl` from 52 assertions to **224 assertions** across 20 `@testset` blocks covering serialization (`Serialization`, `deepcopy`, `MLJBase.save`/`machine`), `weighted_quantile` edge cases & multi-quantile overload, 0-row/0-quantile inputs, dimension & table column-order/schema checks, `missing`/string table errors, `n_subfeatures = -1`, `sampling_fraction = 1`, `max_depth = 0`/constant `y`, `clean!`/standalone `fit!` validation errors, extension error paths, `Base.show`, and unweighted/batch prediction equivalence.
- Updated `README.md`, `docs/src/manual/hyperparameters.md`, `docs/src/manual/quantile_estimation.md`, `docs/src/manual/how_it_works.md`, `docs/src/manual/performance.md`, and `misc/DESIGN.md` to match the updated implementation and defaults.

---

## Step 7: Final Verification & Benchmark Comparison

### Test Runs (Sandboxed, `JULIA_PKG_OFFLINE=true`)
- `JULIA_NUM_THREADS=1`: **224 / 224 passed** (0 failed, 0 errored, 46.2s)
- `JULIA_NUM_THREADS=2`: **224 / 224 passed** (0 failed, 0 errored, 45.0s)

### Prediction Benchmark Comparison
Workload: `n_train=500`, `n_test=200`, `p=5`, `n_trees=100`, `min_samples_leaf=10`, 10 quantiles (`0.05:0.1:0.95`), `JULIA_NUM_THREADS=2`, measured after warmup:

| Mode | Baseline Time | After Time | Baseline Allocated | After Allocated |
|---|---:|---:|---:|---:|
| `weighted = true` | 188.51 ms | **106.42 ms** | 138,461,464 bytes (132.0 MiB) | **256,776 bytes (250.8 KiB)** |
| `weighted = false` | 113.91 ms | **32.74 ms** | 138,461,464 bytes (132.0 MiB) | **100,984 bytes (98.6 KiB)** |

---

## Phase 2: Single-Pass Mean + Quantiles Upgrade

### Design & Implementation Notes
- Stored `leaf_means::Vector{Vector{Float64}}` on `QRFitResult{R}` during `build_tree_and_map` / `_fit_qrf`.
- Extended `MMI.predict_mean` and `MMI.predict_median` directly (and re-exported both from `QuantileRandomForests`), eliminating the prior `predict_median` namespace collision with `MLJModelInterface` / `MLJBase` (`QuantileRandomForests.predict_mean === MLJBase.predict_mean === MMI.predict_mean` and `QuantileRandomForests.predict_median === MLJBase.predict_median === MMI.predict_median`).
- Implemented `_predict_mean_chunk!` for $O(T \cdot \text{depth})$ conditional mean prediction without leaf-index gathering or sorting, and updated `_predict_chunk!` with `mean_out::Union{Nothing,Vector{Float64}}` so `predict_mean_and_quantiles` computes `(mean = ..., quantiles = ...)` in a single traversal pass while `predict_quantiles` compiles out mean accumulation.
- Wired `MMI.predict_mean` / `MMI.predict_median` model methods in `src/mlj_interface.jl` (supporting `rows=...` and `evaluate(...; operation=predict_mean)`), and specialized `Machine{QuantileRandomForestRegressor}` methods (plus `AbstractNode` disambiguation) alongside `predict_mean_and_quantiles(mach, Xnew; ...)` in `ext/QuantileRandomForestsMLJBaseExt.jl`.
- Updated `test/runtests.jl` (305/305 tests passing, including `Test.detect_ambiguities`, `DecisionTree.apply_tree` RF-mean equivalence, skewed target sanity check, 0-row/0-quantile checks, `evaluate(...; operation=predict_mean)`, and serialization round-trips) and docs (`README.md`, `docs/src/api.md`, `docs/src/manual/{prediction_api,how_it_works,performance}.md`, `misc/SPEC.md`).

### Phase 2 Verification & Benchmark
- `JULIA_NUM_THREADS=1` `Pkg.test()`: **305 / 305 passed** (0 failed, 0 errored, 52.2s)
- `JULIA_NUM_THREADS=2` `Pkg.test()`: **305 / 305 passed** (0 failed, 0 errored, 50.9s)
- Benchmark (`n_train=500`, `n_test=200`, `p=5`, `n_trees=100`, `min_samples_leaf=10`, 10 quantiles `0.05:0.1:0.95`, `JULIA_NUM_THREADS=2`, after warmup):

| Call | Mode | Time | Allocated |
|---|---|---:|---:|
| `predict_quantiles` | `weighted = true` | 84.54 ms | 256,808 bytes |
| `predict_mean_and_quantiles` | `weighted = true` | 81.54 ms | 258,504 bytes |
| `predict_mean` | `weighted = true` | **16.9 ms** | **3,072 bytes** |
| `predict_quantiles` | `weighted = false` | 32.04 ms | 101,016 bytes |
| `predict_mean_and_quantiles` | `weighted = false` | 32.28 ms | 102,712 bytes |
| `predict_mean` | `weighted = false` | **19.6 ms** | **3,072 bytes** |

---

## Phase 3: Sort-Free Quantile Prediction (0.2.2, 2026-12-11)

### Motivation
Profiling the SoilDggsRF national res-14 prediction (500 trees, `n_train = 3,014`, **948 distinct targets**, ~3,181 gathered pairs per query) showed the per-query `sort!(pairs)` taking **74%** of `predict_mean_and_quantiles`, with tree traversal at 16%. `quantile-forest` 1.4.2 (read from its Cython source) avoids this by sorting `y` once at fit time and adding weights into a dense sorted-target vector at predict time.

### Versioning & superseded branch
Developed against local 0.1.0 (`6fe0348`) and first labelled 0.1.1; rebased onto `origin/main` v0.2.1 (`b17d079`, CI/doc changes only, no source changes) and released as **0.2.2**. The planned rule option moves to 0.3.0. This supersedes the WIP branch `perf/grouped-quantile-sort` (`7167b5f`, 2026-12-09), which grouped occurrences per training sample and sorted the groups per query. Same reconstruction idea (group total + min/max occurrence weight); here the distinct targets are sorted once per call instead. Head-to-head on a SOC-shaped forest (n_train 3014, 500 trees, leaf 5, 20k rows, 8 threads, weighted/pooled): 293 distinct y: orig 0.80/0.50 s, branch 0.51/0.43 s, this 0.39/0.33 s; 2,975 distinct y: 0.81/0.56, 0.49/0.42, 0.48/0.38 s. Both match the sort-based results equally (pooled bit-identical, weighted max |Δ| ≈ 1.4e-10).

### Design & Implementation Notes
- Distinct training targets are sorted once **per predict call** (`_TargetSlots`). `QRFitResult` is unchanged, so 0.2.1 serialized results load and predict.
- The weighted kernel keeps per-slot `(W, w_min, w_max)`: the first and last pair of a run of equal values in the `(value, weight)`-sorted list sit at `B + w_min/2` and `B + W - w_max/2`, and interpolation only ever crosses run boundaries. The pooled kernel keeps integer counts.
- Touched slots are ordered by a full scan when `U ≤ 8 · touched`, otherwise by sorting the touched list (`_order_touched!`). Both give the same order, covered by tests.
- The sort-based kernels (`_weighted_quantiles_from_pairs!`, `_unweighted_quantiles_from_vals!`) remain as the reference the tests compare against.
- Equivalence: the pooled path is bit-identical. The weighted path matches to floating-point summation order (`:linear` within 1e-9 × target range in tests). The methods that jump exactly at a plotting position (`:lower`, `:higher`, `:nearest`, `:midpoint`) can take the neighbouring value when `q` hits a position within rounding. q = 0.5 with symmetric leaf weights does this, which surfaced for `:midpoint` during testing.

### Verification & Benchmark
- `JULIA_NUM_THREADS=1` `Pkg.test()`: **405 / 405 passed** (19.96 s). `JULIA_NUM_THREADS=2`: **405 / 405 passed** (19.3 s). The new reference-equivalence testset has 47 checks.
- Micro-benchmark, same data for both versions (`n_train=500`, `n_test=200`, `p=5`, `n_trees=100`, `min_samples_leaf=10`, 10 quantiles `0.05:0.1:0.95`, `JULIA_NUM_THREADS=2`, minimum of 20 after warmup; the 0.2.1 copy was taken with `git archive HEAD`):

| Mode | 0.2.1 | 0.2.2 | 0.2.1 Allocated | 0.2.2 Allocated |
|---|---:|---:|---:|---:|
| `weighted = true` | 8.42 ms | **1.45 ms** (5.8×) | 295,776 bytes | **100,128 bytes** |
| `weighted = false` | 3.51 ms | **1.06 ms** (3.3×) | 113,792 bytes | **100,128 bytes** |

- SoilDggsRF `f1_r14_prod` bundle, 60,000 Tartu rows, 8 threads, `qs = [0.95, 0.05, 0.5, 0.25, 0.5]`: `predict_mean_and_quantiles` **1.88 s → 0.58 s**, pooled `predict_quantiles` 1.11 s → 0.45 s. Means identical; pooled quantiles bit-identical; weighted 91.2% bit-identical, max |Δ| `7.67e-11`, **0 differences after `Float32` cast**.
