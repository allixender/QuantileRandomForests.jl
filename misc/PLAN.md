# QuantileRandomForests.jl — Implementation Plan

Target repo: `/home/akmoch/dev/build/QuantileRandomForests.jl`
Environment rule: Always use `--project=/home/akmoch/dev/build/QuantileRandomForests.jl` with default `julia` (`1.12.7`). Never install packages globally.

## Checklist

- [x] **Step 1: Instantiate environment & capture baseline**
  - Instantiate folder environment (`Pkg.instantiate()`).
  - Run baseline `Pkg.test()` under `JULIA_NUM_THREADS=2` (52/52 passing).
  - Capture baseline observations: `DecisionTree.build_tree(..., -1, ...)` failure, `serialize`/`deepcopy` `NaN` reproduction, and 10-quantile prediction time + allocations.
- [x] **Step 2: Persist `misc/SPEC.md`, `misc/PLAN.md`, and `misc/IMPLEMENTATION_LOG.md`**
  - Record specification, ordered execution checklist, and baseline log.
- [x] **Step 3: Implement `FlatTree` routing & `QRFitResult` (`src/types.jl`, `src/tree_utils.jl`)**
  - Relax `QuantileRandomForestRegressor` constructor kwargs (`sampling_fraction::Real`, iterable `quantiles`, `Random.default_rng()`).
  - Add `FlatTree`, parameterize `QRFitResult{R}` with `flat_trees` and `n_features`, add `Base.show`.
  - Harden `_matrix64` (`missing`/non-numeric `ArgumentError`) and `_columnnames` (`Tables.schema` + empty row-tables).
  - Replace `objectid` leaf dicts with `_flatten_tree` / `_find_leaf_id`.
- [x] **Step 4: Fix `weighted_quantile` & optimize prediction (`src/quantiles.jl`, `src/predict.jl`)**
  - Fix exact-hit interpolation, zero-weight exclusion, `n==1` zero-weight, and argument validation in `weighted_quantile`.
  - Add multi-quantile `weighted_quantile(vals, wts, qs; method)` overload.
  - Add reusable scratch-buffer helpers (`_weighted_quantiles_from_pairs!`, `_unweighted_quantiles_from_vals!`) sorting once per sample with `QuickSort`.
  - Update `predict_quantiles` (dimension check, 0-row/0-quantile guard, L1 `x_buf`, unweighted fast path, skip `@spawn` for `nchunks == 1`) and `predict_median` (forward kwargs, `vec`).
- [x] **Step 5: Harden validation, MLJ interface & extension (`src/fit.jl`, `src/mlj_interface.jl`, `ext/QuantileRandomForestsMLJBaseExt.jl`, `Project.toml`, `src/QuantileRandomForests.jl`)**
  - Add `_validate_model`, non-empty `X` & finite `y` checks, and explicit `n_subfeatures == -1` resolution in `_fit_qrf`.
  - Harden `MMI.clean!` (`NaN`/`Inf`, `max_depth`, `n_subfeatures`, empty `quantiles`, negative `rng`) and update `MMI.predict` (`vec`).
  - Add `_check_table_columns` and `predict_median` kwarg forwarding in `QuantileRandomForestsMLJBaseExt`.
  - Move `Statistics` from `[deps]` to `[extras]`/`test` target in `Project.toml`.
- [x] **Step 6: Expand tests & update docs**
  - Add comprehensive `@testset`s in `test/runtests.jl` (serialization, `deepcopy`, `MLJBase.save`, `weighted_quantile` edge cases & multi-q, 0-row/0-quantile, wrong feature counts / reordered columns, `missing`/string tables, `n_subfeatures=-1`, `sampling_fraction=1`, `max_depth=0`/constant `y`, `clean!`/standalone `fit!` errors, extension errors, `show`, prediction equivalences).
  - Update `README.md`, `docs/src/manual/*.md`, and `misc/DESIGN.md` where inaccurate or outdated.
- [x] **Step 7: Final verification & log completion**
  - Run `Pkg.test()` with `JULIA_NUM_THREADS=1` and `JULIA_NUM_THREADS=2`.
  - Re-run the 10-quantile benchmark and compare against baseline in `misc/IMPLEMENTATION_LOG.md`.
  - Verify `git status`, `git diff`, and clean global Julia environment; finalize `misc/PLAN.md` and `misc/IMPLEMENTATION_LOG.md`.

## Phase 2: Single-Pass Mean + Quantiles Upgrade

- [x] **Step 1: Store `leaf_means` on `QRFitResult`** (`src/types.jl`, `src/tree_utils.jl`, `src/fit.jl`)
- [x] **Step 2: Implement `predict_mean` & `predict_mean_and_quantiles`** (`src/predict.jl`, `src/QuantileRandomForests.jl`)
- [x] **Step 3: Wire MLJ interface & non-piracy `MLJBase` extension** (`src/mlj_interface.jl`, `ext/QuantileRandomForestsMLJBaseExt.jl`)
- [x] **Step 4: Expand tests & update documentation** (`test/runtests.jl`, `README.md`, `docs/src/**`, `misc/SPEC.md`)
- [x] **Step 5: Verify `JULIA_NUM_THREADS=1` & `2` tests, ambiguity checks, and benchmark**

## Phase 3: Sort-Free Quantile Prediction (0.2.2, 2026-12-11)

- [x] **Step 1: Slot kernels** (`src/quantiles.jl`): `_TargetSlots` (distinct sorted targets + index → slot map), per-task `_SlotScratch`, `_order_touched!` (scan vs sort of touched slots), `_weighted_quantiles_from_slots!` (per-slot `W`, `w_min`, `w_max`) and `_unweighted_quantiles_from_slots!` (counts). The sort-based kernels are kept as the reference.
- [x] **Step 2: Prediction path** (`src/predict.jl`): `_quantile_plan` (sorted quantiles + permutation + slot table, built once per call, nothing new in `QRFitResult`), so `_predict_chunk!` accumulates into slots instead of gathering and sorting pairs.
- [x] **Step 3: Tests & docs**: reference-equivalence testset (bootstrap/subsample/heavy ties/tiny forest × all 5 methods × unsorted, duplicated and endpoint quantiles; scan-vs-sort ordering; slot table), manual pages, DESIGN.md section, version 0.2.2.
- [x] **Step 4: Verify** `JULIA_NUM_THREADS=1` and `2`, benchmark against the Phase 2 numbers, and the SoilDggsRF production bundle.

## Phase 4 (planned, 0.3.0): Explicit, Decomposition-Invariant Quantile Rule

**Why.** The current weighted rule gives every gathered *pair* its own plotting position.
When one training sample lands in leaves of different sizes across trees, its total weight
(Meinshausen's `w_i(x) = Σ_t 1{i ∈ leaf_t(x)} / (T m_t)`) is split into unequal pairs. The
quantile then depends on *how* that weight was split, not only on the weighted ECDF
`F̂(y | x) = Σ_i w_i(x) 1{Y_i ≤ y}`. That is an artefact of the implementation, not of the
estimator. It is also why the slot kernels need `w_min`/`w_max`, and why discontinuous
interpolation methods can flip under rounding.

**What.**

- [ ] 1. Add a model hyperparameter (default unchanged in 0.3.0) and matching `predict_*` keyword,
   e.g. `quantile_rule::Symbol = :pairs`, with
   - `:pairs` — current behaviour (per-pair positions, bit-compatible with 0.2.x),
   - `:ecdf` — one atom per distinct training target with merged weight `W_u`, plotting
     position `(cum_u - W_u/2) / total`, same five interpolation methods. In the slot kernel
     this drops `w_min`/`w_max` (positions come from `W` alone), so it is simpler and slightly
     faster.
   The pooled path already depends only on counts, but should still route through the
   same keyword, for one consistent definition.
- [ ] 2. Version bump to **0.3.0**. It's minor, not patch: a new hyperparameter changes the model
   struct, and `:ecdf` yields different (not just faster) quantiles. Persist the rule in
   `QRFitResult`. Results serialized by 0.2.x lack that field, so either provide a conversion
   (`QRFitResult` constructor from the 0.2.x field layout, defaulting to `:pairs`) or document
   that 0.2.x bundles must be loaded with 0.2.x.
- [ ] 3. Tests: `:ecdf` against an independent weighted-ECDF reference (merge per target, then
   `weighted_quantile`); `:ecdf` invariance under splitting a training sample's weight; `:pairs`
   unchanged against the sort-based reference kernels.
- [ ] 4. Docs: quantile_estimation.md (definition table for both rules), design.md decision row.
- [ ] 5. Consider switching the **default** to `:ecdf` only in a later breaking release, after
   downstream users (SoilDggsRF CV tables, national predictions) have re-run under it.

### Python parity — corrections found while reading `quantile-forest` 1.4.2

Read from the Cython source (`_quantile_forest_fast.pyx`, `_quantile_forest.py`):

- Fit sorts `y` once (`np.argsort`). Leaf lists store 1-based positions into the sorted
  targets, keeping bootstrap multiplicity. Prediction zeroes a dense `n_train` weight vector
  per sample, adds the weights, and makes one cumulative pass (`calc_weighted_quantile(...,
  issorted=True)`). There is no per-sample sort, and the prediction loop is single-threaded.
- `predict` defaults to `weighted_leaves=False`, which gives each in-bag occurrence weight 1
  (pooling). Meinshausen weighting (this package's D2 default) needs `weighted_leaves=True`.
- Its quantile rule is rank-based, `x = (N + 1 - 2C) q + C` with `C = 1` (a weighted
  NumPy-"linear"/type-7 analogue), not a Hazen midpoint. So even with matching weights, values
  differ slightly by convention.
- `quantiles="mean"` returns the pooled weighted mean of the gathered targets, while
  `predict_mean` here averages per-tree leaf means (random-forest convention).

- [x] Removed the claim in `quantile_estimation.md` that the Hazen position makes results
  comparable with quantile-forest. The in-bag-with-multiplicity claim in `how_it_works.md` is
  correct and stays.
- [ ] If exact cross-checks against quantile-forest are wanted, consider a `:type7` rule next
  to `:ecdf` (with `weighted_leaves=True` on the Python side).

### Later

- **Tree traversal** is the next ceiling (~16% before 0.2.2, now the largest share of quantile
  prediction): try feature-major batched traversal or `Float32` thresholds.
- Items under "Open work" in design.md (`OrderedFactor`, `:split` importance, probabilistic
  variant, registration).
