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
