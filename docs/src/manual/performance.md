```@meta
CurrentModule = QuantileRandomForests
```

# Performance and threading

## Parallelism

**Fitting** parallelizes over trees with `Threads.@threads`. **Prediction** splits the
samples into contiguous chunks with one `Threads.@spawn`ed task per chunk. Neither
does anything useful on a single-threaded Julia, so start it with

```bash
julia -t auto          # or: JULIA_NUM_THREADS=4 julia
```

Each tree gets an **independent** `MersenneTwister`, seeded from the model's `rng`.
RNGs are never shared across threads, so results are reproducible for a fixed seed
regardless of thread count.

## Memory

- Leaves store **indices** into a single shared copy of `y_train`, not copies of the
  target values.
- Prediction copies each query row into an L1-contiguous buffer and reuses per-task
  scratch buffers (`pairs`/`pbuf` for weighted, `vb` for pooling), avoiding per-sample
  heap allocations after warmup.
- Each tree is stored as a contiguous [`FlatTree`](@ref) routing array plus direct vector
  indexing into `leaf_indices` (no `Dict` hashing or dynamic dispatch).
- The original `DecisionTree.Root` objects are kept by default for `fitted_params`, but
  are not used for prediction and duplicate the leaf contents: about 40 % of the fit
  result (measured: 5.9 of 13.5 MiB for 200 trees on 2000 × 5). Fit with
  `keep_trees = false` to drop them; predictions and importances are unchanged.

!!! warning "Buffers belong to tasks, not to threads"
    An earlier version sized the prediction buffers `Threads.nthreads()` and indexed
    them with `Threads.threadid()`. That crashes with a `BoundsError` under an
    interactive thread pool (`julia -t 3,1`), where `threadid()` can exceed
    `nthreads()`, and it is unsound in general because a task may migrate between
    threads mid-loop. Scratch space is now allocated *inside* each spawned task. If you
    write similar code, do the same.

## Cost model

Fitting is dominated by tree building: roughly ``O(n_\text{trees} \cdot n \log n \cdot
p_\text{sub})``, where ``n`` is the subsample size and ``p_\text{sub}`` the number of
features tried per split. `max_depth` and `min_samples_leaf` bound tree size; both cap
memory and time.

Prediction cost per query is ``O(T \cdot (\text{depth} + \bar{m}))`` for the routing and
weight accumulation, plus one ascending pass over the distinct training targets the query
touched. There is **no per-query sort**: each call sorts the distinct training targets once
(``O(n \log n)``), and every query adds its leaf weights into those slots. The ordered pass costs
``O(\min(U, k \log k))``, where ``U`` is the number of distinct targets and ``k`` the number touched.
Larger `min_samples_leaf` still means more weight updates per tree, so quantile prediction gets
*slower* as leaves get bigger — the opposite of what happens at fit time.

Earlier versions (≤ 0.2.1) sorted all ``T \cdot \bar{m}`` gathered (value, weight) pairs for
every query. On a 500-tree, 3,014-sample soil-carbon forest (948 distinct targets,
~3,200 pairs per query) that sort was 74% of quantile prediction time. Removing it made
`predict_mean_and_quantiles` 3.2× faster (60,000 rows, 8 threads), with identical means,
bit-identical pooled quantiles, and weighted quantiles within 1e-10.

By contrast, `predict_mean` uses precomputed `leaf_means` and runs in
``O(T \cdot \text{depth})`` with zero leaf-index gathering and zero sorting, while
`predict_mean_and_quantiles` computes both the mean and all requested quantiles in a
single traversal pass.

Requesting many quantiles is cheap: the weights are accumulated **once per sample** and a
single ascending pass serves every quantile in the call. Prefer one call with
`quantiles=[0.05, 0.5, 0.95]` over three calls with one quantile each.

## Practical notes

- The pooling path (`weighted=false`) skips weight pairs and cumulative weight
  normalization, making it faster when leaves are roughly uniform in size. See
  [Quantile estimation](@ref).
- Under `evaluate` / `TunedModel`, the model's data front end converts the input table
  to a matrix **once** and serves each fold as a `view`, so no per-fold conversion is
  paid. On small data this is a rounding error next to tree building; the allocation
  savings become interesting well above ~10 000 rows. Measurements are in the
  [Design notes](@ref).
- Profile with `@time` and `@profview` before tuning any of this. On typical tabular
  data, tree building dominates everything else.
