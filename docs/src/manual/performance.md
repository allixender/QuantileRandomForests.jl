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
- Prediction reuses one `(values, weights)` **buffer pair per task**, so there is no
  per-sample heap allocation.
- Each leaf lookup is one `objectid` hash plus a direct vector index.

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
gathering, plus a sort of the gathered values per quantile call. Larger
`min_samples_leaf` means more values gathered per tree, so prediction gets *slower* as
leaves get bigger — the opposite of what happens at fit time.

Requesting many quantiles is cheap: the values are gathered once per sample and reused
for every quantile in the call. Prefer one call with `quantiles=[0.05, 0.5, 0.95]` over
three calls with one quantile each.

## Practical notes

- The pooling path (`weighted=false`) skips the weight bookkeeping and is somewhat
  faster, at the cost of exactness under uneven leaf sizes. See
  [Quantile estimation](@ref).
- Under `evaluate` / `TunedModel`, the model's data front end converts the input table
  to a matrix **once** and serves each fold as a `view`, so no per-fold conversion is
  paid. On small data this is a rounding error next to tree building; the allocation
  savings become interesting well above ~10 000 rows. Measurements are in the
  [Design notes](@ref).
- Profile with `@time` and `@profview` before tuning any of this. On typical tabular
  data, tree building dominates everything else.
