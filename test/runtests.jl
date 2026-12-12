using Test
using Random
using Serialization
using Statistics
using QuantileRandomForests
const QRF = QuantileRandomForests
const MMI = QuantileRandomForests.MMI
import MLJBase
import StatisticalMeasures

struct _DummyDet <: MMI.Deterministic end
MMI.fit(::_DummyDet, ::Int, Xd, yd) = (:dummy, nothing, nothing)
MMI.predict(::_DummyDet, ::Symbol, Xd) = zeros(MLJBase.nrows(Xd))

@testset "QuantileRandomForests" begin

    rng = Random.MersenneTwister(42)
    n = 300
    X = randn(rng, n, 3)
    y = 2.0 .* X[:, 1] .+ 0.5 .* randn(rng, n)
    X_tbl = MLJBase.table(X)

    @testset "weighted_quantile basics" begin
        v = collect(1.0:9.0)
        w = ones(9)
        # Equal weights, linear ≈ ordinary quantile behaviour (monotone, in-range).
        @test QRF.weighted_quantile(v, w, 0.0) == 1.0
        @test QRF.weighted_quantile(v, w, 1.0) == 9.0
        med = QRF.weighted_quantile(v, w, 0.5)
        @test 4.0 <= med <= 6.0
        # Interpolation methods bracket linear.
        q = 0.37
        lo = QRF.weighted_quantile(v, w, q; method=:lower)
        hi = QRF.weighted_quantile(v, w, q; method=:higher)
        li = QRF.weighted_quantile(v, w, q; method=:linear)
        @test lo <= li <= hi
        @test QRF.weighted_quantile(v, w, q; method=:midpoint) == (lo + hi) / 2
        # Weighting shifts the quantile: heavy weight on large values ⇒ larger median.
        w2 = [1.0, 1, 1, 1, 1, 1, 1, 1, 100]
        @test QRF.weighted_quantile(v, w2, 0.5) > med
        # Degenerate inputs.
        @test isnan(QRF.weighted_quantile(Float64[], Float64[], 0.5))
        @test QRF.weighted_quantile([3.0], [1.0], 0.5) == 3.0
    end

    @testset "clean! rejects bad hyperparameters" begin
        m = QuantileRandomForestRegressor(n_trees=0, min_samples_leaf=0,
                                          interpolation=:bogus, quantiles=[0.5, 1.5])
        msg = MMI.clean!(m)
        @test m.n_trees == 100
        @test m.min_samples_leaf == 5
        @test m.interpolation == :linear
        @test m.quantiles == [0.1, 0.5, 0.9]
        @test !isempty(msg)
    end

    @testset "standalone fit + quantile ordering" begin
        model  = QuantileRandomForestRegressor(n_trees=50, rng=1)
        result = QRF.fit!(model, Float64.(X), y)

        X_test = randn(Random.MersenneTwister(99), 20, 3)
        qpreds = predict_quantiles(result, Float64.(X_test); quantiles=[0.1, 0.5, 0.9])

        @test size(qpreds) == (20, 3)
        @test all(qpreds[:, 1] .<= qpreds[:, 2] .+ 1e-10)
        @test all(qpreds[:, 2] .<= qpreds[:, 3] .+ 1e-10)
        @test all(isfinite, qpreds)
    end

    @testset "MLJ machine fit + predict" begin
        model = QuantileRandomForestRegressor(n_trees=50, rng=1)
        mach  = MLJBase.machine(model, X_tbl, y)
        MLJBase.fit!(mach, verbosity=0)

        yhat = MLJBase.predict(mach, X_tbl)
        @test length(yhat) == n
        @test cor(yhat, y) > 0.7

        fp = MLJBase.fitted_params(mach)
        @test fp.n_trees == 50
        @test fp.n_train == n
    end

    @testset "statistical coverage" begin
        rng2    = Random.MersenneTwister(7)
        n_train = 500
        n_test  = 200
        X_tr    = randn(rng2, n_train, 2)
        y_tr    = sin.(X_tr[:, 1]) .+ 0.4 .* randn(rng2, n_train)
        X_te    = randn(rng2, n_test, 2)
        y_te    = sin.(X_te[:, 1]) .+ 0.4 .* randn(rng2, n_test)

        model  = QuantileRandomForestRegressor(n_trees=100, min_samples_leaf=10, rng=7)
        result = QRF.fit!(model, Float64.(X_tr), y_tr)
        qpreds = predict_quantiles(result, Float64.(X_te); quantiles=[0.1, 0.9])

        coverage = mean((y_te .>= qpreds[:, 1]) .& (y_te .<= qpreds[:, 2]))
        @test coverage >= 0.70
    end

    @testset "interpolation methods" begin
        model  = QuantileRandomForestRegressor(n_trees=50, min_samples_leaf=8, rng=3)
        result = QRF.fit!(model, Float64.(X), y)
        X_test = Float64.(randn(Random.MersenneTwister(5), 30, 3))
        lo = predict_quantiles(result, X_test; quantiles=[0.6], interpolation=:lower)[:, 1]
        li = predict_quantiles(result, X_test; quantiles=[0.6], interpolation=:linear)[:, 1]
        hi = predict_quantiles(result, X_test; quantiles=[0.6], interpolation=:higher)[:, 1]
        @test all(isfinite, li)
        @test all(lo .<= li .+ 1e-10)
        @test all(li .<= hi .+ 1e-10)
    end

    @testset "weighted vs pooling both work" begin
        model  = QuantileRandomForestRegressor(n_trees=60, min_samples_leaf=8, rng=11)
        result = QRF.fit!(model, Float64.(X), y)
        X_test = Float64.(randn(Random.MersenneTwister(13), 25, 3))
        qw = predict_quantiles(result, X_test; quantiles=[0.1, 0.5, 0.9], weighted=true)
        qp = predict_quantiles(result, X_test; quantiles=[0.1, 0.5, 0.9], weighted=false)
        for q in (qw, qp)
            @test all(isfinite, q)
            @test all(q[:, 1] .<= q[:, 2] .+ 1e-10)
            @test all(q[:, 2] .<= q[:, 3] .+ 1e-10)
        end
    end

    @testset "MLJ evaluate integration" begin
        rng3 = Random.MersenneTwister(42)
        m = 200
        Xe = randn(rng3, m, 2)
        ye = Xe[:, 1] .+ 0.1 .* randn(rng3, m)
        model = QuantileRandomForestRegressor(n_trees=20, rng=42)
        res = MLJBase.evaluate(model, MLJBase.table(Xe), ye;
                               resampling=MLJBase.CV(nfolds=3), measure=StatisticalMeasures.rmse)
        @test res.measurement[1] < 1.0
    end

    # ---- MLJ interface hardening (G1–G4a) ----

    @testset "input_scitype accepts Count columns" begin
        # A one-hot encoder emits integer columns; those must not trip the scitype
        # check. Guards G1 against silently reverting to Table(Continuous).
        Xc = (a = collect(1:n), b = X[:, 2], c = X[:, 3])
        @test MLJBase.scitype(Xc) <: MMI.input_scitype(QuantileRandomForestRegressor)

        model = QuantileRandomForestRegressor(n_trees=20, rng=1)
        mach  = MLJBase.machine(model, Xc, y)
        MLJBase.fit!(mach, verbosity=0)
        @test length(MLJBase.predict(mach, Xc)) == n
    end

    @testset "data front end selects the right rows" begin
        # THE critical G2 test. A wrong reformat/selectrows pairing fails silently by
        # training on misaligned rows, so compare a machine fitted on `rows=idx`
        # against a standalone fit on exactly those rows. Same seed + same data ⇒
        # bit-identical forests, so any row mismatch shows up immediately.
        idx   = collect(1:2:n)
        model = QuantileRandomForestRegressor(n_trees=30, rng=99)

        mach = MLJBase.machine(model, X_tbl, y)
        MLJBase.fit!(mach, rows=idx, verbosity=0)

        direct = QRF.fit!(model, X[idx, :], y[idx])

        @test MLJBase.predict(mach, X_tbl) ≈ predict_median(direct, X)
        @test mach.fitresult.y_train == y[idx]
        @test length(mach.fitresult.y_train) == length(idx)
    end

    @testset "reformat is equivalent to manual conversion" begin
        model = QuantileRandomForestRegressor(n_trees=25, rng=5)
        mach  = MLJBase.machine(model, X_tbl, y)
        MLJBase.fit!(mach, verbosity=0)
        direct = QRF.fit!(model, X, y)
        @test MLJBase.predict(mach, X_tbl) ≈ predict_median(direct, X)
    end

    @testset "feature importances" begin
        # y depends on column :a only, so :a must rank first.
        rng4 = Random.MersenneTwister(2024)
        Xf = (a = randn(rng4, n), b = randn(rng4, n), c = randn(rng4, n))
        yf = 3.0 .* Xf.a .+ 0.05 .* randn(rng4, n)

        model = QuantileRandomForestRegressor(n_trees=50, rng=2024)
        mach  = MLJBase.machine(model, Xf, yf)
        MLJBase.fit!(mach, verbosity=0)

        @test MMI.reports_feature_importances(QuantileRandomForestRegressor)
        fi = MLJBase.feature_importances(mach)
        @test length(fi) == 3
        @test Set(first.(fi)) == Set([:a, :b, :c])
        @test first(fi[1]) == :a                       # names carried through correctly
        @test issorted(last.(fi), rev=true)            # descending, as MLJDT does
        @test sum(last.(fi)) ≈ 1.0 atol = 1e-8         # normalized per tree, averaged
        @test all(>=(0.0), last.(fi))
    end

    @testset "table + machine input for predict_quantiles (G4a)" begin
        model = QuantileRandomForestRegressor(n_trees=40, rng=17)
        mach  = MLJBase.machine(model, X_tbl, y)
        MLJBase.fit!(mach, verbosity=0)

        qs = [0.1, 0.5, 0.9]
        q_mat = predict_quantiles(mach.fitresult, X; quantiles=qs)
        # fitresult + table
        @test predict_quantiles(mach.fitresult, X_tbl; quantiles=qs) ≈ q_mat
        # machine + table / matrix (needs the MLJBase extension to be loaded)
        @test predict_quantiles(mach, X_tbl; quantiles=qs) ≈ q_mat
        @test predict_quantiles(mach, X; quantiles=qs) ≈ q_mat
        @test predict_median(mach, X_tbl) ≈ q_mat[:, 2]
        # and it still matches what MLJ's own predict returns
        @test MLJBase.predict(mach, X_tbl) ≈ q_mat[:, 2]
    end

    @testset "standalone fit! accepts tables and non-Float64 matrices" begin
        model = QuantileRandomForestRegressor(n_trees=20, rng=8)
        r_mat = QRF.fit!(model, X, y)
        r_tbl = QRF.fit!(model, X_tbl, y)
        @test predict_median(r_tbl, X) ≈ predict_median(r_mat, X)

        Xi = round.(Int, 10 .* X)                       # Count-like integer matrix
        r_int = QRF.fit!(model, Xi, y)
        @test all(isfinite, predict_median(r_int, Xi))
    end

    @testset "serialization and deepcopy" begin
        model = QuantileRandomForestRegressor(n_trees=30, rng=42)
        fr = QRF.fit!(model, X, y)
        X_test = randn(Random.MersenneTwister(101), 25, 3)
        q_orig = predict_quantiles(fr, X_test; quantiles=[0.05, 0.5, 0.95])

        # Standalone Serialization round-trip
        io = IOBuffer()
        serialize(io, fr)
        seekstart(io)
        fr_deser = deserialize(io)
        q_deser = predict_quantiles(fr_deser, X_test; quantiles=[0.05, 0.5, 0.95])
        @test all(isfinite, q_deser)
        @test q_deser == q_orig

        # deepcopy round-trip
        fr_dc = deepcopy(fr)
        q_dc = predict_quantiles(fr_dc, X_test; quantiles=[0.05, 0.5, 0.95])
        @test all(isfinite, q_dc)
        @test q_dc == q_orig

        # MLJBase.save / machine(path) round-trip
        mach = MLJBase.machine(model, X_tbl, y)
        MLJBase.fit!(mach, verbosity=0)
        yhat_orig = MLJBase.predict(mach, X_tbl)
        qm_orig = predict_quantiles(mach, X_tbl; quantiles=[0.1, 0.5, 0.9])

        mio = IOBuffer()
        MLJBase.save(mio, mach)
        seekstart(mio)
        mach_loaded = MLJBase.machine(mio)
        yhat_loaded = MLJBase.predict(mach_loaded, X_tbl)
        qm_loaded = predict_quantiles(mach_loaded, X_tbl; quantiles=[0.1, 0.5, 0.9])
        @test all(isfinite, yhat_loaded)
        @test all(isfinite, qm_loaded)
        @test yhat_loaded == yhat_orig
        @test qm_loaded == qm_orig
    end

    @testset "weighted_quantile edge cases and multi-quantile" begin
        # Exact hits on plotting position must return exact value across all methods
        for m in QRF.INTERPOLATION_METHODS
            @test weighted_quantile([1.0, 2.0, 3.0], ones(3), 0.5; method=m) == 2.0
            @test weighted_quantile(collect(1.0:7.0), ones(7), 0.5; method=m) == 4.0
        end

        # Zero-weight entries must be ignored
        @test weighted_quantile([0.0, 10.0, 20.0], [0.0, 1.0, 1.0], 0.0) == 10.0
        @test weighted_quantile([10.0, 20.0, 999.0], [1.0, 1.0, 0.0], 1.0) == 20.0
        @test weighted_quantile([1.0, 100.0, 3.0], [1.0, 0.0, 1.0], 0.5) == 2.0
        @test isnan(weighted_quantile([5.0], [0.0], 0.5))
        @test isnan(weighted_quantile([1.0, 2.0], [0.0, 0.0], 0.5))
        @test weighted_quantile([NaN, 5.0], [0.0, 1.0], 0.5) == 5.0
        @test isnan(weighted_quantile([NaN, 5.0], [1.0, 1.0], 0.5))

        # Input validation errors
        @test_throws DimensionMismatch weighted_quantile([1.0, 2.0], [1.0], 0.5)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, -0.5], 0.5)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, Inf], 0.5)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, NaN], 0.5)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, 1.0], -0.1)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, 1.0], 1.1)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, 1.0], NaN)
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, 1.0], 0.5; method=:bogus)

        # Multi-quantile overload matches single-quantile calls across all methods
        vals = [10.0, 2.0, 7.0, 4.0, 7.0, 15.0, 1.0]
        wts  = [1.0, 0.5, 2.0, 1.5, 0.0, 3.0, 1.0]
        qs   = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
        for m in QRF.INTERPOLATION_METHODS
            multi = weighted_quantile(vals, wts, qs; method=m)
            single = [weighted_quantile(vals, wts, q; method=m) for q in qs]
            @test multi == single
        end
        @test weighted_quantile(vals, wts, Float64[]) == Float64[]
        @test_throws ArgumentError weighted_quantile(vals, wts, [0.5, 1.2])
        @test_throws ArgumentError weighted_quantile([1.0, 2.0], [1.0, -1.0], Float64[])
    end

    @testset "zero-row, zero-quantile, and dimension/schema checks" begin
        model = QuantileRandomForestRegressor(n_trees=20, rng=12)
        Xt = (a = X[:, 1], b = X[:, 2], c = X[:, 3])
        mach = MLJBase.machine(model, Xt, y)
        MLJBase.fit!(mach, verbosity=0)
        fr = mach.fitresult

        # 0-row matrix and empty tables
        X0 = Matrix{Float64}(undef, 0, 3)
        @test size(predict_quantiles(fr, X0; quantiles=[0.1, 0.5, 0.9])) == (0, 3)
        @test predict_median(fr, X0) == Float64[]

        Xt0 = (a = Float64[], b = Float64[], c = Float64[])
        @test size(predict_quantiles(fr, Xt0)) == (0, 3)
        @test size(predict_quantiles(mach, Xt0)) == (0, 3)
        @test predict_median(mach, Xt0) == Float64[]
        @test MLJBase.predict(mach, Xt0) == Float64[]

        Xrow0 = NamedTuple{(:a, :b), Tuple{Float64, Float64}}[]
        fr2 = QRF.fit!(model, X[:, 1:2], y)
        @test size(predict_quantiles(fr2, Xrow0)) == (0, 3)

        # 0 quantiles
        @test size(predict_quantiles(fr, X[1:5, :]; quantiles=Float64[])) == (5, 0)

        # Wrong feature counts (including 0-row matrices)
        @test_throws DimensionMismatch predict_quantiles(fr, randn(5, 2))
        @test_throws DimensionMismatch predict_quantiles(fr, randn(5, 4))
        @test_throws DimensionMismatch predict_quantiles(fr, Matrix{Float64}(undef, 0, 2))

        # Reordered / mismatched table columns on Machine
        X_reordered = (b = X[:, 2], a = X[:, 1], c = X[:, 3])
        X_missing_col = (a = X[:, 1], b = X[:, 2])
        @test_throws ArgumentError predict_quantiles(mach, X_reordered)
        @test_throws ArgumentError predict_median(mach, X_reordered)
        @test_throws ArgumentError predict_quantiles(mach, X_missing_col)

        # Missing / non-numeric columns and 0-column tables
        X_miss_tbl = (a = [1.0, missing], b = [2.0, 3.0], c = [4.0, 5.0])
        X_str_tbl  = (a = ["x", "y"], b = [2.0, 3.0], c = [4.0, 5.0])
        @test_throws ArgumentError QRF.fit!(model, X_miss_tbl, [1.0, 2.0])
        @test_throws ArgumentError QRF.fit!(model, X_str_tbl, [1.0, 2.0])
        @test_throws ArgumentError QRF.fit!(model, NamedTuple(), Float64[])
        @test_throws ArgumentError predict_quantiles(fr, X_miss_tbl)
        @test_throws ArgumentError predict_quantiles(fr, X_str_tbl)
    end

    @testset "hyperparameter edge cases and validation" begin
        # n_subfeatures = -1 (sqrt(p)), sampling_fraction = 1 (Int), tuple/range quantiles
        rng5 = Random.MersenneTwister(55)
        X9 = randn(rng5, 120, 9)
        y9 = X9[:, 1] .- 0.5 .* X9[:, 2] .+ 0.2 .* randn(rng5, 120)

        m_sqrt = QuantileRandomForestRegressor(
            n_trees=25, n_subfeatures=-1, sampling_fraction=1,
            quantiles=(0.2, 0.5, 0.8), rng=55,
        )
        fr_sqrt = QRF.fit!(m_sqrt, X9, y9)
        qs_sqrt = predict_quantiles(fr_sqrt, X9[1:10, :]; quantiles=0.2:0.3:0.8)
        @test size(qs_sqrt) == (10, 3)
        @test all(isfinite, qs_sqrt)

        @test_throws ArgumentError QRF.fit!(
            QuantileRandomForestRegressor(n_subfeatures=10, rng=1), X9, y9)

        # max_depth = 0 & constant target y (no splits) + feature_importances
        X_const_t = (a = X[:, 1], b = X[:, 2], c = X[:, 3])
        y_const = fill(5.0, n)
        m_stump = QuantileRandomForestRegressor(n_trees=15, max_depth=0, rng=7)
        mach_c = MLJBase.machine(m_stump, X_const_t, y_const)
        MLJBase.fit!(mach_c, verbosity=0)
        @test all(==(5.0), MLJBase.predict(mach_c, X_const_t))
        fi_c = MLJBase.feature_importances(mach_c)
        @test all(==(0.0), last.(fi_c))

        # Single-quantile model via MLJBase.predict
        m90 = QuantileRandomForestRegressor(n_trees=30, quantiles=[0.9], rng=17)
        mach90 = MLJBase.machine(m90, X_tbl, y)
        MLJBase.fit!(mach90, verbosity=0)
        @test MLJBase.predict(mach90, X_tbl) ==
            predict_quantiles(mach90, X_tbl; quantiles=[0.9])[:, 1]

        # predict_median kwargs forwarding
        m_def = QuantileRandomForestRegressor(n_trees=25, rng=19)
        mach_def = MLJBase.machine(m_def, X_tbl, y)
        MLJBase.fit!(mach_def, verbosity=0)
        @test predict_median(mach_def, X_tbl; interpolation=:lower, weighted=false) ==
            predict_quantiles(mach_def, X_tbl; quantiles=[0.5], interpolation=:lower, weighted=false)[:, 1]
        @test predict_median(mach_def.fitresult, X; interpolation=:higher, weighted=false) ==
            predict_quantiles(mach_def.fitresult, X; quantiles=[0.5], interpolation=:higher, weighted=false)[:, 1]

        # Extended MMI.clean! checks (NaN, Inf, bounds, empty quantiles, negative rng)
        m_bad = QuantileRandomForestRegressor(
            n_trees=0, max_depth=-2, min_samples_leaf=0, min_samples_split=1,
            n_subfeatures=-2, sampling_fraction=NaN, interpolation=:bad,
            quantiles=Float64[], rng=-5,
        )
        msg = MMI.clean!(m_bad)
        @test !isempty(msg)
        @test m_bad.n_trees == 100
        @test m_bad.max_depth == -1
        @test m_bad.min_samples_leaf == 5
        @test m_bad.min_samples_split == 2
        @test m_bad.n_subfeatures == 0
        @test m_bad.sampling_fraction == 0.7
        @test m_bad.interpolation == :linear
        @test m_bad.quantiles == [0.1, 0.5, 0.9]
        @test m_bad.rng isa AbstractRNG

        m_nanq = QuantileRandomForestRegressor(sampling_fraction=Inf, quantiles=[0.5, NaN])
        @test !isempty(MMI.clean!(m_nanq))
        @test m_nanq.sampling_fraction == 0.7
        @test m_nanq.quantiles == [0.1, 0.5, 0.9]

        # Standalone fit! error checks
        @test_throws ArgumentError QRF.fit!(QuantileRandomForestRegressor(n_trees=0), X, y)
        @test_throws ArgumentError QRF.fit!(QuantileRandomForestRegressor(max_depth=-2), X, y)
        @test_throws ArgumentError QRF.fit!(QuantileRandomForestRegressor(sampling_fraction=NaN), X, y)
        @test_throws ArgumentError QRF.fit!(QuantileRandomForestRegressor(quantiles=Float64[]), X, y)
        @test_throws ArgumentError QRF.fit!(QuantileRandomForestRegressor(rng=-1), X, y)
        @test_throws ArgumentError QRF.fit!(m_def, Matrix{Float64}(undef, 0, 3), Float64[])
        @test_throws ArgumentError QRF.fit!(m_def, Matrix{Float64}(undef, 3, 0), [1.0, 2.0, 3.0])
        @test_throws DimensionMismatch QRF.fit!(m_def, X, y[1:end-1])
        y_nan = copy(y); y_nan[1] = NaN
        @test_throws ArgumentError QRF.fit!(m_def, X, y_nan)
    end

    @testset "non-finite features: rejected at fit, NaN rows at predict" begin
        m = QuantileRandomForestRegressor(n_trees=30, rng=21)

        # Fit: NaN / Inf anywhere in X is rejected (matrix, table, MLJ machine)
        Xn = copy(X); Xn[7, 2] = NaN
        Xi = copy(X); Xi[3, 1] = -Inf
        @test_throws ArgumentError QRF.fit!(m, Xn, y)
        @test_throws ArgumentError QRF.fit!(m, Xi, y)
        @test_throws ArgumentError QRF.fit!(m, (a = Xn[:, 1], b = Xn[:, 2], c = Xn[:, 3]), y)
        err = try QRF.fit!(m, Xn, y); nothing catch e; e end
        @test occursin("row 7, column 2", sprint(showerror, err))
        mach_bad = MLJBase.machine(m, MLJBase.table(Xn), y)
        @test_throws Exception MLJBase.fit!(mach_bad, verbosity=0)

        # Predict: rows with non-finite features are NaN, other rows unaffected
        fr = QRF.fit!(m, X, y)
        Xq = X[1:6, :]
        Xq_bad = copy(Xq); Xq_bad[2, 1] = NaN; Xq_bad[5, 3] = Inf
        good = [1, 3, 4, 6]
        for w in (true, false)
            ref = predict_quantiles(fr, Xq; weighted=w)
            got = predict_quantiles(fr, Xq_bad; weighted=w)
            @test all(isnan, got[[2, 5], :])
            @test got[good, :] == ref[good, :]

            μ = predict_mean(fr, Xq_bad; weighted=w)
            @test isnan(μ[2]) && isnan(μ[5])
            @test μ[good] == predict_mean(fr, Xq; weighted=w)[good]

            res = predict_mean_and_quantiles(fr, Xq_bad; weighted=w)
            @test isequal(res.mean, μ)
            @test isequal(res.quantiles, got)
        end
        @test isnan.(predict_median(fr, Xq_bad)) == [false, true, false, false, true, false]

        # Through MLJ predict as well
        mach = MLJBase.machine(m, MLJBase.table(X), y)
        MLJBase.fit!(mach, verbosity=0)
        ŷ = MLJBase.predict(mach, MLJBase.table(Xq_bad))
        @test isnan(ŷ[2]) && isnan(ŷ[5]) && !any(isnan, ŷ[good])
    end

    @testset "feature names stored and checked on every table path" begin
        m  = QuantileRandomForestRegressor(n_trees=20, rng=22)
        Xt = (a = X[:, 1], b = X[:, 2], c = X[:, 3])
        Xr = (b = X[:, 2], a = X[:, 1], c = X[:, 3])        # same columns, reordered
        Xw = (a = X[:, 1], b = X[:, 2], d = X[:, 3])        # wrong name

        # Standalone: table fit records names, matrix fit records none
        fr_t = QRF.fit!(m, Xt, y)
        fr_m = QRF.fit!(m, X, y)
        @test fr_t.feature_names == [:a, :b, :c]
        @test isempty(fr_m.feature_names)
        for f in (predict_quantiles, predict_median, predict_mean, predict_mean_and_quantiles)
            @test_throws ArgumentError f(fr_t, Xr)
            @test_throws ArgumentError f(fr_t, Xw)
            f(fr_t, Xt); f(fr_t, X)                      # matching table / plain matrix
            f(fr_m, Xr)                                  # no names to check against
        end
        msg = try predict_quantiles(fr_t, Xr); "" catch e; sprint(showerror, e) end
        @test occursin("different order", msg)

        # MLJ: names land in the fit result; `predict(mach, ...)` now checks them too
        mach = MLJBase.machine(m, Xt, y)
        MLJBase.fit!(mach, verbosity=0)
        @test mach.fitresult.feature_names == [:a, :b, :c]
        @test_throws ArgumentError MLJBase.predict(mach, Xr)
        @test_throws ArgumentError MLJBase.predict(mach, Xw)
        @test MLJBase.predict(mach, Xt) == predict_median(mach, Xt)
        @test MLJBase.predict(mach; rows=1:10) == predict_median(mach, Xt)[1:10]
        @test MLJBase.predict_mean(mach, Xt) == predict_mean(fr_t, Xt)

        # Resampling still works through the predict-side front end
        e = MLJBase.evaluate(m, Xt, y; resampling=MLJBase.CV(nfolds=3, rng=1),
                             measure=StatisticalMeasures.l2, verbosity=0)
        @test isfinite(e.measurement[1])

        # Names survive serialization; matrix-fitted machines still report importances
        io = IOBuffer(); serialize(io, fr_t); seekstart(io)
        @test deserialize(io).feature_names == [:a, :b, :c]
        @test length(MLJBase.feature_importances(mach)) == 3
    end

    @testset "keep_trees = false drops trees, nothing else changes" begin
        Xt = (a = X[:, 1], b = X[:, 2], c = X[:, 3])
        m_keep = QuantileRandomForestRegressor(n_trees=40, rng=31)
        m_drop = QuantileRandomForestRegressor(n_trees=40, rng=31, keep_trees=false)
        @test m_keep.keep_trees && !m_drop.keep_trees

        fr_keep = QRF.fit!(m_keep, Xt, y)
        fr_drop = QRF.fit!(m_drop, Xt, y)
        @test length(fr_keep.trees) == 40
        @test isempty(fr_drop.trees)
        @test length(fr_drop.flat_trees) == 40

        # Same RNG -> same forest: identical predictions and importances
        @test predict_quantiles(fr_drop, Xt) == predict_quantiles(fr_keep, Xt)
        @test predict_mean(fr_drop, Xt) == predict_mean(fr_keep, Xt)
        @test fr_drop.feature_importances == fr_keep.feature_importances
        @test fr_keep.feature_importances ≈ QRF._impurity_importances(fr_keep.trees, 3)
        @test Base.summarysize(fr_drop) < 0.8 * Base.summarysize(fr_keep)

        # MLJ: importances and fitted_params still work without trees
        mach = MLJBase.machine(m_drop, Xt, y)
        MLJBase.fit!(mach, verbosity=0)
        fp = MLJBase.fitted_params(mach)
        @test isempty(fp.trees)
        @test fp.n_trees == 40
        fi = MLJBase.feature_importances(mach)
        @test first(fi[1]) == :a
        @test sum(last.(fi)) ≈ 1.0 atol = 1e-8

        # Survives serialization
        io = IOBuffer(); serialize(io, fr_drop); seekstart(io)
        fr_rt = deserialize(io)
        @test predict_quantiles(fr_rt, Xt) == predict_quantiles(fr_drop, Xt)
    end

    @testset "extension error paths and QRFitResult show" begin
        model = QuantileRandomForestRegressor(n_trees=15, rng=1)
        mach_unfit = MLJBase.machine(model, X_tbl, y)
        @test_throws ArgumentError predict_quantiles(mach_unfit, X_tbl)
        @test_throws ArgumentError predict_median(mach_unfit, X_tbl)
        @test_throws ArgumentError predict_mean(mach_unfit, X_tbl)
        @test_throws ArgumentError predict_mean_and_quantiles(mach_unfit, X_tbl)

        # Dummy non-QRF deterministic machine: predict_quantiles / predict_mean_and_quantiles
        # reject it clearly, while MLJBase's predict_mean / predict_median keep working.
        mach_other = MLJBase.machine(_DummyDet(), X_tbl, y)
        MLJBase.fit!(mach_other, verbosity=0)
        @test_throws ArgumentError predict_quantiles(mach_other, X_tbl)
        @test_throws ArgumentError predict_mean_and_quantiles(mach_other, X_tbl)
        @test predict_median(mach_other, X_tbl) == zeros(n)
        @test predict_mean(mach_other, X_tbl) == zeros(n)

        fr = QRF.fit!(model, X, y)
        s = repr(fr)
        @test startswith(s, "QRFitResult(")
        @test !occursin('\n', s)
        @test occursin("n_features=3", s)
    end

    @testset "prediction equivalence and unweighted fast path" begin
        model = QuantileRandomForestRegressor(n_trees=40, min_samples_leaf=8, rng=21)
        fr = QRF.fit!(model, X, y)
        X_test = randn(Random.MersenneTwister(22), 20, 3)
        qs = [0.05, 0.25, 0.5, 0.75, 0.95]

        # Multi-quantile batch equals per-quantile single calls (weighted & unweighted)
        for w in (true, false), m in QRF.INTERPOLATION_METHODS
            batch = predict_quantiles(fr, X_test; quantiles=qs, interpolation=m, weighted=w)
            for (j, q) in enumerate(qs)
                single = predict_quantiles(fr, X_test; quantiles=[q], interpolation=m, weighted=w)[:, 1]
                @test batch[:, j] == single
            end
        end

        # Unweighted fast path matches weighted_quantile with equal weights
        for s in 1:5
            x = view(X_test, s, :)
            vb = Float64[]
            for t in 1:length(fr.flat_trees)
                lid = QRF._find_leaf_id(fr.flat_trees[t], x)
                for idx in fr.leaf_indices[t][lid]
                    push!(vb, fr.y_train[idx])
                end
            end
            wb = ones(length(vb))
            for m in QRF.INTERPOLATION_METHODS
                got = predict_quantiles(fr, X_test[s:s, :]; quantiles=qs, interpolation=m, weighted=false)[1, :]
                ref = weighted_quantile(vb, wb, qs; method=m)
                @test got ≈ ref atol = 1e-12
            end
        end
    end

    @testset "sort-free slot kernels reproduce the sort-based reference" begin
        # Reference: gather every (value, weight) pair and use the sort-based kernels.
        function ref_predict(fr, Xq, qs, method, weighted)
            T = length(fr.flat_trees)
            out = Matrix{Float64}(undef, size(Xq, 1), length(qs))
            pairs = Tuple{Float64,Float64}[]; pbuf = Float64[]; vb = Float64[]
            for s in axes(Xq, 1)
                x = Xq[s, :]
                empty!(pairs); empty!(vb)
                for t in 1:T
                    L = fr.leaf_indices[t][QRF._find_leaf_id(fr.flat_trees[t], x)]
                    m = length(L)
                    m == 0 && continue
                    for i in L
                        weighted ? push!(pairs, (fr.y_train[i], 1.0 / (T * m))) : push!(vb, fr.y_train[i])
                    end
                end
                weighted ? QRF._weighted_quantiles_from_pairs!(out, s, pairs, pbuf, qs, method) :
                           QRF._unweighted_quantiles_from_vals!(out, s, vb, qs, method)
            end
            return out
        end

        qs = [0.95, 0.0, 0.05, 0.5, 0.5, 1.0, 1 / 3, 1e-9, 1 - 1e-9, 0.25]   # unsorted, duplicated, endpoints
        X_q = randn(Random.MersenneTwister(31), 40, 3)
        y_ties = round.(y; digits=0)                     # heavy ties: few distinct targets
        cases = [
            ("continuous, bootstrap", y,      QuantileRandomForestRegressor(n_trees=40, min_samples_leaf=8, sampling_fraction=1.0, rng=5)),
            ("continuous, subsample", y,      QuantileRandomForestRegressor(n_trees=25, min_samples_leaf=3, sampling_fraction=0.6, rng=6)),
            ("heavy ties, bootstrap", y_ties, QuantileRandomForestRegressor(n_trees=40, min_samples_leaf=5, sampling_fraction=1.0, rng=7)),
            ("tiny forest, leaf 1",   y,      QuantileRandomForestRegressor(n_trees=2,  min_samples_leaf=1, sampling_fraction=1.0, rng=8)),
        ]
        yrange = maximum(y) - minimum(y)
        for (label, yy, mdl) in cases
            fr = QRF.fit!(mdl, X, yy)
            @testset "$label" begin
                # Pooled (unweighted) path: integer ranks, bit-identical for every method
                for m in QRF.INTERPOLATION_METHODS
                    @test predict_quantiles(fr, X_q; quantiles=qs, interpolation=m, weighted=false) ==
                          ref_predict(fr, X_q, qs, m, false)
                end
                # Weighted path, :linear (continuous in q): equal up to floating-point rounding
                for m in (:linear,)
                    got = predict_quantiles(fr, X_q; quantiles=qs, interpolation=m, weighted=true)
                    ref = ref_predict(fr, X_q, qs, m, true)
                    @test maximum(abs.(got .- ref)) <= 1e-9 * yrange
                end
                # Discontinuous methods: same value except where q sits within rounding of a
                # plotting position (then a neighbouring training value is equally valid).
                for m in (:lower, :higher, :nearest, :midpoint)
                    got = predict_quantiles(fr, X_q; quantiles=qs, interpolation=m, weighted=true)
                    ref = ref_predict(fr, X_q, qs, m, true)
                    @test count(got .!= ref) <= max(1, length(ref) ÷ 100)
                end
                # Single-pass mean path uses the same kernels
                mq = predict_mean_and_quantiles(fr, X_q; quantiles=qs)
                @test mq.quantiles == predict_quantiles(fr, X_q; quantiles=qs)
            end
        end

        # Both slot-ordering strategies (full scan vs sorting the touched list) agree
        marks = zeros(500)
        touched = Int32[]
        for u in shuffle(Random.MersenneTwister(3), 1:500)[1:37]
            marks[u] = 1.0
            push!(touched, Int32(u))
        end
        by_scan = QRF._order_touched!(copy(touched), marks, typemax(Int) ÷ 1000)
        by_sort = QRF._order_touched!(copy(touched), marks, 0)
        @test by_scan == by_sort == sort(touched)

        # Slot table maps every training target to its own value
        sl = QRF._target_slots(y_ties)
        @test issorted(sl.yu) && allunique(sl.yu)
        @test sl.yu[sl.slot_of] == y_ties
    end

    @testset "single-pass mean and quantiles" begin
        # Namespace identity & zero method ambiguities
        @test QRF.predict_mean === MLJBase.predict_mean === MMI.predict_mean
        @test QRF.predict_median === MLJBase.predict_median === MMI.predict_median
        @test isempty(Test.detect_ambiguities(QuantileRandomForests))
        ext = Base.get_extension(QuantileRandomForests, :QuantileRandomForestsMLJBaseExt)
        @test isempty(Test.detect_ambiguities(ext))

        model = QuantileRandomForestRegressor(n_trees=40, min_samples_leaf=8, rng=31)
        Xt = (a = X[:, 1], b = X[:, 2], c = X[:, 3])
        fr = QRF.fit!(model, X, y)
        mach = MLJBase.machine(model, Xt, y)
        MLJBase.fit!(mach, verbosity=0)

        X_test = randn(Random.MersenneTwister(32), 20, 3)
        X_test_t = (a = X_test[:, 1], b = X_test[:, 2], c = X_test[:, 3])
        qs = [0.05, 0.5, 0.95]

        # Exact equivalence with standalone predict_mean and predict_quantiles
        for w in (true, false), m in (:linear, :lower, :higher)
            res = predict_mean_and_quantiles(fr, X_test; quantiles=qs, interpolation=m, weighted=w)
            μ_sep = predict_mean(fr, X_test; weighted=w)
            q_sep = predict_quantiles(fr, X_test; quantiles=qs, interpolation=m, weighted=w)
            @test res.mean == μ_sep
            @test res.quantiles == q_sep
            μ_d, q_d = res
            @test μ_d == res.mean
            @test q_d == res.quantiles
        end

        # Mathematical identity: weighted mean matches DecisionTree.apply_tree mean
        μ_w = predict_mean(fr, X_test; weighted=true)
        rf_ref = [mean(QRF.DecisionTree.apply_tree(t, X_test[s, :]) for t in fr.trees)
                  for s in 1:size(X_test, 1)]
        @test μ_w ≈ rf_ref atol = 1e-12

        # Pooled mean matches explicit mean of gathered leaf values
        μ_u = predict_mean(fr, X_test; weighted=false)
        for s in 1:size(X_test, 1)
            x = view(X_test, s, :)
            vb = Float64[]
            for t in 1:length(fr.flat_trees)
                lid = QRF._find_leaf_id(fr.flat_trees[t], x)
                for idx in fr.leaf_indices[t][lid]
                    push!(vb, fr.y_train[idx])
                end
            end
            @test μ_u[s] ≈ mean(vb) atol = 1e-12
        end

        # Skewed target: conditional mean exceeds conditional median on right-skewed y
        rng_sk = Random.MersenneTwister(77)
        X_sk = randn(rng_sk, 400, 3)
        y_sk = exp.(0.8 .* X_sk[:, 1] .+ 0.7 .* randn(rng_sk, 400))
        fr_sk = QRF.fit!(QuantileRandomForestRegressor(n_trees=80, min_samples_leaf=10, rng=77), X_sk, y_sk)
        res_sk = predict_mean_and_quantiles(fr_sk, X_sk; quantiles=[0.5])
        @test mean(res_sk.mean) > mean(res_sk.quantiles[:, 1])

        # Edge cases: 0 rows, 0 quantiles, wrong feature count, reordered table columns
        X0 = Matrix{Float64}(undef, 0, 3)
        Xt0 = (a = Float64[], b = Float64[], c = Float64[])
        @test predict_mean(fr, X0) == Float64[]
        @test predict_mean(mach, Xt0) == Float64[]
        res0 = predict_mean_and_quantiles(fr, X0; quantiles=qs)
        @test res0.mean == Float64[]
        @test size(res0.quantiles) == (0, 3)
        res0_t = predict_mean_and_quantiles(mach, Xt0; quantiles=qs)
        @test res0_t.mean == Float64[]
        @test size(res0_t.quantiles) == (0, 3)

        res_nq0 = predict_mean_and_quantiles(fr, X_test; quantiles=Float64[])
        @test res_nq0.mean == μ_w
        @test size(res_nq0.quantiles) == (size(X_test, 1), 0)

        @test_throws DimensionMismatch predict_mean(fr, randn(5, 2))
        @test_throws DimensionMismatch predict_mean_and_quantiles(fr, randn(5, 2))

        X_reordered = (b = X_test[:, 2], a = X_test[:, 1], c = X_test[:, 3])
        X_missing_col = (a = X_test[:, 1], b = X_test[:, 2])
        @test_throws ArgumentError predict_mean(mach, X_reordered)
        @test_throws ArgumentError predict_mean_and_quantiles(mach, X_reordered)
        @test_throws ArgumentError predict_mean(mach, X_missing_col)
        @test_throws ArgumentError predict_mean_and_quantiles(mach, X_missing_col)

        # MLJ machine integration: direct calls, rows=..., evaluate(..., operation=predict_mean)
        @test predict_mean(mach, X_test_t) == μ_w
        @test predict_mean(mach, X_test_t; weighted=false) == μ_u
        res_mach = predict_mean_and_quantiles(mach, X_test_t; quantiles=qs)
        @test res_mach.mean == μ_w
        @test res_mach.quantiles == predict_quantiles(fr, X_test; quantiles=qs)

        @test predict_mean(mach; rows=1:10) == predict_mean(mach, (a=X[1:10, 1], b=X[1:10, 2], c=X[1:10, 3]))
        @test predict_median(mach; rows=1:10) == predict_median(mach, (a=X[1:10, 1], b=X[1:10, 2], c=X[1:10, 3]))

        ev = MLJBase.evaluate(
            model, Xt, y;
            resampling = MLJBase.CV(nfolds=3),
            operation = MLJBase.predict_mean,
            measure = StatisticalMeasures.rmse,
        )
        @test ev.measurement[1] < 1.0

        # Serialization & deepcopy preserve predict_mean and predict_mean_and_quantiles
        io = IOBuffer()
        serialize(io, fr)
        seekstart(io)
        fr_deser = deserialize(io)
        @test predict_mean(fr_deser, X_test) == μ_w
        @test predict_mean_and_quantiles(fr_deser, X_test; quantiles=qs) ==
            predict_mean_and_quantiles(fr, X_test; quantiles=qs)

        fr_dc = deepcopy(fr)
        @test predict_mean(fr_dc, X_test) == μ_w
        @test predict_mean_and_quantiles(fr_dc, X_test; quantiles=qs) ==
            predict_mean_and_quantiles(fr, X_test; quantiles=qs)

        mio = IOBuffer()
        MLJBase.save(mio, mach)
        seekstart(mio)
        mach_loaded = MLJBase.machine(mio)
        @test predict_mean(mach_loaded, X_test_t) == μ_w
        @test predict_mean_and_quantiles(mach_loaded, X_test_t; quantiles=qs) == res_mach
    end

end
