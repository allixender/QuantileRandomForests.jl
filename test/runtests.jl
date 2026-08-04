using Test
using Random
using Statistics
using QuantileRandomForests
const QRF = QuantileRandomForests
const MMI = QuantileRandomForests.MMI
import MLJBase
import StatisticalMeasures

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

end
