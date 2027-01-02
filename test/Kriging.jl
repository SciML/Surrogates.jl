using LinearAlgebra
using OffsetArrays
using Surrogates
using Test
using Statistics
include("testutils.jl")

# Ordinary-kriging variance from the Lagrangian (augmented) system, an
# independent derivation of the quantity `std_error_at_point` reports:
#
#   [R 𝟙; 𝟙ᵀ 0] [w; -λ] = [r; 1],   s²(x) = σ² (1 - rᵀw + λ)
#
# `R` is taken from the surrogate's own factorization so the nugget matches;
# only the closed form under test is independent.
function reference_std_error(k, val)
    R = Matrix(k.R_fact)
    n = size(R, 1)
    d = length(k.x[1])
    r = [
        exp(-sum(k.theta[l] * abs(val[l] - k.x[i][l])^k.p[l] for l in 1:d))
            for i in 1:n
    ]
    o = ones(n)
    sol = [R o; o' 0.0] \ [r; 1.0]
    w, λ = sol[1:n], -sol[n + 1]
    return sqrt(max(k.sigma * (1 - dot(r, w) + λ), 0.0))
end


# At a training point the predictive variance is zero in exact arithmetic, so
# what survives is round-off. Round-off enters the *variance*, at roughly
# `eps * sigma`, and the square root that turns a variance into a standard error
# amplifies it to `sqrt(eps * sigma)` — of order `1e-7` for these designs.
# Asserting a standard error below `1e-12` therefore demands a variance below
# `1e-24`, far under machine precision, and passes or fails on which side of zero
# the BLAS happens to land: this returns exactly `0.0` on one platform and
# `5.25e-8` on another. Scale the bound to the model's own variance instead.
interpolation_floor(k) = 16 * sqrt(eps(Float64) * k.sigma)

@testset "1D" begin
    lb = 0.0
    ub = 10.0
    f = x -> log(x) * exp(x)
    x = sample(5, lb, ub, SobolSample())
    y = f.(x)
    my_p = 1.9

    @testset "hyperparameter validation" begin
        @test_throws ArgumentError Kriging(x, y, lb, ub, p = -1.0)
        @test_throws ArgumentError Kriging(x, y, lb, ub, p = 3.0)
        @test_throws ArgumentError Kriging(x, y, lb, ub, theta = -2.0)
        # p = 0 makes every off-diagonal correlation exp(-θ), so R is singular
        # for more than two samples.
        @test_throws ArgumentError Kriging(x, y, lb, ub, p = 0.0)
    end

    my_k = Kriging(x, y, lb, ub, p = my_p, optimize_theta = false)
    @test my_k.theta ≈ 0.5 * std(x)^(-my_p)

    @testset "input dimension validation" begin
        @test_throws ArgumentError my_k(rand(3))
        @test_throws ArgumentError my_k(Float64[])
    end

    update!(my_k, 4.0, 75.68)
    update!(my_k, [5.0, 6.0], [238.86, 722.84])
    pred = my_k(5.5)

    @test 238.86 ≤ pred ≤ 722.84
    @test my_k(5.0) ≈ 238.86
    @test std_error_at_point(my_k, 5.0) < 1.0e-3 * my_k(5.0)

    @testset "without update!" begin
        x = [1.0, 2.0, 3.0]
        y = [4.0, 5.0, 6.0]
        k = Kriging(x, y, lb, ub, p = 1.3)
        @test k(1.0) == 4.0
        @test std_error_at_point(k, 1.0) < interpolation_floor(k)
    end

    @testset "update! with a single sample" begin
        k = Kriging([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], lb, ub, p = 1.3)
        update!(k, 4.0, 9.0)
        @test k(4.0) ≈ 9.0
        @test std_error_at_point(k, 4.0) < interpolation_floor(k)
    end

    @testset "update! with several samples" begin
        k = Kriging([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], lb, ub, p = 1.3)
        update!(k, [4.0, 5.0, 6.0], [9.0, 13.0, 15.0])
        @test k(4.0) ≈ 9.0
        @test std_error_at_point(k, 4.0) < interpolation_floor(k)
    end

    @testset "hyperparameter initialization" begin
        x = [1.0, 2.0, 3.0]
        y = [4.0, 5.0, 6.0]
        k = Kriging(x, y, lb, ub, optimize_theta = false)
        p_expected = 2.0
        @test k.p == p_expected
        @test k.theta == 0.5 / std(x)^p_expected
    end
end

@testset "ND" begin
    lb = [0.0, 0.0, 1.0]
    ub = [5.0, 7.5, 10.0]
    x = sample(5, lb, ub, SobolSample())
    f = x -> x[1] + x[2] * x[3]
    y = f.(x)
    my_theta = [2.0, 2.0, 2.0]
    my_p = [1.9, 1.9, 1.9]
    my_k = Kriging(x, y, lb, ub, p = my_p, theta = my_theta)
    update!(my_k, (4.0, 3.2, 9.5), 34.4)
    update!(my_k, [(1.0, 4.65, 6.4), (2.3, 5.4, 6.7)], [30.76, 38.48])
    @test my_k((3.5, 5.5, 6.5)) isa Number

    unit_p = [1.0, 1.0, 1.0]
    base_x = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0), (7.0, 8.0, 9.0)]
    base_y = [1.0, 2.0, 3.0]

    @testset "without update!" begin
        k = Kriging(base_x, base_y, lb, ub, p = unit_p, theta = my_theta)
        @test k((1.0, 2.0, 3.0)) ≈ 1.0
        @test std_error_at_point(k, (1.0, 2.0, 3.0)) < interpolation_floor(k)
    end

    @testset "update! with a single sample" begin
        k = Kriging(base_x, base_y, lb, ub, p = unit_p, theta = my_theta)
        update!(k, (10.0, 11.0, 12.0), 4.0)
        @test k((10.0, 11.0, 12.0)) ≈ 4.0
        @test std_error_at_point(k, (10.0, 11.0, 12.0)) < interpolation_floor(k)
    end

    @testset "update! with several samples" begin
        k = Kriging(base_x, base_y, lb, ub, p = unit_p, theta = my_theta)
        update!(k, [(10.0, 11.0, 12.0), (13.0, 14.0, 15.0)], [4.0, 5.0])
        @test k((10.0, 11.0, 12.0)) ≈ 4.0
        @test std_error_at_point(k, (10.0, 11.0, 12.0)) < interpolation_floor(k)
    end

    kwarg_krig_ND = Kriging(base_x, base_y, lb, ub, optimize_theta = false)

    @testset "hyperparameter validation" begin
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, p = 3 * my_p)
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, p = -my_p)
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, theta = -my_theta)
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, p = 0 * my_p)

        # A scalar is the shape the one-dimensional constructor takes; here it
        # used to index past its end and raise a bare `BoundsError`.
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, p = 2.0)
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, theta = 2.0)
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, p = fill(2.0, 4))
        @test_throws ArgumentError Kriging(base_x, base_y, lb, ub, theta = fill(2.0, 4))
    end

    @testset "input dimension validation" begin
        @test_throws ArgumentError kwarg_krig_ND(1.0)
        @test_throws ArgumentError kwarg_krig_ND([1.0])
        @test_throws ArgumentError kwarg_krig_ND([2.0, 3.0])
        @test_throws ArgumentError kwarg_krig_ND(ones(5))
    end

    @testset "hyperparameter initialization" begin
        p_expected = 2.0
        @test all(==(p_expected), kwarg_krig_ND.p)
        @test all(
            kwarg_krig_ND.theta .≈
                [0.5 / std(x_i[ℓ] for x_i in base_x)^p_expected for ℓ in 1:3]
        )
    end

    @testset "queries in any container" begin
        k = Kriging(base_x, base_y, lb, ub, p = unit_p, theta = my_theta)
        val = (2.0, 3.0, 4.5)
        @test k(collect(val)) ≈ k(val)
        # Bounds written as row matrices make `(lb .+ ub) ./ 2` a 1 x d matrix.
        @test k(reshape(collect(val), 1, 3)) ≈ k(val)
        @test std_error_at_point(k, collect(val)) ≈ std_error_at_point(k, val)
    end
end

@testset "the mean squared error is the ordinary-kriging variance" begin
    # The trend-estimation term is `(1 - 𝟙ᵀR⁻¹r)²`, not `(1 - rᵀR⁻¹r)²`
    # (Jones 2001, eq. 5). Squaring the prediction residual instead was wrong
    # everywhere except at a sample and infinitely far from every sample.
    lb, ub = 0.0, 10.0
    f = x -> log(x + 1) * exp(x / 4)
    x = sample(12, lb, ub, SobolSample())
    k = Kriging(x, f.(x), lb, ub, p = 1.9)
    for val in range(0.05, 9.95, length = 23)
        @test std_error_at_point(k, val) ≈ reference_std_error(k, val) rtol = 1.0e-8 atol = 1.0e-11
    end

    lb3, ub3 = [0.0, 0.0, 1.0], [5.0, 7.5, 10.0]
    x3 = sample(25, lb3, ub3, SobolSample())
    g = p -> p[1] + p[2] * p[3]
    k3 = Kriging(x3, g.(x3), lb3, ub3, p = [1.9, 1.9, 1.9], theta = [2.0, 2.0, 2.0])
    for val in sample(15, lb3, ub3, HaltonSample())
        @test std_error_at_point(k3, val) ≈ reference_std_error(k3, val) rtol = 1.0e-8 atol = 1.0e-11
    end

    # The variance vanishes at a sample and is positive between samples.
    @test std_error_at_point(k, x[4]) < interpolation_floor(k)
    @test std_error_at_point(k, (x[4] + x[5]) / 2) > interpolation_floor(k)
end

@testset "duplicate samples" begin
    lb, ub = 0.0, 10.0
    @test_throws ArgumentError Kriging(
        [1.0, 2.0, 2.0, 3.0], [1.0, 2.0, 2.0, 3.0], lb, ub
    )
    lb3, ub3 = [0.0, 0.0], [5.0, 5.0]
    dup_x = [(1.0, 2.0), (3.0, 4.0), (1.0, 2.0)]
    @test_throws ArgumentError Kriging(dup_x, [1.0, 2.0, 3.0], lb3, ub3)

    # `update!` warns and leaves the surrogate alone: the observation is already
    # there, and optimizers re-propose points near convergence.
    k = Kriging([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], lb, ub)
    before = k(2.5)
    @test_logs (:warn,) update!(k, 2.0, 5.0)
    @test length(k.x) == 3
    @test k(2.5) == before
    # A repetition inside a batch is caught too.
    @test_logs (:warn,) update!(k, [4.0, 4.0], [7.0, 7.0])
    @test length(k.x) == 3
end

check_no_caller_aliasing("Kriging", [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]) do x, y
    k = Kriging(x, y, 0.0, 10.0)
    update!(k, 4.0, 9.0)
    k
end

@testset "the default correlation scale is re-derived by update!" begin
    # With fitting switched off, the data-derived heuristic still tracks the
    # sample spread as points are added.
    x = [1.0, 2.0, 3.0]
    y = [4.0, 5.0, 6.0]
    k = Kriging(x, y, 0.0, 10.0; optimize_theta = false)
    update!(k, 9.0, 20.0)
    @test k.theta ≈ 0.5 / std(k.x)^2.0
    @test k.theta != 0.5 / std(x)^2.0

    # An explicit theta is a modelling choice and survives update!.
    k_fixed = Kriging(x, y, 0.0, 10.0; theta = 0.37)
    update!(k_fixed, 9.0, 20.0)
    @test k_fixed.theta == 0.37
end

@testset "near-duplicate samples stay solvable" begin
    # The nugget is sized from the maximum allowed condition number, so samples
    # may crowd together without the correlation matrix going singular.
    x = [1.0, 2.0, 2.0 + 1.0e-9, 3.0]
    y = [4.0, 5.0, 5.0, 6.0]
    k = Kriging(x, y, 0.0, 10.0)
    @test isfinite(k(2.5))
    @test std_error_at_point(k, 2.5) ≥ 0.0
end

@testset "element types" begin
    @testset "BigFloat" begin
        # The nugget criterion needs LAPACK eigenvalues, so for a non-BLAS
        # element type it is skipped and the factorization regularizes instead.
        x = BigFloat[1.0, 2.0, 3.0, 4.0, 5.0]
        y = BigFloat[0.5, 1.2, 2.1, 2.8, 3.6]
        k = Kriging(x, y, BigFloat(0.0), BigFloat(6.0))
        @test k(BigFloat(2.5)) isa BigFloat
        @test k(BigFloat(3.0)) ≈ y[3]
        @test std_error_at_point(k, BigFloat(2.5)) isa BigFloat

        xn = [
            (BigFloat(1.0), BigFloat(2.0)), (BigFloat(3.0), BigFloat(1.0)),
            (BigFloat(2.0), BigFloat(4.0)), (BigFloat(4.0), BigFloat(3.0)),
        ]
        kn = Kriging(
            xn, BigFloat[1.0, 2.0, 3.0, 4.0],
            BigFloat[0.0, 0.0], BigFloat[5.0, 5.0]
        )
        @test kn((BigFloat(2.0), BigFloat(2.0))) isa BigFloat
    end

    @testset "Float32 is not promoted to Float64" begin
        # `p`, the default `theta`, and the condition-number bound used to be
        # Float64 literals, each of which promoted the whole solve.
        x = Float32[1.0, 2.0, 3.0, 4.0, 5.0]
        y = Float32[0.5, 1.2, 2.1, 2.8, 3.6]
        k = Kriging(x, y, 0.0f0, 6.0f0)
        @test k.p isa Float32
        @test k.theta isa Float32
        @test eltype(k.R_fact) === Float32
        @test k(2.5f0) isa Float32
        @test std_error_at_point(k, 2.5f0) isa Float32
        @test k(3.0f0) ≈ y[3]

        xn = [(1.0f0, 2.0f0), (3.0f0, 1.0f0), (2.0f0, 4.0f0), (4.0f0, 3.0f0)]
        kn = Kriging(xn, Float32[1, 2, 3, 4], Float32[0, 0], Float32[5, 5])
        @test eltype(kn.p) === Float32
        @test eltype(kn.theta) === Float32
        @test eltype(kn.R_fact) === Float32
        @test kn((2.0f0, 2.0f0)) isa Float32
        @test std_error_at_point(kn, (2.0f0, 2.0f0)) isa Float32
        @test kn((3.0f0, 1.0f0)) ≈ 2.0f0
    end

    @testset "integer samples" begin
        k = Kriging([1, 2, 3, 4], [1.0, 4.0, 9.0, 16.0], 0, 5)
        @test isfinite(k(2.5))
        @test k(3) ≈ 9.0
    end
end

@testset "inverse_of_R is deprecated but still R inverse" begin
    # An explicit, moderate scale: the assertion is about the deprecation shim,
    # and a fitted scale leaves R conditioned near the allowed maximum, where
    # forming the inverse at all loses most of its digits — which is the reason
    # the property is deprecated.
    k = Kriging([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 0.0, 10.0; theta = 1.0)
    if Base.JLOptions().depwarn == 2
        @test_throws ErrorException k.inverse_of_R
    else
        Rinv = @test_deprecated k.inverse_of_R
        @test Rinv * Matrix(k.R_fact) ≈ I
    end
    check_deprecated_inverse_of_R_value(k, :Kriging)
end

@testset "theta is fitted by maximum likelihood" begin
    branin = p -> begin
        b, c, t = 5.1 / (4pi^2), 5 / pi, 1 / (8pi)
        (p[2] - b * p[1]^2 + c * p[1] - 6)^2 + 10 * (1 - t) * cos(p[1]) + 10
    end
    lb, ub = [-5.0, 0.0], [10.0, 15.0]
    x = sample(50, lb, ub, SobolSample())
    y = branin.(x)
    xt = sample(300, lb, ub, HaltonSample())
    yt = branin.(xt)
    err(k) = sqrt(sum((k(p) - yt[i])^2 for (i, p) in enumerate(xt)) / length(xt))

    heuristic = Kriging(x, y, lb, ub; optimize_theta = false)
    fitted = Kriging(x, y, lb, ub)

    @test fitted.optimize_theta
    @test !heuristic.optimize_theta
    # The likelihood is what selects theta, so it must improve; the prediction
    # error is a consequence, not the criterion.
    @test Surrogates._kriging_loglik(x, y, fitted.p, fitted.theta) >
        Surrogates._kriging_loglik(x, y, heuristic.p, heuristic.theta)
    @test err(fitted) < err(heuristic)
    # The fitted scale is anisotropic where the heuristic is nearly isotropic.
    @test fitted.theta[1] / fitted.theta[2] > 10

    @testset "an explicitly supplied theta is used as given" begin
        k = Kriging(x, y, lb, ub; theta = [0.3, 0.7])
        @test k.theta == [0.3, 0.7]
        @test !k.optimize_theta
        # ... and opting in explicitly still fits it.
        kf = Kriging(x, y, lb, ub; theta = [0.3, 0.7], optimize_theta = true)
        @test kf.theta != [0.3, 0.7]
        @test Surrogates._kriging_loglik(x, y, kf.p, kf.theta) >
            Surrogates._kriging_loglik(x, y, kf.p, [0.3, 0.7])
    end

    @testset "update! refits" begin
        k = Kriging(x, y, lb, ub)
        before = copy(k.theta)
        new_p = (1.0, 2.0)
        update!(k, new_p, branin(new_p))
        @test length(k.x) == 51
        @test k.theta != before
        @test k(new_p) ≈ branin(new_p) rtol = 1.0e-3
    end

    @testset "the search is bounded and never returns a worse scale" begin
        # Every start failing must leave the starting scale in place rather than
        # a value the likelihood never endorsed.
        theta0 = [0.05, 0.05]
        fit = Surrogates._fit_kriging_theta(x, y, [2.0, 2.0], theta0; n_start = 2)
        @test all(fit .> 0)
        @test all(fit .<= theta0 .* 10.0^Surrogates._KRIGING_THETA_DECADES)
        @test all(fit .>= theta0 .* 10.0^(-Surrogates._KRIGING_THETA_DECADES))
        @test Surrogates._kriging_loglik(x, y, [2.0, 2.0], fit) >=
            Surrogates._kriging_loglik(x, y, [2.0, 2.0], theta0)
    end

    @testset "extreme scales score badly, they do not raise" begin
        # The search routinely visits scales that drive R to the all-ones limit
        # (where the symmetric eigensolver can fail to converge) or to the
        # identity. Both must return a number the search can compare, never an
        # exception, and neither may beat the fitted scale.
        best = Surrogates._kriging_loglik(x, y, fitted.p, fitted.theta)
        @test isfinite(best)
        for theta in ([1.0e-30, 1.0e-30], [1.0e30, 1.0e30], [1.0e-30, 1.0e30])
            v = Surrogates._kriging_loglik(x, y, [2.0, 2.0], theta)
            @test v isa Real
            @test v < best
        end
        # A correlation matrix with non-finite entries is rejected outright.
        @test Surrogates._kriging_loglik(x, y, [2.0, 2.0], [Inf, Inf]) == -Inf
    end

    @testset "one dimension" begin
        f1 = t -> t^2 + 3sin(t)
        x1 = sample(30, 0.0, 10.0, SobolSample())
        y1 = f1.(x1)
        kh = Kriging(x1, y1, 0.0, 10.0; optimize_theta = false)
        kf = Kriging(x1, y1, 0.0, 10.0)
        @test kf.theta isa Number
        @test Surrogates._kriging_loglik(x1, y1, kf.p, kf.theta) >
            Surrogates._kriging_loglik(x1, y1, kh.p, kh.theta)
    end
end

@testset "the default correlation scale is finite for a degenerate design" begin
    # `std` is undefined for a single sample, and a `NaN` correlation scale used
    # to reach the solve as an "the samples are likely near-duplicates" error
    # naming the wrong cause. The domain-width floor carries the scale instead.
    k = Kriging([1.0], [2.0], 0.0, 2.0; optimize_theta = false)
    @test isfinite(k.theta)
    @test k(1.0) ≈ 2.0
    @test k.mu ≈ 2.0
    @test k.sigma ≈ 0.0 atol = 1.0e-14

    kn = Kriging([(1.0, 2.0)], [3.0], [0.0, 0.0], [2.0, 4.0]; optimize_theta = false)
    @test all(isfinite, kn.theta)
    @test kn((1.0, 2.0)) ≈ 3.0

    # Fitting has no likelihood to maximize with one sample (sigma is zero), so
    # it keeps the default rather than wandering off it.
    @test isfinite(Kriging([1.0], [2.0], 0.0, 2.0).theta)
end

@testset "in-place MLE helpers match direct correlation and GLS" begin
    x2 = [(0.1, 0.2), (1.3, 0.7), (2.4, 1.9), (3.1, 0.4)]
    y2 = [sin(p[1]) + cos(p[2]) for p in x2]
    for p in ([2.0, 2.0], [1.5, 1.8])
        theta = [0.3, 0.7]
        R_ref = Surrogates._kriging_correlation(x2, p, theta)
        D = Surrogates._kriging_pairwise_powers(x2, p, Float64)
        R_buf = Matrix{Float64}(undef, length(x2), length(x2))
        s = Vector{Float64}(undef, size(D, 1))
        @test Surrogates._fill_kriging_correlation!(R_buf, D, s, theta)
        @test Matrix(Symmetric(R_buf, :U)) ≈ R_ref
        @test !Surrogates._fill_kriging_correlation!(R_buf, D, s, [Inf, 0.5])

        F = Surrogates._try_kriging_factorize(R_ref)
        _, _, sigma_ref = Surrogates._kriging_gls(F, y2, length(y2))
        u = Vector{Float64}(undef, length(y2))
        v = Vector{Float64}(undef, length(y2))
        @test Surrogates._kriging_gls_sigma!(F, y2, u, v) ≈ sigma_ref
    end

    x1 = Float32[0.2, 1.1, 2.5, 3.8]
    y1 = sin.(x1)
    R1 = Surrogates._kriging_correlation(x1, 2.0f0, 0.4f0)
    @test eltype(R1) == Float32
    @test R1 ≈ [exp(-0.4f0 * (x1[i] - x1[j])^2) for i in 1:4, j in 1:4]
end

@testset "MLE workspace reuse and Review round 1 regressions" begin
    # Single workspace reused across distinct, invalid, near-singular, and repeated candidates.
    x2 = [(0.1, 0.2), (1.3, 0.7), (2.4, 1.9), (3.1, 0.4)]
    y2 = [sin(pt[1]) + cos(pt[2]) for pt in x2]
    p2 = [1.5, 1.8]
    n2 = length(x2)
    x2_orig = deepcopy(x2)
    y2_orig = copy(y2)
    D = Surrogates._kriging_pairwise_powers(x2, p2, Float64)
    D_orig = copy(D)
    R_buf = Matrix{Float64}(undef, n2, n2)
    work = Matrix{Float64}(undef, n2, n2)
    s = Vector{Float64}(undef, size(D, 1))
    u = Vector{Float64}(undef, n2)
    v = Vector{Float64}(undef, n2)
    one_vec = ones(n2)

    function eval_ws(theta)
        Surrogates._fill_kriging_correlation!(R_buf, D, s, theta) || return -Inf
        F = Surrogates._try_kriging_factorize!(R_buf, work)
        F === nothing && return -Inf
        sigma = Surrogates._kriging_gls_sigma!(F, y2, u, v)
        (isfinite(sigma) && sigma > 0) || return -Inf
        return -n2 / 2 * log(sigma) - logdet(F) / 2
    end

    function indep_loglik(theta)
        R = [exp(-sum(theta[l] * abs(x2[i][l] - x2[j][l])^p2[l] for l in 1:2)) for i in 1:n2, j in 1:n2]
        F = Surrogates._try_kriging_factorize(R)
        mu = dot(one_vec, F \ y2) / dot(one_vec, F \ one_vec)
        r = y2 - mu * one_vec
        sigma = dot(r, F \ r) / n2
        return -n2 / 2 * log(sigma) - logdet(F) / 2
    end

    t_a = [0.3, 0.7]
    t_b = [1.1, 0.25]
    @test eval_ws(t_a) ≈ indep_loglik(t_a)
    @test eval_ws(t_b) ≈ indep_loglik(t_b)
    @test eval_ws([Inf, 0.5]) == -Inf
    @test eval_ws(t_b) ≈ indep_loglik(t_b)
    # Near-singular candidate compared against fresh factorization with the same nugget criterion.
    t_ns = [1.0e-12, 1.0e-12]
    @test eval_ws(t_ns) ≈ Surrogates._kriging_loglik(x2, y2, p2, t_ns)
    # Repeating first candidate matches without stale state.
    @test eval_ws(t_a) ≈ indep_loglik(t_a)
    @test x2 == x2_orig
    @test y2 == y2_orig
    @test D == D_orig

    # Lower-triangle NaN sentinels in R are ignored and left intact by _try_kriging_factorize!.
    R_sent = Surrogates._kriging_correlation(x2, p2, t_a)
    for j in 1:n2, i in (j + 1):n2
        R_sent[i, j] = NaN
    end
    R_sent_orig = copy(R_sent)
    F_sent = Surrogates._try_kriging_factorize!(R_sent, work)
    F_ref = Surrogates._try_kriging_factorize(Surrogates._kriging_correlation(x2, p2, t_a))
    @test F_sent !== nothing
    @test logdet(F_sent) ≈ logdet(F_ref)
    @test isequal(R_sent, R_sent_orig)

    # Int64 distances with floating-point p=2.0 must not wrap in integer arithmetic.
    step_i64 = Int64(10)^10
    xi = Int64[0, step_i64, 2 * step_i64]
    yi = [0.0, 1.0, 0.0]
    D_int = Surrogates._kriging_pairwise_powers(xi, 2.0, Float64)
    @test vec(D_int) ≈ [1.0e20, 4.0e20, 1.0e20]
    Ri = Surrogates._kriging_correlation(xi, 2.0, 1.0e-20)
    @test Ri[1, 2] ≈ exp(-1.0)
    ki_fixed = Kriging(xi, yi, Int64(0), 2 * step_i64; p = 2.0, theta = 1.0e-20)
    @test ki_fixed(step_i64) ≈ 1.0 atol = 1.0e-12
    ki_fit = Kriging(xi, yi, Int64(0), 2 * step_i64; p = 2.0, optimize_theta = true, n_start = 0, maxiters = 35)
    kf_fit = Kriging(Float64.(xi), yi, 0.0, 2.0e10; p = 2.0, optimize_theta = true, n_start = 0, maxiters = 35)
    @test ki_fit(step_i64) ≈ 1.0 atol = 1.0e-10
    @test ki_fit(step_i64) ≈ kf_fit(1.0e10) atol = 1.0e-10

    # Ragged training points must throw BoundsError for both fixed and fitted theta.
    x_ragged = [[0.0, 0.0], [1.0], [0.3, 1.0]]
    y_ragged = [0.0, 1.0, 0.0]
    for opt in (false, true)
        @test_throws BoundsError Kriging(
            x_ragged, y_ragged, [0.0, 0.0], [1.0, 1.0];
            p = [2.0, 2.0], theta = [0.4, 0.3], optimize_theta = opt,
            n_start = 0, maxiters = 2,
        )
    end
    k_rect = Kriging(
        [[0.0, 0.0], [1.0, 0.0], [0.3, 1.0]], y_ragged, [0.0, 0.0], [1.0, 1.0];
        p = [2.0, 2.0], theta = [0.4, 0.3], optimize_theta = false,
    )
    @test isfinite(k_rect((0.5, 0.5)))

    # Mixed Float32/Float64 tuple designs must retain concrete Float64 correlation/factor storage.
    x_mix = [(0.0f0, 0.0), (1.0f-8, 0.0), (2.0f-8, 0.0)]
    y_mix = [0.0, 1.0, 0.0]
    for opt in (false, true)
        k_mix = Kriging(
            x_mix, y_mix, [0.0, 0.0], [1.0, 1.0];
            p = [2.0, 2.0], theta = [0.4, 0.3], optimize_theta = opt,
            n_start = 0, maxiters = 2,
        )
        @test eltype(k_mix.R_fact) == Float64
        @test isfinite(k_mix((0.5f-8, 0.0)))
        @test isfinite(std_error_at_point(k_mix, (0.5f-8, 0.0)))
    end

    # Allocating and in-place nugget criteria select the same shift for
    # well-conditioned and regularized correlation matrices.
    for th_chk in (t_a, t_ns)
        R_chk = Surrogates._kriging_correlation(x2, p2, th_chk)
        w_chk = copy(R_chk)
        @test Surrogates._kriging_nugget!(w_chk, Float64) == Surrogates._kriging_nugget(R_chk, Float64)
    end
end

struct ExternalIndexablePoint
    a::Float64
    b::Float64
end
Base.length(::ExternalIndexablePoint) = 2
Base.keys(::ExternalIndexablePoint) = 1:2
Base.getindex(pt::ExternalIndexablePoint, i::Int) = i == 1 ? pt.a : pt.b

@testset "Review round 2 regressions: exact exponents, abstract inputs, complex coordinates" begin
    # Exact exponents (big(2), big(2)//1) must use the same Float64 regularized
    # likelihood as p = 2.0 rather than widening the workspace to BigFloat.
    x_reg = collect(range(0.0, 1.0; length = 96))
    y_reg = sin.(10 .* x_reg)
    k_f64 = Kriging(x_reg, y_reg, 0.0, 1.0; p = 2.0, theta = 0.8, optimize_theta = true, n_start = 0, maxiters = 4)
    ll_f64 = Surrogates._kriging_loglik(x_reg, y_reg, 2.0, k_f64.theta)
    for p_exact in (big(2), big(2) // 1)
        k_ex = Kriging(x_reg, y_reg, 0.0, 1.0; p = p_exact, theta = 0.8, optimize_theta = true, n_start = 0, maxiters = 4)
        @test k_ex.theta ≈ k_f64.theta rtol = 1.0e-10
        @test Surrogates._kriging_loglik(x_reg, y_reg, 2.0, k_ex.theta) ≈ ll_f64 rtol = 1.0e-10
        rmse = sqrt(sum(abs2, k_ex.(x_reg) .- y_reg) / length(x_reg))
        @test rmse < 1.0e-6
    end

    # Abstract containers (Any exponents, Vector{Any} points, external indexable points)
    # must route cleanly to the allocating likelihood without calling float(Any).
    z = [0.0, 0.6, 1.4, 2.0]
    x_tup = [(t, t^2) for t in z]
    x_any = [Any[t, t^2] for t in z]
    x_ext = [ExternalIndexablePoint(t, t^2) for t in z]
    y_abs = [0.2, 0.7, -0.4, 0.1]
    q = (0.8, 0.6)
    q_ext = ExternalIndexablePoint(0.8, 0.6)
    k_ctrl = Kriging(x_tup, y_abs, [0.0, 0.0], [2.0, 4.0]; p = [1.5, 1.8], theta = [0.4, 0.6], optimize_theta = true, n_start = 0, maxiters = 25)
    k_pany = Kriging(x_tup, y_abs, [0.0, 0.0], [2.0, 4.0]; p = Any[1.5, 1.8], theta = [0.4, 0.6], optimize_theta = true, n_start = 0, maxiters = 25)
    k_pany_auto = Kriging(x_tup, y_abs, [0.0, 0.0], [2.0, 4.0]; p = Any[1.5, 1.8], optimize_theta = true, n_start = 0, maxiters = 25)
    k_xany = Kriging(x_any, y_abs, [0.0, 0.0], [2.0, 4.0]; p = [1.5, 1.8], theta = [0.4, 0.6], optimize_theta = true, n_start = 0, maxiters = 25)
    k_xext = Kriging(x_ext, y_abs, [0.0, 0.0], [2.0, 4.0]; p = [1.5, 1.8], theta = [0.4, 0.6], optimize_theta = true, n_start = 0, maxiters = 25)
    for (k_case, q_case) in ((k_pany, q), (k_xany, q), (k_xext, q_ext))
        @test k_case(q_case) ≈ k_ctrl(q) rtol = 1.0e-10
        @test std_error_at_point(k_case, q_case) ≈ std_error_at_point(k_ctrl, q) rtol = 1.0e-10
    end
    @test isfinite(k_pany_auto(q))
    @test isfinite(std_error_at_point(k_pany_auto, q))

    # Complex coordinates must keep the magnitude-based likelihood real.
    xr = [0.0, 0.6, 1.4, 2.0]
    xc = complex.(xr)
    yc = [0.2, 0.7, -0.4, 0.1]
    kr = Kriging(xr, yc, 0.0, 2.0; p = 1.5, theta = 0.4, optimize_theta = true, n_start = 0, maxiters = 25)
    kc = Kriging(xc, yc, 0.0, 2.0; p = 1.5, theta = 0.4, optimize_theta = true, n_start = 0, maxiters = 25)
    @test kc.theta ≈ kr.theta rtol = 1.0e-10
    @test kc(0.8 + 0.0im) ≈ kr(0.8) rtol = 1.0e-10
    @test std_error_at_point(kc, 0.8 + 0.0im) ≈ std_error_at_point(kr, 0.8) rtol = 1.0e-10

    xc_im = [0.0 + 0.1im, 0.6 - 0.2im, 1.4 + 0.3im, 2.0 - 0.1im]
    kc_im = Kriging(xc_im, yc, 0.0, 2.0; p = 1.5, theta = 0.4, optimize_theta = true, n_start = 0, maxiters = 25)
    @test isfinite(kc_im.theta)
    @test isfinite(kc_im(0.8 + 0.05im))
    @test isfinite(std_error_at_point(kc_im, 0.8 + 0.05im))
end

function kriging_prediction_allocation(k, val)
    k(val)
    return @allocated k(val)
end

function kriging_std_error_allocation(k, val)
    std_error_at_point(k, val)
    return @allocated std_error_at_point(k, val)
end

struct MinimalIndexablePoint
    a::Float64
    b::Float64
end
Base.length(::MinimalIndexablePoint) = 2
Base.getindex(pt::MinimalIndexablePoint, i::Int) = i == 1 ? pt.a : pt.b

@testset "allocation-free prediction and Cholesky-factor BLUP std error" begin
    x1 = [0.2, 1.1, 2.5, 3.8]
    y1 = sin.(x1)
    for p in (2.0, 1.5)
        k1 = Kriging(x1, y1, 0.0, 4.0; p = p, theta = 0.4)
        q1 = 1.7
        r1 = Surrogates._kriging_r(k1, q1)
        @test k1(q1) ≈ k1.mu + dot(r1, k1.b)
        @test kriging_prediction_allocation(k1, q1) == 0
        f1 = ones(length(x1))
        F1 = k1.R_fact
        Rinv_r1 = F1 \ r1
        ref_se1 = sqrt(max(k1.sigma * (1 - dot(r1, Rinv_r1) + (1 - dot(f1, Rinv_r1))^2 / dot(f1, F1 \ f1)), 0.0))
        @test std_error_at_point(k1, q1) ≈ ref_se1
    end

    x2 = [(0.1, 0.2), (1.3, 0.7), (2.4, 1.9), (3.1, 0.4)]
    y2 = [sin(pt[1]) + cos(pt[2]) for pt in x2]
    for p in ([2.0, 2.0], [1.5, 1.8])
        k2 = Kriging(x2, y2, [0.0, 0.0], [4.0, 3.0]; p = p, theta = [0.3, 0.7])
        q2 = (1.5, 1.0)
        r2 = Surrogates._kriging_r(k2, q2)
        @test k2(q2) ≈ k2.mu + dot(r2, k2.b)
        @test kriging_prediction_allocation(k2, q2) == 0
        f2 = ones(length(x2))
        F2 = k2.R_fact
        Rinv_r2 = F2 \ r2
        ref_se2 = sqrt(max(k2.sigma * (1 - dot(r2, Rinv_r2) + (1 - dot(f2, Rinv_r2))^2 / dot(f2, F2 \ f2)), 0.0))
        @test std_error_at_point(k2, q2) ≈ ref_se2
    end

    # Int32 coordinates whose differences overflow Int32 when squared must match Float64.
    xi = Int32[0, 20000, 40000, 60000]
    yi = [1.0, 2.0, 4.0, 8.0]
    ki = Kriging(xi, yi, Int32(0), Int32(80000); theta = 1.0e-9)
    kf = Kriging(Float64.(xi), yi, 0.0, 80000.0; theta = 1.0e-9)
    @test ki(Int32(50000)) ≈ kf(50000.0)
    @test std_error_at_point(ki, Int32(50000)) ≈ std_error_at_point(kf, 50000.0)

    xi2 = [(Int32(0), Int32(0)), (Int32(20000), Int32(50000)), (Int32(40000), Int32(10000)), (Int32(60000), Int32(60000))]
    xf2 = [(Float64(a), Float64(b)) for (a, b) in xi2]
    ki2 = Kriging(xi2, yi, Int32[0, 0], Int32[80000, 80000]; p = [2.0, 1.5], theta = [1.0e-9, 1.0e-7])
    kf2 = Kriging(xf2, yi, [0.0, 0.0], [80000.0, 80000.0]; p = [2.0, 1.5], theta = [1.0e-9, 1.0e-7])
    @test ki2((Int32(50000), Int32(30000))) ≈ kf2((50000.0, 30000.0))
    @test std_error_at_point(ki2, (Int32(50000), Int32(30000))) ≈ std_error_at_point(kf2, (50000.0, 30000.0))

    # Complex queries must preserve magnitude-powered correlations and real result type.
    for p in (2.0, 1.5)
        kc = Kriging(x1, y1, 0.0, 4.0; p = p, theta = 0.4)
        qc = 1.7 + 0.2im
        rc_ref = [exp(-0.4 * abs(qc - xi_val)^p) for xi_val in x1]
        n = length(x1)
        R_ref = [exp(-0.4 * abs(x1[i] - x1[j])^p) for i in 1:n, j in 1:n]
        A_ref = [R_ref ones(n); ones(1, n) zeros(1, 1)]
        w_ref = A_ref \ [rc_ref; 1.0]
        mean_ref = dot(w_ref[1:n], y1)
        se_ref = sqrt(max(kc.sigma * (1.0 - dot([rc_ref; 1.0], w_ref)), 0.0))
        pred_c = kc(qc)
        @test pred_c isa Real
        @test pred_c ≈ mean_ref
        @test std_error_at_point(kc, qc) ≈ se_ref
    end

    # Abstractly typed and minimal indexable query containers must match tuple queries,
    # while shifted-axis queries must remain bounds-checked.
    k2_any = Kriging(x2, y2, [0.0, 0.0], [4.0, 3.0]; p = [2.0, 2.0], theta = [0.3, 0.7])
    ref_any = k2_any((0.5, 0.7))
    @test k2_any(Any[0.5, 0.7]) ≈ ref_any
    @test k2_any(MinimalIndexablePoint(0.5, 0.7)) ≈ ref_any
    @test_throws ArgumentError k2_any(Any[0.5, 0.7, 0.9])
    @test_throws ArgumentError Kriging(x1, y1, 0.0, 4.0; theta = 0.4)(MinimalIndexablePoint(0.5, 0.7))
    q_offset = OffsetArray([0.5, 0.7], 0:1)
    @test_throws BoundsError k2_any(q_offset)
    @test_throws BoundsError std_error_at_point(k2_any, q_offset)

    # Exact exponents like big(2) and big(2)//1 must keep Float64 prediction and std error.
    k_ctrl = Kriging(x1, y1, 0.0, 4.0; p = 2, theta = 0.4)
    for p_exact in (big(2), big(2) // 1)
        k_big = Kriging(x1, y1, 0.0, 4.0; p = p_exact, theta = 0.4)
        pred_big = k_big(1.7)
        se_big = std_error_at_point(k_big, 1.7)
        @test pred_big isa Float64
        @test se_big isa Float64
        @test pred_big ≈ k_ctrl(1.7)
        @test se_big ≈ std_error_at_point(k_ctrl, 1.7)
    end

    # std_error_at_point must not copy the dense O(n^2) Cholesky factor per query,
    # including for fits carrying an explicitly upper-stored Cholesky factor.
    n_large = 512
    x_large = collect(range(0.0, 4.0; length = n_large))
    y_large = sin.(x_large)
    k_large = Kriging(x_large, y_large, 0.0, 4.0; p = 2.0, theta = 0.4)
    @test kriging_std_error_allocation(k_large, 1.7) <= 64 * n_large
    F_upper = cholesky(Symmetric(Matrix(k_large.R_fact), :U))
    k_upper = Kriging(
        k_large.x, k_large.y, k_large.lb, k_large.ub, k_large.p, k_large.theta,
        k_large.mu, k_large.b, k_large.sigma, F_upper, k_large.theta_auto,
        k_large.optimize_theta,
    )
    @test kriging_std_error_allocation(k_upper, 1.7) <= 64 * n_large
    @test std_error_at_point(k_upper, 1.7) ≈ reference_std_error(k_upper, 1.7) atol = interpolation_floor(k_upper)
end
