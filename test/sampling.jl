using Surrogates
using QuasiMonteCarlo
using QuasiMonteCarlo: KroneckerSample, GoldenSample
using Distributions: Cauchy, Normal
using Test

"""
Errors of QuasiMonteCarlo's bounds check: `AssertionError` up to 0.5.1.
SciML/QuasiMonteCarlo.jl#212 throws `ArgumentError` for reversed bounds and `DomainError` for empty ones.
"""
const BoundsCheckError = Union{AssertionError, ArgumentError, DomainError}

struct AxisSample <: QuasiMonteCarlo.SamplingAlgorithm end

function QuasiMonteCarlo.sample(n::Integer, d::Integer, ::AxisSample, ::Type{T}) where {T}
    return T[(i + 2j - 2) // 16 for i in 1:d, j in 1:n]
end

@testset "Sampling geometry" begin
    for T in (Float32, Float64)
        lb = T[-8, 16, 100]
        ub = T[-4, 32, 164]
        sampler = AxisSample()
        @test Surrogates.sample(2, lb[1], ub[1], sampler) == T[-7.75, -7.25]
        @test Surrogates.sample(2, lb, ub, sampler) == [
            (T(-7.75), T(18), T(112)), (T(-7.25), T(20), T(120)),
        ]
        section = SectionSample(T[NaN, 24, NaN], sampler)
        @test Surrogates.sample(2, lb, ub, section) == [
            (T(-7.75), T(24), T(108)), (T(-7.25), T(24), T(116)),
        ]
        @test_throws BoundsCheckError Surrogates.sample(2, ub, lb, section)
    end
end

#1D

@testset "Sampling" begin
    lb = 0.0
    ub = 5.0
    n = 5
    d = 1

    ## Sampling methods from QuasiMonteCarlo.jl ##

    # GridSample
    s = Surrogates.sample(n, lb, ub, GridSample())
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    # RandomSample
    s = Surrogates.sample(n, lb, ub, RandomSample())
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    # SobolSample
    s = Surrogates.sample(n, lb, ub, SobolSample())
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    # LatinHypercubeSample
    s = Surrogates.sample(n, lb, ub, LatinHypercubeSample())
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    # LowDiscrepancySample
    s = Surrogates.sample(20, lb, ub, HaltonSample())
    @test s isa Vector{Float64} && length(s) == 20 && all(x -> lb ≤ x ≤ ub, s)

    # LatticeRuleSample (not originally in Surrogates.jl, now available through QuasiMonteCarlo.jl)
    s = Surrogates.sample(20, lb, ub, LatticeRuleSample())
    @test s isa Vector{Float64} && length(s) == 20 && all(x -> lb ≤ x ≤ ub, s)

    # Distribution sampling (Cauchy)
    s = Surrogates.sample(n, d, Cauchy())
    @test s isa Vector{Float64} && length(s) == n

    # Distributions sampling (Normal)
    s = Surrogates.sample(n, d, Normal(0, 4))
    @test s isa Vector{Float64} && length(s) == n

    ## Sampling methods specific to Surrogates.jl ##

    # KroneckerSample
    s = Surrogates.sample(n, lb, ub, KroneckerSample([sqrt(2)], NoRand()))
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    # GoldenSample
    s = Surrogates.sample(n, lb, ub, GoldenSample())
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    # SectionSample
    constrained_val = 1.0
    s = Surrogates.sample(n, lb, ub, SectionSample([NaN64], RandomSample()))
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)

    s = Surrogates.sample(n, lb, ub, SectionSample([constrained_val], RandomSample()))
    @test s isa Vector{Float64} && length(s) == n && all(x -> lb ≤ x ≤ ub, s)
    @test all(==(constrained_val), s)
    # Surrogates checks the count itself, before QuasiMonteCarlo sees the call.
    for coordinate in (NaN64, constrained_val)
        @test_throws AssertionError("Number of samples must be greater than zero") Surrogates.sample(
            0, lb, ub, SectionSample([coordinate], RandomSample())
        )
    end
    @test_throws BoundsCheckError Surrogates.sample(
        n, ub, lb, SectionSample([NaN64], RandomSample())
    )
    @test_throws BoundsCheckError Surrogates.sample(
        n, Float64[], Float64[], SectionSample(Float64[], RandomSample())
    )

    # ND
    # Now that we use QuasiMonteCarlo.jl, these tests are to make sure that we transform the output
    # from a Matrix to a Vector of Tuples properly for ND problems.

    lb = [0.1, -0.5]
    ub = [1.0, 20.0]
    n = 5
    d = 2

    #GridSample{T}, on a full 2 × 2 grid
    s = Surrogates.sample(2^d, lb, ub, GridSample())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #RandomSample()
    s = Surrogates.sample(n, lb, ub, RandomSample())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #SobolSample()
    s = Surrogates.sample(n, lb, ub, SobolSample())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #LHS
    s = Surrogates.sample(n, lb, ub, LatinHypercubeSample())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #LDS
    s = Surrogates.sample(n, lb, ub, HaltonSample())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #Distribution 1
    s = Surrogates.sample(n, d, Cauchy())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #Distribution 2
    s = Surrogates.sample(n, d, Normal(3, 5))
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #Kronecker
    s = Surrogates.sample(n, lb, ub, KroneckerSample([sqrt(2), 3.1415], NoRand()))
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    #Golden
    s = Surrogates.sample(n, lb, ub, GoldenSample())
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true

    # SectionSample
    constrained_val = 1.0
    s = Surrogates.sample(n, lb, ub, SectionSample([NaN64, constrained_val], RandomSample()))
    @test all(x -> x[end] == constrained_val, s)
    @test isa(s, Array{Tuple{typeof(s[1][1]), typeof(s[1][1])}, 1}) == true
    @test all(x -> lb[1] ≤ x[1] ≤ ub[1], s)
end
