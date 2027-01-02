using SciMLTesting, Surrogates, Test
using AllocCheck, JET

# ExplicitImports can only see an extension module once its trigger package is
# loaded, so load every weakdep here to bring the extensions under QA.
using AbstractGPs, GaussianMixtures, LIBSVM, Lux, Optimisers, PolyChaos, XGBoost

const SURROGATE_EXTENSIONS = (
    :SurrogatesAbstractGPsExt,
    :SurrogatesLuxExt,
    :SurrogatesMOEExt,
    :SurrogatesPolyChaosExt,
    :SurrogatesSVMExt,
    :SurrogatesXGBoostExt,
)

# ExplicitImports silently skips an extension that fails to load, so assert the
# extension modules actually exist rather than trusting a green run_qa.
@testset "Extensions loaded" begin
    for ext in SURROGATE_EXTENSIONS
        @test Base.get_extension(Surrogates, ext) !== nothing
    end
end

run_qa(
    Surrogates;
    aqua_kwargs = (;
        # QA loads Lux/XGBoost/JET/etc.; Aqua's subprocess precompile flakes on CI
        # ("done.log was not created, but precompilation exited"), not a real task leak.
        persistent_tasks = false,
    ),
    # These dependency APIs are public, but current releases do not yet attach Julia public metadata.
    ei_kwargs = (;
        all_explicit_imports_are_public = (; ignore = (:Buffer,)),
        all_qualified_accesses_are_public = (;
            ignore = (
                Symbol("@deprecate_binding"),
                :AbstractVecOrTuple,
                :ProductIterator,
                :RefValue,
                :_check_sequence,
                # Surrogates' own internals, shared with its extensions: the
                # rules for appending a sample, matching a point to the stored
                # representation, and building a composite's component.
                :_append_samples,
                :_build_component,
                :_check_dimension,
                :_is_single_sample,
                :_match_stored,
            ),
        ),
    ),
    reexports_allow = (
        :GoldenSample, :GridSample, :HaltonSample, :KroneckerSample,
        :LatinHypercubeSample, :RandomSample, :SamplingAlgorithm,
        :SobolSample,
        # The SurrogatesBase interface Surrogates implements and re-exports.
        :update!, :parameters, :hyperparameters, :update_hyperparameters!,
    ),
)

@testset "JET inference and AllocCheck on InverseDistanceSurrogate prediction" begin
    x1 = [0.2, 1.1, 2.5, 3.8]
    y1 = sin.(x1)
    s1 = InverseDistanceSurrogate(x1, y1, 0.0, 4.0; p = 2.0)
    JET.@test_opt target_modules = (Surrogates,) s1(1.7)
    @test isempty(AllocCheck.check_allocs(s1, (Float64,)))

    x2 = [(0.1, 0.2), (1.3, 0.7), (2.4, 1.9), (3.1, 0.4)]
    y2 = [1.0, 2.0, 3.0, 4.0]
    s2 = InverseDistanceSurrogate(x2, y2, [0.0, 0.0], [4.0, 3.0]; p = 2.0)
    JET.@test_opt target_modules = (Surrogates,) s2((1.5, 1.0))
    JET.@test_opt target_modules = (Surrogates,) s2([1.5, 1.0])
    @test isempty(AllocCheck.check_allocs(s2, (Tuple{Float64, Float64},)))
    @test isempty(AllocCheck.check_allocs(s2, (Vector{Float64},)))
end

@testset "JET inference and AllocCheck on Kriging prediction and std_error_at_point" begin
    x1 = [0.2, 1.1, 2.5, 3.8]
    y1 = sin.(x1)
    k1 = Kriging(x1, y1, 0.0, 4.0; p = 2.0, theta = 0.4)
    JET.@test_opt target_modules = (Surrogates,) k1(1.7)
    JET.@test_opt target_modules = (Surrogates,) std_error_at_point(k1, 1.7)
    @test isempty(AllocCheck.check_allocs(k1, (Float64,)))

    x2 = [(0.1, 0.2), (1.3, 0.7), (2.4, 1.9), (3.1, 0.4)]
    y2 = [1.0, 2.0, 3.0, 4.0]
    k2 = Kriging(x2, y2, [0.0, 0.0], [4.0, 3.0]; p = [2.0, 2.0], theta = [0.3, 0.7])
    JET.@test_opt target_modules = (Surrogates,) k2((1.5, 1.0))
    JET.@test_opt target_modules = (Surrogates,) std_error_at_point(k2, (1.5, 1.0))
    @test isempty(AllocCheck.check_allocs(k2, (Tuple{Float64, Float64},)))
end
