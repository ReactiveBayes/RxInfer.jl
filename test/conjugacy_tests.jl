@testitem "each entry of the table of conjugate priors runs" begin
    using LinearAlgebra
    import RxInfer: CONJUGATE_PRIORS, GraphPPL, nonconjugate_pairs

    # The statement that uses `θ` in the role of the entry, and data for it
    likelihood = Dict(
        (Bernoulli, :p) => (:(y ~ Bernoulli(θ)), 1.0),
        (Categorical, :p) => (:(y ~ Categorical(θ)), [1.0, 0.0]),
        (DiscreteTransition, :a) => (:(y ~ DiscreteTransition([1.0, 0.0], θ)), [1.0, 0.0]),
        (Poisson, :l) => (:(y ~ Poisson(θ)), 3),
        (NormalMeanVariance, :μ) => (:(y ~ Normal(mean = θ, variance = 1.0)), 1.0),
        (NormalMeanPrecision, :μ) => (:(y ~ Normal(mean = θ, precision = 1.0)), 1.0),
        (NormalMeanVariance, :v) => (:(y ~ Normal(mean = 0.0, variance = θ)), 1.0),
        (NormalMeanPrecision, :τ) => (:(y ~ Normal(mean = 0.0, precision = θ)), 1.0),
        (MvNormalMeanCovariance, :μ) => (:(y ~ MvNormal(mean = θ, covariance = diageye(2))), [1.0, 2.0]),
        (MvNormalMeanPrecision, :μ) => (:(y ~ MvNormal(mean = θ, precision = diageye(2))), [1.0, 2.0]),
        (MvNormalMeanCovariance, :Σ) => (:(y ~ MvNormal(mean = zeros(2), covariance = θ)), [1.0, 2.0]),
        (MvNormalMeanPrecision, :Λ) => (:(y ~ MvNormal(mean = zeros(2), precision = θ)), [1.0, 2.0]),
        (MvNormalMeanScalePrecision, :γ) => (:(y ~ MvNormalMeanScalePrecision(zeros(2), θ)), [1.0, 2.0]),
        (GammaShapeRate, :β) => (:(y ~ Gamma(shape = 2.0, rate = θ)), 1.0),
    )

    k, d = 2, 2
    for entry in CONJUGATE_PRIORS
        isempty(entry.priors) && continue
        @testset "$(entry.likelihood), $(entry.interface)" begin
            statement, y = likelihood[(entry.likelihood, entry.interface)]
            prior = :(θ ~ $(Meta.parse(entry.example)))
            name = gensym(:conjugate)
            @eval @model function $name(y)
                $prior
                $statement
            end
            generator = @eval $name()
            result = infer(model = generator, data = (y = y,))
            @test haskey(result.posteriors, :θ)
            # The model has the node and the interface of the entry
            model = RxInfer.getmodel(result.model)
            factor = last(collect(GraphPPL.get_factors(model)))
            @test GraphPPL.get_functional_form(GraphPPL.get_factor_data(model, factor)) <: entry.likelihood
            @test any(v -> GraphPPL.get_name(GraphPPL.get_edge_data(model, v, factor)) === entry.interface, GraphPPL.variable_neighbors(model, factor))
            @test isempty(nonconjugate_pairs(result.model))
        end
    end
end

@testitem "a prior that is not conjugate: the error names the statements and a prior that works" begin
    using LinearAlgebra
    import RxInfer: NonConjugatePriorError

    failure(model, y; kwargs...) = try
        infer(; model = model, data = (y = y,), kwargs...)
        nothing
    catch error
        error
    end
    text(error) = sprint(showerror, error)

    numbers, vectors = [1.0, 2.0, 0.5], [[1.0, 2.0], [0.5, 0.1], [0.2, 0.3]]

    @model function gamma_variance(y)
        θ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = 0.0, variance = θ)
        end
    end
    @model function inverse_gamma_precision(y)
        θ ~ InverseGamma(2.0, 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = 0.0, precision = θ)
        end
    end
    @model function wishart_covariance(y)
        θ ~ Wishart(3, diageye(2))
        for i in eachindex(y)
            y[i] ~ MvNormal(mean = zeros(2), covariance = θ)
        end
    end
    @model function inverse_wishart_precision(y)
        θ ~ InverseWishart(4, diageye(2))
        for i in eachindex(y)
            y[i] ~ MvNormal(mean = zeros(2), precision = θ)
        end
    end

    # A swap has two solutions: the other prior, or the other parameter
    for (model, y, prior, parameter) in (
            (gamma_variance, numbers, "θ ~ InverseGamma(", "precision = …"),
            (inverse_gamma_precision, numbers, "θ ~ Gamma(", "variance = …"),
            (wishart_covariance, vectors, "θ ~ InverseWishart(", "precision = …"),
            (inverse_wishart_precision, vectors, "θ ~ Wishart(", "covariance = …"),
        )
        error = failure(model(), y)
        @test error isa NonConjugatePriorError
        @test length(error.pairs) == 1 # one for the loop, not one for each step
        @test occursin(prior, text(error))
        @test occursin(parameter, text(error))
        @test occursin("of `$(nameof(model))`", text(error))
        @test !occursin("fallback", text(error)) # the schemes do not support most swaps
        # Without the hints, the original error
        @test !(failure(model(), y; disable_inference_error_hint = true) isa NonConjugatePriorError)
    end

    @model function normal_probability(y)
        p ~ Normal(mean = 0.5, variance = 0.1)
        for i in eachindex(y)
            y[i] ~ Bernoulli(p)
        end
    end
    error = failure(normal_probability(), [1.0, 0.0])
    @test error isa NonConjugatePriorError
    @test occursin("p ~ Normal(mean = 0.5, variance = 0.1)", text(error))
    @test occursin("y[i] ~ Bernoulli(p)", text(error))
    @test occursin("p ~ Beta(1.0, 1.0)", text(error))
    @test occursin("fallback = NaturalGradientPropagation()", text(error))
    withenv("RXINFER_ADVANCED_HINTS" => "false") do
        @test occursin("p ~ Beta(1.0, 1.0)", text(error))
        @test !occursin("fallback", text(error))
    end
    # The advice of the message works
    @test infer(
        model = normal_probability(), data = (y = [1.0, 0.0],),
        fallback = NaturalGradientPropagation(), iterations = 10,
    ) isa InferenceResult

    result = infer(model = normal_probability(), data = (y = [1.0, 0.0],), catch_exception = true)
    @test first(result.error) isa NonConjugatePriorError

    # The streaming engine gives the same explanation
    @model function streaming_probability(y, a, b)
        p ~ Normal(mean = a, variance = b)
        y ~ Bernoulli(p)
    end
    autoupdates = @autoupdates begin
        a, b = mean_var(q(p))
    end
    @test_throws NonConjugatePriorError infer(
        model = streaming_probability(), datastream = from([(y = 1.0,)]), autostart = true,
        autoupdates = autoupdates, initialization = @initialization(q(p) = NormalMeanVariance(0.5, 0.1)),
    )
end

@testitem "a model shows its picture" begin
    import RxInfer: create_model

    @model function pictured(y)
        θ ~ Beta(1.0, 1.0)
        for i in eachindex(y)
            y[i] ~ Bernoulli(θ)
        end
    end

    result = infer(model = pictured(), data = (y = [1.0, 0.0],))
    for model in (result.model, create_model(pictured() | (y = [1.0, 0.0],)))
        @test showable(MIME"text/html"(), model)
        @test occursin("for i in eachindex(y)", repr(MIME"image/svg+xml"(), model))
        @test occursin("Bernoulli", repr(MIME"text/plain"(), model))
        withenv(() -> (@test !showable(MIME"text/html"(), model)), "GRAPHPPL_DISPLAY_MODEL" => "false")
    end
end

@testitem "random variables that stay joint: the error gives a factorization that works" begin
    import RxInfer: MissingFactorizationError, NonConjugatePriorError, joint_clusters

    failure(model, y; kwargs...) = try
        infer(; model = model, data = (y = y,), kwargs...)
        nothing
    catch error
        error
    end
    text(error) = sprint(showerror, error)
    data = [1.0, 2.0, 0.5]

    @model function unknown_both(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = μ, precision = τ)
        end
    end
    @model function unknown_step(y)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        x[1] ~ Normal(mean = 0.0, variance = 100.0)
        y[1] ~ Normal(mean = x[1], variance = 1.0)
        for t in 2:length(y)
            x[t] ~ Normal(mean = x[t - 1], precision = τ)
            y[t] ~ Normal(mean = x[t], variance = 1.0)
        end
    end
    @model function known_mean(y)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = 0.0, precision = τ)
        end
    end

    separate_mean = @constraints begin
        q(μ, τ) = q(μ)q(τ)
    end
    separate_step = @constraints begin
        q(x, τ) = q(x)q(τ)
    end
    for (model, constraints, line, statement) in (
            (unknown_both, separate_mean, "q(μ, τ) = q(μ)q(τ)", "y[i] ~ Normal(mean = μ, precision = τ)"),
            (unknown_step, separate_step, "q(x, τ) = q(x)q(τ)", "x[t] ~ Normal(mean = x[t - 1], precision = τ)"),
        )
        error = failure(model(), data)
        @test error isa MissingFactorizationError
        @test length(error.clusters) == 1
        @test occursin(line, text(error))
        @test occursin(statement, text(error))
        @test occursin("constraints = MeanField(), initialization = FromPriors()", text(error))
        # Both solutions of the message work
        for solution in (MeanField(), constraints)
            result = infer(model = model(), data = (y = data,), constraints = solution, initialization = FromPriors(), iterations = 10)
            @test haskey(result.posteriors, :τ)
            @test isempty(joint_clusters(result.model))
        end
    end

    # RxInfer separates the constants and the data, so one unknown variable needs no constraint
    @test isnothing(failure(known_mean(), data))

    # A factorization without an initialization: the error of `infer` gives `FromPriors()`
    error = failure(unknown_both(), data; constraints = MeanField(), disable_inference_error_hint = true)
    @test occursin("FromPriors()", text(error))

    # A prior that is not conjugate comes first
    @model function both_problems(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        v ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = μ, variance = v)
        end
    end
    @test failure(both_problems(), data) isa NonConjugatePriorError
end

@testitem "an error with another cause stays the original error" begin
    import RxInfer: NonConjugatePriorError

    struct StopFromCallback <: Exception end
    failure(; kwargs...) = try
        infer(; kwargs...)
        nothing
    catch error
        error
    end
    stop = (before_iteration = event -> throw(StopFromCallback()),)

    @model function normal_probability(y)
        p ~ Normal(mean = 0.5, variance = 0.1)
        for i in eachindex(y)
            y[i] ~ Bernoulli(p)
        end
    end
    @model function unknown_both(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = μ, precision = τ)
        end
    end
    # The models have a known problem, but it is not the cause of these errors
    for model in (normal_probability(), unknown_both())
        @test failure(model = model, data = (y = [1.0, 0.0],), callbacks = stop, iterations = 2) isa StopFromCallback
        @test failure(model = model, data = (y = ["a"],)) isa ErrorException
    end
    in_callback = (before_iteration = event -> sqrt(-1.0),)
    @test failure(model = normal_probability(), data = (y = [1.0],), callbacks = in_callback, iterations = 2) isa DomainError

    # The streaming engine follows `disable_inference_error_hint`
    @model function streaming_probability(y, a, b)
        p ~ Normal(mean = a, variance = b)
        y ~ Bernoulli(p)
    end
    autoupdates = @autoupdates begin
        a, b = mean_var(q(p))
    end
    arguments = (
        model = streaming_probability(), data = (y = [1.0],), autoupdates = autoupdates,
        initialization = @initialization(q(p) = NormalMeanVariance(0.5, 0.1)),
    )
    @test failure(; arguments...) isa NonConjugatePriorError
    @test failure(; arguments..., disable_inference_error_hint = true) isa ErrorException
end

@testitem "the search for priors takes linear time" begin
    @model function normal_probability(y)
        p ~ Normal(mean = 0.5, variance = 0.1)
        for i in eachindex(y)
            y[i] ~ Bernoulli(p)
        end
    end
    RxInfer.nonconjugate_pairs(RxInfer.model_to_check(model = normal_probability(), data = (y = ones(10),)))
    model = RxInfer.model_to_check(model = normal_probability(), data = (y = ones(30_000),))
    @test (@elapsed RxInfer.nonconjugate_pairs(model)) < 1 # 4 s when each statement searched all others
end
