@testitem "an error with another cause stays the original error" begin
    import RxInfer: NonConjugatePriorError

    struct StopFromCallback <: Exception end
    # The hints stay on, so the CI setting that makes an error of each hint is off here
    failure(; kwargs...) = withenv("THROW_ON_INFERENCE_ERROR_HINT" => nothing) do
        try
            infer(; kwargs...)
            nothing
        catch error
            error
        end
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
