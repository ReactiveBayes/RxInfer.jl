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
