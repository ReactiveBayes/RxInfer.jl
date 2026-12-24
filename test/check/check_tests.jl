@testitem "check: the problems in the order in which they stop inference" begin
    import RxInfer: ModelCheck, MissingInitializationError

    @model function measurements(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = μ, precision = τ)
        end
    end
    @model function wrong_prior(y)
        v ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = 0.0, variance = v)
        end
    end
    data = (y = [1.0, 2.0, 0.5],)
    kinds(result) = [issue.kind for issue in result]

    @test kinds(check_model(model = wrong_prior(), data = data)) == [:conjugacy]
    @test kinds(check_model(model = measurements(), data = data)) == [:factorization]
    @test kinds(check_model(model = measurements(), data = data, constraints = MeanField())) == [:initialization]
    result = check_model(model = measurements(), data = data, constraints = MeanField(), initialization = FromPriors(), iterations = 10)
    @test result isa ModelCheck && isempty(result) && length(result) == 0
    @test repr(MIME"text/plain"(), result) == "No known problems."

    result = check_model(model = measurements(), data = data)
    text = repr(MIME"text/plain"(), result)
    @test occursin("`μ` and `τ` are unknown together", text) && occursin("MeanField()", text)
    @test occursin("are unknown together", repr(MIME"text/html"(), result))

    # The arguments of `infer` are correct, other arguments are not
    @test_throws "do not know the argument `constraint`" check_model(model = measurements(), data = data, constraint = MeanField())

    # `infer` gives the same information
    error = try
        infer(model = measurements(), data = data, constraints = MeanField())
    catch err
        err
    end
    @test error isa MissingInitializationError
    @test occursin("FromPriors()", sprint(showerror, error)) && occursin("have not been updated", sprint(showerror, error))
end

@testitem "check agrees with inference: approximations, chains, and expressions" begin
    @model function normal_probability(y)
        p ~ Normal(mean = 0.5, variance = 0.1)
        for i in eachindex(y)
            y[i] ~ Bernoulli(p)
        end
    end
    @model function gamma_variance(y)
        v ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = 0.0, variance = v)
        end
    end
    @model function sum_of_means(y)
        a ~ Normal(mean = 0.0, variance = 1.0)
        b ~ Normal(mean = 0.0, variance = 1.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = a + b, precision = τ)
        end
    end
    @model function chain(y)
        A ~ DirichletCollection(ones(2, 2))
        s0 ~ Categorical([0.5, 0.5])
        previous = s0
        for t in eachindex(y)
            s[t] ~ DiscreteTransition(previous, A)
            y[t] ~ DiscreteTransition(s[t], [0.9 0.1; 0.1 0.9])
            previous = s[t]
        end
    end
    works(; kwargs...) = try
        infer(; kwargs...)
        true
    catch
        false
    end
    kinds(; kwargs...) = [issue.kind for issue in check_model(; kwargs...)]

    numbers, states = [1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]
    separate = @constraints begin
        q(s0, s, A) = q(s0, s)q(A)
    end
    point = (default_form_constraint = PointMassFormConstraint(optimizer = (args...) -> 0.5),)
    for (problem, arguments) in (
            (:conjugacy, (model = normal_probability(), data = (y = numbers,))),
            (nothing, (model = normal_probability(), data = (y = numbers,), fallback = NaturalGradientPropagation(), iterations = 5)),
            (nothing, (model = normal_probability(), data = (y = numbers,), options = point)),
            (:conjugacy, (model = gamma_variance(), data = (y = numbers,), fallback = NaturalGradientPropagation(), iterations = 5)),
            (:factorization, (model = chain(), data = (y = states,))),
            (:initialization, (model = chain(), data = (y = states,), constraints = separate)),
            (nothing, (model = chain(), data = (y = states,), constraints = separate, initialization = FromPriors(), iterations = 5)),
            # `FromPriors()` gives no value to a discrete chain
            (:initialization, (model = chain(), data = (y = states,), constraints = MeanField(), initialization = FromPriors(), iterations = 5)),
            (:initialization, (model = sum_of_means(), data = (y = numbers,), constraints = MeanField(), initialization = FromPriors(), iterations = 5)),
        )
        found = kinds(; arguments...)
        @test isnothing(problem) ? isempty(found) : problem in found
        @test works(; arguments..., disable_inference_error_hint = true) == isnothing(problem)
    end

    # The advice for the sum of two variables: the priors and one message. The advice works.
    arguments = (model = sum_of_means(), data = (y = numbers,), constraints = MeanField())
    @test any(advice -> occursin("FromPriors(@initialization(μ(a) = ", advice), only(check_model(; arguments...)).advice)
    @test works(; arguments..., initialization = FromPriors(@initialization(μ(a) = NormalMeanVariance(0.0, 1.0))), iterations = 5)
    # A result of an expression has no name for `@constraints`
    text = try
        infer(model = sum_of_means(), data = (y = numbers,))
    catch error
        sprint(showerror, error)
    end
    @test occursin("an expression and `τ`", text) && !occursin("anonymous", text) && !occursin("@constraints begin", text)
end

@testitem "check accepts the arguments of infer, and does not change a model" begin
    @model function coin(y, a, b)
        p ~ Beta(a, b)
        y ~ Bernoulli(p)
    end
    autoupdates = @autoupdates begin
        a, b = params(q(p))
    end
    initialization = @initialization(q(p) = Beta(1.0, 1.0))
    @test isempty(check_model(model = coin(), data = (y = [1.0, 0.0],), autoupdates = autoupdates, initialization = initialization, session = nothing, trace = true, benchmark = true))
    @test isempty(check_model(model = coin(), datastream = from([(y = 1.0,)]), autoupdates = autoupdates, initialization = initialization))
    @test isempty(check_model(model = coin(a = 1.0, b = 1.0), predictvars = (y = KeepLast(),)))
    @test_throws "Use the arguments of `infer`" check_model(RxInfer.create_model(coin(a = 1.0, b = 1.0) | (y = 1.0,)))
    @test_throws "do not know the argument `dta`" check_model(model = coin(), dta = 1)

    @model function unknown_both(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        y ~ Normal(mean = μ, precision = τ)
    end
    model = RxInfer.model_to_check(model = unknown_both(), data = (y = 1.0,), constraints = MeanField())
    @test length(check_model(model)) == 1 && length(check_model(model)) == 1
end
