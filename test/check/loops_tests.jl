@testitem "check_loops: the prediction agrees with inference" begin
    import RxInfer: ModelLoops, getmodel, dependency_graph, computable

    @model function unknown_both(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = μ, precision = τ)
        end
    end
    @model function known_mean(y)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mean = 0.0, precision = τ)
        end
    end
    @model function random_walk(y)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        x[1] ~ Normal(mean = 0.0, variance = 100.0)
        y[1] ~ Normal(mean = x[1], variance = 1.0)
        for t in 2:length(y)
            x[t] ~ Normal(mean = x[t - 1], precision = τ)
            y[t] ~ Normal(mean = x[t], variance = 1.0)
        end
    end
    @model function two_paths(y)
        a ~ Normal(mean = 0.0, variance = 1.0)
        b ~ Normal(mean = a, variance = 1.0)
        c ~ Normal(mean = a, variance = 1.0)
        d ~ Normal(mean = b + c, variance = 1.0)
        y[1] ~ Normal(mean = d, variance = 1.0)
    end
    square(x) = x^2
    # The algorithms of a Delta node declare their own inputs
    @model function nonlinear(y, method)
        x ~ Normal(mean = 1.0, variance = 1.0)
        z ~ square(x) where {algorithm = method}
        for i in eachindex(y)
            y[i] ~ Normal(mean = z, variance = 1.0)
        end
    end

    separate = @constraints begin
        q(x, τ) = q(x)q(τ)
    end
    of_τ, of_μ = @initialization(q(τ) = GammaShapeRate(1.0, 1.0)), @initialization(q(μ) = NormalMeanVariance(0.0, 1.0))
    of_x = @initialization(q(x) = NormalMeanVariance(0.0, 1.0))
    message_a, message_d = @initialization(μ(a) = NormalMeanVariance(0.0, 1.0)), @initialization(μ(d) = NormalMeanVariance(0.0, 1.0))

    cases = [
        (known_mean(), (;), 0, true),
        (unknown_both(), (constraints = MeanField(),), 1, false),
        (unknown_both(), (constraints = MeanField(), initialization = of_τ), 1, true),
        (unknown_both(), (constraints = MeanField(), initialization = of_μ), 1, true),
        (unknown_both(), (constraints = MeanField(), initialization = FromPriors()), 1, true),
        (random_walk(), (constraints = separate,), 1, false),
        (random_walk(), (constraints = separate, initialization = of_τ), 1, true),
        (random_walk(), (constraints = separate, initialization = of_x), 1, false),
        (random_walk(), (constraints = MeanField(), initialization = FromPriors()), 1, true),
        (two_paths(), (;), 1, false),
        (two_paths(), (initialization = message_a,), 1, true),
        (two_paths(), (initialization = message_d,), 1, false),
        (nonlinear(method = Linearization()), (;), 0, true),
        (nonlinear(method = Unscented()), (;), 0, true),
    ]
    data = (y = [1.0, 2.0, 0.5],)
    single = (y = [1.0],)
    for (model, arguments, loops, runs) in cases
        observations = GraphPPL.get_model(model) === two_paths ? single : data
        result = check_loops(; model = model, data = observations, arguments...)
        @test result isa ModelLoops
        @test length(result.loops) == loops
        @test all(loop -> loop.started, result.loops) == runs
        inference = infer(; model = model, data = observations, arguments..., iterations = 3, catch_exception = true, disable_inference_error_hint = true)
        @test isnothing(inference.error) == runs
        # The same answer from a model that ran
        @test all(loop -> loop.started, check_loops(inference.model).loops) == runs
        # Exactly the marginals that can be computed have a value after inference
        graph = dependency_graph(getmodel(inference.model))
        for (quantity, done) in zip(graph.quantities, computable(graph))
            quantity.kind === :marginal || continue
            nodedata = GraphPPL.get_variable_data(getmodel(inference.model), only(quantity.variables))
            GraphPPL.is_anonymous(nodedata) && continue # `infer` does not compute the posterior of `b + c`
            variable = RxInfer.getvariable(nodedata)
            @test done == (RxInfer.Rocket.getrecent(RxInfer.ReactiveMP.get_stream_of_marginals(variable)) !== nothing)
        end
    end

    # The work grows with the number of edges, also for a variable with many connections
    long = (y = zeros(20_000),)
    check_loops(model = random_walk(), data = data, constraints = separate)
    @test (@allocated check_loops(model = random_walk(), data = long, constraints = separate)) < 2_000_000_000

    # Each start that the check gives is sufficient, and only those
    result = check_loops(model = random_walk(), data = data, constraints = separate)
    loop = only(result.loops)
    @test loop.starts == ["q(τ) = GammaShapeRate(1.0, 1.0)"] && loop.from_priors
    @test only(check_loops(model = two_paths(), data = single).loops).starts == ["μ(a) = NormalMeanVariance(0.0, 1.0)", "μ(b) = …", "μ(c) = …"]
    text = repr(MIME"text/plain"(), result)
    @test occursin("x[t] ~ Normal(mean = x[t - 1], precision = τ)", text)
    @test occursin("initialization = FromPriors()", text)
    @test occursin("gppl-view", repr(MIME"text/html"(), result))
    @test occursin("needs an initialization", repr(MIME"image/svg+xml"(), visualize_model(result)))
end

@testitem "check_loops: variables that need a factorization get no initial value as advice" begin
    @model function iid(y)
        μ ~ Normal(mean = 0.0, variance = 100.0)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        y .~ Normal(mean = μ, precision = τ)
    end

    data = (y = [1.0, 2.0, 0.5],)
    result = check_loops(model = iid(), data = data)
    text = repr(MIME"text/plain"(), result)
    @test length(result.clusters) == 1
    @test occursin("need a factorization", text) && occursin("constraints = MeanField()", text)
    @test !occursin("sufficient to start", text) && !occursin("@initialization", text)
    # With the factorization, the initial value is the advice
    result = check_loops(model = iid(), data = data, constraints = MeanField())
    @test isempty(result.clusters)
    @test occursin("initialization = FromPriors()", repr(MIME"text/plain"(), result))
end
