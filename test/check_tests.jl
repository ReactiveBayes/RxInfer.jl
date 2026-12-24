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

@testitem "visualize_model: a model with its automatic updates" begin
    @model function coin(a, b, y)
        θ ~ Beta(a, b)
        y ~ Bernoulli(θ)
    end
    @model function filter_step(y, m, v)
        x_previous ~ Normal(mean = m, variance = v)
        x ~ Normal(mean = x_previous, variance = 1.0)
        y ~ Normal(mean = x, variance = 1.0)
    end
    links(view) = Set((RxInfer.GraphPPL.title(view.nodes[l.from]), RxInfer.GraphPPL.title(view.nodes[l.to]), l.label) for l in view.links)

    updates = @autoupdates begin
        a, b = params(q(θ))
    end
    expected = Set([("θ", "a", "params(q(θ))"), ("θ", "b", "params(q(θ))")])
    @test links(visualize_model(coin(); autoupdates = updates, y = 1.0)) == expected
    engine = infer(model = coin(), autoupdates = updates, data = (y = [1.0, 0.0],), initialization = @initialization(q(θ) = Beta(1, 1)))
    @test links(visualize_model(engine)) == expected
    @test isempty(links(visualize_model(engine.model)))

    updates = @autoupdates begin
        m = mean(q(x))
        v = var(q(x)) + 1.0
    end
    @test links(visualize_model(filter_step(); autoupdates = updates, y = 1.0)) == Set([("x", "m", "mean(q(x))"), ("x", "v", "+(var(q(x)), 1.0)")])

    wrong = @autoupdates begin
        a, b = params(q(w))
    end
    @test_throws "no variable named `w`" visualize_model(coin(); autoupdates = wrong, y = 1.0)
end

@testitem "visualize_model: from a model with data, and from the result of inference" begin
    import RxInfer: GraphPPL

    @model function coin(y)
        θ ~ Beta(1.0, 1.0)
        for i in eachindex(y)
            y[i] ~ Bernoulli(θ)
        end
    end
    data = (y = [1.0, 0.0, 1.0],)
    before = visualize_model(coin() | data)
    result = infer(model = coin(), data = data)
    after = result.model.structure
    @test before isa GraphPPL.ModelView && after isa GraphPPL.ModelView
    @test repr(MIME"image/svg+xml"(), before) == repr(MIME"image/svg+xml"(), after)
    @test :structure in propertynames(result.model) && result.model.model === getmodel(result.model)
    @test occursin("y[i] ~ Bernoulli(θ)", repr(MIME"text/plain"(), before))
    @test showable(MIME"text/html"(), before)
    # `infer` itself shows only the summary of the result
    @test !showable(MIME"text/html"(), result)

    @model function online(a, b, y)
        θ ~ Beta(a, b)
        y ~ Bernoulli(θ)
    end
    autoupdates = @autoupdates begin
        a, b = params(q(θ))
    end
    @test occursin("params(q(θ))", repr(MIME"image/svg+xml"(), visualize_model(online() | (y = 1.0,); autoupdates)))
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

@testitem "@initialization with an unknown name gives the nearest name" begin
    @model function coin(y)
        theta ~ Beta(1.0, 1.0)
        y .~ Bernoulli(theta)
    end

    run(initialization) = infer(model = coin(), data = (y = [1.0, 0.0],), initialization = initialization)
    @test_throws "Did you mean `theta`?" run(@initialization(q(thta) = Beta(1.0, 1.0)))
    @test_throws "The model has the variables `theta`, `y`." run(@initialization(q(nope) = Beta(1.0, 1.0)))
    @test_throws ArgumentError run(@initialization(μ(nope) = Beta(1.0, 1.0)))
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

@testitem "visualize_model shows the constraints" begin
    @model function walk(y, a)
        τ ~ Gamma(shape = 1.0, rate = 1.0)
        previous ~ Normal(mean = a, variance = 100.0)
        for t in eachindex(y)
            x[t] ~ Normal(mean = previous, precision = τ)
            y[t] ~ Normal(mean = x[t], variance = 1.0)
            previous = x[t]
        end
    end
    text(view) = repr(MIME"text/plain"(), view)
    constraints = @constraints begin
        q(previous, x, τ) = q(previous, x)q(τ)
    end
    data = (y = rand(5),)
    expected = "{x[t], x[t - 1] or previous} {τ}"

    @test !occursin(expected, text(visualize_model(walk(a = 0.0) | data)))
    view = visualize_model(walk(a = 0.0) | data; constraints)
    @test occursin(expected, text(view))
    @test occursin("data-constraints", repr(MIME"image/svg+xml"(), view))
    @test text(visualize_model(walk(a = 0.0); constraints, data...)) == text(view)
    @test occursin("{x[t]} {x[t - 1] or previous} {τ}", text(visualize_model(walk(a = 0.0) | data; constraints = MeanField())))

    # The same clusters as the model of `infer`
    result = infer(model = walk(a = 0.0), data = data, constraints = constraints, initialization = FromPriors(), iterations = 2)
    @test text(result.model.structure) == text(view)

    # Together with the automatic updates
    autoupdates = @autoupdates begin
        a = mean(q(τ))
    end
    both = text(visualize_model(walk() | data; autoupdates, constraints))
    @test occursin(expected, both) && occursin("mean(q(τ))", both)
end

@testitem "A constraint that separates the inputs of an expression without a name gets a clear error" begin
    # The planner of a robot. `A * x + B * u` has no name, so `q(x)q(u)` does not say to which cluster it belongs.
    @model function unnamed_planner(goal, A, B, T)
        x_0 ~ MvNormalMeanCovariance(zeros(2), diageye(2))
        previous = x_0
        for k in 1:T
            u[k] ~ MvNormalMeanCovariance(zeros(1), diageye(1))
            x[k] ~ MvNormalMeanCovariance(A * previous + B * u[k], diageye(2))
            goal[k] ~ MvNormalMeanCovariance(x[k], diageye(2))
            previous = x[k]
        end
    end
    @model function named_planner(goal, A, B, T)
        x_0 ~ MvNormalMeanCovariance(zeros(2), diageye(2))
        previous = x_0
        for k in 1:T
            u[k] ~ MvNormalMeanCovariance(zeros(1), diageye(1))
            m[k] := A * previous + B * u[k]
            x[k] ~ MvNormalMeanCovariance(m[k], diageye(2))
            goal[k] ~ MvNormalMeanCovariance(x[k], diageye(2))
            previous = x[k]
        end
    end
    parameters = (A = [1.0 1.0; 0.0 1.0], B = [0.0; 1.0;;], T = 4)
    data = (goal = [ones(2) for _ in 1:4],)

    constraints = @constraints begin
        q(x, u) = q(x)q(u)
    end
    unnamed = unnamed_planner(; parameters...)
    for run in (() -> infer(; model = unnamed, data, constraints), () -> visualize_model(unnamed | data; constraints))
        err = try
            run()
        catch e
            e
        end
        text = sprint(showerror, err)
        @test occursin("`q(x, u) = q(x)q(u)`", text)
        @test occursin("give the expression a name in the model", text)
        @test !occursin("ResolvedFactorizationConstraint", text)
    end

    # The advice of the error works
    constraints = @constraints begin
        q(x, m, u) = q(x, m)q(u)
    end
    initialization = @initialization begin
        q(x) = MvNormalMeanCovariance(zeros(2), diageye(2))
        q(m) = MvNormalMeanCovariance(zeros(2), diageye(2))
        q(u) = MvNormalMeanCovariance(zeros(1), diageye(1))
    end
    named = named_planner(; parameters...)
    result = infer(; model = named, data, constraints, initialization, iterations = 3, free_energy = true)
    @test length(result.posteriors[:x][end]) == 4
    @test all(isfinite, result.free_energy)
    @test visualize_model(named | data; constraints) isa RxInfer.GraphPPL.ModelView
end

@testitem "visualize_model shows the algorithms that are not the default" begin
    import RxInfer: GraphPPL
    double(x) = 2x
    combine(a, b) = a * tanh(b)
    @model function nonlinear(z)
        x ~ Normal(mean = 1.0, var = 1.0)
        g ~ Normal(mean = 1.0, var = 1.0)
        y := combine(x, double(g))
        z ~ Normal(mean = y, var = 0.1)
    end
    text(view) = repr(MIME"text/plain"(), view)
    algorithms(view) = Dict(GraphPPL.title(node) => GraphPPL.note_lines(node) for node in view.nodes if !isempty(node.notes))
    data = (z = 1.0,)

    @test isempty(algorithms(visualize_model(nonlinear() | data)))

    algorithm = @algorithm begin
        combine() -> DeltaApproximation(method = Unscented())
        double() -> DeltaApproximation(method = Linearization(), inverse = sqrt)
    end
    view = visualize_model(nonlinear() | data; algorithm)
    @test algorithms(view) == Dict("combine" => ["Unscented()"], "double" => ["Linearization(), inverse = sqrt"])
    @test occursin("combine: algorithm: Unscented()", text(view))
    @test occursin("algorithm: DeltaApproximation(", repr(MIME"image/svg+xml"(), view)) # the tooltip
    @test text(visualize_model(nonlinear(); algorithm, data...)) == text(view)

    # The method alone is the same algorithm, and `infer` gives the same picture
    short = @algorithm begin
        combine() -> Unscented()
        double() -> DeltaApproximation(method = Linearization(), inverse = sqrt)
    end
    @test text(visualize_model(nonlinear() | data; algorithm = short)) == text(view)
    @test text(infer(model = nonlinear(), data = data, algorithm = algorithm).model.structure) == text(view)

    # Inverses, and parameters that are not the default
    other = @algorithm begin
        combine() -> DeltaApproximation(method = Linearization(), inverse = (atanh, x -> x))
        double() -> Unscented(alpha = 0.5)
    end
    found = algorithms(visualize_model(nonlinear() | data; algorithm = other))
    @test found["combine"] == ["Linearization(), with inverses"]
    @test startswith(only(found["double"]), "Unscented(0.5")
end

@testitem "visualize_model compares an algorithm with the default of the node" begin
    import RxInfer: GraphPPL
    @model function hgf(y, given)
        z ~ Normal(mean = 0.0, var = 1.0)
        κ ~ Normal(mean = 1.0, var = 1.0)
        ω ~ Normal(mean = 0.0, var = 1.0)
        x[1] ~ Normal(mean = 0.0, var = 1.0)
        for t in 2:length(y)
            x[t] ~ GCV(x[t - 1], z, κ, ω) where { algorithm = given(t) }
            y[t] ~ Normal(mean = x[t], var = 1.0)
        end
    end
    notes(given; kwargs...) = [line for node in visualize_model(hgf(given = given) | (y = rand(6),); kwargs...).nodes for line in GraphPPL.note_lines(node)]
    points(n) = GCVApproximation(GaussHermiteCubature(n))
    default = RxInfer.MessagePassingRulesBase.default_algorithm(GCV)

    @test isempty(notes(t -> default))
    @test isempty(notes(t -> deepcopy(default)))
    @test notes(t -> points(9)) == ["GCVApproximation(GaussHermiteCubature(9))"]
    # Not the same in each step
    @test notes(t -> t == 3 ? points(9) : default) == ["GCVApproximation(GaussHermiteCubature(9)) (1 of 5)"]
    @test length(notes(t -> points(isodd(t) ? 9 : 11))) == 2
    # The model has precedence over `@algorithm`, as in `infer`
    outside = @algorithm begin
        GCV() -> GCVApproximation(GaussHermiteCubature(5))
    end
    @test notes(t -> points(9); algorithm = outside) == ["GCVApproximation(GaussHermiteCubature(9))"]
end

@testitem "visualize_model shows the form constraints, together with the other specifications" begin
    import RxInfer: GraphPPL
    @model function regression(y, a)
        x ~ Normal(mean = a, var = 1.0)
        w ~ Normal(mean = 0.0, var = 1.0)
        z := tanh(x)
        y ~ Normal(mean = z + w, var = 1.0)
    end
    constraints = @constraints begin
        q(x, w, z) = q(x, z)q(w)
        q(x) :: PointMassFormConstraint()
        μ(x) :: SampleListFormConstraint(1000)
        q(z) :: UnspecifiedFormConstraint()
        q(w) :: SampleListFormConstraint(100) :: PointMassFormConstraint()
    end
    algorithm = @algorithm begin
        tanh() -> Linearization()
    end
    autoupdates = @autoupdates begin
        a = mean(q(x))
    end
    view = visualize_model(regression() | (y = 1.0,); constraints, algorithm, autoupdates)
    notes = Dict(GraphPPL.title(node) => GraphPPL.note_lines(node) for node in view.nodes if !isempty(node.notes))
    @test notes == Dict(
        "x" => ["q(x) :: PointMassFormConstraint()", "μ(x) :: SampleListFormConstraint(1000)"],
        "w" => ["q(w) :: SampleListFormConstraint(100) :: PointMassFormConstraint()"],
        "tanh" => ["Linearization()"],
    )
    @test length(view.links) == 1

    # `infer` keeps the form constraints on the model
    @model function coin(y)
        θ ~ Beta(1.0, 1.0)
        y .~ Bernoulli(θ)
    end
    fixed = @constraints begin
        q(θ) :: FixedMarginalFormConstraint(PointMass(0.5))
    end
    result = infer(model = coin(), data = (y = [1.0, 0.0],), constraints = fixed)
    @test occursin("q(θ) :: FixedMarginalFormConstraint(", repr(MIME"text/plain"(), result.model.structure))
end
