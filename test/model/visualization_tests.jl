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
            x[t] ~ GCV(x[t - 1], z, κ, ω) where {algorithm = given(t)}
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
        q(x)::PointMassFormConstraint()
        μ(x)::SampleListFormConstraint(1000)
        q(z)::UnspecifiedFormConstraint()
        q(w)::SampleListFormConstraint(100)::PointMassFormConstraint()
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
        q(θ)::FixedMarginalFormConstraint(PointMass(0.5))
    end
    result = infer(model = coin(), data = (y = [1.0, 0.0],), constraints = fixed)
    @test occursin("q(θ) :: FixedMarginalFormConstraint(", repr(MIME"text/plain"(), result.model.structure))
end
