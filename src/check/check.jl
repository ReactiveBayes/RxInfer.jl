# `check(model)`: the known problems of a model, before inference.

"""
    ModelIssue

One problem that [`check`](@ref) found. Fields:

- `kind`: `:conjugacy`, `:factorization`, or `:initialization`;
- `severity`: `:error` if inference cannot give a result, `:warning` if it probably fails;
- `message`: the problem, in one sentence;
- `advice`: what to try;
- `statement`: the `GraphPPL.StatementInfo` of the statement, or `nothing`;
- `labels`: the nodes of the model, for the picture.
"""
struct ModelIssue
    kind::Symbol
    severity::Symbol
    message::String
    advice::Vector{String}
    statement::Union{Nothing, GraphPPL.StatementInfo}
    labels::Vector{Any}
end

"""
    ModelCheck

The result of [`check`](@ref). The field `issues` is a vector of [`RxInfer.ModelIssue`](@ref), and `isempty(check(...))` tells whether there is none.
It shows itself as a picture of the model with the issues marked, and as text in the terminal.
"""
struct ModelCheck
    model::GraphPPL.Model
    issues::Vector{ModelIssue}
end

Base.isempty(result::ModelCheck) = isempty(result.issues)
Base.length(result::ModelCheck) = length(result.issues)
Base.iterate(result::ModelCheck, state...) = iterate(result.issues, state...)
Base.eltype(::Type{ModelCheck}) = ModelIssue

"""
    check(; model, data, constraints, initialization, ...)
    check(model::ProbabilisticModel)

Looks for known problems of a model, and does not run inference. The method with keyword arguments takes the arguments of
[`infer`](@ref): replace `infer` with `check`. The other method takes a model, for example `result.model`.

It finds three problems, in the order in which they stop inference:

1. a prior that is not conjugate to the statement that uses it;
2. random variables of a statement that stay joint and need a factorization in `constraints`;
3. variables that wait for each other and need an `initialization`, see [`check_loops`](@ref).

An empty result does not guarantee that inference works. For example, the check does not test that a rule exists for each message.

```jldoctest
julia> using RxInfer

julia> @model function coin(y)
           p ~ Beta(1.0, 1.0)
           y ~ Bernoulli(p)
       end

julia> check(model = coin(), data = (y = 1.0,))
No known problems.
```
"""
check(; kwargs...) = check(model_to_check(; kwargs...))
check(model::ProbabilisticModel) = check(getmodel(model))

# The checks read what the plugins of `infer` add to a model
function assert_inference_model(model::Model)
    isnothing(inference_options(model)) || return nothing
    throw(
        ArgumentError(
            "the model has no constraints and no inference backend. Use the arguments of `infer`, for example `check(model = …, data = …)`, or the model of a result, `check(result.model)`.",
        )
    )
end

function check(model::Model)
    assert_inference_model(model)
    issues = ModelIssue[]
    for pair in nonconjugate_pairs(model)
        entry = pair.entry
        likelihood = prior_name(entry.likelihood)
        message = string("`", pair.variable, "` has a `", prior_name(pair.prior), "` prior and is ", entry.role, " of `", likelihood, "`, which is not a conjugate pair.")
        advice = isempty(entry.priors) ? String[] : [string("change the prior: ", pair.variable, " ~ ", entry.example)]
        (is_swap(pair) || isempty(entry.priors)) && push!(advice, string("or change the parameter: ", first(entry.alternative)))
        push!(issues, ModelIssue(:conjugacy, :warning, message, advice, pair.likelihood_statement, pair.factors))
    end
    clusters = joint_clusters(model)
    for cluster in clusters
        message = string(joint_names(cluster), " are unknown together, and their joint posterior has no closed form.")
        push!(issues, ModelIssue(:factorization, :warning, message, [FACTORIZATION_ADVICE], cluster.statement, [cluster.factor]))
    end
    # A factorization changes the loops, so they are useful only when the clusters are correct
    if isempty(clusters)
        for loop in check_loops(model).loops
            needs_initialization(loop) || continue
            message = string("`", join(loop.variables, "`, `"), "` wait for each other, and nothing gives the first value.")
            push!(issues, ModelIssue(:initialization, :error, message, initialization_code(loop), isempty(loop.statements) ? nothing : first(loop.statements), loop.labels))
        end
    end
    return ModelCheck(model, issues)
end

function Base.show(io::IO, ::MIME"text/plain", result::ModelCheck)
    isempty(result) && return print(io, "No known problems.")
    n = length(result)
    print(io, n == 1 ? "1 problem" : "$n problems")
    for (i, issue) in enumerate(result.issues)
        print(io, "\n\n  ", i, ". ", issue.message)
        isnothing(issue.statement) || print(io, "\n       ", statement_text(issue.statement), "   ", location_text(issue.statement))
        isempty(issue.advice) || print(io, "\n     What to try:")
        foreach(advice -> print(io, "\n       ", advice), issue.advice)
    end
    any(issue -> issue.kind === :initialization, result.issues) && print(io, "\n\n  `check_loops` shows the loops with more detail.")
    return nothing
end

Base.show(io::IO, result::ModelCheck) = print(io, "ModelCheck(", length(result), " issues)")
Base.show(io::IO, result::ModelLoops) = print(io, "ModelLoops(", length(result.loops), " loops)")

function visualize(result::ModelCheck)
    view = visualize(result.model)
    for (i, issue) in enumerate(result.issues), label in issue.labels
        add_mark!(view, label, string(i, ". ", issue.message); severity = issue.severity)
    end
    return view
end

# The picture with the text under it
function Base.show(io::IO, mime::MIME"text/html", result::Union{ModelCheck, ModelLoops})
    text = repr(MIME"text/plain"(), result)
    escaped = replace(text, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")
    GraphPPL.display_enabled() && show(io, mime, visualize(result))
    return print(io, "<pre>", escaped, "</pre>")
end

# The arguments of `infer` that do not change the model
const ARGUMENTS_WITHOUT_EFFECT_ON_CHECK = (
    :iterations, :free_energy, :free_energy_diagnostics, :returnvars, :historyvars, :keephistory, :showprogress, :callbacks,
    :annotations, :logscales, :postprocess, :warn, :catch_exception, :disable_inference_error_hint, :autostart, :events, :uselock, :report,
    :session, :benchmark, :trace,
)

# The model as `infer` makes it, with all plugins, but without inference
function model_to_check(;
        model, data = nothing, datastream = nothing, predictvars = nothing, constraints = nothing, initialization = nothing, meta = nothing, algorithm = nothing, options = nothing,
        fallback = nothing, autoupdates = nothing, allow_node_contraction = false, unknown...,
    )
    for name in keys(unknown)
        name in ARGUMENTS_WITHOUT_EFFECT_ON_CHECK || throw(ArgumentError("`check` and `check_loops` do not know the argument `$name`"))
    end
    options = apply_fallback(setwarn(convert(ReactiveMPInferenceOptions, options), false), fallback)
    plugins = GraphPPL.PluginsCollection(
        GraphPPL.VariationalConstraintsPlugin(constraints),
        GraphPPL.MetaPlugin(something(algorithm, Some(meta))),
        GraphPPL.NodeStatementPlugin(),
        InitializationPlugin(fallback_initialization(initialization, fallback)),
        ReactiveMPInferencePlugin(options),
    )
    strategy = ReactiveMPGraphPPLBackend(Static.static(allow_node_contraction), false)
    generator = GraphPPL.with_strategy(GraphPPL.with_plugins(model, plugins), strategy)
    if isnothing(autoupdates)
        # As in `infer`, a prediction is data without a value
        predictions = predictvars isa Union{Nothing, KeepEach, KeepLast} ? () : Tuple(keys(predictvars))
        values = (; (name => missing for name in predictions)..., pairs(something(data, (;)))...)
    else
        # The model of a stream gets its data later, one element at a time
        names = isnothing(datastream) ? Tuple(keys(something(data, (;)))) : fieldnames(eltype(datastream))
        values = (; pairs(create_deferred_data_handlers(names))..., pairs(autoupdates_data_handlers(autoupdates))...)
    end
    return create_model(generator | values)
end
