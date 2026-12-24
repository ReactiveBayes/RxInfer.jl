# The picture of a model with its automatic updates. GraphPPL draws the model, and this file adds an arrow for each update.

import GraphPPL: view_node, add_link!, add_mark!, add_note!

"""
    visualize_model(generator | data; constraints = nothing, algorithm = nothing, autoupdates = nothing)
    visualize_model(model::ProbabilisticModel; autoupdates = nothing)
    visualize_model(engine::RxInferenceEngine)

The picture of the structure of a model. It takes the model and the data in the same form as [`infer`](@ref), and it does not run inference:

```julia
visualize_model(coin() | (y = [1.0, 0.0],))
```

After inference, `result.model.structure` is the same picture. Pluto, Jupyter, and Documenter show it as an interactive picture, and the terminal shows a text.

With the keyword `autoupdates`, a green arrow goes from each variable whose posterior or message is read to the argument that it updates, with the expression of the update.

With the keyword `constraints`, the picture also shows which variables of the posterior stay joint, as `infer` with the same constraints uses them:

```julia
visualize_model(random_walk() | (y = data,); constraints = MeanField())
```

A colored area holds the variables that stay joint, and a dashed arrow with a cut goes to a variable that is apart. After inference with constraints, `result.model.structure` shows the same.

A functional form constraint, such as `q(x) :: PointMassFormConstraint()`, is a line on its variable.

With the keyword `algorithm`, from [`@algorithm`](@ref), the picture shows the algorithm of each factor, also if the model gives it with `where { algorithm = … }`. An algorithm that is the default of its node is not shown:

```julia
visualize_model(model | data; algorithm = @algorithm begin
    tanh() -> Linearization()
end)
```

The arguments that `autoupdates` updates need no value: `visualize_model(coin() | (y = 1.0,); autoupdates = autoupdates)`.

Inference with `autoupdates` gives an engine that knows its automatic updates, so `visualize_model(engine)` draws the arrows too. `engine.model.structure` shows only the model.
"""
function visualize_model(model::ProbabilisticModel; autoupdates = nothing)
    graph = getmodel(model)
    view = visualize_model(graph)
    isnothing(autoupdates) || add_autoupdates!(view, graph, autoupdates)
    return view
end
visualize_model(model::Model) = add_algorithms!(GraphPPL.visualize(model), model)

function visualize_model(generator::ConditionedModelGenerator; constraints = nothing, algorithm = nothing, autoupdates = nothing)
    data = getconditioned_on(generator)
    isnothing(autoupdates) || (data = (; pairs(data)..., pairs(autoupdates_data_handlers(autoupdates))...))
    return visualize_model(create_model(with_specifications(getgenerator(generator), constraints, algorithm) | data); autoupdates)
end
visualize_model(generator::ModelGenerator; constraints = nothing, algorithm = nothing, autoupdates = nothing, data...) =
    visualize_model(generator | (; data...); constraints, algorithm, autoupdates)
visualize_model(engine::RxInferenceEngine) = visualize_model(engine.model; engine.autoupdates)

# The picture needs the options `where { algorithm = … }`, and not the inference backend that reads them for `infer`
struct AlgorithmOptionPlugin <: GraphPPL.AbstractPlugin end

GraphPPL.factor_fields(::Type{AlgorithmOptionPlugin}) = @NamedTuple{algorithm::Any}

function GraphPPL.on_factor!(::AlgorithmOptionPlugin, model::Model, label::FactorNodeLabel, options)
    key = GraphPPL.get_key(ReactiveMPExtraAlgorithmKey)
    haskey(options, key) && set_extra!(get_factor_data(model, label), ReactiveMPExtraAlgorithmKey, options[key])
    return nothing
end

function with_specifications(generator::ModelGenerator, constraints, algorithm)
    plugins = GraphPPL.PluginsCollection(GraphPPL.MetaPlugin{Any}(something(algorithm, GraphPPL.EmptyMeta)), AlgorithmOptionPlugin())
    isnothing(constraints) || (plugins = plugins + GraphPPL.VariationalConstraintsPlugin(constraints))
    return GraphPPL.with_plugins(generator, plugins)
end

# The algorithm of each factor, as `infer` uses it, if it is not the default of the node
function add_algorithms!(view, model::Model)
    texts = IdDict{Any, Any}() # the same algorithm is often on many factors
    for label in get_factors(model)
        isnothing(view_node(view, label)) && continue
        algorithm = node_algorithm(model, label)
        isnothing(algorithm) && continue
        fform = GraphPPL.get_functional_form(get_factor_data(model, label))
        text, detail = get!(texts, (fform, algorithm)) do
            is_default_algorithm(fform, algorithm) ? (nothing, "") : (GraphPPL.note_text(algorithm), GraphPPL.note_detail(algorithm))
        end
        isnothing(text) || add_note!(view, label, text; name = "algorithm", detail)
    end
    return view
end

# A deterministic function that no package declares as a node has no default
is_default_algorithm(fform, algorithm) = isdeclarednode(fform) && same_value(algorithm, MessagePassingRulesBase.default_algorithm(fform))

# `==` of two structures compares the identity of their arrays
function same_value(a, b)
    (a === b || isequal(a, b)) && return true
    (typeof(a) === typeof(b) && isstructtype(typeof(a)) && !(a isa AbstractArray) && fieldcount(typeof(a)) > 0) || return false
    return all(i -> isdefined(a, i) && isdefined(b, i) && same_value(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

# The texts of the algorithms and the form constraints that need more than their name
GraphPPL.note_text(::ReactiveMP.UnspecifiedFormConstraint) = nothing # the default
GraphPPL.note_text(form::ReactiveMP.CompositeFormConstraint) = GraphPPL.note_text(form.constraints)
GraphPPL.note_text(::SampleListFormConstraint{N}) where {N} = string("SampleListFormConstraint(", N, ")")
GraphPPL.note_text(method::Unscented) = same_value(method, Unscented()) ? "Unscented()" : GraphPPL.note_detail(method)
function GraphPPL.note_text(algorithm::DeltaApproximation)
    method = isnothing(algorithm.method) ? "DeltaApproximation()" : GraphPPL.note_text(algorithm.method)
    return isnothing(algorithm.inverse) ? method : string(method, ", ", inverse_text(algorithm.inverse))
end
inverse_text(f) = startswith(string(f), "#") ? "with inverse" : string("inverse = ", f)
inverse_text(::Tuple) = "with inverses"

# `result.model.structure`
Base.getproperty(model::ProbabilisticModel, name::Symbol) = name === :structure ? visualize_model(model) : getfield(model, name)
Base.propertynames(::ProbabilisticModel) = (:model, :metadata, :structure)

function add_autoupdates!(view, graph, autoupdates::AutoUpdateSpecification)
    for update in getspecifications(autoupdates)
        text = update_text(getmapping(update))
        for from in update_sources(getmapping(update)), to in update_targets(getvarlabels(update))
            for a in view_nodes(view, graph, from), b in view_nodes(view, graph, to)
                add_link!(view, a, b, text)
            end
        end
    end
    return view
end

# The names (and the indices) of the arguments that an update sets
update_targets(targets::Tuple) = collect(Iterators.flatten(map(update_targets, targets)))
update_targets(target::AutoUpdateVariableLabel) = [(getlabel(target), getindex(target))]
# An engine has the variables in place of the labels
update_targets(target::ReactiveMP.AbstractVariable) = [(GraphPPL.get_name(target.label), something(GraphPPL.get_index(target.label), ()))]
update_targets(targets::AbstractArray) = collect(Iterators.flatten(map(update_targets, vec(collect(targets)))))

# The variables that an update reads, also in nested calls
update_sources(mapping::AutoUpdateMapping) = unique(collect(Iterators.flatten(map(update_sources, getarguments(mapping)))))
update_sources(argument::Union{AutoUpdateFetchMarginalArgument, AutoUpdateFetchMessageArgument}) = [(getlabel(argument), getindex(argument))]
update_sources(argument::FetchRecentArgument) = [(getlabel(argument), ())]
update_sources(_) = Tuple{Symbol, Tuple}[]

update_text(mapping::AutoUpdateMapping) = update_text(getmappingfn(mapping), join(map(update_text, getarguments(mapping)), ", "))
update_text(f::Base.Broadcast.BroadcastFunction, arguments) = string(f.f, ".(", arguments, ")")
update_text(f, arguments) = string(startswith(string(f), "#") ? "f" : f, "(", arguments, ")")
update_text(argument::FetchRecentArgument) = string("q(", getlabel(argument), ")")
update_text(argument) = string(argument)

# The nodes of the picture that show the variable. A collection can have more than one, for example `x[1]` and `x[t]`.
function view_nodes(view, graph, (name, index))
    context = GraphPPL.get_context(graph)
    GraphPPL.has_variable(context, name) || error(lazy"The model has no variable named `$(name)`, which `autoupdates` uses")
    variable = GraphPPL.get_variable(context, name)
    labels = variable isa VariableNodeLabel ? [variable] : isempty(index) ? vec(collect(variable)) : [variable[index...]]
    return unique(i for i in (view_node(view, label) for label in labels) if !isnothing(i))
end
