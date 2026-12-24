# The picture of a model with its automatic updates. GraphPPL draws the model, and this file adds an arrow for each update.

import GraphPPL: view_node, add_link!, add_mark!

"""
    visualize_model(generator | data; constraints = nothing, autoupdates = nothing)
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

The arguments that `autoupdates` updates need no value: `visualize_model(coin() | (y = 1.0,); autoupdates = autoupdates)`.

Inference with `autoupdates` gives an engine that knows its automatic updates, so `visualize_model(engine)` draws the arrows too. `engine.model.structure` shows only the model.
"""
function visualize_model(model::ProbabilisticModel; autoupdates = nothing)
    graph = getmodel(model)
    view = visualize_model(graph)
    isnothing(autoupdates) || add_autoupdates!(view, graph, autoupdates)
    return view
end
visualize_model(model::Model) = GraphPPL.visualize(model)

function visualize_model(generator::ConditionedModelGenerator; constraints = nothing, autoupdates = nothing)
    conditioned = with_constraints(generator, constraints)
    if !isnothing(autoupdates)
        conditioned = getgenerator(conditioned) | (; pairs(getconditioned_on(conditioned))..., pairs(autoupdates_data_handlers(autoupdates))...)
    end
    return visualize_model(create_model(conditioned); autoupdates)
end
function visualize_model(generator::ModelGenerator; constraints = nothing, autoupdates = nothing, data...)
    isnothing(autoupdates) && return GraphPPL.visualize(generator; constraints, data...)
    return visualize_model(generator | (; data...); constraints, autoupdates)
end
visualize_model(engine::RxInferenceEngine) = visualize_model(engine.model; engine.autoupdates)

with_constraints(generator::ConditionedModelGenerator, constraints) = with_constraints(getgenerator(generator), constraints) | getconditioned_on(generator)
with_constraints(generator::ModelGenerator, ::Nothing) = generator
with_constraints(generator::ModelGenerator, constraints) =
    GraphPPL.with_plugins(generator, GraphPPL.PluginsCollection(GraphPPL.VariationalConstraintsPlugin(constraints)))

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
