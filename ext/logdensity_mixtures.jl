# GraphPPL materializes nested distribution calls as anonymous stochastic
# nodes. A MixtureModel consumes these calls as component constructors, not
# as sampled values. Recognize this role before allocating scalar latents.
struct DistributionConstructor{D} end
@inline (::DistributionConstructor{D})(args) where {D} = D(args...)

struct MixtureFactor{C, W}
    constructors::C
    weights::W
end

@inline function (factor::MixtureFactor)(out, arguments, weights)
    components = map((constructor, args) -> constructor(args), factor.constructors, arguments)
    probabilities = isnothing(factor.weights) ? weights : factor.weights
    return logpdf(MixtureModel(collect(components), collect(probabilities)), out)
end

visit_labels(f, label::GraphPPL.NodeLabel) = f(label)
visit_labels(f, labels::Tuple) = foreach(label -> visit_labels(f, label), labels)

function prepare_mixtures(model)
    has_mixture = false
    GraphPPL.factor_nodes(model) do _, node
        has_mixture |= GraphPPL.fform(GraphPPL.getproperties(node)) === MixtureModel
    end
    if !has_mixture
        return Dict{GraphPPL.NodeLabel, Any}(), Set{GraphPPL.NodeLabel}(), Set{GraphPPL.NodeLabel}()
    end
    declarations = Dict{GraphPPL.NodeLabel, Vector{Any}}()
    uses = Dict{GraphPPL.NodeLabel, Int}()
    component_uses = Dict{GraphPPL.NodeLabel, Int}()
    weight_uses = Dict{GraphPPL.NodeLabel, Int}()
    mixture_nodes = Any[]
    GraphPPL.factor_nodes(model) do label, node
        properties = GraphPPL.getproperties(node)
        f = GraphPPL.fform(properties)
        names, inputs = interfaces(properties)
        out = first(inputs)
        if out isa GraphPPL.NodeLabel
            push!(get!(Vector{Any}, declarations, out), (f, Tuple(inputs[2:end])))
        end
        visit_labels(Tuple(inputs[2:end])) do input
            uses[input] = get(uses, input, 0) + 1
        end
        if f === MixtureModel
            Tuple(names) == (:out, :components, :prior) ||
                throw(ArgumentError("MixtureModel requires component and probability vectors"))
            components, weights = inputs[2], inputs[3]
            components isa Tuple && !isempty(components) ||
                throw(ArgumentError("MixtureModel requires a nonempty vector of nested component constructors"))
            if weights isa GraphPPL.NodeLabel
                weight_uses[weights] = get(weight_uses, weights, 0) + 1
            end
            for component in components
                component_uses[component] = get(component_uses, component, 0) + 1
            end
            push!(mixture_nodes, (label, components, weights))
        end
    end

    component_nodes = Set(keys(component_uses))
    constructors = Dict{GraphPPL.NodeLabel, Any}()
    component_arguments = Dict{GraphPPL.NodeLabel, Any}()
    discrete_components = Dict{GraphPPL.NodeLabel, Bool}()
    for component in component_nodes
        properties = GraphPPL.getproperties(model[component])
        GraphPPL.is_anonymous(properties) && GraphPPL.is_random(properties) ||
            throw(ArgumentError("mixture components must be nested distribution constructors, not sampled variables"))
        get(uses, component, 0) == component_uses[component] ||
            throw(ArgumentError("a mixture component constructor cannot also be used as a sampled value"))
        producers = get(declarations, component, Any[])
        length(producers) == 1 || throw(ArgumentError("a mixture component must have exactly one constructor"))
        f, inputs = only(producers)
        f isa Type && f <: UnivariateDistribution ||
            throw(ArgumentError("only univariate mixture component constructors are supported: $f"))
        constructors[component] = DistributionConstructor{f}()
        component_arguments[component] = positional_inputs(inputs)
        discrete_components[component] = f <: DiscreteUnivariateDistribution
    end

    mixtures = Dict{GraphPPL.NodeLabel, Any}()
    captured_constants = Set{GraphPPL.NodeLabel}()
    for (label, components, weights) in mixture_nodes
        discrete = map(component -> discrete_components[component], components)
        allequal(discrete) || throw(ArgumentError("mixture components must have the same value support"))
        fixed_weights = nothing
        if weights isa GraphPPL.NodeLabel
            properties = GraphPPL.getproperties(model[weights])
            value = GraphPPL.value(properties)
            GraphPPL.is_constant(properties) && value isa AbstractVector{<:Real} ||
                throw(ArgumentError("mixture weights must be scalar graph inputs or a constant probability vector"))
            uses[weights] == weight_uses[weights] ||
                throw(ArgumentError("a constant mixture probability vector cannot also be used as a scalar value"))
            fixed_weights = Tuple(deepcopy(value))
            push!(captured_constants, weights)
            weights = ()
        end
        probabilities = isnothing(fixed_weights) ? weights : fixed_weights
        length(probabilities) == length(components) ||
            throw(ArgumentError("MixtureModel requires equally sized component and probability vectors"))
        factor = MixtureFactor(map(component -> constructors[component], components), fixed_weights)
        arguments = map(component -> component_arguments[component], components)
        mixtures[label] = (factor, arguments, weights, first(discrete))
    end
    return mixtures, component_nodes, captured_constants
end
