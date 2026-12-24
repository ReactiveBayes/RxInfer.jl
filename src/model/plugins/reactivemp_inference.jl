import GraphPPL:
    Model,
    VariableNodeLabel,
    FactorNodeLabel,
    VariableNodeData,
    FactorNodeData,
    has_extra,
    get_extra,
    set_extra!,
    get_variables,
    get_factors,
    get_variable_data,
    get_factor_data,
    get_edge_data,
    variable_neighbors,
    factor_neighbors
import GraphPPL: is_data, is_random, is_constant

"""
    ReactiveMPInferenceOptions(; kwargs...)

Creates model inference options object. The list of available options is present below.

### Options

- `limit_stack_depth`: limits the stack depth for computing messages; helps with `StackOverflowError` for some huge models, but reduces the performance of the inference backend. Accepts an integer argument that specifies the maximum recursion depth. Lower is better for stack overflow errors, but worse for performance.
- `warn`: (optional) flag to suppress warnings. Warnings are not displayed if set to `false`. Defaults to `true`.
- `force_marginal_computation`: (optional) flag to force computation of marginals even when not explicitly requested. Defaults to `false`.

### Advanced options

- `stream_postprocessors`: changes the postprocessor of reactive streams, such as `ReactiveMP.DampingPostprocessor(β)`, which damps every node's messages, see ReactiveMP.jl for more info, defaults to `nothing`, unless the `limit_stack_depth` option is set, in which case will be set to `ReactiveMP.ScheduleOnStreamPostprocessor` together with `RxInfer.LimitStackScheduler`.
- `diagnostics`: the engine's audits of the rules the model runs, a `ReactiveMP.EngineDiagnostics` (`check_everything_pure`, `check_everything_inplace`, `checked_buffers`), all off by default; or, shorter, a `NamedTuple` of the audits to switch on, `(check_everything_pure = true,)`, which builds one.
- `context`: services for the rules, a `NamedTuple` merged over the engine's defaults: `rng`, the random number generator the rules draw from, the task's own by default; `matrix_correction`, the correction rules apply to the matrices they build, each rule's own by default; `expectation`, the backend of the BayesBase expectation protocol that rules and rule fallbacks compute expectations with, none by default; and any service a rule declares.
- `rulefallback`: computes the message, joint marginal or average energy where no rule matches, such as `NodeFunctionRuleFallback()`; by default none, and a missing rule is an error that lists the closest candidates. With an `expectation` backend in the `context`, `NodeFunctionRuleFallback()` also gives the average energy of a mean-field node, and therefore a free energy.
- `logscales`: whether messages and marginals carry log scales, the log of the constant a rule's result leaves out (see `ReactiveMP.getlogscale`); `false` by default. The `Mixture` node reads them, and a posterior's log scale is the log evidence of a model inferred exactly by belief propagation.
- `site_policy`: a policy for cavity propagation, which gives every random variable with more than one connection a site per edge: its inbound message projected against the outbound one (see `ReactiveMP.compute_site`); by default none. The schemes `LaplacePropagation()`, `ExpectationPropagation()` and `NaturalGradientPropagation()` of `infer(...; fallback = …)` set it.
- `default_form_constraint`: the form constraint of the messages and the marginal of every random variable that the constraints give none, such as a projection, `ProjectedTo(NormalMeanVariance)`, or a `NamedTuple` that sets the marginals (`q`) and the messages (`μ`) separately, such as `(q = ProjectedTo(NormalMeanVariance),)`; by default none. A variable's own form constraint replaces it, and the check that the form is supported runs after either.

See also: [`infer`](@ref)
"""
struct ReactiveMPInferenceOptions{S, A, R, E, C, B, F, P}
    stream_postprocessors::S
    annotations::A
    warn::Bool
    force_marginal_computation::Bool
    diagnostics::R
    callbacks::E
    context::C
    rulefallback::B
    logscales::Bool
    default_form_constraint::F
    site_policy::P
end

ReactiveMPInferenceOptions(
    stream_postprocessors,
    annotations,
    warn = true,
    force_marginal_computation = false,
    diagnostics = nothing,
    callbacks = nothing,
    context = nothing,
) = ReactiveMPInferenceOptions(
    stream_postprocessors,
    annotations,
    warn,
    force_marginal_computation,
    diagnostics,
    callbacks,
    context,
    nothing,
    false,
    nothing,
    nothing,
)

# The options with one field replaced.
function with_option(options::ReactiveMPInferenceOptions, name::Symbol, value)
    values = map(
        field -> field === name ? value : getfield(options, field),
        fieldnames(ReactiveMPInferenceOptions),
    )
    return ReactiveMPInferenceOptions(values...)
end

setpostprocessor(options::ReactiveMPInferenceOptions, stream_postprocessors) =
    with_option(options, :stream_postprocessors, stream_postprocessors)
setannotations(options::ReactiveMPInferenceOptions, annotations) =
    with_option(options, :annotations, annotations)
setwarn(options::ReactiveMPInferenceOptions, warn) =
    with_option(options, :warn, warn)
setforce_marginal_computation(
    options::ReactiveMPInferenceOptions, force_marginal_computation
) = with_option(
    options, :force_marginal_computation, force_marginal_computation
)
setdiagnostics(options::ReactiveMPInferenceOptions, diagnostics) =
    with_option(options, :diagnostics, diagnostics)
setcallbacks(options::ReactiveMPInferenceOptions, callbacks) =
    with_option(options, :callbacks, callbacks)
setcontext(options::ReactiveMPInferenceOptions, context) =
    with_option(options, :context, context)
setrulefallback(options::ReactiveMPInferenceOptions, rulefallback) =
    with_option(options, :rulefallback, rulefallback)
setlogscales(options::ReactiveMPInferenceOptions, logscales) =
    with_option(options, :logscales, logscales)
setdefault_form_constraint(options::ReactiveMPInferenceOptions, constraint) =
    with_option(options, :default_form_constraint, constraint)
setsite_policy(options::ReactiveMPInferenceOptions, policy) =
    with_option(options, :site_policy, policy)

import Base: convert

# An `options` object always has a value for `warn`, a `NamedTuple` only if the user gave one
has_warn_option(::Nothing) = false
has_warn_option(::ReactiveMPInferenceOptions) = true
has_warn_option(options) = haskey(options, :warn)

function Base.convert(::Type{ReactiveMPInferenceOptions}, options::Nothing)
    return convert(ReactiveMPInferenceOptions, (;))
end

function Base.convert(
        ::Type{ReactiveMPInferenceOptions}, options::NamedTuple{keys}
    ) where {keys}
    available_options = (
        :stream_postprocessors,
        :limit_stack_depth,
        :annotations,
        :warn,
        :diagnostics,
        :force_marginal_computation,
        :callbacks,
        :context,
        :rulefallback,
        :logscales,
        :default_form_constraint,
        :site_policy,
    )

    for key in keys
        key ∈ available_options || error(
            "Unknown model inference options: $(key). Available options are: $(available_options). ",
        )
    end

    warn = haskey(options, :warn) ? options.warn : true
    annotations = haskey(options, :annotations) ? options.annotations : nothing
    diagnostics = if haskey(options, :diagnostics)
        as_diagnostics(options.diagnostics)
    else
        nothing
    end
    context = haskey(options, :context) ? options.context : nothing
    rulefallback =
        haskey(options, :rulefallback) ? options.rulefallback : nothing
    logscales = haskey(options, :logscales) ? options.logscales : false
    default_form_constraint = haskey(options, :default_form_constraint) ? options.default_form_constraint : nothing
    site_policy = haskey(options, :site_policy) ? options.site_policy : nothing
    force_marginal_computation = if haskey(options, :force_marginal_computation)
        options.force_marginal_computation
    else
        false
    end
    callbacks = haskey(options, :callbacks) ? options.callbacks : nothing

    if warn &&
            haskey(options, :stream_postprocessors) &&
            haskey(options, :limit_stack_depth)
        @warn "Inference options have `stream_postprocessors` and `limit_stack_depth` options specified together. Ignoring `limit_stack_depth`. Use `warn = false` option in `ModelInferenceOptions` to suppress this warning."
    end

    stream_postprocessors = if haskey(options, :stream_postprocessors)
        options[:stream_postprocessors]
    elseif haskey(options, :limit_stack_depth)
        ReactiveMP.ScheduleOnStreamPostprocessor(
            LimitStackScheduler(options[:limit_stack_depth]...)
        )
    else
        nothing
    end

    return ReactiveMPInferenceOptions(
        stream_postprocessors,
        annotations,
        warn,
        force_marginal_computation,
        diagnostics,
        callbacks,
        context,
        rulefallback,
        logscales,
        default_form_constraint,
        site_policy,
    )
end

# A `NamedTuple` of the audits to switch on, `(check_everything_pure = true,)`, stands for the
# `ReactiveMP.EngineDiagnostics` it builds; anything else is passed on as it is.
as_diagnostics(diagnostics) = diagnostics
function as_diagnostics(diagnostics::NamedTuple)
    available = fieldnames(ReactiveMP.EngineDiagnostics)
    for key in keys(diagnostics)
        key ∈ available || error(
            "Unknown diagnostics option: $(key). Available options are: $(available).",
        )
    end
    return ReactiveMP.EngineDiagnostics(; diagnostics...)
end

import ReactiveMP: getannotations, getcallbacks, getpostprocessor

ReactiveMP.getannotations(options::ReactiveMPInferenceOptions) =
    ReactiveMP.getannotations(options, options.annotations)
ReactiveMP.getannotations(
    options::ReactiveMPInferenceOptions,
    annotations::ReactiveMP.AbstractAnnotations,
) = (annotations,) # ReactiveMP expects annotations to be of type tuple
ReactiveMP.getannotations(
    options::ReactiveMPInferenceOptions, annotations::Nothing
) = annotations                     # Do nothing if annotations is `nothing`
ReactiveMP.getannotations(
    options::ReactiveMPInferenceOptions, annotations::Tuple
) = annotations                       # Do nothing if annotations is a `Tuple`
getdiagnostics(options::ReactiveMPInferenceOptions) =
    something(options.diagnostics, ReactiveMP.EngineDiagnostics())
getcontext(options::ReactiveMPInferenceOptions) = options.context
getrulefallback(options::ReactiveMPInferenceOptions) = options.rulefallback
getlogscales(options::ReactiveMPInferenceOptions) = options.logscales
getdefault_form_constraint(options::ReactiveMPInferenceOptions) = options.default_form_constraint
getsite_policy(options::ReactiveMPInferenceOptions) = options.site_policy

# The default form constraints of a random variable's messages and marginal, `(μ, q)`, from the
# option `default_form_constraint`: one for both, or a `NamedTuple` of either or both.
default_form_constraints(::Nothing) = (ReactiveMP.UnspecifiedFormConstraint(), ReactiveMP.UnspecifiedFormConstraint())
default_form_constraints(constraint) = (constraint, constraint)
function default_form_constraints(constraints::NamedTuple)
    for key in keys(constraints)
        key ∈ (:μ, :q) || error("Unknown key of the `default_form_constraint` option: $(key). Available keys are `μ`, for the messages, and `q`, for the marginal.")
    end
    unspecified = ReactiveMP.UnspecifiedFormConstraint()
    return (get(constraints, :μ, unspecified), get(constraints, :q, unspecified))
end
ReactiveMP.getcallbacks(options::ReactiveMPInferenceOptions) = options.callbacks
ReactiveMP.getpostprocessor(options::ReactiveMPInferenceOptions) =
    options.stream_postprocessors

# Get the force_marginal_computation setting
getforce_marginal_computation(options::ReactiveMPInferenceOptions) =
    options.force_marginal_computation

struct ReactiveMPInferencePlugin{Options <: ReactiveMPInferenceOptions}
    options::Options
end

getoptions(plugin::ReactiveMPInferencePlugin) = plugin.options

# The options of the inference backend of a model, or `nothing` for a model without it
inference_options(model::GraphPPL.Model) = inference_options(GraphPPL.get_plugins(model))
function inference_options(plugins::GraphPPL.PluginsCollection)
    at = findfirst(plugin -> plugin isa ReactiveMPInferencePlugin, collect(plugins))
    return isnothing(at) ? nothing : getoptions(collect(plugins)[at])
end

const ReactiveMPExtraFactorNodeKey = GraphPPL.NodeDataExtraKey{
    :rmp_factornode, ReactiveMP.AbstractFactorNode,
}()
const ReactiveMPExtraVariableKey = GraphPPL.NodeDataExtraKey{
    :rmp_variable, ReactiveMP.AbstractVariable,
}()
const ReactiveMPExtraAlgorithmKey = GraphPPL.NodeDataExtraKey{:algorithm, Any}()
# The constants a factor node holds that GraphPPL does not know of, such as the distribution
# of a prior `x ~ d`: the free energy cancels their point entropies as it does GraphPPL's.
const ReactiveMPExtraHiddenConstantsKey = GraphPPL.NodeDataExtraKey{
    :hidden_constants, Int,
}()
const ReactiveMPExtraStreamPostprocessorsKey = GraphPPL.NodeDataExtraKey{
    :stream_postprocessors, Any,
}()
# `where { initial_messages = (in = …,) }`: messages on this node's own edges, before inference.
const ReactiveMPExtraInitialMessagesKey = GraphPPL.NodeDataExtraKey{
    :initial_messages, Any,
}()

GraphPPL.variable_fields(::Type{<:ReactiveMPInferencePlugin}) = @NamedTuple{
    rmp_variable::ReactiveMP.AbstractVariable,
}
GraphPPL.factor_fields(::Type{<:ReactiveMPInferencePlugin}) = @NamedTuple{
    rmp_factornode::ReactiveMP.AbstractFactorNode,
    algorithm::Any,
    hidden_constants::Int,
    stream_postprocessors::Any,
    initial_messages::Any,
}

function GraphPPL.on_factor!(
        ::ReactiveMPInferencePlugin, model::Model, label::FactorNodeLabel, options
    )
    nodedata = get_factor_data(model, label)
    haskey(options, :dependencies) && error(
        "`where { dependencies = … }` is gone in ReactiveMP v7: a node declares what its rules read (`@define_factor_node`'s `dependencies`, or `@define_dependencies` for an algorithm). An initial message on this node's own edge, as `RequireMessageFunctionalDependencies(in = d)` gave, is `where { initial_messages = (in = d,) }`; one for every edge of a variable is set with `@initialization`. See the ReactiveMP v6 → v7 migration guide.",
    )
    # The deprecated alias of `where { algorithm = … }`: it can be removed safely in a later
    # release, `algorithm` superseding it, with `infer(; meta = …)`'s.
    if haskey(options, :meta)
        Base.depwarn(
            "`where { meta = … }` is deprecated: a node's meta is its algorithm in ReactiveMP v7, so write `where { algorithm = … }`.",
            :meta;
            force = true,
        )
    end
    if haskey(options, GraphPPL.get_key(ReactiveMPExtraAlgorithmKey))
        set_extra!(
            nodedata,
            ReactiveMPExtraAlgorithmKey,
            options[GraphPPL.get_key(ReactiveMPExtraAlgorithmKey)],
        )
    end
    if haskey(options, GraphPPL.get_key(ReactiveMPExtraStreamPostprocessorsKey))
        set_extra!(
            nodedata,
            ReactiveMPExtraStreamPostprocessorsKey,
            options[GraphPPL.get_key(ReactiveMPExtraStreamPostprocessorsKey)],
        )
    end
    if haskey(options, GraphPPL.get_key(ReactiveMPExtraInitialMessagesKey))
        set_extra!(
            nodedata,
            ReactiveMPExtraInitialMessagesKey,
            options[GraphPPL.get_key(ReactiveMPExtraInitialMessagesKey)],
        )
    end
    return nothing
end

# The plugins of `infer`. The type of a model holds the types of its plugins, and nearly all of the code that
# creates, reads and shows a model is compiled for that type. Thus the types of the plugins leave out the
# types of the constraints, the initialization and the options: all inferences share the compiled
# code, which the precompile workload caches, and only the `on_model!` hooks compile for these types.
inference_plugins(constraints, meta, initialization, options::ReactiveMPInferenceOptions) = GraphPPL.PluginsCollection(
    GraphPPL.VariationalConstraintsPlugin{Any}(something(constraints, GraphPPL.NoConstraints())),
    GraphPPL.MetaPlugin{Any}(something(meta, GraphPPL.EmptyMeta)),
    GraphPPL.NodeStatementPlugin(),
    InitializationPlugin{Any}(something(initialization, NoInit())),
    ReactiveMPInferencePlugin{ReactiveMPInferenceOptions}(options),
)

GraphPPL.on_model!(plugin::ReactiveMPInferencePlugin{ReactiveMPInferenceOptions}, model::Model) =
    GraphPPL.on_model!(ReactiveMPInferencePlugin(getoptions(plugin)), model)

function GraphPPL.on_model!(plugin::ReactiveMPInferencePlugin, model::Model)
    # The variable nodes must be instantiated before the factor nodes
    for label in get_variables(model)
        variable = get_variable_data(model, label)

        # Additional check for the model, since `ReactiveMP` does not allow half-edges
        if is_random(variable)
            degree = length(factor_neighbors(model, label))
            degree !== 0 ||
                error(lazy"Unused random variable has been found $(variable_display(variable)).")
            degree !== 1 || error(
                lazy"Half-edge has been found: $(variable_display(variable)). To terminate half-edges 'Uninformative' node can be used.",
            )
        end

        set_rmp_variable!(variable)
    end

    # The nodes must be postprocessed after all variables have been instantiated
    for label in get_factors(model)
        set_rmp_factornode!(model, label, get_factor_data(model, label))
    end

    # The variable nodes must be activated before the factor nodes
    for label in get_variables(model)
        variable = get_variable_data(model, label)
        activate_rmp_variable!(plugin, model, variable)
        if has_extra(variable, InitMarExtraKey)
            ReactiveMP.set_initial_marginal!(
                get_extra(variable, ReactiveMPExtraVariableKey),
                get_extra(variable, InitMarExtraKey),
            )
        end
        if has_extra(variable, InitMsgExtraKey)
            ReactiveMP.set_initial_message!(
                get_extra(variable, ReactiveMPExtraVariableKey),
                get_extra(variable, InitMsgExtraKey),
            )
        end
    end

    # The factor nodes must be activated after the variable nodes
    for label in get_factors(model)
        activate_rmp_factornode!(plugin, model, label, get_factor_data(model, label))
    end
    return nothing
end

# A variable as an error message shows it: `x`, `x[1]`, `x[1, 2]`
function variable_display(data::VariableNodeData)
    index = GraphPPL.get_index(data)
    isnothing(index) && return string(GraphPPL.get_name(data))
    return string(GraphPPL.get_name(data), "[", join(index, ", "), "]")
end

function set_rmp_variable!(nodedata::VariableNodeData)
    variable = if is_random(nodedata)
        randomvar(; label = nodedata)
    elseif is_data(nodedata)
        datavar(; label = nodedata)
    elseif is_constant(nodedata)
        constvar(GraphPPL.get_value(nodedata); label = nodedata)
    else
        error(
            "Unknown `kind` of the variable node `$(nodedata)`. Expected `random`, `constant` or `data`.",
        )
    end
    return set_extra!(nodedata, ReactiveMPExtraVariableKey, variable)
end

function activate_rmp_variable!(
        plugin::ReactiveMPInferencePlugin,
        model::Model,
        nodedata::VariableNodeData,
    )
    if is_random(nodedata)
        # The form constraints have the type `Any` in the node data, so the function that uses them takes them as arguments.
        # The option `default_form_constraint` stands in for a variable that has none of its own.
        default_messages_form_constraint, default_marginal_form_constraint =
            default_form_constraints(getdefault_form_constraint(getoptions(plugin)))
        return activate_random_variable!(
            plugin,
            nodedata,
            ReactiveMP.preprocess_form_constraints(
                plugin,
                model,
                get_extra(
                    nodedata,
                    GraphPPL.VariationalConstraintsMessagesFormConstraintKey,
                    default_messages_form_constraint,
                ),
            ),
            ReactiveMP.preprocess_form_constraints(
                plugin,
                model,
                get_extra(
                    nodedata,
                    GraphPPL.VariationalConstraintsMarginalFormConstraintKey,
                    default_marginal_form_constraint,
                ),
            ),
        )
    elseif is_data(nodedata)
        # The datavar can be linked to another variable via a `transform` function, which should be stored in the `value`
        # field of the node data. In this case the `datavar` gets its values from the linked variable and does not create an explicit factor node
        transform = nothing
        args = nothing
        value = GraphPPL.get_value(nodedata)
        if !isnothing(value)
            _transform, _args = value
            transform = _transform
            args = map(
                arg -> if GraphPPL.is_node_label(arg)
                    getvariable(getvarref(model, arg))
                else
                    arg
                end, _args
            )
        end
        options = ReactiveMP.DataVariableActivationOptions(
            true, !isnothing(value), transform, args
        )
        return ReactiveMP.activate!(
            get_extra(nodedata, ReactiveMPExtraVariableKey)::DataVariable,
            options,
        )
    elseif is_constant(nodedata)
        # The constant does not require extra activation
        return nothing
    else
        error(
            "Unknown `kind` of the variable node `$(nodedata)`. Expected `random`, `constant` or `data`.",
        )
    end
end

# Activates the random variable of `nodedata` with its preprocessed form constraints. A function of the two,
# so that the activation options are built where the types of the constraints are known.
function activate_random_variable!(
        plugin::ReactiveMPInferencePlugin,
        nodedata::VariableNodeData,
        messages_form,
        marginal_form,
    )
    # Fetch "fold-strategy" for messages and marginals. The fold-strategy usually defines the order of messages multiplication (left-to-right)
    # But can use some custom logic for product, e.g. parallel products
    messages_fold_strategy = get_extra(
        nodedata,
        :messages_fold_strategy,
        ReactiveMP.MessagesProductFromLeftToRight(),
    )
    marginal_fold_strategy = get_extra(
        nodedata,
        :marginal_fold_strategy,
        ReactiveMP.MessagesProductFromLeftToRight(),
    )
    # Fetch "form-constraint" for messages and marginals. The form-constraint usually defines the form of the resulting distribution
    # By default it is `UnspecifiedFormConstraint` which means that the form of the resulting distribution is not specified in advance
    # and follows from the computation, but users may override it with other form constraints, e.g. `PointMassFormConstraint`, which
    # constrains the resulting distribution to be of a point mass form.
    messages_form_constraint = messages_form + EnsureSupportedFunctionalForm(
        :μ,
        GraphPPL.get_name(nodedata),
        GraphPPL.get_index(nodedata),
        leaves_products(messages_form),
    )
    marginal_form_constraint = marginal_form + EnsureSupportedFunctionalForm(
        :q,
        GraphPPL.get_name(nodedata),
        GraphPPL.get_index(nodedata),
    )
    # Fetch "prod-constraint" for messages and marginals. The prod-constraint usually defines the constraints for a single product of messages
    # It can for example preserve a specific parametrization of distribution, see BayesBase.prod documentation for more details on that
    messages_prod_constraint = get_extra(
        nodedata,
        :messages_prod_constraint,
        ReactiveMP.default_prod_constraint(messages_form_constraint),
    )
    marginal_prod_constraint = get_extra(
        nodedata,
        :marginal_prod_constraint,
        ReactiveMP.default_prod_constraint(marginal_form_constraint),
    )
    # Fetch "form-check-strategy" for messages and marginals. The form-check-strategy usually defines the strategy for checking the form of the resulting distribution
    # The functional form constraint can be applied either after all products are computed or after each product
    messages_form_constraint_check_strategy = get_extra(
        nodedata,
        :messages_form_constraint_check_strategy,
        ReactiveMP.default_form_check_strategy(messages_form_constraint),
    )
    marginal_form_constraint_check_strategy = get_extra(
        nodedata,
        :marginal_form_constraint_check_strategy,
        ReactiveMP.default_form_check_strategy(marginal_form_constraint),
    )
    # Create the activation options for the random variable which consists of the messages and marginal product functions and stream postprocessor
    prod_context_for_messages_computation = ReactiveMP.MessageProductContext(;
        fold_strategy = messages_fold_strategy,
        prod_constraint = messages_prod_constraint,
        form_constraint = messages_form_constraint,
        form_constraint_check_strategy = messages_form_constraint_check_strategy,
        callbacks = getcallbacks(getoptions(plugin)),
        annotations = getannotations(getoptions(plugin)),
    )
    prod_context_for_marginal_computation = ReactiveMP.MessageProductContext(;
        fold_strategy = marginal_fold_strategy,
        prod_constraint = marginal_prod_constraint,
        form_constraint = marginal_form_constraint,
        form_constraint_check_strategy = marginal_form_constraint_check_strategy,
        callbacks = getcallbacks(getoptions(plugin)),
        annotations = getannotations(getoptions(plugin)),
    )
    options = ReactiveMP.RandomVariableActivationOptions(
        getpostprocessor(getoptions(plugin)),
        prod_context_for_messages_computation,
        prod_context_for_marginal_computation,
        getsite_policy(getoptions(plugin)),
    )
    return ReactiveMP.activate!(
        get_extra(nodedata, ReactiveMPExtraVariableKey)::RandomVariable,
        options,
    )
end

# A node's algorithm: `where { algorithm = … }`, else what `@algorithm` or v6's `meta`, its
# deprecated spelling, gave it; `nothing` is the node's own default. The variables it names are
# resolved to the node's interfaces.
function node_algorithm(model::Model, label::FactorNodeLabel)
    nodedata = get_factor_data(model, label)
    algorithm = get_extra(nodedata, ReactiveMPExtraAlgorithmKey, nothing)
    algorithm = if isnothing(algorithm)
        get_extra(nodedata, GraphPPL.MetaExtraKey, nothing)
    else
        algorithm
    end
    return resolve_variables(
        model_algorithm(GraphPPL.get_functional_form(nodedata), algorithm),
        variable -> node_interface_key(model, label, variable),
    )
end

"""
    RxInfer.resolve_variables(algorithm, interface)

The algorithm of a node may name variables of the model, as
`x[t] ~ DiscreteTransition(x[t - 1], A, u[t], θ) where { algorithm = Planning(control = u[t]) }`
does: inside the model, `u[t]` is the variable, not the interface of the node it connects to,
which the rules know. Before the node runs, RxInfer calls `resolve_variables(algorithm, interface)`,
where `interface(variable)` is the key of the node's interface that `variable` connects to, `:out`
or `(:T, 1)` say, as the node's rules name it. An algorithm that names variables adds a method
that returns it with each variable replaced by its key:

```julia
RxInfer.resolve_variables(algorithm::Planning, interface) = Planning(interface(algorithm.control))
```

The default returns the algorithm as it is. `interface` resolves the variables of the model only,
and returns any other value as it is: a key given explicitly, `Planning(control = (:T, 1))`,
which is how an algorithm from [`@algorithm`](@ref) names the interfaces, or a value that is not
a variable of the model, such as `u[t]` after `u[t] = 1.0`. It throws an `ArgumentError` for a
variable the node is not connected to.
"""
resolve_variables(algorithm, _) = algorithm

# The key of the interface of the node `factor` that `variable` connects to, as the engine names it
# (see `set_rmp_factornode!`). Inside a model, a variable that exists is a `VariableNodeLabel`, and
# one referred to before it is created a `VariableRef`. Any other value is not a variable of the
# model, and is the algorithm's own.
node_interface_key(::Model, ::FactorNodeLabel, value) = value

function node_interface_key(
        model::Model, factor::FactorNodeLabel, variable::VariableNodeLabel
    )
    fform = GraphPPL.get_functional_form(get_factor_data(model, factor))
    if variable in variable_neighbors(model, factor)
        edge = get_edge_data(model, variable, factor)
        isdeclarednode(fform) && return interface_key(
            edge, MessagePassingRulesBase.interface_groups(fform)
        )
        fform isa Function && return delta_interface_key(interface_key(edge))
        return interface_key(edge)
    end
    name = GraphPPL.get_name(get_variable_data(model, variable))
    throw(
        ArgumentError(
            "The algorithm of the node `$(fform)` names the variable `$(name)`, which the node is not connected to",
        ),
    )
end

function node_interface_key(
        model::Model, factor::FactorNodeLabel, variable::GraphPPL.VariableRef
    )
    # A variable that is not a member of a collection is referred to with the index `(nothing,)`
    index = all(isnothing, variable.index) ? nothing : variable.index
    label = GraphPPL.checked_getindex(
        GraphPPL.get_if_created(variable.model, variable.context, variable), index
    )
    return node_interface_key(model, factor, label)
end

# A Delta node, a function no package declares, may be given its approximation method alone,
# `f() -> Linearization()`, as v6 allowed; it runs under `DeltaApproximation(method = …)`.
model_algorithm(fform, algorithm) =
if !isdeclarednode(fform) &&
        fform isa Function &&
        is_delta_node_compatible(algorithm) === Val(true)
    DeltaApproximation(; method = algorithm)
else
    algorithm
end

# An interface of a node as the engine takes it, its key and its variable. Collected into a vector
# of this type, the entries are not widened to their common type at run time for every node.
const NodeInterfaceEntry = Tuple{
    Union{Symbol, Tuple{Symbol, Int}}, ReactiveMP.AbstractVariable,
}

# The engine names a node's interfaces, never positions: an interface by its name, a member of
# one of the node's groups as `(name, k)`, `k` being the index of GraphPPL's `EdgeData`. GraphPPL may
# index an edge that is no group's, such as `out` from a slice of a data array, and gives a group
# of one member no index: that member is `(name, 1)`.
interface_key(edge::GraphPPL.EdgeData, groups) =
if GraphPPL.get_name(edge) in groups
    (GraphPPL.get_name(edge), something(GraphPPL.get_index(edge), 1))
else
    GraphPPL.get_name(edge)
end
interface_key(edge::GraphPPL.EdgeData) =
if isnothing(GraphPPL.get_index(edge))
    GraphPPL.get_name(edge)
else
    (GraphPPL.get_name(edge), GraphPPL.get_index(edge))
end

# The entries of a node's interfaces. A function of `groups`, whose type is known only at run time.
function node_interfaces(
        model::Model, label::FactorNodeLabel, declared::Bool, groups::G
    ) where {G}
    interfaces = NodeInterfaceEntry[]
    neighbors = variable_neighbors(model, label)
    sizehint!(interfaces, length(neighbors))
    for variable in neighbors
        edge = get_edge_data(model, variable, label)
        key = declared ? interface_key(edge, groups) : interface_key(edge)
        push!(interfaces, (key, getvariable(get_variable_data(model, variable))))
    end
    return interfaces
end

function set_rmp_factornode!(
        model::Model, label::FactorNodeLabel, nodedata::FactorNodeData
    )
    fform = GraphPPL.get_functional_form(nodedata)
    # Whether the node is declared, and its groups, are the node's, not each edge's.
    declared = isdeclarednode(fform)
    groups = declared ? MessagePassingRulesBase.interface_groups(fform) : ()
    interfaces = node_interfaces(model, label, declared, groups)
    # GraphPPL gives the factorisation as positions in the node's neighbours.
    positions = get_extra(
        nodedata, GraphPPL.VariationalConstraintsFactorizationIndicesKey
    )
    node = if declared
        factorization = map(
            cluster -> map(i -> first(interfaces[i]), Tuple(cluster)),
            Tuple(positions),
        )
        factornode(fform, interfaces, factorization)
    elseif fform isa Distribution
        # `x ~ d` for a distribution value: the node `out ~ d`, `d` a constant of its own.
        length(interfaces) == 1 || error(
            "A factor node with a distribution object can only have one output interface.",
        )
        (_, variable) = only(interfaces)
        set_extra!(nodedata, ReactiveMPExtraHiddenConstantsKey, 1)
        factornode(
            StandaloneDistribution,
            [(:out, variable), (:distribution, ReactiveMP.constvar(fform))],
            ((:out,), (:distribution,)),
        )
    elseif fform isa Function
        delta_factornode(fform, interfaces, positions)
    else
        error(
            "`$(fform)` is not a factor node: no loaded package declares it with `@define_factor_node`",
        )
    end
    return set_extra!(nodedata, ReactiveMPExtraFactorNodeKey, node)
end

# A function no package declares is a Delta node, `out = f(in...)`, whose inputs are the group
# `in`: a single input, which GraphPPL leaves unindexed, is its first member.
function delta_interface_key(key)
    if key === :out
        return :out
    elseif key isa Symbol
        return (:in, 1)
    else
        return (:in, last(key))
    end
end

function delta_factornode(f::F, interfaces, positions) where {F}
    keys = map(((key, _),) -> delta_interface_key(key), interfaces)
    renamed = map((key, (_, variable)) -> (key, variable), keys, interfaces)
    factorization = map(
        cluster -> map(i -> keys[i], Tuple(cluster)), Tuple(positions)
    )
    return factornode(DeltaFn{F}, renamed, factorization; nodefn = f)
end

# The activation options of one node: the inference's, with the node's algorithm, stream
# postprocessor and initial messages. A function of those three, so the options are built where
# their types are known, once each node's are read from its `Any`-valued extras, rather than
# through keywords of run-time types.
node_activation_options(
    options::ReactiveMPInferenceOptions,
    algorithm,
    postprocessor,
    initial_messages,
) = ReactiveMP.FactorNodeActivationOptions(
    algorithm,
    postprocessor,
    getannotations(options),
    getcallbacks(options),
    getdiagnostics(options),
    something(getcontext(options), NamedTuple()),
    getrulefallback(options),
    getlogscales(options),
    initial_messages,
)

function activate_rmp_factornode!(
        plugin::ReactiveMPInferencePlugin,
        model::Model,
        label::FactorNodeLabel,
        nodedata::FactorNodeData,
    )
    algorithm = node_algorithm(model, label)
    stream_postprocessors = get_extra(
        nodedata, ReactiveMPExtraStreamPostprocessorsKey, nothing
    )
    # if per-node setting is `nothing`, set the global one from the options
    if isnothing(stream_postprocessors)
        stream_postprocessors = getpostprocessor(getoptions(plugin))
    end
    initial_messages = get_extra(
        nodedata, ReactiveMPExtraInitialMessagesKey, nothing
    )
    options = node_activation_options(
        getoptions(plugin), algorithm, stream_postprocessors, initial_messages
    )

    return ReactiveMP.activate!(
        get_extra(nodedata, ReactiveMPExtraFactorNodeKey), options
    )
end

struct GraphVariableRef
    label::VariableNodeLabel
    properties::VariableNodeData
    variable::ReactiveMP.AbstractVariable
end

getlabel(ref::GraphVariableRef) = ref.label
getvariable(ref::GraphVariableRef) = ref.variable
getname(ref::GraphVariableRef) = GraphPPL.get_name(ref.properties)

# `vec` (GraphPPL's `ResizableArray` method) yields only the *assigned* entries, so these
# predicates are well-defined for sparse containers (a sparse data tensor is still "all data").
GraphPPL.is_data(collection::AbstractArray{GraphVariableRef}) =
    all(GraphPPL.is_data, vec(collection))

GraphPPL.is_data(ref::GraphVariableRef) = GraphPPL.is_data(ref.properties)
GraphPPL.is_random(ref::GraphVariableRef) = GraphPPL.is_random(ref.properties)
GraphPPL.is_constant(ref::GraphVariableRef) =
    GraphPPL.is_constant(ref.properties)

function GraphVariableRef(model::Model, label::VariableNodeLabel)
    nodedata = get_variable_data(model, label)
    return GraphVariableRef(label, nodedata, getvariable(nodedata))
end

function getreturnval(model::GraphPPL.Model)
    return GraphPPL.get_return_value(GraphPPL.get_context(model))
end

# The references to the variables of the model's top-level context only, what `infer` reads:
# `getvardict` builds them for every submodel as well.
function gettoplevelvardict(model::GraphPPL.Model)
    context = GraphPPL.get_context(model)
    variables = merge(
        GraphPPL.individual_variables(context),
        GraphPPL.vector_variables(context),
        GraphPPL.tensor_variables(context),
    )
    return map_any(v -> getvarref(model, v), variables)
end

# `map` over a dictionary into one with `Any` values and the same keys, in the same order:
# Dictionaries' `map` asks the compiler for the result type (`return_type`) on every call.
function map_any(f::F, dictionary) where {F}
    result = similar(dictionary, Any)
    map!(f, result, dictionary)
    return result
end

function getvardict(model::GraphPPL.Model)
    return map(
        v -> getvarref(model, v), GraphPPL.VarDict(GraphPPL.get_context(model))
    )
end

getvarref(model::GraphPPL.Model, label::VariableNodeLabel) =
    GraphVariableRef(model, label)
getvarref(model::GraphPPL.Model, container::AbstractArray) =
    map(element -> getvarref(model, element), container)
getvarref(model::GraphPPL.Model, container::GraphPPL.ResizableArray) =
    _map_sparse(element -> getvarref(model, element), container)

# --- Sparse variable arrays -------------------------------------------------------------
#
# A `GraphPPL.ResizableArray` may be *sparse*: indexed only at some positions within its
# bounding box, leaving the rest as `#undef` holes. This arises for data tensors that are
# conditioned on but only *partially referenced* in the model — e.g. masked / missing
# observations, where a sub-model only touches the observed indices and the remaining
# entries of the conditioned array are never used. GraphPPL's `iterate`/`Base.map` over
# such an array are deliberately dense (so `length`/`collect` stay consistent) and would
# trip over the holes with an `UndefRefError`. The helpers below iterate only the
# *assigned* entries instead, mirroring the sparse-aware `vec`/`isassigned` API.

# Whether every index within a container's bounding box is assigned. Plain `AbstractArray`s
# (and densely-built `ResizableArray`s) are dense; only partially-indexed `ResizableArray`s
# are sparse. Used to keep the common dense path allocation- and behaviour-identical.
_is_densely_assigned(::AbstractArray) = true
_is_densely_assigned(container::GraphPPL.ResizableArray) =
    all(I -> isassigned(container, I.I...), CartesianIndices(size(container)))

# Apply `f` to a (possibly sparse) `ResizableArray`, preserving its shape. Dense arrays take
# the fast path identical to `Base.map` (returning a plain `Array`); sparse arrays map only
# their assigned entries into a new `ResizableArray`, leaving the holes as holes.
function _map_sparse(f::F, container::GraphPPL.ResizableArray) where {F}
    _is_densely_assigned(container) && return map(f, container)
    indices = filter(I -> isassigned(container, I.I...), collect(CartesianIndices(size(container))))
    values = [f(container[I.I...]) for I in indices]
    result = GraphPPL.ResizableArray(eltype(values), Val(ndims(container)))
    for (value, I) in zip(values, indices)
        result[I.I...] = value
    end
    return result
end

getvariable(nodedata::VariableNodeData) =
    get_extra(nodedata, ReactiveMPExtraVariableKey)
getvariable(container::AbstractArray) = map(getvariable, container)
getvariable(container::GraphPPL.ResizableArray) =
    _map_sparse(getvariable, container)

# Feed a new observation into a (possibly sparse) array of data variables, aligning by index:
# `datavars[I]` receives `data[I]` for every *assigned* `I`. Entries of the provided `data`
# that the model never referenced are ignored. Dense arrays defer to `ReactiveMP` as before.
new_observation_indexed!(datavars, data) =
    ReactiveMP.new_observation!(datavars, data)
function new_observation_indexed!(
        datavars::GraphPPL.ResizableArray, data::AbstractArray
    )
    # The label array is 1-based; normalize offset-indexed `data` so the per-index alignment
    # below (`data[I]`, with 1-based `I`) reads the intended values (see `__normalize_data_indexing`).
    data = __normalize_data_indexing(data)
    _is_densely_assigned(datavars) &&
        return ReactiveMP.new_observation!(datavars, data)
    for I in CartesianIndices(size(datavars))
        if isassigned(datavars, I.I...)
            ReactiveMP.new_observation!(datavars[I.I...], data[I])
        end
    end
    return nothing
end

function new_observation_indexed!(datavars::GraphPPL.ResizableArray, data::Missing)
    return foreach(var -> ReactiveMP.new_observation!(var, data), vec(datavars))
end

# The node data of the model's variables of one kind, in one pass over the graph.
function variables_of_kind(predicate::P, model::Model) where {P}
    result = VariableNodeData[]
    for label in get_variables(model)
        nodedata = get_variable_data(model, label)
        predicate(nodedata) && push!(result, nodedata)
    end
    return result
end

getrandomvars(model::GraphPPL.Model) = variables_of_kind(is_random, model)
getdatavars(model::GraphPPL.Model) = variables_of_kind(is_data, model)
getconstantvars(model::GraphPPL.Model) = variables_of_kind(is_constant, model)

getfactornodes(model::GraphPPL.Model) =
    FactorNodeData[get_factor_data(model, label) for label in get_factors(model)]

# The node data of the factor nodes and of the random, data and constant variables, in two passes.
function nodes_by_kind(model::GraphPPL.Model)
    randoms, datas, constants = VariableNodeData[], VariableNodeData[], VariableNodeData[]
    for label in get_variables(model)
        nodedata = get_variable_data(model, label)
        if is_random(nodedata)
            push!(randoms, nodedata)
        elseif is_data(nodedata)
            push!(datas, nodedata)
        elseif is_constant(nodedata)
            push!(constants, nodedata)
        end
    end
    return (
        factors = getfactornodes(model),
        randoms = randoms,
        datas = datas,
        constants = constants,
    )
end

obtain_prediction(ref::GraphVariableRef) =
    ReactiveMP.get_stream_of_predictions(ref.variable) |>
    ReactiveMP.skip_initial()
obtain_prediction(refs::AbstractArray) =
    collectLatest(map(obtain_prediction, refs))
obtain_prediction(refs::GraphPPL.ResizableArray) = collect_latest_sparse(obtain_prediction, refs)

obtain_marginal(ref::GraphVariableRef) =
    ReactiveMP.get_stream_of_marginals(ref.variable) |>
    ReactiveMP.skip_initial()
obtain_marginal(refs::AbstractArray) = collectLatest(map(obtain_marginal, refs))
obtain_marginal(refs::GraphPPL.ResizableArray) = collect_latest_sparse(obtain_marginal, refs)

# Dense ResizableArrays are converted to Arrays by getvarref.
function collect_latest_sparse(f::F, refs::GraphPPL.ResizableArray) where {F}
    indices = filter(I -> isassigned(refs, Tuple(I)...), CartesianIndices(size(refs)))
    R = Array{Union{Missing, Marginal}, ndims(refs)}
    scatter = function (values)
        result = fill!(R(undef, size(refs)), missing)
        result[indices] = values
        return result
    end
    return collectLatest(Marginal, R, [f(refs[I]) for I in indices], scatter)
end

ReactiveMP.israndom(collection::AbstractArray{GraphVariableRef}) =
    all(ReactiveMP.israndom, vec(collection))
ReactiveMP.isdata(collection::AbstractArray{GraphVariableRef}) =
    all(ReactiveMP.isdata, vec(collection))
ReactiveMP.isconst(collection::AbstractArray{GraphVariableRef}) =
    all(ReactiveMP.isconst, vec(collection))

ReactiveMP.israndom(ref::GraphVariableRef) = GraphPPL.is_random(ref.properties)
ReactiveMP.isdata(ref::GraphVariableRef) = GraphPPL.is_data(ref.properties)
ReactiveMP.isconst(ref::GraphVariableRef) = GraphPPL.is_constant(ref.properties)

isanonymous(collection::AbstractArray{GraphVariableRef}) =
    all(isanonymous, vec(collection))
isanonymous(ref::GraphVariableRef) = GraphPPL.is_anonymous(ref.properties)

# Form constraint preprocessing

function ReactiveMP.preprocess_form_constraints(
        backend::ReactiveMPInferencePlugin, model::Model, constraints
    )
    # It is a simple pass-through for now, but can be extended in the future to preprocess constraints that
    # are defined in other packages, e.g. in `Distributions` and to support constraints, such as `q(x) :: Normal`
    return ReactiveMP.preprocess_form_constraints(constraints)
end
