import GraphPPL:
    plugin_type,
    FactorAndVariableNodesPlugin,
    preprocess_plugin,
    postprocess_plugin
import GraphPPL:
    Model,
    Context,
    NodeLabel,
    NodeData,
    FactorNodeProperties,
    VariableNodeProperties,
    NodeCreationOptions,
    hasextra,
    getextra,
    setextra!,
    getproperties
import GraphPPL: as_variable, is_data, is_random, is_constant, degree
import GraphPPL: variable_nodes, factor_nodes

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

GraphPPL.plugin_type(::ReactiveMPInferencePlugin) =
    FactorAndVariableNodesPlugin()

function GraphPPL.preprocess_plugin(
        plugin::ReactiveMPInferencePlugin,
        model::Model,
        context::Context,
        label::NodeLabel,
        nodedata::NodeData,
        options::NodeCreationOptions,
    )
    preprocess_plugin(plugin, nodedata, getproperties(nodedata), options)
    return label, nodedata
end

function GraphPPL.preprocess_plugin(
        plugin::ReactiveMPInferencePlugin,
        nodedata::NodeData,
        nodeproperties::VariableNodeProperties,
        options::NodeCreationOptions,
    )
    return nothing
end

function GraphPPL.preprocess_plugin(
        plugin::ReactiveMPInferencePlugin,
        nodedata::NodeData,
        nodeproperties::FactorNodeProperties,
        options::NodeCreationOptions,
    )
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
    if haskey(options, GraphPPL.getkey(ReactiveMPExtraAlgorithmKey))
        setextra!(
            nodedata,
            ReactiveMPExtraAlgorithmKey,
            options[GraphPPL.getkey(ReactiveMPExtraAlgorithmKey)],
        )
    end
    if haskey(options, GraphPPL.getkey(ReactiveMPExtraStreamPostprocessorsKey))
        setextra!(
            nodedata,
            ReactiveMPExtraStreamPostprocessorsKey,
            options[GraphPPL.getkey(ReactiveMPExtraStreamPostprocessorsKey)],
        )
    end
    if haskey(options, GraphPPL.getkey(ReactiveMPExtraInitialMessagesKey))
        setextra!(
            nodedata,
            ReactiveMPExtraInitialMessagesKey,
            options[GraphPPL.getkey(ReactiveMPExtraInitialMessagesKey)],
        )
    end
    return nothing
end

function GraphPPL.postprocess_plugin(
        plugin::ReactiveMPInferencePlugin, model::Model
    )
    # The variable nodes must be instantiated before the factor nodes
    variable_nodes(model) do label, variable
        properties = getproperties(variable)::VariableNodeProperties

        # Additional check for the model, since `ReactiveMP` does not allow half-edges
        if is_random(properties)
            degree(model, label) !== 0 ||
                error(lazy"Unused random variable has been found $(label).")
            degree(model, label) !== 1 || error(
                lazy"Half-edge has been found: $(label). To terminate half-edges 'Uninformative' node can be used.",
            )
        end

        set_rmp_variable!(plugin, model, variable, properties)
    end

    # The nodes must be postprocessed after all variables have been instantiated
    factor_nodes(model) do label, factor
        set_rmp_factornode!(
            plugin, model, factor, getproperties(factor)::FactorNodeProperties
        )
    end

    # The variable nodes must be activated before the factor nodes
    variable_nodes(model) do _, variable
        activate_rmp_variable!(
            plugin,
            model,
            variable,
            getproperties(variable)::VariableNodeProperties,
        )
        if hasextra(variable, InitMarExtraKey)
            ReactiveMP.set_initial_marginal!(
                getextra(variable, ReactiveMPExtraVariableKey),
                getextra(variable, InitMarExtraKey),
            )
        end
        if hasextra(variable, InitMsgExtraKey)
            ReactiveMP.set_initial_message!(
                getextra(variable, ReactiveMPExtraVariableKey),
                getextra(variable, InitMsgExtraKey),
            )
        end
    end

    # The factor nodes must be activated after the variable nodes
    return factor_nodes(model) do label, factor
        activate_rmp_factornode!(
            plugin, model, factor, getproperties(factor)::FactorNodeProperties
        )
    end
end

function set_rmp_variable!(
        plugin::ReactiveMPInferencePlugin,
        model::Model,
        nodedata::NodeData,
        nodeproperties::VariableNodeProperties,
    )
    varlabel = nodeproperties # TODO: should we make VariableNodeProperties mutable?
    if is_random(nodeproperties)
        return setextra!(
            nodedata, ReactiveMPExtraVariableKey, randomvar(; label = varlabel)
        )
    elseif is_data(nodeproperties)
        return setextra!(
            nodedata, ReactiveMPExtraVariableKey, datavar(; label = varlabel)
        )
    elseif is_constant(nodeproperties)
        return setextra!(
            nodedata,
            ReactiveMPExtraVariableKey,
            constvar(GraphPPL.value(nodeproperties); label = varlabel),
        )
    else
        error(
            "Unknown `kind` in the node properties `$(nodeproperties)` for variable node `$(nodedata)`. Expected `random`, `constant` or `data`.",
        )
    end
end

function activate_rmp_variable!(
        plugin::ReactiveMPInferencePlugin,
        model::Model,
        nodedata::NodeData,
        nodeproperties::VariableNodeProperties,
    )
    if is_random(nodeproperties)
        # Fetch "fold-strategy" for messages and marginals. The fold-strategy usually defines the order of messages multiplication (left-to-right)
        # But can use some custom logic for product, e.g. parallel products
        messages_fold_strategy = getextra(
            nodedata,
            :messages_fold_strategy,
            ReactiveMP.MessagesProductFromLeftToRight(),
        )
        marginal_fold_strategy = getextra(
            nodedata,
            :marginal_fold_strategy,
            ReactiveMP.MessagesProductFromLeftToRight(),
        )
        # Fetch "form-constraint" for messages and marginals. The form-constraint usually defines the form of the resulting distribution
        # By default it is `UnspecifiedFormConstraint` which means that the form of the resulting distribution is not specified in advance
        # and follows from the computation, but users may override it with other form constraints, e.g. `PointMassFormConstraint`, which
        # constrains the resulting distribution to be of a point mass form. The option
        # `default_form_constraint` stands in for a variable that has none of its own.
        default_messages_form_constraint, default_marginal_form_constraint =
            default_form_constraints(getdefault_form_constraint(getoptions(plugin)))
        messages_form = ReactiveMP.preprocess_form_constraints(
            plugin,
            model,
            getextra(
                nodedata,
                GraphPPL.VariationalConstraintsMessagesFormConstraintKey,
                default_messages_form_constraint,
            ),
        )
        messages_form_constraint = messages_form + EnsureSupportedFunctionalForm(
            :μ,
            GraphPPL.getname(nodeproperties),
            GraphPPL.index(nodeproperties),
            leaves_products(messages_form),
        )
        marginal_form_constraint =
            ReactiveMP.preprocess_form_constraints(
            plugin,
            model,
            getextra(
                nodedata,
                GraphPPL.VariationalConstraintsMarginalFormConstraintKey,
                default_marginal_form_constraint,
            ),
        ) + EnsureSupportedFunctionalForm(
            :q,
            GraphPPL.getname(nodeproperties),
            GraphPPL.index(nodeproperties),
        )
        # Fetch "prod-constraint" for messages and marginals. The prod-constraint usually defines the constraints for a single product of messages
        # It can for example preserve a specific parametrization of distribution, see BayesBase.prod documentation for more details on that
        messages_prod_constraint = getextra(
            nodedata,
            :messages_prod_constraint,
            ReactiveMP.default_prod_constraint(messages_form_constraint),
        )
        marginal_prod_constraint = getextra(
            nodedata,
            :marginal_prod_constraint,
            ReactiveMP.default_prod_constraint(marginal_form_constraint),
        )
        # Fetch "form-check-strategy" for messages and marginals. The form-check-strategy usually defines the strategy for checking the form of the resulting distribution
        # The functional form constraint can be applied either after all products are computed or after each product
        messages_form_constraint_check_strategy = getextra(
            nodedata,
            :messages_form_constraint_check_strategy,
            ReactiveMP.default_form_check_strategy(messages_form_constraint),
        )
        marginal_form_constraint_check_strategy = getextra(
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
            getextra(nodedata, ReactiveMPExtraVariableKey)::RandomVariable,
            options,
        )
    elseif is_data(nodeproperties)
        properties = getproperties(nodedata)::GraphPPL.VariableNodeProperties
        # The datavar can be linked to another variable via a `transform` function, which should be stored in the `value`
        # field of the properties. In this case the `datavar` gets its values from the linked variable and does not create an explicit factor node
        transform = nothing
        args = nothing
        value = GraphPPL.value(properties)
        if !isnothing(value)
            _transform, _args = value
            transform = _transform
            args = map(
                arg -> if GraphPPL.is_nodelabel(arg)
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
            getextra(nodedata, ReactiveMPExtraVariableKey)::DataVariable,
            options,
        )
    elseif is_constant(nodeproperties)
        # The constant does not require extra activation
        return nothing
    else
        error(
            "Unknown `kind` in the node properties `$(nodeproperties)` for variable node `$(nodedata)`. Expected `random`, `constant` or `data`.",
        )
    end
end

# A node's algorithm: `where { algorithm = … }`, else what `@algorithm` or v6's `meta`, its
# deprecated spelling, gave it; `nothing` is the node's own default. The variables it names are
# resolved to the node's interfaces.
function node_algorithm(nodedata::NodeData)
    algorithm = getextra(nodedata, ReactiveMPExtraAlgorithmKey, nothing)
    algorithm = if isnothing(algorithm)
        getextra(nodedata, GraphPPL.MetaExtraKey, nothing)
    else
        algorithm
    end
    nodeproperties = getproperties(nodedata)::FactorNodeProperties
    return resolve_variables(
        model_algorithm(GraphPPL.fform(nodeproperties), algorithm),
        variable -> node_interface_key(nodeproperties, variable),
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

# The key of the interface of the node with `nodeproperties` that `variable` connects to, as the
# engine names it (see `set_rmp_factornode!`). Inside a model, a variable that exists is a
# `NodeLabel`, and one referred to before it is created a `VariableRef`. Any other value is not a
# variable of the model, and is the algorithm's own.
node_interface_key(::FactorNodeProperties, value) = value

function node_interface_key(
        nodeproperties::FactorNodeProperties, variable::NodeLabel
    )
    fform = GraphPPL.fform(nodeproperties)
    for (label, edge, _) in GraphPPL.neighbors(nodeproperties)
        label == variable || continue
        isdeclarednode(fform) && return interface_key(
            edge, MessagePassingRulesBase.interface_groups(fform)
        )
        fform isa Function && return delta_interface_key(interface_key(edge))
        return interface_key(edge)
    end
    throw(
        ArgumentError(
            "The algorithm of the node `$(fform)` names the variable `$(GraphPPL.getname(variable))`, which the node is not connected to",
        ),
    )
end

function node_interface_key(
        nodeproperties::FactorNodeProperties, variable::GraphPPL.VariableRef
    )
    # A variable that is not a member of a collection is referred to with the index `(nothing,)`
    index = all(isnothing, variable.index) ? nothing : variable.index
    label = GraphPPL.checked_getindex(
        GraphPPL.getifcreated(variable.model, variable.context, variable), index
    )
    return node_interface_key(nodeproperties, label)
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
# one of the node's groups as `(name, k)`, `k` being GraphPPL's `EdgeLabel.index`. GraphPPL may
# index an edge that is no group's, such as `out` from a slice of a data array, and gives a group
# of one member no index: that member is `(name, 1)`.
interface_key(edge::GraphPPL.EdgeLabel, groups) =
if GraphPPL.getname(edge) in groups
    (GraphPPL.getname(edge), something(edge.index, 1))
else
    GraphPPL.getname(edge)
end
interface_key(edge::GraphPPL.EdgeLabel) =
if isnothing(edge.index)
    GraphPPL.getname(edge)
else
    (GraphPPL.getname(edge), edge.index)
end

function set_rmp_factornode!(
        plugin::ReactiveMPInferencePlugin,
        model::Model,
        nodedata::NodeData,
        nodeproperties::FactorNodeProperties,
    )
    fform = GraphPPL.fform(nodeproperties)
    # Whether the node is declared, and its groups, are the node's, not each edge's.
    declared = isdeclarednode(fform)
    groups = declared ? MessagePassingRulesBase.interface_groups(fform) : ()
    interfaces = NodeInterfaceEntry[
        (
            declared ? interface_key(edge, groups) : interface_key(edge),
            getextra(data, ReactiveMPExtraVariableKey),
        ) for (_, edge, data) in GraphPPL.neighbors(nodeproperties)
    ]
    # GraphPPL gives the factorisation as positions in the node's neighbours.
    positions = getextra(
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
        setextra!(nodedata, ReactiveMPExtraHiddenConstantsKey, 1)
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
    return setextra!(nodedata, ReactiveMPExtraFactorNodeKey, node)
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
        nodedata::NodeData,
        nodeproperties::FactorNodeProperties,
    )
    algorithm = node_algorithm(nodedata)
    stream_postprocessors = getextra(
        nodedata, ReactiveMPExtraStreamPostprocessorsKey, nothing
    )
    # if per-node setting is `nothing`, set the global one from the options
    if isnothing(stream_postprocessors)
        stream_postprocessors = getpostprocessor(getoptions(plugin))
    end
    initial_messages = getextra(
        nodedata, ReactiveMPExtraInitialMessagesKey, nothing
    )
    options = node_activation_options(
        getoptions(plugin), algorithm, stream_postprocessors, initial_messages
    )

    return ReactiveMP.activate!(
        getextra(nodedata, ReactiveMPExtraFactorNodeKey), options
    )
end

struct GraphVariableRef
    label::GraphPPL.NodeLabel
    properties::GraphPPL.VariableNodeProperties
    variable::ReactiveMP.AbstractVariable
end

getlabel(ref::GraphVariableRef) = ref.label
getvariable(ref::GraphVariableRef) = ref.variable
getname(ref::GraphVariableRef) = GraphPPL.getname(getlabel(ref))

# `vec` (GraphPPL's `ResizableArray` method) yields only the *assigned* entries, so these
# predicates are well-defined for sparse containers (a sparse data tensor is still "all data").
GraphPPL.is_data(collection::AbstractArray{GraphVariableRef}) =
    all(GraphPPL.is_data, vec(collection))

GraphPPL.is_data(ref::GraphVariableRef) = GraphPPL.is_data(ref.properties)
GraphPPL.is_random(ref::GraphVariableRef) = GraphPPL.is_random(ref.properties)
GraphPPL.is_constant(ref::GraphVariableRef) =
    GraphPPL.is_constant(ref.properties)

function GraphVariableRef(model::GraphPPL.Model, label::GraphPPL.NodeLabel)
    nodedata = model[label]::GraphPPL.NodeData
    properties = getproperties(nodedata)::GraphPPL.VariableNodeProperties
    variable = getvariable(nodedata)
    return GraphVariableRef(label, properties, variable)
end

function getreturnval(model::GraphPPL.Model)
    return GraphPPL.returnval(GraphPPL.getcontext(model))
end

# The references to the variables of the model's top-level context only, what `infer` reads:
# `getvardict` builds them for every submodel as well.
function gettoplevelvardict(model::GraphPPL.Model)
    context = GraphPPL.getcontext(model)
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
        v -> getvarref(model, v), GraphPPL.VarDict(GraphPPL.getcontext(model))
    )
end

getvarref(model::GraphPPL.Model, label::GraphPPL.NodeLabel) =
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
    indices = assigned_indices(container)
    values = [f(container[I.I...]) for I in indices]
    return collect_sparse(values, indices, Val(ndims(container)))
end

assigned_indices(container::GraphPPL.ResizableArray) =
    [I for I in CartesianIndices(size(container)) if isassigned(container, I.I...)]

function collect_sparse(values, indices, dimensions)
    # Arrays of bits types cannot represent unassigned elements.
    T = isbitstype(eltype(values)) ? Any : eltype(values)
    result = GraphPPL.ResizableArray(T, dimensions)
    for (value, I) in zip(values, indices)
        result[I.I...] = value
    end
    return result
end

getvariable(nodedata::GraphPPL.NodeData) =
    getextra(nodedata, ReactiveMPExtraVariableKey)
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
    _is_densely_assigned(datavars) &&
        return ReactiveMP.new_observation!(datavars, data)
    return foreach(var -> ReactiveMP.new_observation!(var, data), vec(datavars))
end

# The node data of the model's variables of one kind, in one pass over the graph.
function variables_of_kind(predicate::P, model::GraphPPL.Model) where {P}
    result = GraphPPL.NodeData[]
    variable_nodes(model) do _, nodedata
        predicate(getproperties(nodedata)::GraphPPL.VariableNodeProperties) &&
            push!(result, nodedata)
    end
    return result
end

getrandomvars(model::GraphPPL.Model) = variables_of_kind(is_random, model)
getdatavars(model::GraphPPL.Model) = variables_of_kind(is_data, model)
getconstantvars(model::GraphPPL.Model) = variables_of_kind(is_constant, model)

function getfactornodes(model::GraphPPL.Model)
    result = GraphPPL.NodeData[]
    factor_nodes(model) do _, nodedata
        push!(result, nodedata)
    end
    return result
end

# The node data of the factor nodes and of the random, data and constant variables, in two passes.
function nodes_by_kind(model::GraphPPL.Model)
    randoms, datas, constants = GraphPPL.NodeData[],
        GraphPPL.NodeData[],
        GraphPPL.NodeData[]
    variable_nodes(model) do _, nodedata
        properties = getproperties(nodedata)::GraphPPL.VariableNodeProperties
        if is_random(properties)
            push!(randoms, nodedata)
        elseif is_data(properties)
            push!(datas, nodedata)
        elseif is_constant(properties)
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
    collect_latest_marginals(obtain_prediction, refs)

obtain_marginal(ref::GraphVariableRef) =
    ReactiveMP.get_stream_of_marginals(ref.variable) |>
    ReactiveMP.skip_initial()
obtain_marginal(refs::AbstractArray) = collect_latest_marginals(obtain_marginal, refs)

marginal_array_type(refs::AbstractArray) = typeof(similar(refs, Marginal))
function marginal_array_type(refs::GraphPPL.ResizableArray)
    return _is_densely_assigned(refs) ? typeof(similar(refs, Marginal)) :
        typeof(GraphPPL.ResizableArray(Marginal, Val(ndims(refs))))
end

collect_latest_marginals(f, refs::AbstractArray) = collectLatest(map(f, refs))
function collect_latest_marginals(f, refs::GraphPPL.ResizableArray)
    _is_densely_assigned(refs) && return collectLatest(map(f, refs))
    indices = assigned_indices(refs)
    sources = [f(refs[I.I...]) for I in indices]
    dimensions = Val(ndims(refs))
    return collectLatest(
        Marginal, marginal_array_type(refs), sources,
        values -> collect_sparse(values, indices, dimensions),
    )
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
