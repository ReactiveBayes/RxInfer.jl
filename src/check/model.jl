# The model that the checks read, and what they read from its nodes.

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
        name in ARGUMENTS_WITHOUT_EFFECT_ON_CHECK || throw(ArgumentError("`check_model` and `check_loops` do not know the argument `$name`"))
    end
    options = apply_fallback(setwarn(convert(ReactiveMPInferenceOptions, options), false), fallback)
    plugins = inference_plugins(constraints, something(algorithm, Some(meta)), fallback_initialization(initialization, fallback), options)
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

# The checks read what the plugins of `infer` add to a model
function assert_inference_model(model::Model)
    isnothing(inference_options(model)) || return nothing
    throw(
        ArgumentError(
            "the model has no constraints and no inference backend. Use the arguments of `infer`, for example `check_model(model = …, data = …)`, or the model of a result, `check_model(result.model)`.",
        )
    )
end

node_statement(data) =
    GraphPPL.has_extra(data, :statement) ? GraphPPL.get_extra(data, :statement) : nothing

has_form_constraint(data) =
    GraphPPL.has_extra(data, :marginal_form_constraint) || GraphPPL.has_extra(data, :messages_form_constraint)

# Whether inference already computed the posterior of a variable: then its prior is not the problem
function has_posterior(data)
    GraphPPL.has_extra(data, ReactiveMPExtraVariableKey) || return false
    marginal = Rocket.getrecent(ReactiveMP.get_stream_of_marginals(getvariable(data)))
    return !isnothing(marginal) && !ReactiveMP.is_initial(marginal)
end

is_node_of(fform, type) = fform isa Type && fform <: type
