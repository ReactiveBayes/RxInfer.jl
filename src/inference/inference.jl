export KeepEach, KeepLast
export infer

export InferenceResult
export RxInferenceEngine, RxInferenceEvent

using Preferences

import DataStructures: CircularBuffer
import GraphPPL: ModelGenerator, create_model

import ReactiveMP: israndom, isdata, isconst
import BayesBase: CountingReal
import ReactiveMP: Event, event_name

import ProgressMeter

"Instructs the inference engine to keep each marginal update for all intermediate iterations."
struct KeepEach end

"Instructs the inference engine to keep only the last marginal update and disregard intermediate updates."
struct KeepLast end

marginal_eltype(::AbstractArray) = Marginal
marginal_eltype(::GraphPPL.ResizableArray) = Union{Missing, Marginal}

make_actor(::Any, ::KeepEach) = keep(Marginal)
make_actor(x::AbstractArray, ::KeepEach) = keep(Array{marginal_eltype(x), ndims(x)})

make_actor(::Any, ::KeepEach, capacity::Integer) =
    circularkeep(Marginal, capacity)
make_actor(x::AbstractArray, ::KeepEach, capacity::Integer) =
    circularkeep(Array{marginal_eltype(x), ndims(x)}, capacity)

make_actor(::Any, ::KeepLast) = storage(Marginal)
make_actor(x::AbstractArray, ::KeepLast) = buffer(marginal_eltype(x), size(x))

make_actor(::Any, ::KeepLast, capacity::Integer) = storage(Marginal)
make_actor(x::AbstractArray, ::KeepLast, capacity::Integer) =
    buffer(marginal_eltype(x), size(x))

## Inference ensure update

import Rocket: Actor, on_next!, on_error!, on_complete!, tap

# We can use `MarginalHasBeenUpdated` both as an actor within the `ensure_update` operator
mutable struct MarginalHasBeenUpdated <: Actor{Any}
    updated::Bool
end

reset_updated!(updated::MarginalHasBeenUpdated) = updated.updated = false
set_updated!(updated::MarginalHasBeenUpdated) = updated.updated = true

Rocket.on_next!(updated::MarginalHasBeenUpdated, anything) = set_updated!(updated)
Rocket.on_error!(updated::MarginalHasBeenUpdated, err) = begin end
Rocket.on_complete!(updated::MarginalHasBeenUpdated) = begin end

# This creates a `tap` operator that will set the `updated` flag to true.
# Later on we check flags and `unset!` them after the `new_observation!` procedure
ensure_update(
    model::ProbabilisticModel,
    callbacks,
    variable_name::Symbol,
    updated::MarginalHasBeenUpdated,
) = tap() do update
    set_updated!(updated)
    invoke_callback(
        callbacks, OnMarginalUpdateEvent(model, variable_name, update)
    )
end

# A free-energy stream that reports each value to the callbacks as an `OnFreeEnergyUpdateEvent`,
# or the stream itself when they do not listen to it.
function report_free_energy(stream, model, callbacks)
    ReactiveMP.listens(callbacks, OnFreeEnergyUpdateEvent) || return stream
    return stream |> tap(
        (value) ->
        invoke_callback(callbacks, OnFreeEnergyUpdateEvent(model, value)),
    )
end

function check_and_reset_updated!(updates)
    return if all((v) -> v.updated, values(updates))
        foreach(reset_updated!, values(updates))
    else
        not_updated = filter((pair) -> !last(pair).updated, updates)
        names = join(keys(not_updated), ", ")
        error(
            """
            Variables [ $(names) ] have not been updated after an update event. Their posteriors were never computed.
            If the model has `constraints`, first try to start from the priors: `infer(...; initialization = FromPriors(), iterations = 10)`.
            A rule runs only when all its inputs have arrived, so something these variables depend on never did. The usual causes:
            - a loop in the graph, or a variational factorisation from `@constraints`: the rules wait for each other until a message or
              a marginal is given to start from. A loop of belief propagation needs a message, `μ(x) = …` in `@initialization`,
              passed as the `initialization` keyword of `infer`. A variational factorisation needs marginals, `q(x) = …`, which
              `initialization = FromPriors()` sets from every variable's prior, or `FromPriors(@initialization begin … end)` for
              the ones a block leaves out. The `fallback` schemes already start from `FromPriors()`;
            - a node that has no rule for the inputs it receives: if the loop is started, the error names the rule.
            See the documentation: https://docs.rxinfer.com/stable/manuals/inference/initialization/
            """,
        )
    end
end

function inference_check_itertype(::Symbol, ::Union{Nothing, Tuple, Vector})
    # This function checks if the second argument is of type `Nothing`, `Tuple` or `Vector`.
    # Does nothing if true, throws an error otherwise (see the second method below)
    return nothing
end

function inference_check_itertype(keyword::Symbol, ::T) where {T}
    error(
        """
        Keyword argument `$(keyword)` expects either `Tuple` or `Vector` as an input, but a value of type `$(T)` has been used.
        If you specify a `Tuple` with a single entry - make sure you put a trailing comma at the end, e.g. `(something, )`.
        Note: Julia's parser interprets `(something)` and `(something, )` differently.
            The first expression simply ignores the parentheses around `something`.
            The second expression defines a `Tuple` with `something` as its first (and last) entry.
        """,
    )
end

function infer_check_dicttype(
        ::Symbol,
        ::Union{
            Nothing, NamedTuple, Dict, GraphPPL.VarDict, RxInferBenchmarkCallbacks,
        },
    )
    # This function checks if the second argument is of type `Nothing`, `NamedTuple`, `Dict` or `VarDict`.
    # Does nothing if true, throws an error otherwise (see the second method below)
    return nothing
end

function infer_check_dicttype(keyword::Symbol, ::T) where {T}
    error(
        """
        Keyword argument `$(keyword)` expects either `Dict` or `NamedTuple` as an input, but a value of type `$(T)` has been used.
        If you specify a `NamedTuple` with a single entry - make sure you put a trailing comma at the end, e.g. `(x = something, )`.
        Note: Julia's parser interprets `(x = something)` and `(x = something, )` differently.
            The first expression defines (or **overwrites!**) the local/global variable named `x` with `something` as its content.
            The second expression defines a `NamedTuple` with `x` as a key and `something` as a value.
        """,
    )
end

# Only a container whose element type admits `missing` can hold one, and no other is iterated: its
# elements may be expensive to visit, or unreadable, as for arrays traced by a compiler
inference_check_dataismissing(d) =
    ismissing(d) || (Missing <: eltype(d) && any(ismissing, d))

# Return NamedTuple for predictions
inference_fill_predictions(s::Symbol, d::AbstractArray) =
    NamedTuple{Tuple([s])}([repeat([missing], length(d))])
inference_fill_predictions(s::Symbol, d::DataVariable) =
    NamedTuple{Tuple([s])}([missing])

# RxInfer uses and extends ReactiveMP's callback functionality
# Custom callback handlers should implement `ReactiveMP.handle_event` for the events they want to handle
# `invoke_callback` dispatches to `handle_event` and always returns the event itself
import ReactiveMP: invoke_callback, handle_event, merge_callbacks

unwrap_free_energy_option(option::Bool) = (option, Real)
unwrap_free_energy_option(option::Type{T}) where {T <: Real} = (true, T)

include("logging.jl")
include("callbacks.jl")
include("batch.jl")
include("autoupdates.jl")
include("streaming.jl")

"""
    infer(
        model; 
        data = nothing,
        datastream = nothing,
        autoupdates = nothing,
        initialization = nothing,
        fallback = nothing,
        constraints = nothing,
        meta = nothing,
        options = nothing,
        returnvars = nothing, 
        predictvars = nothing, 
        historyvars = nothing,
        keephistory = nothing,
        iterations = nothing,
        free_energy = false,
        free_energy_diagnostics = DefaultObjectiveDiagnosticChecks,
        showprogress = false,
        callbacks = nothing,
        annotations = nothing,
        logscales = nothing,
        postprocess = nothing,
        warn = true,
        events = nothing,
        uselock = false,
        autostart = true,
        catch_exception = false,
        benchmark = false,
        trace = false,
        report = false,
        session = RxInfer.default_session()
    )

This function provides a generic way to perform probabilistic inference for batch/static and streamline/online scenarios.
Returns either an [`InferenceResult`](@ref) (batch setting) or [`RxInferenceEngine`](@ref) (streamline setting) based on the parameters used.

!!! note
    Before using this function, you may want to review common issues and solutions in the Sharp bits of RxInfer section of the documentation.

## Arguments

Check the official documentation for more information about some of the arguments. 

- `model`: specifies a model generator, required
- `data`: `NamedTuple` or `Dict` with data, required (or `datastream` or `predictvars`)
- `datastream`: A stream of `NamedTuple` with data, required (or `data`)
- `autoupdates = nothing`: auto-updates specification, required for streamline inference, see [`@autoupdates`](@ref)
- `initialization = nothing`: initialization specification object, optional, see [`@initialization`](@ref), or a strategy, such as [`FromPriors`](@ref), that initializes the variables a specification leaves out
- `fallback = nothing`: optional, a [`RxInfer.FallbackScheme`](@ref) that approximates the model wherever it has no exact rules: [`LocalLaplace`](@ref), [`LaplacePropagation`](@ref), [`ExpectationPropagation`](@ref) or [`NaturalGradientPropagation`](@ref). The scheme sets the rule fallback, the default form constraint, the expectation backend, the initialization strategy and, for the three schemes with sites, the site policy; values set in `options` or `initialization` take precedence. See [Choosing a scheme](@ref inference-undefinedrules-schemes)
- `constraints = nothing`: constraints specification object, or an alias such as `MeanField`, optional, see `@constraints`
- `algorithm = nothing`: the algorithm specification, which algorithm each node runs under, optional, may be required for some models, see [`@algorithm`](@ref)
- `meta = nothing`: deprecated, the old name of `algorithm`; a `@meta` specification is still accepted as one
- `options = nothing`: model creation options, optional, see [`ReactiveMPInferenceOptions`](@ref)
- `returnvars = nothing`: return structure info, optional, defaults to return everything at each iteration
- `predictvars = nothing`: return structure info, optional (exclusive for batch inference)
- `historyvars = nothing`: history structure info, optional, defaults to no history (exclusive for streamline inference)
- `keephistory = nothing`: history buffer size, defaults to empty buffer (exclusive for streamline inference)
- `iterations = nothing`: number of iterations, optional, defaults to `nothing`, the inference engine does not distinguish between variational message passing, loopy belief propagation, or expectation propagation iterations. See [Early stopping](@ref manual-inference-early-stopping) for an opt-in callback example, which implements early stopping.
- `free_energy = false`: compute the Bethe free energy, optional, defaults to false. Can be passed a floating point type, e.g. `Float64`, for better efficiency, but disables automatic differentiation packages, such as ForwardDiff.jl
- `free_energy_diagnostics = DefaultObjectiveDiagnosticChecks`: free energy diagnostic checks, optional, by default checks for possible `NaN`s and `Inf`s. `nothing` disables all checks.
- `showprogress = false`: show a progress bar, optional, defaults to false (exclusive for batch inference)
- `catch_exception`: specifies whether exceptions during the inference procedure should be caught, optional, defaults to false (exclusive for batch inference)
- `callbacks = nothing`: inference cycle callbacks, optional. Can be a `NamedTuple`, `Dict`, or any custom structure that implements `ReactiveMP.handle_event`. See [Callbacks](@ref manual-inference-callbacks) for a comprehensive overview, [Benchmark callbacks](@ref manual-inference-benchmark-callbacks) for performance analysis, [Trace callbacks](@ref manual-inference-trace-callbacks) for event tracing, and [Early stopping](@ref manual-inference-early-stopping) for an opt-in callback example.
- `annotations = nothing`: a tuple of annotation processors that attach extra information to messages and marginals during inference, such as `InputArgumentsAnnotations()`. When annotations are enabled, the inference results preserve the `Marginal` wrapper type so that annotation data remains accessible via `ReactiveMP.getannotations`. See `ReactiveMP.jl` documentation for available annotation types and how to implement custom annotation processors.
- `logscales = nothing`: whether messages and marginals carry log scales, the log of the constant a rule's result leaves out; `true` enables them, as `options = (logscales = true,)` does. The `Mixture` node needs them, and a posterior's log scale, `getlogscale(result.posteriors[:x])`, is the log evidence of a model inferred exactly by belief propagation, useful for Bayes factors and model comparison. The inference results then preserve the `Marginal` wrapper, which carries the log scale.
- `postprocess = nothing`: inference results postprocessing step, optional. By default, uses [`UnpackMarginalPostprocess`](@ref) when neither `annotations` nor `logscales` is enabled (strips the `Marginal` wrapper), and [`NoopPostprocess`](@ref) otherwise (preserves the wrapper). See [Inference results postprocessing](@ref user-guide-inference-postprocess) for details on implementing custom strategies.
- `events = nothing`: inference cycle events, optional (exclusive for streamline inference)
- `uselock = false`: specifies whether to use a lock structure for the inference; if set to `true`, uses `Base.Threads.SpinLock`. Accepts a custom `AbstractLock`. (exclusive for streamline inference)
- `autostart = true`: specifies whether to call `RxInfer.start` on the created engine automatically or not (exclusive for streamline inference)
- `warn = true`: controls inference warnings and optional GraphPPL and RxInfer warnings during model construction
- `benchmark = false`: when set to `true`, automatically merges a [`RxInferBenchmarkCallbacks`](@ref) instance with the user-provided `callbacks`. The benchmark results are accessible via `result.model.metadata[:benchmark]`. See [Benchmark callbacks](@ref manual-inference-benchmark-callbacks).
- `trace = false`: when set to `true`, automatically merges a [`RxInferTraceCallbacks`](@ref) instance with the user-provided `callbacks`. Can also be a `Tuple` of `Symbol`s to trace only specific event types (e.g., `trace = (:before_iteration, :after_iteration)`). The trace results are accessible via `result.model.metadata[:trace]`. See [Trace callbacks](@ref manual-inference-trace-callbacks).
- `report = false`: when set to `true`, records an [`InferenceReport`](@ref) of the inference, available as `result.report`. `result.report.approximations` says which posteriors were approximated and how, which nodes used exact rules and which used the rule fallback, and which parts are likely to be inaccurate ([`RxInfer.diagnostics`](@ref)); `result.report.timings` shows where the time went. Can also be a `Tuple` of the sections to record, such as `report = (:approximations,)`. See [What was approximated: the inference report](@ref user-guide-inference-report).
- `session = RxInfer.default_session()`: current logging session for the RxInfer invokes, see `Session` for more details, pass `nothing` to disable logging

## Error hints

By default, RxInfer provides helpful error hints with documentation links, solutions, and troubleshooting guidance.

Use `RxInfer.disable_inference_error_hint!()` to disable error hints or `RxInfer.enable_inference_error_hint!()` to enable them.
Note that changes to error hint settings require a Julia session restart to take effect.

See also: [`RxInfer.disable_inference_error_hint!`](@ref), [`RxInfer.enable_inference_error_hint!`](@ref)

"""
Base.@nospecializeinfer function infer(;
        @nospecialize(model = nothing),
        @nospecialize(data = nothing),
        @nospecialize(datastream = nothing), # streamline specific
        @nospecialize(autoupdates = nothing), # streamline specific
        @nospecialize(initialization = nothing),
        @nospecialize(fallback = nothing),
        initmessages = nothing, # removed, the error is thrown below for easier migration
        initmarginals = nothing, # removed, the error is thrown below for easier migration
        @nospecialize(constraints = nothing),
        @nospecialize(algorithm = nothing),
        @nospecialize(meta = nothing), # deprecated, the algorithm's old name
        @nospecialize(options = nothing),
        @nospecialize(returnvars = nothing),
        @nospecialize(predictvars = nothing), # batch specific
        @nospecialize(historyvars = nothing), # streamline specific
        keephistory = nothing, # streamline specific
        iterations = nothing,
        free_energy = false,
        free_energy_diagnostics = DefaultObjectiveDiagnosticChecks,
        allow_node_contraction = false,
        showprogress = false, # batch specific
        catch_exception = false, # batch specific
        disable_inference_error_hint = false,
        callbacks = nothing,
        annotations = nothing,
        logscales = nothing,
        postprocess = nothing,
        events = nothing, # streamline specific
        uselock = false, # streamline  specific
        autostart = true, # streamline specific
        warn = true,
        benchmark = false,
        trace = false,
        report = false,
        session = RxInfer.default_session(),
    )
    # v6's `meta` is the node's algorithm now, and its old name stays for one release. The
    # alias can be removed safely in a later release, `algorithm` superseding it, with the
    # `where { meta = … }` one in the ReactiveMP inference plugin.
    if !isnothing(meta)
        !isnothing(algorithm) && error(
            "`infer` was given both `algorithm` and `meta`; `meta` is the algorithm's deprecated name, so give only `algorithm`.",
        )
        Base.depwarn(
            "`infer(; meta = …)` is deprecated: a node's meta is its algorithm in ReactiveMP v7, so write `infer(; algorithm = @algorithm(…))`.",
            :infer;
            force = true,
        )
        algorithm = meta
    end
    meta = algorithm
    if isnothing(model)
        error(
            "The `model` keyword argument is required for the `infer` function."
        )
    elseif !isa(model, GraphPPL.ModelGenerator)
        error(
            "The `model` keyword argument takes a model created by calling a `@model` function with its arguments, such as `model = coin_model(n = 10)`; got `$(model)` of type `$(typeof(model))`." *
                (
                if model isa Function
                    " If `$(model)` is the `@model` function, call it with its arguments."
                else
                    ""
                end
            ),
        )
    elseif !isnothing(data) && !isnothing(datastream)
        error(
            """`data` and `datastream` keyword arguments cannot be used together. """,
        )
    elseif isnothing(data) && isnothing(predictvars) && isnothing(datastream)
        error(
            """One of the keyword arguments `data` or `predictvars` or `datastream` must be specified""",
        )
    elseif !isnothing(initmessages) || !isnothing(initmarginals)
        error(
            """`initmessages` and `initmarginals` keyword arguments have been deprecated and removed. Use the `@initialization` macro and the `initialization` keyword instead.""",
        )
    end

    infer_check_dicttype(:data, data)
    check_fallback_scheme(fallback)

    # The callbacks are given as the keyword or in `options`, the keyword winning. Either way they are
    # one handler, which RxInfer's events and the engine's both reach, with the benchmark and trace
    # callbacks merged into it; `options` is passed on without them.
    # A single assignment: the callbacks are captured below, and a reassigned captured variable is boxed
    _callbacks = infer_callbacks(
        given_callbacks(callbacks, options, warn), benchmark, trace, report, fallback
    )
    _options = options_without_callbacks(options)

    # The arguments that every inference function takes. Their types are different for each model, so the
    # fields have the type `Any`: the code below is compiled one time, not for each new model.
    arguments = untyped(
        (;
            model, data, initialization, fallback, constraints, meta, options = _options, returnvars, iterations, free_energy,
            free_energy_diagnostics, allow_node_contraction, callbacks = _callbacks, annotations, logscales, postprocess, warn, disable_inference_error_hint,
        ),
    )
    batch_arguments = untyped((; predictvars, showprogress, catch_exception))
    streaming_arguments = untyped((; datastream, autoupdates, historyvars, keephistory, autostart, events, uselock))
    given_options = Ref{Any}(options)

    return with_session(session, :inference) do invoke
        append_invoke_context(invoke) do ctx
            log_inference_arguments!(ctx, arguments, batch_arguments, streaming_arguments, given_options[])
        end

        if isnothing(streaming_arguments.autoupdates)
            check_available_callbacks(
                arguments.warn, arguments.callbacks, available_callbacks(batch_inference)
            )
            check_available_events(
                arguments.warn, streaming_arguments.events, available_events(batch_inference)
            )
            batch_inference(; arguments..., batch_arguments...)
        else
            check_available_callbacks(
                arguments.warn, arguments.callbacks, available_callbacks(streaming_inference)
            )
            check_available_events(
                arguments.warn, streaming_arguments.events, available_events(streaming_inference)
            )
            streaming_inference(; arguments..., streaming_arguments...)
        end
    end
end

# The same named tuple with fields of the type `Any`
untyped(arguments::NamedTuple{names}) where {names} =
    NamedTuple{names, NTuple{length(names), Any}}(values(arguments))
