export KeepEach, KeepLast
export infer, @algorithm

"""
    @algorithm begin
        f(x, y) -> DeltaApproximation(method = Unscented())
        NormalMixture() -> NormalMixtureVMP()
    end

The algorithm each node of a model runs under, selected by the node's function and its
variables: the value that picks a node's rules and carries their parameters, such as a Delta
node's approximation method. Pass it to `infer` as `algorithm`. A single node takes one in the
model, `x ~ Node(…) where { algorithm = … }`. See the manual's *Algorithm specification*.
"""
macro algorithm(body)
    return esc(GraphPPL.meta_macro_interior(body))
end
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

## Logging utilities

struct InferenceLoggedDataEntry
    name
    type
    size
    elsize
end

# Very safe by default, logging should not crash if we don't know how to parse the data entry
log_data_entry(data) =
    InferenceLoggedDataEntry(:unknown, :unknown, :unknown, :unknown)
log_data_entry(data::Pair) = log_data_entry(first(data), last(data))

log_data_entry(name::Union{Symbol, String}, data) =
    log_data_entry(name, Base.IteratorSize(data), data)
log_data_entry(name::Union{Symbol, String}, _, data) =
    InferenceLoggedDataEntry(name, typeof(data), :unknown, :unknown)
log_data_entry(name::Union{Symbol, String}, ::Base.HasShape{0}, data) =
    InferenceLoggedDataEntry(name, typeof(data), (), ())
log_data_entry(name::Union{Symbol, String}, ::Base.HasShape, data) =
    InferenceLoggedDataEntry(
    name,
    typeof(data),
    log_data_entry_size(data),
    isempty(data) ? () : log_data_entry_size(first(data)),
)

log_data_entry_size(data) = log_data_entry_size(Base.IteratorSize(data), data)
log_data_entry_size(::Base.HasShape, data) = size(data)
log_data_entry_size(_, data) = ()

# Julia has `Base.HasLength` by default, which is quite bad because it fallbacks here
# for structures that has nothing to do with being iterators nor implement `length`,
# Better to be safe here and simply return :unknown
log_data_entry(name::Union{Symbol, String}, ::Base.HasLength, data) =
    InferenceLoggedDataEntry(name, typeof(data), :unknown, :unknown)

# Very safe by default, logging should not crash if we don't know how to parse the data entry
log_data_entries(data) = :unknown

log_data_entries(data::Union{NamedTuple, Dict}) =
    log_data_entries_from_pairs(pairs(data))
log_data_entries_from_pairs(pairs) =
    collect(Iterators.map(log_data_entry, pairs))

function Base.show(io::IO, entry::InferenceLoggedDataEntry)
    return print(
        io,
        "data: ",
        entry.name,
        " (type=",
        entry.type,
        ", size=",
        entry.size,
        ", elsize=",
        entry.elsize,
        ")",
    )
end

struct InferenceLoggedDictNTEntries
    base_type::Symbol
    entries::Vector{InferenceLoggedDataEntry}
end

# Very safe by default, logging should not crash if we don't know how to parse the dict/nt entry
log_dictnt_entries(data) = string(typeof(data))

log_dictnt_entries(data::Dict) =
    InferenceLoggedDictNTEntries(:Dict, log_data_entries(data))
log_dictnt_entries(data::NamedTuple) =
    InferenceLoggedDictNTEntries(:NamedTuple, log_data_entries(data))

function Base.show(io::IO, entry::InferenceLoggedDictNTEntries)
    entries_str = join(map(e -> "$(e.name)::$(e.type)", entry.entries), ", ")
    return print(io, entry.base_type, ": ", entries_str)
end

function summarize_invokes(io::IO, ::Val{:inference}, invokes; n_last = 5)
    # Count unique models
    unique_models = length(
        unique(get(i.context, :model_name, nothing) for i in invokes)
    )

    println(io, "\nInference specific:")
    println(io, "  Unique models: $unique_models")

    # Show last N invokes in a table format
    return if !isempty(invokes)
        println(
            io,
            "\nLast $n_last invokes, use `n_last` keyword argument to see more or less.",
        )
        println(
            io,
            "*  Note that benchmarking with `BenchmarkTools` or similar will pollute the session with test invokes.",
        )
        println(
            io,
            "   It is advised to explicitly pass `session = nothing` when benchmarking code involving the `infer` function.",
        )

        println(io, "\nLegend:")
        println(io, "  ✓ - Present/Success   ✗ - Absent/Failure   ⚠ - Error")

        # Prepare data for the table
        last_invokes = collect(
            Iterators.take(Iterators.reverse(invokes), n_last)
        )
        data = Matrix{String}(undef, length(last_invokes), 9)

        for (i, invoke) in enumerate(last_invokes)
            # Basic info
            invoke_id = string(invoke.id)[1:8] * "..."
            status = invoke.status === :success ? "✓" : "✗"
            duration = round(
                Dates.value(
                    Dates.Millisecond(
                        invoke.execution_end - invoke.execution_start
                    ),
                );
                digits = 2,
            )
            model = get(invoke.context, :model_name, nothing)
            model = model === nothing ? "N/A" : string(model)

            # Features present
            has_constraints = haskey(invoke.context, :constraints) ? "✓" : "✗"
            has_meta = haskey(invoke.context, :meta) ? "✓" : "✗"
            has_init = haskey(invoke.context, :initialization) ? "✓" : "✗"

            # Data info
            data_entries = get(invoke.context, :data, nothing)
            data_str =
            if data_entries isa Vector{InferenceLoggedDataEntry} &&
                    !isempty(data_entries)
                join(map(e -> string(e.name), data_entries), ",")
            else
                "N/A"
            end

            # Error info if present
            error_str = get(invoke.context, :error, "")
            error_str = isempty(error_str) ? "" : "⚠"

            data[i, 1] = invoke_id
            data[i, 2] = status
            data[i, 3] = "$(duration)ms"
            data[i, 4] = model
            data[i, 5] = has_constraints
            data[i, 6] = has_meta
            data[i, 7] = has_init
            data[i, 8] = data_str
            data[i, 9] = error_str
        end

        column_labels = [
            "ID",
            "Status",
            "Duration",
            "Model",
            "Cstr",
            "Meta",
            "Init",
            "Data",
            "Error",
        ]
        summarize_invokes_pretty_table(
            summarize_invokes,
            io,
            data;
            column_labels = column_labels,
            maximum_data_column_widths = [12, 6, 10, 25, 6, 6, 6, 20, 6],
            line_breaks = true,
        )
    end
end

# This will be overridden in the `PrettyTablesExt.jl` if `PrettyTables.jl` is installed
function summarize_invokes_pretty_table(f::Any, io::IO, data; kwargs...)
    print(
        io,
        "\n !! PrettyTables.jl is not installed, skipping the pretty table output.       !! \n !! Install the `PrettyTables.jl` package to see the nicely formatted output. !! \n",
    )
    println(io)
    if haskey(kwargs, :column_labels)
        println(io, kwargs[:column_labels])
    end
    print(io, data)
    return println(io)
end

## Extra error handling

const preference_inference_error_hint = @load_preference(
    "inference_error_hint", true
)

"""
    disable_inference_error_hint!()

Disable error hints that are shown when an error occurs during inference.

The change requires a Julia session restart to take effect. When disabled, only the raw error will be shown
without additional context or suggestions.

See also: [`enable_inference_error_hint!`](@ref), [`infer`](@ref)
"""
function disable_inference_error_hint!()
    @set_preferences!("inference_error_hint" => false)
    return @info "Inference error hints are disabled. Restart Julia session for the change to take effect."
end

"""
    enable_inference_error_hint!()

Enable error hints that are shown when an error occurs during inference.

The change requires a Julia session restart to take effect. When enabled, errors during the inference call will include:
- Links to relevant documentation
- Common solutions and troubleshooting steps  
- Information about where to get help

See also: [`disable_inference_error_hint!`](@ref), [`infer`](@ref)
"""
function enable_inference_error_hint!()
    @set_preferences!("inference_error_hint" => true)
    return @info "Inference error hints are enabled. Restart Julia session for the change to take effect."
end

function inference_process_error(
        error; rethrow = true, disable_inference_error_hint = false
    )
    if error isa StackOverflowError
        @error """
        Stack overflow error detected during inference. This can happen with large model graphs 
        due to recursive message updates.

        Possible solution:
        Try using the `limit_stack_depth` inference option. If this does not resolve the issue,
        please open a GitHub issue at https://github.com/ReactiveBayes/RxInfer.jl/issues and we'll help investigate.

        For more details:
        • Stack overflow guide: https://docs.rxinfer.com/stable/manuals/sharpbits/stack-overflow-inference/
        • See `infer` function docs for options
        """
    end
    if error isa MessagePassingRulesBase.RuleNotFoundError &&
            !disable_inference_error_hint
        @error """
        No message passing rule fits a node of the model: the error below names the node, what it
        was asked to compute, and why each of its rules does not fit.

        The inputs a rule receives follow from the model's `@constraints`, and the rules a node has
        from the packages loaded (RxInfer loads the standard nodes, Delta, AR, DiscreteTransition,
        GCV, GaussianCoupling and SoftDot; another node needs its package, such as
        `using PolyaMessagePassingRules`). Every node without rules can be approximated with one
        keyword, such as `infer(...; fallback = LocalLaplace())`. The Rule Not Found
        guide explains the options: https://docs.rxinfer.com/stable/manuals/sharpbits/rule-not-found/
        """
    end
    if preference_inference_error_hint && !disable_inference_error_hint
        @error """
        We encountered an error during inference, here are some helpful resources to get you back on track:

        1. Check our Sharp bits documentation which covers common issues:
        https://docs.rxinfer.com/stable/manuals/sharpbits/overview/
        2. Browse our existing discussions - your question may already be answered:
        https://github.com/ReactiveBayes/RxInfer.jl/discussions
        3. Take inspiration from our set of examples:
        https://examples.rxinfer.com/

        Still stuck? We'd love to help! You can:
        - Start a discussion for questions and help. Feedback and questions from new users are also welcome! If you are stuck, please reach out and we will solve it together.
        https://github.com/ReactiveBayes/RxInfer.jl/discussions
        - Report a bug or request a feature:
        https://github.com/ReactiveBayes/RxInfer.jl/issues
        - (Optional) Share your session data with `RxInfer.share_session_data()` to help us better understand the issue
        https://docs.rxinfer.com/stable/manuals/telemetry/

        Note that we use GitHub discussions not just for technical questions! We welcome all kinds of discussions,
        whether you're new to Bayesian inference, have questions about use cases, or just want to share your experience.

        To help us help you, please include:
        - A minimal example that reproduces the issue
        - The complete error message and stack trace
        - (Optional) If you shared your session data, please include the session ID in the issue

        Use `RxInfer.disable_inference_error_hint!()` to disable this message permanently (requires Julia session restart).
        Use `infer(..., disable_inference_error_hint = true)` to disable this message for a specific inference run.
        """
        # This normally is turned off, but is enabled on CI in order to catch
        # bad examples or failing tests that print this error
        # The tests that fail intentionally must use the `disable_inference_error_hint` option set to true
        if get(ENV, "THROW_ON_INFERENCE_ERROR_HINT", "false") === "true"
            Base.error("Inference error hint has been displayed.")
        end
    end
    if rethrow
        Base.rethrow(error)
    end
    return error, catch_backtrace()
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

function available_callbacks end
function available_events end

function check_available_callbacks(
        warn, callbacks, ::Val{AvailableCallbacks}
    ) where {AvailableCallbacks}
    return if warn && !isnothing(callbacks)
        _check_available_callback_keys(warn, callbacks, AvailableCallbacks)
    end
end

# For NamedTuples and Dicts we can check the keys against the available callbacks
function _check_available_callback_keys(
        warn, callbacks::Union{NamedTuple, Dict}, available_callbacks
    )
    for key in keys(callbacks)
        if key ∉ available_callbacks
            @warn "Unknown callback specification: $(key). Available callbacks: $(available_callbacks). Set `warn = false` to suppress this warning."
        end
    end
    return
end

# For arbitrary callback structures (custom structs, etc.) we skip the key check
# since they use `ReactiveMP.handle_event` dispatch instead
function _check_available_callback_keys(warn, callbacks, available_callbacks)
    return nothing
end

function check_available_events(
        warn, events::Nothing, ::Val{AvailableEvents}
    ) where {AvailableEvents}
    # If `events` is nothing, we don't need to check anything
    return nothing
end

function check_available_events(
        warn, events::Val{Events}, ::Val{AvailableEvents}
    ) where {Events, AvailableEvents}
    return if warn && !isnothing(events)
        for key in Events
            if key ∉ AvailableEvents
                @warn "Unknown event type: $(key). Available events: $(AvailableEvents). Set `warn = false` to suppress this warning."
            end
        end
    end
end

include("batch.jl")
include("autoupdates.jl")
include("streaming.jl")

# The callbacks the user gave: the keyword, or else `options = (callbacks = …,)`.
function given_callbacks(callbacks, options, warn)
    in_options = if options isa NamedTuple && haskey(options, :callbacks)
        options.callbacks
    else
        nothing
    end
    if warn && !isnothing(callbacks) && !isnothing(in_options)
        @warn "Both `callbacks = ...` and `options = (callbacks = ..., )` specify a value for the `callbacks`. Ignoring the `options` setting. Set `warn = false` to suppress this warning."
    end
    return isnothing(callbacks) ? in_options : callbacks
end

options_without_callbacks(options::NamedTuple) =
    Base.structdiff(options, NamedTuple{(:callbacks,)})
options_without_callbacks(options) = options

# The callbacks `infer` runs with: the user's, merged with the benchmark, trace and report
# callbacks when those are enabled.
function infer_callbacks(callbacks, benchmark, trace, report = false, fallback = nothing)
    recorded = record_scheme!(inference_report(report), fallback)
    if !isnothing(recorded)
        callbacks = merge_callbacks(callbacks, RxInferReportCallbacks(recorded))
    end
    if benchmark
        callbacks = merge_callbacks(callbacks, RxInferBenchmarkCallbacks())
    end
    if trace !== false
        callbacks = merge_callbacks(
            callbacks,
            if trace === true
                RxInferTraceCallbacks()
            else
                RxInferTraceCallbacks(trace)
            end,
        )
    end
    return callbacks
end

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
function infer(;
        model = nothing,
        data = nothing,
        datastream = nothing, # streamline specific
        autoupdates = nothing, # streamline specific
        initialization = nothing,
        fallback = nothing,
        initmessages = nothing, # removed, the error is thrown below for easier migration
        initmarginals = nothing, # removed, the error is thrown below for easier migration
        constraints = nothing,
        algorithm = nothing,
        meta = nothing, # deprecated, the algorithm's old name
        options = nothing,
        returnvars = nothing,
        predictvars = nothing, # batch specific
        historyvars = nothing, # streamline specific
        keephistory = nothing, # streamline specific
        iterations = nothing,
        free_energy = false,
        free_energy_diagnostics = DefaultObjectiveDiagnosticChecks,
        allow_node_contraction = false,
        showprogress = false, # batch specific
        catch_exception = false, # batch specific
        disable_inference_error_hint = false, # batch specific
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

    return with_session(session, :inference) do invoke
        append_invoke_context(invoke) do ctx
            ctx[:model_name] = string(GraphPPL.getmodel(model))
            ctx[:model] = GraphPPL.getsource(model)
            ctx[:data] = log_data_entries(data)

            !isnothing(datastream) &&
                (ctx[:datastream_type] = eltype(datastream))
            !isnothing(constraints) &&
                (ctx[:constraints] = GraphPPL.source_code(constraints))
            !isnothing(meta) && (ctx[:meta] = GraphPPL.source_code(meta))
            !isnothing(autoupdates) && (ctx[:autoupdates] = repr(autoupdates))
            !isnothing(initialization) &&
                (ctx[:initialization] = repr(initialization))
            !isnothing(fallback) && (ctx[:fallback] = repr(fallback))
            ctx[:returnvars] = log_dictnt_entries(returnvars)
            ctx[:predictvars] = log_dictnt_entries(predictvars)
            ctx[:historyvars] = log_dictnt_entries(historyvars)
            !isnothing(keephistory) && (ctx[:keephistory] = keephistory)

            ctx[:iterations] = iterations
            ctx[:free_energy] = free_energy
            ctx[:allow_node_contraction] = allow_node_contraction
            ctx[:showprogress] = showprogress
            ctx[:catch_exception] = catch_exception

            ctx[:callbacks] = log_dictnt_entries(_callbacks)
            ctx[:annotations] = log_dictnt_entries(annotations)
            ctx[:options] = log_dictnt_entries(options)
        end

        if isnothing(autoupdates)
            check_available_callbacks(
                warn, _callbacks, available_callbacks(batch_inference)
            )
            check_available_events(
                warn, events, available_events(batch_inference)
            )
            batch_inference(;
                model = model,
                data = data,
                initialization = initialization,
                fallback = fallback,
                constraints = constraints,
                meta = meta,
                options = _options,
                returnvars = returnvars,
                predictvars = predictvars,
                iterations = iterations,
                free_energy = free_energy,
                free_energy_diagnostics = free_energy_diagnostics,
                allow_node_contraction = allow_node_contraction,
                showprogress = showprogress,
                callbacks = _callbacks,
                annotations = annotations,
                logscales = logscales,
                postprocess = postprocess,
                warn = warn,
                catch_exception = catch_exception,
                disable_inference_error_hint = disable_inference_error_hint,
            )
        else
            check_available_callbacks(
                warn, _callbacks, available_callbacks(streaming_inference)
            )
            check_available_events(
                warn, events, available_events(streaming_inference)
            )
            streaming_inference(;
                model = model,
                data = data,
                datastream = datastream,
                autoupdates = autoupdates,
                initialization = initialization,
                fallback = fallback,
                constraints = constraints,
                meta = meta,
                options = _options,
                returnvars = returnvars,
                historyvars = historyvars,
                keephistory = keephistory,
                iterations = iterations,
                free_energy = free_energy,
                free_energy_diagnostics = free_energy_diagnostics,
                allow_node_contraction = allow_node_contraction,
                autostart = autostart,
                callbacks = _callbacks,
                annotations = annotations,
                logscales = logscales,
                postprocess = postprocess,
                warn = warn,
                events = events,
                uselock = uselock,
            )
        end
    end
end
