# The callbacks and events of `infer`: the checks of their names, and the callbacks that `infer` adds.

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
