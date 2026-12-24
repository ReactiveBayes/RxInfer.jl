# What `infer` does with an error: an error that explains the mistake in the model, or the original error with a hint.

function inference_process_error(
        error; rethrow = true, disable_inference_error_hint = false, model = nothing
    )
    show_hint = preference_inference_error_hint && !disable_inference_error_hint
    explained = show_hint ? explain_error(error, catch_backtrace(), model) : error
    if explained !== error
        # The error has the complete explanation
        rethrow && Base.rethrow(explained)
        return explained, catch_backtrace()
    end
    hint = inference_error_hint(error)
    # The advice for a stack overflow is always shown
    if error isa StackOverflowError || (!isnothing(hint) && !disable_inference_error_hint)
        @error hint
    end
    if show_hint
        isnothing(hint) && @error GENERAL_INFERENCE_ERROR_HINT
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

# The errors that a wrong prior, a missing factorization, or a missing initial value gives. Other errors, for example of a callback or of
# the data, have another cause, so they stay as they are.
is_inference_failure(::ReactiveMP.RuleNotFoundError, backtrace) = true
is_inference_failure(error::ErrorException, backtrace) =
    occursin("undefined functional form", error.msg) || occursin("have not been updated", error.msg) || failed_in_rule(backtrace)
is_inference_failure(error, backtrace) = failed_in_rule(backtrace)

# Whether a rule or a product of the packages threw the error, without code of the user or a callback between them
function failed_in_rule(backtrace)
    engine = joinpath(pkgdir(ReactiveMP), "src", "")
    outside = (joinpath(engine, "callbacks.jl"), joinpath(engine, "variables", "data.jl"))
    for frame in stacktrace(backtrace)
        file = String(frame.file)
        frame.func in (:invoke_callback, :new_observation!) && return false
        startswith(file, engine) && return !(file in outside)
        isabspath(file) && !is_package_file(file) && return false
    end
    return false
end

is_package_file(file) =
    occursin(joinpath("share", "julia", ""), file) || any(depot -> startswith(file, joinpath(depot, "packages", "")), DEPOT_PATH) ||
    any(package -> startswith(file, joinpath(pkgdir(package), "src", "")), (RxInfer, GraphPPL, ReactiveMP, BayesBase, ExponentialFamily))

# The error to throw for `error`: with the statements of the model if a prior is the likely cause
explain_error(error, backtrace, ::Nothing) = error
explain_error(error::Union{InterruptException, StackOverflowError, OutOfMemoryError}, backtrace, model) = error
function explain_error(error, backtrace, model)
    # An explanation must not hide the original error, so a failure in the search gives the original error
    return try
        is_inference_failure(error, backtrace) || return error
        pairs = nonconjugate_pairs(model)
        isempty(pairs) || return NonConjugatePriorError(pairs, error)
        clusters = joint_clusters(model)
        isempty(clusters) || return MissingFactorizationError(clusters, error)
        # The exact search for a loop without a start, only for the error that such a loop gives
        occursin("have not been updated", sprint(showerror, error)) || return error
        waiting = filter(needs_initialization, check_loops(model).loops)
        isempty(waiting) ? error : MissingInitializationError(waiting, error)
    catch failure
        failure isa InterruptException && rethrow()
        error
    end
end
