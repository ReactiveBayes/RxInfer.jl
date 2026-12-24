# The advice that `infer` shows for an error, and the settings that hide it.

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

# The help for one kind of error: the text to show before the error, or `nothing` for an error without a special text.
inference_error_hint(error) = nothing
inference_error_hint(::StackOverflowError) = """
Stack overflow error detected during inference. This can happen with large model graphs
due to recursive message updates.

Possible solution:
Try using the `limit_stack_depth` inference option. If this does not resolve the issue,
please open a GitHub issue at https://github.com/ReactiveBayes/RxInfer.jl/issues and we'll help investigate.

For more details:
• Stack overflow guide: https://docs.rxinfer.com/stable/manuals/sharpbits/stack-overflow-inference/
• See `infer` function docs for options
"""
inference_error_hint(::MessagePassingRulesBase.RuleNotFoundError) = """
No message passing rule fits a node of the model: the error below names the node, what it
was asked to compute, and why each of its rules does not fit.

The inputs a rule receives follow from the model's `@constraints`, and the rules a node has
from the packages loaded (RxInfer loads the standard nodes, Delta, AR, DiscreteTransition,
GCV, GaussianCoupling and SoftDot; another node needs its package, such as
`using PolyaMessagePassingRules`). Every node without rules can be approximated with one
keyword, such as `infer(...; fallback = LocalLaplace())`. The Rule Not Found
guide explains the options: https://docs.rxinfer.com/stable/manuals/sharpbits/rule-not-found/
"""

const GENERAL_INFERENCE_ERROR_HINT = """
Inference failed. If the error below does not say what to do, these pages can help:
• Common problems: https://docs.rxinfer.com/stable/manuals/sharpbits/overview/
• Questions and answers: https://github.com/ReactiveBayes/RxInfer.jl/discussions
  New users are welcome. Please include a small example and the complete error message.
  `RxInfer.share_session_data()` can share your session, see https://docs.rxinfer.com/stable/manuals/telemetry/
Hide this message with `infer(...; disable_inference_error_hint = true)` or `RxInfer.disable_inference_error_hint!()`.
"""

"""
    advanced_hints_enabled()

Whether error messages also give the options for a model without a conjugate prior: approximations and form constraints.
Set the environment variable `RXINFER_ADVANCED_HINTS` to `false` to hide them, for example in a course.
"""
advanced_hints_enabled() = lowercase(get(ENV, "RXINFER_ADVANCED_HINTS", "true")) != "false"
