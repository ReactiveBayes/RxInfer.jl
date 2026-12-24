module RxInfer

using Reexport

# The engine, the rule system a model's nodes are declared with, the node packages RxInfer
# loads by default (the standard nodes with Probit, the Delta node, which `:=` with any function
# creates, AR, DiscreteTransition, GCV, GaussianCoupling and SoftDot), and the approximations.
# The other node packages (ContinuousTransition, Pólya, BIFM, Flow) are loaded by the models that
# use them.
@reexport using ReactiveMP,
    MessagePassingRulesBase,
    StandardMessagePassingRules,
    DeltaMessagePassingRules,
    AutoregressiveMessagePassingRules,
    DiscreteTransitionMessagePassingRules,
    GCVMessagePassingRules,
    GaussianCouplingMessagePassingRules,
    SoftDotMessagePassingRules,
    MessagePassingRulesApproximations,
    GraphPPL,
    Rocket,
    Distributions,
    ExponentialFamily,
    BayesBase,
    FastCholesky

using Compat: @compat

# Not exported, part of the API: the fallback schemes' parts, the inference report's queries and
# the initialization strategies' interface
@compat public FallbackScheme, SitePolicy, NaturalGradientSitePolicy, fallback_site, cavity_free_energy
export check_model, check_loops, visualize_model
export NonConjugatePriorError, MissingFactorizationError, MissingInitializationError
@compat public ModelCheck, ModelIssue, ModelLoops, ModelLoop
@compat public diagnostics, depends_on_approximation, InitializationStrategy, initial_marginal, with_specification

include("helpers.jl")
include("rocket.jl")
include("session.jl")
include("telemetry.jl")

include("score/actor.jl")
include("score/diagnostics.jl")

include("model/model.jl")
include("model/graphppl.jl")
include("model/plugins/reactivemp_inference.jl")
include("model/plugins/reactivemp_free_energy.jl")
include("model/plugins/reactivemp_force_marginal_computation_plugin.jl")
include("model/plugins/initialization_plugin.jl")
include("model/plugins/initialization_strategy.jl")

include("constraints/form/form_ensure_supported.jl")
include("constraints/form/form_fixed_marginal.jl")
include("constraints/form/form_point_mass.jl")
include("constraints/form/form_sample_list.jl")
include("constraints/form/form_projection.jl")

include("fallback/schemes.jl")
include("fallback/propagation.jl")

include("callbacks/events.jl")
include("callbacks/benchmark.jl")
include("callbacks/trace.jl")
include("callbacks/perfetto.jl")
include("callbacks/stop_early.jl")

include("report/report.jl")
include("report/tables.jl")
include("report/approximations.jl")
include("report/diagnostics.jl")
include("report/timings.jl")

include("inference/postprocess.jl")
include("inference/inference.jl")
include("model/visualization.jl")

include("check/text.jl")
include("check/model.jl")
include("check/conjugacy.jl")
include("check/factorization.jl")
include("check/dependencies.jl")
include("check/loops.jl")
include("check/check.jl")

include("errors/hints.jl")
include("errors/explain.jl")
include("errors/removed_names.jl")
include("precompile.jl")

_isprecompiling() = ccall(:jl_generating_output, Cint, ()) == 1

function __init__()
    Base.Experimental.register_error_hint(
        removed_name_error_hint, UndefVarError
    )
    return if !_isprecompiling()
        if RxInfer.preference_enable_session_logging
            default_session = create_session()
            RxInfer.set_default_session!(default_session)
        end

        if RxInfer.preference_enable_using_rxinfer_telemetry
            log_using_rxinfer()
        end
    end
end

end
