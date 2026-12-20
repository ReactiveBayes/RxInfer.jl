import DeltaMessagePassingRules: LaplaceForm, laplace_form, VariationalForm, variational_form, MomentForm, moment_form

# DeltaMessagePassingRules' `LaplaceForm`, `VariationalForm` and `MomentForm` as form constraints.
# Their projections, `laplace_form`, `variational_form` and `moment_form`, report the log of the
# product's normalizer (Laplace's approximation of it, the evidence lower bound, or the moments'
# quadrature), which completes the log scale of a product whose normalizer was unknown. Each
# variable's context keeps the last mode, where the next projection starts.

const ProjectionForm = Union{LaplaceForm, VariationalForm, MomentForm}

ReactiveMP.default_form_check_strategy(::ProjectionForm) = FormConstraintCheckLast()
ReactiveMP.default_prod_constraint(::ProjectionForm) = GenericProd()

# How the last projection went, for the approximation report, is kept field by field and put
# together by `form_outcome`, which only the report calls: as one `NamedTuple` in a field of any
# type, it was copied to the heap at every product, including each that needed no projection.
mutable struct ProjectionFormContext
    previous::Any
    projected::Bool
    method::Symbol
    logZ::Any
    converged::Bool
    iterations::Int
end

ReactiveMP.prepare_context(::ProjectionForm) = ProjectionFormContext(nothing, false, :none, nothing, true, 0)

project(form::LaplaceForm, density, previous) = laplace_form(form, density, previous)
project(form::VariationalForm, density, previous) = variational_form(form, density, previous)
project(form::MomentForm, density, previous) = moment_form(form, density, previous)

function ReactiveMP.constrain_form_logscale(form::ProjectionForm, context::ProjectionFormContext, density)
    result = project(form, density, context.previous)
    isnothing(result.logZ) || (context.previous = result.mode)
    context.projected = true
    context.method = result.method
    context.logZ = result.logZ
    context.converged = result.converged
    context.iterations = result.iterations
    return result.distribution, result.logZ
end

form_outcome(::ProjectionForm, context::ProjectionFormContext, distribution, result) =
    context.projected ? (; context.method, context.logZ, context.converged, context.iterations) : nothing

ReactiveMP.constrain_form(form::ProjectionForm, context::ProjectionFormContext, density) =
    first(ReactiveMP.constrain_form_logscale(form, context, density))
