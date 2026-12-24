# Conjugate priors: which prior fits which parameter of a node. When inference fails, `infer` compares the
# model with this table and names the statements of a prior that does not fit.
#
# The pairs come from https://en.wikipedia.org/wiki/Conjugate_prior#Table_of_conjugate_distributions, without the
# pairs that have no rules in RxInfer (such as the binomial and the exponential likelihood). The tests run inference
# with the `example` of each entry.

"One parameter of a likelihood node, with the priors that are conjugate to it."
struct ConjugatePrior
    likelihood::Type
    interface::Symbol
    role::String                    # what the parameter is, in words
    priors::Tuple                   # the nodes that are conjugate priors; empty if RxInfer has no rule
    example::String                 # a prior to copy; `k` and `d` are the number of categories and dimensions
    # The same likelihood with another parameter: how to write it, and the priors that fit it
    alternative::Union{Nothing, Pair{String, Tuple}}
end

const NORMAL_PRIORS = (NormalMeanVariance, NormalMeanPrecision, NormalWeightedMeanPrecision)
const MVNORMAL_PRIORS = (MvNormalMeanCovariance, MvNormalMeanPrecision, MvNormalWeightedMeanPrecision)
const GAMMA_PRIORS = (GammaShapeRate, Gamma)

const CONJUGATE_PRIORS = ConjugatePrior[
    ConjugatePrior(Bernoulli, :p, "the probability", (Beta, Uniform), "Beta(1.0, 1.0)", nothing),
    ConjugatePrior(Categorical, :p, "the probability vector", (Dirichlet,), "Dirichlet(ones(k))", nothing),
    ConjugatePrior(DiscreteTransition, :a, "the transition matrix", (DirichletCollection,), "DirichletCollection(ones(k, k))", nothing),
    ConjugatePrior(Poisson, :l, "the rate", GAMMA_PRIORS, "Gamma(shape = 1.0, rate = 1.0)", nothing),
    ConjugatePrior(NormalMeanVariance, :μ, "the mean", NORMAL_PRIORS, "Normal(mean = 0.0, variance = 100.0)", nothing),
    ConjugatePrior(NormalMeanPrecision, :μ, "the mean", NORMAL_PRIORS, "Normal(mean = 0.0, variance = 100.0)", nothing),
    ConjugatePrior(
        NormalMeanVariance, :v, "the variance", (InverseGamma,), "InverseGamma(2.0, 1.0)",
        "Normal(mean = …, precision = …)" => GAMMA_PRIORS,
    ),
    ConjugatePrior(
        NormalMeanPrecision, :τ, "the precision", GAMMA_PRIORS, "Gamma(shape = 1.0, rate = 1.0)",
        "Normal(mean = …, variance = …)" => (InverseGamma,),
    ),
    ConjugatePrior(MvNormalMeanCovariance, :μ, "the mean", MVNORMAL_PRIORS, "MvNormal(mean = zeros(d), covariance = diageye(d))", nothing),
    ConjugatePrior(MvNormalMeanPrecision, :μ, "the mean", MVNORMAL_PRIORS, "MvNormal(mean = zeros(d), covariance = diageye(d))", nothing),
    ConjugatePrior(
        MvNormalMeanCovariance, :Σ, "the covariance", (InverseWishart,), "InverseWishart(d + 2, diageye(d))",
        "MvNormal(mean = …, precision = …)" => (Wishart,),
    ),
    ConjugatePrior(
        MvNormalMeanPrecision, :Λ, "the precision", (Wishart,), "Wishart(d + 1, diageye(d))",
        "MvNormal(mean = …, covariance = …)" => (InverseWishart,),
    ),
    ConjugatePrior(MvNormalMeanScalePrecision, :γ, "the scale of the precision", GAMMA_PRIORS, "Gamma(shape = 1.0, rate = 1.0)", nothing),
    ConjugatePrior(GammaShapeRate, :β, "the rate", GAMMA_PRIORS, "Gamma(shape = 1.0, rate = 1.0)", nothing),
    ConjugatePrior(Gamma, :θ, "the scale", (), "", "Gamma(shape = …, rate = …)" => GAMMA_PRIORS),
]

# The nodes that this file knows as priors. Another node, such as `+`, can give any message, so it is not a mistake.
const KNOWN_PRIORS = unique(
    Iterators.flatten(p.priors for p in CONJUGATE_PRIORS)
)

"A prior that does not fit a statement that uses its variable."
struct NonConjugatePair
    variable::String
    prior::Any
    prior_statement::Union{Nothing, GraphPPL.StatementInfo}
    likelihood_statement::Union{Nothing, GraphPPL.StatementInfo}
    entry::ConjugatePrior
    factors::Vector{GraphPPL.FactorNodeLabel} # the prior and the statement that uses it
end

# Whether the pair is a swap, such as `Gamma` and `InverseGamma`: the prior fits another parameter of the node
is_swap(pair::NonConjugatePair) =
    !isnothing(pair.entry.alternative) &&
    any(type -> is_node_of(pair.prior, type), last(pair.entry.alternative))

"""
    nonconjugate_pairs(model)

The priors of `model` that are not conjugate to a statement that uses them, by the table `RxInfer.CONJUGATE_PRIORS`.
A variable with a form constraint is not in the result.
"""
nonconjugate_pairs(model::ProbabilisticModel) = nonconjugate_pairs(getmodel(model))
function nonconjugate_pairs(model::GraphPPL.Model)
    pairs = Dict{Any, NonConjugatePair}()
    order = Any[]
    accepts = accepted_pairs(model)
    for variable in GraphPPL.get_variables(model)
        vdata = GraphPPL.get_variable_data(model, variable)
        GraphPPL.is_random(vdata) && !has_form_constraint(vdata) && !has_posterior(vdata) || continue
        factors = GraphPPL.factor_neighbors(model, variable)
        makers = filter(factor -> first(GraphPPL.variable_neighbors(model, factor)) == variable, collect(factors))
        for maker in makers
            mdata = GraphPPL.get_factor_data(model, maker)
            prior = GraphPPL.get_functional_form(mdata)
            any(type -> is_node_of(prior, type), KNOWN_PRIORS) || continue
            for factor in factors
                factor == maker && continue
                data = GraphPPL.get_factor_data(model, factor)
                interface = GraphPPL.get_name(GraphPPL.get_edge_data(model, variable, factor))
                at = findfirst(e -> e.interface === interface && is_node_of(GraphPPL.get_functional_form(data), e.likelihood), CONJUGATE_PRIORS)
                isnothing(at) && continue
                entry = CONJUGATE_PRIORS[at]
                any(type -> is_node_of(prior, type), entry.priors) && continue
                made, used = node_statement(mdata), node_statement(data)
                key = (made, used, interface, prior, isnothing(made) ? variable : nothing)
                haskey(pairs, key) && continue
                pair = NonConjugatePair(variable_text(vdata, made), prior, made, used, entry, [maker, factor])
                accepts(pair) && continue
                push!(order, key)
                pairs[key] = pair
            end
        end
    end
    return NonConjugatePair[pairs[key] for key in order]
end

# The pairs for which the options of the model configure an approximation. No `fallback` supports a Gamma or Wishart prior on a variance.
function accepted_pairs(model)
    options = inference_options(model)
    isnothing(options) && return _ -> false
    isnothing(getrulefallback(options)) && isnothing(getsite_policy(options)) || return pair -> !(is_swap(pair) && pair.entry.interface in (:v, :Σ))
    return _ -> !isnothing(getdefault_form_constraint(options))
end

"""
    NonConjugatePriorError(pairs, cause)

Inference failed, and the model has priors that are not conjugate to the statements that use them. `cause` is the
original error. With `infer(...; disable_inference_error_hint = true)` the original error is thrown instead.
"""
struct NonConjugatePriorError <: Exception
    pairs::Vector{NonConjugatePair}
    cause::Any
end

# A session keeps this text, so it has only the original error, not the model
Base.show(io::IO, error::NonConjugatePriorError) =
    print(io, "NonConjugatePriorError(", error.cause, ")")

function Base.showerror(io::IO, error::NonConjugatePriorError)
    n = length(error.pairs)
    println(io, "NonConjugatePriorError: inference failed, most likely because ", n == 1 ? "a prior does" : "$n priors do", " not fit the statement that uses it.")
    for pair in error.pairs
        entry, x = pair.entry, pair.variable
        code = (statement_text(pair.prior_statement), statement_text(pair.likelihood_statement))
        width = maximum(textwidth, code)
        println(io)
        println(io, "  ", rpad(code[1], width), "   ← the prior, ", location_text(pair.prior_statement))
        println(io, "  ", rpad(code[2], width), "   ← uses `", x, "` as ", entry.role, ", ", location_text(pair.likelihood_statement))
        println(io)
        likelihood = prior_name(entry.likelihood)
        if isempty(entry.priors)
            println(io, "  RxInfer has no exact rule for ", entry.role, " of `", likelihood, "`.")
        else
            println(io, "  The conjugate prior for ", entry.role, " of `", likelihood, "` is `", or_text(prior_name.(entry.priors)), "`, not `", prior_name(pair.prior), "`.")
        end
        println(io, "  What to try:")
        isempty(entry.priors) || println(io, "    • change the prior:  ", x, " ~ ", entry.example)
        if is_swap(pair)
            println(io, "    • ", isempty(entry.priors) ? "" : "or ", "keep the prior and change the parameter:  ", first(entry.alternative))
        elseif isempty(entry.priors)
            println(io, "    • use another parameter:  ", first(entry.alternative), " with a `", or_text(prior_name.(last(entry.alternative))), "` prior")
        end
    end
    # The approximations fail for most swaps, so the message does not promise them there
    others = filter(pair -> !is_swap(pair) || isempty(pair.entry.priors), error.pairs)
    if advanced_hints_enabled() && !isempty(others)
        println(io, "\n  Advanced: a prior does not have to be conjugate if you accept an approximation (not every pair works).")
        println(io, "    • infer(...; fallback = NaturalGradientPropagation(), iterations = 10)")
        println(io, "    • a form constraint in `@constraints`, such as `q(", first(split(first(others).variable, '[')), ") :: ProjectedTo(", prior_name(first(others).prior), ")` from ExponentialFamilyProjection")
    end
    println(io, "\n  Guide: https://docs.rxinfer.com/stable/manuals/sharpbits/non-conjugate-prior/")
    return print(io, "  The original error (`err.cause`): ", short_message(error.cause))
end
