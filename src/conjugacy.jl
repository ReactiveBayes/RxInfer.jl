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

is_node_of(fform, type) = fform isa Type && fform <: type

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

has_form_constraint(data) =
    GraphPPL.has_extra(data, :marginal_form_constraint) || GraphPPL.has_extra(data, :messages_form_constraint)

node_statement(data) =
    GraphPPL.has_extra(data, :statement) ? GraphPPL.get_extra(data, :statement) : nothing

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

# Whether inference already computed the posterior of a variable: then its prior is not the problem
function has_posterior(data)
    GraphPPL.has_extra(data, ReactiveMPExtraVariableKey) || return false
    marginal = Rocket.getrecent(ReactiveMP.get_stream_of_marginals(getvariable(data)))
    return !isnothing(marginal) && !ReactiveMP.is_initial(marginal)
end

inference_options(model::GraphPPL.Model) = inference_options(GraphPPL.get_plugins(model))
function inference_options(plugins::GraphPPL.PluginsCollection)
    at = findfirst(plugin -> plugin isa ReactiveMPInferencePlugin, collect(plugins))
    return isnothing(at) ? nothing : getoptions(collect(plugins)[at])
end

# The pairs for which the options of the model configure an approximation. No `fallback` supports a Gamma or Wishart prior on a variance.
function accepted_pairs(model)
    options = inference_options(model)
    isnothing(options) && return _ -> false
    isnothing(getrulefallback(options)) && isnothing(getsite_policy(options)) || return pair -> !(is_swap(pair) && pair.entry.interface in (:v, :Σ))
    return _ -> !isnothing(getdefault_form_constraint(options))
end

# The variable as the statement has it, or its name
variable_text(data, ::Nothing) = string(GraphPPL.get_name(data))
variable_text(data, statement) = String(first(split(statement.code, r"\s*(\.~|~|:=)"; limit = 2)))

"""
    NonConjugatePriorError(pairs, cause)

Inference failed, and the model has priors that are not conjugate to the statements that use them. `cause` is the
original error. With `infer(...; disable_inference_error_hint = true)` the original error is thrown instead.
"""
struct NonConjugatePriorError <: Exception
    pairs::Vector{NonConjugatePair}
    cause::Any
end

"""
    advanced_hints_enabled()

Whether error messages also give the options for a model without a conjugate prior: approximations and form constraints.
Set the environment variable `RXINFER_ADVANCED_HINTS` to `false` to hide them, for example in a course.
"""
advanced_hints_enabled() = lowercase(get(ENV, "RXINFER_ADVANCED_HINTS", "true")) != "false"

statement_text(::Nothing) = "(unknown statement)"
statement_text(s) = s.code
location_text(::Nothing) = ""
location_text(s) = string("line ", s.line, " of `", s.model, "`")

prior_name(prior) = string(nameof(prior)) |> name -> replace(name, r"^(Mv)?(Normal|Gamma)(Mean|Weighted|Shape).*" => s"\1\2", "Fast" => "")
or_text(names) = join(unique(names), " or ")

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

# The second barrier after conjugacy: a node whose unknown variables stay joint. RxInfer splits data and constants from
# the cluster of a node, so `y ~ Normal(mean = 0.0, precision = τ)` works, but not the same statement with a random mean.

# The parameters that need a factorization from the other random variables of the node
const SCALE_PARAMETERS = (:v, :τ, :Σ, :Λ, :γ, :β, :a)

const FACTORIZATION_ADVICE = "constraints = MeanField(), initialization = FromPriors(), iterations = 10"

"A statement with random variables that stay joint, and that has no rule for them."
struct JointCluster
    statement::Union{Nothing, GraphPPL.StatementInfo}
    scale::Symbol           # the variable that has to be separate
    others::Vector{Symbol}  # the variables that are joint with it; `Symbol("")` is the result of an expression, such as `a + b`
    role::String
    nested::Bool            # in a submodel
    factor::GraphPPL.FactorNodeLabel
end

"""
    joint_clusters(model)

The statements of `model` in which a random variance, precision, or rate stays joint with another random variable.
RxInfer has no closed form for them. A factorization constraint separates the variables.
"""
joint_clusters(model::ProbabilisticModel) = joint_clusters(getmodel(model))
function joint_clusters(model::GraphPPL.Model)
    found = JointCluster[]
    for factor in GraphPPL.get_factors(model)
        data = GraphPPL.get_factor_data(model, factor)
        GraphPPL.has_extra(data, :factorization_constraint_indices) || continue
        fform = GraphPPL.get_functional_form(data)
        variables = GraphPPL.variable_neighbors(model, factor)
        for cluster in GraphPPL.get_extra(data, :factorization_constraint_indices)
            random = [k for k in cluster if GraphPPL.is_random(GraphPPL.get_variable_data(model, variables[k]))]
            length(random) > 1 || continue
            for k in random
                interface = GraphPPL.get_name(GraphPPL.get_edge_data(model, variables[k], factor))
                interface in SCALE_PARAMETERS || continue
                at = findfirst(e -> e.interface === interface && is_node_of(fform, e.likelihood), CONJUGATE_PRIORS)
                isnothing(at) && continue
                name(j) = (d = GraphPPL.get_variable_data(model, variables[j]); GraphPPL.is_anonymous(d) ? Symbol("") : GraphPPL.get_name(d))
                others = unique(name(j) for j in random if j != k)
                nested = !isnothing(GraphPPL.get_parent(GraphPPL.get_context(data)))
                joint = JointCluster(node_statement(data), name(k), others, CONJUGATE_PRIORS[at].role, nested, factor)
                any(c -> c.statement === joint.statement && c.scale === joint.scale && c.others == joint.others, found) || push!(found, joint)
            end
        end
    end
    return found
end

joint_names(c::JointCluster) = string(join((name === Symbol("") ? "an expression" : "`$name`" for name in c.others), ", "), " and `", c.scale, "`")

"""
    MissingFactorizationError(clusters, cause)

Inference failed, and the model has statements with random variables that stay joint, for example an unknown mean and an
unknown precision. The priors can all be conjugate. `cause` is the original error.
"""
struct MissingFactorizationError <: Exception
    clusters::Vector{JointCluster}
    cause::Any
end

# A session keeps this text, so it has only the original error, not the model
Base.show(io::IO, error::MissingFactorizationError) =
    print(io, "MissingFactorizationError(", error.cause, ")")

function Base.showerror(io::IO, error::MissingFactorizationError)
    println(io, "MissingFactorizationError: inference failed, most likely because variables of a statement need a factorization.")
    for c in error.clusters
        names = joint_names(c)
        println(io, "\n  ", statement_text(c.statement), "   ← ", names, " are unknown together, ", location_text(c.statement))
        println(io, "\n  Each prior can be conjugate, but the joint posterior of ", names, " has no closed form here.")
    end
    println(io, "\n  What to try: assume that the variables are independent in the posterior, and start from the priors:")
    println(io, "    infer(...; ", FACTORIZATION_ADVICE, ")")
    # A constraint on a variable of a submodel needs a block for the submodel
    if !any(c -> c.nested || c.scale in c.others || Symbol("") in c.others, error.clusters)
        println(io, "\n  Or separate only what is necessary, with the same `initialization` and `iterations`:")
        println(io, "    constraints = @constraints begin")
        for (scale, others) in unique((c.scale, c.others) for c in error.clusters)
            rest = join(others, ", ")
            println(io, "        q(", rest, ", ", scale, ") = q(", rest, ")q(", scale, ")")
        end
        println(io, "    end")
    end
    println(io, "\n  If inference then stops with another error, use `check_model` with the new arguments.")
    println(io, "\n  Guide: https://docs.rxinfer.com/stable/manuals/sharpbits/missing-factorization/")
    return print(io, "  The original error (`err.cause`): ", short_message(error.cause))
end

function short_message(cause)
    message = replace(sprint(showerror, cause), r"\s+" => " ")
    return length(message) > 160 ? string(first(message, 160), "…") : message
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
