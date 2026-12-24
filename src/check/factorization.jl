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
