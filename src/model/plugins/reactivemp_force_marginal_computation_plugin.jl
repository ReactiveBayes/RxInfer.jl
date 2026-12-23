import ReactiveMP: getlocalclusters, get_stream_of_marginals

const ReactiveMPExtraMarginalStreamKey = GraphPPL.NodeDataExtraKey{
    :marginal_stream, Any,
}()

"""
A plugin for GraphPPL graph engine that forces the computation of marginal distributions for every node in the graph.
"""
struct ReactiveMPForceMarginalComputationPlugin end

GraphPPL.factor_fields(::Type{<:ReactiveMPForceMarginalComputationPlugin}) =
    @NamedTuple{marginal_stream::Any}

function GraphPPL.on_model!(
        ::ReactiveMPForceMarginalComputationPlugin, model::Model
    )
    for label in get_factors(model)
        node = get_factor_data(model, label)
        factornode = get_extra(node, ReactiveMPExtraFactorNodeKey)
        subscription = create_marginals_stream(factornode)
        set_extra!(node, ReactiveMPExtraMarginalStreamKey, subscription)
    end
    return nothing
end

function unsubscribe_marginals_streams!(model::Model)
    for label in get_factors(model)
        stream = get_extra(
            get_factor_data(model, label), ReactiveMPExtraMarginalStreamKey, nothing
        )
        isnothing(stream) || unsubscribe!(stream)
    end
    return nothing
end

# Subscribing to a node's local marginals computes them: a joint by the node's marginal rule, and
# a deterministic node's always has one, over its inputs.
function create_marginals_stream(node::ReactiveMP.AbstractFactorNode)
    localmarginals = ReactiveMP.get_node_local_marginals(getlocalclusters(node))
    stream = combineLatest(
        map(get_stream_of_marginals, localmarginals), PushNew()
    )
    return subscribe!(
        stream |> map(Nothing, (_) -> nothing),
        lambda(
            Nothing;
            on_next = (d) -> nothing,
            on_error = (e) -> throw(e),
            on_complete = () -> nothing,
        ),
    )
end
