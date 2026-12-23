import MessagePassingRulesBase

# What every message and marginal of an activated model waits for, and the loops among them.
#
# The structure of the model is not sufficient: the constraints change the inputs of a rule, and a node or its algorithm can declare its
# own inputs (`@define_dependencies`). ReactiveMP resolves all of that for each interface, so this file asks ReactiveMP.

# One message or marginal
struct Quantity
    kind::Symbol                                # :message_to_factor, :message_to_variable, :product, :marginal, or :joint
    variables::Vector{VariableNodeLabel}
    factor::Union{Nothing, FactorNodeLabel}
end

struct DependencyGraph
    quantities::Vector{Quantity}
    inputs::Vector{Vector{Int}}     # the quantities that each quantity waits for
    given::BitVector                # has a value before the first update
    never::BitVector                # has no value ever: the message of a variable with one connection
end

function dependency_graph(model::Model)
    quantities, inputs, given, never = Quantity[], Vector{Int}[], BitVector(), BitVector()
    index = IdDict{Any, Int}()      # the number of each stream; data and constants have no number, they always have a value
    label_of = IdDict{Any, VariableNodeLabel}()
    function add!(stream, quantity)
        push!(quantities, quantity)
        push!(inputs, Int[])
        push!(given, false)
        push!(never, false)
        isnothing(stream) || (index[stream] = length(quantities))
        return length(quantities)
    end
    for label in get_variables(model)
        data = get_variable_data(model, label)
        is_random(data) || continue
        variable = getvariable(data)
        label_of[variable] = label
        incoming = [add!(stream, Quantity(:message_to_variable, [label], nothing)) for stream in variable.input_messages]
        # The message to a factor needs all incoming messages but one. As in the engine, the products from the left and from the right
        # are shared: `before[i]` needs the messages 1 to i, and `after[i]` needs the messages from i.
        before, after = copy(incoming), copy(incoming)
        for i in 2:(length(incoming) - 1)
            before[i] = add!(nothing, Quantity(:product, [label], nothing))
            append!(inputs[before[i]], (before[i - 1], incoming[i]))
        end
        for i in (length(incoming) - 1):-1:2
            after[i] = add!(nothing, Quantity(:product, [label], nothing))
            append!(inputs[after[i]], (incoming[i], after[i + 1]))
        end
        for (i, stream) in enumerate(variable.output_messages)
            k = add!(stream, Quantity(:message_to_factor, [label], nothing))
            i > 1 && push!(inputs[k], before[i - 1])
            i < length(incoming) && push!(inputs[k], after[i + 1])
            never[k] = length(incoming) == 1
            given[k] = has_extra(data, InitMsgExtraKey)
        end
        k = add!(variable.marginal, Quantity(:marginal, [label], nothing))
        append!(inputs[k], incoming)
        given[k] = has_extra(data, InitMarExtraKey)
    end
    nodes = [(label, get_extra(get_factor_data(model, label), ReactiveMPExtraFactorNodeKey)) for label in get_factors(model)]
    streams_of(sources, stream) = (index[s] for s in map(stream, sources) if haskey(index, s))
    for (label, node) in nodes, (k, cluster) in enumerate(ReactiveMP.get_node_local_marginals(ReactiveMP.getlocalclusters(node)))
        ReactiveMP.isjoint(cluster) || continue
        members = [ReactiveMP.getinterface(node, i) for i in ReactiveMP.getfactorization(ReactiveMP.getlocalclusters(node), k)]
        labels = VariableNodeLabel[label_of[v] for v in map(ReactiveMP.getvariable, members) if haskey(label_of, v)]
        add!(ReactiveMP.get_stream_of_marginals(cluster), Quantity(:joint, labels, label))
    end
    for (label, node) in nodes
        clusters = ReactiveMP.getlocalclusters(node)
        marginals = ReactiveMP.get_node_local_marginals(clusters)
        interfaces = ReactiveMP.getinterfaces(node)
        deterministic = ReactiveMP.isdeterministic(ReactiveMP.sdtype(node))
        # The joint marginals, as `ReactiveMP.activate_cluster!`
        for (c, cluster) in enumerate(marginals)
            ReactiveMP.isjoint(cluster) || continue
            k = index[ReactiveMP.get_stream_of_marginals(cluster)]
            members = deterministic ? collect(interfaces) : [ReactiveMP.getinterface(node, i) for i in ReactiveMP.getfactorization(clusters, c)]
            append!(inputs[k], streams_of(members, ReactiveMP.get_stream_of_inbound_messages))
            deterministic || append!(inputs[k], streams_of([marginals[i] for i in eachindex(marginals) if i != c], ReactiveMP.get_stream_of_marginals))
        end
        # The messages, with the inputs that the constraints, the node, and its algorithm give
        fform = ReactiveMP.functionalform(node)
        algorithm = something(node_algorithm(model, label), MessagePassingRulesBase.default_algorithm(fform))
        spec = MessagePassingRulesBase.dependencies_spec(fform, algorithm)
        initial = Symbol[first(message) for message in MessagePassingRulesBase.initial_messages(fform)]
        statement_messages = get_extra(get_factor_data(model, label), ReactiveMPExtraInitialMessagesKey, nothing)
        isnothing(statement_messages) || append!(initial, keys(statement_messages))
        for (i, interface) in enumerate(interfaces)
            haskey(label_of, ReactiveMP.getvariable(interface)) || continue
            (_, messages), (_, sources) = ReactiveMP.resolve_dependencies(node, spec, i, interface)
            k = index[ReactiveMP.get_stream_of_outbound_messages(interface)]
            quantities[k] = Quantity(:message_to_variable, quantities[k].variables, label)
            append!(inputs[k], streams_of(messages, ReactiveMP.get_stream_of_inbound_messages))
            append!(inputs[k], streams_of(sources, ReactiveMP.get_stream_of_marginals))
            j = index[ReactiveMP.get_stream_of_inbound_messages(interface)]
            quantities[j] = Quantity(:message_to_factor, quantities[j].variables, label)
            # A message that the node declares, or that the statement gives (`where { initial_messages = … }`)
            given[j] |= ReactiveMP.name(interface) in initial
        end
    end
    return DependencyGraph(quantities, inputs, given, never)
end

# The quantities that can get a value if the quantities in `given` have one
function computable(graph::DependencyGraph, given = graph.given)
    users = [Int[] for _ in graph.inputs]
    foreach(k -> foreach(i -> push!(users[i], k), graph.inputs[k]), eachindex(graph.inputs))
    waiting = map(length, graph.inputs)
    done = given .| ((waiting .== 0) .& .!graph.never)
    queue = findall(done)
    while !isempty(queue)
        for k in users[pop!(queue)]
            waiting[k] -= 1
            waiting[k] == 0 && !done[k] && !graph.never[k] && (done[k] = true; push!(queue, k))
        end
    end
    return done
end

# The part of the graph with the quantities in `component`, without the inputs from outside
function restrict(graph::DependencyGraph, component)
    position = Dict(k => i for (i, k) in enumerate(component))
    inputs = [[position[i] for i in graph.inputs[k] if haskey(position, i)] for k in component]
    return DependencyGraph(graph.quantities[component], inputs, graph.given[component], graph.never[component])
end

# The strongly connected components with more than one quantity (Tarjan, without recursion)
function cycles(graph::DependencyGraph)
    n = length(graph.inputs)
    number, low, active = zeros(Int, n), zeros(Int, n), falses(n)
    stack, found, counter = Int[], Vector{Int}[], 0
    for root in 1:n
        number[root] == 0 || continue
        work = [(root, 1)]
        while !isempty(work)
            v, i = pop!(work)
            if i == 1
                number[v] = low[v] = (counter += 1)
                push!(stack, v)
                active[v] = true
            end
            descended = false
            while i <= length(graph.inputs[v])
                w = graph.inputs[v][i]
                i += 1
                if number[w] == 0
                    push!(work, (v, i), (w, 1))
                    descended = true
                    break
                elseif active[w]
                    low[v] = min(low[v], number[w])
                end
            end
            descended && continue
            if low[v] == number[v]
                component = Int[]
                while true
                    w = pop!(stack)
                    active[w] = false
                    push!(component, w)
                    w == v && break
                end
                length(component) > 1 && push!(found, component)
            end
            isempty(work) || (low[first(last(work))] = min(low[first(last(work))], low[v]))
        end
    end
    return found
end
