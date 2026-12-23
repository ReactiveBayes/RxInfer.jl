# The loops of a model: which variables wait for each other, and which initial value starts them.

"""
    ModelLoop

Variables whose messages and marginals wait for each other. Fields:

- `variables`: the names of the variables;
- `labels`: their labels in the model, for the picture;
- `statements`: the statements that connect them;
- `started`: whether the initialization of the model starts the loop;
- `starts`: the initial values that start the loop, each sufficient alone, for example `"q(τ) = GammaShapeRate(1.0, 1.0)"`;
- `from_priors`: whether `initialization = FromPriors()` starts the loop;
- `count`: the number of equal loops, for example one for each element of an array.
"""
struct ModelLoop
    variables::Vector{String}
    labels::Vector{VariableNodeLabel}
    statements::Vector{GraphPPL.StatementInfo}
    started::Bool
    starts::Vector{String}
    from_priors::Bool
    count::Int
end

needs_initialization(loop::ModelLoop) = !loop.started

"""
    ModelLoops

The result of [`check_loops`](@ref). The field `loops` has a [`RxInfer.ModelLoop`](@ref) for each loop. It shows itself as a picture of
the model with the loops marked, and as text in the terminal.
"""
struct ModelLoops
    model::GraphPPL.Model
    loops::Vector{ModelLoop}
end

"""
    check_loops(model::ProbabilisticModel)
    check_loops(; model, data, constraints, initialization, ...)

Finds the variables that wait for each other during inference, and the initial values that start them. It does not run inference.

A loop does not always come from the structure of the model. The constraints and the rules of the nodes also decide what a message waits
for, so the check asks the inference engine for the inputs of each message and each marginal.

The method with keyword arguments takes the arguments of [`infer`](@ref). The other method takes a model, for example `result.model`.

See also [`check`](@ref), [`FromPriors`](@ref), [`@initialization`](@ref).
"""
check_loops(; kwargs...) = check_loops(model_to_check(; kwargs...))
check_loops(model::ProbabilisticModel) = check_loops(getmodel(model))

function check_loops(model::Model)
    graph = dependency_graph(model)
    done = computable(graph)
    loops = ModelLoop[]
    for component in cycles(graph)
        push!(loops, model_loop(model, graph, component, all(k -> done[k], component)))
    end
    # The messages go around a loop of the graph in two directions. Both directions are one loop.
    loops = combine_equal(join_directions, loop -> loop.labels, loops)
    # Equal loops, for example one for each element of an array, are one loop with a count
    loops = combine_equal(merge_loops, loop -> (loop.variables, loop.statements, loop.started, loop.starts), loops)
    return ModelLoops(model, sort!(loops; by = loop -> loop.started))
end

function combine_equal(combine, key, loops)
    result, positions = ModelLoop[], Dict{Any, Int}()
    for loop in loops
        at = get!(positions, key(loop), length(result) + 1)
        at > length(result) ? push!(result, loop) : (result[at] = combine(result[at], loop))
    end
    return result
end

join_directions(a::ModelLoop, b::ModelLoop) =
    ModelLoop(a.variables, a.labels, union(a.statements, b.statements), a.started && b.started, intersect(a.starts, b.starts), a.from_priors && b.from_priors, 1)
merge_loops(a::ModelLoop, b::ModelLoop) =
    ModelLoop(a.variables, vcat(a.labels, b.labels), a.statements, a.started, a.starts, a.from_priors && b.from_priors, a.count + b.count)

variable_name(model, label) = string(GraphPPL.get_name(get_variable_data(model, label)))
is_unnamed(model, label) = GraphPPL.is_anonymous(get_variable_data(model, label))

function model_loop(model, graph, component, started)
    labels = sort!(unique(label for k in component for label in graph.quantities[k].variables); by = GraphPPL.node_number)
    named = filter(label -> !is_unnamed(model, label), labels)
    names = unique(variable_name(model, label) for label in named)

    # Everything outside of the loop has a value in this test, because each loop is one problem
    inside = restrict(graph, component)
    starts_with(kind, selected) = all(computable(inside, inside.given .| map(q -> q.kind === kind && selected(only(q.variables)), inside.quantities)))
    starts = String[]
    for kind in (:marginal, :message_to_factor)
        # Messages are the second choice, because few users know them
        kind === :message_to_factor && !isempty(starts) && break
        for name in names
            starts_with(kind, label -> variable_name(model, label) == name) || continue
            push!(starts, string(kind === :marginal ? "q(" : "μ(", name, ") = ", initial_value_text(model, labels, name)))
        end
    end
    from_priors = starts_with(:marginal, _ -> true)

    # The statements that connect variables of the loop
    factors = Dict{FactorNodeLabel, Set{VariableNodeLabel}}()
    for k in component
        factor = graph.quantities[k].factor
        isnothing(factor) || union!(get!(Set{VariableNodeLabel}, factors, factor), graph.quantities[k].variables)
    end
    statements = GraphPPL.StatementInfo[]
    for label in sort!(collect(keys(factors)); by = GraphPPL.node_number)
        length(factors[label]) > 1 || continue
        statement = node_statement(get_factor_data(model, label))
        isnothing(statement) || statement in statements || push!(statements, statement)
    end
    return ModelLoop(names, labels, statements, started, starts, from_priors, 1)
end

# Code for the initial value of a variable: its prior, if the prior has only constants
function initial_value_text(model, labels, name)
    for label in labels
        variable_name(model, label) == name || continue
        factor = out_factor(model, label)
        isnothing(factor) && continue
        fform = GraphPPL.get_functional_form(get_factor_data(model, factor))
        fform isa Type || continue
        others = filter(v -> v != label, collect(variable_neighbors(model, factor)))
        all(v -> is_constant(get_variable_data(model, v)), others) || continue
        inputs = prior_inputs(model, factor)
        isnothing(inputs) || return string(nameof(fform), "(", join(map(repr, inputs), ", "), ")")
    end
    return "…"
end

function Base.show(io::IO, ::MIME"text/plain", result::ModelLoops)
    waiting = count(needs_initialization, result.loops)
    n = length(result.loops)
    n == 0 && return print(io, "No loops: inference of this model needs no initialization.")
    println(io, n == 1 ? "1 loop" : "$n loops", waiting == 0 ? ", and the initialization starts " * (n == 1 ? "it" : "all of them") : n == 1 ? ", without an initialization" : ", $waiting without an initialization")
    foreach(loop -> print_loop(io, loop), result.loops)
    waiting > 0 && print(io, "\n  Guide: ", LOOPS_GUIDE)
    return nothing
end

const LOOPS_GUIDE = "https://docs.rxinfer.com/stable/manuals/inference/check/"

function print_loop(io::IO, loop::ModelLoop)
    names = length(loop.variables) == 1 ? string("the values of `", only(loop.variables), "`") : string("`", join(loop.variables, "`, `"), "`")
    println(io, "\n  ", loop.started ? "✓ " : "✗ ", names, " wait for each other", loop.count > 1 ? " ($(loop.count) times)" : "")
    for statement in Iterators.take(loop.statements, 5)
        println(io, "      ", statement_text(statement), "   ", location_text(statement))
    end
    length(loop.statements) > 5 && println(io, "      and ", length(loop.statements) - 5, " more statements")
    loop.started && return
    println(io, "    ", loop.from_priors || !isempty(loop.starts) ? "One of these is sufficient to start:" : "No single initial value starts this loop. Try initial messages, `μ(x) = …`, for more than one variable.")
    loop.from_priors && println(io, "      initialization = FromPriors()")
    foreach(start -> println(io, "      initialization = @initialization(", start, ")"), loop.starts)
    return
end

function visualize(result::ModelLoops)
    view = visualize(result.model)
    for (i, loop) in enumerate(result.loops), label in loop.labels
        text = string("loop ", i, ": ", join(loop.variables, ", "), loop.started ? "" : ", needs an initialization")
        add_mark!(view, label, text; severity = loop.started ? :info : :warning)
    end
    return view
end

"""
    MissingInitializationError(loops, cause)

Inference failed, because variables wait for each other and nothing gives the first value. `loops` are the loops from
[`check_loops`](@ref), and `cause` is the original error.
"""
struct MissingInitializationError <: Exception
    loops::Vector{ModelLoop}
    cause::Any
end

# A session keeps this text, so it has only the original error, not the model
Base.show(io::IO, error::MissingInitializationError) =
    print(io, "MissingInitializationError(", error.cause, ")")

function Base.showerror(io::IO, error::MissingInitializationError)
    println(io, "MissingInitializationError: inference cannot start, because variables wait for each other.")
    foreach(loop -> print_loop(io, loop), error.loops)
    println(io, "\n  An initial value usually needs more than one iteration, for example `iterations = 10`.")
    println(io, "  `check_loops(; model, data, constraints)` shows the loops in a picture of the model.")
    println(io, "  Guide: ", LOOPS_GUIDE)
    return print(io, "  The original error (`err.cause`): ", short_message(error.cause))
end
