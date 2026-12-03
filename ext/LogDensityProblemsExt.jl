module LogDensityProblemsExt

using RxInfer
import LogDensityProblems
import RxInfer: GraphPPL, MessagePassingRulesBase, logdensity_model

# Only structure is encoded in these types. Numerical data remain runtime fields.
struct ParameterRef{I} end
struct ConstantRef{I} end
struct ResultRef{I} end

struct Operation{F, A}
    f::F
    args::A
end

struct KeywordFactor{Names, F}
    f::F
end
@inline (f::KeywordFactor{Names})(args...) where {Names} =
    f.f(; NamedTuple{Names}(args)...)

struct DistributionFactor{D} end
DistributionFactor(::Type{D}) where {D} = DistributionFactor{D}()
@inline (::DistributionFactor{D})(out, args...) where {D} = logpdf(D(args...), out)

struct FixedDistributionFactor{D}
    distribution::D
end
@inline (f::FixedDistributionFactor)(out) = logpdf(f.distribution, out)

struct GraphLogDensity{T, C, O, S}
    transforms::T
    constants::C
    operations::O
    scores::S
end

LogDensityProblems.dimension(p::GraphLogDensity) = length(p.transforms)
LogDensityProblems.capabilities(::Type{<:GraphLogDensity}) = LogDensityProblems.LogDensityOrder{0}()

reference_expr(::Type{ParameterRef{I}}) where {I} = Symbol(:p_, I)
reference_expr(::Type{ConstantRef{I}}) where {I} = :(problem.constants[$I])
reference_expr(::Type{ResultRef{I}}) where {I} = Symbol(:v_, I)
reference_expr(::Type{T}) where {T <: Tuple} = Expr(:tuple, map(reference_expr, fieldtypes(T))...)

# A static graph becomes a straight-line Julia program. There is no graph walk,
# dictionary lookup, interpreter, mutable workspace, or eval in the hot path.
@generated function LogDensityProblems.logdensity(
        problem::GraphLogDensity{T, C, O, S}, x::AbstractVector{<:Real}
    ) where {T, C, O, S}
    n = fieldcount(T)
    dimension_error = "expected $n parameters"
    body = Expr(:block, :(Base.require_one_based_indexing(x)),
        :(length(x) == $n || throw(DimensionMismatch($dimension_error))),
        :(lp = zero(float(eltype(x)))))
    for (i, transform) in enumerate(fieldtypes(T))
        p = Symbol(:p_, i)
        if transform === typeof(exp)
            push!(body.args, :($p = exp(x[$i])))
            push!(body.args, :(isfinite($p) && $p > 0 || return oftype(lp, -Inf)))
            push!(body.args, :(lp += x[$i]))
        else
            push!(body.args, :($p = x[$i]))
        end
    end
    for (i, operation) in enumerate(fieldtypes(O))
        args = map(reference_expr, fieldtypes(fieldtype(operation, :args)))
        value = Symbol(:v_, i)
        push!(body.args, :($value = problem.operations[$i].f($(args...))))
        push!(body.args, :($value isa Real || throw(ArgumentError("only scalar real node outputs are supported"))))
    end
    for ref in fieldtypes(S)
        push!(body.args, :(lp += $(reference_expr(ref))))
    end
    push!(body.args, :(return lp))
    return body
end

# GraphPPL represents interface groups as several edges with the same name and
# indices 1, 2, ... . Preserve their grouping for nodefunction keyword arguments.
function interfaces(properties)
    names = Symbol[]
    values = Any[]
    positions = Dict{Symbol, Int}()
    for (label, edge, _) in GraphPPL.neighbors(properties)
        name = GraphPPL.getname(edge)
        position = get(positions, name, 0)
        if iszero(position)
            push!(names, name)
            push!(values, isnothing(edge.index) ? label : GraphPPL.NodeLabel[])
            position = length(names)
            positions[name] = position
        end
        if !isnothing(edge.index)
            group = values[position]
            group isa Vector && edge.index == length(group) + 1 ||
                throw(ArgumentError("non-contiguous interface group $name"))
            push!(group, label)
        end
    end
    return names, map(v -> v isa Vector ? Tuple(v) : v, values)
end

positional_inputs(inputs) = Tuple(Iterators.flatten(v isa Tuple ? v : (v,) for v in inputs))

function logdensity_model(generator::GraphPPL.ModelGenerator;
        data = (;), parameters::Tuple, transforms::NamedTuple = (;))
    # No inference plugins: graph materialization must not require message rules
    # or initialize approximate beliefs just to evaluate a joint density.
    snapshot = deepcopy(NamedTuple(data))
    model = RxInfer.getmodel(RxInfer.create_model(generator | snapshot))
    return prepare(model, snapshot, parameters, transforms)
end

function prepare(model, data, parameters, transforms)
    all(p -> p isa Symbol, parameters) || throw(ArgumentError("parameters must be variable names"))
    length(unique(parameters)) == length(parameters) || throw(ArgumentError("duplicate parameter name"))
    parameter_names = Set(parameters)
    all(name -> name in parameter_names, keys(transforms)) || throw(ArgumentError("transform for an unknown parameter"))
    all(t -> t === identity || t === exp, transforms) || throw(ArgumentError("supported transforms are identity and exp"))

    refs = Dict{GraphPPL.NodeLabel, Any}()
    constants = Any[]
    operations = Any[]
    scores = Any[]
    scalar_transforms = Any[]
    producers = Dict{GraphPPL.NodeLabel, Any}()
    factors = Any[]
    randoms = Set{GraphPPL.NodeLabel}()
    fixed_values = Dict{GraphPPL.NodeLabel, Any}()
    function fixed_value(label)
        haskey(fixed_values, label) && return fixed_values[label]
        node = model[label]
        properties = GraphPPL.getproperties(node)
        value = GraphPPL.value(properties)
        if GraphPPL.is_data(properties)
            if isnothing(value)
                name = GraphPPL.getname(properties)
                GraphPPL.getcontext(node) === GraphPPL.getcontext(model) && haskey(data, name) ||
                    throw(ArgumentError("no supplied observation for $label"))
                index = GraphPPL.index(properties)
                value = isnothing(index) ? data[name] : index isa Tuple ? data[name][index...] : data[name][index]
            else
                f, args = value
                value = f(map(arg -> GraphPPL.is_nodelabel(arg) ? fixed_value(arg) : arg, args)...)
            end
        end
        value isa Real || throw(ArgumentError("data and constants must be scalar real values: $label"))
        return fixed_values[label] = deepcopy(value)
    end

    GraphPPL.variable_nodes(model) do label, node
        properties = GraphPPL.getproperties(node)
        if GraphPPL.is_random(properties)
            push!(randoms, label)
        else
            push!(constants, fixed_value(label))
            refs[label] = ConstantRef{length(constants)}()
        end
    end
    GraphPPL.factor_nodes(model) do label, node
        properties = GraphPPL.getproperties(node)
        f = GraphPPL.fform(properties)
        names, inputs = interfaces(properties)
        first(names) === :out || throw(ArgumentError("factor $label must have an out interface"))
        out = first(inputs)
        out isa GraphPPL.NodeLabel || throw(ArgumentError("vector-valued output at $label"))
        if GraphPPL.NodeBehaviour(model, f) isa GraphPPL.Deterministic
            haskey(producers, out) && throw(ArgumentError("multiple deterministic producers for $out"))
            haskey(refs, out) && throw(ArgumentError("deterministic observations are not supported: $out"))
            # Declared deterministic functions can have named scalar inputs
            # (multiplication uses A and in) or variadic groups (addition).
            args = positional_inputs(inputs[2:end])
            producers[out] = (deepcopy(f), args)
        else
            if f === Uninformative || f isa Uninformative
                # RxInfer's native flat factor is the multiplicative identity.
                # It contributes zero to the target, but its free variable still
                # has to be declared below and keeps its coordinate Jacobian.
                length(inputs) == 1 || throw(ArgumentError("unexpected inputs for Uninformative"))
                return
            end
            (f isa Type && f <: UnivariateDistribution) || f isa UnivariateDistribution ||
                throw(ArgumentError("only univariate distribution factors are supported: $f"))
            if (f isa Type && f <: DiscreteUnivariateDistribution) || f isa DiscreteUnivariateDistribution
                # A continuous LDP may have discrete observations. It must not
                # turn a discrete latent variable into a differentiable real.
                haskey(refs, out) || throw(ArgumentError("discrete factor $f requires an observed output"))
            end
            if applicable(MessagePassingRulesBase.nodefunction, f)
                fn = KeywordFactor{Tuple(names), typeof(MessagePassingRulesBase.nodefunction(f))}(MessagePassingRulesBase.nodefunction(f))
                push!(factors, (fn, Tuple(inputs)))
            elseif f isa Distribution
                length(inputs) == 1 || throw(ArgumentError("unexpected inputs for fixed distribution $f"))
                push!(factors, (FixedDistributionFactor(deepcopy(f)), (out,)))
            else
                # GraphPPL's Distributions extension names constructor inputs
                # (e.g. Cauchy's μ and σ) in their positional constructor order.
                args = positional_inputs(inputs[2:end])
                push!(factors, (DistributionFactor(f), (out, args...)))
            end
        end
    end

    context = GraphPPL.getcontext(model)
    for name in parameters
        haskey(context, name) || throw(ArgumentError("unknown parameter $name"))
        labels = context[name]
        labels = labels isa GraphPPL.NodeLabel ? (labels,) : vec(collect(labels))
        for label in labels
            label in randoms || throw(ArgumentError("$name is not a free variable"))
            haskey(producers, label) && throw(ArgumentError("$name is a deterministic output"))
            haskey(refs, label) && throw(ArgumentError("duplicate parameter $name"))
            push!(scalar_transforms, get(transforms, name, identity))
            refs[label] = ParameterRef{length(scalar_transforms)}()
        end
    end
    for label in randoms
        haskey(refs, label) || haskey(producers, label) ||
            throw(ArgumentError("free variable $label is missing from parameters"))
    end

    visiting = Set{GraphPPL.NodeLabel}()
    function resolve(label)
        label isa Tuple && return map(resolve, label)
        haskey(refs, label) && return refs[label]
        label in visiting && throw(ArgumentError("deterministic cycle involving $label"))
        haskey(producers, label) || throw(ArgumentError("unresolved variable $label"))
        push!(visiting, label)
        f, inputs = producers[label]
        args = map(resolve, inputs)
        push!(operations, Operation(f, args))
        ref = ResultRef{length(operations)}()
        refs[label] = ref
        delete!(visiting, label)
        return ref
    end
    for (f, inputs) in factors
        args = map(resolve, inputs)
        push!(operations, Operation(f, args))
        push!(scores, ResultRef{length(operations)}())
    end
    # Resolve unused deterministic outputs too, so unsupported nodes/cycles do
    # not disappear silently. Each one is still evaluated only once.
    foreach(resolve, keys(producers))
    return GraphLogDensity(Tuple(scalar_transforms), Tuple(constants), Tuple(operations), Tuple(scores))
end

end
