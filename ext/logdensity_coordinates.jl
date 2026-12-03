# Block coordinates expand into the scalar parameter order already understood
# by both graph evaluators. Scalar transforms stay in the wrapped density.
struct CoordinateBlock{T}
    transform::T
    input::UnitRange{Int}
    output::UnitRange{Int}
end

struct BlockTransformedLogDensity{P, B}
    problem::P
    blocks::B
    dimension::Int
    nparameters::Int
end

LogDensityProblems.dimension(p::BlockTransformedLogDensity) = p.dimension
LogDensityProblems.capabilities(::Type{<:BlockTransformedLogDensity}) = LogDensityProblems.LogDensityOrder{0}()

@inline function expand_coordinates!(parameters, x, block::CoordinateBlock{typeof(identity)})
    @inbounds for (output, input) in zip(block.output, block.input)
        parameters[output] = x[input]
    end
    return zero(eltype(parameters))
end

@inline function expand_coordinates!(parameters, x, block::CoordinateBlock{TransformVariables.UnitSimplex})
    # A fresh vector keeps the native transform's workspace private to this
    # evaluation and differentiates through ordinary array copying.
    values, logjac = TransformVariables.transform_and_logjac(block.transform, x[block.input])
    isfinite(logjac) || return oftype(logjac, -Inf)
    @inbounds for (output, value) in zip(block.output, values)
        isfinite(value) || return oftype(logjac, -Inf)
        parameters[output] = value
    end
    return logjac
end

@inline expand_coordinates!(parameters, x, ::Tuple{}) = zero(eltype(parameters))
@inline function expand_coordinates!(parameters, x, blocks::Tuple)
    logjac = expand_coordinates!(parameters, x, first(blocks))
    isfinite(logjac) || return logjac
    return logjac + expand_coordinates!(parameters, x, Base.tail(blocks))
end

function LogDensityProblems.logdensity(problem::BlockTransformedLogDensity, x::AbstractVector{<:Real})
    Base.require_one_based_indexing(x)
    length(x) == problem.dimension || throw(DimensionMismatch("expected $(problem.dimension) parameters"))
    parameters = Vector{float(eltype(x))}(undef, problem.nparameters)
    logjac = expand_coordinates!(parameters, x, problem.blocks)
    isfinite(logjac) || return logjac
    return logjac + LogDensityProblems.logdensity(problem.problem, parameters)
end

function prepare_simplex_blocks(model, data, parameters, transforms)
    # Preparing the scalar graph first retains all existing parameter and
    # factor validation. Each simplex output is already constrained here.
    scalar_transforms = map(t -> t isa TransformVariables.UnitSimplex ? identity : t, transforms)
    problem = prepare(model, data, parameters, scalar_transforms)
    context = GraphPPL.getcontext(model)
    blocks = Any[]
    ninputs = 0
    noutputs = 0
    for name in parameters
        labels = context[name]
        is_scalar = labels isa GraphPPL.NodeLabel
        nlabels = is_scalar ? 1 : length(labels)
        transform = get(transforms, name, identity)
        if transform isa TransformVariables.UnitSimplex
            is_scalar && throw(ArgumentError("UnitSimplex requires an array parameter: $name"))
            dimension = TransformVariables.dimension(transform)
            dimension + 1 == nlabels || throw(DimensionMismatch("UnitSimplex size does not match parameter $name"))
        else
            # The wrapped graph applies this parameter's scalar transform and
            # its Jacobian, so the wrapper only copies its input coordinates.
            transform = identity
            dimension = nlabels
        end
        push!(blocks, CoordinateBlock(deepcopy(transform), (ninputs + 1):(ninputs + dimension), (noutputs + 1):(noutputs + nlabels)))
        ninputs += dimension
        noutputs += nlabels
    end
    return BlockTransformedLogDensity(problem, Tuple(blocks), ninputs, noutputs)
end
