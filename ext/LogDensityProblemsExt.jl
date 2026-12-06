module LogDensityProblemsExt

using RxInfer
import LogDensityProblems
import TransformVariables
import RxInfer: GraphPPL, MessagePassingRulesBase, logdensity_model
import LinearAlgebra: UniformScaling, dot

# Only structure is encoded in these types. Numerical data remain runtime fields.
struct ParameterRef{I} end
struct ConstantRef{I} end
struct ResultRef{I} end
struct RuntimeParameterRef
    index::Int
end
struct RuntimeConstantRef
    index::Int
end
struct RuntimeResultRef
    index::Int
end
# An array-valued result in the batched evaluator, numbered in evaluation order.
struct RuntimeArrayRef
    index::Int
end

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

# The coordinates of a multivariate variable, such as `β ~ MvNormal(...)`, as
# the vector its factors and deterministic nodes receive.
@inline collect_coordinates(xs::Vararg{Real}) = [xs...]

include("logdensity_mixtures.jl")
include("logdensity_coordinates.jl")
include("logdensity_trace.jl")

# Keep the transformation and its Jacobian together. Apart from the original
# identity/exp spellings, reuse TransformVariables' scalar transformation API.
@inline coordinate_and_logjac(::typeof(identity), x) = (x, zero(x))
@inline function coordinate_and_logjac(::typeof(exp), x)
    value = exp(x)
    return value, isfinite(value) && value > 0 ? x : oftype(float(x), -Inf)
end
@inline coordinate_and_logjac(t, x) = TransformVariables.transform_and_logjac(t, x)

valid_transform(::typeof(identity)) = true
valid_transform(::typeof(exp)) = true
valid_transform(t) = applicable(TransformVariables.dimension, t) &&
    TransformVariables.dimension(t) == 1 &&
    applicable(TransformVariables.transform_and_logjac, t, 0.0)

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
    body = Expr(
        :block, :(Base.require_one_based_indexing(x)),
        :(length(x) == $n || throw(DimensionMismatch($dimension_error))),
        :(lp = zero(float(eltype(x))))
    )
    for i in 1:n
        p = Symbol(:p_, i)
        jacobian = Symbol(:jacobian_, i)
        push!(body.args, :(($p, $jacobian) = coordinate_and_logjac(problem.transforms[$i], x[$i])))
        push!(body.args, :($p isa Real && $jacobian isa Real || throw(ArgumentError("transforms must return a scalar value and log Jacobian"))))
        push!(body.args, :(isfinite($p) && isfinite($jacobian) || return oftype(lp, -Inf)))
        push!(body.args, :(lp += $jacobian))
    end
    for (i, operation) in enumerate(fieldtypes(O))
        args = map(reference_expr, fieldtypes(fieldtype(operation, :args)))
        value = Symbol(:v_, i)
        push!(body.args, :($value = problem.operations[$i].f($(args...))))
        push!(body.args, :($value isa Union{Real, AbstractArray{<:Real}} || throw(ArgumentError("node outputs must be real scalars or real arrays"))))
    end
    for ref in fieldtypes(S)
        push!(body.args, :(lp += $(reference_expr(ref))))
    end
    push!(body.args, :(return lp))
    return body
end

# Repeated scalar graph nodes share compact kernels. Indices and numerical
# constants are data, so adding observations does not grow the kernel's type
# or generated code. A batch contains only independent nodes at one DAG depth.
struct ParameterColumn
    indices::Vector{Int}
end
struct ResultColumn
    indices::Vector{Int}
end
struct ConstantColumn{T}
    values::Vector{T}
end
struct SharedColumn{C}
    column::C
end
# Array result K, read by every node of a batch.
struct ArrayColumn{K} end
# Row `rows[i]` of the row array result K: node i of the batch reads the
# vector that the `rows[i]`-th node of a row array batch computed.
struct RowArrayColumn{K}
    rows::Vector{Int}
end
# Preparation IR stays untyped; only the final runtime columns specialize.
struct FusedExpression
    f::Any
    args::Tuple
end
struct CallColumn{F, A}
    functions::Vector{F}
    arguments::A
end
struct OperationBatch{F, A}
    functions::Vector{F}
    arguments::A
    outputs::Vector{Int}
end
struct ScoreBatch{F, A}
    functions::Vector{F}
    arguments::A
end
struct CoordinateBatch{T}
    indices::Vector{Int}
    transforms::Vector{T}
end
# A node with an array output, such as `X * β`, evaluated once in batch order.
struct ArrayBatch{F, A}
    f::F
    arguments::A
end
# The coordinates of a multivariate variable as one vector.
struct CoordinateArrayBatch
    indices::UnitRange{Int}
end
# `vcat` of scalars, such as `vcat(beta)` over a vector of scalar variables.
# Its arguments are the rows of one column, so neither the batch's type nor
# the call grows with the number of elements.
struct GatheredArrayBatch{C}
    column::C
    length::Int
end
# Array nodes of one function and argument layout whose results are vectors of
# one length, such as a per-observation probability vector. They run as one
# loop instead of one straight-line call each, and their results are kept as
# one vector of vectors, so each reader receives an ordinary vector.
struct RowArrayBatch{F, A}
    functions::Vector{F}
    arguments::A
    length::Int
end
const AnyArrayBatch = Union{ArrayBatch, CoordinateArrayBatch, GatheredArrayBatch, RowArrayBatch}

function coordinate_batches(transforms)
    types = unique(typeof.(transforms))
    return Tuple(
        map(types) do T
            indices = findall(t -> typeof(t) === T, transforms)
            CoordinateBatch(indices, T[deepcopy(transforms[i]) for i in indices])
        end
    )
end

@inline function transform_coordinates!(parameters, x, batch::CoordinateBatch)
    lp = zero(eltype(parameters))
    @inbounds for j in eachindex(batch.indices)
        i = batch.indices[j]
        value, logjac = coordinate_and_logjac(batch.transforms[j], x[i])
        value isa Real && logjac isa Real || throw(ArgumentError("transforms must return a scalar value and log Jacobian"))
        isfinite(value) && isfinite(logjac) || return oftype(lp, -Inf)
        parameters[i] = value
        lp += logjac
    end
    return lp
end
@inline transform_coordinates!(parameters, x, ::Tuple{}) = zero(eltype(parameters))
@inline function transform_coordinates!(parameters, x, batches::Tuple)
    lp = transform_coordinates!(parameters, x, first(batches))
    isfinite(lp) || return lp
    return lp + transform_coordinates!(parameters, x, Base.tail(batches))
end

struct BatchedGraphLogDensity{C, T, B}
    transforms::T
    dimension::Int
    batches::B
    nresults::Int
end

LogDensityProblems.dimension(p::BatchedGraphLogDensity) = p.dimension
LogDensityProblems.capabilities(::Type{<:BatchedGraphLogDensity}) = LogDensityProblems.LogDensityOrder{0}()

@inline column_value(c::ParameterColumn, i, parameters, results, arrays) = @inbounds parameters[c.indices[i]]
@inline column_value(c::ResultColumn, i, parameters, results, arrays) = @inbounds results[c.indices[i]]
@inline column_value(c::ConstantColumn, i, parameters, results, arrays) = @inbounds c.values[i]
@inline column_value(c::SharedColumn, i, parameters, results, arrays) = column_value(c.column, 1, parameters, results, arrays)
@inline column_value(::ArrayColumn{K}, i, parameters, results, arrays) where {K} = arrays[K]
@inline column_value(c::RowArrayColumn{K}, i, parameters, results, arrays) where {K} = @inbounds arrays[K][c.rows[i]]
# Emit a complete bounded expression, without recursive callbacks or relying
# on the compiler to inline a chain of nested column_value specializations.
column_expression(::Type, c, i) = :(column_value($c, $i, parameters, results, arrays))
function column_expression(::Type{T}, c, i) where {T <: Tuple}
    return Expr(:tuple, [column_expression(fieldtype(T, j), :($c[$j]), i) for j in 1:fieldcount(T)]...)
end
function column_expression(::Type{CallColumn{F, A}}, c, i) where {F, A}
    args = [column_expression(fieldtype(A, j), :($c.arguments[$j]), i) for j in 1:fieldcount(A)]
    value = gensym(:value)
    return quote
        $value = (@inbounds $c.functions[$i])($(args...))
        $value isa Real || throw(ArgumentError("only scalar real node outputs are supported"))
        $value
    end
end
@inline @generated function column_value(c::T, i, parameters, results, arrays) where {T <: Union{Tuple, CallColumn}}
    return column_expression(T, :c, :i)
end
# Hoist shared scalars into generated local variables. The column descriptors
# remain part of the constant density, so differentiation never reconstructs
# a nested object that mixes constant vectors and active scalar fields.
batch_column_expression(::Type{T}, c, i, hoisted) where {T} = column_expression(T, c, i)
function batch_column_expression(::Type{T}, c, i, hoisted) where {T <: Tuple}
    return Expr(:tuple, [batch_column_expression(fieldtype(T, j), :($c[$j]), i, hoisted) for j in 1:fieldcount(T)]...)
end
function batch_column_expression(::Type{<:Union{SharedColumn, ArrayColumn}}, c, i, hoisted)
    value = gensym(:shared)
    push!(hoisted, :($value = column_value($c, 1, parameters, results, arrays)))
    return value
end
function batch_column_expression(::Type{CallColumn{F, A}}, c, i, hoisted) where {F, A}
    args = [batch_column_expression(fieldtype(A, j), :($c.arguments[$j]), i, hoisted) for j in 1:fieldcount(A)]
    value = gensym(:value)
    return quote
        $value = (@inbounds $c.functions[$i])($(args...))
        $value isa Real || throw(ArgumentError("only scalar real node outputs are supported"))
        $value
    end
end

@inline evaluate_batch!(results, arrays, parameters, batch::Union{OperationBatch, ScoreBatch}) =
    evaluate_batch_kernel!(results, arrays, parameters, batch)

# Generate the observation loop itself, so its bounded arithmetic cannot turn
# back into a non-inlined expression call on every row.
@generated function evaluate_batch_kernel!(results, arrays, parameters, batch::B) where {B <: Union{OperationBatch, ScoreBatch}}
    A = fieldtype(B, :arguments)
    hoisted = Expr[]
    args = [batch_column_expression(fieldtype(A, j), :(batch.arguments[$j]), :i, hoisted) for j in 1:fieldcount(A)]
    call = quote
        value = batch.functions[i]($(args...))
        value isa Real || throw(ArgumentError("only scalar real node outputs are supported"))
    end
    if B <: ScoreBatch
        return quote
            $(hoisted...)
            lp = zero(eltype(results))
            @inbounds @simd for i in eachindex(batch.functions)
                $call
                lp += value
            end
            lp
        end
    else
        return quote
            $(hoisted...)
            @inbounds for i in eachindex(batch.outputs)
                $call
                results[batch.outputs[i]] = value
            end
            zero(eltype(results))
        end
    end
end
# The batches run as straight-line code. Recursing with `Base.tail` stops being
# unrolled at 32 batches, and the tuples it then builds on the heap defeat
# Enzyme's static activity analysis. Array results form a tuple that grows as
# their batches run, so each keeps its own type.
@generated function evaluate_batches!(results, arrays, parameters, batches::Tuple)
    body = Expr[:(lp = zero(eltype(results)))]
    current = :arrays
    for (k, B) in enumerate(fieldtypes(batches))
        batch = :(getfield(batches, $k))
        if B <: AnyArrayBatch
            next = Symbol(:arrays_, k)
            push!(body, :($next = ($current..., evaluate_array(results, $current, parameters, $batch))))
            current = next
        else
            push!(body, :(lp += evaluate_batch!(results, $current, parameters, $batch)))
        end
    end
    return Expr(:block, body..., :(return lp))
end
@inline evaluate_array(results, arrays, parameters, batch::CoordinateArrayBatch) = parameters[batch.indices]
@generated function evaluate_array(results, arrays, parameters, batch::GatheredArrayBatch{C}) where {C}
    hoisted = Expr[]
    value = batch_column_expression(C, :(batch.column), :i, hoisted)
    return quote
        $(hoisted...)
        array = Vector{eltype(results)}(undef, batch.length)
        @inbounds for i in 1:batch.length
            array[i] = $value
        end
        array
    end
end
@generated function evaluate_array(results, arrays, parameters, batch::ArrayBatch{F, A}) where {F, A}
    hoisted = Expr[]
    args = [batch_column_expression(fieldtype(A, j), :(batch.arguments[$j]), 1, hoisted) for j in 1:fieldcount(A)]
    return quote
        $(hoisted...)
        value = batch.f($(args...))
        value isa AbstractArray{<:Real} || throw(ArgumentError("array node outputs must be real arrays"))
        value
    end
end

@generated function evaluate_array(results, arrays, parameters, batch::RowArrayBatch{F, A}) where {F, A}
    hoisted = Expr[]
    args = [batch_column_expression(fieldtype(A, j), :(batch.arguments[$j]), :i, hoisted) for j in 1:fieldcount(A)]
    return quote
        $(hoisted...)
        rows = Vector{Vector{eltype(results)}}(undef, length(batch.functions))
        @inbounds for i in eachindex(batch.functions)
            value = batch.functions[i]($(args...))
            value isa AbstractVector{<:Real} && length(value) == batch.length ||
                throw(DimensionMismatch("the nodes of a row array batch must return real vectors of length $(batch.length)"))
            rows[i] = value
        end
        rows
    end
end

function LogDensityProblems.logdensity(problem::BatchedGraphLogDensity{C}, x::AbstractVector{<:Real}) where {C}
    Base.require_one_based_indexing(x)
    n = problem.dimension
    length(x) == n || throw(DimensionMismatch("expected $n parameters"))
    R = promote_type(float(eltype(x)), C)
    parameters = Vector{R}(undef, n)
    results = Vector{R}(undef, problem.nresults)
    lp = transform_coordinates!(parameters, x, problem.transforms)
    isfinite(lp) || return lp
    return lp + evaluate_batches!(results, (), parameters, problem.batches)
end

reference_index(::Union{ParameterRef{I}, ConstantRef{I}, ResultRef{I}}) where {I} = I
reference_index(r::Union{RuntimeParameterRef, RuntimeConstantRef, RuntimeResultRef, RuntimeArrayRef}) = r.index
reference_depth(::Union{ParameterRef, ConstantRef, RuntimeParameterRef, RuntimeConstantRef}, depths) = 0
reference_depth(r::Union{ResultRef, RuntimeResultRef}, depths) = depths.results[reference_index(r)]
reference_depth(r::RuntimeArrayRef, depths) = depths.arrays[r.index]
reference_depth(rs::Tuple, depths) = maximum(r -> reference_depth(r, depths), rs; init = 0)
reference_depth(r::FusedExpression, depths) = reference_depth(r.args, depths)
reference_kind(::Union{ParameterRef, RuntimeParameterRef}, constants) = ParameterColumn
reference_kind(::Union{ResultRef, RuntimeResultRef}, constants) = ResultColumn
reference_kind(r::Union{ConstantRef, RuntimeConstantRef}, constants) = ConstantColumn{typeof(constants[reference_index(r)])}
reference_kind(rs::Tuple, constants) = map(r -> reference_kind(r, constants), rs)
reference_kind(r::FusedExpression, constants) = (CallColumn, typeof(r.f), reference_kind(r.args, constants))
reference_kind(r::RuntimeArrayRef, constants) = (ArrayColumn, r.index)
# The same, with `array_kind(r)` as the kind of an array result `r`.
reference_kind(r, constants, array_kind) = reference_kind(r, constants)
reference_kind(rs::Tuple, constants, array_kind) = map(r -> reference_kind(r, constants, array_kind), rs)
reference_kind(r::FusedExpression, constants, array_kind) =
    (CallColumn, typeof(r.f), reference_kind(r.args, constants, array_kind))
reference_kind(r::RuntimeArrayRef, constants, array_kind) = array_kind(r)

# The position of each array result among the arrays in evaluation order and,
# for a result of a row array batch, its row in that batch (0
# otherwise). `slots[i]` is the position of array result i.
struct ArraySlots
    slot::Vector{Int}
    row::Vector{Int}
end
ArraySlots(n::Integer) = ArraySlots(zeros(Int, n), zeros(Int, n))
Base.getindex(slots::ArraySlots, i) = slots.slot[i]

function reference_column(refs, constants, slots)
    r = first(refs)
    if r isa RuntimeArrayRef
        if iszero(slots.row[r.index])
            all(item -> isequal(item, r), refs) || throw(ArgumentError("a batch reads one array result"))
            return ArrayColumn{slots[r.index]}()
        end
        all(item -> item isa RuntimeArrayRef && slots[item.index] == slots[r.index], refs) ||
            throw(ArgumentError("a batch reads the rows of one row array batch"))
        return RowArrayColumn{slots[r.index]}([slots.row[item.index] for item in refs])
    end
    if length(refs) > 1 && all(item -> isequal(item, r), refs)
        return SharedColumn(reference_column([r], constants, slots))
    end
    r isa Union{ParameterRef, RuntimeParameterRef} && return ParameterColumn(reference_index.(refs))
    r isa Union{ResultRef, RuntimeResultRef} && return ResultColumn(reference_index.(refs))
    if r isa Union{ConstantRef, RuntimeConstantRef}
        T = typeof(constants[reference_index(r)])
        return ConstantColumn(T[constants[reference_index(item)] for item in refs])
    end
    if r isa FusedExpression
        F = typeof(r.f)
        return CallColumn(
            F[item.f for item in refs],
            ntuple(i -> reference_column([item.args[i] for item in refs], constants, slots), length(r.args))
        )
    end
    return ntuple(i -> reference_column([item[i] for item in refs], constants, slots), length(r))
end

static_reference(r::RuntimeParameterRef) = ParameterRef{r.index}()
static_reference(r::RuntimeConstantRef) = ConstantRef{r.index}()
static_reference(r::RuntimeResultRef) = ResultRef{r.index}()
static_reference(rs::Tuple) = map(static_reference, rs)

# The dense workspace is for floating scalar arithmetic. User-defined nodes
# can return other Real types required by a later node's dispatch; retain the
# existing typed straight-line evaluator for those graphs.
function batchable_function(f)
    f isa Union{KeywordFactor, DistributionFactor, FixedDistributionFactor, MixtureFactor} && return true
    return f === identity || f === (+) || f === (-) || f === (*) || f === (/) || f === (^) ||
        f === exp || f === log || f === log1p || f === sqrt || f === abs || f === abs2 ||
        f === sin || f === cos || f === tanh
end

visit_results(f, r) = nothing
visit_results(f, r::RuntimeResultRef) = f(r.index)
visit_results(f, rs::Tuple) = foreach(r -> visit_results(f, r), rs)
remap_results(r, indices) = r
remap_results(r::RuntimeResultRef, targets) = targets[r.index]
remap_results(rs::Tuple, targets) = map(r -> remap_results(r, targets), rs)
remap_results(r::FusedExpression, targets) = FusedExpression(r.f, remap_results(r.args, targets))

# Additions, subtractions and multiplications are cheaper to repeat in each
# node that reads them than to store once and read back.
repeatable_function(f) = f === (+) || f === (-) || f === (*)

# Fuse a bounded tree of producers into each consuming kernel: single-use
# producers, and shared producers made only of repeatable arithmetic. The
# second kind matters where `prepare` coalesced identical nodes of different
# observations, such as `beta[k] * x[i]` for every `i` with the same `x[i]`:
# stored once, they split otherwise identical rows into many small batches.
# Other shared intermediates, such as the logarithm of a common scale, stay
# explicit and are evaluated once.
function fused_operations(operations, scores, is_array, fusion_budget)
    uses = zeros(Int, length(operations))
    foreach(op -> visit_results(i -> uses[i] += 1, op.args), operations)
    is_score = falses(length(operations))
    foreach(r -> is_score[r.index] = true, scores)
    expressions, costs = Any[], Int[]
    repeatable = falses(length(operations))
    fused = zeros(Int, length(operations))
    for (k, op) in enumerate(operations)
        # An array node reads its scalar arguments as stored results, so the
        # scalar work feeding it forms ordinary batches.
        budget = Ref(is_array[k] ? 0 : fusion_budget)
        only_repeatable = Ref(repeatable_function(op.f))
        function expand(r)
            r isa Tuple && return map(expand, r)
            if r isa RuntimeResultRef
                i = r.index
                if !is_score[i] && !is_array[i] && costs[i] <= budget[] && (uses[i] == 1 || repeatable[i])
                    budget[] -= costs[i]
                    fused[i] += 1
                    only_repeatable[] &= repeatable[i]
                    return expressions[i]
                end
            end
            return r
        end
        push!(expressions, FusedExpression(op.f, map(expand, op.args)))
        push!(costs, fusion_budget + 1 - budget[])
        repeatable[k] = only_repeatable[]
    end
    omitted = (fused .== uses) .& (uses .> 0)
    kept = findall(!, omitted)
    indices = zeros(Int, length(operations))
    targets = Vector{Any}(nothing, length(operations))
    nresults = narrays = 0
    for i in kept
        is_score[i] && continue
        if is_array[i]
            indices[i] = narrays += 1
            targets[i] = RuntimeArrayRef(indices[i])
        else
            indices[i] = nresults += 1
            targets[i] = RuntimeResultRef(indices[i])
        end
    end
    ops = [Operation(expressions[i].f, remap_results(expressions[i].args, targets)) for i in kept]
    return ops, indices[kept], is_score[kept], is_array[kept], nresults, narrays, kept
end

# The array result and the constant real vector of `dot(a, c)` or `dot(c, a)`.
function dot_operands(operation, constants, is_array)
    operation.f === dot && length(operation.args) == 2 || return nothing
    a, c = operation.args
    a isa RuntimeConstantRef && ((a, c) = (c, a))
    a isa RuntimeResultRef && is_array[a.index] && c isa RuntimeConstantRef || return nothing
    constants[c.index] isa AbstractVector{<:Real} || return nothing
    return a, c
end

# The scalar elements of an array result that only collects them: the
# coordinates of a multivariate parameter, or `vcat` of scalars.
function collected_elements(operations, constants, is_array, a)
    operation = operations[a.index]
    operation.f === collect_coordinates || operation.f === vcat || return nothing
    all(x -> scalar_reference(x, constants) && !(x isa RuntimeResultRef && is_array[x.index]), operation.args) ||
        return nothing
    return operation.args
end

# Up to this length, `dot(a, c)` over collected scalars is expanded into the
# scalar products it sums. Its 2n - 1 operations then fit the fusion budget.
const DOT_EXPANSION_LIMIT = 16

# Lower `dot(a, c)` with a constant real vector `c`, such as an autoregression's
# `dot(beta, y[(t - 1):-1:(t - K)])` at each time step. Left as they are, these
# nodes are one BLAS call each, and so are their reverse-mode derivatives.
# - If `a` collects at most DOT_EXPANSION_LIMIT scalars, such as the coordinates
#   of `beta ~ MvNormal(...)`, the node becomes the sum of the products
#   `c[j] * a[j]`: scalar nodes that batch and fuse like any other.
# - Otherwise, nodes that read one array result with constant vectors of one
#   length are the rows of one matrix-vector product: the stacked vectors times
#   `a`, computed once as an array node. Each node reads its own element.
function lower_dot_products(constants, operations, scores, shapes)
    is_array = map(!isnothing, shapes)
    expanded = Dict{Int, Any}()
    groups = Dict{Any, Vector{Int}}()
    order = Any[]
    for (k, operation) in enumerate(operations)
        operands = dot_operands(operation, constants, is_array)
        isnothing(operands) && continue
        a, c = operands
        n = length(constants[c.index])
        elements = collected_elements(operations, constants, is_array, a)
        if !isnothing(elements) && length(elements) == n <= DOT_EXPANSION_LIMIT
            expanded[k] = elements
            continue
        end
        key = (a.index, n, eltype(constants[c.index]))
        haskey(groups, key) || (groups[key] = Int[]; push!(order, key))
        push!(groups[key], k)
    end
    filter!(key -> length(groups[key]) > 1, order)
    isempty(order) && isempty(expanded) && return constants, operations, scores, shapes
    constants = copy(constants)
    constant!(value) = (push!(constants, value); RuntimeConstantRef(length(constants)))
    lowered, lowered_shapes = Any[], Any[]
    function emit!(f, args, shape = nothing)
        push!(lowered, Operation(f, args))
        push!(lowered_shapes, shape)
        return RuntimeResultRef(length(lowered))
    end
    dot_vector(operation) = collect(constants[last(dot_operands(operation, constants, is_array)).index])
    products = Dict{Int, Any}()
    rows = Dict{Int, Tuple{Int, Int}}()
    for key in order
        members = groups[key]
        products[first(members)] = (first(key), constant!(permutedims(reduce(hcat, map(k -> dot_vector(operations[k]), members)))))
        foreach(((row, k),) -> rows[k] = (first(members), row), enumerate(members))
    end
    targets = Vector{Any}(nothing, length(operations))
    for (k, operation) in enumerate(operations)
        targets[k] = if haskey(expanded, k)
            c = dot_vector(operation)
            terms = Any[emit!(*, (constant!(c[j]), remap_results(x, targets))) for (j, x) in enumerate(expanded[k])]
            while length(terms) > 1
                terms = Any[i < length(terms) ? emit!(+, (terms[i], terms[i + 1])) : terms[i] for i in 1:2:length(terms)]
            end
            only(terms)
        elseif haskey(rows, k)
            product, row = rows[k]
            if product == k
                a, matrix = products[k]
                products[k] = emit!(*, (matrix, targets[a]), (size(constants[matrix.index], 1),))
            end
            emit!(getindex, (products[product], constant!(row)))
        else
            emit!(operation.f, remap_results(operation.args, targets), shapes[k])
        end
    end
    return constants, lowered, [targets[r.index] for r in scores], lowered_shapes
end

# Array nodes with vector results of one length, one function and one argument
# layout are the rows of one row array batch. Every other array-valued node is
# a batch of its own. Scalar nodes that read an array result share its slot;
# those that read the rows of a row array batch read one row each.
# `shapes[i]` is the size of operation i's result at a representative point, or
# `nothing` for a scalar.
function batch_density(transforms, constants, original_operations, scores, shapes, fusion_budget)
    constants, original_operations, scores, shapes =
        lower_dot_products(constants, original_operations, scores, shapes)
    operations, outputs, score_flags, array_flags, nresults, narrays, kept =
        fused_operations(original_operations, scores, map(!isnothing, shapes), fusion_budget)
    kept_shapes = shapes[kept]
    depths = (results = zeros(Int, nresults), arrays = zeros(Int, narrays))
    op_depths = zeros(Int, length(operations))
    for (i, operation) in enumerate(operations)
        op_depths[i] = 1 + reference_depth(operation.args, depths)
        if array_flags[i]
            depths.arrays[outputs[i]] = op_depths[i]
        elseif !score_flags[i]
            depths.results[outputs[i]] = op_depths[i]
        end
    end
    # Group the array nodes into candidate rows, in dependency order, reading an
    # array argument by its producer's group. A group of two or more nodes with
    # vector results becomes a row array batch.
    row_group = zeros(Int, narrays)
    row_keys = Dict{Any, Int}()
    row_members = Vector{Int}[]
    group_of(r) = (:array_group, row_group[r.index])
    for (i, operation) in enumerate(operations)
        array_flags[i] || continue
        shape = kept_shapes[i]
        # Coordinates keep their own contiguous batch. Non-vector results also
        # keep distinct groups: their vector-valued readers cannot share a
        # row batch, because each still reads a separate array slot.
        key = operation.f === collect_coordinates || length(shape) != 1 ? (:array, outputs[i]) :
            (op_depths[i], typeof(operation.f), reference_kind(operation.args, constants, group_of), shape)
        g = get!(row_keys, key) do
            push!(row_members, Int[])
            length(row_members)
        end
        push!(row_members[g], i)
        row_group[outputs[i]] = g
    end
    is_row_group = [length(m) > 1 && length(kept_shapes[first(m)]) == 1 for m in row_members]
    array_kind(r) = is_row_group[row_group[r.index]] ? (RowArrayColumn, row_group[r.index]) : (ArrayColumn, r.index)
    groups = Dict{Any, Vector{Int}}()
    order = Any[]
    for (i, operation) in enumerate(operations)
        depth = op_depths[i]
        key = if array_flags[i]
            g = row_group[outputs[i]]
            is_row_group[g] ? (depth, :rows, g) : (depth, :array, outputs[i])
        else
            (depth, typeof(operation.f), reference_kind(operation.args, constants, array_kind), score_flags[i])
        end
        if !haskey(groups, key)
            groups[key] = Int[]
            push!(order, key)
        end
        push!(groups[key], i)
    end
    sort!(order; by = first, alg = Base.Sort.MergeSort)
    slots = ArraySlots(narrays)
    nslots = 0
    for key in order
        key[2] === :array || key[2] === :rows || continue
        nslots += 1
        for (row, i) in enumerate(groups[key])
            slots.slot[outputs[i]] = nslots
            key[2] === :rows && (slots.row[outputs[i]] = row)
        end
    end
    batches = map(order) do key
        indices = groups[key]
        first_op = operations[first(indices)]
        if key[2] === :array
            return array_batch(first_op, constants, slots)
        end
        F = typeof(first_op.f)
        functions = F[operations[i].f for i in indices]
        arguments = ntuple(length(first_op.args)) do j
            reference_column([operations[i].args[j] for i in indices], constants, slots)
        end
        key[2] === :rows && return RowArrayBatch(functions, arguments, only(kept_shapes[first(indices)]))
        last(key) ? ScoreBatch(functions, arguments) : OperationBatch(functions, arguments, outputs[indices])
    end
    C = foldl(promote_type, (constant_eltype(value) for value in constants); init = Bool)
    blocks = Tuple(batches)
    coordinates = coordinate_batches(transforms)
    return BatchedGraphLogDensity{C, typeof(coordinates), typeof(blocks)}(coordinates, length(transforms), blocks, nresults)
end

constant_eltype(value::AbstractArray) = float(eltype(value))
# Parameters, results and fused expressions are scalar; array results are not.
scalar_reference(r::Union{ConstantRef, RuntimeConstantRef}, constants) = constants[reference_index(r)] isa Real
scalar_reference(r::RuntimeArrayRef, constants) = false
scalar_reference(r::Tuple, constants) = false
scalar_reference(r, constants) = true
constant_eltype(value) = typeof(float(value))

function array_batch(operation, constants, slots)
    args = operation.args
    if operation.f === collect_coordinates && all(r -> r isa RuntimeParameterRef, args) &&
            all(i -> args[i].index == args[1].index + i - 1, eachindex(args))
        return CoordinateArrayBatch(args[1].index:args[end].index)
    end
    if operation.f === vcat && length(args) > 1 && all(r -> scalar_reference(r, constants), args)
        kind = reference_kind(first(args), constants)
        if all(r -> isequal(reference_kind(r, constants), kind), args)
            return GatheredArrayBatch(reference_column(collect(args), constants, slots), length(args))
        end
    end
    return ArrayBatch(operation.f, ntuple(j -> reference_column([args[j]], constants, slots), length(args)))
end

"""
Representative values of a graph's operations: each coordinate at its transform's
value at 0, constants as given, and each listed operation computed from those.
`nothing` marks a factor score, which is scalar by construction and is not evaluated.
"""
function representative_values!(values, operations, scores_only, parameters, constants)
    value(r::RuntimeParameterRef) = parameters[r.index]
    value(r::RuntimeConstantRef) = constants[r.index]
    value(r::RuntimeResultRef) = values[r.index]
    value(rs::Tuple) = map(value, rs)
    for i in (length(values) + 1):length(operations)
        op = operations[i]
        push!(values, i in scores_only ? nothing : op.f(map(value, op.args)...))
    end
    return values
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

function parameter_labels(context, name)
    labels = context[name]
    return labels isa GraphPPL.NodeLabel ? (labels,) : vec(collect(labels))
end

"""
The length of each multivariate stochastic variable, `nothing` for a scalar one.
It is the length of the distribution that samples the variable, built from
representative inputs: constants as given, a parameter at its transform's
value at 0, and deterministic nodes computed from those.
"""
function variable_lengths(samplers, producers, parameter_transforms, fixed_value)
    lengths = Dict{GraphPPL.NodeLabel, Union{Nothing, Int}}()
    visiting = Set{GraphPPL.NodeLabel}()
    function representative(label)
        label isa Tuple && return map(representative, label)
        GraphPPL.is_nodelabel(label) || return label
        haskey(producers, label) && return let (f, args) = producers[label]
            f(map(representative, args)...)
        end
        n = variable_length(label)
        haskey(samplers, label) || haskey(parameter_transforms, label) || return fixed_value(label)
        value = first(coordinate_and_logjac(get(parameter_transforms, label, identity), 0.0))
        return isnothing(n) ? value : fill(value, n)
    end
    function variable_length(label)
        haskey(lengths, label) && return lengths[label]
        label in visiting && throw(ArgumentError("cyclic distribution inputs at $label"))
        haskey(samplers, label) || return nothing
        push!(visiting, label)
        f, inputs = samplers[label]
        distribution = f isa Distribution ? f : f(map(representative, inputs)...)
        delete!(visiting, label)
        return lengths[label] = distribution isa UnivariateDistribution ? nothing : length(distribution)
    end
    return variable_length
end

function logdensity_model(
        generator::GraphPPL.ModelGenerator;
        data = (;), parameters::Tuple, transforms::NamedTuple = (;), evaluation::Symbol = :traced
    )
    # No inference plugins: graph materialization must not require message rules
    # or initialize approximate beliefs just to evaluate a joint density.
    snapshot = deepcopy(NamedTuple(data))
    model = RxInfer.getmodel(RxInfer.create_model(generator | snapshot))
    return prepare(model, snapshot, parameters, transforms, evaluation)
end

function prepare(model, data, parameters, transforms, evaluation = :traced)
    evaluation in (:traced, :fused, :nodes) ||
        throw(ArgumentError("evaluation must be :traced, :fused or :nodes, got :$evaluation"))
    all(p -> p isa Symbol, parameters) || throw(ArgumentError("parameters must be variable names"))
    length(unique(parameters)) == length(parameters) || throw(ArgumentError("duplicate parameter name"))
    parameter_names = Set(parameters)
    all(name -> name in parameter_names, keys(transforms)) || throw(ArgumentError("transform for an unknown parameter"))
    any(t -> t isa TransformVariables.UnitSimplex, transforms) &&
        return prepare_simplex_blocks(model, data, parameters, transforms)
    all(valid_transform, transforms) || throw(ArgumentError("transforms must be identity, exp, or scalar TransformVariables transformations"))

    refs = Dict{GraphPPL.NodeLabel, Any}()
    constants = Any[]
    operations = Any[]
    scores = Any[]
    scalar_transforms = Any[]
    producers = Dict{GraphPPL.NodeLabel, Any}()
    factors = Any[]
    randoms = Set{GraphPPL.NodeLabel}()
    fixed_values = Dict{GraphPPL.NodeLabel, Any}()
    constant_refs = Dict{Any, Any}()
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
        # `UniformScaling` is RxInfer's identity covariance (`covariance = I`);
        # the distributions take it as is, without a dense N×N matrix.
        value isa Real || value isa AbstractArray{<:Real} || value isa UniformScaling{<:Real} ||
            throw(ArgumentError("data and constants must be real scalars, real arrays or a real multiple of I: $label"))
        return fixed_values[label] = deepcopy(value)
    end

    # The distribution and inputs that sample each stochastic variable, used to
    # find the length of a multivariate parameter.
    samplers = Dict{GraphPPL.NodeLabel, Any}()
    mixtures, component_nodes, captured_constants = prepare_mixtures(model)
    GraphPPL.variable_nodes(model) do label, node
        label in captured_constants && return
        properties = GraphPPL.getproperties(node)
        if GraphPPL.is_random(properties)
            push!(randoms, label)
        else
            value = fixed_value(label)
            refs[label] = get!(constant_refs, (typeof(value), value)) do
                push!(constants, value)
                RuntimeConstantRef(length(constants))
            end
        end
    end
    setdiff!(randoms, component_nodes)
    GraphPPL.factor_nodes(model) do label, node
        properties = GraphPPL.getproperties(node)
        f = GraphPPL.fform(properties)
        names, inputs = interfaces(properties)
        first(names) === :out || throw(ArgumentError("factor $label must have an out interface"))
        out = first(inputs)
        out isa GraphPPL.NodeLabel || throw(ArgumentError("vector-valued output at $label"))
        # A nested component constructor is part of its mixture distribution,
        # not a sampled latent or an additional density contribution.
        out in component_nodes && return
        if haskey(mixtures, label)
            factor, component_inputs, weights, discrete = mixtures[label]
            discrete && !haskey(refs, out) &&
                throw(ArgumentError("a discrete mixture requires an observed output"))
            push!(factors, (factor, (out, component_inputs, weights)))
            return
        end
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
            SupportedDistribution = Distribution{<:Union{Univariate, Multivariate}}
            (f isa Type && f <: SupportedDistribution) || f isa SupportedDistribution ||
                throw(ArgumentError("only univariate and multivariate distribution factors are supported: $f"))
            samplers[out] = (f, positional_inputs(inputs[2:end]))
            if (f isa Type && f <: DiscreteDistribution) || f isa DiscreteDistribution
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
    parameter_transforms = Dict{GraphPPL.NodeLabel, Any}()
    for name in parameters
        haskey(context, name) || throw(ArgumentError("unknown parameter $name"))
        for label in parameter_labels(context, name)
            label in randoms || throw(ArgumentError("$name is not a free variable"))
            haskey(producers, label) && throw(ArgumentError("$name is a deterministic output"))
            haskey(parameter_transforms, label) && throw(ArgumentError("duplicate parameter $name"))
            parameter_transforms[label] = get(transforms, name, identity)
        end
    end
    lengths = variable_lengths(samplers, producers, parameter_transforms, fixed_value)
    for name in parameters, label in parameter_labels(context, name)
        transform = parameter_transforms[label]
        n = lengths(label)
        if isnothing(n)
            push!(scalar_transforms, deepcopy(transform))
            refs[label] = RuntimeParameterRef(length(scalar_transforms))
        else
            # Each element is one coordinate with the parameter's scalar transform.
            first = length(scalar_transforms) + 1
            foreach(_ -> push!(scalar_transforms, deepcopy(transform)), 1:n)
            push!(operations, Operation(collect_coordinates, Tuple(RuntimeParameterRef(i) for i in first:(first + n - 1))))
            refs[label] = RuntimeResultRef(length(operations))
        end
    end
    for label in randoms
        haskey(refs, label) || haskey(producers, label) ||
            throw(ArgumentError("free variable $label is missing from parameters"))
    end

    visiting = Set{GraphPPL.NodeLabel}()
    common_arithmetic = Dict{Any, Any}()
    function resolve(label)
        label isa Tuple && return map(resolve, label)
        haskey(refs, label) && return refs[label]
        label in visiting && throw(ArgumentError("deterministic cycle involving $label"))
        haskey(producers, label) || throw(ArgumentError("unresolved variable $label"))
        push!(visiting, label)
        f, inputs = producers[label]
        args = map(resolve, inputs)
        # These Base scalar operations are pure. Coalesce repeated arithmetic
        # such as sigma^2 before batching so a likelihood's shared scale stays
        # shared. Arbitrary user functions retain their individual evaluations.
        reusable = f === (+) || f === (-) || f === (*) || f === (/) || f === (^) ||
            f === exp || f === log || f === log1p || f === sqrt
        key = (f, args)
        ref = if reusable && haskey(common_arithmetic, key)
            common_arithmetic[key]
        else
            push!(operations, Operation(f, args))
            result = RuntimeResultRef(length(operations))
            reusable && (common_arithmetic[key] = result)
            result
        end
        refs[label] = ref
        delete!(visiting, label)
        return ref
    end
    scalar_graph = !any(c -> c isa AbstractArray, constants) && all(isnothing, map(lengths, collect(keys(parameter_transforms))))
    # Which deterministic results are arrays, from one evaluation at a representative
    # point. A graph whose representative evaluation fails keeps the scalar-only paths.
    representative_parameters = [first(coordinate_and_logjac(t, 0.0)) for t in scalar_transforms]
    values = Any[]
    scalar_by_construction = Set{Int}()
    probed = Ref(true)
    function representative(n)
        probed[] || return false
        try
            representative_values!(values, view(operations, 1:n), scalar_by_construction, representative_parameters, constants)
        catch error
            error isa Union{InterruptException, OutOfMemoryError, StackOverflowError} && rethrow()
            probed[] = false
        end
        return probed[]
    end
    is_scalar(r::RuntimeParameterRef) = true
    is_scalar(r::RuntimeConstantRef) = !(constants[r.index] isa AbstractArray)
    is_scalar(r::RuntimeResultRef) = representative(r.index) && !(values[r.index] isa AbstractArray)
    is_scalar(rs::Tuple) = all(is_scalar, rs)
    tracer = FactorTraceBuilder(operations, constants, constant_refs, common_arithmetic)
    trace_failures = Set{Any}()
    for (f, inputs) in factors
        args = map(resolve, inputs)
        if evaluation === :traced && length(factors) >= 128 && traceable_factor(f) && (scalar_graph || is_scalar(args))
            key = (typeof(f), reference_kind(args, constants))
            if !(key in trace_failures)
                n = length(operations)
                traced = trace_factor!(tracer, f, args)
                if !isnothing(traced)
                    union!(scalar_by_construction, (n + 1):length(operations))
                    push!(scores, traced)
                    continue
                end
                push!(trace_failures, key)
            end
        end
        push!(operations, Operation(f, args))
        push!(scalar_by_construction, length(operations))
        push!(scores, RuntimeResultRef(length(operations)))
    end
    # Resolve unused deterministic outputs too, so unsupported nodes/cycles do
    # not disappear silently. Each one is still evaluated only once.
    foreach(resolve, keys(producers))
    fusion_budget = evaluation === :nodes ? 0 : 32
    if scalar_graph && length(operations) >= 128 && all(op -> batchable_function(op.f), operations)
        return batch_density(scalar_transforms, constants, operations, scores, fill(nothing, length(operations)), fusion_budget)
    end
    # Graphs with arrays batch their scalar nodes once they are large; an array
    # result is computed once and its scalar readers share it.
    large = length(operations) >= 128 || length(scalar_transforms) >= 128
    if large && representative(length(operations)) && (!scalar_graph || any(v -> v isa AbstractArray, values))
        is_array = [v isa AbstractArray for v in values]
        batchable = all(eachindex(operations)) do i
            f, v = operations[i].f, values[i]
            i in scalar_by_construction ? batchable_function(f) :
                v isa AbstractArray{<:Real} || v isa AbstractFloat || batchable_function(f) && v isa Real
        end
        shapes = Any[v isa AbstractArray ? size(v) : nothing for v in values]
        batchable && return batch_density(scalar_transforms, constants, operations, scores, shapes, fusion_budget)
    end
    static_ops = Tuple(Operation(op.f, static_reference(op.args)) for op in operations)
    return GraphLogDensity(Tuple(scalar_transforms), Tuple(constants), static_ops, Tuple(static_reference.(scores)))
end

end
