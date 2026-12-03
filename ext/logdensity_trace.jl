# Preparation-only tracing of native scalar factor functions. This records
# their arithmetic; it supplies neither probability formulas nor derivatives.
# Factors with unsupported dispatch/control flow retain their original call.
mutable struct FactorTraceBuilder
    operations::Vector{Any}
    constants::Vector{Any}
    constant_refs::Dict{Any, Any}
    common::Dict{Any, Any}
end
struct FactorTrace <: Real
    builder::Union{Nothing, FactorTraceBuilder}
    ref::Any
end
FactorTrace(value::Real) = FactorTrace(nothing, value)

# Only native library factors are traced. Custom distribution/node functions
# retain their original evaluation and are never probed with symbolic values.
traceable_factor(f) = false
traceable_factor(f::KeywordFactor) = parentmodule(typeof(f.f)) ===
    parentmodule(typeof(MessagePassingRulesBase.nodefunction(NormalMeanVariance)))
native_distribution_type(::Type{D}) where {D} = parentmodule(D) in
    (parentmodule(Normal), parentmodule(NormalMeanVariance), parentmodule(BernoulliLogit))
traceable_factor(::DistributionFactor{D}) where {D} = native_distribution_type(D)
traceable_factor(::FixedDistributionFactor{D}) where {D} = native_distribution_type(D)

Base.convert(::Type{FactorTrace}, x::FactorTrace) = x
Base.convert(::Type{FactorTrace}, x::Real) = FactorTrace(x)
Base.promote_rule(::Type{FactorTrace}, ::Type{T}) where {T <: Real} = FactorTrace
Base.float(x::FactorTrace) = x
Base.float(::Type{FactorTrace}) = FactorTrace
Base.real(x::FactorTrace) = x
Base.conj(x::FactorTrace) = x
Base.zero(::Type{FactorTrace}) = FactorTrace(0.0)
Base.one(::Type{FactorTrace}) = FactorTrace(1.0)
Base.zero(::FactorTrace) = FactorTrace(0.0)
Base.one(::FactorTrace) = FactorTrace(1.0)

# A symbolic comparison must never select a branch from placeholder identity.
# Its factor is left as an ordinary runtime call instead.
for f in (:(==), :isequal, :isless, :<, :<=, :>, :>=)
    @eval begin
        Base.$f(x::FactorTrace, y::FactorTrace) = throw(ArgumentError("symbolic factor control flow"))
        Base.$f(x::FactorTrace, y::Real) = throw(ArgumentError("symbolic factor control flow"))
        Base.$f(x::Real, y::FactorTrace) = throw(ArgumentError("symbolic factor control flow"))
    end
end
for f in (:isfinite, :isinf, :isnan, :iszero, :isone, :signbit)
    @eval Base.$f(x::FactorTrace) = throw(ArgumentError("symbolic factor control flow"))
end

function trace_constant!(builder, value)
    return get!(builder.constant_refs, (typeof(value), value)) do
        push!(builder.constants, value)
        RuntimeConstantRef(length(builder.constants))
    end
end
trace_ref(builder, x::Real) = trace_constant!(builder, x)
function trace_ref(builder, x::FactorTrace)
    isnothing(x.builder) && return trace_constant!(builder, x.ref)
    x.builder === builder || throw(ArgumentError("mixed factor trace builders"))
    return x.ref
end
function trace_operation(f, args...)
    i = findfirst(x -> x isa FactorTrace && !isnothing(x.builder), args)
    if isnothing(i)
        return FactorTrace(f(map(x -> x isa FactorTrace ? x.ref : x, args)...))
    end
    builder = args[i].builder
    refs = map(x -> trace_ref(builder, x), args)
    ref = get!(builder.common, (f, refs)) do
        push!(builder.operations, Operation(f, refs))
        RuntimeResultRef(length(builder.operations))
    end
    return FactorTrace(builder, ref)
end

for f in (:+, :-, :*, :/, :^)
    @eval begin
        Base.$f(x::FactorTrace, y::FactorTrace) = trace_operation(Base.$f, x, y)
        Base.$f(x::FactorTrace, y::Real) = trace_operation(Base.$f, x, y)
        Base.$f(x::Real, y::FactorTrace) = trace_operation(Base.$f, x, y)
    end
end
Base.:^(x::FactorTrace, y::Integer) = trace_operation(^, x, y)
Base.:+(x::FactorTrace) = x
Base.:-(x::FactorTrace) = trace_operation(-, x)
for f in (:log, :log1p, :exp, :sqrt, :abs, :abs2, :sin, :cos, :tanh)
    @eval Base.$f(x::FactorTrace) = trace_operation(Base.$f, x)
end

trace_argument(builder, ref::RuntimeConstantRef) = builder.constants[ref.index]
trace_argument(builder, ref::Union{RuntimeParameterRef, RuntimeResultRef}) = FactorTrace(builder, ref)
trace_argument(builder, refs::Tuple) = map(r -> trace_argument(builder, r), refs)

function trace_factor!(builder, f, inputs)
    noperations, nconstants = length(builder.operations), length(builder.constants)
    try
        output = f(trace_argument(builder, inputs)...)
        output isa Real || throw(ArgumentError("factor output must be scalar real"))
        result = trace_ref(builder, output)
        # A distinct score node keeps multiplicity when identical factors share
        # the same traced arithmetic expression.
        push!(builder.operations, Operation(identity, (result,)))
        return RuntimeResultRef(length(builder.operations))
    catch error
        error isa Union{InterruptException, OutOfMemoryError, StackOverflowError} && rethrow()
        resize!(builder.operations, noperations)
        resize!(builder.constants, nconstants)
        filter!(p -> !(last(p) isa RuntimeResultRef) || last(p).index <= noperations, builder.common)
        filter!(p -> last(p).index <= nconstants, builder.constant_refs)
        return nothing
    end
end
