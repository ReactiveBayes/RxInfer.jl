export @initialization

# TODO (@wouterwln) This file is essentially a copy of the init plugin from `GraphPPL`, so we should consider a general solution for this that can be used in both cases.

using GraphPPL
import GraphPPL:
    IndexedVariable,
    unroll,
    children,
    get_functional_form,
    get_options,
    Model,
    Context,
    VariableNodeLabel
using MacroTools

struct InitMessage end
struct InitMarginal end

struct InitDescriptor{S <: Union{InitMessage, InitMarginal}}
    type::S
    var_descriptor::IndexedVariable
end

getvardescriptor(m::InitDescriptor) = m.var_descriptor

Base.show(io::IO, m::InitDescriptor) = print(io, m.var_descriptor)

struct InitObject{S <: InitDescriptor, T}
    var_descriptor::S
    init_info::T
end

getvardescriptor(m::InitObject) = m.var_descriptor
getinitinfo(m::InitObject) = m.init_info

function Base.show(
        io::IO, m::InitObject{S, T}
    ) where {S <: InitDescriptor{InitMarginal}, T}
    print(io, "q($(getvardescriptor(m))) = ")
    return print(io, getinitinfo(m))
end

function Base.show(
        io::IO, m::InitObject{S, T}
    ) where {S <: InitDescriptor{InitMessage}, T}
    print(io, "μ($(getvardescriptor(m))) = ")
    return print(io, getinitinfo(m))
end

struct InitSpecification
    init_objects::Vector
    submodel_init::Vector
end

InitSpecification() = InitSpecification([], [])

function Base.show(io::IO, c::InitSpecification)
    indent = get(io, :indent, 1)
    head = get(io, :head, true)
    if head
        print(io, "Initial state: \n")
    else
        print(io, "\n")
    end
    for init in getinitobjects(c)
        print(io, "  "^indent)
        print(io, init)
        print(io, "\n")
    end
    for submodel in getsubmodelinit(c)
        print(io, "  "^indent)
        print(io, submodel)
        print(io, "\n")
    end
    return
end

getinitobjects(m::InitSpecification) = m.init_objects
getsubmodelinit(m::InitSpecification) = m.submodel_init
getspecificsubmodelinit(m::InitSpecification) =
    filter(m -> is_specificsubmodelinit(m), getsubmodelinit(m))
getgeneralsubmodelinit(m::InitSpecification) =
    filter(m -> is_generalsubmodelinit(m), getsubmodelinit(m))

# TODO experiment with `findfirst` instead of `get` in benchmarks
getspecificsubmodelinit(m::InitSpecification, tag::Any) =
    get(filter(m -> getsubmodel(m) == tag, getsubmodelinit(m)), 1, nothing)
getgeneralsubmodelinit(m::InitSpecification, fform::Any) =
    get(filter(m -> getsubmodel(m) == fform, getsubmodelinit(m)), 1, nothing)

struct SpecificSubModelInit
    tag::GraphPPL.FactorID
    init_objects::InitSpecification
end

getsubmodel(c::SpecificSubModelInit) = c.tag
getinitobjects(c::SpecificSubModelInit) = c.init_objects
Base.push!(m::SpecificSubModelInit, o) = push!(m.init_objects, o)
SpecificSubModelInit(tag::GraphPPL.FactorID) =
    SpecificSubModelInit(tag, InitSpecification())
is_specificsubmodelinit(m::SpecificSubModelInit) = true
is_specificsubmodelinit(m) = false
getkey(m::SpecificSubModelInit) = getsubmodel(m)

struct GeneralSubModelInit
    fform::Any
    init_objects::InitSpecification
end

getsubmodel(c::GeneralSubModelInit) = c.fform
getinitobjects(c::GeneralSubModelInit) = c.init_objects
Base.push!(m::GeneralSubModelInit, o) = push!(m.init_objects, o)
GeneralSubModelInit(fform::Any) =
    GeneralSubModelInit(fform, InitSpecification())
is_generalsubmodelinit(m::GeneralSubModelInit) = true
is_generalsubmodelinit(m) = false
getkey(m::GeneralSubModelInit) = getsubmodel(m)

const SubModelInit = Union{GeneralSubModelInit, SpecificSubModelInit}

function Base.show(io::IO, init::SubModelInit)
    return print(
        IOContext(io, (:indent => get(io, :indent, 0) + 2), (:head => false)),
        "Init for submodel ",
        getsubmodel(init),
        " = ",
        getinitobjects(init),
    )
end

function Base.push!(m::InitSpecification, o::InitObject)
    if getvardescriptor(o) ∈ getvardescriptor.(getinitobjects(m))
        @warn "Variable $(getvardescriptor(getvardescriptor(o))) is initialized multiple times. The last initialization will be used."
        filter!(
            x ->
            getvardescriptor(getvardescriptor(x)) ≠
                getvardescriptor(getvardescriptor(o)),
            m.init_objects,
        )
    end
    return push!(m.init_objects, o)
end
Base.push!(m::InitSpecification, o::SubModelInit) = push!(m.submodel_init, o)

default_init(any) = EmptyInit

function apply_init!(model::Model, init::InitSpecification)
    return apply_init!(model, GraphPPL.get_principal_submodel(model), init)
end

function apply_init!(model::Model, context::Context, init::InitSpecification)
    for init_obj in getinitobjects(init)
        apply_init!(model, context, init_obj)
    end
    for (factor_id, child) in pairs(children(context))
        inline_init = get(get_options(child), :initialization, nothing)
        if (submodel = getspecificsubmodelinit(init, factor_id)) !== nothing
            apply_init!(model, child, getinitobjects(submodel))
        elseif (submodel = getgeneralsubmodelinit(init, get_functional_form(factor_id))) !==
                nothing
            apply_init!(model, child, getinitobjects(submodel))
        elseif inline_init !== nothing
            apply_init!(model, child, inline_init)
        else
            apply_init!(model, child, default_init(get_functional_form(factor_id)))
        end
    end
    return
end

function apply_init!(
        model::Model,
        context::Context,
        init::InitObject{S, T} where {S <: InitDescriptor, T},
    )
    variable = getvardescriptor(getvardescriptor(init))
    name = GraphPPL.get_name(variable)
    GraphPPL.has_variable(context, name) || throw_unknown_init_variable(context, name)
    nodes = unroll(GraphPPL.get_variable(context, variable))
    return apply_init!(model, context, init, nodes)
end

function throw_unknown_init_variable(context, name)
    known = GraphPPL.collect_names!(Set{Symbol}(), context; children = false)
    near = GraphPPL.nearest_name(name, known)
    hint = isnothing(near) ? string("The model has the variables ", join(("`$n`" for n in sort!(collect(known))), ", "), ".") : "Did you mean `$near`?"
    throw(ArgumentError("`@initialization` sets a value for `$name`, but the model has no variable with that name. $hint"))
end

apply_init!(
    model::Model,
    context::Context,
    init::InitObject{S, T} where {S <: InitDescriptor, T},
    node::VariableNodeLabel,
) = save_init!(model, node, init)

function apply_init!(
        model::Model,
        context::Context,
        init::InitObject{S, T} where {S <: InitDescriptor, T},
        nodes::AbstractArray{VariableNodeLabel},
    )
    for node in vec(nodes)
        save_init!(model, node, init)
    end
    return
end

function apply_init!(
        model::Model,
        context::Context,
        init::InitObject{S, T},
        nodes::AbstractArray{VariableNodeLabel},
    ) where {S <: InitDescriptor, T <: AbstractArray}
    # The values pair with the positions of `nodes` in iteration order, as in `zip(nodes, values)`.
    # A sparse array skips its unassigned positions, so each node gets the value at its own index.
    for (index, marginal) in zip(CartesianIndices(size(nodes)), getinitinfo(init))
        isassigned(nodes, Tuple(index)...) || continue
        save_init!(model, nodes[index], InitObject(getvardescriptor(init), marginal))
    end
    return
end

const InitMsgExtraKey = GraphPPL.NodeDataExtraKey{:init_msg, Any}()
const InitMarExtraKey = GraphPPL.NodeDataExtraKey{:init_mar, Any}()

save_init!(
    model::Model, node::VariableNodeLabel, init::InitObject{S, T}
) where {S <: InitDescriptor{InitMessage}, T} =
    save_init!(model, node, init, InitMsgExtraKey)
save_init!(
    model::Model, node::VariableNodeLabel, init::InitObject{S, T}
) where {S <: InitDescriptor{InitMarginal}, T} =
    save_init!(model, node, init, InitMarExtraKey)

function save_init!(
        model::Model, node::VariableNodeLabel, init::InitObject{S, T} where {S, T}, key
    )
    nodedata = GraphPPL.get_variable_data(model, node)
    return if !GraphPPL.has_extra(nodedata, key)
        GraphPPL.set_extra!(nodedata, key, getinitinfo(init))
    end
end

struct NoInit end

"""
    InitializationPlugin(init)

A plugin that adds initialization information to the factor nodes of the model.
"""
struct InitializationPlugin{I}
    initialization::I
end

InitializationPlugin() = InitializationPlugin(NoInit())
InitializationPlugin(::Nothing) = InitializationPlugin(NoInit())

# `from_priors` is written by the `FromPriors` strategy, see `initialization_strategy.jl`
GraphPPL.variable_fields(::Type{<:InitializationPlugin}) =
    @NamedTuple{init_msg::Any, init_mar::Any, from_priors::Any}

function GraphPPL.on_model!(
        plugin::InitializationPlugin{NoInit}, model::Model
    )
    apply_init!(model, default_init(get_functional_form(GraphPPL.get_context(model))))
    return nothing
end

function GraphPPL.on_model!(plugin::InitializationPlugin, model::Model)
    apply_init!(model, plugin.initialization)
    return nothing
end

check_for_returns_init = (x) -> GraphPPL.check_for_returns(x; tag = "init")

function check_for_trailing_commas(e::Expr)
    if @capture(e, (a_ = (b_, c_) = d_))
        error(
            "Trailing comma in init specification detected, please place every init statement on a new line without trailing commas.",
        )
    end
    return e
end

function add_init_construction(e::Expr)
    if @capture(
            e,
            (
                function m_name_(m_args__; m_kwargs__)
                    c_body_
                end
            ) | (
                function m_name_(m_args__)
                    c_body_
                end
            )
        )
        m_kwargs = m_kwargs === nothing ? [] : m_kwargs
        return quote
            function $m_name($(m_args...); $(m_kwargs...))
                __init__ = RxInfer.InitSpecification()
                $c_body
                return __init__
            end
        end
    else
        return quote
            let __init__ = RxInfer.InitSpecification()
                $e
                __init__
            end
        end
    end
end

function create_submodel_init(e::Expr)
    if @capture(
            e, (
                for init in submodel_
                    body__
                end
            )
        )
        if @capture(submodel, (name_, index_))
            submodel_constructor = :(
                RxInfer.SpecificSubModelInit(
                    RxInfer.GraphPPL.FactorID($name, $index)
                )
            )
        else
            submodel_constructor = :(RxInfer.GeneralSubModelInit($submodel))
        end
        return quote
            let __outer_init__ = __init__
                let __init__ = $submodel_constructor
                    $(body...)
                    push!(__outer_init__, __init__)
                end
            end
        end
    else
        return e
    end
end

"""
    convert_init_variables(e::Expr)

Converts all variable references on the left-hand side of an init specification to IndexedVariable calls.

# Arguments
- `e::Expr`: The expression to convert.

# Returns
- `Expr`: The resulting expression with all variable references converted to IndexedVariable calls.
"""
function convert_init_variables(e::Expr)
    if @capture(e, (fform_(var_) = init_obj_))
        var = GraphPPL.__convert_to_indexed_statement(var)
        return quote
            $fform($(var)) = $init_obj
        end
    end
    return e
end

what_walk(::typeof(convert_init_variables)) =
    walk_until_occurrence(:(lhs_ -> rhs_))

resolve_parametrization(fform, args::NamedTuple) = begin
    backend = ReactiveMPGraphPPLBackend(Static.True())
    aliased_interfaces = GraphPPL.get_interface_aliases(
        GraphPPL.get_interface_aliases(backend, fform),
        GraphPPL.StaticInterfaces(keys(args)),
    )
    aliased_fform = GraphPPL.get_factor_alias(backend, fform, aliased_interfaces)
    GraphPPL.__evaluate_functional_form(aliased_fform, values(args))
end

resolve_parametrization(fform, args::GraphPPL.MixedArguments) =
    GraphPPL.__evaluate_functional_form(fform, args)

resolve_parametrization(fform, args) = begin
    backend = ReactiveMPGraphPPLBackend(Static.True())
    parametrization = GraphPPL.get_default_parametrization(
        backend, GraphPPL.Atomic(), fform, args
    )
    if length(parametrization) == 1 && first(keys(parametrization)) == :in
        return fform(args...)
    end
    resolve_parametrization(fform, parametrization)
end

resolve_init_args(arg::Expr) = begin
    if @capture(arg, (kw_ = val_))
        :($kw = $val)
    else
        arg
    end
end

resolve_init_args(arg::Any) = arg

"""
    convert_init_fform(init_obj::Expr)

Converts distribution constructor calls with (kw)args to use RxInfer.convert_fform.
Skips conversion for special functions like `vague()` and `huge()`.
"""
function convert_init_fform(e::Expr)
    if @capture(e, (fform_(args__; kwargs__)) | (fform_(args__)))
        args = GraphPPL.combine_args(args, kwargs)
        if @capture(args, (arg__,))
            args = Expr(:tuple, map(resolve_init_args, arg)...)
        end
        return quote
            RxInfer.resolve_parametrization($fform, $args)
        end
    end
    return e
end

what_walk(::typeof(convert_init_fform)) = walk_until_occurrence(:(lhs_ -> rhs_))

"""
    convert_init_object(e::Expr)

Converts a variable init or a factor init call on the left-hand side of an init specification to an `RxInfer.InitObject`.

# Arguments
- `e::Expr`: The expression to convert.

# Returns
- `Expr`: The resulting expression with the variable reference or factor function call converted to an `RxInfer.InitObject`.
"""
function convert_init_object(e::Expr)
    if @capture(e, (fform_(var_) = init_obj_))
        form = nothing
        if fform == :q
            form = :(RxInfer.InitMarginal())
        elseif fform == :μ
            form = :(RxInfer.InitMessage())
        end
        init_obj = convert_init_fform(init_obj)
        return quote
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor($form, $var), $init_obj
                ),
            )
        end
    else
        return e
    end
end

function init_macro_interior(init_body::Expr)
    init_body = GraphPPL.apply_pipeline(init_body, check_for_trailing_commas)
    init_body = GraphPPL.apply_pipeline(
        init_body, (x) -> check_for_returns_init(x)
    )
    init_body = add_init_construction(init_body)
    init_body = GraphPPL.apply_pipeline(init_body, create_submodel_init)
    init_body = GraphPPL.apply_pipeline(init_body, convert_init_variables)
    init_body = GraphPPL.apply_pipeline(init_body, convert_init_object)
    return init_body
end

"""
    @initialization begin ... end 
        or
    @initialization function f_name() ... end

Macro for specifying the initialization state of a model: initial marginals and messages. 
Accepts either a function or a block of code and is applied to a model through the `infer` function.

Examples:
    @initialization begin
        # Initialize the marginal for the variable x
        q(x) = vague(NormalMeanVariance)

        # Initialize the message for the variable z
        μ(z) = vague(NormalMeanVariance)

        # Specify the initialization for a submodel of type `submodel`
        for init in submodel
            q(t) = vague(NormalMeanVariance)
        end 
    end

See the full guide:
https://docs.rxinfer.com/stable/manuals/inference/initialization/ 
"""
macro initialization(init_body)
    return esc(RxInfer.init_macro_interior(init_body))
end

const EmptyInit = @initialization begin end
