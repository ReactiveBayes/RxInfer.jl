import BayesBase: CountingReal
import ReactiveMP: score

"""
    BetheFreeEnergy(T; cavity = false)

Implements a reactive stream for Bethe Free Energy values. 
Must be used in combination with the `score` function of `ReactiveMP.jl`.

# Arguments
- `::Type{T}`: a type of the counting real number, e.g. `Float64`. Set to `Real` by default, otherwise the inference procedure is not automatically differentiable.

# Keywords
- `cavity`: whether to compute the free energy of cavity propagation (the `site_policy` option),
  in which a node without rules takes its term from its cavities,
  `ReactiveMP.FactorBoundFreeEnergy(cavity = true)`. The sums and the stream are the same as
  without sites, with one value per iteration.
"""
struct BetheFreeEnergy{T}
    cavity::Bool
    function BetheFreeEnergy(::Type{T}; cavity::Bool = false) where {T}
        return new{T}(cavity)
    end
end

"""
A plugin for GraphPPL graph engine that adds the Bethe Free Energy objective computation to the nodes of the model.
"""
struct ReactiveMPFreeEnergyPlugin{O}
    objective::O
end

getobjective(plugin::ReactiveMPFreeEnergyPlugin) = plugin.objective

const ReactiveMPExtraBetheFreeEnergyStreamKey = GraphPPL.NodeDataExtraKey{
    :bfe_stream, Any,
}()

GraphPPL.variable_fields(::Type{<:ReactiveMPFreeEnergyPlugin}) = @NamedTuple{bfe_stream::Any}
GraphPPL.factor_fields(::Type{<:ReactiveMPFreeEnergyPlugin}) = @NamedTuple{bfe_stream::Any}

GraphPPL.on_model!(plugin::ReactiveMPFreeEnergyPlugin, model::Model) =
    set_free_energy_streams!(getobjective(plugin), model)

function set_free_energy_streams!(objective::BetheFreeEnergy{T}, model::Model) where {T}
    for label in get_factors(model)
        node = get_factor_data(model, label)
        bfe_stream = score(
            __as_counting_real_type(T),
            FactorBoundFreeEnergy(cavity = objective.cavity),
            get_extra(node, ReactiveMPExtraFactorNodeKey),
            node_algorithm(model, label),
            nothing,
        )
        set_extra!(node, ReactiveMPExtraBetheFreeEnergyStreamKey, bfe_stream)
    end

    for label in get_variables(model)
        node = get_variable_data(model, label)
        is_random(node) || continue
        bfe_stream = score(
            __as_counting_real_type(T),
            VariableBoundEntropy(),
            get_extra(node, ReactiveMPExtraVariableKey),
            nothing,
        )
        set_extra!(node, ReactiveMPExtraBetheFreeEnergyStreamKey, bfe_stream)
    end

    return nothing
end

function score(
        model::ProbabilisticModel, ::BetheFreeEnergy{T}, diagnostic_checks
    ) where {T}
    nodes = nodes_by_kind(model)
    node_bound_free_energies = map(nodes.factors) do nodedata
        stream = get_extra(nodedata, ReactiveMPExtraBetheFreeEnergyStreamKey)
        return apply_diagnostic_check(diagnostic_checks, nodedata, stream)
    end

    variable_bound_entropies = map(nodes.randoms) do nodedata
        stream = get_extra(nodedata, ReactiveMPExtraBetheFreeEnergyStreamKey)
        return apply_diagnostic_check(diagnostic_checks, nodedata, stream)
    end

    CT = __as_counting_real_type(T)

    node_bound_free_energies_sum = collectLatest(
        CT, CT, node_bound_free_energies, sumreduce
    )
    variable_bound_entropies_sum = collectLatest(
        CT, CT, variable_bound_entropies, sumreduce
    )

    degree_fn =
        (nodedata::GraphPPL.NodeDataRecord) ->
    ReactiveMP.degree(get_extra(nodedata, ReactiveMPExtraVariableKey))

    data_point_entropies_n = mapreduce(degree_fn, +, nodes.datas; init = 0)
    constant_point_entropies_n = mapreduce(degree_fn, +, nodes.constants; init = 0)
    hidden_point_entropies_n = mapreduce(nodedata -> get_extra(nodedata, ReactiveMPExtraHiddenConstantsKey, 0), +, nodes.factors; init = 0)

    point_entropies = CountingReal(
        T,
        data_point_entropies_n +
            constant_point_entropies_n +
            hidden_point_entropies_n,
    )

    bfe_stream =
        combineLatest(
        (node_bound_free_energies_sum, variable_bound_entropies_sum),
        PushNew(),
    ) |> map(T, d -> float(d[1] + d[2] - point_entropies))

    return apply_diagnostic_check(diagnostic_checks, nothing, bfe_stream)
end

# Diagnostic checks

function apply_diagnostic_check(
        ::ObjectiveDiagnosticCheckNaNs, node::FactorNodeData, stream
    )
    error_fn = let node = node
        (_) -> lazy"""
        Failed to compute node bound free energy component. The result is `NaN`.
        Use `free_energy_diagnostics` keyword argument in the `inference` function to suppress this error.
        $(node)
        """
    end
    return stream |> error_if(check_isnan, error_fn)
end

function apply_diagnostic_check(
        ::ObjectiveDiagnosticCheckNaNs,
        variable::VariableNodeData,
        stream,
    )
    error_fn = let variable = variable
        (_) -> lazy"""
        Failed to compute variable bound free energy component for `$(variable)` variable. The result is `NaN`.
        Use `free_energy_diagnostics` keyword argument in the `inference` function to suppress this error.
        """
    end
    return stream |> error_if(check_isnan, error_fn)
end

function apply_diagnostic_check(
        ::ObjectiveDiagnosticCheckInfs, node::FactorNodeData, stream
    )
    error_fn = let node = node
        (_) -> lazy"""
        Failed to compute node bound free energy component. The result is `Inf`. 
        Use `diagnostic_checks` field in `BetheFreeEnergy` constructor or `free_energy_diagnostics` keyword argument in the `inference` function to suppress this error.
        $(node)
        """
    end
    return stream |> error_if(check_isinf, error_fn)
end

function apply_diagnostic_check(
        ::ObjectiveDiagnosticCheckInfs,
        variable::VariableNodeData,
        stream,
    )
    error_fn = let variable = variable
        (_) -> lazy"""
        Failed to compute variable bound free energy component for `$(variable)` variable. The result is `Inf`. 
        Use `diagnostic_checks` field in `BetheFreeEnergy` constructor or `free_energy_diagnostics` keyword argument in the `inference` function to suppress this error.
        """
    end
    return stream |> error_if(check_isinf, error_fn)
end

##

__as_counting_real_type(::Type{Real}) = CountingReal{<:Real}
__as_counting_real_type(::Type{T}) where {T <: Real} = CountingReal{T}
