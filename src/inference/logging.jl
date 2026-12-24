# What a session records about a call of `infer`, and the summary of these calls.

struct InferenceLoggedDataEntry
    name
    type
    size
    elsize
end

# Very safe by default, logging should not crash if we don't know how to parse the data entry
log_data_entry(data) =
    InferenceLoggedDataEntry(:unknown, :unknown, :unknown, :unknown)
log_data_entry(data::Pair) = log_data_entry(first(data), last(data))

log_data_entry(name::Union{Symbol, String}, data) =
    log_data_entry(name, Base.IteratorSize(data), data)
log_data_entry(name::Union{Symbol, String}, _, data) =
    InferenceLoggedDataEntry(name, typeof(data), :unknown, :unknown)
log_data_entry(name::Union{Symbol, String}, ::Base.HasShape{0}, data) =
    InferenceLoggedDataEntry(name, typeof(data), (), ())
log_data_entry(name::Union{Symbol, String}, ::Base.HasShape, data) =
    InferenceLoggedDataEntry(
    name,
    typeof(data),
    log_data_entry_size(data),
    isempty(data) ? () : log_data_entry_size(first(data)),
)

log_data_entry_size(data) = log_data_entry_size(Base.IteratorSize(data), data)
log_data_entry_size(::Base.HasShape, data) = size(data)
log_data_entry_size(_, data) = ()

# Julia has `Base.HasLength` by default, which is quite bad because it fallbacks here
# for structures that has nothing to do with being iterators nor implement `length`,
# Better to be safe here and simply return :unknown
log_data_entry(name::Union{Symbol, String}, ::Base.HasLength, data) =
    InferenceLoggedDataEntry(name, typeof(data), :unknown, :unknown)

# Very safe by default, logging should not crash if we don't know how to parse the data entry
log_data_entries(data) = :unknown

log_data_entries(data::Union{NamedTuple, Dict}) =
    log_data_entries_from_pairs(pairs(data))
log_data_entries_from_pairs(pairs) =
    collect(Iterators.map(log_data_entry, pairs))

function Base.show(io::IO, entry::InferenceLoggedDataEntry)
    return print(
        io,
        "data: ",
        entry.name,
        " (type=",
        entry.type,
        ", size=",
        entry.size,
        ", elsize=",
        entry.elsize,
        ")",
    )
end

struct InferenceLoggedDictNTEntries
    base_type::Symbol
    entries::Vector{InferenceLoggedDataEntry}
end

# Very safe by default, logging should not crash if we don't know how to parse the dict/nt entry
log_dictnt_entries(data) = string(typeof(data))

log_dictnt_entries(data::Dict) =
    InferenceLoggedDictNTEntries(:Dict, log_data_entries(data))
log_dictnt_entries(data::NamedTuple) =
    InferenceLoggedDictNTEntries(:NamedTuple, log_data_entries(data))

function Base.show(io::IO, entry::InferenceLoggedDictNTEntries)
    entries_str = join(map(e -> "$(e.name)::$(e.type)", entry.entries), ", ")
    return print(io, entry.base_type, ": ", entries_str)
end

function summarize_invokes(io::IO, ::Val{:inference}, invokes; n_last = 5)
    # Count unique models
    unique_models = length(
        unique(get(i.context, :model_name, nothing) for i in invokes)
    )

    println(io, "\nInference specific:")
    println(io, "  Unique models: $unique_models")

    # Show last N invokes in a table format
    return if !isempty(invokes)
        println(
            io,
            "\nLast $n_last invokes, use `n_last` keyword argument to see more or less.",
        )
        println(
            io,
            "*  Note that benchmarking with `BenchmarkTools` or similar will pollute the session with test invokes.",
        )
        println(
            io,
            "   It is advised to explicitly pass `session = nothing` when benchmarking code involving the `infer` function.",
        )

        println(io, "\nLegend:")
        println(io, "  ✓ - Present/Success   ✗ - Absent/Failure   ⚠ - Error")

        # Prepare data for the table
        last_invokes = collect(
            Iterators.take(Iterators.reverse(invokes), n_last)
        )
        data = Matrix{String}(undef, length(last_invokes), 9)

        for (i, invoke) in enumerate(last_invokes)
            # Basic info
            invoke_id = string(invoke.id)[1:8] * "..."
            status = invoke.status === :success ? "✓" : "✗"
            duration = round(
                Dates.value(
                    Dates.Millisecond(
                        invoke.execution_end - invoke.execution_start
                    ),
                );
                digits = 2,
            )
            model = get(invoke.context, :model_name, nothing)
            model = model === nothing ? "N/A" : string(model)

            # Features present
            has_constraints = haskey(invoke.context, :constraints) ? "✓" : "✗"
            has_meta = haskey(invoke.context, :meta) ? "✓" : "✗"
            has_init = haskey(invoke.context, :initialization) ? "✓" : "✗"

            # Data info
            data_entries = get(invoke.context, :data, nothing)
            data_str =
            if data_entries isa Vector{InferenceLoggedDataEntry} &&
                    !isempty(data_entries)
                join(map(e -> string(e.name), data_entries), ",")
            else
                "N/A"
            end

            # Error info if present
            error_str = get(invoke.context, :error, "")
            error_str = isempty(error_str) ? "" : "⚠"

            data[i, 1] = invoke_id
            data[i, 2] = status
            data[i, 3] = "$(duration)ms"
            data[i, 4] = model
            data[i, 5] = has_constraints
            data[i, 6] = has_meta
            data[i, 7] = has_init
            data[i, 8] = data_str
            data[i, 9] = error_str
        end

        column_labels = [
            "ID",
            "Status",
            "Duration",
            "Model",
            "Cstr",
            "Meta",
            "Init",
            "Data",
            "Error",
        ]
        summarize_invokes_pretty_table(
            summarize_invokes,
            io,
            data;
            column_labels = column_labels,
            maximum_data_column_widths = [12, 6, 10, 25, 6, 6, 6, 20, 6],
            line_breaks = true,
        )
    end
end

# This will be overridden in the `PrettyTablesExt.jl` if `PrettyTables.jl` is installed
function summarize_invokes_pretty_table(f::Any, io::IO, data; kwargs...)
    print(
        io,
        "\n !! PrettyTables.jl is not installed, skipping the pretty table output.       !! \n !! Install the `PrettyTables.jl` package to see the nicely formatted output. !! \n",
    )
    println(io)
    if haskey(kwargs, :column_labels)
        println(io, kwargs[:column_labels])
    end
    print(io, data)
    return println(io)
end

function log_inference_arguments!(ctx, arguments, batch_arguments, streaming_arguments, @nospecialize(options))
    (; model, data, constraints, meta, initialization, fallback) = arguments
    (; datastream, autoupdates, historyvars, keephistory) = streaming_arguments
    ctx[:model_name] = string(GraphPPL.get_model(model))
    ctx[:model] = GraphPPL.get_source(model)
    ctx[:data] = log_data_entries(data)

    !isnothing(datastream) && (ctx[:datastream_type] = eltype(datastream))
    !isnothing(constraints) &&
        (ctx[:constraints] = GraphPPL.source_code(constraints))
    !isnothing(meta) && (ctx[:meta] = GraphPPL.source_code(meta))
    !isnothing(autoupdates) && (ctx[:autoupdates] = repr(autoupdates))
    !isnothing(initialization) && (ctx[:initialization] = repr(initialization))
    !isnothing(fallback) && (ctx[:fallback] = repr(fallback))
    ctx[:returnvars] = log_dictnt_entries(arguments.returnvars)
    ctx[:predictvars] = log_dictnt_entries(batch_arguments.predictvars)
    ctx[:historyvars] = log_dictnt_entries(historyvars)
    !isnothing(keephistory) && (ctx[:keephistory] = keephistory)

    ctx[:iterations] = arguments.iterations
    ctx[:free_energy] = arguments.free_energy
    ctx[:allow_node_contraction] = arguments.allow_node_contraction
    ctx[:showprogress] = batch_arguments.showprogress
    ctx[:catch_exception] = batch_arguments.catch_exception

    ctx[:callbacks] = log_dictnt_entries(arguments.callbacks)
    ctx[:annotations] = log_dictnt_entries(arguments.annotations)
    ctx[:options] = log_dictnt_entries(options)
    return nothing
end
