# The texts that the checks and the errors share: names of statements, variables, and priors.

statement_text(::Nothing) = "(unknown statement)"
statement_text(s) = s.code
location_text(::Nothing) = ""
location_text(s) = string("line ", s.line, " of `", s.model, "`")

prior_name(prior) = string(nameof(prior)) |> name -> replace(name, r"^(Mv)?(Normal|Gamma)(Mean|Weighted|Shape).*" => s"\1\2", "Fast" => "")
or_text(names) = join(unique(names), " or ")

# The variable as the statement has it, or its name
variable_text(data, ::Nothing) = string(GraphPPL.get_name(data))
variable_text(data, statement) = String(first(split(statement.code, r"\s*(\.~|~|:=)"; limit = 2)))

function short_message(cause)
    message = replace(sprint(showerror, cause), r"\s+" => " ")
    return length(message) > 160 ? string(first(message, 160), "…") : message
end
