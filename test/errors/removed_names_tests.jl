@testitem "a removed or moved name says what replaces it" begin
    using RxInfer: removed_name_hint

    @test contains(
        removed_name_hint(:BinomialPolya), "`using PolyaMessagePassingRules`"
    )
    # A node RxInfer loads has no hint: its name is defined.
    @test removed_name_hint(:Probit) === nothing
    @test contains(removed_name_hint(:ARMeta), "`ARVMP(form, order, stype)`")
    @test contains(
        removed_name_hint(Symbol("@rule")), "`@define_message_update_rule`"
    )
    @test contains(removed_name_hint(:DeltaMeta), "`DeltaApproximation(")
    @test removed_name_hint(:certainly_not_a_name) === nothing

    # The hint reaches the `UndefVarError` a user sees.
    err = try
        Core.eval(Module(), :(ARMeta(1)))
    catch e
        e
    end
    @test err isa UndefVarError && contains(
        sprint(showerror, err), "Hint: `ARMeta` is from ReactiveMP v6"
    )
end
