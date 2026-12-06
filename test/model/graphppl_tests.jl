@testitem "error_datavar_constvar_randomvar" begin
    import RxInfer: error_datavar_constvar_randomvar
    import GraphPPL: apply_pipeline
    import MacroTools: @capture

    input = :(a = randomvar())
    @test @capture(
        apply_pipeline(input, error_datavar_constvar_randomvar), error(_)
    )

    input = :(a = datavar())
    @test @capture(
        apply_pipeline(input, error_datavar_constvar_randomvar), error(_)
    )

    input = :(a = constvar())
    @test @capture(
        apply_pipeline(input, error_datavar_constvar_randomvar), error(_)
    )

    input = :(x ~ Normal(mean = 0.0, var = 1.0))
    @test apply_pipeline(input, error_datavar_constvar_randomvar) == input
end

@testitem "compose_simple_operators_with_brackets pipeline" begin
    import RxInfer: compose_simple_operators_with_brackets
    import GraphPPL: apply_pipeline

    input = :(s ~ s1 + s2 + s3 + s4 + s5)
    output = :(s ~ (((s1 + s2) + s3) + s4) + s5)
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    input = :(s ~ (s1 + s2) + s3 + (s4 + s5))
    output = :(s ~ (((s1 + s2) + s3) + (s4 + s5)))
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    input = :(s ~ (s1 + s2) + (s3 + (s4 + s5)))
    output = :(s ~ (s1 + s2) + (s3 + (s4 + s5)))
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    input = :(s ~ Normal(μ = s1 + s2 + s3 + s4 + s5, 1.0))
    output = :(s ~ Normal(μ = (((s1 + s2) + s3) + s4) + s5, 1.0))
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    input = :(s ~ Normal(μ = s1 + s2 + s3 + s4 + s5, 1.0) where {a = 1})
    output = :(s ~ Normal(μ = (((s1 + s2) + s3) + s4) + s5, 1.0) where {a = 1})
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    # If not `~` should not change
    input = :(s = s1 + s2 + s3 + s4 + s5)
    output = :(s = s1 + s2 + s3 + s4 + s5)
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    input = :(s ~ s1 * s2 * s3 * s4 * s5)
    output = :(s ~ (((s1 * s2) * s3) * s4) * s5)
    @test apply_pipeline(input, compose_simple_operators_with_brackets) ==
        output

    input = :(s := s1 * s2 * s3 + s4 + s5)
    output = :(s := (((s1 * s2) * s3) + s4) + s5)
    @test apply_pipeline(input, compose_simple_operators_with_brackets) == output

    input = :(s := s1 * s2 * s3 where {meta = :keep})
    output = :(s := (s1 * s2) * s3 where {meta = :keep})
    @test apply_pipeline(input, compose_simple_operators_with_brackets) == output
end

@testitem "inject_tilderhs_aliases" begin
    import RxInfer: inject_tilderhs_aliases
    import GraphPPL: apply_pipeline
    import MacroTools: prettify

    input = :(a ~ b || c)
    output = :(a ~ StandardMessagePassingRules.OR(b, c))
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(b || c)
    output = :(b || c)
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(a ~ b && c)
    output = :(a ~ StandardMessagePassingRules.AND(b, c))
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(b && c)
    output = :(b && c)
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(a ~ b -> c)
    output = :(a ~ StandardMessagePassingRules.IMPLY(b, c))
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(a = b -> b + 1)
    output = :(a = b -> b + 1)
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(a ~ ¬b)
    output = :(a ~ StandardMessagePassingRules.NOT(b))
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)

    input = :(a ~ !b)
    output = :(a ~ StandardMessagePassingRules.NOT(b))
    @test prettify(apply_pipeline(input, inject_tilderhs_aliases)) ==
        prettify(output)
end

@testitem "`@define_factor_node` should properly define `GraphPPL` backend specific information" begin
    import RxInfer: ReactiveMPGraphPPLBackend
    import GraphPPL
    using Static

    struct CustomStochasticNodeForGraphPPLTests1 end

    @define_factor_node(
        node = CustomStochasticNodeForGraphPPLTests1,
        type = Stochastic,
        interfaces = [:out, (:x, aliases = [:xx]), (:y, aliases = [:yy]), :z],
    )

    backend = ReactiveMPGraphPPLBackend(Static.False())

    @test GraphPPL.NodeBehaviour(
        backend, CustomStochasticNodeForGraphPPLTests1
    ) === GraphPPL.Stochastic()
    @test GraphPPL.NodeType(backend, CustomStochasticNodeForGraphPPLTests1) ===
        GraphPPL.Atomic()
    @test GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests1, 4
    ) === GraphPPL.StaticInterfaces((:out, :x, :y, :z))
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests1, 1
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests1, 2
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests1, 3
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests1, 5
    )
    @test GraphPPL.default_parametrization(
        backend,
        GraphPPL.Atomic(),
        CustomStochasticNodeForGraphPPLTests1,
        (1, 2, 3),
    ) === (x = 1, y = 2, z = 3)
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend,
        GraphPPL.Atomic(),
        CustomStochasticNodeForGraphPPLTests1,
        (1, 2),
    )
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend,
        GraphPPL.Atomic(),
        CustomStochasticNodeForGraphPPLTests1,
        (1, 2, 3, 4),
    )

    function f_for_graphppl_tests1 end

    @define_factor_node(
        node = f_for_graphppl_tests1,
        type = Deterministic,
        interfaces = [:out, :in1, :in2],
    )

    @test GraphPPL.NodeBehaviour(backend, f_for_graphppl_tests1) ===
        GraphPPL.Deterministic()
    @test GraphPPL.NodeType(backend, f_for_graphppl_tests1) ===
        GraphPPL.Atomic()
    @test GraphPPL.interfaces(backend, f_for_graphppl_tests1, 3) ===
        GraphPPL.StaticInterfaces((:out, :in1, :in2))
    @test_throws ErrorException GraphPPL.interfaces(
        backend, f_for_graphppl_tests1, 1
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, f_for_graphppl_tests1, 2
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, f_for_graphppl_tests1, 4
    )
    @test GraphPPL.default_parametrization(
        backend, GraphPPL.Atomic(), f_for_graphppl_tests1, (1, 2)
    ) === (in1 = 1, in2 = 2)
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend, GraphPPL.Atomic(), f_for_graphppl_tests1, (1,)
    )
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend, GraphPPL.Atomic(), f_for_graphppl_tests1, (1, 2, 3)
    )
end

@testitem "`@define_factor_node` should properly define `GraphPPL` backend specific information with node contraction allowed" begin
    import RxInfer: ReactiveMPGraphPPLBackend
    import GraphPPL
    import Static

    struct CustomStochasticNodeForGraphPPLTests2 end

    @define_factor_node(
        node = CustomStochasticNodeForGraphPPLTests2,
        type = Stochastic,
        interfaces = [:out, (:x, aliases = [:xx]), (:y, aliases = [:yy]), :z],
    )

    backend = ReactiveMPGraphPPLBackend(Static.True())

    @test GraphPPL.NodeBehaviour(
        backend, CustomStochasticNodeForGraphPPLTests2
    ) === GraphPPL.Stochastic()
    @test GraphPPL.NodeType(backend, CustomStochasticNodeForGraphPPLTests2) ===
        GraphPPL.Atomic()
    @test GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests2, 4
    ) === GraphPPL.StaticInterfaces((:out, :x, :y, :z))
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests2, 1
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests2, 2
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests2, 3
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, CustomStochasticNodeForGraphPPLTests2, 5
    )
    @test GraphPPL.default_parametrization(
        backend,
        GraphPPL.Atomic(),
        CustomStochasticNodeForGraphPPLTests2,
        (1, 2, 3),
    ) === (x = 1, y = 2, z = 3)
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend,
        GraphPPL.Atomic(),
        CustomStochasticNodeForGraphPPLTests2,
        (1, 2),
    )
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend,
        GraphPPL.Atomic(),
        CustomStochasticNodeForGraphPPLTests2,
        (1, 2, 3, 4),
    )

    function f_for_graphppl_tests2 end

    @define_factor_node(
        node = f_for_graphppl_tests2,
        type = Deterministic,
        interfaces = [:out, :in1, :in2],
    )

    @test GraphPPL.NodeBehaviour(backend, f_for_graphppl_tests2) ===
        GraphPPL.Deterministic()
    @test GraphPPL.NodeType(backend, f_for_graphppl_tests2) ===
        GraphPPL.Atomic()
    @test GraphPPL.interfaces(backend, f_for_graphppl_tests2, 3) ===
        GraphPPL.StaticInterfaces((:out, :in1, :in2))
    @test_throws ErrorException GraphPPL.interfaces(
        backend, f_for_graphppl_tests2, 1
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, f_for_graphppl_tests2, 2
    )
    @test_throws ErrorException GraphPPL.interfaces(
        backend, f_for_graphppl_tests2, 4
    )
    @test GraphPPL.default_parametrization(
        backend, GraphPPL.Atomic(), f_for_graphppl_tests2, (1, 2)
    ) === (in1 = 1, in2 = 2)
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend, GraphPPL.Atomic(), f_for_graphppl_tests2, (1,)
    )
    @test_throws ErrorException GraphPPL.default_parametrization(
        backend, GraphPPL.Atomic(), f_for_graphppl_tests2, (1, 2, 3)
    )
end

@testitem "Backend Tests" begin
    import GraphPPL
    import Static
    import RxInfer: ReactiveMPGraphPPLBackend

    @test GraphPPL.instantiate(ReactiveMPGraphPPLBackend{Static.True}) ==
        ReactiveMPGraphPPLBackend(Static.True())
    @test GraphPPL.instantiate(ReactiveMPGraphPPLBackend{Static.False}) ==
        ReactiveMPGraphPPLBackend(Static.False())
    @test GraphPPL.instantiate(ReactiveMPGraphPPLBackend) ==
        ReactiveMPGraphPPLBackend(Static.False())

    # A function no package declares is a Delta node: deterministic, and atomic through the
    # `DefaultBackend` whether node contraction is allowed or not.
    @test !RxInfer.isdeclarednode(sum)
    @test GraphPPL.NodeBehaviour(
        ReactiveMPGraphPPLBackend(Static.True()), sum
    ) === GraphPPL.Deterministic()
    @test GraphPPL.NodeType(ReactiveMPGraphPPLBackend(Static.True()), sum) ==
        GraphPPL.Atomic()
    @test GraphPPL.NodeType(ReactiveMPGraphPPLBackend(Static.False()), sum) ==
        GraphPPL.Atomic()
end
