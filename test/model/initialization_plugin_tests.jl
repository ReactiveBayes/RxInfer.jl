@testitem "InitDescriptor" begin
    using RxInfer
    import RxInfer: InitDescriptor, InitMessage, InitMarginal
    import GraphPPL: IndexedVariable

    @test @inferred(
        InitDescriptor(InitMessage(), GraphPPL.IndexedVariable(:x, nothing))
    ) == InitDescriptor{InitMessage}(
        InitMessage(), IndexedVariable(:x, nothing)
    )
    @test @inferred(
        InitDescriptor(InitMarginal(), GraphPPL.IndexedVariable(:x, nothing))
    ) == InitDescriptor{InitMarginal}(
        InitMarginal(), IndexedVariable(:x, nothing)
    )
end

@testitem "InitObject" begin
    using RxInfer
    import RxInfer: InitObject, InitDescriptor, InitMessage, InitMarginal

    @test @inferred(
        InitObject(
            InitDescriptor(
                InitMessage(), GraphPPL.IndexedVariable(:x, nothing)
            ),
            Normal(0, 10),
        )
    ) === InitObject(
        InitDescriptor(InitMessage(), GraphPPL.IndexedVariable(:x, nothing)),
        Normal(0, 10),
    )
    @test @inferred(
        InitObject(
            InitDescriptor(
                InitMarginal(), GraphPPL.IndexedVariable(:x, nothing)
            ),
            Normal(0, 10),
        )
    ) === InitObject(
        InitDescriptor(InitMarginal(), GraphPPL.IndexedVariable(:x, nothing)),
        Normal(0, 10),
    )

    @test occursin(
        r"μ\(x\) = ",
        repr(
            InitObject(
                InitDescriptor(
                    InitMessage(), GraphPPL.IndexedVariable(:x, nothing)
                ),
                Normal(0, 10),
            ),
        ),
    )
    @test occursin(
        r"q\(x\) = ",
        repr(
            InitObject(
                InitDescriptor(
                    InitMarginal(), GraphPPL.IndexedVariable(:x, nothing)
                ),
                Normal(0, 10),
            ),
        ),
    )
end

@testitem "SpecificSubModelInit" begin
    using RxInfer
    using GraphPPL
    import RxInfer:
        SpecificSubModelInit,
        InitSpecification,
        InitDescriptor,
        InitMarginal,
        InitObject,
        GeneralSubModelInit

    @model function dummymodel()
        x ~ Normal(mean = 0.0, var = 1.0)
        y ~ Normal(mean = x, var = 1.0)
    end

    @test SpecificSubModelInit(
        GraphPPL.FactorID(dummymodel, 1), InitSpecification()
    ) isa SpecificSubModelInit
    push!(
        SpecificSubModelInit(GraphPPL.FactorID(dummymodel, 1)),
        InitObject(
            InitDescriptor(
                InitMarginal(), GraphPPL.IndexedVariable(:x, nothing)
            ),
            Normal(0, 10),
        ),
    )
    push!(
        SpecificSubModelInit(
            GraphPPL.FactorID(dummymodel, 1), InitSpecification()
        ),
        SpecificSubModelInit(GraphPPL.FactorID(sum, 1), InitSpecification()),
    )
    push!(
        SpecificSubModelInit(
            GraphPPL.FactorID(dummymodel, 1), InitSpecification()
        ),
        GeneralSubModelInit(dummymodel, InitSpecification()),
    )
end

@testitem "GeneralSubModelInit" begin
    using RxInfer
    using GraphPPL
    import RxInfer:
        SpecificSubModelInit,
        InitSpecification,
        InitDescriptor,
        InitMarginal,
        InitObject,
        GeneralSubModelInit

    @model function dummymodel()
        x ~ Normal(mean = 0.0, var = 1.0)
        y ~ Normal(mean = x, var = 1.0)
    end

    @test GeneralSubModelInit(dummymodel, InitSpecification()) isa
        GeneralSubModelInit
    push!(
        GeneralSubModelInit(dummymodel, InitSpecification()),
        InitObject(
            InitDescriptor(
                InitMarginal(), GraphPPL.IndexedVariable(:x, nothing)
            ),
            Normal(0, 10),
        ),
    )
    push!(
        GeneralSubModelInit(dummymodel, InitSpecification()),
        SpecificSubModelInit(GraphPPL.FactorID(sum, 1), InitSpecification()),
    )
    init = InitSpecification()
    push!(init, GeneralSubModelInit(dummymodel, InitSpecification()))
end

@testitem "filter general and specific submodel init" begin
    using RxInfer
    using GraphPPL
    import RxInfer:
        SpecificSubModelInit,
        InitSpecification,
        InitDescriptor,
        InitMarginal,
        InitObject,
        GeneralSubModelInit,
        getgeneralsubmodelinit,
        getspecificsubmodelinit
    import GraphPPL: FactorID, has_extra

    init = InitSpecification()
    push!(init, GeneralSubModelInit(sin, InitSpecification()))
    @test length(getgeneralsubmodelinit(init)) === 1
    @test length(getspecificsubmodelinit(init)) === 0

    push!(init, SpecificSubModelInit(FactorID(sum, 1), InitSpecification()))

    @test length(getgeneralsubmodelinit(init)) === 1
    @test length(getspecificsubmodelinit(init)) === 1

    @test getspecificsubmodelinit(init, FactorID(sum, 1)).tag ==
        FactorID(sum, 1)
    @test getspecificsubmodelinit(init, FactorID(sum, 5)) === nothing

    @test getgeneralsubmodelinit(init, sin).fform == sin
end

@testitem "apply!(::Model, ::Context, ::InitObject)" begin
    using RxInfer
    using GraphPPL
    import RxInfer:
        SpecificSubModelInit,
        InitSpecification,
        InitDescriptor,
        InitMessage,
        InitMarginal,
        InitObject,
        GeneralSubModelInit,
        getgeneralsubmodelinit,
        getspecificsubmodelinit,
        apply_init!,
        InitMsgExtraKey,
        InitMarExtraKey
    import GraphPPL: create_model, get_context, get_extra, has_extra

    @model function gcv(κ, ω, z, x, y)
        log_σ := κ * z + ω
        y ~ NormalMeanVariance(x, exp(log_σ))
    end

    @model function gcv_collection()
        κ ~ NormalMeanVariance(0, 1)
        ω ~ NormalMeanVariance(0, 1)
        z ~ NormalMeanVariance(0, 1)
        for i in 1:10
            x[i] ~ NormalMeanVariance(0, 1)
            y[i] ~ gcv(κ = κ, ω = ω, z = z, x = x[i])
        end
    end

    # The extra fields that `apply_init!` writes must be declared by a plugin
    struct DeclareInitFields end
    GraphPPL.variable_fields(::Type{DeclareInitFields}) =
        GraphPPL.variable_fields(RxInfer.InitializationPlugin)
    create_gcv_model() = create_model(
        GraphPPL.with_plugins(
            gcv_collection(), GraphPPL.PluginsCollection(DeclareInitFields())
        ),
    )

    # Test apply init marginal for top level variable
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [
            InitObject(
                InitDescriptor(
                    InitMarginal(), GraphPPL.IndexedVariable(:κ, nothing)
                ),
                Normal(0, 1),
            ),
        ],
        [],
    )
    apply_init!(model, context, init)
    node = GraphPPL.get_variable(context, :κ)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test get_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey) == Normal(0, 1)
    node = GraphPPL.get_variable(context, :ω)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)

    # Test apply init marginal for top level variable
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [
            InitObject(
                InitDescriptor(
                    InitMessage(), GraphPPL.IndexedVariable(:κ, nothing)
                ),
                Normal(0, 1),
            ),
        ],
        [],
    )
    apply_init!(model, context, init)
    node = GraphPPL.get_variable(context, :κ)
    @test get_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey) == Normal(0, 1)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)
    node = GraphPPL.get_variable(context, :ω)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)

    # Test apply init marginal for a vector of variables
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [
            InitObject(
                InitDescriptor(
                    InitMessage(), GraphPPL.IndexedVariable(:x, nothing)
                ),
                Normal(0, 1),
            ),
        ],
        [],
    )
    apply_init!(model, context, init)
    node_c = GraphPPL.get_variable(context, :x)
    for node in node_c
        @test get_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey) == Normal(0, 1)
        @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)
    end
    node = GraphPPL.get_variable(context, :ω)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)

    # Test apply init message for a vector of variables
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [
            InitObject(
                InitDescriptor(
                    InitMarginal(), GraphPPL.IndexedVariable(:x, nothing)
                ),
                Normal(0, 1),
            ),
        ],
        [],
    )
    apply_init!(model, context, init)
    node_c = GraphPPL.get_variable(context, :x)
    for node in node_c
        @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
        @test get_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey) == Normal(0, 1)
    end
    node = GraphPPL.get_variable(context, :ω)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)

    # Test apply init message for an element of a vector
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [
            InitObject(
                InitDescriptor(InitMarginal(), GraphPPL.IndexedVariable(:x, 1)),
                Normal(0, 1),
            ),
        ],
        [],
    )
    apply_init!(model, context, init)
    node = GraphPPL.get_variable(context, :x)[1]
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test get_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey) == Normal(0, 1)
    for i in 2:10
        lnode = GraphPPL.get_variable(context, :x)[i]
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMsgExtraKey)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMarExtraKey)
    end

    # Test apply init message for an element of a vector
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [
            InitObject(
                InitDescriptor(InitMessage(), GraphPPL.IndexedVariable(:x, 1)),
                Normal(0, 1),
            ),
        ],
        [],
    )
    apply_init!(model, context, init)
    node = GraphPPL.get_variable(context, :x)[1]
    @test get_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey) == Normal(0, 1)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)
    for i in 2:10
        lnode = GraphPPL.get_variable(context, :x)[i]
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMsgExtraKey)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMarExtraKey)
    end

    # Test apply init message for a specific submodel
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [],
        [
            SpecificSubModelInit(
                GraphPPL.FactorID(gcv, 1),
                InitSpecification(
                    [
                        InitObject(
                            InitDescriptor(
                                InitMarginal(),
                                GraphPPL.IndexedVariable(:log_σ, nothing),
                            ),
                            Normal(0, 1),
                        ),
                    ],
                    [],
                ),
            ),
        ],
    )
    apply_init!(model, context, init)
    node = GraphPPL.get_variable(GraphPPL.get_child(context, gcv, 1), :log_σ)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey)
    @test get_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey) == Normal(0, 1)
    for i in 2:10
        lnode = GraphPPL.get_variable(GraphPPL.get_child(context, gcv, i), :log_σ)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMsgExtraKey)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMarExtraKey)
    end

    # Test apply init marginal for a specific submodel
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [],
        [
            SpecificSubModelInit(
                GraphPPL.FactorID(gcv, 1),
                InitSpecification(
                    [
                        InitObject(
                            InitDescriptor(
                                InitMessage(),
                                GraphPPL.IndexedVariable(:log_σ, nothing),
                            ),
                            Normal(0, 1),
                        ),
                    ],
                    [],
                ),
            ),
        ],
    )
    apply_init!(model, context, init)
    node = GraphPPL.get_variable(GraphPPL.get_child(context, gcv, 1), :log_σ)
    @test get_extra(GraphPPL.get_variable_data(model, node), InitMsgExtraKey) == Normal(0, 1)
    @test !has_extra(GraphPPL.get_variable_data(model, node), InitMarExtraKey)
    for i in 2:10
        lnode = GraphPPL.get_variable(GraphPPL.get_child(context, gcv, i), :log_σ)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMsgExtraKey)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMarExtraKey)
    end

    # Test apply init marginal for a general submodel
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [],
        [
            GeneralSubModelInit(
                gcv,
                InitSpecification(
                    [
                        InitObject(
                            InitDescriptor(
                                InitMarginal(),
                                GraphPPL.IndexedVariable(:log_σ, nothing),
                            ),
                            Normal(0, 1),
                        ),
                    ],
                    [],
                ),
            ),
        ],
    )
    apply_init!(model, context, init)
    for i in 1:10
        lnode = GraphPPL.get_variable(GraphPPL.get_child(context, gcv, i), :log_σ)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMsgExtraKey)
        @test get_extra(GraphPPL.get_variable_data(model, lnode), InitMarExtraKey) == Normal(0, 1)
    end

    # Test apply init message for a general submodel
    model = create_gcv_model()
    context = get_context(model)
    init = InitSpecification(
        [],
        [
            GeneralSubModelInit(
                gcv,
                InitSpecification(
                    [
                        InitObject(
                            InitDescriptor(
                                InitMessage(),
                                GraphPPL.IndexedVariable(:log_σ, nothing),
                            ),
                            Normal(0, 1),
                        ),
                    ],
                    [],
                ),
            ),
        ],
    )
    apply_init!(model, context, init)
    for i in 1:10
        lnode = GraphPPL.get_variable(GraphPPL.get_child(context, gcv, i), :log_σ)
        @test get_extra(GraphPPL.get_variable_data(model, lnode), InitMsgExtraKey) == Normal(0, 1)
        @test !has_extra(GraphPPL.get_variable_data(model, lnode), InitMarExtraKey)
    end
end

@testitem "check_for_returns" begin
    using RxInfer
    using GraphPPL
    import RxInfer: check_for_returns_init

    include("../utiltests.jl")

    # Test 1: check_for_returns_init with one statement
    input = quote
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
    end
    @test_expression_generating GraphPPL.apply_pipeline(
        input, check_for_returns_init
    ) input

    # Test 2: check_for_returns_init with a return statement
    input = quote
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        return nothing
    end
    @test_throws ErrorException(
        "The init macro does not support return statements."
    ) GraphPPL.apply_pipeline(input, check_for_returns_init)
end

@testitem "add_init_constructor" begin
    import RxInfer: add_init_construction
    import GraphPPL: apply_pipeline

    include("../utiltests.jl")

    # Test 1: add_constraints_construction to regular constraint specification
    input = quote
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
    end
    output = quote
        let __init__ = RxInfer.InitSpecification()
            $input
            __init__
        end
    end
    @test_expression_generating add_init_construction(input) output

    # Test 2: add_constraints_construction to constraint specification with nested model specification
    input = input = quote
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        for init in submodel
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
        end
    end
    output = quote
        let __init__ = RxInfer.InitSpecification()
            $input
            __init__
        end
    end
    @test_expression_generating add_init_construction(input) output

    # Test 3: add_constraints_construction to constraint specification with function specification
    input = quote
        function someinit()
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
        end
    end
    # The empty `;` is part of the expected expression: Runic would remove it.
    # runic: off
    output = quote
        function someinit(;)
            __init__ = RxInfer.InitSpecification()
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
            return __init__
        end
    end
    # runic: on
    @test_expression_generating add_init_construction(input) output

    # Test 4: add_constraints_construction to constraint specification with function specification and arguments
    input = quote
        function someinit(x, y)
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
        end
    end
    # runic: off
    output = quote
        function someinit(x, y;)
            __init__ = RxInfer.InitSpecification()
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
            return __init__
        end
    end
    # runic: on
    @test_expression_generating add_init_construction(input) output

    # Test 5: add_constraints_construction to constraint specification with function specification and arguments and keyword arguments
    input = quote
        function someinit(x, y; z)
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
        end
    end
    output = quote
        function someinit(x, y; z)
            __init__ = RxInfer.InitSpecification()
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
            return __init__
        end
    end
    @test_expression_generating add_init_construction(input) output

    # Test 6: add_constraints_construction to constraint specification with function specification and only keyword arguments
    input = quote
        function someinit(; z)
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
        end
    end
    output = quote
        function someinit(; z)
            __init__ = RxInfer.InitSpecification()
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
            return __init__
        end
    end
    @test_expression_generating add_init_construction(input) output
end

@testitem "create_submodel_init" begin
    import RxInfer: create_submodel_init
    import GraphPPL: apply_pipeline

    include("../utiltests.jl")

    # Test 1: create_submodel_init with one nested layer
    input = quote
        __init__ = RxInfer.InitSpecification()
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        for init in submodel
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
        end
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        __init__
    end
    output = quote
        __init__ = RxInfer.InitSpecification()
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        let __outer_init__ = __init__
            let __init__ = RxInfer.GeneralSubModelInit(submodel)
                q(x) = Normal(0, 1)
                μ(z) = Normal(0, 1)
                push!(__outer_init__, __init__)
            end
        end
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        __init__
    end
    @test_expression_generating apply_pipeline(input, create_submodel_init) output

    # Test 2: create_submodel_init with two nested layers
    input = quote
        __init__ = RxInfer.InitSpecification()
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        for init in submodel
            q(x) = Normal(0, 1)
            μ(z) = Normal(0, 1)
            for init in (subsubmodel, 1)
                q(x) = Normal(0, 1)
                μ(z) = Normal(0, 1)
            end
        end
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        __init__
    end
    output = quote
        __init__ = RxInfer.InitSpecification()
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        let __outer_init__ = __init__
            let __init__ = RxInfer.GeneralSubModelInit(submodel)
                q(x) = Normal(0, 1)
                μ(z) = Normal(0, 1)
                let __outer_init__ = __init__
                    let __init__ = RxInfer.SpecificSubModelInit(
                            RxInfer.GraphPPL.FactorID(subsubmodel, 1)
                        )
                        q(x) = Normal(0, 1)
                        μ(z) = Normal(0, 1)
                        push!(__outer_init__, __init__)
                    end
                end
                push!(__outer_init__, __init__)
            end
        end
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
        __init__
    end
    @test_expression_generating apply_pipeline(input, create_submodel_init) output
end

@testitem "convert_init_variables" begin
    import RxInfer: convert_init_variables
    import GraphPPL: apply_pipeline

    include("../utiltests.jl")

    # Test 1: convert_init_variables with non-indexed variables in Factor init call
    input = quote
        q(x) = Normal(0, 1)
        μ(z) = Normal(0, 1)
    end
    output = quote
        q(GraphPPL.IndexedVariable(:x, nothing)) = Normal(0, 1)
        μ(GraphPPL.IndexedVariable(:z, nothing)) = Normal(0, 1)
    end
    @test_expression_generating apply_pipeline(input, convert_init_variables) output

    # Test 2: convert_init_variables with indexed variables in Factor init call
    input = quote
        q(x[1]) = Normal(0, 1)
    end
    output = quote
        q(GraphPPL.IndexedVariable(:x, 1)) = Normal(0, 1)
    end
    @test_expression_generating apply_pipeline(input, convert_init_variables) output
end

@testitem "convert_init_fform" begin
    import RxInfer: convert_init_fform
    import GraphPPL: apply_pipeline

    include("../utiltests.jl")

    # Test 1: convert_init_fform with normal distribution
    input = quote
        Normal(0, 1)
    end

    output = quote
        RxInfer.resolve_parametrization(Normal, (0, 1))
    end

    @test_expression_generating convert_init_fform(input) output

    input = quote
        Normal(mean = 0, var = 1)
    end

    output = quote
        RxInfer.resolve_parametrization(Normal, (mean = 0, var = 1))
    end

    @test_expression_generating convert_init_fform(input) output

    input = quote
        vague(NormalMeanVariance)
    end

    output = quote
        RxInfer.resolve_parametrization(vague, (NormalMeanVariance,))
    end

    @test_expression_generating convert_init_fform(input) output

    input = quote
        Dirichlet(ones(3); check_args = false)
    end

    output = quote
        RxInfer.resolve_parametrization(
            Dirichlet,
            GraphPPL.MixedArguments((ones(3),), (check_args = false,)),
        )
    end

    @test_expression_generating convert_init_fform(input) output
end

@testitem "resolve_parametrization" begin
    import RxInfer: resolve_parametrization
    import GraphPPL: apply_pipeline

    include("../utiltests.jl")

    @test resolve_parametrization(Normal, (mean = 0, var = 1)) ==
        NormalMeanVariance(0, 1)

    @test resolve_parametrization(Gamma, (1, 1)) == GammaShapeScale(1, 1)

    @test resolve_parametrization(vague, (NormalMeanVariance,)) ==
        NormalMeanVariance(0, 1.0e12)

    @test resolve_parametrization(tiny, (Float32,)) == tiny(Float32)

    @test resolve_parametrization(
        Dirichlet, GraphPPL.MixedArguments((ones(3),), (check_args = false,))
    ) == Dirichlet([1.0, 1.0, 1.0])

    result = resolve_parametrization(rand, (Float64, 3, 3))
    @test size(result) == (3, 3)
    @test eltype(result) == Float64
end

@testitem "convert_init_object" begin
    import RxInfer: convert_init_object
    import GraphPPL: apply_pipeline

    include("../utiltests.jl")

    # Test 1: convert_init_object with marginal and indexed statement
    input = quote
        q(GraphPPL.IndexedVariable(:x, 1)) = Normal(0, 1)
    end
    output = quote
        push!(
            __init__,
            RxInfer.InitObject(
                RxInfer.InitDescriptor(
                    RxInfer.InitMarginal(), GraphPPL.IndexedVariable(:x, 1)
                ),
                RxInfer.resolve_parametrization(Normal, (0, 1)),
            ),
        )
    end
    @test_expression_generating apply_pipeline(input, convert_init_object) output

    # Test 2: convert_init_object with marginal and non-indexed statement
    input = quote
        q(GraphPPL.IndexedVariable(:x, nothing)) = Normal(0, 1)
    end
    output = quote
        push!(
            __init__,
            RxInfer.InitObject(
                RxInfer.InitDescriptor(
                    RxInfer.InitMarginal(),
                    GraphPPL.IndexedVariable(:x, nothing),
                ),
                RxInfer.resolve_parametrization(Normal, (0, 1)),
            ),
        )
    end
    @test_expression_generating apply_pipeline(input, convert_init_object) output

    # Test 3: convert_init_object with message and indexed statement
    input = quote
        μ(GraphPPL.IndexedVariable(:x, 1)) = Normal(0, 1)
    end
    output = quote
        push!(
            __init__,
            RxInfer.InitObject(
                RxInfer.InitDescriptor(
                    RxInfer.InitMessage(), GraphPPL.IndexedVariable(:x, 1)
                ),
                RxInfer.resolve_parametrization(Normal, (0, 1)),
            ),
        )
    end
    @test_expression_generating apply_pipeline(input, convert_init_object) output

    # Test 4: convert_init_object with message and non-indexed statement
    input = quote
        μ(GraphPPL.IndexedVariable(:x, nothing)) = Normal(0, 1)
    end
    output = quote
        push!(
            __init__,
            RxInfer.InitObject(
                RxInfer.InitDescriptor(
                    RxInfer.InitMessage(),
                    GraphPPL.IndexedVariable(:x, nothing),
                ),
                RxInfer.resolve_parametrization(Normal, (0, 1)),
            ),
        )
    end
    @test_expression_generating apply_pipeline(input, convert_init_object) output
end

@testitem "init_macro_interior" begin
    import RxInfer: init_macro_interior

    include("../utiltests.jl")

    # Test 1: init_macro_interor with one statement
    input = quote
        q(x) = Normal(mean = 0, var = 1)
    end
    output = quote
        let __init__ = RxInfer.InitSpecification()
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMarginal(),
                        GraphPPL.IndexedVariable(:x, nothing),
                    ),
                    RxInfer.resolve_parametrization(
                        Normal, (mean = 0, var = 1)
                    ),
                ),
            )
            __init__
        end
    end
    @test_expression_generating init_macro_interior(input) output

    # Test 2: init_macro_interor with multiple statements
    input = quote
        q(x) = Normal(m = 0, v = 1)
        μ(z) = Normal(m = 0, v = 1)
    end
    output = quote
        let __init__ = RxInfer.InitSpecification()
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMarginal(),
                        GraphPPL.IndexedVariable(:x, nothing),
                    ),
                    RxInfer.resolve_parametrization(Normal, (m = 0, v = 1)),
                ),
            )
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMessage(),
                        GraphPPL.IndexedVariable(:z, nothing),
                    ),
                    RxInfer.resolve_parametrization(Normal, (m = 0, v = 1)),
                ),
            )
            __init__
        end
    end
    @test_expression_generating init_macro_interior(input) output

    # Test 3: init_macro_interor with multiple statements and a submodel definition
    input = quote
        q(x) = Normal(m = 0, v = 1)
        μ(z) = Normal(m = 0, v = 1)
        for init in submodel
            q(x) = Normal(m = 0, v = 1)
            μ(z) = Normal(m = 0, v = 1)
        end
    end
    output = quote
        let __init__ = RxInfer.InitSpecification()
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMarginal(),
                        GraphPPL.IndexedVariable(:x, nothing),
                    ),
                    RxInfer.resolve_parametrization(Normal, (m = 0, v = 1)),
                ),
            )
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMessage(),
                        GraphPPL.IndexedVariable(:z, nothing),
                    ),
                    RxInfer.resolve_parametrization(Normal, (m = 0, v = 1)),
                ),
            )
            let __outer_init__ = __init__
                let __init__ = RxInfer.GeneralSubModelInit(submodel)
                    push!(
                        __init__,
                        RxInfer.InitObject(
                            RxInfer.InitDescriptor(
                                RxInfer.InitMarginal(),
                                GraphPPL.IndexedVariable(:x, nothing),
                            ),
                            RxInfer.resolve_parametrization(
                                Normal, (m = 0, v = 1)
                            ),
                        ),
                    )
                    push!(
                        __init__,
                        RxInfer.InitObject(
                            RxInfer.InitDescriptor(
                                RxInfer.InitMessage(),
                                GraphPPL.IndexedVariable(:z, nothing),
                            ),
                            RxInfer.resolve_parametrization(
                                Normal, (m = 0, v = 1)
                            ),
                        ),
                    )
                    push!(__outer_init__, __init__)
                end
            end
            __init__
        end
    end
    @test_expression_generating init_macro_interior(input) output

    input = quote
        q(x) = vague(NormalMeanVariance)
        μ(z) = Dirichlet([1, 1])
        for init in submodel
            q(x) = vague(NormalMeanVariance)
            μ(z) = Dirichlet([1, 1])
        end
    end
    output = quote
        let __init__ = RxInfer.InitSpecification()
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMarginal(),
                        GraphPPL.IndexedVariable(:x, nothing),
                    ),
                    RxInfer.resolve_parametrization(
                        vague, (NormalMeanVariance,)
                    ),
                ),
            )
            push!(
                __init__,
                RxInfer.InitObject(
                    RxInfer.InitDescriptor(
                        RxInfer.InitMessage(),
                        GraphPPL.IndexedVariable(:z, nothing),
                    ),
                    RxInfer.resolve_parametrization(Dirichlet, ([1, 1],)),
                ),
            )
            let __outer_init__ = __init__
                let __init__ = RxInfer.GeneralSubModelInit(submodel)
                    push!(
                        __init__,
                        RxInfer.InitObject(
                            RxInfer.InitDescriptor(
                                RxInfer.InitMarginal(),
                                GraphPPL.IndexedVariable(:x, nothing),
                            ),
                            RxInfer.resolve_parametrization(
                                vague, (NormalMeanVariance,)
                            ),
                        ),
                    )
                    push!(
                        __init__,
                        RxInfer.InitObject(
                            RxInfer.InitDescriptor(
                                RxInfer.InitMessage(),
                                GraphPPL.IndexedVariable(:z, nothing),
                            ),
                            RxInfer.resolve_parametrization(
                                Dirichlet, ([1, 1],)
                            ),
                        ),
                    )
                    push!(__outer_init__, __init__)
                end
            end
            __init__
        end
    end
    @test_expression_generating init_macro_interior(input) output

    # Test that comma inbetween init statements throws an error
    input = quote
        q(μ) =
            NormalMeanPrecision(0.0, 0.001), q(τ) = GammaShapeRate(10.0, 10.0)
    end

    @test_throws ErrorException init_macro_interior(input)
end

@testitem "init_macro_full_pipeline" begin
    using RxInfer
    import GraphPPL: create_model, with_plugins
    @model function gamma_aliases()
        # shape-scale parametrization
        γ[1] ~ Gamma(shape = 1.0, scale = 1.0)
        γ[2] ~ Gamma(a = 1.0, θ = 1.0)
        γ[3] ~ Gamma(α = 1.0, β⁻¹ = 1.0)

        # shape-rate parametrization
        γ[4] ~ Gamma(shape = 1.0, rate = 1.0)
        γ[5] ~ Gamma(a = 1.0, θ⁻¹ = 1.0)
        γ[6] ~ Gamma(α = 1.0, β = 1.0)

        x[1] ~ Normal(μ = 1.0, σ⁻² = γ[1])
        x[2] ~ Normal(μ = 1.0, σ⁻² = γ[2])
        x[3] ~ Normal(μ = 1.0, σ⁻² = γ[3])
        x[4] ~ Normal(μ = 1.0, σ⁻² = γ[4])
        x[5] ~ Normal(μ = 1.0, σ⁻² = γ[5])
        x[6] ~ Normal(μ = 1.0, σ⁻² = γ[6])

        s ~ x[1] + x[2] + x[3] + x[4] + x[5] + x[6]
        y ~ Normal(μ = s, σ² = 1.0)
    end

    init = @initialization begin
        q(x) = vague(NormalMeanVariance)
        q(γ) = vague(GammaShapeRate)
    end

    model = create_model(
        with_plugins(
            gamma_aliases(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin(init)),
        ),
    )

    for node in GraphPPL.filter_variables(GraphPPL.as_variable(:x), model)
        @test GraphPPL.has_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey)
        @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) ==
            vague(NormalMeanVariance)
    end
    for node in GraphPPL.filter_variables(GraphPPL.as_variable(:γ), model)
        @test GraphPPL.has_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey)
        @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) ==
            vague(GammaShapeRate)
    end

    @model function matrix_init()
        local x
        for i in 1:3
            for j in 1:3
                x[i, j] ~ Normal(mean = 0.0, var = 1.0)
            end
        end
    end

    init = @initialization begin
        q(x) = [
            vague(NormalMeanVariance) vague(NormalMeanVariance) vague(
                NormalMeanVariance
            )
            vague(NormalMeanVariance) vague(NormalMeanVariance) vague(
                NormalMeanVariance
            )
            vague(NormalMeanVariance) vague(NormalMeanVariance) vague(NormalMeanVariance)
        ]
    end

    model = create_model(
        with_plugins(
            matrix_init(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin(init)),
        ),
    )

    for node in GraphPPL.filter_variables(GraphPPL.as_variable(:x), model)
        @test GraphPPL.has_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey)
        @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) ==
            vague(NormalMeanVariance)
    end

    init = @initialization begin
        q(x) = [vague(NormalMeanVariance) for _ in 1:9]
    end

    model = create_model(
        with_plugins(
            matrix_init(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin(init)),
        ),
    )

    for node in GraphPPL.filter_variables(GraphPPL.as_variable(:x), model)
        @test GraphPPL.has_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey)
        @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) ==
            vague(NormalMeanVariance)
    end
end

@testitem "default_init" begin
    using RxInfer
    using GraphPPL
    import RxInfer: default_init

    @model function some_model() end

    @test default_init(some_model) === RxInfer.EmptyInit

    @model function model_with_init()
        x ~ Normal(mean = 0.0, var = 1.0)
    end

    default_init(::typeof(model_with_init)) = @initialization begin
        q(x) = vague(NormalMeanVariance)
    end

    model = GraphPPL.create_model(
        GraphPPL.with_plugins(
            model_with_init(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin()),
        ),
    )
    @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(GraphPPL.get_context(model), :x)), RxInfer.InitMarExtraKey) ==
        NormalMeanVariance(0, 1.0e12)
end

@testitem "throw warning if double init" begin
    using RxInfer

    @test_logs (
        :warn,
        "Variable u is initialized multiple times. The last initialization will be used.",
    ) @initialization begin
        q(u) = NormalMeanVariance(0, 1)
        q(u) = NormalMeanVariance(0, 1)
    end

    @test_nowarn @initialization begin
        q(u) = NormalMeanVariance(0, 1)
        μ(u) = NormalMeanVariance(0, 1)
    end
end

@testitem "initialization should have nice pretty printing" begin
    init = @initialization begin
        q(x) = vague(NormalMeanVariance)
    end
    @test occursin("Initial state", repr(init))
    @test occursin("q(x)", repr(init))
    @test occursin("NormalMeanVariance", repr(init))
end

@testitem "gamma pos args warn and construct shape-scale" begin
    using RxInfer
    import GraphPPL: create_model, with_plugins

    @model function gamma_only()
        s ~ Gamma(shape = 2.0, rate = 1.0)
    end

    # Gamma without kwargs
    init_gamma = @initialization begin
        q(s) = Gamma(1, 1)
    end
    model = create_model(
        with_plugins(
            gamma_only(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(init_gamma)
            ),
        ),
    )
    node = GraphPPL.get_variable(GraphPPL.get_context(model), :s)
    @test GraphPPL.has_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey)
    @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) ==
        Distributions.Gamma(1.0, 1.0)
    @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) isa
        Distributions.Gamma{Float64}

    # GammaShapeScale without kwargs
    init_gss = @initialization begin
        q(s) = GammaShapeScale(1, 1)
    end

    model = create_model(
        with_plugins(
            gamma_only(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin(init_gss)),
        ),
    )
    node = GraphPPL.get_variable(GraphPPL.get_context(model), :s)
    @test GraphPPL.has_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey)
    @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) ==
        Distributions.Gamma(1.0, 1.0)
    @test GraphPPL.get_extra(GraphPPL.get_variable_data(model, node), RxInfer.InitMarExtraKey) isa
        Distributions.Gamma{Float64}
end

@testitem "Full initialization macro with function" begin
    @initialization function my_initialization(distribution)
        q(x) = distribution
    end
    init = my_initialization(NormalMeanVariance(0, 1))
    @test repr(init) == repr(
        @initialization begin
            q(x) = NormalMeanVariance(0, 1)
        end
    )
end

@testitem "inline initialization on submodel calls" begin
    using RxInfer
    import GraphPPL:
        create_model,
        with_plugins,
        get_context,
        get_extra,
        has_extra,
        get_options
    import RxInfer: InitMarExtraKey, InitSpecification

    @model function inline_init_inner(x, m, v)
        x ~ Normal(mean = m, var = v)
    end

    @model function inline_init_middle(y)
        y ~ inline_init_inner(
            m = 1.0, v = 1.0
        ) where {
            initialization = @initialization begin
                q(x) = NormalMeanVariance(2.0, 3.0)
            end
        }
    end

    @model function inline_init_outer()
        y ~ inline_init_inner(
            m = 1.0, v = 1.0
        ) where {
            initialization = @initialization begin
                q(x) = NormalMeanVariance(2.0, 3.0)
            end
        }
    end

    @initialization function make_inline_init(distribution)
        q(x) = distribution
    end

    @model function inline_init_function_outer()
        y ~ inline_init_inner(
            m = 1.0, v = 1.0
        ) where {
            initialization = make_inline_init(NormalMeanVariance(4.0, 5.0)),
        }
    end

    @model function nested_inline_init_outer()
        y ~ inline_init_middle()
    end

    model = create_model(
        with_plugins(
            inline_init_outer(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin()),
        ),
    )
    context = get_context(model)
    inner_context = GraphPPL.get_child(context, inline_init_inner, 1)
    @test get(get_options(inner_context), :initialization, nothing) isa
        InitSpecification
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(inner_context, :x))), InitMarExtraKey
    ) == NormalMeanVariance(2.0, 3.0)

    model = create_model(
        with_plugins(
            inline_init_function_outer(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin()),
        ),
    )
    context = get_context(model)
    inner_context = GraphPPL.get_child(context, inline_init_inner, 1)
    @test get(get_options(inner_context), :initialization, nothing) isa
        InitSpecification
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(inner_context, :x))), InitMarExtraKey
    ) == NormalMeanVariance(4.0, 5.0)

    model = create_model(
        with_plugins(
            nested_inline_init_outer(),
            GraphPPL.PluginsCollection(RxInfer.InitializationPlugin()),
        ),
    )
    context = get_context(model)
    inner_context = GraphPPL.get_child(GraphPPL.get_child(context, inline_init_middle, 1), inline_init_inner, 1)
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(inner_context, :x))), InitMarExtraKey
    ) == NormalMeanVariance(2.0, 3.0)

    external_init = @initialization begin
        for init in inline_init_inner
            q(x) = NormalMeanVariance(5.0, 6.0)
        end
    end
    model = create_model(
        with_plugins(
            inline_init_outer(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(external_init)
            ),
        ),
    )
    context = get_context(model)
    inner_context = GraphPPL.get_child(context, inline_init_inner, 1)
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(inner_context, :x))), InitMarExtraKey
    ) == NormalMeanVariance(5.0, 6.0)
end

@testitem "inline constraints and initialization on the same submodel call" begin
    using RxInfer
    import GraphPPL:
        create_model,
        with_plugins,
        get_context,
        get_extra,
        has_extra,
        get_options,
        VariationalConstraintsPlugin,
        PluginsCollection
    import RxInfer: InitMarExtraKey

    @model function inline_options_inner(y, x)
        theta ~ Normal(mean = 0.0, var = 1.0)
        y ~ Normal(mean = x, var = theta)
    end

    @model function inline_options_outer()
        x ~ Normal(mean = 0.0, var = 1.0)
        y ~ inline_options_inner(
            x = x
        ) where {
            constraints = (
                @constraints begin
                    q(x, y, theta) = MeanField()
                end
            ),
            initialization = (
                @initialization begin
                    q(theta) = NormalMeanVariance(2.0, 3.0)
                end
            ),
        }
    end

    model = create_model(
        with_plugins(
            inline_options_outer(),
            PluginsCollection(
                VariationalConstraintsPlugin(), RxInfer.InitializationPlugin()
            ),
        ),
    )
    context = get_context(model)
    inner_context = GraphPPL.get_child(context, inline_options_inner, 1)
    node = GraphPPL.get_factor_node(inner_context, NormalMeanVariance, 2)

    @test haskey(get_options(inner_context), :constraints)
    @test haskey(get_options(inner_context), :initialization)
    @test has_extra(GraphPPL.get_factor_data(model, node), :factorization_constraint_indices)
    @test Tuple.(get_extra(GraphPPL.get_factor_data(model, node), :factorization_constraint_indices)) ==
        ((1,), (2,), (3,))
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(inner_context, :theta))), InitMarExtraKey
    ) == NormalMeanVariance(2.0, 3.0)
end

@testitem "@initialization macro creates working InitSpecification in all forms" begin
    using RxInfer
    import GraphPPL: create_model, with_plugins, get_context, get_extra, has_extra
    import RxInfer: InitMarExtraKey, InitMsgExtraKey

    @model function test_submodel(x, m, v)
        x ~ Normal(mean = m, var = v)
    end

    @model function simple_model()
        x ~ Normal(mean = 0.0, var = 1.0)
        y ~ Normal(mean = 0.0, var = 1.0)
        z ~ Normal(mean = 0.0, var = 1.0)
    end

    @model function indexed_model()
        for i in 1:3
            x[i] ~ Normal(mean = 0.0, var = 1.0)
            y[i] ~ Normal(mean = 0.0, var = 1.0)
        end
    end

    @model function model_with_submodel()
        x ~ Normal(mean = 0.0, var = 1.0)
        for i in 1:3
            y[i] ~ test_submodel(m = 1.0, v = 1.0)
        end
    end

    # Test 1: Empty block works with model
    empty_init = @initialization begin end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(empty_init)
            ),
        ),
    )
    context = get_context(model)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMsgExtraKey)

    # Test 2: Block with single marginal init works
    single_marginal = @initialization begin
        q(x) = NormalMeanVariance(0, 1)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(single_marginal)
            ),
        ),
    )
    context = get_context(model)
    @test has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)), InitMarExtraKey)

    # Test 3: Block with single message init works
    single_message = @initialization begin
        μ(z) = NormalMeanVariance(0, 1)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(single_message)
            ),
        ),
    )
    context = get_context(model)
    @test has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :z)), InitMsgExtraKey)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :z)), InitMsgExtraKey) ==
        NormalMeanVariance(0, 1)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMsgExtraKey)

    # Test 4: Block with multiple inits (marginal and message) works
    multiple_inits = @initialization begin
        q(x) = NormalMeanVariance(0, 1)
        μ(y) = NormalMeanPrecision(0, 1)
        q(z) = vague(NormalMeanVariance)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(multiple_inits)
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)), InitMsgExtraKey) ==
        NormalMeanPrecision(0, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :z)), InitMarExtraKey) ==
        vague(NormalMeanVariance)

    # Test 5: Block with indexed variables works
    indexed_vars = @initialization begin
        q(x[1]) = NormalMeanVariance(0, 1)
        q(x[2]) = NormalMeanVariance(1, 1)
        μ(y[1]) = Normal(mean = 0, var = 1)
    end
    model = create_model(
        with_plugins(
            indexed_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(indexed_vars)
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)[1]), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)[2]), InitMarExtraKey) ==
        NormalMeanVariance(1, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)[1]), InitMsgExtraKey) ==
        NormalMeanVariance(0, 1)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)[3]), InitMarExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)[2]), InitMsgExtraKey)

    # Test 6: Block with general submodel init works
    general_submodel = @initialization begin
        q(x) = NormalMeanVariance(0, 1)
        for init in test_submodel
            q(x) = NormalMeanVariance(0, 1)
        end
    end
    model = create_model(
        with_plugins(
            model_with_submodel(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(general_submodel)
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    for i in 1:3
        @test get_extra(
            GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, i), :x))),
            InitMarExtraKey,
        ) == NormalMeanVariance(0, 1)
    end

    # Test 7: Block with specific submodel init works
    specific_submodel = @initialization begin
        q(x) = NormalMeanVariance(0, 1)
        for init in (test_submodel, 1)
            q(x) = NormalMeanVariance(1, 1)
        end
    end
    model = create_model(
        with_plugins(
            model_with_submodel(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(specific_submodel)
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, 1), :x))), InitMarExtraKey
    ) == NormalMeanVariance(1, 1)
    for i in 2:3
        @test !has_extra(
            GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, i), :x))),
            InitMarExtraKey,
        )
    end

    # Test 8: Block with nested submodel init works
    nested_submodel = @initialization begin
        q(x) = NormalMeanVariance(0, 1)
        for init in test_submodel
            q(x) = NormalMeanVariance(0, 1)
        end
        for init in (test_submodel, 1)
            q(x) = NormalMeanVariance(2, 1)
        end
    end
    model = create_model(
        with_plugins(
            model_with_submodel(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(nested_submodel)
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, 1), :x))), InitMarExtraKey
    ) == NormalMeanVariance(2, 1)
    for i in 2:3
        @test get_extra(
            GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, i), :x))),
            InitMarExtraKey,
        ) == NormalMeanVariance(0, 1)
    end

    # Test 9: Block with mixed: regular + general + specific submodel init works
    mixed_init = @initialization begin
        q(x) = vague(NormalMeanVariance)
        μ(y[1]) = NormalMeanVariance(0, 1)
        for init in test_submodel
            q(x) = NormalMeanVariance(0, 1)
        end
        for init in (test_submodel, 2)
            q(x) = Dirichlet([1, 1, 1])
        end
    end
    model = create_model(
        with_plugins(
            model_with_submodel(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(mixed_init)
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1.0e12)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)[1]), InitMsgExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, 1), :x))), InitMarExtraKey
    ) == NormalMeanVariance(0, 1)
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, 2), :x))), InitMarExtraKey
    ) == Dirichlet([1, 1, 1])
    @test get_extra(
        GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, 3), :x))), InitMarExtraKey
    ) == NormalMeanVariance(0, 1)

    # Test 10: Function with no arguments works
    @initialization function init_no_args()
        q(x) = NormalMeanVariance(0, 1)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(init_no_args())
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)

    # Test 11: Function with positional arguments works
    @initialization function init_pos_args(dist, mean_val)
        q(x) = dist
        q(y) = NormalMeanVariance(mean_val, 1)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(
                    init_pos_args(NormalMeanVariance(0, 1), 2.0)
                ),
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)), InitMarExtraKey) ==
        NormalMeanVariance(2.0, 1)

    # Test 12: Function with keyword arguments works
    @initialization function init_kw_args(;
            dist = NormalMeanVariance(0, 1), mean_val = 0.0
        )
        q(x) = dist
        q(y) = NormalMeanVariance(mean_val, 1)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(
                    init_kw_args(
                        dist = NormalMeanPrecision(0, 1), mean_val = 3.0
                    ),
                ),
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanPrecision(0, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)), InitMarExtraKey) ==
        NormalMeanVariance(3.0, 1)

    # Test 13: Function with both positional and keyword arguments works
    @initialization function init_mixed_args(dist; mean_val = 0.0)
        q(x) = dist
        q(y) = NormalMeanVariance(mean_val, 1)
    end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(
                    init_mixed_args(NormalMeanVariance(0, 1), mean_val = 4.0)
                ),
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :y)), InitMarExtraKey) ==
        NormalMeanVariance(4.0, 1)

    # Test 14: Function with empty body works
    @initialization function init_empty_func() end
    model = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(init_empty_func())
            ),
        ),
    )
    context = get_context(model)
    @test !has_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey)

    # Test 15: Function with submodel init works
    @initialization function init_func_with_submodel(distribution)
        q(x) = distribution
        for init in test_submodel
            q(x) = NormalMeanVariance(0, 1)
        end
    end
    model = create_model(
        with_plugins(
            model_with_submodel(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(
                    init_func_with_submodel(NormalMeanVariance(0, 1))
                ),
            ),
        ),
    )
    context = get_context(model)
    @test get_extra(GraphPPL.get_variable_data(model, GraphPPL.get_variable(context, :x)), InitMarExtraKey) ==
        NormalMeanVariance(0, 1)
    for i in 1:3
        @test get_extra(
            GraphPPL.get_variable_data(model, GraphPPL.unroll(GraphPPL.get_variable(GraphPPL.get_child(context, test_submodel, i), :x))),
            InitMarExtraKey,
        ) == NormalMeanVariance(0, 1)
    end

    # Test 16: EmptyInit constant works the same as empty block
    model1 = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(RxInfer.EmptyInit)
            ),
        ),
    )
    model2 = create_model(
        with_plugins(
            simple_model(),
            GraphPPL.PluginsCollection(
                RxInfer.InitializationPlugin(empty_init)
            ),
        ),
    )
    context1 = get_context(model1)
    context2 = get_context(model2)
    @test !has_extra(GraphPPL.get_variable_data(model1, GraphPPL.get_variable(context1, :x)), InitMarExtraKey)
    @test !has_extra(GraphPPL.get_variable_data(model2, GraphPPL.get_variable(context2, :x)), InitMarExtraKey)
end


@testitem "Initialize assigned indices of sparse arrays" begin
    import RxInfer: InitMarExtraKey
    import GraphPPL: create_model, get_context, get_extra

    @model function sparse_latents()
        μ[1, 2] ~ NormalMeanVariance(0.0, 1.0)
        μ[3, 1] ~ NormalMeanVariance(0.0, 1.0)
    end

    # A value per node, as a matrix or a flat vector in column-major order, pairs by position.
    values = NormalMeanVariance.(1.0:6.0, 1.0)
    for init in (NormalMeanVariance(4.0, 1.0), reshape(values, 3, 2), values)
        plugin = RxInfer.InitializationPlugin(@initialization(q(μ) = init))
        model = create_model(
            GraphPPL.with_plugins(sparse_latents(), GraphPPL.PluginsCollection(plugin))
        )
        context = get_context(model)
        nodes = GraphPPL.get_variable(context, :μ)
        for index in (CartesianIndex(1, 2), CartesianIndex(3, 1))
            expected = init isa AbstractArray ? init[LinearIndices((3, 2))[index]] : init
            @test get_extra(GraphPPL.get_variable_data(model, nodes[index]), InitMarExtraKey) == expected
        end
    end
end

@testitem "@initialization with an unknown name gives the nearest name" begin
    @model function coin(y)
        theta ~ Beta(1.0, 1.0)
        y .~ Bernoulli(theta)
    end

    run(initialization) = infer(model = coin(), data = (y = [1.0, 0.0],), initialization = initialization)
    @test_throws "Did you mean `theta`?" run(@initialization(q(thta) = Beta(1.0, 1.0)))
    @test_throws "The model has the variables `theta`, `y`." run(@initialization(q(nope) = Beta(1.0, 1.0)))
    @test_throws ArgumentError run(@initialization(μ(nope) = Beta(1.0, 1.0)))
end
