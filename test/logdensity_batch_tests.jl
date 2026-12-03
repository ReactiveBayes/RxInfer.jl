using Test, RxInfer, LogDensityProblems, Enzyme

@model function batched_regression(y, x, N)
    alpha ~ Normal(mean = 0.0, var = 4.0)
    beta ~ Normal(mean = 0.0, var = 9.0)
    sigma ~ Cauchy(0.0, 1.0)
    for i in 1:N
        mean[i] := alpha + beta * x[i]
        y[i] ~ Normal(mean = mean[i], var = sigma^2)
    end
end

batch_integer_node(x) = floor(Int, x)
batch_integer_consumer(x::Int) = Float64(x)
@model function typed_batch_intermediate(y, N)
    x ~ Normal(mean = 0.0, var = 1.0)
    k := batch_integer_node(x)
    for i in 1:N
        m[i] := batch_integer_consumer(k)
        y[i] ~ Normal(mean = m[i], var = 1.0)
    end
end

function batched_regression_reference(q, y, x)
    alpha, beta, sigma = q[1], q[2], exp(q[3])
    residual = y .- alpha .- beta .* x
    lp = -log(2) - log(2pi)/2 - alpha^2/8 - log(3) - log(2pi)/2 - beta^2/18 -
        log(pi) - log1p(sigma^2) + q[3] - length(y)*(log(sigma) + log(2pi)/2) - sum(abs2, residual)/(2sigma^2)
    g = [-alpha/4 + sum(residual)/sigma^2,
        -beta/9 + sum(residual .* x)/sigma^2,
        1 - 2sigma^2/(1 + sigma^2) - length(y) + sum(abs2, residual)/sigma^2]
    return lp, g
end

@model function batched_logistic(y, x, N)
    beta ~ Uninformative()
    for i in 1:N
        eta[i] := beta * x[i]
        y[i] ~ BernoulliLogit(eta[i])
    end
end

@testset "Compact factor kernels" begin
    ext = Base.get_extension(RxInfer, :LogDensityProblemsExt)
    # Tracing must refuse data-dependent equality and undo partial arithmetic.
    builder = ext.FactorTraceBuilder(Any[], Any[], Dict{Any,Any}(), Dict{Any,Any}())
    branch(x) = (z = x*x; x == 0 ? 123.0 : z)
    @test isnothing(ext.trace_factor!(builder, branch, (ext.RuntimeParameterRef(1),)))
    @test isempty(builder.operations) && isempty(builder.constants) && isempty(builder.common) && isempty(builder.constant_refs)
    invalid_score = ext.ScoreBatch([complex], (ext.ConstantColumn([1.0]),))
    @test_throws ArgumentError ext.evaluate_batch!(Float64[], Float64[], invalid_score)

    large_types = []
    for N in (7, 129, 513)
        x = [sin(i*0.17) for i in 1:N]
        y = [cos(i*0.11) for i in 1:N]
        p = logdensity_model(batched_regression(; x, N); data = (; y),
            parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,))
        if N >= 129
            @test nameof(typeof(p)) == :BatchedGraphLogDensity
            push!(large_types, typeof(p))
        end
        for q in ([0.2, -0.5, -2.0], [-0.8, 1.3, 0.1], [1.2, 0.4, 2.0])
            original = copy(q)
            expected, gradient = batched_regression_reference(q, y, x)
            @test LogDensityProblems.logdensity(p, q) ≈ expected rtol=2e-13 atol=2e-10
            g = zero(q)
            _, actual = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(p), Duplicated(q, g))
            @test actual ≈ expected rtol=2e-13 atol=2e-10
            @test g ≈ gradient rtol=2e-12 atol=2e-9
            @test q == original
        end
        @test_throws DimensionMismatch LogDensityProblems.logdensity(p, zeros(2))
        @test LogDensityProblems.logdensity(p, [0.0, 0.0, 1000.0]) == -Inf
        @test LogDensityProblems.logdensity(p, [0.0, 0.0, -1000.0]) == -Inf
        value = LogDensityProblems.logdensity(p, [0.2, -0.5, 0.1])
        y[1] += 100
        x[1] += 100
        @test LogDensityProblems.logdensity(p, [0.2, -0.5, 0.1]) == value
    end
    # Dataset length changes only runtime data, not the compiled kernel type.
    @test allequal(large_types)

    # Identical factors may share arithmetic, but every likelihood occurrence
    # still contributes to the target and its derivative.
    x, y = ones(257), fill(0.7, 257)
    p = logdensity_model(batched_regression(; x, N=257); data=(; y),
        parameters=(:alpha, :beta, :sigma), transforms=(sigma=exp,))
    q, g = [0.2, -0.5, 0.1], zeros(3)
    expected, expected_gradient = batched_regression_reference(q, y, x)
    _, actual = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity,
        Active, Const(p), Duplicated(q, g))
    @test actual ≈ expected rtol=2e-13 atol=2e-10
    @test g ≈ expected_gradient rtol=2e-12 atol=2e-9

    N = 513
    x = [sin(i*0.17) for i in 1:N]
    y = Int[isodd(i) for i in 1:N]
    p = logdensity_model(batched_logistic(; x, N); data = (; y), parameters = (:beta,))
    @test nameof(typeof(p)) == :BatchedGraphLogDensity
    for b in (-1000.0, -1.7, 0.0, 2.4, 1000.0)
        eta = b .* x
        expected = sum(y .* eta .- max.(eta, 0) .- log1p.(exp.(-abs.(eta))))
        derivative = sum(x .* (y .- 1 ./ (1 .+ exp.(-eta))))
        g = zeros(1)
        _, actual = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity,
            Active, Const(p), Duplicated([b], g))
        @test actual ≈ expected rtol=2e-13 atol=1e-10
        @test only(g) ≈ derivative rtol=2e-12 atol=1e-10
    end

    # A shared user-defined integer intermediate keeps its type. Floating
    # kernel storage must not turn it into Float64 before a typed consumer.
    p = logdensity_model(typed_batch_intermediate(N=129); data=(y=zeros(129),), parameters=(:x,))
    @test nameof(typeof(p)) == :GraphLogDensity
    @test LogDensityProblems.logdensity(p, [1.2]) ≈ -130log(2pi)/2 - 1.2^2/2 - 129/2
end
