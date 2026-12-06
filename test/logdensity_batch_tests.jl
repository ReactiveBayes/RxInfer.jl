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
    lp = -log(2) - log(2pi) / 2 - alpha^2 / 8 - log(3) - log(2pi) / 2 - beta^2 / 18 -
        log(pi) - log1p(sigma^2) + q[3] - length(y) * (log(sigma) + log(2pi) / 2) - sum(abs2, residual) / (2sigma^2)
    g = [
        -alpha / 4 + sum(residual) / sigma^2,
        -beta / 9 + sum(residual .* x) / sigma^2,
        1 - 2sigma^2 / (1 + sigma^2) - length(y) + sum(abs2, residual) / sigma^2,
    ]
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
    builder = ext.FactorTraceBuilder(Any[], Any[], Dict{Any, Any}(), Dict{Any, Any}())
    branch(x) = (z = x * x; x == 0 ? 123.0 : z)
    @test isnothing(ext.trace_factor!(builder, branch, (ext.RuntimeParameterRef(1),)))
    @test isempty(builder.operations) && isempty(builder.constants) && isempty(builder.common) && isempty(builder.constant_refs)
    invalid_score = ext.ScoreBatch([complex], (ext.ConstantColumn([1.0]),))
    @test_throws ArgumentError ext.evaluate_batch!(Float64[], (), Float64[], invalid_score)

    large_types = []
    for N in (7, 129, 513)
        x = [sin(i * 0.17) for i in 1:N]
        y = [cos(i * 0.11) for i in 1:N]
        p = logdensity_model(
            batched_regression(; x, N); data = (; y),
            parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,)
        )
        if N >= 129
            @test nameof(typeof(p)) == :BatchedGraphLogDensity
            push!(large_types, typeof(p))
        end
        for q in ([0.2, -0.5, -2.0], [-0.8, 1.3, 0.1], [1.2, 0.4, 2.0])
            original = copy(q)
            expected, gradient = batched_regression_reference(q, y, x)
            @test LogDensityProblems.logdensity(p, q) ≈ expected rtol = 2.0e-13 atol = 2.0e-10
            g = zero(q)
            _, actual = Enzyme.autodiff(
                ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(p), Duplicated(q, g)
            )
            @test actual ≈ expected rtol = 2.0e-13 atol = 2.0e-10
            @test g ≈ gradient rtol = 2.0e-12 atol = 2.0e-9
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
    p = logdensity_model(
        batched_regression(; x, N = 257); data = (; y),
        parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,)
    )
    q, g = [0.2, -0.5, 0.1], zeros(3)
    expected, expected_gradient = batched_regression_reference(q, y, x)
    _, actual = Enzyme.autodiff(
        ReverseWithPrimal, LogDensityProblems.logdensity,
        Active, Const(p), Duplicated(q, g)
    )
    @test actual ≈ expected rtol = 2.0e-13 atol = 2.0e-10
    @test g ≈ expected_gradient rtol = 2.0e-12 atol = 2.0e-9

    N = 513
    x = [sin(i * 0.17) for i in 1:N]
    y = Int[isodd(i) for i in 1:N]
    p = logdensity_model(batched_logistic(; x, N); data = (; y), parameters = (:beta,))
    @test nameof(typeof(p)) == :BatchedGraphLogDensity
    for b in (-1000.0, -1.7, 0.0, 2.4, 1000.0)
        eta = b .* x
        expected = sum(y .* eta .- max.(eta, 0) .- log1p.(exp.(-abs.(eta))))
        derivative = sum(x .* (y .- 1 ./ (1 .+ exp.(-eta))))
        g = zeros(1)
        _, actual = Enzyme.autodiff(
            ReverseWithPrimal, LogDensityProblems.logdensity,
            Active, Const(p), Duplicated([b], g)
        )
        @test actual ≈ expected rtol = 2.0e-13 atol = 1.0e-10
        @test only(g) ≈ derivative rtol = 2.0e-12 atol = 1.0e-10
    end

    # A shared user-defined integer intermediate keeps its type. Floating
    # kernel storage must not turn it into Float64 before a typed consumer.
    p = logdensity_model(typed_batch_intermediate(N = 129); data = (y = zeros(129),), parameters = (:x,))
    @test nameof(typeof(p)) == :GraphLogDensity
    @test LogDensityProblems.logdensity(p, [1.2]) ≈ -130log(2pi) / 2 - 1.2^2 / 2 - 129 / 2
end

@model function batched_changepoint_regression(y, t, D, Xa, Xm, sigmas, tau, N, K, S)
    local delta, beta, cp_sum, add_sum, mult_sum, trend, mu
    k ~ Normal(mean = 0.0, var = 25.0)
    m ~ Normal(mean = 0.0, var = 25.0)
    sigma_obs ~ Normal(mean = 0.0, var = 0.25)
    for s in 1:S
        delta[s] ~ Laplace(0.0, tau)
    end
    for j in 1:K
        beta[j] ~ Normal(mean = 0.0, var = sigmas[j]^2)
    end
    for i in 1:N
        if S > 0
            cp_sum[i, 1] := D[i, 1] * delta[1]
            for s in 2:S
                cp_sum[i, s] := cp_sum[i, s - 1] + D[i, s] * delta[s]
            end
            trend[i] := k * t[i] + m + cp_sum[i, S]
        else
            trend[i] := k * t[i] + m
        end
        add_sum[i, 1] := Xa[i, 1] * beta[1]
        mult_sum[i, 1] := Xm[i, 1] * beta[1]
        for j in 2:K
            add_sum[i, j] := add_sum[i, j - 1] + Xa[i, j] * beta[j]
            mult_sum[i, j] := mult_sum[i, j - 1] + Xm[i, j] * beta[j]
        end
        mu[i] := trend[i] * (1.0 + mult_sum[i, K]) + add_sum[i, K]
        y[i] ~ Normal(mean = mu[i], var = sigma_obs^2)
    end
end

@testset "Nested shared columns keep static activity" begin
    N, K, S = 129, 5, 7
    t = collect(range(0.0, 1.0; length = N))
    tc = collect(range(0.2, 0.8; length = S))
    A = Float64.(t .>= transpose(tc))
    X = [0.2sin(i * j / 17) for i in 1:N,j in 1:K]
    sa, sm = Float64.([isodd(j) for j in 1:K]), Float64.([iseven(j) for j in 1:K])
    D, Xa, Xm = A .* (t .- transpose(tc)), X .* transpose(sa), X .* transpose(sm)
    sigmas, tau = [0.5 + 0.3j for j in 1:K], 0.2
    y = [0.3cos(i / 7) for i in 1:N]
    p = logdensity_model(
        batched_changepoint_regression(; t, D, Xa, Xm, sigmas, tau, N, K, S);
        data = (; y), parameters = (:k, :m, :delta, :sigma_obs, :beta), transforms = (sigma_obs = exp,)
    )
    @test nameof(typeof(p)) == :BatchedGraphLogDensity
    reference = function (q)
        k, m = q[1:2]
        delta = q[3:(2 + S)]
        logsigma = q[3 + S]
        sigma = exp(logsigma)
        beta = q[(4 + S):end]
        trend = (k .+ A * delta) .* t .+ m .- A * (tc .* delta)
        mu = trend .* (1 .+ X * (beta .* sm)) .+ X * (beta .* sa)
        logpdf(Normal(0, 5), k) + logpdf(Normal(0, 5), m) + logpdf(Normal(0, 0.5), sigma) + logsigma +
            sum(logpdf(Laplace(0, tau), v) for v in delta) +
            sum(logpdf(Normal(0, sigmas[j]), beta[j]) for j in 1:K) +
            sum(logpdf(Normal(mu[i], sigma), y[i]) for i in 1:N)
    end
    for scale in (0.1, 0.2, -0.3)
        q = scale .* sin.(collect(1:(K + S + 3)))
        original, g = copy(q), zero(q)
        _, actual = Enzyme.autodiff(
            ReverseWithPrimal, LogDensityProblems.logdensity,
            Active, Const(p), Duplicated(q, g)
        )
        @test actual ≈ reference(q) atol = 2.0e-8 rtol = 2.0e-11
        finite_difference = map(eachindex(q)) do j
            h = cbrt(eps(Float64)) * max(1, abs(q[j]))
            plus, minus = copy(q), copy(q)
            plus[j] += h
            minus[j] -= h
            (reference(plus) - reference(minus)) / (2h)
        end
        @test maximum(abs.(g - finite_difference) ./ max.(1, abs.(g), abs.(finite_difference))) < 3.0e-6
        @test q == original
    end
end

@model function wide_broadcast_regression(y, x1, x2, x3, x4, x5, x6, x7, x8)
    local beta
    for k in 1:9
        beta[k] ~ Normal(mean = 0.0, var = 4.0)
    end
    sigma ~ Uninformative()
    y .~ Normal(mean = beta[1] .+ beta[2] .* x1 .+ beta[3] .* x2 .+ beta[4] .* x3 .+ beta[5] .* x4 .+
        beta[6] .* x5 .+ beta[7] .* x6 .+ beta[8] .* x7 .+ beta[9] .* x8, var = sigma^2)
end

@testset "32 or more batches run unrolled" begin
    # Indicator-like covariates (zeros in varying rows, as in PosteriorDB's nes)
    # give each row's fused mean chain its own shape. Fused graphs then have 32
    # or more batches, where recursion over a tuple of batches stops unrolling.
    for (N, evaluation) in ((60, :fused), (60, :nodes), (200, :traced))
        X = [ones(N) [mod(i, j + 1) == 0 ? 0.0 : 0.3sin(i * j) for i in 1:N, j in 1:8]]
        y = [0.4cos(i / 5) + 0.1i / N for i in 1:N]
        p = logdensity_model(
            wide_broadcast_regression(; (Symbol(:x, j) => X[:, j + 1] for j in 1:8)...);
            data = (; y), parameters = (:beta, :sigma), transforms = (sigma = exp,), evaluation
        )
        @test nameof(typeof(p)) == :BatchedGraphLogDensity
        evaluation === :nodes || @test length(p.batches) >= 32
        for scale in (0.1, -0.2)
            q = scale .* cos.(collect(1:10))
            beta, sigma = q[1:9], exp(q[10])
            residual = y .- X * beta
            lp = sum(-b^2 / 8 - log(2) - log(2pi) / 2 for b in beta) + q[10] -
                N * (log(sigma) + log(2pi) / 2) - sum(abs2, residual) / (2sigma^2)
            expected = [-beta ./ 4 .+ X' * residual ./ sigma^2; 1 - N + sum(abs2, residual) / sigma^2]
            original, g = copy(q), zero(q)
            _, actual = Enzyme.autodiff(
                ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(p), Duplicated(q, g)
            )
            @test actual ≈ lp rtol = 1.0e-12
            @test g ≈ expected rtol = 1.0e-10
            @test q == original
        end
    end
end

@testset "Repeated covariate values keep rows in one batch" begin
    # `prepare` stores identical arithmetic once, such as `beta * x[i]` for
    # every `i` with the same indicator or count `x[i]`. Those shared products
    # must not split otherwise identical likelihood rows into separate batches.
    N = 257
    y = [cos(i * 0.11) for i in 1:N]
    model(x) = logdensity_model(
        batched_regression(; x, N); data = (; y),
        parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,)
    )
    continuous = model([sin(i * 0.17) for i in 1:N])
    @test nameof(typeof(continuous)) == :BatchedGraphLogDensity
    for x in ([Float64(isodd(i)) for i in 1:N], [Float64(i % 3) for i in 1:N])
        p = model(x)
        @test nameof(typeof(p)) == :BatchedGraphLogDensity
        @test length(p.batches) == length(continuous.batches)
        for q in ([0.2, -0.5, -2.0], [-0.8, 1.3, 0.1])
            expected, gradient = batched_regression_reference(q, y, x)
            g = zero(q)
            _, actual = Enzyme.autodiff(
                ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(p), Duplicated(copy(q), g)
            )
            @test actual ≈ expected rtol = 2.0e-13 atol = 2.0e-10
            @test g ≈ gradient rtol = 2.0e-12 atol = 2.0e-9
        end
    end
end
