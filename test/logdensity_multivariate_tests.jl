using Test, RxInfer, LogDensityProblems, Enzyme, LinearAlgebra

# RxInferExamples' feature regression: one multivariate coefficient variable
# and a multivariate likelihood over the whole observation vector.
@model function multivariate_feature_regression(X, y, μ, Σ, Λ)
    ω ~ MvNormal(mean = μ, covariance = Σ)
    y ~ MvNormal(mean = X * ω, covariance = Λ)
end

# The notebook's own spelling: the design matrix is built from basis functions
# inside the model, and both covariances are RxInfer's identity `I`.
@model function notebook_feature_regression(ϕs, x, y, μ, Σ, Λ)
    ω ~ MvNormal(mean = μ, covariance = Σ)
    Φₓ = [ϕ(xᵢ) for xᵢ in x, ϕ in ϕs]
    y ~ MvNormal(mean = Φₓ * ω, covariance = Λ)
end

# An intercept, coefficients and an iid noise precision.
@model function multivariate_iid_regression(X, y, N, K)
    α ~ Normal(mean = 0.0, variance = 1.0)
    β ~ MvNormalMeanScalePrecision(zeros(K), 1.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    y ~ MvNormalMeanScalePrecision(X * β + α * ones(N), τ)
end

# The documented per-observation form, `dot(c, x)` with a multivariate variable.
@model function multivariate_row_dot(y, X, K)
    β ~ MvNormalMeanScalePrecision(zeros(K), 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = dot(X[i, :], β), var = 1.0)
    end
end

# An autoregression in its natural spelling: each step's mean is the dot product
# of the coefficients with that step's lagged observations.
@model function multivariate_autoregression(y, yobs, K, T)
    β ~ MvNormalMeanScalePrecision(zeros(K), 1.0)
    for t in (K + 1):T
        y[t] ~ Normal(mean = dot(β, yobs[(t - 1):-1:(t - K)]), var = 1.0)
    end
end

# Rows select elements of a vector node: one centred multivariate variable ...
@model function multivariate_centered_selector(y, K)
    c ~ MvNormalMeanScalePrecision(zeros(K), 1.0)
    m := mean(c)
    for i in 1:K
        y[i] ~ Normal(mean = getindex(c, i) - m, var = 1.0)
    end
end

# ... or a linear predictor over scalar coefficients collected with `vcat`.
@model function multivariate_assembled_selector(y, X, N, K)
    local b
    for k in 1:K
        b[k] ~ Normal(mean = 0.0, var = 1.0)
    end
    bvec := vcat(b)
    eta := X * bvec
    for i in 1:N
        y[i] ~ Normal(mean = getindex(eta, i), var = 1.0)
    end
end

@model function multivariate_scalar_regression(y, x, N)
    alpha ~ Normal(mean = 0.0, var = 4.0)
    beta ~ Normal(mean = 0.0, var = 9.0)
    sigma ~ Gamma(shape = 2.0, rate = 1.0)
    for i in 1:N
        y[i] ~ Normal(mean = alpha + beta * x[i], var = sigma^2)
    end
end

# Scaled coefficients assembled with `vcat` over a vector of scalar variables,
# as in a regularized horseshoe.
@model function multivariate_gathered_coefficients(y, X, N, D)
    local z, beta
    s ~ Normal(mean = 1.0, var = 1.0)
    for j in 1:D
        z[j] ~ Normal(mean = 0.0, var = 1.0)
        beta[j] := z[j] * s
    end
    coefficients := vcat(beta)
    eta := X * coefficients
    for i in 1:N
        y[i] ~ Normal(mean = getindex(eta, i), var = 1.0)
    end
end

multivariate_normal(x, m) = -(x - m)^2 / 2 - log(2pi) / 2
multivariate_logpdf(x, m, S) = -dot(x - m, S \ (x - m)) / 2 - logdet(S) / 2 - length(x) * log(2pi) / 2

function multivariate_gradient_check(problem, q, expected, gradient)
    g = zero(q)
    @test LogDensityProblems.logdensity(problem, q) ≈ expected rtol = 1.0e-12
    _, actual = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(copy(q), g))
    @test actual ≈ expected rtol = 1.0e-12
    return @test g ≈ gradient rtol = 1.0e-10 atol = 1.0e-10
end

@testset "Multivariate variables, array constants and ordinary Enzyme" begin
    N, K = 6, 2
    X = [sin(i * k) for i in 1:N, k in 1:K]
    y = [cos(i) for i in 1:N]
    Σ = [2.0 0.3; 0.3 1.0]
    Λ = Matrix(Diagonal(fill(0.5, N))) + 0.1 * ones(N, N)
    μ = [0.1, -0.2]
    problem = logdensity_model(multivariate_feature_regression(; X, μ, Σ, Λ); data = (; y), parameters = (:ω,))
    @test LogDensityProblems.dimension(problem) == K
    for ω in ([0.3, -0.4], [-1.0, 2.0])
        # Density only: ordinary Enzyme Reverse cannot differentiate a dense
        # covariance MvNormal's log density with a constant covariance.
        @test LogDensityProblems.logdensity(problem, ω) ≈ multivariate_logpdf(ω, μ, Σ) + multivariate_logpdf(y, X * ω, Λ) rtol = 1.0e-12
    end

    for (N, K) in ((6, 2), (300, 5))
        X = [sin(0.1 * i * k) for i in 1:N, k in 1:K]
        y = [cos(0.3 * i) for i in 1:N]
        problem = logdensity_model(multivariate_iid_regression(; X, N, K); data = (; y), parameters = (:α, :β, :τ), transforms = (τ = exp,))
        @test LogDensityProblems.dimension(problem) == K + 2
        q = vcat(0.1, [0.05 * sin(k) for k in 1:K], 0.2)
        a, b, t = q[1], q[2:(K + 1)], exp(q[end])
        r = y .- X * b .- a
        expected = multivariate_normal(a, 0.0) + sum(multivariate_normal.(b, 0.0)) - t + q[end] +
            N * log(t) / 2 - t * sum(abs2, r) / 2 - N * log(2pi) / 2
        gradient = vcat(-a + t * sum(r), -b .+ t .* (X' * r), -t + 1 + N / 2 - t * sum(abs2, r) / 2)
        multivariate_gradient_check(problem, q, expected, gradient)
    end

    for (N, K) in ((3, 2), (200, 4))
        X = [sin(0.1 * i * k) for i in 1:N, k in 1:K]
        y = [cos(0.3 * i) for i in 1:N]
        problem = logdensity_model(multivariate_row_dot(; X, K); data = (; y), parameters = (:β,))
        q = [0.1 * cos(k) for k in 1:K]
        r = y .- X * q
        multivariate_gradient_check(problem, q, sum(multivariate_normal.(q, 0.0)) + sum(multivariate_normal.(y, X * q)), X' * r .- q)
    end
end

@testset "Identity covariances (`covariance = I`)" begin
    N = 12
    x = collect(range(-2, 2, length = N))
    y = [cos(0.3 * i) for i in 1:N]
    ϕs = [(t) -> t^i for i in 0:3]
    Φ = [ϕ(t) for t in x, ϕ in ϕs]
    for (Σ, Λ) in ((I, I), (2.0I, 0.5I))
        problem = logdensity_model(notebook_feature_regression(; ϕs, x, μ = zeros(4), Σ, Λ); data = (; y), parameters = (:ω,))
        @test LogDensityProblems.dimension(problem) == 4
        for ω in ([0.3, -0.4, 0.1, 0.05], [-1.0, 2.0, 0.0, -0.2])
            @test LogDensityProblems.logdensity(problem, ω) ≈
                multivariate_logpdf(ω, zeros(4), Matrix(Σ, 4, 4)) + multivariate_logpdf(y, Φ * ω, Matrix(Λ, N, N)) rtol = 1.0e-12
        end
    end
end

@testset "Array nodes in large graphs and evaluation modes" begin
    # Each array result is computed once per call; the rows that index it run as one loop.
    for K in (3, 200)
        y = [sin(i) for i in 1:K]
        problem = logdensity_model(multivariate_centered_selector(; K); data = (; y), parameters = (:c,))
        @test nameof(typeof(problem)) == (K >= 128 ? :BatchedGraphLogDensity : :GraphLogDensity)
        q = [0.2 * cos(i) for i in 1:K]
        r = y .- (q .- sum(q) / K)
        multivariate_gradient_check(problem, q, sum(multivariate_normal.(q, 0.0)) + sum(multivariate_normal.(r, 0.0)), r .- sum(r) / K .- q)
    end
    N, K = 300, 4
    X = [sin(0.1 * i * k) for i in 1:N, k in 1:K]
    y = [cos(0.3 * i) for i in 1:N]
    q = [0.1 * cos(k) for k in 1:K]
    r = y .- X * q
    expected = sum(multivariate_normal.(q, 0.0)) + sum(multivariate_normal.(r, 0.0))
    for evaluation in (:traced, :fused, :nodes)
        problem = logdensity_model(multivariate_assembled_selector(; X, N, K); data = (; y), parameters = (:b,), evaluation)
        @test nameof(typeof(problem)) == :BatchedGraphLogDensity
        multivariate_gradient_check(problem, q, expected, X' * r .- q)
    end

    # The modes differ only in how much of a scalar graph is composed or traced.
    N = 200
    x = [sin(i) for i in 1:N]
    y = [cos(0.3 * i) for i in 1:N]
    q = [0.1, 0.2, 0.3]
    a, b, s = q[1], q[2], exp(q[3])
    r = y .- a .- b .* x
    expected = -a^2 / 8 - log(8pi) / 2 - b^2 / 18 - log(18pi) / 2 + log(s) - s + q[3] -
        sum(abs2, r) / (2s^2) - N * log(2pi * s^2) / 2
    gradient = [sum(r) / s^2 - a / 4, sum(r .* x) / s^2 - b / 9, 1 - s + sum(abs2, r) / s^2 - N + 1]
    for evaluation in (:traced, :fused, :nodes)
        problem = logdensity_model(multivariate_scalar_regression(; x, N); data = (; y), parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,), evaluation)
        @test nameof(typeof(problem)) == :BatchedGraphLogDensity
        multivariate_gradient_check(problem, q, expected, gradient)
    end
    @test_throws ArgumentError logdensity_model(multivariate_scalar_regression(; x, N); data = (; y), parameters = (:alpha, :beta, :sigma), evaluation = :compiled)
end

@testset "vcat of many scalar variables" begin
    # The elements are the rows of one column, so the batches' types and their
    # compiled gradient do not depend on how many elements there are (both
    # sizes are past the 128 factors where factor tracing starts).
    ext = Base.get_extension(RxInfer, :LogDensityProblemsExt)
    N = 30
    types = map((150, 400)) do D
        X = [0.3sin(i * j / 11) for i in 1:N, j in 1:D]
        y = [cos(0.3 * i) for i in 1:N]
        problem = logdensity_model(multivariate_gathered_coefficients(; X, N, D); data = (; y), parameters = (:s, :z))
        @test count(b -> b isa ext.GatheredArrayBatch, problem.batches) == 1
        q = [0.7; [0.2 * cos(j) for j in 1:D]]
        s, z = q[1], q[2:end]
        r = y .- X * (s .* z)
        expected = multivariate_normal(s, 1.0) + sum(multivariate_normal.(z, 0.0)) + sum(multivariate_normal.(r, 0.0))
        multivariate_gradient_check(problem, q, expected, [1 - s + dot(z, X' * r); -z .+ s .* (X' * r)])
        typeof(problem.batches)
    end
    @test types[1] === types[2]
end

@testset "Row dot products with constant vectors" begin
    # Up to DOT_EXPANSION_LIMIT coordinates, each dot product becomes the scalar
    # products it sums; past it, the rows share one matrix-vector product.
    # Either way no row calls `dot`. Both operand orders are covered.
    ext = Base.get_extension(RxInfer, :LogDensityProblemsExt)
    mentions(T, F) = T === F || T isa DataType && any(p -> p isa Type && mentions(p, F), T.parameters)
    for K in (4, 20)
        T = 200 + K
        yobs = [sin(0.37 * t) + 0.1 * cos(t) for t in 1:T]
        L = [yobs[t - j] for t in (K + 1):T, j in 1:K]
        q = [0.05 * cos(k) for k in 1:K]
        r = yobs[(K + 1):T] .- L * q
        expected = sum(multivariate_normal.(q, 0.0)) + sum(multivariate_normal.(r, 0.0))
        for evaluation in (:traced, :fused, :nodes)
            problem = logdensity_model(multivariate_autoregression(; yobs, K, T); data = (; y = yobs), parameters = (:β,), evaluation)
            @test problem isa ext.BatchedGraphLogDensity
            @test !mentions(typeof(problem.batches), typeof(dot))
            @test count(b -> b isa ext.ArrayBatch && b.f === (*), problem.batches) == (K > ext.DOT_EXPANSION_LIMIT)
            multivariate_gradient_check(problem, q, expected, L' * r .- q)
        end
        problem = logdensity_model(multivariate_row_dot(; X = L, K); data = (; y = yobs[(K + 1):T]), parameters = (:β,))
        @test !mentions(typeof(problem.batches), typeof(dot))
        multivariate_gradient_check(problem, q, expected, L' * r .- q)
    end
end
