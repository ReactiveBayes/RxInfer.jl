using Test, RxInfer, LogDensityProblems, Enzyme, LinearAlgebra

# RxInferExamples' feature regression: one multivariate coefficient variable
# and a multivariate likelihood over the whole observation vector.
@model function multivariate_feature_regression(X, y, μ, Σ, Λ)
    ω ~ MvNormal(mean = μ, covariance = Σ)
    y ~ MvNormal(mean = X * ω, covariance = Λ)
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

multivariate_normal(x, m) = -(x - m)^2 / 2 - log(2pi) / 2
multivariate_logpdf(x, m, S) = -dot(x - m, S \ (x - m)) / 2 - logdet(S) / 2 - length(x) * log(2pi) / 2

function multivariate_gradient_check(problem, q, expected, gradient)
    g = zero(q)
    @test LogDensityProblems.logdensity(problem, q) ≈ expected rtol = 1.0e-12
    _, actual = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(copy(q), g))
    @test actual ≈ expected rtol = 1.0e-12
    @test g ≈ gradient rtol = 1.0e-10 atol = 1.0e-10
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
