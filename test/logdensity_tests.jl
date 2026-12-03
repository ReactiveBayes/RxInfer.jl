using Test, Random
using RxInfer, LogDensityProblems, LogDensityProblemsAD, Enzyme
include("../examples/logdensity/eight_schools.jl")

# Independent formulas derived from the two Stan programs, including all
# normalization constants and the positive-tau change of variables. These are
# test oracles only; neither the adapter nor the timed model calls them.
function schools_reference(kind, q, y, sigma)
    J = length(y)
    mu, tau = q[J + 1], exp(q[J + 2])
    lognormal(x, m, s) = -log(s) - log(2pi) / 2 - ((x - m) / s)^2 / 2
    lp = lognormal(mu, 0, 5) - log(5pi) - log1p((tau / 5)^2) + q[J + 2]
    g = zeros(length(q))
    g[J + 1] = -mu / 25
    g[J + 2] = 1 - 2tau^2 / (25 + tau^2)
    for j in 1:J
        if kind === :centered
            theta = q[j]
            lp += lognormal(theta, mu, tau) + lognormal(y[j], theta, sigma[j])
            g[j] = (y[j] - theta) / sigma[j]^2 - (theta - mu) / tau^2
            g[J + 1] += (theta - mu) / tau^2
            g[J + 2] += -1 + ((theta - mu) / tau)^2
        else
            theta = mu + tau * q[j]
            residual = (y[j] - theta) / sigma[j]^2
            lp += lognormal(q[j], 0, 1) + lognormal(y[j], theta, sigma[j])
            g[j] = -q[j] + tau * residual
            g[J + 1] += residual
            g[J + 2] += tau * q[j] * residual
        end
    end
    return lp, g
end

@testset "Eight schools: density and ordinary Enzyme Reverse" begin
    rng = MersenneTwister(7813)
    for J in (1, 3, 8, 17)
        y = J == 8 ? Float64[28, 8, -3, 7, -1, 1, 18, 12] : 8randn(rng, J)
        sigma = J == 8 ? Float64[15, 10, 16, 11, 9, 11, 10, 18] : 2 .+ 5rand(rng, J)
        for kind in (:centered, :noncentered)
            problem = eight_schools_problem(kind, y, sigma)
            gradient = ADgradient(:Enzyme, problem; mode = Enzyme.Reverse)
            @test LogDensityProblems.dimension(problem) == J + 2
            @test LogDensityProblems.capabilities(typeof(problem)) == LogDensityProblems.LogDensityOrder{0}()
            for k in 1:64
                q = 3randn(rng, J + 2)
                q[end] = -5 + 10rand(rng)
                original = copy(q)
                expected, expected_gradient = schools_reference(kind, q, y, sigma)
                value = @inferred LogDensityProblems.logdensity(problem, q)
                advalue, actual_gradient = LogDensityProblems.logdensity_and_gradient(gradient, q)
                @test value ≈ expected rtol = 5.0e-13 atol = 2.0e-11
                @test advalue ≈ expected rtol = 5.0e-13 atol = 2.0e-11
                @test actual_gradient ≈ expected_gradient rtol = 5.0e-12 atol = 2.0e-9
                @test q == original
            end
            @test_throws DimensionMismatch LogDensityProblems.logdensity(problem, zeros(J + 1))
            q = zeros(J + 2)
            q[end] = 1000
            @test LogDensityProblems.logdensity(problem, q) == -Inf
            q[end] = -1000
            @test LogDensityProblems.logdensity(problem, q) == -Inf
        end
        pc = eight_schools_problem(:centered, y, sigma)
        pn = eight_schools_problem(:noncentered, y, sigma)
        q = randn(rng, J + 2)
        qc = copy(q)
        qc[1:J] .= q[J + 1] .+ exp(q[end]) .* q[1:J]
        @test LogDensityProblems.logdensity(pc, qc) + J * q[end] ≈ LogDensityProblems.logdensity(pn, q)
    end
end

@model function scalar_transforms_model(y, sigma)
    x ~ Normal(mean = 0.0, var = 1.0)
    z := sin(x)
    y ~ Normal(mean = z, var = sigma^2)
end

@model function discrete_density_model(y)
    x ~ Bernoulli(0.5)
    y ~ Normal(mean = x, var = 1.0)
end

@model function fixed_distribution_model(y, prior)
    x ~ prior
    y ~ NormalMeanVariance(x, 2.0)
end

@testset "Graph semantics, data ownership and validation" begin
    y = [28.0, 8.0, -3.0]
    sigma = [15.0, 10.0, 16.0]
    p = eight_schools_problem(:noncentered, y, sigma)
    q = [0.2, -0.1, 0.3, 1.5, 0.7]
    before = LogDensityProblems.logdensity(p, q)
    y[1] = 1000
    sigma[1] = 0.01
    @test LogDensityProblems.logdensity(p, q) == before
    @test LogDensityProblems.logdensity(eight_schools_problem(:noncentered, y, sigma), q) != before

    generator = scalar_transforms_model()
    # sigma^2 depends entirely on observed data. GraphPPL stores this as a
    # linked data node rather than a factor; preparation must evaluate it.
    p = logdensity_model(generator; data = (y = 0.7, sigma = 2.0), parameters = (:x,))
    for x in (-2.0, 0.0, 1.7)
        @test LogDensityProblems.logdensity(p, [x]) ≈ logpdf(Normal(0, 1), x) + logpdf(Normal(sin(x), 2), 0.7)
    end
    fixed = logdensity_model(
        fixed_distribution_model(prior = Cauchy(0, 2));
        data = (y = 0.7,), parameters = (:x,)
    )
    @test LogDensityProblems.logdensity(fixed, [0.2]) ≈ logpdf(Cauchy(0, 2), 0.2) + logpdf(Normal(0.2, sqrt(2)), 0.7)
    @test_throws ArgumentError logdensity_model(generator; data = (y = 1.0, sigma = 1.0), parameters = ())
    @test_throws ArgumentError logdensity_model(generator; data = (y = 1.0, sigma = 1.0), parameters = (:x, :x))
    @test_throws ArgumentError logdensity_model(generator; data = (y = 1.0, sigma = 1.0), parameters = (:x, :z))
    @test_throws ArgumentError logdensity_model(generator; data = (y = 1.0, sigma = 1.0), parameters = (:x,), transforms = (x = sin,))
    @test_throws ArgumentError logdensity_model(generator; data = (y = 1.0, sigma = 1.0), parameters = (:x,), transforms = (z = exp,))
    @test_throws ArgumentError logdensity_model(discrete_density_model(); data = (y = 1.0,), parameters = (:x,))
    @test_throws ArgumentError eight_schools_problem(:noncentered, [1.0], [0.0])
    @test_throws DimensionMismatch eight_schools_problem(:centered, [1.0], [1.0, 2.0])
end
