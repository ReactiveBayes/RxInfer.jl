using Test, RxInfer, LogDensityProblems, Enzyme, Random

# High-precision test oracle: exact integer combinations and a direct log PMF,
# independent of the production BernoulliLogit and logabsbinomial calls.
function binomial_logit_reference(n, k, eta)
    return setprecision(256) do
        z = BigFloat(eta)
        coefficient = BigFloat(binomial(big(n), big(k)))
        Float64(log(coefficient) + k * z - n * log1p(exp(z)))
    end
end

# Evaluate the derivative with the small tail on the appropriate side, so the
# oracle itself does not cancel the derivative for endpoint counts.
function binomial_logit_derivative(n, k, eta)
    if eta >= 0
        tail = exp(-eta)
        return k - n + n * tail / (1 + tail)
    end
    tail = exp(eta)
    return k - n * tail / (1 + tail)
end

@testset "BinomialLogit distribution" begin
    for n in (0, 1, 7, 50, 1000), eta in (-1000.0, -40.0, -2.0, 0.0, 1.7, 40.0, 1000.0)
        d = BinomialLogit(n, eta)
        @test params(d) == (n, eta)
        @test minimum(d) == 0 && maximum(d) == n
        for k in unique((0, n ÷ 2, n))
            expected = binomial_logit_reference(n, k, eta)
            @test logpdf(d, k) ≈ expected atol = 2.0e-10 rtol = 2.0e-13
            @test logpdf(d, Float64(k)) == logpdf(d, k)
        end
        for k in (-1.0, n + 1.0, 0.5, NaN, Inf)
            @test logpdf(d, k) == -Inf
        end
    end
    for eta in (-2.0, 0.0, 1.7)
        d = BinomialLogit(7, eta)
        p = 1 / (1 + exp(-eta))
        @test sum(pdf(d, k) for k in 0:7) ≈ 1
        @test mean(d) ≈ 7p
        @test var(d) ≈ 7p * (1 - p)
    end
    for eta in (-Inf, Inf)
        @test logpdf(BinomialLogit(0, eta), 0) == 0
        @test logpdf(BinomialLogit(7, eta), eta > 0 ? 7 : 0) == 0
        @test logpdf(BinomialLogit(7, eta), 3) == -Inf
        @test logpdf(BinomialLogit(7, eta), eta > 0 ? 0 : 7) == -Inf
    end
    @test_throws ArgumentError BinomialLogit(-1, 0.0)
    @test_throws ArgumentError BinomialLogit(1, NaN)
    @test params(BinomialLogit(3)) == (3, 0.0)
    @test logpdf(BinomialLogit(3, 0), 1) ≈ log(3 / 8)
    @test all(x -> x in 0:7, rand(MersenneTwister(63), BinomialLogit(7, 0.2), 20))
end

@model function binomial_logit_density(y, n, x, N)
    beta ~ Uninformative()
    for i in 1:N
        eta[i] := beta * x[i]
        y[i] ~ BinomialLogit(n[i], eta[i])
    end
end

@model function fixed_binomial_logit_density(y, law)
    beta ~ Normal(mean = 0.0, var = 1.0)
    y ~ law
end

@model function latent_binomial_logit_density()
    y ~ BinomialLogit(3, 0.1)
end

@testset "Native binomial-logit densities and ordinary Enzyme" begin
    for N in (1, 7, 129)
        n = [i % 5 == 0 ? 0 : 1 + i % 17 for i in 1:N]
        y = [i % 3 == 0 ? n[i] : i % 3 == 1 ? 0 : n[i] ÷ 2 for i in 1:N]
        x = [isodd(i) ? 1.0 : -0.5 for i in 1:N]
        problem = logdensity_model(binomial_logit_density(; n, x, N); data = (; y), parameters = (:beta,))
        @test nameof(typeof(problem)) == (N >= 129 ? :BatchedGraphLogDensity : :GraphLogDensity)
        for beta in (-1000.0, -40.0, -1.7, 0.0, 2.3, 40.0, 1000.0)
            q, g = [beta], zeros(1)
            original = copy(q)
            expected = sum(binomial_logit_reference(n[i], y[i], beta * x[i]) for i in 1:N)
            derivative = sum(x[i] * binomial_logit_derivative(n[i], y[i], beta * x[i]) for i in 1:N)
            @test LogDensityProblems.logdensity(problem, q) ≈ expected rtol = 2.0e-12 atol = 2.0e-9
            _, actual = Enzyme.autodiff(
                ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(problem), Duplicated(q, g)
            )
            @test actual ≈ expected rtol = 2.0e-12 atol = 2.0e-9
            @test only(g) ≈ derivative rtol = 2.0e-12 atol = 2.0e-11
            @test q == original
        end
        before = LogDensityProblems.logdensity(problem, [0.2])
        n[1] += 100
        y[1] += 100
        x[1] += 100
        @test LogDensityProblems.logdensity(problem, [0.2]) == before
    end
    problem = logdensity_model(
        fixed_binomial_logit_density(law = BinomialLogit(11, -40.0));
        data = (y = 7,), parameters = (:beta,)
    )
    @test LogDensityProblems.logdensity(problem, [0.2]) ≈
        -log(2pi) / 2 - 0.2^2 / 2 + binomial_logit_reference(11, 7, -40.0)
    @test_throws ArgumentError logdensity_model(latent_binomial_logit_density(); parameters = (:y,))
end
