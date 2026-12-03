using Test
using RxInfer, LogDensityProblems, Enzyme

@model function flat_density_model()
    x ~ Uninformative()
end

@model function observed_discrete_density(y, counts, N)
    beta ~ Uninformative()
    probability := 1 / (1 + exp(0.0 - beta))
    rate := exp(beta)
    for i in 1:N
        y[i] ~ Bernoulli(probability)
        counts[i] ~ Poisson(rate)
    end
end

@model function latent_discrete_density(y)
    x ~ Bernoulli(0.5)
    y ~ Normal(mean = x, var = 1.0)
end

@model function fixed_discrete_density(y, observation_law)
    beta ~ Normal(mean = 0.0, var = 4.0)
    y ~ observation_law
end

@model function observed_logit_density(y)
    beta ~ Uninformative()
    y ~ BernoulliLogit(beta)
end

@testset "Native flat factors and observed discrete factors" begin
    for transform in (identity, exp)
        density = logdensity_model(flat_density_model(); parameters = (:x,), transforms = (x = transform,))
        @test LogDensityProblems.dimension(density) == 1
        for x in (-7.0, 0.0, 4.0)
            q, g = [x], zeros(1)
            expected = transform === exp ? x : 0.0
            @test LogDensityProblems.logdensity(density, q) == expected
            _, lp = Enzyme.autodiff(
                Enzyme.ReverseWithPrimal, LogDensityProblems.logdensity,
                Enzyme.Active, Enzyme.Const(density), Enzyme.Duplicated(q, g)
            )
            @test lp == expected
            @test g == [transform === exp ? 1.0 : 0.0]
        end
    end

    for y in ([0], [1], [1, 0, 1, 0, 1])
        counts = collect(0:(length(y) - 1))
        density = logdensity_model(
            observed_discrete_density(N = length(y));
            data = (; y, counts), parameters = (:beta,)
        )
        observed_y, observed_counts = copy(y), copy(counts)
        for x in (-8.0, -0.5, 0.0, 2.3, 5.0)
            q, g = [x], zeros(1)
            # Independently sum the Bernoulli and Poisson log PMFs. No
            # distribution or adapter code is reused by this oracle.
            expected = sum(y) * x - length(y) * log1p(exp(x)) +
                sum(counts) * x - length(counts) * exp(x) -
                sum(sum(log.(1:c); init = 0.0) for c in counts)
            derivative = sum(y) - length(y) / (1 + exp(-x)) + sum(counts) - length(counts) * exp(x)
            @test LogDensityProblems.logdensity(density, q) ≈ expected atol = 2.0e-12 rtol = 2.0e-13
            _, lp = Enzyme.autodiff(
                Enzyme.ReverseWithPrimal, LogDensityProblems.logdensity,
                Enzyme.Active, Enzyme.Const(density), Enzyme.Duplicated(q, g)
            )
            @test lp ≈ expected atol = 2.0e-12 rtol = 2.0e-13
            @test only(g) ≈ derivative atol = 2.0e-12 rtol = 2.0e-13
            @test q == [x]
        end
        @test y == observed_y && counts == observed_counts
        before = LogDensityProblems.logdensity(density, [0.2])
        y[1] = 1 - y[1]
        counts[1] += 7
        @test LogDensityProblems.logdensity(density, [0.2]) == before
    end

    # Native distribution instances use logpdf, independently of nodefunction.
    fixed = logdensity_model(
        fixed_discrete_density(observation_law = Poisson(2.0));
        data = (y = 3,), parameters = (:beta,)
    )
    @test LogDensityProblems.logdensity(fixed, [0.4]) ≈
        -log(2) - log(2pi) / 2 - (0.4 / 2)^2 / 2 + 3log(2) - 2 - log(6)
    # This continuous backend does not silently relax or marginalize a latent
    # discrete variable. Such a model requires a separate discrete algorithm.
    @test_throws ArgumentError logdensity_model(
        latent_discrete_density();
        data = (y = 0.1,), parameters = (:x,)
    )
end

@testset "Native logit distribution at extreme continuous inputs" begin
    for y in (0, 1)
        density = logdensity_model(observed_logit_density(); data = (; y), parameters = (:beta,))
        for x in (-1000.0, -40.0, 0.0, 40.0, 1000.0)
            q, g = [x], zeros(1)
            expected = y * x - max(x, 0) - log1p(exp(-abs(x)))
            @test LogDensityProblems.logdensity(density, q) ≈ expected
            _, lp = Enzyme.autodiff(
                Enzyme.ReverseWithPrimal, LogDensityProblems.logdensity,
                Enzyme.Active, Enzyme.Const(density), Enzyme.Duplicated(q, g)
            )
            @test lp ≈ expected
            @test only(g) ≈ y - 1 / (1 + exp(-x)) atol = 2.0e-15
        end
    end
end
