using Test, RxInfer, LogDensityProblems, Enzyme
import TransformVariables as TV

@model function transformed_gaussian(y, N)
    theta ~ Normal(mean = 0.0, var = 9.0)
    for i in 1:N
        y[i] ~ Normal(mean = theta, var = 4.0)
    end
end

@model function transformed_vector(y, N)
    for i in 1:N
        theta[i] ~ Uninformative()
        y[i] ~ Normal(mean = theta[i], var = 1.0)
    end
end

@model function transformed_binomial(k, n)
    theta ~ Beta(2.0, 3.0)
    k ~ Binomial(n, theta)
end

# These oracles deliberately do not call the transformation library.
function interval_reference(x, a, b)
    p = 1 / (1 + exp(-x))
    return a + (b - a) * p, log(b - a) + x - 2log1p(exp(x)), (b - a) * p * (1 - p), 1 - 2p
end

@testset "Scalar parameter transformations" begin
    cases = (
        (identity, x -> (x, 0.0, 1.0, 0.0)),
        (exp, x -> (exp(x), x, exp(x), 1.0)),
        (TV.as(Real, -2.0, 5.0), x -> interval_reference(x, -2.0, 5.0)),
        (TV.as(Real, 3.0, 8.0), x -> interval_reference(x, 3.0, 8.0)),
        (TV.as(Real, 1.0, TV.∞), x -> (1 + exp(x), x, exp(x), 1.0)),
        (TV.as(Real, -TV.∞, 2.0), x -> (2 - exp(x), x, -exp(x), 1.0)),
        (TV.TVSoftPlus(), x -> (log1p(exp(x)), -log1p(exp(-x)), 1 / (1 + exp(-x)), 1 / (1 + exp(x)))),
    )
    for N in (3, 129), (transform, oracle) in cases
        y = [sin(i / 7) for i in 1:N]
        density = logdensity_model(
            transformed_gaussian(N = N); data = (; y),
            parameters = (:theta,), transforms = (theta = transform,)
        )
        @test LogDensityProblems.dimension(density) == 1
        @test nameof(typeof(density)) == (N < 128 ? :GraphLogDensity : :BatchedGraphLogDensity)
        for x in (-7.0, -0.3, 0.0, 1.2, 4.0)
            theta, logjac, derivative, jacobian_derivative = oracle(x)
            residual = y .- theta
            expected = -log(3) - log(2pi) / 2 - theta^2 / 18 -
                N * (log(2) + log(2pi) / 2) - sum(abs2, residual) / 8 + logjac
            gradient = (-theta / 9 + sum(residual) / 4) * derivative + jacobian_derivative
            q, g = [x], zeros(1)
            @test LogDensityProblems.logdensity(density, q) ≈ expected rtol = 2.0e-12 atol = 2.0e-10
            _, lp = Enzyme.autodiff(
                ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(density), Duplicated(q, g)
            )
            @test lp ≈ expected rtol = 2.0e-12 atol = 2.0e-10
            @test only(g) ≈ gradient rtol = 2.0e-11 atol = 2.0e-9
            @test q == [x]
        end
    end

    # Scalar-array parameters use one transform per element, retaining runtime
    # bounds and a compact transform loop rather than one compiled type per size.
    large_types = []
    for N in (3, 129, 513)
        y = [cos(i / 9) for i in 1:N]
        q = [sin(i / 11) for i in 1:N]
        transform = TV.as(Real, -2.0, 5.0)
        density = logdensity_model(
            transformed_vector(N = N); data = (; y),
            parameters = (:theta,), transforms = (theta = transform,)
        )
        values = [interval_reference(x, -2.0, 5.0) for x in q]
        expected = sum(-log(2pi) / 2 - (obs - v[1])^2 / 2 + v[2] for (obs, v) in zip(y, values))
        gradient = [(obs - v[1]) * v[3] + v[4] for (obs, v) in zip(y, values)]
        g = zero(q)
        _, lp = Enzyme.autodiff(
            ReverseWithPrimal, LogDensityProblems.logdensity,
            Active, Const(density), Duplicated(q, g)
        )
        @test lp ≈ expected rtol = 2.0e-12 atol = 2.0e-10
        @test g ≈ gradient rtol = 2.0e-11 atol = 2.0e-9
        N >= 129 && push!(large_types, typeof(density))
    end
    @test allequal(large_types)

    # A beta-binomial target checks a true bounded prior and discrete observed
    # factor against its analytic unconstrained density and derivative.
    for k in (0, 3, 10)
        density = logdensity_model(
            transformed_binomial(n = 10); data = (; k),
            parameters = (:theta,), transforms = (theta = TV.as(Real, 0.0, 1.0),)
        )
        for x in (-12.0, -1.0, 0.0, 3.0, 12.0)
            p = 1 / (1 + exp(-x))
            expected = log(12) + log(binomial(10, k)) + (k + 2) * x - 15log1p(exp(x))
            g = zeros(1)
            _, lp = Enzyme.autodiff(
                ReverseWithPrimal, LogDensityProblems.logdensity,
                Active, Const(density), Duplicated([x], g)
            )
            @test lp ≈ expected rtol = 2.0e-10 atol = 2.0e-9
            @test only(g) ≈ k + 2 - 15p rtol = 2.0e-10 atol = 2.0e-9
        end
    end

    @test_throws ArgumentError logdensity_model(
        transformed_gaussian(N = 1); data = (y = [0.0],),
        parameters = (:theta,), transforms = (theta = sin,)
    )
    @test_throws ArgumentError logdensity_model(
        transformed_gaussian(N = 1); data = (y = [0.0],),
        parameters = (:theta,), transforms = (theta = TV.as(Array, 1),)
    )
end
