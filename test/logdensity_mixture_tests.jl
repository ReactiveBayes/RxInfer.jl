using Test, RxInfer, LogDensityProblems, Enzyme
import TransformVariables as TV

@model function normal_mixture_density(y, N)
    theta ~ Beta(1.0, 1.0)
    mu1 ~ Normal(mean = 0.0, var = 100.0)
    mu2 ~ Normal(mean = 0.0, var = 100.0)
    for i in 1:N
        y[i] ~ MixtureModel(
            [Normal(mean = mu1, var = 1.0), Normal(mean = mu2, var = 1.0)],
            [theta, 1.0 - theta]
        )
    end
end

@model function normal_mixture_scales(y, N)
    theta ~ Beta(1.0, 1.0)
    mu1 ~ Normal(mean = 0.0, var = 100.0)
    mu2 ~ Normal(mean = 0.0, var = 100.0)
    sigma1 ~ Uninformative()
    sigma2 ~ Uninformative()
    for i in 1:N
        y[i] ~ MixtureModel(
            [Normal(mean = mu1, var = sigma1^2), Normal(mean = mu2, var = sigma2^2)],
            [theta, 1.0 - theta]
        )
    end
end

# Independent scalar oracle and responsibility derivatives. In particular,
# component constructors contribute no additional latent or prior density.
function normal_mixture_reference(y, theta, mu1, mu2, sigma1 = 1.0, sigma2 = 1.0)
    lp = -log(2pi * 100) - (mu1^2 + mu2^2) / 200
    g = [0.0, -mu1 / 100, -mu2 / 100, 0.0, 0.0]
    for value in y
        z1, z2 = (value - mu1) / sigma1, (value - mu2) / sigma2
        a = log(theta) - log(sigma1) - log(2pi) / 2 - z1^2 / 2
        b = log1p(-theta) - log(sigma2) - log(2pi) / 2 - z2^2 / 2
        m = max(a, b)
        density = m + log(exp(a - m) + exp(b - m))
        r1, r2 = exp(a - density), exp(b - density)
        lp += density
        g[1] += r1 / theta - r2 / (1 - theta)
        g[2] += r1 * z1 / sigma1
        g[3] += r2 * z2 / sigma2
        g[4] += r1 * (z1^2 - 1) / sigma1
        g[5] += r2 * (z2^2 - 1) / sigma2
    end
    return lp, g
end

function check_mixture_gradient(problem, q, expected, gradient)
    before = copy(q)
    @test LogDensityProblems.logdensity(problem, q) ≈ expected atol = 2.0e-9 rtol = 2.0e-12
    g = zeros(length(q))
    _, actual = Enzyme.autodiff(
        ReverseWithPrimal, LogDensityProblems.logdensity,
        Active, Const(problem), Duplicated(q, g)
    )
    @test actual ≈ expected atol = 2.0e-9 rtol = 2.0e-12
    @test g ≈ gradient atol = 2.0e-8 rtol = 2.0e-10
    @test q == before
    return g
end

@testset "Native normal mixture densities and ordinary Enzyme" begin
    for N in (1, 7, 129)
        y = [sin(i) + (isodd(i) ? -1.5 : 2.0) for i in 1:N]
        problem = logdensity_model(normal_mixture_density(; N); data = (; y), parameters = (:theta, :mu1, :mu2))
        @test LogDensityProblems.dimension(problem) == 3
        @test nameof(typeof(problem)) == (N >= 129 ? :BatchedGraphLogDensity : :GraphLogDensity)
        for theta in (0.03, 0.4, 0.97), means in ((-0.7, 1.2), (-1000.0, 1000.0), (0.2, 0.2))
            q = [theta, means...]
            expected, gradient = normal_mixture_reference(y, q...)
            check_mixture_gradient(problem, q, expected, gradient[1:3])
        end
        before = LogDensityProblems.logdensity(problem, [0.4, -0.7, 1.2])
        y[1] += 100
        @test LogDensityProblems.logdensity(problem, [0.4, -0.7, 1.2]) == before
    end
end

@testset "Mixture weights and scales in unconstrained coordinates" begin
    for N in (1, 129)
        y = [sin(i) for i in 1:N]
        problem = logdensity_model(
            normal_mixture_scales(; N); data = (; y),
            parameters = (:theta, :mu1, :mu2, :sigma1, :sigma2),
            transforms = (theta = TV.as(Real, 0.0, 1.0), sigma1 = exp, sigma2 = exp)
        )
        for q in ([-3.0, -0.7, 1.2, -0.8, 0.4], [2.0, 1.2, -0.7, 0.4, -0.8])
            theta = 1 / (1 + exp(-q[1]))
            sigma1, sigma2 = exp(q[4]), exp(q[5])
            expected, gradient = normal_mixture_reference(y, theta, q[2], q[3], sigma1, sigma2)
            expected += log(theta) + log1p(-theta) + q[4] + q[5]
            gradient[1] = gradient[1] * theta * (1 - theta) + 1 - 2theta
            gradient[4] = gradient[4] * sigma1 + 1
            gradient[5] = gradient[5] * sigma2 + 1
            g = check_mixture_gradient(problem, q, expected, gradient)
            for j in eachindex(q)
                h = zeros(length(q))
                h[j] = 1.0e-5
                finite_difference = (LogDensityProblems.logdensity(problem, q + h) - LogDensityProblems.logdensity(problem, q - h)) / 2.0e-5
                @test g[j] ≈ finite_difference atol = 2.0e-7 rtol = 2.0e-7
            end
        end
    end
end

@model function sampled_mixture_component(y)
    mu ~ Normal(mean = 0.0, var = 1.0)
    component ~ Normal(mean = mu, var = 1.0)
    y ~ MixtureModel([component, Normal(mean = 0.0, var = 1.0)], [0.5, 0.5])
end

@model function discrete_latent_mixture()
    y ~ MixtureModel([Bernoulli(0.1), Bernoulli(0.9)], [0.5, 0.5])
end

@model function observed_discrete_mixture(y)
    theta ~ Beta(1.0, 1.0)
    y ~ MixtureModel([Bernoulli(0.1), Bernoulli(0.9)], [theta, 1.0 - theta])
end

@model function latent_continuous_mixture()
    x ~ MixtureModel([Normal(mean = -1.0, var = 1.0), Normal(mean = 2.0, var = 4.0)], [0.3, 0.7])
end

@model function mixed_family_mixture(y)
    mu ~ Normal(mean = 0.0, var = 1.0)
    y ~ MixtureModel([Normal(mean = mu, var = 1.0), Cauchy(0.0, 1.0)], [0.3, 0.7])
end

@testset "Mixture component roles and discrete observations" begin
    @test_throws ArgumentError logdensity_model(sampled_mixture_component(); data = (y = 0.2,), parameters = (:mu, :component))
    @test_throws ArgumentError logdensity_model(discrete_latent_mixture(); parameters = (:y,))
    for y in (0, 1)
        problem = logdensity_model(observed_discrete_mixture(); data = (; y), parameters = (:theta,))
        p1, p2 = y == 1 ? (0.1, 0.9) : (0.9, 0.1)
        for theta in (0.03, 0.4, 0.97)
            probability = theta * p1 + (1 - theta) * p2
            check_mixture_gradient(problem, [theta], log(probability), [(p1 - p2) / probability])
        end
    end
    problem = logdensity_model(latent_continuous_mixture(); parameters = (:x,))
    for x in (-1000.0, -0.5, 0.3, 2.0, 1000.0)
        a = log(0.3) - log(2pi) / 2 - (x + 1)^2 / 2
        b = log(0.7) - log(8pi) / 2 - (x - 2)^2 / 8
        m = max(a, b)
        expected = m + log(exp(a - m) + exp(b - m))
        gradient = exp(a - expected) * (-1 - x) + exp(b - expected) * (2 - x) / 4
        check_mixture_gradient(problem, [x], expected, [gradient])
    end
    problem = logdensity_model(mixed_family_mixture(); data = (y = 0.2,), parameters = (:mu,))
    for mu in (-1.0, 0.4, 1000.0)
        normal = exp(-(0.2 - mu)^2 / 2) / sqrt(2pi)
        cauchy = 1 / (pi * (1 + 0.2^2))
        density = 0.3normal + 0.7cauchy
        expected = log(density) - log(2pi) / 2 - mu^2 / 2
        gradient = 0.3normal * (0.2 - mu) / density - mu
        check_mixture_gradient(problem, [mu], expected, [gradient])
    end
end
