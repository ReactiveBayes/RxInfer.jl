using Test, RxInfer, LogDensityProblems, Enzyme
import TransformVariables as TV

# Independent high-precision formula for the centered stick-breaking chart.
# This is the Stan 2.36 convention; Stan >= 2.37 uses a different chart.
function simplex_reference(q)
    K = length(q) + 1
    return setprecision(256) do
        e = exp.(BigFloat.(q))
        denominators = [K - j + e[j] for j in eachindex(q)]
        theta = [
            e[j] * prod(BigFloat(K - i) for i in 1:(j - 1); init = big"1") /
                prod(denominators[1:j]) for j in eachindex(q)
        ]
        push!(
            theta, prod(BigFloat(K - i) for i in eachindex(q); init = big"1") /
                prod(denominators; init = big"1")
        )
        z = e ./ denominators
        return Float64.(theta), Float64(sum(log, theta)), Float64.(z)
    end
end

function simplex_pullback(theta, z, gradient)
    K = length(theta)
    return [
        theta[j] * (1 - z[j]) * gradient[j] -
            z[j] * sum(theta[i] * gradient[i] for i in (j + 1):K) +
            1 - (K - j + 1) * z[j] for j in eachindex(z)
    ]
end

function check_simplex_gradient(problem, q, expected, gradient)
    before = copy(q)
    @test LogDensityProblems.logdensity(problem, q) ≈ expected atol = 2.0e-9 rtol = 2.0e-12
    g = zeros(length(q))
    _, value = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(q, g))
    @test value ≈ expected atol = 2.0e-9 rtol = 2.0e-12
    @test g ≈ gradient atol = 3.0e-8 rtol = 3.0e-10
    @test q == before
    return g
end

@model function flat_simplex_coordinates(K)
    for k in 1:K
        theta[k] ~ Uninformative()
    end
end

@testset "Native UnitSimplex block dimensions and Jacobians" begin
    for K in (1, 2, 3, 5, 17)
        problem = logdensity_model(flat_simplex_coordinates(; K); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(K),))
        @test LogDensityProblems.dimension(problem) == K - 1
        @test LogDensityProblems.capabilities(typeof(problem)) == LogDensityProblems.LogDensityOrder{0}()
        for scale in (-6.0, 0.0, 4.0)
            q = [scale * sin(i) for i in 1:(K - 1)]
            theta, logjac, z = simplex_reference(q)
            check_simplex_gradient(problem, q, logjac, simplex_pullback(theta, z, zeros(K)))
        end
        @test_throws DimensionMismatch LogDensityProblems.logdensity(problem, zeros(K))
    end
end

@model function interleaved_simplex_coordinates(K, L)
    scale ~ Uninformative()
    for k in 1:K
        theta[k] ~ Uninformative()
    end
    offset ~ Normal(mean = 0.0, var = 4.0)
    for k in 1:L
        phi[k] ~ Uninformative()
    end
end

@testset "Multiple blocks with scalar coordinates and validation" begin
    for (K, L) in ((1, 1), (1, 3), (3, 1), (3, 5))
        problem = logdensity_model(
            interleaved_simplex_coordinates(; K, L); parameters = (:scale, :theta, :offset, :phi),
            transforms = (scale = exp, theta = TV.UnitSimplex(K), phi = TV.UnitSimplex(L))
        )
        qtheta, qphi = [sin(i) for i in 1:(K - 1)], [cos(i) for i in 1:(L - 1)]
        theta, jtheta, ztheta = simplex_reference(qtheta)
        phi, jphi, zphi = simplex_reference(qphi)
        q = [-0.4; qtheta; 1.2; qphi]
        expected = -0.4 + jtheta - log(8pi) / 2 - 1.2^2 / 8 + jphi
        gradient = [1.0; simplex_pullback(theta, ztheta, zeros(K)); -1.2 / 4; simplex_pullback(phi, zphi, zeros(L))]
        @test LogDensityProblems.dimension(problem) == K + L
        check_simplex_gradient(problem, q, expected, gradient)
    end
    @test_throws DimensionMismatch logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(4),))
    @test_throws ArgumentError logdensity_model(interleaved_simplex_coordinates(K = 3, L = 3); parameters = (:scale, :theta, :offset, :phi), transforms = (scale = TV.UnitSimplex(2),))
    @test_throws ArgumentError logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta,), transforms = (missing = TV.UnitSimplex(3),))
    @test_throws ArgumentError logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta, :theta), transforms = (theta = TV.UnitSimplex(3),))
    problem = logdensity_model(flat_simplex_coordinates(K = 3); parameters = (:theta,), transforms = (theta = TV.UnitSimplex(3),))
    @test LogDensityProblems.logdensity(problem, [NaN, 0.0]) == -Inf
    @test LogDensityProblems.logdensity(problem, [Inf, 0.0]) == -Inf
end

@model function simplex_normal_mixture(y, K, N)
    local mu, sigma, theta
    for k in 1:K
        mu[k] ~ Normal(mean = 0.0, var = 100.0)
        sigma[k] ~ Uninformative()
        theta[k] ~ Uninformative()
    end
    for i in 1:N
        y[i] ~ MixtureModel([Normal(mean = mu[k], var = sigma[k]^2) for k in 1:K], theta)
    end
end

function simplex_mixture_reference(q, y, K)
    mu = q[1:K]
    s = 1 ./ (1 .+ exp.(-q[(K + 1):(2K)]))
    sigma = 10 .* s
    theta, logjac, z = simplex_reference(q[(2K + 1):end])
    value = -K * log(200pi) / 2 - sum(abs2, mu) / 200 + logjac + sum(log.(10 .* s .* (1 .- s)))
    gmu, gsigma, gtheta = -mu ./ 100, zeros(K), zeros(K)
    for observation in y
        terms = log.(theta) .- log.(sigma) .- log(2pi) / 2 .- ((observation .- mu) ./ sigma) .^ 2 / 2
        m = maximum(terms)
        score = m + log(sum(exp.(terms .- m)))
        responsibility = exp.(terms .- score)
        value += score
        gmu .+= responsibility .* (observation .- mu) ./ sigma .^ 2
        gsigma .+= responsibility .* (((observation .- mu) ./ sigma) .^ 2 .- 1) ./ sigma
        gtheta .+= responsibility ./ theta
    end
    return value, [gmu; gsigma .* (10 .* s .* (1 .- s)) .+ 1 .- 2 .* s; simplex_pullback(theta, z, gtheta)]
end

@testset "Simplex mixture weights with bounded scalar scales" begin
    for K in (1, 3, 5), N in (0, 1, 7, 129)
        y = [sin(i) for i in 1:N]
        problem = logdensity_model(
            simplex_normal_mixture(; K, N); data = (; y), parameters = (:mu, :sigma, :theta),
            transforms = (theta = TV.UnitSimplex(K), sigma = TV.as(Real, 0.0, 10.0))
        )
        @test LogDensityProblems.dimension(problem) == 3K - 1
        for shift in (-0.7, 0.3)
            q = [[shift + sin(i) for i in 1:K]; [shift + cos(i) for i in 1:K]; [shift * i for i in 1:(K - 1)]]
            expected, gradient = simplex_mixture_reference(q, y, K)
            g = check_simplex_gradient(problem, q, expected, gradient)
            if N == 1
                for j in eachindex(q)
                    h = zeros(length(q))
                    h[j] = 1.0e-5
                    difference = (LogDensityProblems.logdensity(problem, q + h) - LogDensityProblems.logdensity(problem, q - h)) / 2.0e-5
                    @test g[j] ≈ difference atol = 3.0e-7 rtol = 3.0e-7
                end
            end
        end
        if N > 0
            q = zeros(3K - 1)
            before = LogDensityProblems.logdensity(problem, q)
            y[1] += 100
            @test LogDensityProblems.logdensity(problem, q) == before
        end
    end
end
