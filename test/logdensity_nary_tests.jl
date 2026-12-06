using Test, RxInfer, LogDensityProblems, Enzyme

@model function deterministic_chained_product(y, x1, x2, N)
    beta ~ Normal(mean = 0.0, var = 4.0)
    for i in 1:N
        eta[i] := beta * x1[i] * x2[i] + x1[i] + x2[i]
        y[i] ~ Normal(mean = eta[i], var = 1.0)
    end
end

@testset "Chained deterministic operators and ordinary Enzyme" begin
    for N in (1, 7, 129)
        x1 = [sin(i) for i in 1:N]
        x2 = [cos(i) for i in 1:N]
        y = [sin(i / 3) for i in 1:N]
        problem = logdensity_model(deterministic_chained_product(; x1, x2, N); data = (; y), parameters = (:beta,))
        @test nameof(typeof(problem)) == (N >= 129 ? :BatchedGraphLogDensity : :GraphLogDensity)
        for beta in (-3.0, 0.0, 1.7)
            residual = y .- (beta .* x1 .* x2 .+ x1 .+ x2)
            expected = -log(8pi) / 2 - beta^2 / 8 - N * log(2pi) / 2 - sum(abs2, residual) / 2
            gradient = -beta / 4 + sum(residual .* x1 .* x2)
            q, g = [beta], zeros(1)
            @test LogDensityProblems.logdensity(problem, q) ≈ expected
            _, actual = Enzyme.autodiff(ReverseWithPrimal, LogDensityProblems.logdensity, Active, Const(problem), Duplicated(q, g))
            @test actual ≈ expected
            @test only(g) ≈ gradient atol = 2.0e-12
            @test q == [beta]
        end
    end
end
