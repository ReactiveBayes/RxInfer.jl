using BenchmarkTools, Enzyme, LogDensityProblemsAD, LinearAlgebra
include("eight_schools.jl")
BLAS.set_num_threads(1)

function benchmark_schools()
    y = Float64[28, 8, -3, 7, -1, 1, 18, 12]
    sigma = Float64[15, 10, 16, 11, 9, 11, 10, 18]
    q = [0.2, -0.1, 0.3, 0.0, -0.3, 0.5, 0.1, -0.2, 1.5, log(3.0)]
    println("Julia ", VERSION, "; Enzyme ", pkgversion(Enzyme), "; RxInfer ", pkgversion(RxInfer))
    println("BLAS threads: ", BLAS.get_num_threads())
    for kind in (:centered, :noncentered)
        preparation = @elapsed problem = eight_schools_problem(kind, y, sigma)
        first_density = @elapsed LogDensityProblems.logdensity(problem, q)
        gradient = ADgradient(:Enzyme, problem; mode = Enzyme.Reverse)
        first_gradient = @elapsed LogDensityProblems.logdensity_and_gradient(gradient, q)
        density = @benchmark LogDensityProblems.logdensity($problem, $q) seconds = 2
        value_gradient = @benchmark LogDensityProblems.logdensity_and_gradient($gradient, $q) seconds = 2
        println(kind, ": preparation_s=", preparation,
            " first_density_s=", first_density, " first_gradient_s=", first_gradient)
        println("density median_ns=", median(density).time, " min_ns=", minimum(density).time,
            " bytes=", density.memory, " allocations=", density.allocs)
        println("value_gradient median_ns=", median(value_gradient).time, " min_ns=", minimum(value_gradient).time,
            " bytes=", value_gradient.memory, " allocations=", value_gradient.allocs)
    end
end
benchmark_schools()
