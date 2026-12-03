# Exact joint densities from RxInfer models

This experimental fork adds `logdensity_model` through an optional
LogDensityProblems extension. The model uses RxInfer's usual `@model` syntax.
The adapter reads the resulting GraphPPL graph once and compiles its stochastic
factors and deterministic functions into a concrete Julia evaluation program.
It reuses the factors' `nodefunction`/`logpdf` implementations.

This is a new exact-density backend for RxInfer models. Timings describe that
backend, not RxInfer message passing, approximate posterior marginals, or free
energy. No eight-schools-specific density or derivative is used by the adapter.

From the root of this fork, prepare the example environment:

```sh
julia --project=examples/logdensity -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
```

```julia
using RxInfer, LogDensityProblems, LogDensityProblemsAD, Enzyme
include("examples/logdensity/eight_schools.jl")

y = [28., 8., -3., 7., -1., 1., 18., 12.]
sigma = [15., 10., 16., 11., 9., 11., 10., 18.]
problem = eight_schools_problem(:noncentered, y, sigma)
q = zeros(LogDensityProblems.dimension(problem))
LogDensityProblems.logdensity(problem, q)
gradient_problem = ADgradient(:Enzyme, problem; mode=Enzyme.Reverse)
LogDensityProblems.logdensity_and_gradient(gradient_problem, q)
```

Both `:centered` and `:noncentered` implement the corresponding
[PosteriorDB models](https://github.com/stan-dev/posteriordb/tree/91027f9cdd13b7e76283fec3f2898f59d4b83ec4/posterior_database/models/stan).
Their vector order matches Stan: the `J` school effects (`theta` or
`theta_trans`), `mu`, then `log(tau)`. The exponential transform contributes
`log(tau)` to the target. The Cauchy prior uses the same full-Cauchy factor as
the Stan program restricted to positive tau; it does not add a half-Cauchy
normalizing constant. The number of schools, observations, and standard errors
are inputs rather than hard-coded values.

For another scalar model, specify its free variables and transformations:

```julia
problem = logdensity_model(eight_schools_centered(J=length(y), sigma=sigma);
    data=(y=y,), parameters=(:theta, :mu, :tau), transforms=(tau=exp,))
```

All free variables must appear once in `parameters`. Array variables flatten in
Julia column-major order. Only `identity` and `exp` transforms are implemented;
support is explicit and is not inferred from priors. Deterministic outputs are
computed, not sampled. Conditioned inputs are snapshotted at preparation, so
changing data requires preparing another problem. Density evaluation has no
shared mutable workspace and does not modify the parameter vector.

The backend supports scalar continuous latent variables, univariate factors,
discrete observations such as Bernoulli and Poisson likelihoods, and scalar
deterministic functions. Native `x ~ Uninformative()` represents a flat factor:
it contributes no prior term, while the declared coordinate transform still adds
its Jacobian. Discrete latent variables are rejected rather than relaxed to reals
or silently marginalized.

Vector-valued factors, deterministic observations, latent topology changes, other
constraints, and generic PosteriorDB loading are outside this adapter.
Graph topology is specialized at preparation, so larger graphs can
increase compilation costs; this is a small-model pilot, not a coverage claim.

Run the focused checks and timing script:

```sh
julia --project=examples/logdensity test/logdensity_tests.jl
julia --project=examples/logdensity test/logdensity_factor_tests.jl
julia --project=examples/logdensity examples/logdensity/benchmark.jl
```

The tests compare density and ordinary Enzyme Reverse gradients with independent
analytic formulas at many points and school counts, verify the centered versus
noncentered Jacobian relationship, and check data ownership and unsupported
inputs. The timing script reports warm density and value-plus-gradient runtime,
allocations, and preparation/first-call costs separately. It sets BLAS to one
thread. It does not impose host-wide exclusive timing; record host load when
interpreting measurements.
