# Exact joint densities from RxInfer models

This experimental fork adds `logdensity_model` through an optional
LogDensityProblems extension. The model uses RxInfer's usual `@model` syntax.
The adapter reads the resulting GraphPPL graph once and compiles its stochastic
factors and deterministic functions into a concrete Julia evaluation program.
It reuses the factors' `nodefunction`/`logpdf` implementations.

This backend targets MCMC log density and gradient evaluation from ordinary
RxInfer model declarations. Gradients use ordinary Enzyme differentiation of the
generated Julia program. No model-specific density or derivative is used by the
adapter.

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
Julia column-major order. Transforms may be `identity`, `exp`, or scalar
TransformVariables transformations. For example, with `using TransformVariables`,
`transforms=(theta=as(Real, 0.0, 1.0),)` maps an unconstrained coordinate into
the unit interval and includes its log Jacobian. Bounds remain runtime values.
A scalar transform on an array parameter applies independently to each element.
An array parameter may instead use `UnitSimplex(K)` as a block, as shown below.
Covariance transforms are not supported. Support is explicit and
is not inferred from priors. Deterministic outputs are
computed, not sampled. Conditioned inputs are snapshotted at preparation, so
changing data requires preparing another problem. Density evaluation has no
shared mutable workspace and does not modify the parameter vector.

The backend supports scalar continuous latent variables, univariate factors,
discrete observations such as Bernoulli and Poisson likelihoods, and scalar
deterministic functions. Native `x ~ Uninformative()` represents a flat factor:
it contributes no prior term, while the declared coordinate transform still adds
its Jacobian. Discrete latent variables are rejected rather than relaxed to reals
or silently marginalized.

For binomial counts, use the native `BinomialLogit(n, logitp)` distribution:

```julia
using RxInfer, LogDensityProblems, LogDensityProblemsAD, Enzyme

@model function binomial_regression(y, n, x)
    beta ~ Normal(mean = 0.0, var = 9.0)
    for i in eachindex(y)
        y[i] ~ BinomialLogit(n[i], beta * x[i])
    end
end

problem = logdensity_model(
    binomial_regression(n = [0, 10, 10], x = [1.0, -0.5, 1.0]);
    data = (y = [0, 3, 10],), parameters = (:beta,))
LogDensityProblems.logdensity(problem, [0.2])
gradient_problem = ADgradient(:Enzyme, problem; mode = Enzyme.Reverse)
LogDensityProblems.logdensity_and_gradient(gradient_problem, [0.2])
```

`n` is a nonnegative integer trial count, and `logitp` is the success log odds.
The log density uses stable Bernoulli-logit scores and a library binomial
coefficient. Active logits are not converted to probabilities, so logits such as
`-1000.0` and `1000.0` retain their tail scores. Zero trials require a zero
observed count; counts outside `0:n` have log density `-Inf`.

`BinomialLogit` is available with `using RxInfer`; preparing the joint density
requires the optional `LogDensityProblems` extension. This example supplies a
target and gradient for an external MCMC algorithm. It does not run a sampler
or message passing, and this distribution adds no message-passing rules.
Its observed-count support does not enable discrete latent sampling.

Marginal mixtures use native `MixtureModel` with nested univariate constructors:

```julia
using RxInfer, LogDensityProblems, TransformVariables

@model function normal_mixture(y)
    theta ~ Beta(1.0, 1.0)
    mu1 ~ Normal(mean = 0.0, var = 100.0)
    mu2 ~ Normal(mean = 0.0, var = 100.0)
    for i in eachindex(y)
        y[i] ~ MixtureModel(
            [Normal(mean = mu1, var = 1.0), Normal(mean = mu2, var = 1.0)],
            [theta, 1.0 - theta])
    end
end

problem = logdensity_model(normal_mixture(); data = (y = [-0.5, 0.2, 1.3],),
    parameters = (:theta, :mu1, :mu2),
    transforms = (theta = as(Real, 0.0, 1.0),))
LogDensityProblems.logdensity(problem, [0.0, -0.7, 1.2])
```

The component constructors contribute to the mixture density only; they add no
free variables or separate prior terms. A sampled variable cannot be used as a
component constructor. The components must share continuous or discrete value
support. Probability vectors may contain scalar graph expressions or fixed real
values. Continuous mixture outputs may be latent; discrete outputs must be
observed. This support belongs to the optional density extension and adds no
message-passing rules.

For K mixture weights, declare K scalar variables and one native simplex block:

```julia
using RxInfer, LogDensityProblems, TransformVariables

@model function simplex_weights(K)
    for k in 1:K
        theta[k] ~ Uninformative()
    end
end

problem = logdensity_model(simplex_weights(K = 3); parameters = (:theta,),
    transforms = (theta = UnitSimplex(3),))
@assert LogDensityProblems.dimension(problem) == 2
LogDensityProblems.logdensity(problem, [0.2, -0.4])
```

`UnitSimplex(K)` consumes K-1 input coordinates at that parameter's position in
`parameters`, produces K scalar graph values, and adds its log Jacobian once.
K=1 consumes no coordinates and produces `[1.0]` with zero log Jacobian.
Multiple simplex blocks can be combined with scalar transforms; for example,
`transforms=(theta=UnitSimplex(K), sigma=as(Real, 0.0, 10.0))` uses one block for
the weights and applies the scalar bound independently to each scale.
`Uninformative()` contributes no prior density or normalization constant.

The native TransformVariables 0.8.28 convention is centered stick breaking:
for input coordinate `q[i]`, the break fraction is
`logistic(q[i] - log(K - i))`. A zero input vector gives equal weights. This
matches the [Stan 2.36 simplex chart](https://mc-stan.org/docs/2_36/reference-manual/transforms.html#unit-simplex).
[Stan 2.37 and later use a different chart](https://mc-stan.org/docs/reference-manual/transforms.html#unit-simplex),
so raw unconstrained coordinates must be converted before comparisons across
those conventions.

Vector-valued factors, deterministic observations, latent topology changes, other
constraints, and generic PosteriorDB loading are outside this adapter.

For repeated scalar arithmetic and factors, preparation emits compact loops with
observation indices and values stored as runtime data. It shares repeated pure
arithmetic, fuses single-use intermediates, and reduces scores directly. Where
supported, it traces the existing native factor implementation to expose shared
work such as a Gaussian likelihood's log variance. Factors with unsupported
operations or symbolic control flow retain their original runtime call. Custom
factor functions are never symbolically probed.

Small graphs and graphs with custom deterministic functions keep the original
typed straight-line evaluator; this preserves intermediate types needed by custom
dispatch. Large custom graphs can therefore still incur substantial compilation
costs. Compact evaluation allocates per-call workspaces, allowing concurrent calls
without shared mutable state. Compilation and workspace size depend on the graph's
operation structure as well as its number of parameters.

The new binomial-logit checks are a normal TestItemRunner item. From the repository
root, run them through the package's usual test target:

```sh
make test test_args="ext:LogDensityProblemsExt:binomial_logit_tests"
make test test_args="ext:LogDensityProblemsExt:mixture_tests"
make test test_args="ext:LogDensityProblemsExt:simplex_tests"
```

The item checks the distribution and native small/batched graphs against
independent density and gradient formulas, including extreme logits, zero trials,
endpoint counts, data ownership and discrete-latent rejection.
The mixture item checks native marginal densities and ordinary Enzyme gradients,
including transformed weights and scales, small and batched graphs, component
roles, and continuous and observed discrete outputs.
The simplex item checks the block dimension and Jacobian, K=1, interleaved scalar
and simplex parameters, and native mixture gradients with bounded scales.

The example environment also supports running the focused scripts directly:

```sh
julia --project=examples/logdensity test/logdensity_tests.jl
julia --project=examples/logdensity test/logdensity_factor_tests.jl
julia --project=examples/logdensity test/logdensity_batch_tests.jl
julia --project=examples/logdensity test/logdensity_transform_tests.jl
julia --project=examples/logdensity test/logdensity_binomial_logit_tests.jl
julia --project=examples/logdensity test/logdensity_mixture_tests.jl
julia --project=examples/logdensity test/logdensity_simplex_tests.jl
julia --project=examples/logdensity examples/logdensity/benchmark.jl
```

The tests compare density and ordinary Enzyme Reverse gradients with independent
analytic formulas at many points and school counts, verify the centered versus
noncentered Jacobian relationship, and check data ownership and unsupported
inputs. Compact-kernel checks include Gaussian and logistic data, duplicate
likelihood terms, tracing rollback, and typed custom-node fallback. The timing
script reports warm density and value-plus-gradient runtime,
allocations, and preparation/first-call costs separately. It sets BLAS to one
thread. It does not impose host-wide exclusive timing; record host load when
interpreting measurements.
