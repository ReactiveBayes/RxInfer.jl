# [Unknown variables that need a factorization](@id missing-factorization)

Conjugate priors are not always sufficient. If a statement has two unknown variables, their joint posterior can have no closed form, even if each prior is conjugate. In this case [`infer`](@ref) throws a `MissingFactorizationError`.

## An example

With a known mean, inference of the precision works without constraints:

```@example missing-factorization
using RxInfer

@model function known_mean(y)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = 0.0, precision = τ)
    end
end

result = infer(model = known_mean(), data = (y = [1.0, 2.0, 0.5],))
result.posteriors[:τ]
```

With an unknown mean, the same statement fails:

```@example missing-factorization
@model function unknown_mean(y)
    μ ~ Normal(mean = 0.0, variance = 100.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = μ, precision = τ)
    end
end

try
    infer(model = unknown_mean(), data = (y = [1.0, 2.0, 0.5],))
catch err
    showerror(stdout, err)
end
```

The reason is the number of unknown variables. RxInfer separates data and constants from the other variables of a statement automatically. In the first model `τ` is then alone. In the second model `μ` and `τ` are unknown together, as the picture shows:

```@example missing-factorization
visualize_model(unknown_mean() | (y = [1.0, 2.0, 0.5],))
```

## Solutions

**Assume that all variables are independent in the posterior.** This is the mean-field assumption, [`MeanField()`](@ref user-guide-constraints-specification). The computation is then iterative and needs values to start from. [`FromPriors`](@ref) takes them from the priors:

```@example missing-factorization
result = infer(
    model = unknown_mean(),
    data = (y = [1.0, 2.0, 0.5],),
    constraints = MeanField(),
    initialization = FromPriors(),
    iterations = 10,
)
result.posteriors[:μ][end], result.posteriors[:τ][end]
```

**Separate only what is necessary.** In a time series, `MeanField()` also separates the states from each other. A smaller constraint keeps their dependence:

```@example missing-factorization
@model function random_walk(y)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)
    y[1] ~ Normal(mean = x[1], variance = 1.0)
    for t in 2:length(y)
        x[t] ~ Normal(mean = x[t - 1], precision = τ)
        y[t] ~ Normal(mean = x[t], variance = 1.0)
    end
end

result = infer(
    model = random_walk(),
    data = (y = [1.0, 2.0, 0.5, 0.7],),
    constraints = @constraints(begin
        q(x, τ) = q(x)q(τ)
    end),
    initialization = FromPriors(),
    iterations = 10,
)
result.posteriors[:τ][end]
```

Both solutions are approximations: the posterior does not contain the dependence between the variables that the constraint separates. See [Constraints Specification](@ref user-guide-constraints-specification).

## Constraints without an initialization

If the model has constraints but no initialization, inference cannot start. Add `initialization = FromPriors()`, or set the values with the [`@initialization`](@ref initialization) macro.

The error `MissingInitializationError` names the variables, and [`check_loops`](@ref) shows them in the picture of the model. See [Loops](@ref check-loops).

## A checklist for a model that does not run

[`check_model`](@ref) does these steps for a model and its data: replace `infer` with `check_model`.

1. Is each prior conjugate to the statements that use it? See [A prior that does not fit its likelihood](@ref non-conjugate-prior).
2. Does a statement have two or more unknown variables? Add `constraints = MeanField()` or a smaller constraint.
3. Does the model have constraints? Add `initialization = FromPriors()`.
4. Does the graph have a loop that the constraints do not break? `FromPriors()` sets no messages, so set an initial message, see [Loops](@ref check-loops).

```@docs
RxInfer.MissingFactorizationError
RxInfer.joint_clusters
RxInfer.JointCluster
```
