# [Check a model before inference](@id check)

[`check_model`](@ref) looks for known problems of a model, and [`check_loops`](@ref) shows which variables wait for each other. Both take the arguments of [`infer`](@ref), and do not run inference.

## An example

The mean and the precision of these measurements are unknown:

```@example check
using RxInfer

@model function measurements(y)
    μ ~ Normal(mean = 0.0, variance = 100.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = μ, precision = τ)
    end
end

data = (y = [1.0, 2.0, 0.5, 0.7],)

check_model(model = measurements(), data = data)
```

The picture marks the statement with the problem. Point at the badge `!` to read it. In the terminal, only the text is shown.

With the factorization from the advice, the next problem shows:

```@example check
check_model(model = measurements(), data = data, constraints = MeanField())
```

With an initialization, no problem is left, and inference works:

```@example check
check_model(model = measurements(), data = data, constraints = MeanField(), initialization = FromPriors())
```

```@example check
result = infer(
    model = measurements(),
    data = data,
    constraints = MeanField(),
    initialization = FromPriors(),
    iterations = 10,
)
result.posteriors[:μ][end]
```

`check_model` finds three problems, in the order in which they stop inference:

| Problem | `kind` | Read more |
|:--------|:-------|:----------|
| A prior is not conjugate to the statement that uses it | `:conjugacy` | [A prior that does not fit its likelihood](@ref non-conjugate-prior) |
| Unknown variables of a statement stay joint | `:factorization` | [Unknown variables that need a factorization](@ref missing-factorization) |
| Variables wait for each other | `:initialization` | [Loops](@ref check-loops) |

An empty result does not guarantee that inference works: `check_model` does not test that a rule exists for each message.

`check_model` uses the arguments that change the model or the rules, such as `constraints`, `initialization`, `fallback`, `options` and `autoupdates`. For example, with `fallback = NaturalGradientPropagation()` a prior that is not conjugate is not a problem, except for a `Gamma` or `Wishart` prior on a variance or covariance.

The result is also data, for example for an automatic test of an exercise:

```@example check
result = check_model(model = measurements(), data = data)
isempty(result), [issue.kind for issue in result]
```

## [Loops](@id check-loops)

A rule computes a message only when all its inputs have a value. If the messages of some variables need each other, none of them can be the first, and inference cannot start. An initial value for one of them starts the loop.

Here `τ` is the precision of the steps of a random walk:

```@example check
@model function random_walk(y)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)
    y[1] ~ Normal(mean = x[1], variance = 1.0)
    for t in 2:length(y)
        x[t] ~ Normal(mean = x[t - 1], precision = τ)
        y[t] ~ Normal(mean = x[t], variance = 1.0)
    end
end

separate = @constraints begin
    q(x, τ) = q(x)q(τ)
end

check_loops(model = random_walk(), data = data, constraints = separate)
```

The result gives each initial value that is sufficient alone. Here `q(τ)` is sufficient, but `q(x)` is not: the rule for `τ` needs the joint posterior of `x[t - 1]` and `x[t]`, and an initial value for each `x[t]` does not give it.

```@example check
starting_from_τ = @initialization(q(τ) = GammaShapeRate(1.0, 1.0))

check_loops(
    model = random_walk(),
    data = data,
    constraints = separate,
    initialization = starting_from_τ,
)
```

### Where loops come from

A loop does not always show in the picture of the model. Three things decide what a message waits for:

- **The structure of the model.** Two paths between the same variables make a loop.
- **The constraints.** With `q(x, τ) = q(x)q(τ)`, the messages to `τ` need the posterior of `x`, and the messages to `x` need the posterior of `τ`.
- **The rules of the nodes.** Some nodes and algorithms define their own inputs. For example, a rule for a nonlinear function can need the message that arrives on the same edge.

`check_loops` asks the inference engine for the inputs of each message, so it includes all three.

A loop in the structure of the model needs an initial message in place of a posterior:

```@example check
@model function two_paths(y)
    a ~ Normal(mean = 0.0, variance = 1.0)
    b ~ Normal(mean = a, variance = 1.0)
    c ~ Normal(mean = a, variance = 1.0)
    d ~ Normal(mean = b + c, variance = 1.0)
    y ~ Normal(mean = d, variance = 1.0)
end

check_loops(model = two_paths(), data = (y = 1.0,))
```

[`FromPriors`](@ref) sets posteriors only, so it does not start this loop. With messages in a loop the result is an approximation, and more iterations are necessary.

Some loops need both. If the mean of a statement is a sum, such as `Normal(mean = a + b, precision = τ)`, and the constraints are `MeanField()`, the advice is `FromPriors(@initialization(μ(a) = …))`: the posteriors start from the priors, and `a` also gets an initial message.

## After an error

If inference fails because of a loop without an initialization, the `MissingInitializationError` has the same information:

```@example check
try
    infer(model = random_walk(), data = data, constraints = separate)
catch err
    showerror(stdout, err)
end
```

The functions also take a model, for example from a result with `infer(...; catch_exception = true)`:

```@example check
result = infer(model = random_walk(), data = data, constraints = separate, catch_exception = true, disable_inference_error_hint = true)
check_model(result.model)
```

## Reference

```@docs
check_model
check_loops
RxInfer.ModelCheck
RxInfer.ModelIssue
RxInfer.ModelLoops
RxInfer.ModelLoop
RxInfer.MissingInitializationError
```
