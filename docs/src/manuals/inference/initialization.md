# [Initialization](@id initialization)

RxInfer computes a message only when all its inputs have a value. In some models the variables wait for each other, so no message can be the first, and inference cannot start. An *initial value* for one of these variables lets inference start.

This page explains how to see that a model needs an initial value, which value to give, and how it changes the result.

| Situation | What to do |
|:----------|:-----------|
| The model has no constraints and no loop | Nothing: no initialization is necessary |
| The model has constraints, such as `MeanField()` | `initialization = FromPriors()`, see [Initialization from priors](@ref initialization-from-priors) |
| Two paths connect the same variables | An initial message with `@initialization`, see [A loop in the model](@ref initialization-model-loop) |
| A mixture, or another model with interchangeable parts | Different initial values for the parts, see [Equal priors](@ref initialization-symmetry) |
| You do not know | Replace `infer` with [`check_loops`](@ref), see below |

## [The error](@id initialization-error)

In this model the mean and the precision of the data are unknown, and the prior of the mean uses the same precision:

```@example init-start
using RxInfer

@model function hierarchy(y)
    τ ~ Gamma(shape = 2.0, rate = 1.0)
    μ ~ Normal(mean = 1.0, precision = τ)
    y .~ Normal(mean = μ, precision = τ)
end

data = (y = [1.0, 2.0, 0.5],)
nothing #hide
```

`MeanField()` separates `μ` and `τ`. The posterior of `μ` then needs the posterior of `τ`, and the reverse. Without an initial value, [`infer`](@ref) throws a [`RxInfer.MissingInitializationError`](@ref):

```@example init-start
try
    infer(model = hierarchy(), data = data, constraints = MeanField(), iterations = 10)
catch err
    showerror(stdout, err)
end
```

The error names the variables, the statements that connect them, and the initial values that are sufficient. Older versions of RxInfer gave only the text `Variables [ μ, τ ] have not been updated after an update event`. This text is now in the original error, `err.cause`.

One of the initial values from the message is enough:

```@example init-start
result = infer(
    model = hierarchy(),
    data = data,
    constraints = MeanField(),
    initialization = FromPriors(),
    iterations = 10,
)
result.posteriors[:μ][end], result.posteriors[:τ][end]
```

## [Find the loops](@id initialization-find-loops)

You do not have to draw the factor graph by hand. [`check_loops`](@ref) takes the arguments of `infer`, does not run inference, and marks the variables that wait for each other:

```@example init-start
check_loops(model = hierarchy(), data = data, constraints = MeanField())
```

Use it again with an initialization, to check that it is sufficient:

```@example init-start
check_loops(
    model = hierarchy(),
    data = data,
    constraints = MeanField(),
    initialization = @initialization(q(τ) = GammaShapeRate(2.0, 1.0)),
)
```

[`check_model`](@ref) also reports a missing initialization, together with other problems, such as a prior that is not conjugate. See [Check a model before inference](@ref check).

The picture of the model alone does not show each loop. What a message waits for depends on the model, on the constraints, and on the rules of the nodes. [Where loops come from](@ref check-loops) has an example of each.

## [Initialization from priors](@id initialization-from-priors)

[`FromPriors`](@ref) sets the initial marginal of each random variable to its prior. This is a good first choice for a model with constraints.

If the parameters of a prior are random variables too, `FromPriors` uses their means. In the model above, `q(τ)` starts as `GammaShapeRate(2.0, 1.0)`, and `q(μ)` starts as `NormalMeanPrecision(1.0, 2.0)`, because the mean of `τ` is `2.0`.

`FromPriors` does not set each value:

- It sets only marginals, never messages. Thus it does not start a [loop in the model](@ref initialization-model-loop).
- It leaves out a variable if a parameter of its prior is data, or if the variable is not the output of a distribution.

An `@initialization` block inside `FromPriors` has priority. `FromPriors` then sets only the other variables:

```julia
initialization = FromPriors(@initialization begin
    q(τ) = GammaShapeRate(1.0, 1.0)
end)
```

### [Equal priors](@id initialization-symmetry)

An initial value can be sufficient to start, and still give a bad result. The two components of this mixture have the same priors, so `FromPriors` gives both the same initial value:

```@example init-mixture
using RxInfer, StableRNGs

@model function mixture(y)
    local m, p
    s ~ Beta(1.0, 1.0)
    for k in 1:2
        m[k] ~ Normal(mean = 0.0, variance = 100.0)
        p[k] ~ Gamma(shape = 1.0, rate = 1.0)
    end
    for i in eachindex(y)
        z[i] ~ Bernoulli(s)
        y[i] ~ NormalMixture(switch = z[i], m = m, p = p)
    end
end

# One half of the data is around -5, the other half is around 5
rng = StableRNG(1)
data = (y = [randn(rng, 50) .- 5; randn(rng, 50) .+ 5],)

function means_of_components(initialization)
    result = infer(
        model = mixture(),
        data = data,
        constraints = MeanField(),
        initialization = initialization,
        iterations = 20,
    )
    return mean.(result.posteriors[:m][end])
end

means_of_components(FromPriors())
```

Both components stay near the mean of all data. With different initial values for `m`, inference finds the two groups:

```@example init-mixture
means_of_components(FromPriors(@initialization begin
    q(m) = [NormalMeanVariance(-1.0, 1.0), NormalMeanVariance(1.0, 1.0)]
end))
```

## [The `@initialization` macro](@id initialization-macro)

The [`@initialization`](@ref) macro sets the initial values by hand. `q(x)` is the initial marginal of `x`, and `μ(x)` is the initial message from `x`. The syntax is similar to the `@constraints` macro:

```@example init-example
using RxInfer #hide

@model function submodel(z, x) 
    t := x + 1
    z ~ Normal(mean = t, var = 1.0)
end 

@model function mymodel(y)
    x ~ Normal(mean = 0.0, var = 1.0)
    z ~ submodel(x = x)
    y ~ Normal(mean = z, var = 1.0)
end

@initialization begin
    # Initialize the marginal for the variable x
    q(x) = vague(NormalMeanVariance)

    # Initialize the message for the variable z
    μ(z) = vague(NormalMeanVariance)

    # Specify the initialization for a submodel of type `submodel`
    for init in submodel
        q(t) = vague(NormalMeanVariance)
    end

    # Specify the initialization for a submodel of type `submodel` with a specific index
    for init in (submodel, 1)
        q(t) = vague(NormalMeanVariance)
    end
end
```

The structure of this model:

```@example init-example
visualize_model(mymodel() | (y = 1.0,))
```

Similar to the `@constraints` macro, the `@initialization` macro also supports function definitions:

```@example init-example
@initialization function my_init()
    # Initialize the marginal for the variable x
    q(x) = vague(NormalMeanVariance)

    # Initialize the message for the variable z
    μ(z) = vague(NormalMeanVariance)

    # Specify the initialization for a submodel of type `submodel`
    for init in submodel
        q(t) = vague(NormalMeanVariance)
    end

    # Specify the initialization for a submodel of type `submodel` with a specific index
    for init in (submodel, 1)
        q(t) = vague(NormalMeanVariance)
    end
end
```

Give the result to [`infer`](@ref) with the keyword argument [`initialization`](@ref user-guide-inference-execution). A name that is not in the model is an error.

### Inline initialization on submodel calls

Initialization can also be specified **inline** at the call site of a submodel using the `where` keyword. This is useful when you want to attach initialization to a specific invocation without defining a separate `@initialization` block at the outer level. For example:

```julia
@model function outer_model(a, b)
    a ~ inner_model(y = b) where {
        initialization = @initialization begin
            q(x) = vague(NormalMeanVariance)
        end
    }
end
```

Initialization objects created with the `@initialization function` form can also be passed by reference:

```julia
@initialization function my_init()
    q(x) = vague(NormalMeanVariance)
end

@model function outer_model(a, b)
    a ~ inner_model(y = b) where { initialization = my_init() }
end
```

Inline initialization applies only to the specific submodel invocation it is attached to. If external initialization also targets the same submodel (via `for init in submodel` blocks passed to [`infer`](@ref)), the external initialization takes priority and the inline value is ignored.

!!! note "Combining inline constraints and initialization"
    When specifying both `constraints` and `initialization` inline on the same submodel call, each macro expression must be wrapped in parentheses so that Julia parses the `where { ... }` block correctly:
    ```julia
    @model function outer_model(a, b, c)
        a ~ inner_model(y = b, z = c) where {
            constraints = (@constraints begin
                q(x, y, z) = q(x, y)q(z)
            end),
            initialization = (@initialization begin
                q(x) = vague(NormalMeanVariance)
            end)
        }
    end
    ```
    Without the parentheses the parser will raise a syntax error.

## [A loop in the model](@id initialization-model-loop)

This example has no constraints, and it needs an initial *message*.

John wants to know the fuel consumption of his new car. He believes that it depends linearly on the speed, so he records both on the roads near his home and uses Bayesian linear regression:

```@example init-tutorial
using Random, Plots, StableRNGs

function generate_data(a, b, v, nr_samples; rng = StableRNG(1234))
    x = float.(collect(1:nr_samples))
    y = a .* x .+ b .+ randn(rng, nr_samples) .* sqrt(v)
    return x, y
end

# Synthetic data, with a = 0.5 and b = 25
x_data, y_data = generate_data(0.5, 25.0, 1.0, 250)

scatter(x_data, y_data, title = "Dataset (City road)", legend=false)
xlabel!("Speed")
ylabel!("Fuel consumption")
```


### Univariate regression with known noise

John knows the noise of the measurements. He models the fuel consumption $y_n\in\mathbb{R}$ as a normal distribution, and the speed $x_n\in\mathbb{R}$ is known:

$$\begin{aligned}
p(y_n \mid a, b) = \mathcal{N}(y_n \mid a x_n + b , 1)
\end{aligned}$$

The prior beliefs on $a$ and $b$ come from the manual of the car:

$$\begin{aligned}
    p(a) &= \mathcal{N}(a \mid m_a, v_a) \\
    p(b) &= \mathcal{N}(b \mid m_b, v_b) 
\end{aligned}$$

Together they form the probabilistic model
$$p(y, a, b) = p(a)p(b) \prod_{n=1}^N p(y_n \mid a, b),$$
where the goal is to infer the posterior distributions $p(a \mid y)$ and $p(b\mid y)$.

The same model in RxInfer:

```@example init-tutorial
using RxInfer

@model function linear_regression(y, x)
    a  ~ Normal(mean = 0.0, variance = 1.0)
    b  ~ Normal(mean = 0.0, variance = 100.0)
    y .~ Normal(mean = a .* x .+ b, variance = 1.0)
end
```

He runs inference:

```@example init-tutorial
data = (y = y_data, x = x_data)

try
    infer(model = linear_regression(), data = data, iterations = 20)
catch err
    showerror(stdout, err)
end
```

`check_loops` shows the reason in the picture:

```@example init-tutorial
check_loops(model = linear_regression(), data = data)
```

Each observation connects `a` and `b`, so there are as many paths between them as observations. A message from `a` depends on the messages from `b`, and the reverse. The advice contains `μ(…)` and not `q(…)`, because without constraints the rules read messages.

John starts from the prior of `b`. The algorithm is now *loopy belief propagation*. It needs more than one iteration, and it does not converge for each model, so he also computes the free energy:

```@example init-tutorial
init = @initialization begin
    μ(b) = NormalMeanVariance(0.0, 100.0)
end

results = infer(
    model           = linear_regression(),
    data            = data,
    initialization  = init,
    returnvars      = (a = KeepLast(), b = KeepLast()),
    iterations      = 20,
    free_energy     = true
)

# without the first iteration, which depends on the initial message
plot(2:20, results.free_energy[2:end], title="Free energy", xlabel="Iteration", ylabel="Free energy [nats]", legend=false)
```

```@example init-tutorial
as = rand(results.posteriors[:a], 100)
bs = rand(results.posteriors[:b], 100)
p = scatter(x_data, y_data, title = "Linear regression", legend=false)
xlabel!("Speed")
ylabel!("Fuel consumption")
for (a, b) in zip(as, bs)
    global p = plot!(p, x_data, a .* x_data .+ b, alpha = 0.05, color = :red)
end
plot(p, size = (900, 400))
```

### A model without the loop

The result of loopy belief propagation is an approximation. Sometimes the same model can be written without the loop. Here, one vector `w = [a, b]` replaces the two variables, so there is one path from the coefficients to each observation:

```@example init-tutorial
@model function joint_linear_regression(y, x)
    w ~ MvNormal(mean = zeros(2), covariance = [1.0 0.0; 0.0 100.0])
    for i in eachindex(y)
        y[i] ~ Normal(mean = dot(w, x[i]), variance = 1.0)
    end
end

joint_data = (y = y_data, x = [[x, 1.0] for x in x_data])

check_loops(model = joint_linear_regression(), data = joint_data)
```

This model needs no initialization and no iterations, and its posterior is exact:

```@example init-tutorial
using LinearAlgebra

exact = infer(model = joint_linear_regression(), data = joint_data)
w = exact.posteriors[:w]

(
    exact = (means = mean(w), variances = diag(cov(w))),
    loopy = (
        means = [mean(results.posteriors[:a]), mean(results.posteriors[:b])],
        variances = [var(results.posteriors[:a]), var(results.posteriors[:b])],
    ),
)
```

The means are close, and they get closer with more iterations. The variances are not: loopy belief propagation gives variances that are 4 times too small, also after convergence.

## Which value to choose

1. **Set as few values as possible.** One value for each loop is sufficient. `check_loops` lists which variables can start a loop.
2. **Prefer marginals to messages** if both are possible.
3. **Start from the prior** if you know nothing better. A very wide initial value can make the first iterations unstable or slow.
4. **Run enough iterations.** The initial value affects the first iterations. Use `free_energy = true` to see when the result does not change anymore.
5. **Try a different initial value** if the result is not plausible. Variational inference can stop at a local optimum, as in the mixture above.

## Reference

```@docs
@initialization
FromPriors
RxInfer.InitializationStrategy
RxInfer.initial_marginal
RxInfer.initialization_specification
```

A package can define its own strategy as a subtype of `RxInfer.InitializationStrategy` with a method of `RxInfer.initial_marginal`.

### Implementation details

```@docs
RxInfer.InitializationPlugin
RxInfer.convert_init_variables
RxInfer.convert_init_object
RxInfer.convert_init_fform
```
