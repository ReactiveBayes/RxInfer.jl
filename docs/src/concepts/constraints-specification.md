# [Constraints Specification](@id concepts-constraints-specification)

[Variational inference](@ref concepts-variational-inference) solves an optimisation problem over a *variational family* ``\mathcal{Q}``. **Constraints specifications** are how you tell `RxInfer` which family to use. They are the main knob by which you trade **accuracy** for **tractability** — and the same knob that unlocks inference in models that would otherwise be intractable.

This page covers the intuition. For the full `@constraints` syntax, macros and options, see the [Constraints Specification manual](@ref user-guide-constraints-specification).

## [Why we need constraints](@id concepts-constraints-specification-why)

Formally, `RxInfer` looks for

```math
q^\ast \;=\; \arg\min_{q(x) \in \mathcal{Q}}\; F[q](\hat{y})\,,
```

where ``F`` is the [Bethe Free Energy](@ref lib-bethe-free-energy). Without any constraints, ``\mathcal{Q}`` is the set of all distributions, and — on a tree-structured [factor graph](@ref concepts-factor-graphs) — the optimum is the exact posterior. Once the graph is loopy, the likelihood is non-conjugate, or the joint posterior simply doesn't admit a closed form, you have two choices:

1. **Accept intractability** and run expensive sampling (e.g. HMC).
2. **Narrow the family** ``\mathcal{Q}`` so that the optimum has a closed form, and optimise inside that narrower family with [message passing](@ref concepts-message-passing).

RxInfer is built around option 2. Constraints specifications are how you narrow ``\mathcal{Q}``.

## [Two flavours of constraints](@id concepts-constraints-specification-flavours)

There are two kinds of assumptions you can impose on ``q``, and `RxInfer` supports both.

### [Factorisation constraints](@id concepts-constraints-specification-factorisation)

Factorisation constraints say *which groups of variables are allowed to carry dependencies in the approximation*. The extremes:

- **Mean-field** — every latent variable is independent:
  ```math
  q(\mu, \tau, x) = q(\mu)\, q(\tau)\, q(x)\,.
  ```
  Cheapest, fastest, but ignores all posterior correlations.
- **Structured** — keep the dependencies inside a group of variables, for example between the states ``x`` of a time series, and separate the group from the others:
  ```math
  q(\mu, \tau, x) = q(\mu)\, q(\tau)\, q(x)\,, \quad x = (x_1, \dots, x_T)\,.
  ```
  More accurate than separating the states from each other, and more expensive. A group must have message passing rules: a joint ``q(\mu, \tau)`` of the mean and the precision of a `Normal` has none, see [Unknown variables that need a factorization](@ref missing-factorization).
- **No factorisation** — pure belief propagation; exact on trees.

In RxInfer these read almost literally like the math:

```@example concepts-constraints
using RxInfer

@constraints begin
    q(μ, τ) = q(μ)q(τ)           # mean-field between μ and τ
end
```

### [Functional form constraints](@id concepts-constraints-specification-form)

Functional form constraints pin down *which distribution family* a marginal is allowed to live in — for example forcing ``q(x)`` to be a `PointMass` (MAP-style estimation), a `Gaussian` (moment matching), or a collection of samples. These are covered in detail in [Built-in Functional Forms](@ref lib-forms).

Here the same coin has a full posterior, and then only its most likely value:

```@example concepts-constraints
@model function coin(y)
    θ ~ Beta(1.0, 1.0)
    y .~ Bernoulli(θ)
end

flips = (y = [1.0, 0.0, 1.0, 1.0],)

point = @constraints begin
    q(θ) :: PointMassFormConstraint()   # collapse q(θ) to a point estimate
end

infer(model = coin(), data = flips).posteriors[:θ], infer(model = coin(), data = flips, constraints = point).posteriors[:θ]
```

The picture of the model shows the form constraint as a tag next to the variable:

```@example concepts-constraints
visualize_model(coin() | flips; constraints = point)
```

Together, factorisation and functional-form constraints let you shape the variational family precisely — from fully Bayesian to point-estimate and everything in between — in a single declarative block.

## [A worked intuition](@id concepts-constraints-specification-example)

A random walk `x` is observed with noise. The precision `τ` of its steps is unknown:

```@example concepts-constraints
using StableRNGs, Plots

@model function random_walk(y)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)
    y[1] ~ Normal(mean = x[1], variance = 1.0)
    for t in 2:length(y)
        x[t] ~ Normal(mean = x[t - 1], precision = τ)
        y[t] ~ Normal(mean = x[t], variance = 1.0)
    end
end

rng = StableRNG(1)
states = cumsum(0.3 .* randn(rng, 100))
observations = states .+ randn(rng, 100)

visualize_model(random_walk() | (y = observations,))
```

The joint posterior of `x` and `τ` has no closed form, so inference without constraints is not possible: [`infer`](@ref) throws an error that says so. There are two natural families:

- **Mean-field** separates everything, also each state from the state before it.
- **Structured** separates only `x` from `τ`, and keeps the states together.

[`visualize_model`](@ref) also draws the constraints. A colored area holds the variables that stay joint, see [How to read the picture](@ref concepts-variational-inference-pictures):

```@example concepts-constraints
structured = @constraints begin
    q(x, τ) = q(x)q(τ)
end

visualize_model(random_walk() | (y = observations,); constraints = structured)
```

Now run inference with both families:

```@example concepts-constraints
estimate(constraints) = infer(
    model = random_walk(),
    data = (y = observations,),
    constraints = constraints,
    initialization = FromPriors(),
    iterations = 50,
    free_energy = true,
)

mean_field_result = estimate(MeanField())
structured_result = estimate(structured)

figure = plot(states, label = "true states", color = :black, legend = :topleft, xlabel = "t")
for (result, label) in ((mean_field_result, "mean-field"), (structured_result, "structured"))
    x = result.posteriors[:x][end]
    plot!(figure, mean.(x), ribbon = std.(x), fillalpha = 0.2, label = label)
end
figure
```

Both are fast, because each update has a closed form. The structured family is the better approximation here, and its lower free energy shows it:

```@example concepts-constraints
(mean_field = last(mean_field_result.free_energy), structured = last(structured_result.free_energy))
```

More examples: [Constraints Specification](@ref user-guide-constraints-specification-background) for the mean and the precision of independent data, and [Unknown variables that need a factorization](@ref missing-factorization) for the error without constraints.

## [Guidelines for choosing constraints](@id concepts-constraints-specification-guidelines)

A few rules of thumb when deciding how aggressively to factorise:

- **Start lenient, tighten as needed.** No factorisation on trees; minimal mean-field assumptions on loopy or non-conjugate portions only.
- **Factorise across variable *groups*, not within them.** If two variables are naturally coupled (location–location, scale–scale in the same layer) keep them together.
- **Watch the Bethe Free Energy.** It is your convergence and sanity diagnostic — a BFE that fails to decrease, or that oscillates, often signals over- or under-constrained ``\mathcal{Q}``.
- **Constraints imply initialization.** A factorised `q` makes inference *iterative*, so it needs a first guess, for example `initialization = FromPriors()`. [`check_model`](@ref) tells if one is missing. See [Initialization](@ref initialization) and the examples in the [manual](@ref user-guide-constraints-specification).

## [For deeper understanding](@id concepts-constraints-specification-deeper)

- **[Constraints Specification manual](@ref user-guide-constraints-specification)** — the full `@constraints` macro reference.
- **[Functional Form Constraints](@ref lib-forms)** — `PointMass`, `SampleList`, `FixedMarginal`, custom forms.
- **[Bethe Free Energy](@ref lib-bethe-free-energy)** — the objective constraints reshape.
- **[Variational Message Passing and Local Constraint Manipulation in Factor Graphs](https://doi.org/10.3390/e23070807)** — the theoretical grounding for local constraint manipulation in RxInfer.
