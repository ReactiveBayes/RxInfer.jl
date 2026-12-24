# [A prior that does not fit its likelihood](@id non-conjugate-prior)

RxInfer computes a posterior in closed form if the prior is [conjugate](https://en.wikipedia.org/wiki/Conjugate_prior) to the statement that uses the variable. If inference fails and the model has a prior that is not conjugate, [`infer`](@ref) throws a `NonConjugatePriorError`. The error names the two statements and gives a prior that works.

## An example

A `Normal` prior for the probability of a coin is not conjugate to `Bernoulli`:

```@example non-conjugate-prior
using RxInfer

@model function coin(y)
    p ~ Normal(mean = 0.5, variance = 0.1)
    for i in eachindex(y)
        y[i] ~ Bernoulli(p)
    end
end

try
    infer(model = coin(), data = (y = [1.0, 0.0, 1.0],))
catch err
    showerror(stdout, err)
end
```

With the prior from the message, inference works:

```@example non-conjugate-prior
@model function coin(y)
    p ~ Beta(1.0, 1.0)
    for i in eachindex(y)
        y[i] ~ Bernoulli(p)
    end
end

result = infer(model = coin(), data = (y = [1.0, 0.0, 1.0],))
result.posteriors[:p]
```

```@example non-conjugate-prior
result.model.structure
```

## [Variance or precision](@id non-conjugate-prior-variance)

A common mistake is a `Gamma` prior for a variance, or a `Wishart` prior for a covariance matrix. These are the conjugate priors of the *precision*, which is the inverse:

| Parameter | Conjugate prior |
|:----------|:----------------|
| `Normal(mean = …, precision = τ)` | `τ ~ Gamma(shape = 1.0, rate = 1.0)` |
| `Normal(mean = …, variance = v)` | `v ~ InverseGamma(2.0, 1.0)` |
| `MvNormal(mean = …, precision = Λ)` | `Λ ~ Wishart(d + 1, diageye(d))` |
| `MvNormal(mean = …, covariance = Σ)` | `Σ ~ InverseWishart(d + 2, diageye(d))` |

There are two solutions: change the prior, or keep the prior and change the parameter. The error gives both:

```@example non-conjugate-prior
@model function noise(y)
    v ~ Gamma(shape = 1.0, rate = 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = 0.0, variance = v)
    end
end

try
    infer(model = noise(), data = (y = [1.0, 2.0, 0.5],))
catch err
    showerror(stdout, err)
end
```

The two solutions are different models: a `Gamma` prior for the precision is not the same assumption as a `Gamma` prior for the variance.

## Conjugate priors in RxInfer

RxInfer uses this table for the error. The pairs come from the [table on Wikipedia](https://en.wikipedia.org/wiki/Conjugate_prior#Table_of_conjugate_distributions), without the pairs for which RxInfer has no rules.

```@example non-conjugate-prior
import Markdown #hide
clean(T) = replace(RxInfer.prior_name(T), "Fast" => "") #hide
rows = [string("| `", clean(e.likelihood), "` | ", e.role, " (`", e.interface, "`) | ", join(unique("`" .* clean.(e.priors) .* "`"), ", "), " | `", e.example, "` |") for e in RxInfer.CONJUGATE_PRIORS if !isempty(e.priors)] #hide
Markdown.parse("| Likelihood | Parameter | Conjugate priors | Example |\n|:--|:--|:--|:--|\n" * join(rows, "\n")) #hide
```

Here `k` is the number of categories and `d` is the number of dimensions.

## Keep a prior that is not conjugate

A prior does not have to be conjugate if an approximation is acceptable. There are two methods:

- `infer(...; fallback = NaturalGradientPropagation(), iterations = 10)` or another scheme from [Choosing a scheme](@ref inference-undefinedrules-schemes). For the first model on this page:

```@example non-conjugate-prior
@model function coin_with_normal_prior(y)
    p ~ Normal(mean = 0.5, variance = 0.1)
    for i in eachindex(y)
        y[i] ~ Bernoulli(p)
    end
end

approximation = infer(
    model = coin_with_normal_prior(),
    data = (y = [1.0, 0.0, 1.0],),
    fallback = NaturalGradientPropagation(),
    iterations = 10,
)
approximation.posteriors[:p][end]
```

- a form constraint, such as `q(p) :: ProjectedTo(Beta)`, see [Non-conjugate Inference](@ref inference-nonconjugate). `visualize_model(model | data; constraints = constraints)` shows it next to the variable.

The schemes do not support all pairs. In our tests they failed for a `Gamma` prior on a variance and for a `Wishart` prior on a covariance matrix.

## Options of the message

- Set the environment variable `RXINFER_ADVANCED_HINTS` to `false` to hide the advice about approximations, for example in a course: `ENV["RXINFER_ADVANCED_HINTS"] = "false"`.
- The explanation replaces only an error that inference itself gives. An error in your callback, your function, or your data stays as it is.
- The original error is in the field `cause` of the `NonConjugatePriorError`. With `infer(...; disable_inference_error_hint = true)` the original error is thrown.
- The error says "most likely", because RxInfer looks at the priors only after inference fails. If the priors in the message are correct, read the original error.

```@docs
RxInfer.NonConjugatePriorError
RxInfer.nonconjugate_pairs
RxInfer.NonConjugatePair
RxInfer.ConjugatePrior
RxInfer.advanced_hints_enabled
```
