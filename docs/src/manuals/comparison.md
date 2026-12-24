# [Comparison to other packages](@id comparison)

Nowadays there's plenty of probabilistic programming languages and packages available. Although all are based on Bayesian inference, their methodologies vary. This section compares `RxInfer.jl` against other renowned probabilistic programming languages and packages. The goal is to enlighten potential users about the nuances and guide them in choosing the package that best suits their requirements.

!!! warning
    1. This comparison is not exhaustive and mirrors the author's hands-on experience with the packages. Others may have undergone more rigorous testing. If you're an author of one of these packages and believe this comparison does not do justice, please [reach out](https://github.com/ReactiveBayes), and we will be more than willing to make corrections.
    2. The comparison is more qualitative than quantitative, considering the intricacies of upkeeping benchmarking code for perpetually evolving packages.



| Toolbox                                                              | Universality | Efficiency | Expressiveness | Debugging & Visualization | Modularity | Inference Engine | Language | Community & Ecosystem |
| -------------------------------------------------------------------- | ------------ | ---------- | -------------- | ------------------------- | ---------- | ---------------- | -------- | --------------------- |
| [**RxInfer.jl**](https://rxinfer.com/)                                | ~            | ✓          | ✓              | ✓                         | ✓          | Message-passing  | Julia    | ✗                     |
| [**ForneyLab.jl**](https://github.com/biaslab/ForneyLab.jl)          | ✗            | ~          | ✗              | ~                         | ✗          | Message-passing  | Julia    | ✗                     |
| [**Infer.net**](https://dotnet.github.io/infer/)                     | ~            | ✓          | ✗              | ✓                         | ✗          | Message-passing  | C#       | ✗                     |
| [**PGMax**](https://github.com/google-deepmind/PGMax)                | ✗            | ✓          | ✗              | ✓                         | ✗          | Message-passing  | Python   | ✗                     |
| [**Turing.jl**](https://turinglang.org/)                                  | ✓            | ✗          | ✓              | ~                         | ✗          | Sampling         | Julia    | ✓                     |
| [**PyMC**](https://www.pymc.io/welcome.html)                         | ✓            | ✗          | ✓              | ✓                         | ✗          | Sampling         | Python   | ✓                     |
| [**NumPyro**](https://num.pyro.ai/en/stable/)                        | ✓            | ✓          | ~              | ✓                         | ✗          | Sampling         | Python   | ✓                     |
| [**TensorFlow Probability**](https://www.tensorflow.org/probability) | ✓            | ✗          | ~              | ✓                         | ✗          | Sampling         | Python   | ✓                     |
| [**Stan**](https://mc-stan.org/)                                     | ✓            | ✗          | ✓              | ✓                         | ✗          | Sampling         | Stan     | ✓                     |
(Date of creation: 20/10/2023. The column "Debugging & Visualization" of `RxInfer.jl` was updated on 23/12/2026.)

**Legend**
- `✓` : Full capability or feature is present.
- `~` : Partial capability or feature is present.
- `✗` : No capability or feature.

**Notes**:
- **Universality**: Denotes the capability to depict a vast array of probabilistic models.
- **Efficiency**: Highlights computational competence. A "~" in this context suggests perceived slowness.
- **Expressiveness**: Assesses the ability to concisely formulate intricate probabilistic models.
- **Debugging & Visualization**: Evaluates the suite of tools for model debugging and visualization.
- **Modularity**: Reflects the potential to create models by integrating smaller models.
- **Inference Engine**: Pinpoints the primary inference strategy employed by the toolbox.
- **Language**: Identifies the programming language integral to the toolbox.
- **Community & Ecosystem**: Signifies the vibrancy of the ecosystem, inclusive of tools, libraries, and community backing.
---

## RxInfer.jl breakdown

- **Universality**: `RxInfer.jl` shines in formulating models derived from the exponential family of distributions. The package encompasses not only commonly used distributions such as Gaussian or Bernoulli, but also specialized stochastic nodes that represent prevalent probabilistic models like Autoregressive models and Gamma Mixture models, among others. Furthermore, `RxInfer.jl` proficiently manages deterministic transformations of variables from the exponential family, see [Delta node](@ref delta-node-manual). Nevertheless, for models outside the exponential family, `RxInfer.jl` might not be a good choice. Such models would require the creation of novel nodes and corresponding rules (see [Understanding Rules](@ref what-is-a-rule)), as illustrated [in this section](@ref create-node).
  
- **Efficiency**: `RxInfer.jl` distinguishes itself with its inference engine rooted in reactive message passing. This approach is supremely efficient, facilitating real-time propagation of updates across the system, supporting parallelization, interruptibility, and more. 

- **Modularity**: Broadly, the toolboxes in the table aren't modular in the truest sense. They don't offer the fusion of models by integrating smaller models. `RxInfer.jl` on the other hand provides a way to compose different models:
  
```@example comparison-hierarchical-models
using RxInfer #hide

@model function inner_inner(τ, y, x)
    y ~ Normal(mean = τ[1], var = τ[2] + x)
end

@model function inner(θ, α)
    β ~ Normal(mean = 0.0, var = 1.0)
    α ~ Gamma(shape = β, rate = 1.0)
    α ~ inner_inner(τ = θ, x = 3)
end

@model function outer()
    local w
    for i = 1:5
        w[i] ~ Gamma(shape = 1.0, rate = 1.0)
    end
    y ~ inner(θ = w[2:3])
end
```

This model only shows the syntax. Inference in it needs an approximation, because `β` is the shape of a `Gamma` and can be negative under its prior. The structure of this model:

```@example comparison-hierarchical-models
visualize_model(outer() | (;))
```

- **Expressiveness**: `RxInfer.jl` empowers users to elegantly and concisely craft models, closely mirroring probabilistic notation, thanks to Julia's macro capabilities.

!!! note
    RxInfer uses `:=` for deterministic relationships (see [Using `=` instead of `:=` for deterministic nodes](@ref usage-colon-equality)) which might differ from other frameworks but enables powerful message-passing capabilities.

To illustrate the expressiveness, let's consider the following model:

$$\begin{aligned}
 x & \sim \mathrm{Normal}(0.0, 1.0)\\
 w & \sim \mathrm{InverseGamma}(1.0, 1.0)\\
 y & \sim \mathrm{Normal}(x, w)
\end{aligned}$$

The model then is expressed in `RxInfer.jl` as follows:
```@example comparison-expresiveness
using RxInfer #hide

@model function example_model()
    x ~ Normal(mean = 0.0, var = 1.0)
    w ~ InverseGamma(α = 1, θ = 1)
    y ~ Normal(mean = x, var = w)
end
```

The structure of this model:

```@example comparison-expresiveness
visualize_model(example_model() | (;))
```

- **Debugging & Visualization**: `RxInfer.jl` draws the structure of each model as an interactive picture in Pluto, in Jupyter, and in documentation, as on this page. No extra package is necessary. The tools for a model that does not work yet are:
  - [`visualize_model`](@ref) shows the structure of a model, also with its [automatic updates](@ref autoupdates-visualization) for streaming data, see [Model structure visualization](@ref user-guide-model-specification-visualization).
  - [`check_model`](@ref) finds known problems before inference and marks them in the picture, and [`check_loops`](@ref) shows which variables need an initial value, see [Check a model before inference](@ref check).
  - The errors of [`infer`](@ref) name the statement and suggest a solution, for example for [a prior that does not fit its likelihood](@ref non-conjugate-prior).
  - Callbacks, traces, and benchmarks show what happens during inference, see [Debugging](@ref user-guide-debugging).

For example, the precision and the mean below are unknown together, which needs a factorization. Point at the badge `!` in the picture to read the advice:

```@example comparison-check
using RxInfer #hide

@model function measurements(y)
    μ ~ Normal(mean = 0.0, variance = 100.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    y .~ Normal(mean = μ, precision = τ)
end

check_model(model = measurements(), data = (y = [1.0, 2.0, 0.5],))
```
