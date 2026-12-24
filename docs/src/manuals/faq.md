# [Frequently Asked Questions (FAQ)](@id user-guide-faq)

This section addresses common questions and issues that users encounter when working with RxInfer. The FAQ is a living document that grows based on community feedback and common usage patterns.

## General Questions

### What is RxInfer?

RxInfer is a Julia package for automated Bayesian inference on factor graphs using reactive message passing. It provides an efficient, scalable framework for probabilistic programming with a focus on streaming data.

### How does RxInfer compare to other probabilistic programming packages?

See our detailed [comparison guide](@ref comparison) for a comprehensive analysis of RxInfer vs. other tools like Turing.jl, Stan, and PyMC.

### Is RxInfer suitable for beginners?

Yes! RxInfer provides a user-friendly syntax through GraphPPL and comprehensive documentation. Start with the [Getting Started](@ref user-guide-getting-started) guide and work through examples.

## Installation and Setup

See [Installation](@ref user-guide-getting-started-installation) for details.

### I'm getting dependency conflicts. What should I do?

Try `Pkg.resolve()` to resolve conflicts. See [Pkg.jl](https://pkgdocs.julialang.org/v1/getting-started/) for more details.

## Model Specification

### What's the difference between `=` and `:=` in model specification?

- `=` is a regular Julia assignment operator, use it only for regular Julia variables
- `:=` creates a deterministic node, use it to define deterministic relationships between latent variables in your model

See [Sharp Bits: Using `=` instead of `:=`](@ref usage-colon-equality) for details.

### How do I see the structure of my model?

A model shows itself as an interactive picture in Pluto and Jupyter, and as text in the terminal. Create it from the data, or take it from a result:

```julia
visualize_model(my_model() | (y = data,))

result = infer(model = my_model(), data = (y = data,))
result.model.structure
```

See [Model structure visualization](@ref user-guide-model-specification-visualization). To draw the automatic updates of a streaming model too, give them as the second argument, see [Autoupdates](@ref autoupdates-visualization).

### Which algorithm does a node use, and which form does a posterior have?

`visualize_model(my_model() | (y = data,); algorithm = algorithm, constraints = constraints)` shows them as tags: the algorithm next to its node, if it is not the default, and a form constraint such as `q(x) :: PointMassFormConstraint()` next to its variable. See [Algorithms and form constraints in the picture](@ref user-guide-model-specification-visualization-tags).

### Can I turn the pictures off?

Yes: set `ENV["GRAPHPPL_DISPLAY_MODEL"] = "false"`. A model then shows only text.

### Which prior do I use for a variance or a precision?

It depends on the parameter in the statement. The conjugate priors are:

| Parameter | One dimension | More dimensions |
|:----------|:--------------|:----------------|
| `precision` | `Gamma` | `Wishart` |
| `variance`, `covariance` | `InverseGamma` | `InverseWishart` |

The [table of conjugate priors](@ref non-conjugate-prior) has the other likelihoods.

### How do I handle missing/incomplete data?

RxInfer supports missing data through the `missing` value in Julia. The inference engine will automatically handle missing observations. See [Missing Data](@ref manual-static-inference-missing-data) for details.

### How do I create custom nodes and message update rules?

See [Understanding Rules](@ref what-is-a-rule) for an explanation of what rules are and why they read messages, `m[:x]`, or marginals, `q[:x]`, of their inputs. See [Custom Node and Rules](@ref create-node) for detailed guidance on extending RxInfer.

## Inference Issues

### My model does not run. Where do I start?

Replace `infer` with [`check_model`](@ref) and keep the arguments:

```julia
check_model(model = my_model(), data = (y = data,), constraints = my_constraints)
```

It does not run inference. It looks for three problems, and gives advice for each:

1. a prior that is not conjugate to the statement that uses it;
2. unknown variables that need a factorization in `constraints`;
3. variables that wait for each other and need an `initialization`.

See [Check a model before inference](@ref check).

### I'm getting a "NonConjugatePriorError". What does this mean?

A prior is not conjugate to the statement that uses its variable, for example a `Gamma` prior for a variance. The error gives a prior that works. See [A prior that does not fit its likelihood](@ref non-conjugate-prior).

### Can I keep a prior that is not conjugate?

Yes, if you accept an approximation. Try `fallback = NaturalGradientPropagation()` with more than one iteration, or a form constraint. This does not work for each pair of distributions. See [Non-conjugate inference](@ref inference-nonconjugate).

### I'm getting a "MissingFactorizationError". What does this mean?

A statement has two unknown variables, for example a mean and a precision, and they need a constraint. This can happen also if each prior is conjugate. Start with these arguments:

```julia
infer(
    model = my_model(),
    data = (y = data,),
    constraints = MeanField(),
    initialization = FromPriors(),
    iterations = 10,
)
```

See [Unknown variables that need a factorization](@ref missing-factorization).

### My model worked with a known mean. Why does it fail with an unknown mean?

RxInfer separates data and constants from the other variables of a statement automatically. With a known mean, an unknown precision is alone in its statement, and no constraint is necessary. With an unknown mean, the two variables are unknown together, and you must choose a factorization. This is the `MissingFactorizationError` above.

### I'm getting a "MissingInitializationError", or "variables have not been updated". What does this mean?

Some variables wait for each other, and nothing gives the first value. Add `initialization = FromPriors()`, or one of the initial values from the message. [`check_loops`](@ref) marks these variables in the picture of the model. See [Loops](@ref check-loops) and [Initialization](@ref initialization).

### I'm getting "Rule not found" errors. What does this mean?

This error occurs when RxInfer can't find appropriate message update rules for your model. Use [`check_model`](@ref) first, because a prior or a missing constraint is often the reason. See [Rule Not Found Error](@ref rule-not-found) for solutions.

### Can I hide the advice in the error messages?

- `ENV["RXINFER_ADVANCED_HINTS"] = "false"` hides the advice about approximations. This can be useful in a course.
- `infer(...; disable_inference_error_hint = true)` gives the original error, without an explanation.

### "Stack overflow in inference"

See [Stack Overflow during inference](@ref stack-overflow-inference) for more details.

### My inference is running very slowly. How can I improve performance?

Check our [Performance Tips](@ref user-guide-performance-tips) section for optimization strategies.

### How do I debug inference problems?

Check out the [Debugging](@ref user-guide-debugging) guide.

## Performance and Scaling

### How large can my models be?

RxInfer can handle models with millions of latent variables. Performance depends on:
- Model complexity (e.g. simple models with conjugate pairs of distributions are the fastest)
- Available memory (large models require more memory)
- Computational resources (more cores, more memory, faster CPU, etc.)
- Optimization techniques used (see [Performance Tips](@ref user-guide-performance-tips))

### Can I use RxInfer for real-time applications?

Yes! RxInfer is designed for real-time inference with reactive message passing. See our [streaming inference](@ref manual-online-inference) documentation.

### How does the posterior become the prior for the next observation?

The `@autoupdates` macro sets arguments of the model from the last posterior, for example `a, b = params(q(θ))`. `visualize_model(my_model() | (y = 1.0,); autoupdates = autoupdates)` draws these updates as green arrows. See [Autoupdates](@ref autoupdates-guide).

## Community and Support

### Where can I get help?

1. **Documentation**: Start with the relevant sections in the [User Guide](@ref user-guide-getting-started)
2. **GitHub Discussions**: [Ask](https://github.com/ReactiveBayes/RxInfer.jl/discussions) questions and share experiences
3. **Issues**: [Report](https://github.com/ReactiveBayes/RxInfer.jl/issues) bugs and request features
4. **Community Meetings**: Join regular public discussions, more info [here](https://dynalist.io/d/F4aA-Z2c8X-M1iWTn9hY_ndN)

### How can I contribute?

See our [Contributing Guide](@ref contributing-guidelines) for ways to help. Any help is welcome!

## Contributing to the FAQ

This FAQ grows through community contributions! If you have questions that aren't covered here:

1. **Check existing discussions** on GitHub
2. **Ask your question** in GitHub Discussions
3. **Consider contributing** the answer back to this FAQ
4. **Open an issue** if you find a documentation gap

### How to add questions to the FAQ

1. Open a discussion or issue with your question
2. If it's a common question, consider adding it here
3. Follow the [Contributing to Documentation](@ref guide-docs-contributing) guide
4. Use clear, concise language and include code examples when helpful

---

**Note**: This FAQ is maintained by the community. For the most up-to-date information, check GitHub discussions and issues. If you find outdated information, please help us keep it current!
