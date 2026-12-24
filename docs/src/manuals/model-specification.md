# [Model Specification](@id user-guide-model-specification)

`RxInfer` largely depends on `GraphPPL` for model specification. Read extensive documentation regarding the model specification in the corresponding section of [`GraphPPL` documentation](https://reactivebayes.github.io/GraphPPL.jl/stable/). Here we outline only a small portion of model specification capabilities for beginners.

## `@model` macro

The `RxInfer.jl` package exports the `@model` macro for model specification. This `@model` macro accepts the model specification itself in a form of regular Julia function. 

For example: 
```julia
@model function model_name(model_arguments...)
    # model specification here
end
```
where `model_arguments...` may include both hyperparameters and data. 

!!! note
    `model_arguments` are converted to keyword arguments. Positional arguments in the model specification are not supported. 
    Thus it is not possible to use Julia's multiple dispatch for the model arguments.

The `@model` macro returns a regular Julia function (in this example `model_name()`) which can be executed as usual. The only difference here is that all arguments of the model function are treated as keyword arguments. Upon calling, the model function returns a so-called model generator object, e.g:

```@example model-specification-model-macro
using RxInfer #hide
@model function my_model(observation, hyperparameter)
    observation ~ Normal(mean = 0.0, var = hyperparameter)
end
```

The structure of this model:

```@example model-specification-model-macro
visualize_model(my_model(hyperparameter = 3) | (observation = 1.0,))
```

```@example model-specification-model-macro
model = my_model(hyperparameter = 3)
nothing #hide
```

The model generator is not a real model (yet). For example, in the code above, we haven't specified anything for the `observation`. 
The generator object allows us to iteratively add extra properties to the model, condition on data, and/or assign extra metadata information without actually materializing the entire graph structure. 

```@docs
RxInfer.@model
```

## A state space model example

Here we give an example of a probabilistic model before presenting the details of the model specification syntax.
The model below is a simple state space model with latent random variables `x` and noisy observations `y`.

```@example model-specification-ssm
using RxInfer #hide

@model function state_space_model(y, trend, variance)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)
    y[1] ~ Normal(mean = x[1], variance = variance)
    for i in 2:length(y)
       x[i] ~ Normal(mean = x[i - 1] + trend, variance = 1.0)
       y[i] ~ Normal(mean = x[i], variance = variance)
    end
end
```

The picture shows one step of the loop. The dashed arrows show that `x[i - 1]` is the state of the step before:

```@example model-specification-ssm
visualize_model(state_space_model(trend = 3.0, variance = 1.0) | (y = rand(100),))
```

In this model we assign a prior distribution over latent state `x[1]`. All subsequent states `x[i]` depend on `x[i - 1]` and `trend` and are modelled 
as a simple [Gaussian random walk](https://en.wikipedia.org/wiki/Random_walk#:~:text=Gaussian%20random%20walk,-A%20random%20walk&text=If%20%CE%BC%20is%20nonzero%2C%20the,will%20be%20vs%20%2B%20n%CE%BC.). Observations `y` are modelled with the `Gaussian` distribution as well with a 
prespecified `variance` hyperparameter.

!!! note
    `length(y)` can be called only if `y` has an associated data with it. This is not always the case, for example it is possible to instantiate the 
    model lazily before the data becomes available. In such situations, `length(y)` will throw an error.

### [Hyperparameters](@id user-guide-model-specification-hyperparameters)

Any constant passed to a model as a model argument will be automatically converted to a corresponding constant node in the model's graph.

```@example model-specification-ssm
model = state_space_model(trend = 3.0, variance = 1.0)
nothing #hide
```

In this example we instantiate a model generator with `trend` and `variance` parameters _clamped_ to `3.0` and `1.0` respectively. That means 
that no inference will be performed for those parameters and some of the expressions within the model structure might be simplified and compiled-out.

### [Conditioning on data](@id user-guide-model-specification-conditioning)

To fully complete model specification we need to specify `y`. In this example, `y` is playing a role of observations.
`RxInfer` provides a convenient mechanism to pass data values to the model with the `|` operator.

```@example model-specification-ssm
conditioned = model | (y = [ 0.0, 1.0, 2.0 ], )
```

```@docs
RxInfer.condition_on
Base.:(|)(generator::RxInfer.ModelGenerator, data)
RxInfer.ConditionedModelGenerator
```

!!! note
    The conditioning on data is a feature of `RxInfer`, not `GraphPPL`. See [Relation to GraphPPL](@ref user-guide-model-specification-relation-to-graphppl) for more details.

In the example above we conditioned on data in a form of the `NamedTuple`, but it is also possible to 
condition on a dictionary where keys represent names of the corresponding model arguments:
```@example model-specification-ssm
data        = Dict(:y => [ 0.0, 1.0, 2.0 ])
conditioned = model | data
```

Sometimes it might be useful to indicate that some arguments are data (thus condition on them) before the actual data becomes available.
This situation may occur during [reactive inference](@ref manual-online-inference), when data becomes available _after_ model creation.
`RxInfer` provides a special structure called [`RxInfer.DeferredDataHandler`](@ref), which can be used instead of the real data.

```@docs 
RxInfer.DeferredDataHandler
```

For the example above, however, we cannot simply do the following:
```julia
model | (y = RxInfer.DeferredDataHandler(), )
```
because we use `length(y)` in the model and this is only possible if `y` has an associated data. 
We could adjust the model specification a bit, by adding the extra `n` parameter to the list of arguments:
```@example model-specification-ssm
@model function state_space_model_with_n(y, n, trend, variance)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)
    y[1] ~ Normal(mean = x[1], variance = variance)
    for i in 2:n
       x[i] ~ Normal(mean = x[i - 1] + trend, variance = 1.0)
       y[i] ~ Normal(mean = x[i], variance = variance)
    end
end
```

For such model, we can safely condition on `y` without providing actual data for it, but using the [`RxInfer.DeferredDataHandler`](@ref) instead:
```@example model-specification-ssm
state_space_model_with_n(trend = 3.0, variance = 1.0, n = 10) | (
    y = RxInfer.DeferredDataHandler(), 
)
```

A model with deferred data has the same picture:

```@example model-specification-ssm
RxInfer.create_model(
    state_space_model_with_n(trend = 3.0, variance = 1.0, n = 10) | (y = RxInfer.DeferredDataHandler(),)
)
```

After the model has been conditioned it can be materialized with the [`RxInfer.create_model`](@ref) function.
This function takes the [`RxInfer.ConditionedModelGenerator`](@ref) object and materializes it into a [`RxInfer.ProbabilisticModel`](@ref).

```@docs 
RxInfer.create_model(generator::RxInfer.ConditionedModelGenerator)
RxInfer.ProbabilisticModel
RxInfer.getmodel(model::RxInfer.ProbabilisticModel)
RxInfer.getreturnval(model::RxInfer.ProbabilisticModel)
RxInfer.getvardict(model::RxInfer.ProbabilisticModel)
RxInfer.getrandomvars(model::RxInfer.ProbabilisticModel)
RxInfer.getdatavars(model::RxInfer.ProbabilisticModel)
RxInfer.getconstantvars(model::RxInfer.ProbabilisticModel)
RxInfer.getfactornodes(model::RxInfer.ProbabilisticModel)
```

### [Latent variables](@id user-guide-model-specification-random-variables)

Latent variables are being created with the `~` operator and can be read as _is distributed as_. 
For example, to create a latent variable `y` which is modeled by a [Normal](https://en.wikipedia.org/wiki/Normal_distribution) distribution, 
where its mean and variance are controlled by the random variables `m` and `v` respectively, we define

```julia
y ~ Normal(mean = m, variance = v)
```

In the example above
```julia
x[1] ~ Normal(mean = 0.0, variance = 100.0)
```
indicates that `x₁` is distributed as [Normal](https://en.wikipedia.org/wiki/Normal_distribution) distribution. 

!!! note
    The `RxInfer.jl` package uses the `~` operator for modelling both stochastic and deterministic relationships between random variables.
    However, `GraphPPL.jl` also allows to use the `:=` operator for deterministic relationships.

## [Relationships between variables](@id user-guide-model-specification-node-creation)

In probabilistic models based on graphs, factor nodes are used to define a relationship between random variables and/or constants and data variables.
A factor node defines a probability distribution over selected latent or data variables. The `~` operator not only creates a latent variable but also 
defines a functional relationship of it with other variables and creates a factor node as a result.

In the example above
```julia
x[1] ~ Normal(mean = 0.0, variance = 100.0)
```
not only creates a latent variable `x₁` but also a factor node `Normal`.

!!! note
    Generally it is not necessary to label all the arguments with their names, as `mean = ...` or `variance = ...` and many factor nodes 
    do not require it explicitly. However, for nodes, which have many different useful parametrizations (e.g. `Normal`) labeling the arguments 
    is a requirement that helps to avoid any possible confusion. Read more about `Distributions` compatibility [here](@ref user-guide-model-specification-distributions).

### [Deterministic relationships](@id user-guide-model-specification-node-creation-deterministic)

Unlike other probabilistic programming languages in Julia, `RxInfer` does not allow use of the `=` operator for creating deterministic relationships between (latent) variables. 
Instead, we can use the `:=` operator for this purpose. For example:

```julia
t ~ Normal(mean = 0.0, variance = 1.0)
x := exp(t) # x is linked deterministically to t
y ~ Normal(mean = x, variance = 1.0)
```

Using `x = exp(t)` directly is an error because `t` does not have a definitive value at the model creation time 
(remember that our models create a factor graph under the hood and latent states do not have a value until the inference is performed).

See [Using `=` instead of `:=` for deterministic nodes](@ref usage-colon-equality) for a detailed explanation of this design choice.

### [Control flow statements](@id user-guide-model-specification-node-creation-control-flow)

In general, it is possible to use any Julia code within model specification function, including control flow statements, such as `for`, `while` and `if` statements. However, it is not possible to use any latent states within such statements. This is due to the fact that it is necessary to know exactly the structure of the graph before the inference. Thus it is **not possible** to write statements like:
```julia
c ~ Categorical([ 1/2, 1/2 ])
# This is NOT possible in `RxInfer`'s model specification language
if c > 1
# ...
end
```
since `c` must be statically known upon graph creation.

### [Anonymous factor nodes and latent variables](@id user-guide-model-specification-node-creation-anonymous)

The `@model` macro automatically resolves any inner function calls into anonymous factor nodes and latent variables. 
For example the following:
```julia
y ~ Normal(
    mean = Normal(mean = 0.0, variance = 1.0), 
    precision = Gamma(shape = 1.0, rate = 1.0)
)
```
is equivalent to
```julia
tmp1 ~ Normal(mean = 0.0, variance = 1.0)
tmp2 ~ Gamma(shape = 1.0, rate = 1.0)
y    ~ Normal(mean = tmp1, precision = tmp2)
```

The inference backend still performs inference for anonymous latent variables; however, it does not provide an easy way to obtain posteriors for them.
Note that the inference backend will try to optimize deterministic function calls in the case where all arguments are known in advance.
For example:
```julia
y ~ Normal(mean = 0.0, variance = inv(2.0))
```
should not create an extra factor node for the `inv`, since `inv` is a deterministic function and all arguments are known in advance. The same situation
applies in case of complex initializations involving different types, as in:
```julia
y ~ MvNormal(mean = zeros(3), covariance = Matrix(Diagonal(ones(3))))
```
In this case, the expression `Matrix(Diagonal(ones(3)))` can (and will) be precomputed upon model creation and does not require to perform probabilistic inference.

### [Indexing operations](@id user-guide-model-specification-node-creation-indexing)

The `ref` expressions, such as `x[i]`, are handled in a special way.
Technically, in Julia, the `x[i]` call is translated to a function call `getindex(x, i)`. Thus the `@model` macro should create a factor node for the `getindex` function, but this won't happen in practice because this case is treated separately. This means that the model parser will not create unnecessary nodes when only simple indexing is involved. That also means that all expressions inside `x[...]` list are left untouched during model parsing. 

!!! warning
    It is not allowed to use latent variables within square brackets in the model specification or for control flow statements such as `if`, `for` or `while`.

### [Broadcasting syntax](@id user-guide-model-specification-node-creation-broadcasting)

`GraphPPL` supports broadcasting for the `~` operator in the exact same way as Julia itself. 
A user is free to write an expression of the following form:
```julia
m  ~ Normal(mean = 0.0, precision = 0.0001)
t  ~ Gamma(shape = 1.0, rate = 1.0)
y .~ Normal(mean = m, precision = t)
```

More complex expressions are also allowed:
```julia
w         ~ Wishart(3, diageye(2))
x[1]      ~ MvNormal(mean = zeros(2), precision = diageye(2))
x[2:end] .~ A .* x[1:end-1] # <- State-space model with transition matrix A
y        .~ MvNormal(mean = x, precision = w) # <- Observations with unknown precision matrix
```

Note, however, that shapes of all variables that take part in the broadcasting operation must be defined in advance. That means that it is not possible to 
use broadcasting with [deferred data](@ref user-guide-model-specification-conditioning). Read more about how broadcasting machinery works in Julia in [the official documentation](https://docs.julialang.org/en/v1/manual/arrays/#Broadcasting).

### [`Distributions.jl` compatibility](@id user-guide-model-specification-distributions)

For some factor nodes we rely on the syntax from `Distributions.jl` to make it easy to adopt `RxInfer.jl` for these users. These nodes include for example the [`Beta`](https://en.wikipedia.org/wiki/Beta_distribution) and [`Wishart`](https://en.wikipedia.org/wiki/Wishart_distribution) distributions. These nodes can be created using the `~` syntax with the arguments as specified in `Distributions.jl`. Unfortunately, `RxInfer.jl` is not yet compatible with all possible distributions that can be used as factor nodes. If you feel that you would like to see another node implemented, please file an issue.

!!! note
    `MessagePassingRulesBase.registered_nodes()` returns all available factor nodes that can be used in the model specification language.


Specifically for the Gaussian/Normal case we have custom implementations that yield a higher computational efficiency and improved stability in comparison to `Distributions.jl` as these are optimized for sampling operations. Our aliases for these distributions therefore do not correspond to the implementations from `Distributions.jl`. However, our model specification language is compatible with syntax from `Distributions.jl` for normal distributions, which will be automatically converted. `RxInfer` has its own implementation because of the following 3 reasons:
1. `Distributions.jl` constructs normal distributions by saving the corresponding covariance matrices in a `PDMat` object from `PDMats.jl`. This construction always computes the Cholesky decompositions of the covariance matrices, which is very convenient for sampling-based procedures. However, in `RxInfer.jl` we mostly base our computations on analytical expressions which do not always need to compute the Cholesky decomposition. In order to reduce the overhead that `Distributions.jl` introduces, we therefore have custom implementations.
2. Depending on the update rules, we might favor different parameterizations of the normal distributions. `ReactiveMP.jl` has quite a variety of parameterizations that allow us to perform efficient computations where we convert between parameterizations as little as possible.
3. In certain situations we value stability a lot, especially when inverting matrices. `PDMats.jl`, and hence `Distributions.jl`, is not capable of fulfilling all the needs that we have here. Therefore we use `PositiveFactorizations.jl` to cope with the corner-cases.

## [Model structure visualization](@id user-guide-model-specification-visualization)

The function [`visualize_model`](@ref) shows the structure of a model. It takes the model and the data as [`infer`](@ref) does, but it does not run inference. The result is an interactive picture in Pluto, in Jupyter, and on the pages of this documentation, and text in the terminal. No extra package is necessary:

```@example model-specification-visualization
using RxInfer

@model function coin_toss(y)
    t ~ Beta(1, 1)
    for i in eachindex(y)
        y[i] ~ Bernoulli(t)
    end
end

visualize_model(coin_toss() | (y = [ true, false, true ], ))
```

- A blue box is a factor node, with its constants. A large array shows only its size, for example `1000×1000 matrix`. A white node is a random variable, and a gray node is data.
- A purple box is a loop. It shows one step, so the picture of a model with 100 000 observations is as large as the picture of a model with 3.
- Drag the picture to move it. Zoom with the buttons, with a double click, or with Ctrl (⌘ on a Mac) and the scroll wheel. Point at a node to see only its connections.
- The button "↓ SVG" downloads the complete picture. The picture follows the light or dark mode of the page, and the file has the colors of the light mode.

`@model` itself shows nothing, because the structure depends on the data: here, the number of observations is the number of `Bernoulli` nodes.

After inference, the same picture is in `result.model.structure`:

```@example model-specification-visualization
result = infer(model = coin_toss(), data = (y = [ true, false, true ], ))
result.model.structure
```

A time series goes from the left to the right. A dashed node is a variable of an earlier step:

```@example model-specification-visualization
@model function random_walk(y)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)
    y[1] ~ Normal(mean = x[1], precision = τ)
    for t in 2:length(y)
        x[t] ~ Normal(mean = x[t - 1], variance = 1.0)
        y[t] ~ Normal(mean = x[t], precision = τ)
    end
end

visualize_model(random_walk() | (y = rand(100),))
```

### [Constraints in the picture](@id user-guide-model-specification-visualization-constraints)

With the keyword `constraints`, the picture also shows which variables stay joint in the posterior:

```@example model-specification-visualization
constraints = @constraints begin
    q(x, τ) = q(x)q(τ)
end

visualize_model(random_walk() | (y = rand(100),); constraints = constraints)
```

- A colored area holds the variables that stay joint. A dashed arrow with a cut goes to a variable that is alone in its cluster.
- The button "Clusters" cuts each factor into its clusters, and "Areas" goes back.
- The text in the terminal lists the clusters under each statement, for example `{x[t], x[t - 1]} {τ}`.
- After inference with constraints, `result.model.structure` shows them too. The picture is the plain structure if the constraints separate nothing.

One box stands for all steps of a loop. If the constraints split a statement in some steps and not in others, for example with `q(x) = q(x[1:50])q(x[51:100])`, the picture has no areas for these variables and marks the statement. The text still lists each case with its steps.

[How to read the picture of a variational family](@ref concepts-variational-inference-pictures) explains the pictures of different constraints for the same model.

### [Algorithms and form constraints in the picture](@id user-guide-model-specification-visualization-tags)

A tag next to a node shows how inference treats it:

- An orange tag next to a factor is its **algorithm**, from the keyword `algorithm` or from `where { algorithm = ... }` in the model. A node with its default algorithm has no tag.
- A pink tag next to a variable is its **form constraint**, `q(x) :: ...` for the posterior or `μ(x) :: ...` for the messages.

```@example model-specification-visualization
@model function nonlinear_walk(y)
    x[1] ~ Normal(mean = 0.0, variance = 1.0)
    for t in 2:length(y)
        x[t] ~ Normal(mean = x[t - 1], variance = 1.0)
        z[t] := tanh(x[t])
        y[t] ~ Normal(mean = z[t], variance = 0.1)
    end
end

visualize_model(
    nonlinear_walk() | (y = rand(100),);
    algorithm = @algorithm(begin
        tanh() -> Linearization()
    end),
    constraints = @constraints(begin
        q(x) :: PointMassFormConstraint()
    end),
)
```

If only some steps of a loop have the algorithm or the form constraint, the tag says how many, for example `(1 of 99)`. Point at a tag to read the complete text. See [Algorithm specification](@ref user-guide-algorithm-specification) and [Built-in Functional Forms](@ref lib-forms).

### Other information in the picture

For streaming inference, `visualize_model(model | data; autoupdates = autoupdates)` also draws the automatic updates, see [Autoupdates](@ref autoupdates-visualization). [`check_model`](@ref) marks problems in the same picture, see [Check a model before inference](@ref check).

To save a picture from code:

```julia
view = visualize_model(coin_toss() | (y = [ true, false, true ], ))
write("model.svg", repr(MIME"image/svg+xml"(), view))
write("model.html", repr(MIME"text/html"(), view))
write("model.mmd", RxInfer.GraphPPL.mermaid(view)) # a Mermaid flowchart
```

Set the environment variable `GRAPHPPL_DISPLAY_MODEL` to `false` to show only text. The [documentation of `GraphPPL`](https://reactivebayes.github.io/GraphPPL.jl/stable/) has all options.

## Node Contraction

RxInfer's model specification extension for GraphPPL supports a feature called _node contraction_. This feature allows you to _contract_ (or _replace_) a submodel with a corresponding factor node. Node contraction can be useful in several scenarios:

- When running inference in a submodel is computationally expensive
- When a submodel contains many variables whose inference results are not of primary importance
- When specialized message passing update rules (see [Understanding Rules](@ref what-is-a-rule)) can be derived for variables in the Markov blanket of the submodel

Let's illustrate this concept with a simple example. We'll first create a basic submodel and then allow the inference backend to replace it with a corresponding node that has well-defined message update rules.

```@example node-contraction
using RxInfer, Plots

@model function ShiftedNormal(data, mean, precision, shift)
    shifted_mean := mean + shift
    data ~ Normal(mean = shifted_mean, precision = precision)
end

@model function Model(data, precision, shift)
    mean ~ Normal(mean = 15.0, var = 1.0)
    data ~ ShiftedNormal(mean = mean, precision = precision, shift = shift)
end

result = infer(
    model = Model(precision = 1.0, shift = 1.0),
    data  = (data = 10.0, )
)

plot(title = "Inference results over `mean`")
plot!(0:0.1:20.0, (x) -> pdf(NormalMeanVariance(15.0, 1.0), x), label = "prior", fill = 0, fillalpha = 0.2)
plot!(0:0.1:20.0, (x) -> pdf(result.posteriors[:mean], x), label = "posterior", fill = 0, fillalpha = 0.2)
vline!([ 10.0 ], label = "data point")
```

As we can see, we can run inference on this model. We can also visualize the model's structure, as shown in the [Model structure visualization](@ref user-guide-model-specification-visualization) section.

```@example node-contraction
result.model.structure
```

Now, let's create an optimized version of the `ShiftedNormal` submodel as a standalone node with its own message passing update rules.

!!! note
    Creating correct message passing update rules is beyond the scope of this section. For more information about what rules are and how they work, see [Understanding Rules](@ref what-is-a-rule). For details on implementing custom message passing update rules, refer to the [Custom Node](@ref create-node) section.

```@example node-contraction
@define_factor_node(node = ShiftedNormal, type = Stochastic, interfaces = [:data, :mean, :precision, :shift])

@define_message_update_rule(
    node = ShiftedNormal,
    target = :mean,
    args = (q[:data]::PointMass, q[:precision]::PointMass, q[:shift]::PointMass),
    body = (args) -> NormalMeanPrecision(mean(args.q[:data]) - mean(args.q[:shift]), mean(args.q[:precision])),
)

result_with_contraction = infer(
    model = Model(precision = 1.0, shift = 1.0),
    data  = (data = 10.0, ),
    allow_node_contraction = true
)
using Test #hide
@test result.posteriors[:mean] ≈ result_with_contraction.posteriors[:mean] #hide

plot(title = "Inference results over `mean` with node contraction")
plot!(0:0.1:20.0, (x) -> pdf(NormalMeanVariance(15.0, 1.0), x), label = "prior", fill = 0, fillalpha = 0.2)
plot!(0:0.1:20.0, (x) -> pdf(result_with_contraction.posteriors[:mean], x), label = "posterior", fill = 0, fillalpha = 0.2)
vline!([ 10.0 ], label = "data point")
```

As you can see, the inference result is identical to the previous case. However, the structure of the model is different:

```@example node-contraction
result_with_contraction.model.structure
```

With node contraction, we no longer have access to the variables defined inside the `ShiftedNormal` submodel, as it has been contracted to a single factor node. It's worth noting that this feature heavily relies on existing message passing update rules for the submodel. However, it can also be combined with another useful inference technique [where no explicit message passing update rules are required](@ref inference-undefinedrules).

We can also verify that node contraction indeed improves the performance of the inference:

```@example node-contraction
using BenchmarkTools

benchmark_session = nothing #hide

benchmark_without_contraction = @benchmark infer(
    model = Model(precision = 1.0, shift = 1.0),
    data  = (data = 10.0, ),
    session = benchmark_session #hide
)

benchmark_with_contraction = @benchmark infer(
    model = Model(precision = 1.0, shift = 1.0),
    data  = (data = 10.0, ),
    allow_node_contraction = true,
    session = benchmark_session #hide
)

using Test #hide
@test benchmark_with_contraction.allocs < benchmark_without_contraction.allocs #hide
@test mean(benchmark_with_contraction.times) < mean(benchmark_without_contraction.times) #hide
@test median(benchmark_with_contraction.times) < median(benchmark_without_contraction.times) #hide
@test minimum(benchmark_with_contraction.times) < minimum(benchmark_without_contraction.times) #hide
nothing #hide
```

Let's examine the benchmark results:

```@example node-contraction
benchmark_without_contraction
```

```@example node-contraction
benchmark_with_contraction
```

As we can see, the inference with node contraction runs faster due to the simplified model structure and optimized message update rules. 
This performance improvement is reflected in reduced execution time and fewer memory allocations.

### [Node creation options](@id user-guide-model-specification-node-creation-options)

`GraphPPL` passes optional arguments to the node creation constructor with the `where { options...  }` syntax:

```julia
y ~ Normal(mean = y_mean, var = y_var) where { algorithm = ... }
```

The options specific to the `ReactiveMP` inference engine are listed below.

#### Algorithm option

The `algorithm` option gives a factor node the [algorithm](@extref MessagePassingRulesBase glossary-algorithm) its rules run under. An algorithm selects which rules run and carries their parameters, such as the approximation method of a deterministic node:

```@example node-creation-options
using RxInfer

f(x) = x^2 + 1
g(a, b) = a * b

@model function nonlinear_model(z)
    x ~ Normal(mean = 1.0, variance = 1.0)
    a ~ Normal(mean = 1.0, variance = 1.0)
    y := f(x) where { algorithm = DeltaApproximation(method = Linearization()) }
    d := g(a, y) where { algorithm = DeltaApproximation(method = Unscented()) }
    z ~ Normal(mean = d, variance = 1.0)
end

result = infer(model = nonlinear_model(), data = (z = 3.0,))

result.posteriors[:x]
```

The structure of this model:

```@example node-creation-options
result.model.structure
```

The two deterministic nodes approximate their messages with different methods, and [`visualize_model`](@ref) shows them as [tags](@ref user-guide-model-specification-visualization-tags). The [`@algorithm`](@ref) macro gives algorithms to many nodes at once, from outside the model; read more in the [Algorithm specification](@ref user-guide-algorithm-specification) section. The `meta` option is the old name of `algorithm`, and it still works with a deprecation warning.

#### Initial messages

What a node's rules read is part of the node's declaration, not an option of the model. Some nodes read the message on their own edge, and need an initial message on it to start. The `Probit` node, one of the standard nodes, is one of them: its rule towards `in` reads the message on `in`, and the node declares `NormalMeanPrecision(0.0, 100.0)` as its initial value. The [`@initialization`](@ref) macro sets another one, `μ(x) = ...`, which takes precedence over the node's own:

```@example node-creation-options
@model function probit_model(y)
    x_prev ~ Normal(mean = 0.0, variance = 1.0)
    for k in eachindex(y)
        x[k] ~ Normal(mean = x_prev, variance = 0.1)
        y[k] ~ Probit(x[k])
        x_prev = x[k]
    end
end

probit_initialization = @initialization begin
    μ(x) = NormalMeanPrecision(0.0, 1.0)
end

result = infer(
    model          = probit_model(),
    data           = (y = [1.0, 1.0, 0.0, 1.0, 1.0],),
    initialization = probit_initialization,
    iterations     = 5,
)

mean.(result.posteriors[:x][end])
```

The structure of this model:

```@example node-creation-options
result.model.structure
```

`@initialization` sets the message on every edge of `x`. The `initial_messages` option of a node
sets it on that node's own edges only, keyed by the node's interface, and takes precedence over
both the node's declared message and `@initialization`:

```@example node-creation-options
@model function probit_model_per_node(y)
    x_prev ~ Normal(mean = 0.0, variance = 1.0)
    for k in eachindex(y)
        x[k] ~ Normal(mean = x_prev, variance = 0.1)
        y[k] ~ Probit(x[k]) where { initial_messages = (in = NormalMeanPrecision(0.0, 1.0),) }
        x_prev = x[k]
    end
end

result = infer(model = probit_model_per_node(), data = (y = [1.0, 1.0, 0.0, 1.0, 1.0],), iterations = 5)

mean.(result.posteriors[:x][end])
```

The structure of this model:

```@example node-creation-options
result.model.structure
```

Read more about initial messages in the [Initialization](@ref initialization) section.

## [Relation to GraphPPL](@id user-guide-model-specification-relation-to-graphppl)

Model creation in `RxInfer` largely depends on [`GraphPPL`](https://github.com/ReactiveBayes/GraphPPL.jl) package.
`RxInfer` exports its own `@model` macro. It uses the macro functions of `GraphPPL` with the strategy, the plugins, and the data structures of `RxInfer`.

!!! note
    The internal functions of `GraphPPL` changed in version 5. The model specification language did not change.
    Read the [_Migration Guide_](https://reactivebayes.github.io/GraphPPL.jl/stable/migration_4_to_5/) if your code uses these functions.

Note, that `GraphPPL` also implements `@model` macro, but does **not** export it by default. This was a deliberate choice to allow inference backends (such as `RxInfer`) to implement [custom functionality](@ref user-guide-model-specification-pipelines) on top of the default `GraphPPL.@model` macro. This is done with a custom _strategy_ (a _backend_ in `GraphPPL` 4). Read more about strategies in the corresponding section of `GraphPPL` [documentation](https://github.com/ReactiveBayes/GraphPPL.jl).

```@docs
RxInfer.ReactiveMPGraphPPLBackend
```

## [Additional `GraphPPL` pipeline stages](@id user-guide-model-specification-pipelines)

`RxInfer` implements several additional pipeline stages for default parsing stages in `GraphPPL`.
A notable distinction of the `RxInfer` model specification language is the fact that `RxInfer` "folds" 
some mathematical expressions and adds extra brackets to ensure the correct number of arguments for factor nodes.
For example an expression `x ~ x1 + x2 + x3 + x4` becomes `x ~ ((x1 + x2) + x3) + x4` to ensure that the `+` function has exactly two arguments.
 
```@docs 
RxInfer.error_datavar_constvar_randomvar
RxInfer.compose_simple_operators_with_brackets
RxInfer.inject_tilderhs_aliases
RxInfer.ReactiveMPNodeAliases
```

## [Getting access to internal variable data structures](@id user-guide-model-specification-internal-variable-access)

To get access to the internal `ReactiveMP` data structure of a variable in an `RxInfer` model, it is possible to return 
a so-called _label_ of the variable from the model macro, and access it later on as follows:

```@example internal-access
using RxInfer
using Test #hide

@model function beta_bernoulli(y)
    θ ~ Beta(1, 1)
    y ~ Bernoulli(θ)
    return θ
end

result = infer(
    model = beta_bernoulli(),
    data  = (y = 0.0, )
)
```

The structure of this model:

```@example internal-access
result.model.structure
```

```@example internal-access
graph     = RxInfer.getmodel(result.model)
returnval = RxInfer.getreturnval(graph)
θ         = returnval
variable  = RxInfer.getvariable(RxInfer.getvarref(graph, θ))
@test variable isa ReactiveMP.RandomVariable #hide
ReactiveMP.israndom(variable)
```


## Read also

- [Constraints specification](@ref user-guide-constraints-specification)
- [Algorithm specification](@ref user-guide-algorithm-specification)
- [Inference execution](@ref user-guide-inference-execution)
- [Debugging inference](@ref user-guide-debugging)
