# [Inference execution](@id user-guide-inference-execution)

The `RxInfer` inference API supports different types of message-passing algorithms (including hybrid algorithms combining several different types). While `RxInfer` implements several algorithms to cater to different computational needs and scenarios, the core message-passing algorithms that form the foundation of our inference capabilities are:

- [Belief Propagation](https://en.wikipedia.org/wiki/Belief_propagation)
- [Variational Message Passing](https://en.wikipedia.org/wiki/Variational_message_passing)

Whereas belief propagation computes exact inference for the random variables of interest, the variational message passing (VMP) is an approximation method that can be applied to a larger range of models.

The inference engine itself isn't aware of different algorithm types and simply does message passing between nodes. However, during the model specification stage user may specify different factorisation constraints around factor nodes with the help of the [`@constraints`](@ref user-guide-constraints-specification) macro. Different factorisation constraints lead to different message passing update rules. See more documentation about constraints specification in the corresponding [section](@ref user-guide-constraints-specification).

## [Automatic inference specification](@id user-guide-inference-execution-automatic-specification)

`RxInfer` exports the [`infer`](@ref) function to quickly run and test your model with both static and asynchronous (real-time) datasets. See more information about the [`infer`](@ref) function on the separate documentation section:

- [Static Inference](@ref manual-static-inference)
- [Streamlined Inference](@ref manual-online-inference)

```@docs
infer
```

#### Note on NamedTuples

When passing `NamedTuple` as a value for some argument, make sure you use a trailing comma for `NamedTuple`s with a single entry. The reason is that Julia treats `returnvars = (x = KeepLast())` and `returnvars = (x = KeepLast(), )` expressions differently. This first expression creates (or **overwrites!**) new local/global variable named `x` with contents `KeepLast()`. The second expression (note trailing comma) creates `NamedTuple` with `x` as a key and `KeepLast()` as a value assigned for this key.

```@example note-named-tuples
using RxInfer #hide
(x = KeepLast()) # defines a variable `x` with the value `KeepLast()`
```

```@example note-named-tuples
(x = KeepLast(), ) # defines a NamedTuple with `x` as one of the keys and value `KeepLast()`
```

- ### `model`

Also read the [Model Specification](@ref user-guide-model-specification) section.

The `model` argument accepts a model specification as its input. The easiest way to create the model is to use the [`@model`](@ref user-guide-model-specification) macro. 
For example:

```@example inference-overview-model-keyword
using RxInfer #hide

@model function beta_bernoulli(y, a, b)
    x  ~ Beta(a, b)
    y .~ Bernoulli(x)
end

result = infer(
    model = beta_bernoulli(a = 1, b = 1),
    data  = (y = [ true, false, false ], )
)

result.posteriors[:x]
```

The structure of this model:

```@example inference-overview-model-keyword
result.model.structure
```

!!! note
    The `model` keyword argument does not accept a [`ProbabilisticModel`](@ref) instance as a value, as it needs to inject `constraints` and `algorithm` during the inference procedure.

- ### `data`

Either `data` or `datastream` keyword argument are required. 
Specifying both `data` and `datastream` is not supported and will result in an error. 

!!! note 
    The behavior of the `data` keyword argument depends on the inference setting ([batch](@ref manual-static-inference) or [streamline](@ref manual-online-inference)).

The `data` keyword argument must be a `NamedTuple` (or `Dict`) where keys (of `Symbol` type) correspond to some arguments defined in the model specification. 
For example, if a model defines `y` in its argument list 
```@example inference-overview-data-keyword
using RxInfer #hide
@model function beta_bernoulli(y, a, b)
    x  ~ Beta(a, b)
    y .~ Bernoulli(x)
end
```
and you want to condition on this argument, then the `data` field must have an `:y` key (of `Symbol` type) which holds the data. 
The values in the `data` must have the exact same shape as its corresponding variable container. E.g. in the example above `y` is being used in the broadcasting 
operation, thus it must be a collection of values. The `a` and `b` arguments, however, could be just single numbers:
```@example inference-overview-data-keyword
result = infer(
    model = beta_bernoulli(),
    data  = (y = [ true, false, false ], a = 1, b = 1)
)

result.posteriors[:x]
```

The structure of this model:

```@example inference-overview-data-keyword
result.model.structure
```

- ### `datastream`

Also read the [Streamlined Inference](@ref manual-online-inference) section.

The `datastream` keyword argument must be an observable that supports `subscribe!` and `unsubscribe!` functions (e.g., streams from the `Rocket.jl` package).
The elements of the observable must be of type `NamedTuple` where keys (of `Symbol` type) correspond to input arguments defined in the model specification, except for those which are listed in the [`@autoupdates`](@ref) specification. 
For example, if a model defines `y` as its argument (which is not part of the [`@autoupdates`](@ref) specification) the named tuple from the observable must have an `:y` key (of `Symbol` type). The values in the named tuple must have the exact same shape as the corresponding variable container.

- ### `initialization`

Also read the [Initialization](@ref initialization) section.

For specific types of inference algorithms, such as variational message passing, it might be required to initialize (some of) the marginals before running the inference procedure in order to break the dependency loop. If this is not done, the inference algorithm will not be executed due to the lack of information and message and/or marginals will not be updated. In order to specify these initial marginals and messages, you can use the `initialization` argument in combination with the [`@initialization`](@ref) macro, such as
```@example inference-overview-init-keyword
using RxInfer #hide
init = @initialization begin
    # initialize the marginal distribution of x as a vague Normal distribution
    # if x is a vector, then it simply uses the same value for all elements
    # However, it is also possible to provide a vector of distributions to set each element individually 
    q(x) = vague(NormalMeanPrecision)
end
```

`initialization` also accepts a strategy that initializes the variables a specification leaves out, such as [`FromPriors`](@ref), which initializes each variable from its prior; see [Initialization from priors](@ref initialization-from-priors).

- ### `fallback`

Also read the [Universal inference](@ref inference-undefinedrules-universal) section.

The `fallback` keyword takes a scheme that approximates the messages wherever the model has no exact rules, so no rules, approximation methods or initialization need to be written. The schemes are:

- `LocalLaplace()`, the Laplace approximation of each belief separately, which is the cheapest;
- `LaplacePropagation()` and `ExpectationPropagation()`, cavity propagation: each message without a closed form is approximated once, in the context of the rest of the variable's belief, which suits nonlinear state-space models;
- `NaturalGradientPropagation()`, natural-gradient propagation: each edge keeps a site in the variable's own family, such as a Gaussian, a Gamma or a Beta, and the sites move by damped natural-gradient steps towards the variational optimum over that family.

A scheme sets the rule fallback, the default form constraint of every random variable, the expectation backend, the initialization strategy ([`FromPriors`](@ref)) and, for the schemes with sites, the site policy. Values given in `options` or `initialization` take precedence. Nodes with rules still use them, so a conjugate model under belief propagation gives the same result as without the keyword. Under a variational factorisation, the initialization from the priors and, for the schemes with sites, their schedule change the iterates but not the fixed point. [Choosing a scheme](@ref inference-undefinedrules-schemes) compares the schemes.

- ### `algorithm`

Also read the [Algorithm specification](@ref user-guide-algorithm-specification) section.

Every rule of a node belongs to an [algorithm](@extref MessagePassingRulesBase glossary-algorithm), which selects the rules that run and carries their parameters. Most nodes run under the default algorithm, and need nothing. Some need a choice, such as the approximation method of a deterministic node or the order of an autoregressive node. The `algorithm` argument accepts an [`@algorithm`](@ref) specification, which gives algorithms to the nodes of the model by their function and variables:

```@example inference-overview-algorithm-keyword
using RxInfer #hide
@model function nonlinear_model(y)
    x ~ Normal(mean = 0.0, variance = 1.0)
    z := exp(x)
    y ~ Normal(mean = z, variance = 0.1)
end

result = infer(
    model     = nonlinear_model(),
    data      = (y = 2.0,),
    algorithm = @algorithm(exp() -> DeltaApproximation(method = Linearization())),
)

result.posteriors[:x]
```

The structure of this model, with the algorithm of the node `exp` as a tag. `visualize_model` takes the keyword `algorithm` too, see [Algorithms and form constraints in the picture](@ref user-guide-model-specification-visualization-tags):

```@example inference-overview-algorithm-keyword
result.model.structure
```

A single node can also take its algorithm in the model, as `z := exp(x) where { algorithm = ... }`. The `meta` argument is the old name of `algorithm`, and it still works with a deprecation warning.

- ### `returnvars`

`returnvars` specifies latent variables of interest and their posterior updates. Its behavior depends on the inference type: streamline or batch.

**Batch inference:**

- Accepts a `NamedTuple` or `Dict` of return variable specifications.
- Two specifications available: `KeepLast` (saves the last update) and `KeepEach` (saves all updates).
- When `iterations` is set, returns every update for each iteration (equivalent to `KeepEach()`); if `nothing`, saves the last update (equivalent to `KeepLast()`).
- Use `iterations = 1` to force `KeepEach()` for a single iteration or set `returnvars = KeepEach()` manually.

```@example inference-overview-returnvars
using RxInfer #hide
@model function normal_gamma(y)
    x ~ Normal(mean = 0.0, variance = 10.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    y .~ Normal(mean = x, precision = τ)
end

result = infer(
    model          = normal_gamma(),
    data           = (y = [0.9, 1.1, 1.3, 0.8, 1.0],),
    constraints    = MeanField(),
    initialization = @initialization(q(τ) = Gamma(1.0, 1.0)),
    iterations     = 5,
    returnvars     = (
        x = KeepLast(),
        τ = KeepEach()
    )
)

result.posteriors[:τ]
```

The structure of this model:

```@example inference-overview-returnvars
result.model.structure
```

Shortcut for setting the same option for all variables:

```@example inference-overview-returnvars
result = infer(
    model          = normal_gamma(),
    data           = (y = [0.9, 1.1, 1.3, 0.8, 1.0],),
    constraints    = MeanField(),
    initialization = @initialization(q(τ) = Gamma(1.0, 1.0)),
    iterations     = 5,
    returnvars     = KeepLast()  # or KeepEach()
)

result.posteriors[:τ]
```

**Streamline inference:**

- For each symbol in `returnvars`, `infer` creates an observable stream of posterior updates.
- Agents can subscribe to these updates using the `Rocket.jl` package.

```@example inference-overview-streaming
using RxInfer #hide
@model function gaussian_filter(y, x_mean, x_var)
    x ~ Normal(mean = x_mean, variance = x_var)
    y ~ Normal(mean = x, variance = 1.0)
end

my_autoupdates = @autoupdates begin
    x_mean, x_var = mean_var(q(x))
end

datastream   = RecentSubject(Float64)
observations = labeled(Val((:y,)), combineLatest(datastream))

engine = infer(
    model          = gaussian_filter(),
    datastream     = observations,
    autoupdates    = my_autoupdates,
    initialization = @initialization(q(x) = NormalMeanVariance(0.0, 10.0)),
    returnvars     = (:x,),
    autostart      = false
)
```

The structure of this model:

```@example inference-overview-streaming
engine.model.structure
```

```@docs
KeepLast
KeepEach
```

- ### `predictvars`

`predictvars` specifies the variables which should be predicted.
Similar to `returnvars`, `predictvars` accepts a `NamedTuple` or `Dict`. There are two specifications:
- `KeepLast`: saves the last update for a variable, ignoring any intermediate results during iterations
- `KeepEach`: saves all updates for a variable for all iterations

```@example inference-overview-returnvars
result = infer(
    model          = normal_gamma(),
    data           = (y = [0.9, 1.1, 1.3, 0.8, missing],),
    constraints    = MeanField(),
    initialization = @initialization(q(τ) = Gamma(1.0, 1.0)),
    iterations     = 5,
    predictvars    = (y = KeepLast(),)
)

result.predictions[:y][end]
```

!!! note
    The `predictvars` argument is exclusive for batch setting.

- ### `historyvars`

Also read the [Keeping the history of posteriors](@ref manual-online-inference-history).

`historyvars` specifies the variables of interests and the amount of information to keep in history about the posterior updates when performing streamline inference. The specification is similar to the `returnvars` when applied in batch setting.
The `historyvars` requires `keephistory` to be greater than zero.

`historyvars` accepts a `NamedTuple` or `Dict` or return var specification. There are two specifications:
- `KeepLast`: saves the last update for a variable, ignoring any intermediate results during iterations
- `KeepEach`: saves all updates for a variable for all iterations

```@example inference-overview-streaming
engine = infer(
    model          = gaussian_filter(),
    datastream     = observations,
    autoupdates    = my_autoupdates,
    initialization = @initialization(q(x) = NormalMeanVariance(0.0, 10.0)),
    historyvars    = (
        x = KeepLast(),
    ),
    keephistory    = 10
)

for y in (0.9, 1.1, 1.3)
    next!(datastream, y)
end

engine.history[:x]
```

It is also possible to set either `historyvars = KeepLast()` or `historyvars = KeepEach()` that acts as an alias and sets the given option for __all__ random variables in the model.

```@example inference-overview-streaming
RxInfer.stop(engine) #hide
engine = infer(
    model          = gaussian_filter(),
    datastream     = observations,
    autoupdates    = my_autoupdates,
    initialization = @initialization(q(x) = NormalMeanVariance(0.0, 10.0)),
    historyvars    = KeepLast(),
    keephistory    = 10
)
RxInfer.stop(engine) #hide
nothing #hide
```

- ### `keephistory`

Specifies the buffer size for the updates history both for the `historyvars` and the `free_energy` buffers in streamline inference.

!!! note
    The `historyvars` and `keephistory` arguments are exclusive for streamlined setting.

- ### `iterations`

Specifies the number of variational (or loopy belief propagation) iterations. By default set to `nothing`, which is equivalent of doing 1 iteration. However, if set explicitly to `1` the default setting for `returnvars` changes from `KeepLast` to `KeepEach`.

See [Early stopping](@ref manual-inference-early-stopping) for an opt-in callback example that implements early stopping criterion.

- ### `free_energy`

**Batch inference:**

Specifies if the `infer` function should return Bethe Free Energy (BFE) values.

- Optionally accepts a floating-point type (e.g., `Float64`) for improved BFE computation performance, but restricts the use of automatic differentiation packages.

**Streamline inference:**

Specifies if the `infer` function should create an observable stream of Bethe Free Energy (BFE) values, computed at each VMP iteration.

- When `free_energy = true` and `keephistory > 0`, additional fields are exposed in the engine for accessing the history of BFE updates.
  - `engine.free_energy_history`: Averaged BFE history over VMP iterations.
  - `engine.free_energy_final_only_history`: BFE history of values computed in the last VMP iterations for each observation.
  - `engine.free_energy_raw_history`: Raw BFE history.


- ### `free_energy_diagnostics`

This settings specifies either a single or a tuple of diagnostic checks for Bethe Free Energy values stream. By default checks for `NaN`s and `Inf`s. 
See also [`RxInfer.ObjectiveDiagnosticCheckNaNs`](@ref) and [`RxInfer.ObjectiveDiagnosticCheckInfs`](@ref).
Pass `nothing` to disable any checks.

- ### `options`

```@docs
RxInfer.ReactiveMPInferenceOptions
```

`stream_postprocessors = ReactiveMP.DampingPostprocessor(β)` damps the messages of every node. Each new message is mixed with the previous message on its edge in natural parameters, with weight `β` for the previous message and `1 - β` for the new one. Damping does not change the fixed point of the iterations, but it takes smaller steps towards it, which can make an oscillating schedule converge:

```@example inference-overview-damping
using RxInfer, StableRNGs #hide
@model function iid_normal(y)
    μ ~ NormalMeanVariance(0.0, 100.0)
    τ ~ GammaShapeRate(1.0, 1.0)
    y .~ NormalMeanPrecision(μ, τ)
end

result = infer(
    model          = iid_normal(),
    data           = (y = randn(StableRNG(1), 20) .+ 1.5,),
    constraints    = @constraints(begin q(μ, τ) = q(μ)q(τ) end),
    initialization = @initialization(begin q(τ) = GammaShapeRate(1.0, 1.0) end),
    iterations     = 50,
    options        = (stream_postprocessors = ReactiveMP.DampingPostprocessor(0.5),),
)
mean(last(result.posteriors[:μ]))
```

The structure of this model:

```@example inference-overview-damping
result.model.structure
```

- ### `catch_exception`

The `catch_exception` keyword argument specifies whether exceptions during the batch inference procedure should be caught in the `error` field of the 
result. By default, if exception occurs during the inference procedure the result will be lost. Set `catch_exception = true` to obtain partial result 
for the inference in case if an exception occurs. Use [`RxInfer.issuccess`](@ref) and [`RxInfer.iserror`](@ref) function to check if the inference completed successfully or failed.
If an error occurs, the `error` field will store a tuple, where first element is the exception itself and the second element is the caught `backtrace`. Use the `stacktrace` function 
with the `backtrace` as an argument to recover the stacktrace of the error. Use `Base.showerror` function to display
the error.

```@docs
RxInfer.issuccess
RxInfer.iserror
```

- ### `callbacks`

The inference function and underlying reactive message passing procedure both have their own lifecycle. The user is free to provide some (or none) of the callbacks to inject extra logic during the inference procedure. Callbacks can be a `NamedTuple`, `Dict`, or any custom structure that implements `ReactiveMP.handle_event`. For example:

```@example inference-overview-callbacks
using RxInfer #hide
@model function beta_bernoulli(y)
    x ~ Beta(1.0, 1.0)
    y .~ Bernoulli(x)
end

result = infer(
    model     = beta_bernoulli(),
    data      = (y = [true, false, true],),
    callbacks = (
        on_marginal_update = (event) -> println("$(event.variable_name) has been updated: $(event.update)"),
        after_inference    = (event) -> println("Inference has been completed")
    )
)
nothing #hide
```

The structure of this model:

```@example inference-overview-callbacks
result.model.structure
```

For the full list of available events, supported callback types, model metadata, and built-in callback handlers, see the [Callbacks](@ref manual-inference-callbacks) section.
See also [Early stopping](@ref manual-inference-early-stopping) and [Benchmark callbacks](@ref manual-inference-benchmark-callbacks).

- ### `annotations`

Sets a tuple of annotation processors that attach extra information to messages and marginals during inference, such as `InputArgumentsAnnotations()`. When annotations are enabled, the inference results preserve the `Marginal` wrapper type so that annotation data remains accessible via `ReactiveMP.getannotations`. See `ReactiveMP.jl` documentation for available annotation types and how to implement custom annotation processors.

Automatically changes the default value of the `postprocess` argument to `NoopPostprocess`.

- ### `logscales`

`logscales = true` makes messages and marginals carry log scales: the log of the constant each rule's result leaves out, where the rule can compute it, combined through every product of messages. The `Mixture` node needs them, and in a model inferred exactly by belief propagation a posterior's log scale, `getlogscale(result.posteriors[:x])`, is the log evidence of the data, which is useful for Bayes factors and model comparison. Where a log scale cannot be computed, for instance after a variational rule, it is a `ReactiveMP.UndefinedLogScale` that says why. It can also be given as `options = (logscales = true,)`.

Automatically changes the default value of the `postprocess` argument to `NoopPostprocess`, so the results keep the `Marginal` wrapper that carries the log scale.

- ### `report`

`report = true` records an [`InferenceReport`](@ref) of the inference, available as `result.report`, or as `engine.model.metadata[:report]` for streaming inference. The section `result.report.approximations` says which posteriors were approximated and how, which nodes used exact rules and which used the rule fallback, and which parts are likely to be inaccurate ([`RxInfer.diagnostics`](@ref)). The section `result.report.timings` shows where the time went. The report is collected from the events of the engine. It is off by default, and then these events are not created. `report = (:approximations,)` selects the sections to record. See [What was approximated: the inference report](@ref user-guide-inference-report).

- ### `postprocess`

Also read the [Inference results postprocessing](@ref user-guide-inference-postprocess) section.

The `postprocess` keyword argument controls whether the inference results must be modified in some way before exiting the `inference` function.
By default, the inference function removes the `Marginal` wrapper type from the results.
Change this setting to `NoopPostprocess` if you would like to keep the `Marginal` wrapper type.
If the `annotations` or `logscales` argument has been used, automatically changes the default strategy value to `NoopPostprocess`.

- ### Error hints

By default, RxInfer provides helpful error hints when an error occurs during inference.
This, for example, includes links to relevant documentation, common solutions and troubleshooting steps, information about where to get help, and suggestions for providing good bug reports.

Use [`RxInfer.disable_inference_error_hint!`](@ref) to disable error hints or [`RxInfer.enable_inference_error_hint!`](@ref) to enable them. Note that the change requires a Julia session restart to take effect.

```@docs
RxInfer.disable_inference_error_hint!
RxInfer.enable_inference_error_hint!
```

## Where to go next?

Read more explanation about the other keyword arguments in the [Streamlined (online) inference](@ref manual-online-inference) section or check out the [Static Inference](@ref manual-static-inference) section or check some more advanced [examples](https://examples.rxinfer.com/).
