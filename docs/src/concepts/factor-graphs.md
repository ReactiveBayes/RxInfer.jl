# [Factor Graphs](@id concepts-factor-graphs)

A **factor graph** shows how a joint probability distribution factorises into smaller functions. `RxInfer` compiles every `@model` you write into such a graph and performs [Bayesian inference](@ref concepts-bayesian-inference) by exchanging messages along its edges. This page explains what a factor graph is, and how the code of a model corresponds to one.

## [Why factorise?](@id concepts-factor-graphs-why)

A generative model defines a joint distribution over all variables. For any non-trivial problem this joint is huge, and manipulating it directly is intractable. Fortunately, real models have *structure*: each local relationship (a prior, a likelihood, a transition, a deterministic equation) usually involves only a handful of variables. Writing the joint as a product of these local pieces,

```math
p(x_1, x_2, \dots, x_n) = \prod_{a} f_a(\mathbf{x}_a)\,,
```

exposes that structure. Every factor ``f_a`` depends on only a small subset ``\mathbf{x}_a`` of the variables, so each step of [message passing](@ref concepts-message-passing) is a small computation.

## [Anatomy of a factor graph](@id concepts-factor-graphs-anatomy)

A factor graph is **bipartite**: it has two kinds of nodes, and edges only run between the two kinds.

- **Variable nodes** ``\bigcirc``: one per random quantity in the model. They can be *latent* (to be inferred), *observed* (conditioned on data) or *constant* (fixed hyperparameters).
- **Factor nodes** ``\blacksquare``: one per local function in the factorisation. They can be *stochastic* (a [probability distribution](@ref concepts-probability-distributions) such as a `Normal` or `Gamma`) or *deterministic* (a functional relationship such as `z = x + y`).

An edge connects a factor to every variable it depends on. During inference, messages go along these edges. A message is a probability distribution (up to a constant).

This is the factor graph of a small model for the tosses of a coin:

```@example concepts-factor-graphs
using RxInfer

@model function coin(y)
    θ ~ Beta(1, 1)
    y ~ Bernoulli(θ)
end

visualize_model(coin() | (y = 1.0,))
```

The rectangles are the factor nodes: the `Beta` prior and the `Bernoulli` likelihood. The rounded nodes are the variables. The two factors are connected through the shared variable ``\theta``. The variable ``y`` is gray because it is observed: its value is fixed to the data. The constants of a factor, such as the parameters of the prior, are written inside the factor.

You can move the picture, zoom, and point at a node to see its connections. See [Model structure visualization](@ref user-guide-model-specification-visualization) for the other ways to show a model.

## [From `@model` code to a factor graph](@id concepts-factor-graphs-spec)

`RxInfer` does not ask you to build this graph by hand. Instead, you describe the model in idiomatic Julia and [`GraphPPL.jl`](https://github.com/ReactiveBayes/GraphPPL.jl) converts it into a factor graph for you. The specification language is intentionally small:

```@example concepts-factor-graphs
@model function state_space_model(y, variance)
    x[1] ~ Normal(mean = 0.0, variance = 100.0)   # prior factor
    y[1] ~ Normal(mean = x[1], variance = variance)
    for i in 2:length(y)
        x[i] ~ Normal(mean = x[i-1], variance = 1.0) # transition factor
        y[i] ~ Normal(mean = x[i],   variance = variance) # likelihood factor
    end
end

visualize_model(state_space_model(variance = 1.0) | (y = rand(10),))
```

The box is the loop. The picture shows one step of it, and the dashed arrows show that `x[i - 1]` is the state of the step before.

Each piece of syntax has a precise graph-level meaning:

- `x ~ Distribution(...)` introduces a **stochastic factor** connected to `x` and to the variables appearing in its arguments.
- `z := f(x, y)` (or `z ~ f(x, y)` for random `z`) introduces a **deterministic factor** enforcing `z = f(x, y)`. See [`:=` vs `=`](@ref usage-colon-equality) for why this distinction matters.
- `x .~ Distribution(...)` broadcasts the factor over a collection, for example for independent observations.
- Regular Julia control flow (`for`, `if`, comprehensions) is evaluated at graph-construction time and unrolls into multiple factor nodes.
- Model arguments can be turned into observations via the `|` conditioning operator, e.g. `model | (y = data,)`.

The [Model Specification](@ref user-guide-model-specification) manual has the full reference, with indexing, anonymous nodes, broadcasting, and visualization. The [Getting started](@ref user-guide-getting-started) guide builds a complete model step by step.

!!! tip
    Each execution of a `~` statement creates one factor node: a statement in a loop or with `.~` creates one node for each element. A nested call creates its own node, and a submodel creates all the nodes of its body. This explains the size of the graph, and why certain [constraints](@ref concepts-constraints-specification) or [initialisations](@ref initialization) are required.

## [Trees, loops, and what they imply](@id concepts-factor-graphs-topology)

The *topology* of the graph determines what kind of inference is possible:

- **Tree-structured graphs** (no cycles) admit *exact* inference with belief propagation: one forward-backward sweep gives the true marginal posteriors.
- **Graphs with loops** require approximate inference, typically via **loopy belief propagation** or **variational message passing**. RxInfer supports both, see [Message Passing](@ref concepts-message-passing) and [Variational Inference](@ref concepts-variational-inference).

[`check_loops`](@ref) tells which kind you have. In a chain, there is one path between each pair of variables:

```@example concepts-factor-graphs
@model function chain(y)
    a ~ Normal(mean = 0.0, variance = 1.0)
    b ~ Normal(mean = a, variance = 1.0)
    y ~ Normal(mean = b, variance = 1.0)
end

check_loops(model = chain(), data = (y = 1.0,))
```

Here, two paths go from `a` to `y`, one through `b` and one through `c`:

```@example concepts-factor-graphs
@model function two_paths(y)
    a ~ Normal(mean = 0.0, variance = 1.0)
    b ~ Normal(mean = a, variance = 1.0)
    c ~ Normal(mean = a, variance = 1.0)
    y ~ Normal(mean = b + c, variance = 1.0)
end

check_loops(model = two_paths(), data = (y = 1.0,))
```

Such a model needs an initial value to start. The [Initialization](@ref initialization) guide works through an example.

You do not choose the algorithm explicitly: RxInfer inspects the graph and [dispatches](@ref what-is-a-rule) to the appropriate local update rule on every edge.

## [Why this representation pays off](@id concepts-factor-graphs-payoff)

Representing a model as a factor graph buys you three things at once:

1. **Scalability** : the cost of an update depends on the size of one factor and not on the size of the model.
2. **Modularity** : a factor can be added or replaced without a change to the rest of the model.
3. **Automatic algorithm selection** : RxInfer selects the rule for each message from the types of the nodes and of the incoming messages, and from the constraints.

## [For deeper understanding](@id concepts-factor-graphs-deeper)

- **[GraphPPL.jl](https://reactivebayes.github.io/GraphPPL.jl/stable/)**: the model specification front-end and graph construction engine.
- **[ReactiveMP.jl](https://reactivebayes.github.io/ReactiveMP.jl/stable/)**: the low-level factor graph and message passing back-end.
- **[The Factor Graph Approach to Model-Based Signal Processing](https://ieeexplore.ieee.org/document/4282128/)**: Loeliger et al., the canonical introduction to Forney factor graphs.
- **[Factor Graphs and the Sum-Product Algorithm](https://ieeexplore.ieee.org/document/910572)**: Kschischang, Frey and Loeliger (2001).
- **[RxInfer Examples](https://examples.rxinfer.com/)** : notebooks with models and their pictures.
