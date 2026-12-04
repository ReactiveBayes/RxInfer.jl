# Changelog

All notable changes to RxInfer.jl will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [Unreleased]

## [6.2.9] - Unreleased fork

### Added
- The LogDensityProblems adapter accepts multivariate variables, such as
  `β ~ MvNormalMeanScalePrecision(zeros(K), 1.0)`, and array data and constants.
  A multivariate variable takes as many coordinates as its distribution's length
  and reaches its nodes as one vector, so `X * β`, `dot(X[i, :], β)`, `mean(c)`,
  `vcat(b)` and `getindex(eta, i)` evaluate with RxInfer's own node functions.
- Large graphs with array-valued nodes run as compact loops. Each array result is
  computed once per call, and the nodes that index it read the same array.
- `logdensity_model(...; evaluation = :traced)` chooses how much is done beyond
  calling each node's function: `:traced` (the default, as before), `:fused`
  (no factor tracing) or `:nodes` (no tracing and no composed chains).

### Fixed
- Ordinary Enzyme Reverse differentiates graphs whose loops form 32 or more
  batches, such as a regression with several indicator covariates; the batches
  now run as straight-line code.
- `vcat` of many scalar variables, as in a regularized horseshoe's coefficients,
  is filled in one loop, so its compiled gradient no longer grows with the
  number of elements.

## [6.2.8] - Unreleased fork

### Added
- Array parameters may use native `TransformVariables.UnitSimplex(K)` block
  coordinates. The adapter expands K-1 unconstrained inputs into K scalar graph
  values and adds one block Jacobian, while retaining elementwise scalar
  transforms on other parameters. K=1 consumes no input coordinates.

## [6.2.7] - Unreleased fork

### Added
- The LogDensityProblems adapter supports native univariate `MixtureModel`
  factors with nested component constructors and probability vectors. Component
  declarations are marginalized by the native distribution, without introducing
  sampled component variables or extra prior terms. Continuous mixture outputs
  and discrete observations retain ordinary Enzyme differentiation.

## [6.2.6] - Unreleased fork

### Fixed
- The normal package test runner now includes the batched log-density, native
  factor, and coordinate-transform regression suites.
- Load the direct TransformVariables dependency with RxInfer, so package hygiene
  checks succeed before the optional LogDensityProblems extension is activated.

### Added
- `BinomialLogit(n, logitp)` supports observed binomial counts on the logit
  scale in native models. Its log density reuses stable Bernoulli-logit scores
  and the library binomial coefficient, including zero-trial and endpoint
  counts, without rounding active logits to probabilities.

### Fixed
- Chained addition and multiplication in deterministic `:=` model statements
  now use the same binary-node rewrite as `~` statements. Expressions such as
  `eta[i] := beta * x1[i] * x2[i]` no longer fail with an input-interface count
  error during graph construction.

## [6.2.5] - Unreleased fork

### Fixed
- Nested shared expressions in compact log-density kernels now hoist scalar
  values into local variables while retaining column descriptors in the prepared
  model. Ordinary Enzyme reverse differentiation no longer constructs mixed
  active and constant objects in these expressions. A native changepoint
  regression checks the density and gradient against an independent formula.

## [6.2.4] - Unreleased fork

### Added
- The LogDensityProblems adapter accepts scalar TransformVariables transforms,
  including bounded intervals and shifted positive or negative supports, with
  their log Jacobians. Array parameters apply the transform elementwise.
- Compact models group coordinate transforms by type, with runtime parameter
  indices and bounds. Natural model factors and ordinary Enzyme differentiation
  remain the density and gradient paths.

## [6.2.3] - Unreleased fork

### Changed
- The exact-density backend compiles repeated scalar graph operations into compact
  loops, keeping observation indices and values in runtime arrays. It shares pure
  arithmetic, fuses single-use intermediates, and reduces factor scores directly.
- Preparation can trace the existing native factors' arithmetic to share work such
  as a Gaussian likelihood's log variance across observations. Unsupported factor
  operations or symbolic control flow retain the original factor call. Custom
  deterministic nodes retain the typed straight-line evaluator.
- Added analytic density/ordinary Enzyme gradient checks for large Gaussian and
  logistic models, duplicate-factor multiplicity, tracing rollback, data ownership,
  transform extremes, and typed custom-node fallback. No model-specific density or
  derivative implementation is introduced.

## [6.2.2] - Unreleased fork

### Added
- The exact-density backend accepts observed discrete univariate factors and
  native `Uninformative()` factors. Discrete latent variables remain unsupported;
  an uninformative factor adds no prior term, while declared parameter transforms
  still contribute their Jacobians.

## [6.2.1] - Unreleased fork

### Added
- Optional `LogDensityProblems` extension with `logdensity_model`: prepare an
  exact joint density from scalar continuous model graphs, with explicit latent
  ordering, identity/exponential transforms and their Jacobians, and compiled
  deterministic evaluation. Includes both PosteriorDB eight-schools models.

## [6.2.0] - 2026-12-01

### Added
- Universal inference: `infer(...; fallback = scheme)` approximates every node of a model that has
  no exact rules, without any rules, approximation methods or initialization written by the user.
  Nodes with rules still use them, so a conjugate model under belief propagation gives the same
  result as without the keyword. Under a variational factorisation, the scheme's initialization
  from the priors and, for the schemes with sites, their schedule change the iterates but not the
  fixed point. A scheme is a `FallbackScheme`. It sets the rule fallback, the default form constraint,
  the expectation backend, the initialization strategy and, for the schemes with sites, the site
  policy; values set explicitly in `options` take precedence. The default expectation backend is
  the set of backends registered with BayesBase in the session, collected once per call into a
  type-stable `ExpectationFirstOf`. The schemes are:
  - `LocalLaplace()`: the Laplace approximation of each belief separately, at the mode of its
    product of messages, through DeltaMessagePassingRules' `ExpectationRuleFallback` and
    `LaplaceForm`. A message for which it finds no mode, such as the message of a single
    likelihood, is left unprojected, so that exact rules downstream do not receive an
    uninformative Gaussian.
  - `LaplacePropagation()` and `ExpectationPropagation(; points, backend)`: cavity propagation.
    Every random variable keeps one site per edge: the edge's message projected against its cavity,
    which is the variable's outbound message on that edge, by Laplace's method or by moment
    matching (DeltaMessagePassingRules' `site`, `LaplaceForm` and `MomentForm`). Every belief is a
    product of sites.
    - The message of a deterministic node towards its output is projected the same way.
    - A node with several random inputs sends each of them the belief propagation message, the
      factor integrated against the messages of the other inputs, and the site of each input is
      its block of their joint projection (DeltaMessagePassingRules' `TiltedJointMessage`).
    - `backend` sets the quadrature of the projections, `GaussHermite(points)` by default;
      `SphericalRadialCubature()` uses 2d points in d dimensions.
    - An initial message `μ(x)` from `@initialization` is also the first cavity of every edge
      (`ReactiveMP.seeded_cavity`), so a variable whose edges all carry messages without a closed
      form can start. The fixed point does not depend on it.
    - A message that arrives only once, from a node whose inputs are all constants, has its site
      projected again at each iteration.
    - The new option `site_policy` takes an `RxInfer.SitePolicy`, which
      `RxInfer.fallback_site(scheme)` returns and which ReactiveMP's random variables call for each
      site. A message that arrives again unchanged, to `tol`, reuses its last site without a new
      projection.
    - The free energy is that of expectation propagation: a node without rules takes its term from
      its cavities (`BetheFreeEnergy(T; cavity = true)`), and all other terms are Bethe terms. It is
      not a bound. It is available through the stream, the histories, the callbacks and
      `StopEarlyIterationStrategy`, which computes its own value at each iteration.
  - `NaturalGradientPropagation(; alpha, beta, max_step, tol)`: natural-gradient propagation
    (Lukashchuk et al., *Information Geometry of Message Passing*). As under the cavity schemes,
    every random variable keeps one site per edge, here in the family of its cavity: a Gaussian, a
    Gamma, a Beta or another one-dimensional exponential family (DeltaMessagePassingRules'
    `NaturalGradientForm`).
    - At each sweep, the site of a raw message moves by a damped heavy-ball step towards its
      natural-gradient target, `G(q)⁻¹ Cov_q[T, ℓ]` at the variable's marginal, and the step is
      halved until the marginal is proper. The state of the step, the natural parameters and the
      velocity, is the site's outcome, which `RxInfer.NaturalGradientSitePolicy` passes from one
      sweep to the next.
    - The fixed point is a stationary point of the variational free energy over each variable's
      family. With Gaussian sites this is conjugate-computation variational inference, which gives
      the variational Gaussian of the joint for a model with one latent variable. A positive
      variable with a Gamma prior keeps a Gamma posterior.
    - A belief without sites is projected onto its variational Gaussian, `VariationalForm`, with the
      inference's backend (`RxInfer.fallback_form(scheme, backend)`).
    - With ClosedFormExpectations loaded, a target is computed in closed form wherever that
      package has one, for example for a Poisson count's message through `exp` or a log-normal
      message towards a Gamma; other targets use quadrature. ClosedFormExpectations stays optional.
    - In streaming inference, the iterations of each data update continue from the sites that the
      previous update left. The predicted state of a filter through a nonlinear transition has no
      cavity and takes one from `μ` in `@initialization`.
    - The free energy is the Bethe free energy with the average energies of the nodes without
      rules, chosen by the site policy through `RxInfer.cavity_free_energy`. It is the negative
      evidence lower bound on a Gaussian tree whose non-conjugate factors are leaves, and a
      diagnostic elsewhere.
  - The schemes are documented in "Inference without explicit message update rules", whose section
    "Universal inference" compares them.
- The inference option `default_form_constraint`: the form constraint of every random variable that
  the constraints do not cover, such as a projection, or `(q = …, μ = …)` to set the constraints of
  the marginals and the messages separately. A variable's own constraint replaces it.
- DeltaMessagePassingRules' `LaplaceForm`, `VariationalForm` and `MomentForm` can be used as form
  constraints. Each projection reports the normalizer of the product, which completes its log
  scale, and starts at the variable's last mode.
- The rule fallback also computes joint marginals and average energies (ReactiveMP 7.1). With
  `context = (expectation = backend,)`, `NodeFunctionRuleFallback()` gives a free energy for a
  mean-field node without an average energy, and it handles Delta nodes without an approximation
  method.
- Initialization strategies: `initialization` accepts a strategy as well as a specification.
  `FromPriors()` initializes every random variable that a specification leaves out from its prior,
  evaluated at the initial means of its parents, down chains and hierarchies.
  `FromPriors(@initialization …)` applies the block first. A package can add its own strategy with
  `RxInfer.InitializationStrategy` and `RxInfer.initial_marginal`.
- The inference report, `infer(...; report = true)` and `result.report`: an `InferenceReport` with
  two sections. It is off by default, and then the events it needs are not created.
  - `result.report.approximations`, an `ApproximationsReport`, is organized by posterior. For each
    approximated posterior it shows how the posterior was projected (Laplace's method, the
    variational Gaussian, moment matching, a `ProjectedTo` projection, or sites under a cavity
    scheme or natural-gradient propagation, with the steps that have not settled) and which node
    instances' messages formed it, by an exact rule or by the rule fallback, with their expectation
    backends. Node instances are named as the model writes them (`y[1:8] ~ LogisticBernoulli(x)`)
    and folded by shape. A fallback joint computed from a member's message and the node's own rule
    is shown as "closed form".
  - `RxInfer.diagnostics(report)` returns `ReportDiagnostic`s for the parts most likely to be
    inaccurate, such as a projection or a site that did not converge, or a fallback that averages
    over a message under belief propagation.
  - `result.report.timings`, a `TimingsReport`, shows where the time went, as exclusive times per
    kind of work and per node.
  - `report_tables` returns the tables as `ReportTable`s, which print as aligned text, or through
    PrettyTables.jl when it is loaded.
  - With ExponentialFamilyProjection loaded, a `ProjectedTo` constraint whose strategy is an
    `ExpectationStrategy` reports the evidence lower bound of its projection, computed with the
    strategy's own expectation backend when the report or a log scale asks for it. This is
    `ReactiveMP.constrain_form_logscale(::ProjectedTo, …)`, so the bound also completes the log
    scale of a product the projection normalises.
  - `RxInfer.depends_on_approximation(report, key)` tells a posterior that exact rules computed
    from approximated messages, which the summary lists apart from the exact ones.
  - A manual page, "What was approximated: the inference report".
- The callbacks `before_site_computation` and `after_site_computation`, for ReactiveMP's site
  events in cavity propagation, in batch and streaming inference.
- Streaming inference reports each free-energy value to the `OnFreeEnergyUpdateEvent` callbacks,
  as batch inference does, once per value however many subscribers the engine's `free_energy`
  stream has.
- Damping with `options = (stream_postprocessors = ReactiveMP.DampingPostprocessor(β),)` is
  documented in the inference overview.
- The hints for a missing rule and for variables that are never updated mention
  `fallback = LocalLaplace()` and `initialization = FromPriors()`.

### Deprecated
- DeltaMessagePassingRules' `CVIProjection`, which RxInfer reexports, warns that it is deprecated
  in favour of `fallback = NaturalGradientPropagation()`, which has the same fixed point.

### Changed
- `FallbackScheme`, `SitePolicy`, `NaturalGradientSitePolicy`, `fallback_site`,
  `cavity_free_energy`, `diagnostics`, `depends_on_approximation`, `InitializationStrategy`,
  `initial_marginal` and `with_specification` are declared public, with Compat, a new dependency.
- A `rulefallback` given in `options` whose energy is not the one the free energy under the site
  policy takes is an error when the free energy is computed, rather than a silently wrong value.
- Requires ReactiveMP 7.1, MessagePassingRulesBase 1.2, DeltaMessagePassingRules 1.1,
  StandardMessagePassingRules 1.1 and BayesBase 1.7, and ExponentialFamilyProjection 3.5 when it is
  loaded.
- The contributing guidelines no longer say that `make test` takes ReactiveMP from a local
  checkout: they say how to test against one, and give `test_args` examples that match the test
  files.

### Fixed
- With `THROW_ON_INFERENCE_ERROR_HINT=true`, as on CI, a displayed inference error hint raises
  "Inference error hint has been displayed." rather than a `MethodError`: the call reached the
  caught exception, which shadowed `error` inside `inference_process_error`.

## [6.1.3] - 2026-11-04

### Fixed
- Import Rocket's `tap` explicitly so RxInfer loads on Julia 1.14, which exports a `Base.tap` that makes the bare name ambiguous.

## [6.1.2] - 2026-11-03

### Fixed
- Make the custom postprocessing docs example and the postprocessing and initialization tests independent of how Distributions prints distributions, which changed in Distributions v0.25.133.

## [6.1.1] - 2026-10-23

### Fixed
- Allow models with nodes with variable number of interfaces to compile with Reactant.

### Changed
- The benchmark in `benchmarks/` runs on RxInfer 6.1, Julia 1.13 and Turing 0.49 (its samples are a FlexiChains chain), and the README's figures are regenerated from it, on the Apple M4 Max the previous figures came from.

## [6.1.0] - 2026-10-20

### Added
- An algorithm can name variables of the model, `x[t] ~ DiscreteTransition(x[t - 1], A, u[t], θ) where { algorithm = Planning(control = u[t]) }`: RxInfer resolves them to the keys of the node's interfaces the variables connect to, `(:T, 1)` here, before the node runs, with `RxInfer.resolve_variables(algorithm, interface)`, which such an algorithm extends. The default returns the algorithm unchanged. Only the variables of the model are resolved, and any other value reaches the algorithm as it is: a key given explicitly, which is how an algorithm from `@algorithm` names the interfaces, since it is evaluated outside the model, or a value such as `u[t]` after `u[t] = 1.0`. The activation and the free energy read the resolved algorithm, and a variable the node is not connected to is an error. The *Algorithm specification* manual has a section on it.

## [6.0.2] - 2026-10-20

### Changed
- RxInfer accepts HTTP 2 (`[compat]` `"1.10, 2"`), which the telemetry uses to send its requests (#659).
- The tests no longer depend on Coverage.jl, which nothing used and which holds HTTP below 2; CI collects coverage with `julia-processcoverage` as before.
- CI uploads coverage with `codecov/codecov-action@v7`, which runs on Node.js 24; v5 ran `actions/github-script` on the deprecated Node.js 20.

## [6.0.1] - 2026-10-19

### Fixed
- `infer` compiles with Reactant on Julia 1.10. `ReactantExt` also marks `with_option`, which reads the inference options' `fieldnames`: Reactant's rewrite of `fieldnames` on a `UnionAll` recursed there until the stack overflowed. It marks `getvarref` too, which collects the references of the model's variables: on Julia 1.10 its `map` reached Reactant's walk of Rocket's linked lists.

### Changed
- The *Reactant check* runs on Julia 1.10 as well as the latest, and `make test-reactant` develops this checkout of RxInfer instead of relying on `[sources]`, which Julia 1.10 ignores.

## [6.0.0] - 2026-10-19

RxInfer 6 runs on ReactiveMP 7, whose message passing rules live in registered rule packages declared with MessagePassingRulesBase. Models that use the nodes RxInfer loads run as before; code that defines its own nodes or rules needs porting, which ReactiveMP's [v6 → v7 migration guide](https://reactivebayes.github.io/ReactiveMP.jl/stable/migration-guides/v6-to-v7/) explains.

### Added
- `ReactantExt`, an extension on Reactant: `infer` on a model of more than one step compiles with Reactant again. Since Reactant 0.2.292 (EnzymeAD/Reactant.jl#3378) its overlays walk every field of their arguments, which throws on Rocket's linked lists (EnzymeAD/Reactant.jl#3506); the extension marks the functions that collect the model's variables, streams and results, `getvariable`, `isanonymous`, `obtain_marginal`, `obtain_prediction` and `inference_postprocess_or_missing` (now a top-level function), with `Reactant.@skip_rewrite_func`, as ReactiveMP's `ReactiveMPReactantExt` does for the engine. Its test compiles an unrolled state-space model whole; it has its own environment, `test/reactant`, run by `make test-reactant` and by the workflow *Reactant check*, apart from the test suite.
- Tracing the free energy: the callback `on_free_energy_update` (`OnFreeEnergyUpdateEvent`) and ReactiveMP's new marginal-rule and free-energy events; TensorBoard logs `free_energy` per iteration, and the trace manual has a section on it.
- The documentation runs on ReactiveMP v7: a learning path, *Messages by hand* and *Variational message passing by hand*, that computes messages with the rules RxInfer runs and compares them with `infer`; a migration guide from v5 to v6; and every page that taught ReactiveMP v6 rewritten, among them *Understanding Rules*, custom nodes, the *Algorithm specification* (the meta page renamed), Delta nodes, the sharp bits and debugging. Every example runs when the site is built, and the site links the ReactiveMP ecosystem's documentation.
- The node option `where { initial_messages = (in = d,) }`: messages on this node's own edges before inference, in place of those the node declares, the counterpart of v6's per-node `where { dependencies = RequireMessageFunctionalDependencies(in = d) }`. `@initialization μ(x) = d` sets the message on every edge of `x` instead, which changes the result of, for example, a Probit model. The error for `where { dependencies = … }` says so. It passes ReactiveMP's activation option `initial_messages`.
- The `logscales` inference option, `infer(...; logscales = true)` or `options = (logscales = true,)`: messages and marginals carry log scales, read with `getlogscale(result.posteriors[:x])`. It replaces `annotations = LogScaleAnnotations()`, and `getlogscale(getannotations(q))` becomes `getlogscale(q)`; the results keep the `Marginal` wrapper, as with annotations.
- The `diagnostics` inference option, the engine's audits of the rules a model runs (`EngineDiagnostics(; check_everything_pure, check_everything_inplace, checked_buffers)`), and `context`, the services the rules run with: `(rng = …, matrix_correction = …)`.

### Changed
- The documentation checks its external links when it is built (Documenter's `linkcheck`), except a few publishers that answer scripted requests with 403. Dead and moved links are updated.
- CI runs the tests when a pull request is opened or marked ready for review, and skips draft pull requests.
- The code is formatted with Runic instead of JuliaFormatter: `make format` formats, `make check-format` (or `make lint`) checks, and the workflow *Format* runs the check, in place of the job that opened pull requests with the formatting.
- The tests of `ManyPlus` against a chain of binary `+` (#698) compare the n-ary `+`, `+(x...)` and `a + b + c`, with the chain: ReactiveMP 7 has no `ManyPlus`, since `+` takes any number of terms.
- RxInfer accepts DomainSets 0.8 (`[compat]` `"0.5.2, 0.6, 0.7, 0.8"`), which ReactiveMP 7 no longer holds back (#637).
- RxInfer and its docs depend on the registered rule packages (1.0.0) instead of ReactiveMP's `lib/` copies, which are gone, GCVMessagePassingRules the last of them; the docs link to their published sites.
- RxInfer loads and re-exports the node packages most models use: StandardMessagePassingRules, which now holds Probit, DeltaMessagePassingRules, AutoregressiveMessagePassingRules, DiscreteTransitionMessagePassingRules, GCVMessagePassingRules, GaussianCouplingMessagePassingRules and SoftDotMessagePassingRules. ContinuousTransition, Pólya, BIFM and Flow stay in packages a model loads, so that RxInfer depends on as little as possible; the manual's *Rule packages* section lists both.
- **Optim is no longer a dependency** (breaking): the default optimiser of a `PointMassFormConstraint` on a continuous univariate variable runs Optim.jl through the extension `OptimExt`, loaded with `using Optim`. Without it, such a constraint throws an error saying to load Optim or pass `optimizer = …`; discrete point masses need nothing.
- RxInfer and its docs depend on the registered MessagePassingRulesApproximations instead of ReactiveMP's `lib/` copy, which is gone; the docs link to its published site.
- Callbacks given in `options = (callbacks = …,)` now also receive RxInfer's own events and combine with `trace`/`benchmark`, as the keyword does.
- The `PrettyTables` extension uses PrettyTables 3 (`[compat]` `"3"` instead of `"2"`). Current Reactant.jl requires PrettyTables 3, so RxInfer and Reactant could not be installed together. The benchmark statistics (`pretty_table(callbacks)`) and the session summary print as before, and a new test checks both.
- RxInfer accepts MessagePassingRulesApproximations 1 (`[compat]` `"1"`), the version it registers with.
- RxInfer and its docs depend on the registered MessagePassingRulesBase (`[compat]` `"1"`) instead of ReactiveMP's `lib/` copy, which is gone; the docs link to its published site.
- Main's 5.5.1 and 5.5.2 are merged in; their GCV regression test for issue #344 loads `GCVMessagePassingRules`, where the `GCV` node lives in v7, and passes with the same posteriors and free energy.
- The `diagnostics` option takes a `NamedTuple` of the audits to switch on, `options = (diagnostics = (check_everything_pure = true,),)`, which builds the `ReactiveMP.EngineDiagnostics`, as `context` is written; an unknown audit is an error that lists the available ones. An `EngineDiagnostics` itself is still accepted.
- A test checks that a sampling rule draws from the rng the `context` option gives: BinomialPolya under `BinomialPolyaApproximation(samples = k)` gives different posteriors under two seeds and the same under one, and without sampling the seed changes nothing.
- A test runs issue #344's model, structured VMP with four clusters and an initial message, and checks it reaches the posteriors and free energy of the same model without that message.
- A test runs a horizon of nodes with two steps of history sharing a parameter, every marginal initialised, as the Autoregressive Active Inference example has; with ReactiveMP's rules relaxing at most once it stalled.
- A node's trailing group takes its positional arguments as a tuple, so numbers among them become constants of their own: with ReactiveMP v7's `+` a group of terms, `s := a + 1.0` and `a + b + c` each build one `+` node, where a vector mixing a variable and a number was taken as one constant and left the variable unconnected.
- **RxInfer runs on ReactiveMP v7** (breaking; the v6 → v7 guide in ReactiveMP's documentation lists what changes for models). Nodes and rules come from rule packages: RxInfer re-exports ReactiveMP, MessagePassingRulesBase, MessagePassingRulesApproximations and the node packages most models use, StandardMessagePassingRules (Probit included), DeltaMessagePassingRules, AutoregressiveMessagePassingRules, DiscreteTransitionMessagePassingRules, GCVMessagePassingRules, GaussianCouplingMessagePassingRules and SoftDotMessagePassingRules; a model using ContinuousTransition, Pólya, BIFM or Flow loads its package (`using PolyaMessagePassingRules`, …). Nodes are declared with `@define_factor_node` and rules with `@define_message_update_rule` and its siblings, in place of `@node` and `@rule`.
- The `rulefallback` option takes `NodeFunctionRuleFallback()` from MessagePassingRulesBase, as before; it is consulted only where no rule matches.
- A node's **algorithm** replaces its meta: `infer(; algorithm = @algorithm(…))` and `where { algorithm = … }`. A Delta node may still be given its approximation method alone, `f() -> Linearization()`.
- **A precompile workload** (PrecompileTools): while RxInfer precompiles, it runs a belief-propagation chain, with and without `limit_stack_depth`, an iid model under mean field and a Beta–Bernoulli pair, so a first inference of those kinds takes under half a second instead of about 7 s, and of other models 40–70% less. RxInfer's own precompile takes about 12 s instead of 3. `free_energy = true` is not in it, since what it compiles depends on the model. It can be turned off with PrecompileTools' `precompile_workload` preference.
- Model creation and activation on ReactiveMP v7 cost less than on v6: the ReactiveMP plugin decides whether a node is declared, and reads its groups, once per node rather than once per edge, collects each node's interfaces into a vector of a declared element type, and builds a node's activation options through the positional constructor behind a function of the node's algorithm and postprocessor.
- `benchmark = true` costs about 2% instead of 23%: `RxInferBenchmarkCallbacks` declares the events it records with `ReactiveMP.listens`, so the engine builds no others, and is a `mutable struct`, so the engine's structures that hold it do not copy it; a `trace = (…)` filtered to some events builds only those.
- The graph getters (`getrandomvars` and the others) walk the graph once, and `infer` reads the model's top-level variables with `gettoplevelvardict`; the free energy reads the factor and variable nodes in two passes instead of five. `infer`, `batch_inference` and `streaming_inference` no longer box captured variables.

### Deprecated
- `meta`, `@meta` and `where { meta = … }`, the old names of a node's algorithm: they still work for this release, with a deprecation warning pointing to `algorithm`.

### Removed
- The page *Using RxInfer from Python* and the mentions of RxInferServer, its Python and TypeScript clients and server.rxinfer.com, from the README and the documentation: that third-party work is no longer maintained.
- The README's DeepWiki badge, and the milestones of the Active Inference Institute collaboration (the collaboration itself is still credited).
- `where { dependencies = … }`: a node declares what its rules read, and an initial message is set with `@initialization`. Using it is an error saying so.

### Fixed
- `infer` with `predictvars` given failed with `MethodError: no method matching iterate(::UnfactorizedData{…})` when a data entry not in `predictvars` was wrapped in `UnfactorizedData`; its wrapped value is now checked for missing entries, as it already was without `predictvars`.
- Checking data for missing entries no longer iterates containers whose element type cannot be `missing`, such as a `Vector{Float64}` or arrays traced by Reactant.jl, whose elements cannot be read.
- A group of one member, such as `DiscreteTransition(x, B, u)`'s `T`, which GraphPPL gives no index, reaches the engine as its member `(:T, 1)`; the node's creation failed with "has no interfaces :T".
- `infer(...; catch_exception = true)` whose inference fails before every posterior is computed, such as a prediction with `free_energy = true`, returns the result with its error; it threw an `UndefRefError` postprocessing the partly filled posteriors.
- Clearer errors. An `UndefVarError` for a name ReactiveMP v7 removed or moved into a node package (`@rule`, `@node`, `@call_rule`, `Marginalisation`, `ARMeta`, `DeltaMeta`, `GCVMetadata`, `BinomialPolya`, `Flow`, …) says what replaces it or which package to load. `infer` given a `@model` function instead of a model created by calling it says to call it. When no posterior is ever computed, the error names the usual causes, a loop or a variational factorisation waiting for `@initialization`, and a node without a rule for its inputs. A `RuleNotFoundError` during inference comes, unless `disable_inference_error_hint = true`, with a pointer to the Rule Not Found guide, and reaches the user as itself: the free energy and the forced marginal computation rethrow an error instead of converting it to an `ErrorException`, which lost its report.
- `a, b, … = infer(…)` destructures the result into its posteriors, predictions, free energy, model and error; it threw, reading a field the result does not have.

## [5.5.3] - 2026-10-19

The last release of the 5.x series; RxInfer 6 runs on ReactiveMP 7.

### Added
- Added tests to compare `ManyPlus` with chain of `+` operations, ensuring consistent behavior and results.
- Streaming inference now supports `before_inference`, `after_inference`, `before_iteration`, and `after_iteration` callbacks. Iteration callbacks can set `stop_iteration` to end the current observation event's solve while preserving posterior publication and processing of future events.
- `StopEarlyIterationStrategy` accepts a `window` keyword to require a stable range of consecutive finite Bethe free energy values. The default `window = 2` retains the consecutive-value comparison.

### Fixed

- Early-stopping BFE history resets for each solve or observation event. Streaming posterior and BFE histories retain only the executed iterations, including events with different iteration counts, without mixing previous observations or unused storage into saved results.

## [5.5.2] - 2026-08-13

### Changed
- `SampleListFormConstraint` now defaults its random number generator to `Random.default_rng()` instead of the legacy `Random.GLOBAL_RNG`, and the `rng` argument (with reproducibility guidance) is now documented in the docstring. Users can still pass an explicit seeded generator as the first constructor argument for reproducible sample-list approximations. ([#684](https://github.com/ReactiveBayes/RxInfer.jl/issues/684))

### Fixed
- `SampleListFormConstraint` with the `AutoProposal` strategy now raises an actionable error (pointing the user at `LeftProposal`/`RightProposal`) when neither operand of the product is a low-priority proposal candidate, instead of falling through to a cryptic `MethodError`. Added a regression test. ([#681](https://github.com/ReactiveBayes/RxInfer.jl/issues/681))
- Replaced the tautological `@test true` placeholder at the end of the nonlinear static-inputs model test with meaningful assertions. The inference helpers now return their collected results, and the test asserts each run produced finite posterior means/variances and finite free energy. ([#680](https://github.com/ReactiveBayes/RxInfer.jl/issues/680))

## [5.5.1] - 2026-08-12

### Added
- Control over whether the **model source code** is included when sharing session data. Session sharing has always included the model source (`GraphPPL.getsource`) together with the `constraints`/`meta` source blocks; this is now opt-out. A new compile-time preference (default `true` = share) can be toggled with `RxInfer.enable_source_code_sharing!()` / `RxInfer.disable_source_code_sharing!()`, and `share_session_data` gains a `share_source_code` keyword (`nothing` follows the preference, `true`/`false` overrides it). When disabled, the `model`/`constraints`/`meta` fields are replaced with a `"<redacted>"` marker in the shared payload; the local session keeps the full context. The telemetry manual now documents exactly what is transmitted. ([#682](https://github.com/ReactiveBayes/RxInfer.jl/issues/682))

### Changed
- Made Julia code formatting deterministic across CI and local runs. The `scripts/` formatter environment previously re-resolved `JuliaFormatter` to the newest version on every `make format`/`make lint` (`Pkg.update()` in `scripts_init`) and was neither compat-bounded nor run on a pinned Julia version in CI, so the same code could be formatted differently depending only on when/where the formatter ran — producing spurious "🤖 Auto-format Julia code" PRs. `scripts_init` now only instantiates the pinned `scripts/Manifest.toml` (deliberate bumps moved to a new `make scripts_update`), `scripts/Project.toml` pins `JuliaFormatter = "~2.12"`, and the `format-check` CI job pins Julia to `1.12` (JuliaFormatter's output can shift with the Julia minor version via `JuliaSyntax`). Also refreshed several GitHub Actions to their Node 24 releases (`upload-artifact` v6, `codecov-action` v5, `checkout` v6, `julia-actions/cache` v3) to clear Node 20 deprecation annotations. Includes a one-time reformat of the repository under the pinned formatter.

### Fixed
- `RxInfer.share_session_data()` no longer throws `UndefVarError: data not defined` when re-uploading an already-registered document (the PATCH branch of `__add_document`). Repeat manual sharing and automatic session sharing (which hits this path on every inference call after the first) now update the existing Firestore document correctly. Added a regression test that exercises the update branch without network access. ([#679](https://github.com/ReactiveBayes/RxInfer.jl/issues/679))
- Guarded the module-global `id_name_mapping` telemetry `Dict` against concurrent access. It was read and written directly from background telemetry tasks (`log_using_rxinfer` and automatic session sharing both dispatch via `Base.Threads.@spawn`), a latent data race that could lose updates or corrupt the `Dict` during a hash resize under multi-threading. All access now goes through locked `__get_document_name` / `__set_document_name!` accessors backed by a `ReentrantLock`. ([#683](https://github.com/ReactiveBayes/RxInfer.jl/issues/683))

## [5.5.0] - 2026-06-18

### Added
- Support for inference over **partially-referenced (sparse) conditioned data tensors**, in both batch (`infer` with `data`) and streaming (`infer` with `datastream`) modes. When a model conditions on a data array but only references some of its indices in `~` statements (e.g. masked / missing observations, or a sub-model that touches only the observed entries), GraphPPL materializes data-variable labels only at those indices, leaving the rest of the bounding box as `#undef` holes. Result collection (`getvardict`/`getvarref`), the random/data/anonymous predicates, and the per-iteration / per-tick data feed now iterate only the *assigned* entries, and the supplied dense data is fed to the materialized variables **by index** (unreferenced entries are ignored). Dense data tensors are unaffected. See the new [Partially-referenced (sparse) data](https://docs.rxinfer.com/stable/manuals/inference/partial-data/) manual page.
- Support for conditioning on **data with non-standard (offset) indexing**, e.g. an `OffsetArray` whose axes start at `0` (or a negative index). Such data is now presented to the model with standard 1-based axes (values and order preserved), so models index it the usual way (`1:n`, `eachindex`, `axes`, …) and partial/sparse referencing works too. Standard 1-based arrays are returned unchanged with no copy. Indexing the model with a literal offset index (e.g. `y[0]`) remains unsupported.

## [5.4.0] - 2026-06-09

### Added
- Support for inline specification of submodel initializations. Instead of a for-loop at the top level to specify initialization for variables in submodels, you can now specify the initialization inline with the submodel calls.
- A small "or ask DeepWiki" link below the "Search with Gemini" widget in the documentation sidebar, pointing to the same [DeepWiki page](https://deepwiki.com/ReactiveBayes/RxInfer.jl) as the README badge. ([#670](https://github.com/ReactiveBayes/RxInfer.jl/pull/670))

### Changed
- Comprehensive documentation and docstring polishing pass across all documentation pages (`docs/src/**`, `README.md`) and source docstrings (`src/**`, `ext/**`). Fixes typos and doubled words, grammar and clarity, broken/missing Documenter cross-references, and stale content — including repointing the `index.md` `@contents` block to pages that actually exist, replacing the renamed `rxinference` function name with `infer` in inference/streaming docstrings and error messages, correcting the `objective_diagnostics` keyword to `free_energy_diagnostics`, fixing `result.posterior` to `result.posteriors` in the getting-started guide, and correcting several docstring constructor signatures to match the code (`IndividualAutoUpdateSpecification`, `AutoUpdateMapping`, `with_session`, `SampleListFormConstraint`). No executable code, function signatures, or doctest outputs were changed. ([#671](https://github.com/ReactiveBayes/RxInfer.jl/pull/671))

## [5.3.4] - 2026-06-03

### Fixed
- Restored the "Search with Gemini" widget in the documentation. The Google Cloud project backing the previous Vertex AI Search `configId` no longer existed, so the widget silently stopped working. `docs/src/assets/chat.js` now points at a newly created Vertex AI Search (AI Applications) app, documents the full setup in a header comment (no API key lives in the repo — the data store, public access, and domain allowlist are configured in the GCP console; website data stores require an Enterprise-edition search app), and logs a `console.warn` instead of failing silently when the widget or the Google SDK fails to load. The same `configId` is shared with the RxInferExamples.jl documentation. ([#668](https://github.com/ReactiveBayes/RxInfer.jl/pull/668))

## [5.3.3] - 2026-06-01

### Changed
- Updated `[compat]` entry for GraphPPL to `"4.7.0"` (allowing any version in the `[4.7.0, 5.0.0)` range), replacing the previous tilde-pinned `"~4.6.0"`.

## [5.3.2] - 2026-05-12

### Added
- `TensorBoardLoggerExt` now emits a `Summary` text tag alongside `EventCounts` with a single-snapshot timing rollup of the inference run: `model_build` (wall-clock between `BeforeModelCreationEvent` and `AfterModelCreationEvent`), `inference` (between `BeforeInferenceEvent` and `AfterInferenceEvent`), `total_wall` (first-to-last traced event), and per-iteration aggregates (`n_iterations`, `iter_total`, `iter_mean`, `iter_min`, `iter_max`). Lines are skipped silently when the corresponding measurement is missing — runs that bypass model creation or have no variational iterations still produce a useful Summary instead of an empty or misleading-zero table. The existing `iteration_time_ms` per-iteration scalar series is unchanged.
- `Base.show` methods for every Tier A callback event (`Before/AfterModelCreationEvent`, `Before/AfterInferenceEvent`, `Before/AfterIterationEvent`, `Before/AfterDataUpdateEvent`, `OnMarginalUpdateEvent`, `Before/AfterAutostartEvent`), so trace breadcrumbs in TBLogger's Text tab no longer dump raw struct contents ([#638](https://github.com/ReactiveBayes/RxInfer.jl/issues/638)). The methods honor the `IOContext` `:compact` flag: trace loggers pass `:compact => true` to get the short `EventName(model=Type, span=ab12…)` form, while REPL/Pluto/Jupyter sees the full form with the canonical struct constructor name and full UUID span id. The `_show_span` helper omits the field entirely when the span id is `nothing` (callbacks disabled). Pairs with the matching ReactiveMP-side work for `MessageMapping`, `MessageProductContext`, `AnnotationDict`, `FormConstraintCheck*`, and the Tier B events.

### Changed
- `TensorBoardLoggerExt` per-event text breadcrumbs now render via `sprint(show, ev; context = :compact => true)` (a small `_compact_repr` helper) instead of `repr(ev)`. After the event `Base.show` rework, `repr` returns the full interactive form (actual messages, full UUID); the `:compact => true` context yields the short trace-friendly form one log line wide. The previous bespoke `"k1: v1 | k2: v2 | …"` strings (and the now-removed `_format_fields` helper, ~110 LOC) are replaced by direct delegation to the event's own `show` method. ([#638](https://github.com/ReactiveBayes/RxInfer.jl/issues/638))
- Refactored `test/ext/TensorBoardLoggerExt/tensorboardlogger_tests.jl` for efficiency and maintainability. The 14 per-distribution scalar-dispatch tests (Poisson, Geometric, NegativeBinomial, Binomial, Exponential, VonMises, Weibull, LogNormal, Erlang, Laplace, Pareto, Rayleigh, Chisq, Uniform-fallback) collapse into a single table-driven `@testitem` with one `@testset` per row, and the three Summary-writer subtests collapse into a single `@testitem` with three `@testset`s. Shared `@model` / `@constraints` / `@initialization` boilerplate for the IID Normal, coin-toss, and IID InverseGamma fixtures moves into `helpers.jl` as `iid_normal_inference`, `coin_toss_inference`, and `iid_invgamma_inference` factories, plus a `with_dispatch_logger` helper that snapshots `(tags, steps)` after closing the TBLogger so the Windows EBUSY retry in `with_safe_tempdir` still applies. Net: ~30 → 17 testitems; ~1490 → ~480 lines; per-concern parallelism and failure granularity preserved via `@testset`. No behavioural change to extension code.

## [5.3.1] - 2026-05-05

- Relax `[compat]` entry for ReactiveMP.jl dependency, allowing any version in the `[6.0.0, 7.0.0)` range. Previously was too strict, allowing only versions `[6.0.0, 6.1.0)`.

## [5.3.0] - 2026-05-04

- Added Perfetto trace viewer support: `perfetto_view(trace)` converts a `RxInferTraceCallbacks` trace to Perfetto JSON, and `perfetto_open(trace)` opens it directly in the Perfetto UI in the browser.

## [5.2.1] - 2026-04-27

### Added
- `TensorBoardLoggerExt` posterior scalar logging now covers more univariate families. In addition to `Normal` (mean/precision) and `Gamma` (shape/rate), it now emits parameterisation-aware tags for `Beta` (alpha/beta/mean), `Bernoulli` (succprob), `Binomial` (ntrials/succprob), `InverseGamma` / `GammaInverse` (shape/scale), `Poisson` (rate), `Geometric` (succprob), `NegativeBinomial` (r/succprob), `Exponential` (rate), `VonMises` (location/concentration), `Weibull` (shape/scale), `LogNormal` (meanlog/stdlog), and `Erlang` (shape/scale), `Laplace` (location/scale), `Pareto` (shape/scale), `Rayleigh` (scale), and `Chisq` (dof). Any remaining `UnivariateDistribution` falls back to generic `mean` and `var` tags so unknown posteriors still produce visible convergence traces.
- `RxInfer.convert_to_tensorboard` accepts a new `log_posteriors` keyword that filters which marginals reach the `posteriors/*` tags. Pass `false` to suppress every posterior tag (scalars and histograms), `true` (default) to keep current behaviour, or a `Vector{String}` / `Vector{Symbol}` allow-list (e.g. `["μ"]` or `[:μ]`) to log only the named variables. Iteration timing, event counts, and event-text breadcrumbs are unaffected by the filter.

## [5.2.0] - 2026-04-24

### Added 
- The `trace = ...` keyword argument now accepts a tuple of symbols. In this case, 
  only the events, whose names are present in the tuple will be traced.

## [5.1.0] - 2026-04-23

### Added
- Added `TensorBoardLoggerExt` extension: when `TensorBoardLogger.jl` is loaded, `RxInfer.convert_to_tensorboard(trace)` exports an inference trace to TensorBoard event log files. Capabilities:
  - **Iteration timing** — wall-clock duration of each variational iteration logged as `iteration_time_ms`.
  - **Posterior scalars** — per-iteration mean/precision for `Normal` and shape/rate for `Gamma` marginals under `posteriors/<variable>/`.
  - **Posterior distributions** — per-iteration `HistogramSummary` (ridgeline + percentile bands in TensorBoard) via `log_distributions = true` and configurable `n_samples`.
  - **Event text breadcrumbs** — full per-event narrative (`Events`, `before_iteration`, `after_iteration`, etc.) gated behind `log_text_events = true` (off by default). `EventCounts` is always emitted as a compact run summary.
  - Logs are written to `tensorboard_logs/` in the current working directory by default; a custom path can be supplied via `output_file`.


## [5.0.0] - 2026-04-17

- **Breaking:** Addons have been renamed to annotations to match the new ReactiveMP API. This affects the `infer` function and related types:
  - The `addons` keyword argument in `infer()`, `batch_inference()`, and `streaming_inference()` has been renamed to `annotations`. Update `infer(..., addons = AddonLogScale())` to `infer(..., annotations = LogScaleAnnotations())`.
  - In NamedTuple-based options, `options = (addons = ...,)` is now `options = (annotations = ...,)`.
  - `AddonLogScale` has been renamed to `LogScaleAnnotations` (from ReactiveMP).
  - `AddonMemory` has been renamed to `InputArgumentsAnnotations` (from ReactiveMP).
  - `getaddons` / `setaddons` on `ReactiveMPInferenceOptions` have been renamed to `getannotations` / `setannotations`.
  - The `Marginal` constructor changed: `Marginal(data, is_point, is_clamped, addons)` is now `Marginal(data, is_point, is_clamped)` (3-arg) or `Marginal(data, is_point, is_clamped, annotation_dict)` with a `ReactiveMP.AnnotationDict`. The `Marginal` type no longer has a type parameter for addons (`Marginal{D}` instead of `Marginal{D, A}`).
  - See the ReactiveMP documentation for the new annotation processor API and how to implement custom annotations.
- **Breaking:** `DefaultPostprocess` has been removed. The `postprocess` keyword in `infer()` now defaults to `nothing`, and the strategy is selected automatically based on the `annotations` keyword: `UnpackMarginalPostprocess()` when `annotations` is `nothing` (the default), and `NoopPostprocess()` when annotations are enabled. If you previously passed `postprocess = DefaultPostprocess()` explicitly, simply remove it. Custom postprocessing strategies passed via `postprocess = ...` continue to work unchanged.
- **Breaking:** The callback system has been refactored to use event structs instead of dispatch with positional arguments. All callback events are now concrete structs subtyping `ReactiveMP.Event{E}` with named fields. Callbacks receive a single event object instead of positional arguments.
  - **NamedTuple/Dict callbacks**: Functions now receive a single event object instead of positional args. E.g. `(model, iteration) -> ...` becomes `(event) -> println(event.model, event.iteration)`.
  - **Custom callback structs**: The `callbacks` field of `infer` function now accepts custom structs that implement `ReactiveMP.handle_event(::MyCustomCallbacksHandler, event::SomeEvent)`.
  - **ReactiveMP events**: It is possible now to add callbacks to the events happening in ReactiveMP inference engine. See the documentation of ReactiveMP for the available events.
  - **`StopEarlyIterationStrategy`**: Now receives an `AfterIterationEvent` instead of `(model, iteration)`.
  - New RxInfer-level event types: `BeforeModelCreationEvent`, `AfterModelCreationEvent`, `BeforeInferenceEvent`, `AfterInferenceEvent`, `BeforeIterationEvent`, `AfterIterationEvent`, `BeforeDataUpdateEvent`, `AfterDataUpdateEvent`, `OnMarginalUpdateEvent`, `BeforeAutostartEvent`, `AfterAutostartEvent`.
  - Migration is straightforward: replace positional arguments with named field access on the event object. See the Callbacks section in the documentation for details.
- The `callbacks` argument in the `infer` function now accepts any custom structure that implements `ReactiveMP.handle_event`, in addition to `NamedTuple` and `Dict`. The available callbacks list now also includes ReactiveMP-level callbacks such as `before_message_rule_call`, `after_message_rule_call`, `before_product_of_messages`, `after_product_of_messages`, `before_marginal_computation`, `after_marginal_computation`, and others.
- **Breaking:** `before_iteration` and `after_iteration` callbacks now use a mutable `stop_iteration::Bool` field on the event (default `false`). Set `event.stop_iteration = true` from a callback to halt iterations early instead of returning `true`. The `StopEarlyIterationStrategy` has been updated accordingly.
- **Breaking:** Pipeline stages and the per-node `scheduler` argument have been replaced by the unified `ReactiveMP.AbstractStreamPostprocessor` abstraction (propagated from ReactiveMP v6).
  - The `where { pipeline = ... }` node clause has been removed together with `AbstractPipelineStage`, `LoggerPipelineStage`, `AsyncPipelineStage`, `ScheduleOnPipelineStage`, `DiscontinuePipelineStage`, `EmptyPipelineStage`, `CompositePipelineStage`, `apply_pipeline_stage`, and `schedule_updates`.
  - The `scheduler` option under `infer(..., options = ...)` has been renamed to `stream_postprocessors` and now expects a `ReactiveMP.AbstractStreamPostprocessor` (or `nothing`). To reproduce the old `schedule_on(scheduler)` behaviour, wrap the scheduler in a `ReactiveMP.ScheduleOnStreamPostprocessor`. The default is now `nothing` instead of `AsapScheduler()`.
  - `LoggerPipelineStage` has no direct replacement — use the `before_message_rule_call` / `after_message_rule_call` callbacks instead.
  - `options = (limit_stack_depth = N,)` continues to work unchanged; internally it is now expanded to `ReactiveMP.ScheduleOnStreamPostprocessor(RxInfer.LimitStackScheduler(N))`.
- The `infer` function now accepts a `benchmark = true` keyword argument that automatically merges `RxInferBenchmarkCallbacks` with user-provided callbacks. Benchmark results are accessible via `result.model.metadata[:benchmark]`.
- The `infer` function now accepts a `trace = true` keyword argument that automatically merges `RxInferTraceCallbacks` with user-provided callbacks. All callback events are recorded as `TracedEvent` and accessible via `result.model.metadata[:trace]`.
- Added `TensorBoardLoggerExt` extension: when `TensorBoardLogger.jl` is loaded, `RxInfer.convert_to_tensorboard(trace)` exports inference trace events to TensorBoard event log files. The output directory can be specified via the `output_file` keyword argument. Tests are located in `test/ext/TensorBoardLoggerExt/tensorboardlogger_tests.jl`.
- Tests are now running with `TestItemRunner` instead of `ReTestItems`
- `infer` function got a new keyword argument `disable_inference_error_hint` that disables the inference error hint if set to `true`
- The inference error hint now can be forced to throw an error with `THROW_ON_INFERENCE_ERROR_HINT` environment variable. This is done primarily to catch errors on CI when a test prints this unintentionally (which also confuses our developers in [$606](https://github.com/ReactiveBayes/RxInfer.jl/issues/606)). All tests or documentation examples now need to use the `disable_inference_error_hint` if the error is intentional.

## [4.7.3] - 2026-03-13

### Documentation
- Added docstring for the `@initialization` macro ([603](https://github.com/ReactiveBayes/RxInfer.jl/pull/603))
- Added `CONTRIBUTING.md`
- Started using `CHANGELOG.md` (first few entries were auto-generated with LLM based on tag log)

## [4.7.2] - 2026-03-12

### Changed
- Relaxed gamma mixture tolerance on free energy (flaky test)

### Documentation
- Added cross-reference to RxInfer examples

## [4.7.1] - 2026-03-04

### Fixed
- Corrected Firestore endpoint URL construction and payload format in telemetry

### Documentation
- Updated debugging documentation with "Using callbacks in the infer function" section
- Fixed documentation build configuration

## [4.7.0] - 2026-02-16

### Added
- `StopEarlyIterationStrategy` callback for early stopping support (#595)

### Changed
- Added versioned Manifest to gitignore

## [4.6.7] - 2026-01-23

### Fixed
- Resolved `MixedArguments` bug in initialization macro (#585)

### Documentation
- Updated README.md

## [4.6.6] - 2025-12-18

### Changed
- Added JSON 1.0 compatibility (#589)

### Fixed
- Removed wrong source section from Project.toml

## [4.6.5] - 2025-11-24

### Added
- New documentation section "What is a rule" (#582)

### Changed
- Removed vibe coded fields from issue template (#581)

## [4.6.4] - 2025-11-20

### Added
- Issue templates (#568)
- Additional full pipeline tests
- Implemented backend-aware node alias conversion for initialization macro (#525)

### Changed
- Reimplemented kwargs init macro (#571)
- Updated benchmarks (#576)
- Made tags consistent (#577)

### Fixed
- Fixed documentation build (#580)
- Select tests with `make test test_args...` and disabled Aqua with `RUN_AQUA=true make test ...` (#563)

## [4.6.3] - 2025-11-04

### Added
- LiveServer as a dependency (#556)

### Changed
- Switched from CpuId to Hwloc for parallel tests (#544)
- Differentiated RxInfer.jl documentation from RxInferExamples.jl (#511)

### Fixed
- Added special case for `PointMassFormConstraint` for `Categorical` (#546)
- Fixed spelling and grammar mistakes in documentation (#552)

## [4.6.2] - 2025-10-21

### Fixed
- Fixed multi-agent path planning (use unscented instead)

### Tests
- Updated tests (#541)

## [4.6.1] - 2025-10-21

### Added
- Discord badge to README (#517)

### Changed
- Changed dispatch version of default_parametrization for GammaShapeScale (#526)

### Fixed
- Fixed test in PR526

## [4.6.0] - 2025-09-23

### Added
- New documentation section about static and streamlined inferences (#503)
- Test model for non-linear node (univariate -> multivariate) (#505)
- Support for streaming inference without auto-updates (#510)

### Changed
- Updated dependencies (#514)

---

[Unreleased]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.2.0...HEAD
[6.2.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.1.3...v6.2.0
[6.1.3]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.1.2...v6.1.3
[6.1.2]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.1.1...v6.1.2
[6.1.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.1.0...v6.1.1
[6.1.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.0.2...v6.1.0
[6.0.2]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.0.1...v6.0.2
[6.0.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v6.0.0...v6.0.1
[6.0.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.5.2...v6.0.0
[5.5.2]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.5.1...v5.5.2
[5.5.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.5.0...v5.5.1
[5.5.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.4.0...v5.5.0
[5.4.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.3.4...v5.4.0
[5.3.4]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.3.3...v5.3.4
[5.3.3]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.3.2...v5.3.3
[5.3.2]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.3.1...v5.3.2
[5.3.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.3.0...v5.3.1
[5.3.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.2.1...v5.3.0
[5.2.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.2.0...v5.2.1
[5.2.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.1.0...v5.2.0
[5.1.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.1.0...v5.0.0
[5.0.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v5.0.0...v4.7.3
[4.7.3]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.7.3...v4.7.2
[4.7.2]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.7.1...v4.7.2
[4.7.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.7.0...v4.7.1
[4.7.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.7...v4.7.0
[4.6.7]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.6...v4.6.7
[4.6.6]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.5...v4.6.6
[4.6.5]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.4...v4.6.5
[4.6.4]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.3...v4.6.4
[4.6.3]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.2...v4.6.3
[4.6.2]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.1...v4.6.2
[4.6.1]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.6.0...v4.6.1
[4.6.0]: https://github.com/ReactiveBayes/RxInfer.jl/compare/v4.5.2...v4.6.0
