export logdensity_model

"""
    logdensity_model(generator; data = (;), parameters, transforms = (;), evaluation = :traced)

Prepare the exact joint log density of an RxInfer model with continuous latents for
`LogDensityProblems.jl`. Load `LogDensityProblems` to enable this optional backend.

`parameters` is a tuple of top-level variable names in the desired vector order.
Arrays of scalar variables are flattened in Julia's column-major order. A multivariate
variable, such as `β ~ MvNormalMeanScalePrecision(zeros(K), 1.0)`, takes as many
coordinates as its distribution's length, and its nodes receive it as one vector. Every free
variable must appear exactly once; deterministic outputs must not appear.
`transforms` maps parameter names to `identity` (the default), `exp` (positive
parameters), or scalar TransformVariables transformations such as
`as(Real, 0.0, 1.0)` for an interval. A transform on an array of scalar variables
or a multivariate variable applies independently to each element. The log absolute Jacobian is included,
once per scalar parameter. An array parameter may instead use
`TransformVariables.UnitSimplex(K)`: it consumes K-1 input coordinates in the
parameter's position, produces K scalar graph values, and contributes one block
Jacobian. K=1 consumes no input coordinates. This uses the library's centered
stick-breaking convention. Multiple blocks and scalar transforms may coexist.
Transforms are explicit: the adapter does not infer a support from a prior.

The graph is prepared once. Stochastic factors use their declared `nodefunction`,
or `logpdf` for ordinary distribution constructors. Deterministic functions are
evaluated in dependency order, once per call, without adding Dirac density terms.
The prepared model owns a snapshot of its data. Rebuild it to change the data.
Small graphs, and scalar graphs with custom deterministic functions, use a typed
straight-line evaluator. Large graphs run repeated nodes of one type as compact loops,
with shared arithmetic evaluated once. An array-valued node, such as `X * β`, is computed
once per call, and the nodes that index it read the same array.

`evaluation` chooses how much is done beyond calling each node's function. They all
evaluate the same density:
- `:traced` (the default) composes single-use chains of deterministic nodes into one call.
  On graphs with at least 128 factors, it also traces the arithmetic of native factor
  functions once during preparation and replays it in those loops. Other factors keep
  their original calls.
- `:fused` composes deterministic chains but calls every factor's function.
- `:nodes` calls each node's own function once per node.

Evaluation owns its workspace and does not modify the parameter vector.

This backend supports univariate and multivariate distribution factors, including discrete
observations, native `Uninformative()` factors, and deterministic outputs that are real
scalars or real arrays.
An uninformative factor adds no prior term. Its parameter still contributes the
Jacobian of any declared transform. Discrete latent variables are rejected.
It does not marginalize discrete variables, handle deterministic observations,
or transform covariance matrices. It evaluates a joint density;
it does not run RxInfer message passing or evaluate variational free energy.

See `examples/logdensity/eight_schools.jl` for centered and noncentered models.
"""
function logdensity_model end
