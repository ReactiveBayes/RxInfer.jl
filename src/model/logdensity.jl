export logdensity_model

"""
    logdensity_model(generator; data = (;), parameters, transforms = (;))

Prepare the exact joint log density of a scalar, continuous RxInfer model for
`LogDensityProblems.jl`. Load `LogDensityProblems` to enable this optional backend.

`parameters` is a tuple of top-level variable names in the desired vector order.
Arrays of scalar variables are flattened in Julia's column-major order. Every free
variable must appear exactly once; deterministic outputs must not appear.
`transforms` maps parameter names to `identity` (the default) or `exp` (positive
parameters). The log absolute Jacobian is included, once per scalar parameter.
Transforms are explicit: the adapter does not infer a support from a prior.

The graph is prepared once. Stochastic factors use their declared `nodefunction`,
or `logpdf` for ordinary distribution constructors. Deterministic functions are
evaluated in dependency order, once per call, without adding Dirac density terms.
The prepared model owns a snapshot of its data. Rebuild it to change the data.

This initial backend supports scalar continuous univariate distribution factors
and scalar deterministic outputs. It does not marginalize discrete variables,
export vector-valued nodes, handle deterministic observations, or transform
simplexes, bounded intervals, or covariance matrices. It evaluates a joint density;
it does not run RxInfer message passing or evaluate variational free energy.

See `examples/logdensity/eight_schools.jl` for centered and noncentered models.
"""
function logdensity_model end
