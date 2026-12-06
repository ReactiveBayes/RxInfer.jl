using RxInfer
using LogDensityProblems

# PosteriorDB, revision 91027f9cdd13b7e76283fec3f2898f59d4b83ec4:
# posterior_database/models/stan/eight_schools_{centered,noncentered}.stan
# Keep Cauchy(0, 5), rather than a normalized truncated Cauchy, to match the
# Stan target's constant as well as its dependence on the parameters.
@model function eight_schools_centered(y, sigma, J)
    mu ~ Normal(mean = 0.0, var = 25.0)
    tau ~ Cauchy(0.0, 5.0)
    for j in 1:J
        theta[j] ~ Normal(mean = mu, var = tau^2)
        y[j] ~ Normal(mean = theta[j], var = sigma[j]^2)
    end
end

@model function eight_schools_noncentered(y, sigma, J)
    mu ~ Normal(mean = 0.0, var = 25.0)
    tau ~ Cauchy(0.0, 5.0)
    for j in 1:J
        theta_trans[j] ~ Normal(mean = 0.0, var = 1.0)
        theta[j] := mu + tau * theta_trans[j]
        y[j] ~ Normal(mean = theta[j], var = sigma[j]^2)
    end
end

# PosteriorDB's parameter declaration order: theta[1:J] / theta_trans[1:J],
# mu, log(tau). J and all numerical data are runtime inputs.
function eight_schools_problem(parameterization::Symbol, y, sigma)
    length(y) == length(sigma) || throw(DimensionMismatch("y and sigma lengths differ"))
    !isempty(y) || throw(ArgumentError("at least one school is required"))
    all(isfinite, y) || throw(ArgumentError("y must be finite"))
    all(s -> isfinite(s) && s > 0, sigma) || throw(ArgumentError("sigma must be positive and finite"))
    model, parameters = if parameterization === :centered
        eight_schools_centered, (:theta, :mu, :tau)
    elseif parameterization === :noncentered
        eight_schools_noncentered, (:theta_trans, :mu, :tau)
    else
        throw(ArgumentError("unknown parameterization $parameterization"))
    end
    return logdensity_model(model(; J = length(y), sigma = sigma);
        data = (y = y,), parameters, transforms = (tau = exp,))
end
