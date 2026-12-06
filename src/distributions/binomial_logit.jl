export BinomialLogit

import Random
import SpecialFunctions: logabsbinomial

"""
    BinomialLogit(n, logitp = 0.0; check_args = true)

A binomial distribution with `n` trials and success log odds `logitp`.
Its log density is evaluated directly on the logit scale, retaining finite
scores and derivatives for finite logits even when the corresponding success
probability would round to zero or one.

Use `y ~ BinomialLogit(n, eta)` for observed counts in a `logdensity_model`.
`n` must be a nonnegative integer. Infinite logits describe the degenerate
distributions at zero or `n`; a NaN logit is invalid. No message-passing rules
are provided for this distribution.
"""
struct BinomialLogit{T <: Real} <: DiscreteUnivariateDistribution
    n::Int
    logitp::T

    BinomialLogit{T}(n, logitp) where {T <: Real} = new{T}(n, logitp)
end

function BinomialLogit(n::Integer, logitp::Real = 0.0; check_args::Bool = true)
    if check_args
        n >= 0 || throw(ArgumentError("BinomialLogit requires a nonnegative number of trials"))
        !isnan(logitp) || throw(ArgumentError("BinomialLogit requires a non-NaN logit"))
    end
    eta = float(logitp)
    return BinomialLogit{typeof(eta)}(n, eta)
end

Base.minimum(::BinomialLogit) = 0
Base.maximum(d::BinomialLogit) = d.n
Distributions.params(d::BinomialLogit) = (d.n, d.logitp)
Distributions.ntrials(d::BinomialLogit) = d.n
Distributions.succprob(d::BinomialLogit) = Distributions.succprob(BernoulliLogit(d.logitp))
Distributions.failprob(d::BinomialLogit) = Distributions.failprob(BernoulliLogit(d.logitp))
Distributions.mean(d::BinomialLogit) = d.n * Distributions.succprob(d)
Distributions.var(d::BinomialLogit) = d.n * Distributions.succprob(d) * Distributions.failprob(d)

function Distributions.logpdf(d::BinomialLogit, x::Real)
    insupport(d, x) || return oftype(float(d.logitp), -Inf)
    k = Int(x)
    trial = BernoulliLogit(d.logitp)
    value = first(logabsbinomial(d.n, k))
    # Omit zero-multiplicity terms so zero trials and infinite logits do not
    # form 0 * -Inf. The existing BernoulliLogit scores supply stable tails.
    iszero(k) || (value += k * logpdf(trial, true))
    k == d.n || (value += (d.n - k) * logpdf(trial, false))
    return value
end

Random.rand(rng::Random.AbstractRNG, d::BinomialLogit) =
    rand(rng, Binomial(d.n, Distributions.succprob(d)))
