# A precompile workload: small models of the kinds most people start with, so that their first inference runs native code cached
# when RxInfer was precompiled rather than compiling the engine, GraphPPL and the rules again. The type of a model does not depend
# on its constraints, initialization or options (`inference_plugins`), and `infer` does not specialize on the model, so a user's
# model also uses this code: only its own body and the rules and nodes that are not here compile.
#
# Every call adds to the time to precompile and to load RxInfer (1 MB of cache is about 6 ms of `using RxInfer`), so a new part
# must pay for itself. A mixture model (9 MB, saves 4.5 s of the first mixture) and a Delta node (4 MB, saves 1.1 s) did not.
#
# The workload prints nothing, uses its own session and sends nothing. Disable it with PrecompileTools' preference:
# `PrecompileTools.Preferences.set_preferences!(RxInfer, "precompile_workload" => false; force = true)`.
module PrecompileWorkload

using ..RxInfer
using Logging: ConsoleLogger, with_logger
using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    # The macros run before the module uses them: what is compiled before the workload is not in the cache. GraphPPL has the
    # workload of its own macros and of the largest part of `@model`.
    expressions = (
        :(
            @model function chain(y, a)
                τ ~ Gamma(shape = 1.0, rate = 1.0)
                x[1] ~ Normal(mean = 0.0, variance = a)
                y[1] ~ Normal(x[1], τ)
                for i in 2:length(y)
                    x[i] ~ Normal(mean = a * x[i - 1] + 1, variance = 1.0)
                    z[i] := f(x[i]) where {algorithm = Linearization()}
                    y[i] ~ Normal(mean = dot(z[i], a), precision = τ)
                end
            end
        ),
        :(
            @initialization begin
                q(x) = NormalMeanVariance(0.0, 1.0)
                q(τ) = vague(GammaShapeRate)
                μ(x) = NormalMeanVariance(0.0, 1.0)
            end
        ),
        :(@initialization(q(x) = NormalMeanVariance(0.0, 1.0))),
        :(
            @autoupdates begin
                m, v = mean_var(q(x))
                a = mean(q(τ))
            end
        ),
    )
    @compile_workload foreach(expression -> macroexpand(RxInfer, expression), expressions)
end

# belief propagation along a chain
@model function state_space(y)
    x_prev ~ Normal(mean = 0.0, variance = 100.0)
    for i in eachindex(y)
        x[i] ~ Normal(mean = x_prev, variance = 1.0)
        y[i] ~ Normal(mean = x[i], variance = 1.0)
        x_prev = x[i]
    end
end

# the same with vectors and a transition matrix
@model function multivariate_state_space(y, A, Q)
    x_prev ~ MvNormal(mean = zeros(2), covariance = Q)
    for i in eachindex(y)
        x[i] ~ MvNormal(mean = A * x_prev, covariance = Q)
        y[i] ~ MvNormal(mean = x[i], covariance = Q)
        x_prev = x[i]
    end
end

# a conjugate pair, exact
@model function beta_bernoulli(y)
    θ ~ Beta(1.0, 1.0)
    for i in eachindex(y)
        y[i] ~ Bernoulli(θ)
    end
end

# variational message passing under a mean-field factorisation
@model function iid(y)
    μ ~ Normal(mean = 0.0, variance = 100.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = μ, precision = τ)
    end
end

# variational message passing under a structured factorisation
@model function regression(y, x)
    a ~ Normal(mean = 0.0, variance = 1.0)
    b ~ Normal(mean = 0.0, variance = 1.0)
    τ ~ Gamma(shape = 1.0, rate = 1.0)
    for i in eachindex(y)
        y[i] ~ Normal(mean = a * x[i] + b, precision = τ)
    end
end

# one step of a filter, for the streaming inference
@model function filtering(y, m, v)
    x_prev ~ Normal(mean = m, variance = v)
    x ~ Normal(mean = x_prev, variance = 1.0)
    y ~ Normal(mean = x, variance = 1.0)
end

# a mistake that the error of the model explains
@model function condition_on_variable(y)
    x ~ Normal(mean = 0.0, variance = 1.0)
    if x > 0
        y ~ Normal(mean = x, variance = 1.0)
    end
end

function error_text(f)
    try
        f()
    catch error
        sprint(showerror, error, catch_backtrace())
    end
    return nothing
end

@setup_workload begin
    y = [0.1, -0.2, 0.3, 0.05, -0.1]
    coin = [1.0, 0.0, 1.0]
    vectors = [[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]]
    identity_matrix = [1.0 0.0; 0.0 1.0]
    # The same path as with the default session of a user. With automatic sharing, a session would send data.
    session = RxInfer.preference_automatic_session_sharing ? nothing : RxInfer.create_session()
    @compile_workload begin
        # The event of `using RxInfer`: this compiles the function and does not call it
        precompile(RxInfer.send_using_rxinfer_event, ())

        infer(model = state_space(), data = (y = y,), session = session)
        infer(model = multivariate_state_space(A = identity_matrix, Q = identity_matrix), data = (y = vectors,), session = session)
        infer(model = beta_bernoulli(), data = (y = coin,), session = session)
        infer(model = beta_bernoulli(), data = (y = coin,), free_energy = true, session = session)
        infer(
            model = iid(),
            data = (y = y,),
            constraints = MeanField(),
            initialization = @initialization(q(τ) = GammaShapeRate(1.0, 1.0)),
            iterations = 2,
            free_energy = true,
            session = session,
        )
        infer(
            model = regression(x = y),
            data = (y = y,),
            constraints = @constraints(
                begin
                    q(a, b, τ) = q(a, b)q(τ)
                end
            ),
            initialization = @initialization(
                begin
                    q(τ) = GammaShapeRate(1.0, 1.0)
                    μ(b) = NormalMeanVariance(0.0, 1.0)
                end
            ),
            iterations = 2,
            free_energy = true,
            session = session,
        )
        infer(
            model = filtering(),
            data = (y = y,),
            autoupdates = @autoupdates(
                begin
                    m, v = mean_var(q(x))
                end
            ),
            initialization = @initialization(q(x) = NormalMeanVariance(0.0, 1.0)),
            keephistory = 2,
            autostart = true,
            session = session,
        )
        # the scheduler that long chains need changes the type of every stream; a limit this low
        # makes the short chain reach it, so the path that continues on a new task compiles too
        infer(model = state_space(), data = (y = y,), options = (limit_stack_depth = 2,), session = session)

        # the pictures, which a notebook shows, and the check of a model
        repr(MIME"text/html"(), visualize_model(beta_bernoulli() | (y = coin,)))
        checked = check_model(model = iid(), data = (y = y,), constraints = MeanField())
        repr(MIME"text/plain"(), checked)
        repr(MIME"text/html"(), checked)

        # the explained errors: a mistake in a model, and a missing initialization
        with_logger(ConsoleLogger(devnull)) do
            error_text(() -> infer(model = condition_on_variable(), data = (y = 1.0,), session = session))
            error_text(() -> infer(model = iid(), data = (y = y,), constraints = MeanField(), session = session))
        end
    end
end

end
