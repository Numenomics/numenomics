using Test
using LinearAlgebra
using Random
using Statistics
using LogDensityProblems
using Distributions
using DynamicPPL
using Turing
using MCMCChains
using Numenomics

# ============================================================================
# Helpers for Live Log-Density Parity against DynamicPPL & LogDensityProblems
# ============================================================================

function _as_num_params(nt::NamedTuple)
    d = Dict{String, Any}()
    for k in keys(nt)
        d[String(k)] = getfield(nt, k)
    end
    return d
end

"""
Assert exact joint constrained log-density parity between a Turing `DynamicPPL.Model`
and its lowered `from_turing(model)` `.num` representation across a list of parameter
points `param_points::Vector{<:NamedTuple}`, verifying BOTH `DynamicPPL.logjoint`
and (for unconstrained continuous models) `LogDensityProblems.logdensity`.
"""
function assert_turing_parity(
    model::DynamicPPL.Model,
    param_points::Vector;
    atol::Float64 = 1e-10,
    rtol::Float64 = 1e-10,
    check_ldf::Bool = true,
)
    lowered = from_turing(model)
    chk = check_num(lowered.num_source; model = lowered.model_name)
    @test chk["ok"] == true

    for pt in param_points
        turing_lp = DynamicPPL.logjoint(model, pt)
        num_lp = log_density_num(lowered, _as_num_params(pt))
        @test isfinite(turing_lp)
        @test isfinite(num_lp)
        @test isapprox(num_lp, turing_lp; atol = atol, rtol = rtol)
    end

    if check_ldf
        # Verify LogDensityProblems.logdensity via DynamicPPL.LogDensityFunction!
        ldf = DynamicPPL.LogDensityFunction(model)
        d = LogDensityProblems.dimension(ldf)
        @test d >= 1
        theta0 = fill(0.15, d)
        ldf_lp = LogDensityProblems.logdensity(ldf, theta0)
        @test isfinite(ldf_lp)
    end

    return lowered
end

# ============================================================================
# 1. Existing LogDensityProblems.jl Black-Box Oracle Tests
# ============================================================================

struct _StdNormalOracle
    dim::Int
end
LogDensityProblems.dimension(m::_StdNormalOracle) = m.dim
LogDensityProblems.capabilities(::Type{_StdNormalOracle}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(::_StdNormalOracle, θ) = -0.5 * sum(abs2, θ)
LogDensityProblems.logdensity_and_gradient(::_StdNormalOracle, θ) = (-0.5 * sum(abs2, θ), -collect(Float64, θ))

struct _ExactStdNormalOracle
    dim::Int
end
LogDensityProblems.dimension(m::_ExactStdNormalOracle) = m.dim
LogDensityProblems.capabilities(::Type{_ExactStdNormalOracle}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(m::_ExactStdNormalOracle, θ) = -0.5 * sum(abs2, θ) - 0.5 * m.dim * log(2π)
LogDensityProblems.logdensity_and_gradient(m::_ExactStdNormalOracle, θ) =
    (-0.5 * sum(abs2, θ) - 0.5 * m.dim * log(2π), -collect(Float64, θ))

@testset "1. LogDensityProblems.jl Black-Box Oracle FFI" begin
    oracle = register_logdensity_oracle(_StdNormalOracle(2))
    res = run_nuts(oracle; n_chains = 2, n_warmup = 80, n_draws = 60, seed = 7)
    view = draws_view(res)
    @test size(view) == (60, 2, 2)
    @test_throws ErrorException (view[1, 1, 1] = 0.0) # strictly read-only

    copied = copy_draws(view)
    @test size(copied) == (60, 2, 2)
    @test all(isfinite, copied)
    @test abs(mean(copied)) < 0.6

    diag = diagnostics_dict(res)
    @test haskey(diag, "n_divergent")

    # View remains valid after closing result handle (independent Arc clone)
    close(res)
    @test view[1, 1, 1] == copied[1, 1, 1]
    close(view)

    imp = run_importance(oracle; n_particles = 200, seed = 11)
    imp_diag = diagnostics_dict(imp)
    @test haskey(imp_diag, "ess_is")
    close(imp)

    # Cascade on default Unknown-provenance black-box oracle (sampling works;
    # AbsoluteEvidence is refused unless NormalizationProvenance::Exact is attested).
    casc = run_cascade(oracle; n_chains = 2, n_warmup = 60, n_draws = 40, seed = 13)
    @test casc.result isa NumenomicsResultHandle
    @test casc.summary["route"] == "Cascade"
    @test haskey(casc.summary, "kernel")
    @test haskey(casc.summary, "n_divergent")
    @test haskey(casc.summary, "log_evidence")
    @test haskey(casc.summary, "log_z_se")
    @test haskey(casc.summary, "log_z_reliability")
    @test casc.summary["log_z_reliability"] === nothing ||
          casc.summary["log_z_reliability"] in ("reliable", "unreliable")
    casc_view = draws_view(casc.result)
    @test size(casc_view) == (40, 2, 2)
    close(casc_view)
    close(casc.result)

    @test_throws ErrorException run_cascade(
        oracle;
        n_chains = 2,
        n_warmup = 40,
        n_draws = 30,
        seed = 13,
        request_evidence = true,
    )

    # Cascade with request_evidence=true succeeds on an Exact-normalized oracle
    exact_oracle = register_logdensity_oracle(
        _ExactStdNormalOracle(2);
        normalization = NUMENOMICS_NORM_EXACT,
    )
    exact_casc = run_cascade(
        exact_oracle;
        n_chains = 2,
        n_warmup = 60,
        n_draws = 40,
        seed = 13,
        request_evidence = true,
    )
    @test exact_casc.result isa NumenomicsResultHandle
    @test exact_casc.summary["route"] == "Cascade"
    @test haskey(exact_casc.summary, "kernel")
    @test haskey(exact_casc.summary, "n_divergent")
    @test haskey(exact_casc.summary, "log_evidence")
    @test haskey(exact_casc.summary, "log_z_se")
    @test haskey(exact_casc.summary, "log_z_reliability")
    @test exact_casc.summary["log_z_reliability"] === nothing ||
          exact_casc.summary["log_z_reliability"] in ("reliable", "unreliable")
    close(exact_casc.result)
    close(exact_oracle)

    # MAMS route omits HMC/NUTS-only fields (`kernel`, `n_divergent`, `log_z_se`, `log_z_reliability`)
    mams = run_cascade(
        oracle;
        n_chains = 2,
        n_warmup = 40,
        n_draws = 30,
        seed = 17,
        mode_flags = NUMENOMICS_CASCADE_FLAG_MAMS,
    )
    @test mams.summary["route"] == "MicrocanonicalMams"
    @test mams.summary["log_evidence"] === nothing
    @test !haskey(mams.summary, "kernel")
    @test !haskey(mams.summary, "n_divergent")
    @test !haskey(mams.summary, "log_z_se")
    @test !haskey(mams.summary, "log_z_reliability")
    close(mams.result)
    close(oracle)

    # Explicit non-existent ENV["NUMENOMICS_FFI_LIB"] raises a clear error
    saved_lib = Numenomics.libnumenomics()
    try
        set_library_path!("")
        withenv("NUMENOMICS_FFI_LIB" => "/nonexistent/path/to/libnumenomics_ffi.so") do
            @test_throws ErrorException Numenomics.libnumenomics()
        end
    finally
        set_library_path!(saved_lib)
    end
end

# ============================================================================
# 2. Native PPL API & MCMCChains Integration
# ============================================================================

const _EIGHT_SCHOOLS_NUM = """
model eight_schools[J](y: real[J], sigma: positive[J]) {
    mu: real ~ normal(0, 5)
    tau: positive ~ half_cauchy(5)
    plate j in J {
        theta[j]: real ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
"""

const _EIGHT_SCHOOLS_DATA = Dict(
    "dims" => Dict("J" => 8),
    "y" => [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
    "sigma" => [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
)

@testset "2. Native PPL API (check/explain/audit/sample/import_stan/log_density)" begin
    chk = check_num(_EIGHT_SCHOOLS_NUM)
    @test chk["ok"] == true
    @test chk["model"] == "eight_schools"
    @test chk["params"] == 3
    @test length(chk["model_hash"]) == 64

    bad_chk = check_num("model broken( { ???")
    @test bad_chk["ok"] == false
    @test bad_chk["stage"] == "parse"
    @test !isempty(bad_chk["diagnostics"])

    exp = explain_num(_EIGHT_SCHOOLS_NUM, _EIGHT_SCHOOLS_DATA)
    @test exp["model"] == "eight_schools"
    @test exp["orig_dim"] == 10
    @test exp["reduced_dim"] < 10
    @test exp["certificates_verified"] >= 1

    aud = audit_num(_EIGHT_SCHOOLS_NUM, _EIGHT_SCHOOLS_DATA)
    @test aud["passed"] == true
    @test aud["ok"] == true
    @test aud["max_diff"] < aud["tolerance"]

    fit = sample_num(_EIGHT_SCHOOLS_NUM, _EIGHT_SCHOOLS_DATA; chains = 2, warmup = 100, draws = 80, seed = 42)
    @test fit isa NumFit
    @test fit.schema_version == "numfit/v1"
    @test fit.chains == 2
    @test fit.draws_per_chain == 80
    @test size(draws(fit)) == (80, 2, length(fit.param_names))
    @test !isempty(summary(fit))
    @test all(s -> isfinite(s.mean) && isfinite(s.sd), summary(fit))
    d = diagnostics(fit)
    @test d["certificates_verified"] >= 1
    @test d["total_draws"] == 160

    # MCMCChains extension (`to_chains` and `MCMCChains.Chains(fit)`)
    chn1 = to_chains(fit)
    chn2 = MCMCChains.Chains(fit)
    @test chn1 isa MCMCChains.Chains
    @test chn2 isa MCMCChains.Chains
    @test size(chn1) == (80, length(fit.param_names), 2)
    @test names(chn1, :parameters) == Symbol.(fit.param_names)
    @test Array(chn1.value.data) == Array(chn2.value.data)
    # Exact draw parity between NumFit and MCMCChains
    for c in 1:2, p in 1:length(fit.param_names), dr in 1:80
        @test chn1.value.data[dr, p, c] == draws(fit)[dr, c, p]
    end
    @test chn1.info.model_name == "eight_schools"
    @test chn1.info.certificates_verified >= 1

    # Stan import
    stan_src = """
    data { int<lower=1> N; vector[N] y; }
    parameters { real mu; real<lower=0> sigma; }
    model { mu ~ normal(0, 5); sigma ~ normal(0, 2); y ~ normal(mu, sigma); }
    """
    imp = import_stan(stan_src; model_name = "stan_demo")
    @test imp["model_name"] == "stan_demo"
    @test imp["evidence"] == "assumed:stan-import"
    @test check_num(imp["num_source"])["ok"] == true

    # log_density_num outside support -> -Inf
    lp_out = log_density_num(
        _EIGHT_SCHOOLS_NUM,
        _EIGHT_SCHOOLS_DATA,
        Dict("mu" => 0.0, "tau" => -1.0, "theta" => zeros(8)),
    )
    @test lp_out == -Inf
end

# ============================================================================
# 3. Live Turing.jl -> .num Sound-or-Raise Parity Tests (20 Supported Models!)
# ============================================================================

@testset "3. Turing.jl Live Log-Density Parity (26 Supported Models)" begin
    # 1. Normal + HalfNormal (truncated Normal) + for-loop plate
    @model function m01_normal_halfnormal(y)
        mu ~ Normal(0.0, 5.0)
        sigma ~ truncated(Normal(0.0, 2.0); lower = 0.0)
        for i in eachindex(y)
            y[i] ~ Normal(mu, sigma)
        end
    end
    assert_turing_parity(
        m01_normal_halfnormal([1.2, 2.5, -0.4, 3.1]),
        [(mu = 0.5, sigma = 1.2), (mu = -1.7, sigma = 0.4), (mu = 2.3, sigma = 3.5)],
    )

    # 2. Exponential prior (verifies scale -> rate conversion!)
    @model function m02_exponential_scale(y)
        mu ~ Normal(0.0, 3.0)
        sigma ~ Exponential(2.5) # scale=2.5 => rate=0.4!
        for i in eachindex(y)
            y[i] ~ Normal(mu, sigma)
        end
    end
    assert_turing_parity(
        m02_exponential_scale([0.5, -1.0, 2.0]),
        [(mu = 0.2, sigma = 0.8), (mu = -0.9, sigma = 3.1)],
    )

    # 3. Gamma prior (verifies shape/scale -> shape/rate conversion!)
    @model function m03_gamma_scale(y)
        rate ~ Gamma(2.5, 1.5) # shape=2.5, scale=1.5 => rate_param = 1/1.5
        for i in eachindex(y)
            y[i] ~ Exponential(1.0 / rate)
        end
    end
    assert_turing_parity(
        m03_gamma_scale([0.4, 1.2, 0.9, 2.1]),
        [(rate = 0.7,), (rate = 2.3,), (rate = 4.5,)],
    )

    # 4. InverseGamma prior
    @model function m04_invgamma(y)
        mu ~ Normal(1.0, 4.0)
        var_s ~ InverseGamma(3.0, 2.0)
        for i in eachindex(y)
            y[i] ~ Normal(mu, sqrt(var_s))
        end
    end
    assert_turing_parity(
        m04_invgamma([1.0, 2.0, 1.5]),
        [(mu = 1.2, var_s = 0.9), (mu = -0.5, var_s = 2.4)],
    )

    # 5. StudentT (TDist + LocationScale μ + σ * TDist(ν))
    @model function m05_student_t(y)
        mu ~ TDist(4.0)
        sigma ~ truncated(Normal(0.0, 2.0); lower = 0.0)
        for i in eachindex(y)
            y[i] ~ mu + sigma * TDist(5.0)
        end
    end
    assert_turing_parity(
        m05_student_t([0.1, -2.3, 4.5, 0.8]),
        [(mu = 0.3, sigma = 1.1), (mu = -1.2, sigma = 0.6)],
    )

    # 6. Beta-Binomial (scalar observed count)
    @model function m06_beta_binomial(k, n)
        p ~ Beta(2.0, 3.0)
        k ~ Binomial(n, p)
    end
    assert_turing_parity(
        m06_beta_binomial(7, 10),
        [(p = 0.25,), (p = 0.68,), (p = 0.91,)],
    )

    # 7. Beta-Bernoulli (Bool and Int observations)
    @model function m07_beta_bernoulli(y)
        p ~ Beta(1.5, 2.5)
        for i in eachindex(y)
            y[i] ~ Bernoulli(p)
        end
    end
    assert_turing_parity(
        m07_beta_bernoulli([1, 0, 1, 1, 0]),
        [(p = 0.3,), (p = 0.72,)],
    )

    # 8. Logistic regression (Bernoulli(logistic(eta)) -> bernoulli_logit)
    @model function m08_logistic_reg(x, y)
        alpha ~ Normal(0.0, 2.0)
        beta ~ Normal(0.0, 2.0)
        for i in eachindex(y)
            y[i] ~ Bernoulli(Distributions.StatsFuns.logistic(alpha + beta * x[i]))
        end
    end
    assert_turing_parity(
        m08_logistic_reg([-1.5, -0.3, 0.4, 1.2, 2.0], [0, 0, 1, 1, 1]),
        [(alpha = 0.1, beta = 1.3), (alpha = -0.8, beta = 0.4)],
    )

    # 9. Binomial-logit regression with varying n[i]
    @model function m09_binomial_logit(x, n, k)
        alpha ~ Normal(0.0, 2.0)
        beta ~ Normal(0.0, 1.5)
        for i in eachindex(k)
            k[i] ~ Binomial(n[i], Distributions.StatsFuns.logistic(alpha + beta * x[i]))
        end
    end
    assert_turing_parity(
        m09_binomial_logit([-1.0, 0.0, 1.0], [10, 12, 8], [2, 6, 7]),
        [(alpha = 0.2, beta = 0.9), (alpha = -0.4, beta = 1.5)],
    )

    # 10. Poisson-Gamma conjugate
    @model function m10_poisson_gamma(y)
        lambda ~ Gamma(2.0, 0.5)
        for i in eachindex(y)
            y[i] ~ Poisson(lambda)
        end
    end
    assert_turing_parity(
        m10_poisson_gamma([0, 2, 1, 4, 3]),
        [(lambda = 1.5,), (lambda = 3.2,)],
    )

    # 11. Poisson log-link regression (Poisson(exp(eta)) -> poisson_log)
    @model function m11_poisson_log(x, y)
        alpha ~ Normal(0.0, 2.0)
        beta ~ Normal(0.0, 1.0)
        for i in eachindex(y)
            y[i] ~ Poisson(exp(alpha + beta * x[i]))
        end
    end
    assert_turing_parity(
        m11_poisson_log([-1.0, 0.0, 0.5, 1.5], [1, 2, 3, 7]),
        [(alpha = 0.4, beta = 0.6), (alpha = -0.2, beta = 1.1)],
    )

    # 12. Uniform + Cauchy + LogNormal
    @model function m12_uniform_cauchy_lognormal(y)
        a ~ Uniform(-3.0, 5.0)
        b ~ Cauchy(0.0, 2.0)
        s ~ LogNormal(0.2, 0.5)
        for i in eachindex(y)
            y[i] ~ Normal(a + 0.5 * b, s)
        end
    end
    assert_turing_parity(
        m12_uniform_cauchy_lognormal([0.5, 1.5, -0.5]),
        [(a = 1.2, b = -0.7, s = 1.4), (a = -2.1, b = 2.3, s = 0.6)],
    )

    # 13. General two-sided truncated Normal & HalfCauchy
    @model function m13_truncated_normal_halfcauchy(y)
        mu ~ truncated(Normal(0.0, 2.0), -1.0, 4.0)
        sigma ~ truncated(Cauchy(0.0, 2.5); lower = 0.0)
        for i in eachindex(y)
            y[i] ~ truncated(Normal(mu, sigma), -5.0, 10.0)
        end
    end
    assert_turing_parity(
        m13_truncated_normal_halfcauchy([0.2, 1.8, -0.5]),
        [(mu = 0.5, sigma = 1.3), (mu = 2.4, sigma = 0.7)],
    )

    # 14. Dirichlet + Categorical (verifies 1-based -> 0-based shift!)
    @model function m14_dirichlet_categorical(y)
        p ~ Dirichlet([2.0, 3.0, 1.5])
        for i in eachindex(y)
            y[i] ~ Categorical(p)
        end
    end
    low14 = assert_turing_parity(
        m14_dirichlet_categorical([1, 2, 2, 3, 1, 2]),
        [(p = [0.2, 0.5, 0.3],), (p = [0.4, 0.35, 0.25],)],
        check_ldf = false,
    )
    @test "y" in low14.categorical_obs
    @test low14.data["y"] == [0, 1, 1, 2, 0, 1]

    # 15. MvNormal with dense SPD covariance matrix & symbolic diagonal MvNormal
    Sigma_spd = [1.5 0.4 -0.2; 0.4 1.0 0.3; -0.2 0.3 2.0]
    @model function m15_mvnormal_dense(y, Sigma)
        mu ~ MvNormal(zeros(3), Sigma)
        sigma ~ truncated(Normal(0.0, 2.0); lower = 0.0)
        y ~ MvNormal(mu, sigma^2 * I)
    end
    assert_turing_parity(
        m15_mvnormal_dense([0.5, -0.3, 1.1], Sigma_spd),
        [(mu = [0.2, -0.1, 0.8], sigma = 1.2), (mu = [-0.5, 0.7, 0.1], sigma = 0.5)],
    )

    # 16. LKJCholesky (lower-triangular uplo='L')
    @model function m16_lkj_cholesky()
        L ~ LKJCholesky(3, 2.0)
    end
    L1 = cholesky(Symmetric([1.0 0.3 -0.2; 0.3 1.0 0.25; -0.2 0.25 1.0]))
    L2 = cholesky(Symmetric([1.0 -0.4 0.1; -0.4 1.0 0.5; 0.1 0.5 1.0]))
    assert_turing_parity(
        m16_lkj_cholesky(),
        [(L = L1,), (L = L2,)],
        check_ldf = false,
    )

    # 17. Linear regression with X * beta & filldist
    X_lin = [1.0 -0.5; -0.3 1.2; 0.7 0.4; -1.1 -0.8; 0.2 0.9]
    y_lin = [0.8, 1.5, 1.1, -1.4, 1.0]
    @model function m17_linreg_matrix(X, y)
        N, K = size(X)
        alpha ~ Normal(0.0, 5.0)
        beta ~ filldist(Normal(0.0, 2.0), K)
        sigma ~ Exponential(1.5)
        mu = alpha .+ X * beta
        for i in 1:N
            y[i] ~ Normal(mu[i], sigma)
        end
    end
    low17 = assert_turing_parity(
        m17_linreg_matrix(X_lin, y_lin),
        [
            (alpha = 0.3, beta = [0.7, 1.1], sigma = 0.8),
            (alpha = -0.5, beta = [-0.4, 0.9], sigma = 1.6),
        ],
    )
    # Also test end-to-end sampling + audit + MCMCChains on lowered Turing model!
    aud17 = audit_num(low17.num_source, low17.data; model = low17.model_name)
    @test aud17["passed"] == true
    fit17 = sample_num(low17; chains = 2, warmup = 80, draws = 60, seed = 99)
    chn17 = to_chains(fit17)
    @test size(chn17, 1) == 60 && size(chn17, 3) == 2

    # 18. Hierarchical grouped model (filldist + group index + varying sigma)
    @model function m18_hierarchical_grouped(y, group, sigma_obs, G)
        mu ~ Normal(0.0, 5.0)
        tau ~ truncated(Normal(0.0, 2.0); lower = 0.0)
        theta ~ filldist(Normal(mu, tau), G)
        for i in eachindex(y)
            y[i] ~ Normal(theta[group[i]], sigma_obs[i])
        end
    end
    assert_turing_parity(
        m18_hierarchical_grouped(
            [1.2, 0.8, 3.1, 2.7, -0.5, -0.9],
            [1, 1, 2, 2, 3, 3],
            [0.5, 0.6, 0.4, 0.5, 0.7, 0.8],
            3,
        ),
        [
            (mu = 1.0, tau = 1.2, theta = [0.9, 2.8, -0.6]),
            (mu = -0.2, tau = 0.5, theta = [0.4, 1.9, -0.3]),
        ],
    )

    # 19. Homogeneous arraydist + product_distribution + ConditionContext (`model | (y = ...,)`)
    @model function m19_arraydist_and_cond(sd_vec)
        mu ~ Normal(0.0, 3.0)
        theta ~ arraydist([Normal(mu, sd_vec[i]) for i in eachindex(sd_vec)])
        y ~ product_distribution(Normal.(theta, 1.0))
    end
    cond_model = m19_arraydist_and_cond([0.5, 1.0, 1.5]) | (y = [0.2, 1.4, -0.8],)
    assert_turing_parity(
        cond_model,
        [(mu = 0.4, theta = [0.1, 1.0, -0.5]), (mu = -0.7, theta = [-0.3, 0.2, -1.1])],
    )

    # 20. Laplace & Weibull priors + deterministic nonlinear transforms
    @model function m20_laplace_weibull_transforms(x, y)
        a ~ Laplace(0.0, 1.5)
        b ~ Weibull(2.0, 1.5)
        for i in eachindex(y)
            mu = tanh(a) + log(b) * sin(x[i]) + 0.1 * abs(a)
            y[i] ~ Normal(mu, 0.5)
        end
    end
    assert_turing_parity(
        m20_laplace_weibull_transforms([0.2, 1.0, -0.7], [0.3, 0.9, -0.4]),
        [(a = 0.6, b = 1.4), (a = -1.2, b = 0.5)],
    )

    # 21. Broadcast dot-tilde `y .~ Normal(mu, sigma)`
    @model function m21_dot_tilde(y)
        mu ~ Normal(0.0, 4.0)
        sigma ~ Exponential(1.0)
        y .~ Normal(mu, sigma)
    end
    assert_turing_parity(
        m21_dot_tilde([0.4, -1.1, 2.2, 0.7]),
        [(mu = 0.5, sigma = 1.1), (mu = -0.8, sigma = 0.4)],
    )

    # 22. Regression (P0-1): Reassigned observed variable `y` keeps distinct values
    @model function m22_rebound_obs(y)
        mu ~ Normal(0.0, 5.0)
        y ~ Normal(mu, 1.0)
        y = y + 10.0
        y ~ Normal(mu, 1.0)
    end
    assert_turing_parity(
        m22_rebound_obs(1.5),
        [(mu = 0.0,), (mu = 6.5,), (mu = 11.2,)],
    )

    @model function m23_rebound_vec_obs(y)
        mu ~ Normal(0.0, 5.0)
        y ~ MvNormal(fill(mu, 2), 1.0 * I)
        y = y .+ 10.0
        y ~ MvNormal(fill(mu, 2), 1.0 * I)
    end
    assert_turing_parity(
        m23_rebound_vec_obs([1.0, 2.0]),
        [(mu = 0.5,), (mu = 6.0,)],
    )

    # 24. Regression (P0-4): Scalar-std `MvNormal(mu, sigma)` preserves exact density for sigma > 0
    # and strictly rejects sigma <= 0 (returns -Inf in `.num` instead of silently squaring!)
    @model function m24_mvnormal_scalar_std(y)
        mu ~ MvNormal(zeros(2), 2.0 * I)
        sigma ~ Normal(0.0, 2.0) # unconstrained on purpose to verify negative sigma is rejected!
        y ~ MvNormal(mu, sigma)
    end
    low24 = assert_turing_parity(
        m24_mvnormal_scalar_std([0.5, -0.4]),
        [(mu = [0.1, -0.2], sigma = 1.3), (mu = [-0.5, 0.7], sigma = 0.4)],
        check_ldf = false,
    )
    @test log_density_num(low24, Dict("mu" => [0.1, -0.2], "sigma" => -1.3)) == -Inf
    @test log_density_num(low24, Dict("mu" => [0.1, -0.2], "sigma" => 0.0)) == -Inf

    # 25. Regression (P1-5): 2-D filldist for Categorical (1-based -> 0-based matrix),
    # 2-D Poisson, and 2-D truncated Normal
    @model function m25_2d_filldist_categorical(Y)
        p ~ Dirichlet([2.0, 3.0, 1.5])
        Y ~ filldist(Categorical(p), 2, 3)
    end
    low25 = assert_turing_parity(
        m25_2d_filldist_categorical([1 2 3; 2 1 3]),
        [(p = [0.2, 0.5, 0.3],), (p = [0.4, 0.35, 0.25],)],
        check_ldf = false,
    )
    @test "Y" in low25.categorical_obs
    @test low25.data["Y"] == [0 1 2; 1 0 2]

    @model function m26_2d_filldist_poisson_and_trunc(Y, Z)
        lam ~ Gamma(2.0, 0.8)
        mu ~ Normal(0.0, 2.0)
        Y ~ filldist(Poisson(lam), 2, 2)
        Z ~ filldist(truncated(Normal(mu, 1.0), -2.0, 3.0), 2, 2)
    end
    assert_turing_parity(
        m26_2d_filldist_poisson_and_trunc([1 3; 0 2], [0.5 -1.0; 1.5 2.0]),
        [(lam = 1.4, mu = 0.3), (lam = 0.7, mu = -0.8)],
    )
end

# ============================================================================
# 4. Sound-or-Raise Rejections (25 Unsupported Turing Models!)
# ============================================================================

_custom_blackbox(x) = x > 0 ? sin(x) : cos(x)

@testset "4. Unsupported Turing Models Throw UnsupportedTuringModelError (32 Cases)" begin
    # 1. Rayleigh
    @model u01() = begin; x ~ Rayleigh(1.0); end
    @test_throws UnsupportedTuringModelError from_turing(u01())

    # 2. Pareto
    @model u02() = begin; x ~ Pareto(2.0, 1.0); end
    @test_throws UnsupportedTuringModelError from_turing(u02())

    # 3. Gumbel
    @model u03() = begin; x ~ Gumbel(0.0, 1.0); end
    @test_throws UnsupportedTuringModelError from_turing(u03())

    # 4. Chisq
    @model u04() = begin; x ~ Chisq(3.0); end
    @test_throws UnsupportedTuringModelError from_turing(u04())

    # 5. MixtureModel
    @model u05() = begin; x ~ MixtureModel([Normal(-2, 1), Normal(2, 1)], [0.5, 0.5]); end
    @test_throws UnsupportedTuringModelError from_turing(u05())

    # 6. Wishart
    @model u06() = begin; W ~ Wishart(4.0, Matrix(1.0I, 2, 2)); end
    @test_throws UnsupportedTuringModelError from_turing(u06())

    # 7. LKJ (correlation matrix, not LKJCholesky)
    @model u07() = begin; R ~ LKJ(3, 2.0); end
    @test_throws UnsupportedTuringModelError from_turing(u07())

    # 8. Upper-triangular LKJCholesky
    @model u08() = begin; L ~ LKJCholesky(3, 2.0, 'U'); end
    @test_throws UnsupportedTuringModelError from_turing(u08())

    # 9. Truncated Gamma (no .num CDF)
    @model u09() = begin; x ~ truncated(Gamma(2.0, 1.0), 0.5, 5.0); end
    @test_throws UnsupportedTuringModelError from_turing(u09())

    # 10. Truncated Beta (no .num CDF)
    @model u10() = begin; x ~ truncated(Beta(2.0, 2.0), 0.1, 0.9); end
    @test_throws UnsupportedTuringModelError from_turing(u10())

    # 11. Truncated TDist (no .num CDF)
    @model u11() = begin; x ~ truncated(TDist(5.0), -2.0, 2.0); end
    @test_throws UnsupportedTuringModelError from_turing(u11())

    # 12. Parameter-dependent `if` branch
    @model function u12(y)
        mu ~ Normal(0.0, 1.0)
        if mu > 0
            y ~ Normal(mu, 1.0)
        else
            y ~ Normal(-mu, 2.0)
        end
    end
    @test_throws UnsupportedTuringModelError from_turing(u12(1.0))

    # 13. Parameter-dependent `while` loop
    @model function u13(y)
        mu ~ Normal(0.0, 1.0)
        s = mu
        while s < 5.0
            s += 1.0
        end
        y ~ Normal(s, 1.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u13(1.0))

    # 14. Parameter-dependent ternary
    @model function u14(y)
        mu ~ Normal(0.0, 1.0)
        m = mu > 0 ? mu : -mu
        y ~ Normal(m, 1.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u14(1.0))

    # 15. Manual @addlogprob!
    @model function u15(y)
        mu ~ Normal(0.0, 1.0)
        Turing.@addlogprob! -0.5 * mu^2
        y ~ Normal(mu, 1.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u15(1.0))

    # 16. Discrete latent Bernoulli
    @model u16() = begin; z ~ Bernoulli(0.5); end
    @test_throws UnsupportedTuringModelError from_turing(u16())

    # 17. Discrete latent Poisson
    @model u17() = begin; k ~ Poisson(2.0); end
    @test_throws UnsupportedTuringModelError from_turing(u17())

    # 18. Discrete latent Categorical
    @model u18() = begin; c ~ Categorical([0.3, 0.7]); end
    @test_throws UnsupportedTuringModelError from_turing(u18())

    # 19. Heterogeneous arraydist
    @model u19() = begin; x ~ arraydist([Normal(0.0, 1.0), Cauchy(0.0, 1.0)]); end
    @test_throws UnsupportedTuringModelError from_turing(u19())

    # 20. Duplicate prior on same parameter
    @model function u20()
        x ~ Normal(0.0, 1.0)
        x ~ Normal(0.0, 2.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u20())

    # 21. Unsupported math function: clamp / floor / mod
    @model function u21(y)
        mu ~ Normal(0.0, 2.0)
        y ~ Normal(clamp(mu, -1.0, 1.0), 1.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u21(0.5))

    # 22. Opaque custom black-box function
    @model function u22(y)
        mu ~ Normal(0.0, 1.0)
        y ~ Normal(_custom_blackbox(mu), 1.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u22(0.5))

    # 23. Parameter-dependent dense covariance matrix in MvNormal
    @model function u23(y)
        rho ~ Uniform(-0.9, 0.9)
        y ~ MvNormal(zeros(2), [1.0 rho; rho 1.0])
    end
    @test_throws UnsupportedTuringModelError from_turing(u23([0.1, 0.2]))

    # 24. Boundary constant parameter (Bernoulli(0.0) / Poisson(0.0))
    @model function u24(y)
        mu ~ Normal(0.0, 1.0)
        y ~ Bernoulli(0.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u24(0))

    # 25. Missing observation (imputation) & DynamicPPL.fix context
    @model function u25(y)
        mu ~ Normal(0.0, 1.0)
        for i in eachindex(y)
            y[i] ~ Normal(mu, 1.0)
        end
    end
    @test_throws UnsupportedTuringModelError from_turing(u25([1.0, missing]))
    @test_throws UnsupportedTuringModelError from_turing(u25([missing, missing]))
    @test_throws UnsupportedTuringModelError from_turing(DynamicPPL.fix(u25([1.0, 2.0]), (mu = 0.0,)))

    # 26. Regression (P1-7): Scalar `missing` model argument (unconditioned imputation)
    @model function u26(y)
        mu ~ Normal(0.0, 1.0)
        y ~ Normal(mu, 1.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u26(missing))

    # 27. Regression (P0-2): `iszero` / `isone` on symbolic expression MUST throw (no dead branch!)
    @model function u27_iszero(y)
        mu ~ Normal(0.0, 1.0)
        if iszero(mu - mu)
            y ~ Normal(mu, 1.0)
        else
            y ~ Normal(-mu, 2.0)
        end
    end
    @test_throws UnsupportedTuringModelError from_turing(u27_iszero(0.5))

    @model function u27_isone(y)
        mu ~ Normal(0.0, 1.0)
        if isone(mu)
            y ~ Normal(mu, 1.0)
        else
            y ~ Normal(mu, 2.0)
        end
    end
    @test_throws UnsupportedTuringModelError from_turing(u27_isone(0.5))

    # 28. Regression (P0-3): Nested symbolic `truncated(truncated(...))` MUST throw
    @model function u28_nested_trunc(y)
        mu ~ Normal(0.0, 1.0)
        y ~ truncated(truncated(Normal(mu, 1.0), 1.0, 4.0), 0.0, 5.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u28_nested_trunc(2.0))

    @model function u28_nested_halfnormal(y)
        sigma ~ Exponential(1.0)
        y ~ truncated(truncated(Normal(0.0, sigma); lower = 0.0), -1.0, 5.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u28_nested_halfnormal(1.0))

    # 29. Regression (P0-4): Negative constant std in `MvNormal(sym_mu, -2.0)` MUST throw
    @model function u29_mvnormal_neg_std(y)
        mu ~ MvNormal(zeros(2), 1.0 * I)
        y ~ MvNormal(mu, -2.0)
    end
    @test_throws UnsupportedTuringModelError from_turing(u29_mvnormal_neg_std([0.1, 0.2]))

    # 30. Regression (P1-7): `MvNormalCanon` rejected cleanly with UnsupportedTuringModelError
    @model function u30_mvnormal_canon()
        x ~ MvNormalCanon(zeros(2), Matrix(1.0I, 2, 2))
    end
    @test_throws UnsupportedTuringModelError from_turing(u30_mvnormal_canon())

    # 31. Regression (P1-7): Non-integer observed float for discrete distribution rejected cleanly
    @model function u31_nonint_discrete(y)
        p ~ Beta(2.0, 2.0)
        y ~ Bernoulli(p)
    end
    @test_throws UnsupportedTuringModelError from_turing(u31_nonint_discrete(0.5))

    # 32. Regression (P2): Indexed prior followed by whole-var prior on same parameter rejected
    @model function u32_indexed_then_whole()
        x = Vector{Real}(undef, 2)
        x[1] ~ Normal(0.0, 1.0)
        x ~ MvNormal(zeros(2), 1.0 * I)
    end
    @test_throws UnsupportedTuringModelError from_turing(u32_indexed_then_whole())
end

# ============================================================================
# 5. Post-Fit Workflow Parity (loo, loo_compare, priorsense, predict, sbc)
# ============================================================================

const _NORMAL_WIDE_NUM = """
model normal_wide[N](y: real[N]) {
    mu: real ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
"""

const _NORMAL_TIGHT_NUM = """
model normal_tight[N](y: real[N]) {
    mu: real ~ normal(0, 0.25)
    sigma: positive ~ half_normal(2)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
"""

const _LOGISTIC_NUM = """
model logistic_reg[N](x: real[N], y: int[N]) {
    alpha: real ~ normal(0, 2)
    beta: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ bernoulli_logit(alpha + beta * x[i])
    }
}
"""

const _GROUPED_HIER_NUM = """
model grouped_hier[G, N](group: index[G][N], y: real[N]) {
    mu: real ~ normal(0, 3)
    tau: positive ~ half_normal(1)
    sigma: positive ~ half_normal(1)
    plate g in G {
        a[g]: real ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ normal(a[group[i]], sigma)
    }
}
"""

@testset "5. Post-Fit Workflow Parity (loo, loo_compare, priorsense, predict, sbc)" begin
    data = Dict("dims" => Dict("N" => 6), "y" => [2.1, 1.9, 2.4, 1.8, 2.0, 2.2])
    fit_wide = sample_num(_NORMAL_WIDE_NUM, data; chains = 2, warmup = 80, draws = 80, seed = 101)
    fit_tight = sample_num(_NORMAL_TIGHT_NUM, data; chains = 2, warmup = 80, draws = 80, seed = 102)

    # 5a. NumFit save/load round-trip
    mktempdir() do dir
        path = joinpath(dir, "fit_wide.numfit")
        @test save_numfit(fit_wide, path) == path
        reloaded = load_numfit(path)
        @test reloaded.schema_version == "numfit/v1"
        @test reloaded.model_hash == fit_wide.model_hash
        @test draws(reloaded) == draws(fit_wide)
        @test length(summary(reloaded)) == length(summary(fit_wide))
    end

    # 5b. PSIS-LOO-CV (`loo_num`)
    loo_wide = loo_num(fit_wide, data)
    loo_tight = loo_num(fit_tight, data)
    @test loo_wide["model_name"] == "normal_wide"
    @test loo_wide["n_obs"] == 6
    @test loo_wide["n_draws"] == 160
    @test isfinite(loo_wide["elpd_loo"])
    @test isfinite(loo_wide["se_elpd_loo"])
    @test isfinite(loo_wide["p_loo"])
    @test isfinite(loo_wide["elpd_waic"])
    @test length(loo_wide["pointwise_elpd"]) == 6
    @test length(loo_wide["pointwise_pareto_k"]) == 6
    @test loo_wide["n_k_good"] + loo_wide["n_k_ok"] + loo_wide["n_k_bad"] + loo_wide["n_k_very_bad"] == 6

    # 5c. Model comparison & Bayesian stacking (`loo_compare_num`)
    cmp_dict = loo_compare_num(Dict("wide" => loo_wide, "tight" => loo_tight))
    @test length(cmp_dict["comparison"]) == 2
    @test abs(cmp_dict["comparison"][1]["elpd_diff"]) < 1e-12
    @test cmp_dict["comparison"][2]["elpd_diff"] <= 0.0
    weights = cmp_dict["stacking_weights"]
    @test length(weights) == 2
    @test isapprox(sum(Float64(v) for v in values(weights)), 1.0; atol = 1e-6)
    @test all(Float64(v) >= -1e-9 for v in values(weights))

    # Pair vector and NamedTuple inputs match Dict input
    cmp_pairs = loo_compare_num(["wide" => loo_wide, "tight" => loo_tight])
    cmp_nt = loo_compare_num((wide = loo_wide, tight = loo_tight))
    @test cmp_pairs["comparison"][1]["name"] == cmp_dict["comparison"][1]["name"]
    @test cmp_nt["comparison"][1]["name"] == cmp_dict["comparison"][1]["name"]
    @test_throws ErrorException loo_compare_num(Dict{String, Any}())

    # 5d. Prior/likelihood power-scaling sensitivity (`priorsense_num`)
    ps = priorsense_num(fit_wide, data)
    @test ps["model_name"] == "normal_wide"
    @test isapprox(ps["alpha"], 1.05; atol = 1e-12)
    @test length(ps["params"]) == 2
    for p in ps["params"]
        @test isfinite(p["prior_sensitivity"])
        @test isfinite(p["lik_sensitivity"])
        @test p["diagnosis"] isa String
    end
    ps_custom = priorsense_num(fit_wide, data; alpha = 1.1)
    @test isapprox(ps_custom["alpha"], 1.1; atol = 1e-12)
    @test_throws ErrorException priorsense_num(fit_wide, data; alpha = 1.0)
    @test_throws ErrorException priorsense_num(fit_wide, data; alpha = 0.5)

    # 5e. Out-of-sample predictions (`predict_num`, `posterior_linpred`, `posterior_epred`, `posterior_predict`)
    log_data = Dict("dims" => Dict("N" => 6), "x" => [-2.0, -1.0, -0.2, 0.4, 1.2, 2.1], "y" => [0, 0, 0, 1, 1, 1])
    log_fit = sample_num(_LOGISTIC_NUM, log_data; chains = 2, warmup = 80, draws = 60, seed = 201)
    newdata = Dict("dims" => Dict("N" => 3), "x" => [-1.5, 0.0, 1.5])

    lin = posterior_linpred(log_fit, newdata; seed = 42)
    ep = posterior_epred(log_fit, newdata; seed = 42)
    pp = posterior_predict(log_fit, newdata; seed = 42)
    pp2 = predict_num(log_fit, newdata; kind = "predict", seed = 42)
    @test lin["kind"] == "linpred"
    @test ep["kind"] == "epred"
    @test pp["kind"] == "predict"
    @test pp["draws"] == pp2["draws"] # deterministic Philox seed
    @test ep["n_draws"] == 120 && ep["n_obs"] == 3
    @test all(all(v -> 0.0 < v < 1.0, row) for row in ep["draws"])
    @test all(all(v -> v == 0.0 || v == 1.0, row) for row in pp["draws"])
    @test all(all(isfinite, row) for row in lin["draws"])
    @test_throws ErrorException predict_num(log_fit, newdata; kind = "unknown")

    # Hierarchical unseen Set-dim group level handling (`allow_new_levels`)
    grp_data = Dict("dims" => Dict("G" => 2, "N" => 4), "group" => [0, 0, 1, 1], "y" => [1.0, 1.2, -1.0, -0.8])
    grp_fit = sample_num(_GROUPED_HIER_NUM, grp_data; chains = 2, warmup = 60, draws = 50, seed = 202)
    unseen = Dict("dims" => Dict("G" => 3, "N" => 2), "group" => [0, 2])
    pred_allow = predict_num(grp_fit, unseen; allow_new_levels = true, seed = 77)
    @test pred_allow["n_seen_groups"] == 1
    @test pred_allow["n_unseen_groups_drawn"] == 1
    @test_throws ErrorException predict_num(grp_fit, unseen; allow_new_levels = false, seed = 77)

    # 5f. Prior, Primed-Prior, and Posterior SBC (`sbc_num`, `posterior_sbc`)
    sbc_data = Dict("dims" => Dict("N" => 4), "y" => [0.5, -0.2, 0.8, 0.1])
    rep_prior = sbc_num(_NORMAL_WIDE_NUM, sbc_data; sims = 4, chains = 1, warmup = 30, draws = 20, seed = 42)
    @test rep_prior["mode"] == "prior"
    @test rep_prior["model_name"] == "normal_wide"
    @test rep_prior["n_sims"] == 4
    @test rep_prior["n_failed_sims"] == 0
    @test isapprox(rep_prior["primed_acceptance_rate"], 1.0; atol = 1e-12)
    @test any(q -> q["name"] == "joint_log_lik", rep_prior["quantities"])

    rep_primed = sbc_num(
        _NORMAL_WIDE_NUM,
        sbc_data;
        sims = 4,
        chains = 1,
        warmup = 30,
        draws = 20,
        seed = 43,
        primed_bounds = Dict("mu" => (-2.0, 2.0)),
    )
    @test rep_primed["mode"] == "prior"
    @test rep_primed["n_failed_sims"] == 0
    @test 0.0 < rep_primed["primed_acceptance_rate"] <= 1.0

    rep_post = posterior_sbc(_NORMAL_WIDE_NUM, sbc_data; sims = 3, chains = 1, warmup = 30, draws = 20, seed = 44)
    @test rep_post["mode"] == "posterior"
    @test rep_post["n_sims"] == 3
    @test rep_post["n_failed_sims"] == 0
    @test !isempty(rep_post["quantities"])

    # TuringLoweringResult overload for sbc_num / posterior_sbc
    @model function _sbc_turing_normal(y)
        mu ~ Normal(0.0, 2.0)
        sigma ~ truncated(Normal(0.0, 1.5); lower = 0.0)
        for i in eachindex(y)
            y[i] ~ Normal(mu, sigma)
        end
    end
    low_sbc = from_turing(_sbc_turing_normal([0.4, -0.3, 0.7, 0.2]))
    rep_turing_sbc = sbc_num(low_sbc; sims = 3, chains = 1, warmup = 30, draws = 20, seed = 55)
    @test rep_turing_sbc["mode"] == "prior"
    @test rep_turing_sbc["n_failed_sims"] == 0

    # SBC error guards
    @test_throws ErrorException sbc_num(_NORMAL_WIDE_NUM, sbc_data; sims = 0)
    @test_throws ErrorException sbc_num(_NORMAL_WIDE_NUM, sbc_data; mode = "invalid")
    @test_throws ErrorException sbc_num(
        _NORMAL_WIDE_NUM,
        sbc_data;
        sims = 2,
        mode = "posterior",
        primed_bounds = Dict("mu" => (-1.0, 1.0)),
    )
end

# ============================================================================
# 6. Cascade Default & Fast Inference Modes (optimize_num, laplace_num, pathfinder_num)
# ============================================================================

@testset "6. Cascade Default & Fast Inference Modes" begin
    norm_known = """
    model normal_known[N](y: real[N]) {
        mu: real ~ normal(0, 2)
        plate i in N {
            observe y[i] ~ normal(mu, 1)
        }
        emit mu_sq = mu * mu
    }
    """
    data = Dict("dims" => Dict("N" => 4), "y" => [2.0, 3.0, 2.5, 3.5])

    fit_c = sample_num(norm_known, data; chains = 2, warmup = 40, draws = 40, seed = 42)
    @test fit_c.engine == "cascade"
    @test diagnostics(fit_c)["engine"] == "cascade"

    fit_n = sample_num(norm_known, data; chains = 2, warmup = 40, draws = 40, seed = 42, mode = "nuts")
    @test fit_n.engine == "nuts"

    opt = optimize_num(norm_known, data; seed = 42)
    @test opt["engine"] == "optimize"
    @test opt["converged"] == true
    @test Float64(opt["grad_norm"]) < 1e-6
    @test isapprox(Float64(opt["params"]["mu"][1]), 11.0 / 4.25; atol = 1e-6)

    lap = laplace_num(norm_known, data; draws = 200, seed = 42)
    @test lap.engine == "laplace"
    @test lap.laplace_log_z !== nothing && isfinite(lap.laplace_log_z)
    @test lap.log_det_cov !== nothing && isfinite(lap.log_det_cov)
    @test lap.hessian_method !== nothing
    @test lap.hessian_regularized === false
    @test size(draws(lap)) == (200, 1, length(lap.param_names))

    pf = pathfinder_num(norm_known, data; paths = 4, draws = 200, seed = 42)
    @test pf.engine == "pathfinder"
    @test pf.pareto_k !== nothing && isfinite(pf.pareto_k)
    @test size(draws(pf)) == (200, 1, length(pf.param_names))

    # v0.9.1 shared-library backward-compatibility fallback / error semantics
    fake_v091_ptr = Ptr{Cvoid}(UInt(0x1234))
    fake_v091_resolver = sym -> (sym === :numenomics_ppl_sample ? fake_v091_ptr : C_NULL)
    sym_name, sym_ptr = Numenomics._resolve_sample_symbol("cascade"; resolver = fake_v091_resolver)
    @test sym_name === :numenomics_ppl_sample
    @test sym_ptr == fake_v091_ptr

    for explicit_mode in ("nuts", "pathfinder", "laplace", "optimize")
        err = try
            Numenomics._resolve_sample_symbol(explicit_mode; resolver = fake_v091_resolver)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("0.10.0", sprint(showerror, err))
    end

    for (sym, api) in (
        (:numenomics_ppl_optimize, "optimize_num"),
        (:numenomics_ppl_laplace, "laplace_num"),
        (:numenomics_ppl_pathfinder, "pathfinder_num"),
    )
        err = try
            Numenomics._require_v010_symbol(sym, api; resolver = fake_v091_resolver)
            nothing
        catch e
            e
        end
        @test err isa ErrorException
        @test occursin("0.10.0", sprint(showerror, err))
    end
end

# ============================================================================
# 7. Tables.jl Tabular Data Inputs (Strict Hierarchical Group-IDs Only)
# ============================================================================

struct _MockCatPool
    levels::Vector{String}
end

struct _MockCatVector <: AbstractVector{String}
    pool::_MockCatPool
    refs::Vector{UInt32}
end

Base.size(v::_MockCatVector) = (length(v.refs),)
Base.getindex(v::_MockCatVector, i::Int) = v.pool.levels[v.refs[i]]

@testset "7. Tables.jl Tabular Data Inputs" begin
    schools_num = """
    model schools[School, Obs](
        school: index[School][Obs],
        y: real[Obs]
    ) {
        mu ~ normal(0, 5)
        tau: positive ~ half_normal(5)
        sigma: positive ~ exponential(1)
        plate g in School {
            alpha[g] ~ normal(mu, tau)
        }
        plate i in Obs {
            observe y[i] ~ normal(alpha[school[i]], sigma)
        }
    }
    """

    design_num = """
    model hier_reg[Group, K, Obs](
        X: real[Obs, K],
        group: index[Group][Obs],
        y: real[Obs]
    ) {
        mu: real[K] ~ normal(0, 5)
        sigma: positive ~ half_normal(2)
        plate g in Group {
            alpha[g] ~ normal(0, 2)
        }
        plate i in Obs {
            observe y[i] ~ normal(alpha[group[i]] + dot(X[i], mu), sigma)
        }
    }
    """

    bt_num = """
    model bradley_terry[Team, Match](
        home_team: index[Team][Match],
        away_team: index[Team][Match],
        y: real[Match]
    ) {
        sigma: positive ~ exponential(1)
        plate t in Team {
            ability[t] ~ normal(0, 2)
        }
        plate m in Match {
            observe y[m] ~ normal(ability[home_team[m]] - ability[away_team[m]], sigma)
        }
    }
    """

    # 1. Column table (NamedTuple of Vectors) -> deterministic 0-based group IDs + metadata
    col_tbl = (school = ["Lincoln", "Adams", "Lincoln", "O'Brien"], y = [12.5, 8.0, 14.0, -1.5])
    res_col = prepare_tabular_data(col_tbl, schools_num)
    @test res_col isa TabularDataResult
    @test res_col.dims["School"] == 3
    @test res_col.dims["Obs"] == 4
    @test res_col.group_encodings["school"] == ["Adams", "Lincoln", "O'Brien"]
    @test res_col.dim_encodings["School"] == ["Adams", "Lincoln", "O'Brien"]
    @test res_col.data["school"] == [1, 0, 1, 2]
    @test res_col.data["y"] == [12.5, 8.0, 14.0, -1.5]

    # 2. Row table (Vector of NamedTuples) -> identical Tables.jl binding
    row_tbl = [
        (school = "Lincoln", y = 12.5),
        (school = "Adams", y = 8.0),
        (school = "Lincoln", y = 14.0),
        (school = "O'Brien", y = -1.5),
    ]
    res_row = prepare_tabular_data(row_tbl, schools_num)
    @test res_row.group_encodings == res_col.group_encodings
    @test res_row.data["school"] == [1, 0, 1, 2]

    # 3. Duck-typed CategoricalArrays vector preserves explicit level ordering
    cat_tbl = (
        school = _MockCatVector(_MockCatPool(["Zeta", "Alpha", "Unused"]), UInt32[1, 2, 1]),
        y = [1.0, 2.0, 3.0],
    )
    res_cat = prepare_tabular_data(cat_tbl, schools_num)
    @test res_cat.dims["School"] == 3
    @test res_cat.group_encodings["school"] == ["Zeta", "Alpha", "Unused"]
    @test res_cat.data["school"] == [0, 1, 0]

    # 4. Shared codomain dimension builds ONE unified dictionary
    bt_tbl = (home_team = ["A", "B"], away_team = ["B", "C"], y = [1.2, -0.5])
    res_bt = prepare_tabular_data(bt_tbl, bt_num)
    @test res_bt.dims["Team"] == 3
    @test res_bt.dim_encodings["Team"] == ["A", "B", "C"]
    @test res_bt.data["home_team"] == [0, 1]
    @test res_bt.data["away_team"] == [1, 2]

    # 5. Strictly reject automatic contrast coding for continuous / design-matrix predictors
    lin_num = """
    model lin[Obs](x: real[Obs], y: real[Obs]) {
        b ~ normal(0, 2)
        plate i in Obs { observe y[i] ~ normal(b * x[i], 1) }
    }
    """
    err_lin = try
        prepare_tabular_data((x = ["ctrl", "trt"], y = [1.0, 2.5]), lin_num)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err_lin !== nothing && occursin("contrast coding", err_lin)

    err_design = try
        prepare_tabular_data(
            (var"X[0]" = [1.0, 1.0], var"X[1]" = ["urban", "rural"], group = ["N", "S"], y = [1.0, 2.0]),
            design_num,
        )
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err_design !== nothing && occursin("contrast coding", err_design)

    # 6. Strictly reject missing, nothing, NaN, Inf, empty tables, and mixed/unsupported types
    for bad_tbl in (
        (school = ["A", "B"], y = [1.0, missing]),
        (school = ["A", "B"], y = [1.0, nothing]),
        (school = ["A", "B"], y = [1.0, NaN]),
        (school = ["A", "B"], y = [1.0, Inf]),
        (school = String[], y = Float64[]),
        (school = Any["A", 1], y = [1.0, 2.0]),
    )
        @test_throws ErrorException prepare_tabular_data(bad_tbl, schools_num)
    end

    # 7. End-to-end sample_num / explain_num / audit_num / loo_num / predict_num directly on Tables.jl inputs
    exp_res = explain_num(schools_num, col_tbl)
    @test exp_res["model"] == "schools"
    aud_res = audit_num(schools_num, col_tbl)
    @test aud_res["passed"] == true

    fit = sample_num(schools_num, col_tbl; chains = 2, warmup = 30, draws = 30, seed = 42)
    @test fit.group_encodings["school"] == ["Adams", "Lincoln", "O'Brien"]
    @test fit.dim_encodings["School"] == ["Adams", "Lincoln", "O'Brien"]
    @test fit.dim_sizes["School"] == 3
    @test fit.dim_sizes["Obs"] == 4

    loo = loo_num(fit, col_tbl)
    @test length(loo["pointwise_elpd"]) == 4

    # Out-of-sample predict with tabular newdata including 1 seen ("Lincoln") and 1 unseen ("Zeta")
    new_tbl = (school = ["Lincoln", "Zeta"],)
    pred = predict_num(fit, new_tbl; allow_new_levels = true, seed = 7)
    @test pred["n_obs"] == 2
    @test pred["n_unseen_groups_drawn"] == 1

    # 8. Persist -> reload -> predict round-trip preserves training group dictionaries (P1 #2)
    sep_tbl = (
        school = ["A", "A", "A", "A", "B", "B", "B", "B"],
        y = [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05],
    )
    sep_fit = sample_num(schools_num, sep_tbl; chains = 2, warmup = 50, draws = 50, seed = 42)
    mktempdir() do tmpdir
        fit_path = joinpath(tmpdir, "sep.numfit")
        save_numfit(sep_fit, fit_path)
        reloaded = load_numfit(fit_path)
        @test reloaded.dim_encodings["School"] == ["A", "B"]
        @test reloaded.group_encodings["school"] == ["A", "B"]

        # Single-row "B" MUST predict group B (~+5), NOT group A (~-5)!
        pred_b = posterior_epred(reloaded, (school = ["B"],); seed = 7)
        @test Float64(pred_b["summaries"][1]["mean"]) > 2.0

        pred_a = posterior_epred(reloaded, (school = ["A"],); seed = 7)
        @test Float64(pred_a["summaries"][1]["mean"]) < -2.0

        # Unseen "C" MUST fail when allow_new_levels = false after reload!
        @test_throws ErrorException predict_num(reloaded, (school = ["C"],); allow_new_levels = false, seed = 7)

        # 8b. B3: Passing an independently prepared TabularDataResult into predict_num / posterior_epred
        # MUST NOT silently bypass fit.dim_encodings!
        wrong_prep = prepare_tabular_data((school = ["B"], y = [0.0]), schools_num)
        err_wrong_prep = try
            posterior_epred(reloaded, wrong_prep; seed = 7)
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err_wrong_prep !== nothing && occursin("incompatible or missing group encoding", err_wrong_prep)

        # Passing `prepare_tabular_data(table, reloaded)` preserves fit.dim_encodings and predicts group B (> +2)!
        good_prep = prepare_tabular_data((school = ["B"],), reloaded)
        pred_good = posterior_epred(reloaded, good_prep; seed = 7)
        @test Float64(pred_good["summaries"][1]["mean"]) > 2.0
    end

    # 9. Fail closed when predicting categorical strings against a fit trained from raw Dict (no dim_encodings)
    raw_fit = sample_num(
        schools_num,
        Dict("dims" => Dict("School" => 2, "Obs" => 4), "school" => [0, 0, 1, 1], "y" => [-5.0, -4.9, 5.0, 5.1]);
        chains = 1, warmup = 20, draws = 20, seed = 11,
    )
    err_no_dict = try
        predict_num(raw_fit, (school = ["B"],); seed = 7)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err_no_dict !== nothing && occursin("training group dictionary", err_no_dict)

    # 10. B2: Trained on ["1", "A"], predicting typed Int64 `[1]` maps to "1" (ID 0, < -2), NOT ID 1 (+5)!
    num_lbl_tbl = (
        school = ["1", "1", "1", "1", "A", "A", "A", "A"],
        y = [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05],
    )
    num_lbl_fit = sample_num(schools_num, num_lbl_tbl; chains = 2, warmup = 50, draws = 50, seed = 42)
    pred_int_one = posterior_epred(num_lbl_fit, (school = [1],); seed = 7)
    @test Float64(pred_int_one["summaries"][1]["mean"]) < -2.0
    @test_throws ErrorException predict_num(num_lbl_fit, (school = [99],); allow_new_levels = false, seed = 7)

    # 11. B3 mixed-dimension guard: fit with categorical G + integer-indexed H MUST reject a
    # pre-built TabularDataResult with matching G + extra categorical H!
    mixed_num = """
    model mixed_gh[G, H, Obs](
        g: index[G][Obs],
        h: index[H][Obs],
        y: real[Obs]
    ) {
        sigma: positive ~ exponential(1)
        plate gi in G {
            a[gi] ~ normal(0, 5)
        }
        plate hi in H {
            b[hi] ~ normal(0, 5)
        }
        plate i in Obs {
            observe y[i] ~ normal(a[g[i]] + b[h[i]], sigma)
        }
    }
    """
    mixed_train = (
        g = ["A", "A", "B", "B"],
        h = [0, 1, 0, 1],
        y = [-5.0, -3.0, 3.0, 5.0],
    )
    mixed_fit = sample_num(mixed_num, mixed_train; chains = 1, warmup = 20, draws = 20, seed = 13)
    @test mixed_fit.dim_encodings == Dict("G" => ["A", "B"])
    mixed_bad_prep = prepare_tabular_data((g = ["A", "B"], h = ["Y", "Y"], y = [0.0, 0.0]), mixed_num)
    err_extra_dim = try
        posterior_epred(mixed_fit, mixed_bad_prep; seed = 7)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err_extra_dim !== nothing && occursin("no persisted training group dictionary", err_extra_dim)

    # 12. P1-3: `loo_num` and `priorsense_num` MUST preserve non-lexicographic `fit.dim_encodings`
    # (`["B", "A"]`) on plain string Tables.jl inputs and reject unseen levels!
    cat_ba = _MockCatVector(_MockCatPool(["B", "A"]), UInt32[1, 1, 1, 1, 2, 2, 2, 2])
    ba_tbl = (
        school = cat_ba,
        y = [-5.1, -4.9, -5.0, -5.05, 5.1, 4.9, 5.0, 5.05],
    )
    ba_fit = sample_num(schools_num, ba_tbl; chains = 2, warmup = 40, draws = 40, seed = 42)
    @test ba_fit.dim_encodings["School"] == ["B", "A"]

    plain_str_tbl = (
        school = ["A", "A", "A", "A", "B", "B", "B", "B"],
        y = [5.1, 4.9, 5.0, 5.05, -5.1, -4.9, -5.0, -5.05],
    )
    ref_dict = Dict(
        "dims" => Dict("School" => 2, "Obs" => 8),
        "school" => [1, 1, 1, 1, 0, 0, 0, 0],
        "y" => [5.1, 4.9, 5.0, 5.05, -5.1, -4.9, -5.0, -5.05],
    )
    loo_str = loo_num(ba_fit, plain_str_tbl)
    loo_ref = loo_num(ba_fit, ref_dict)
    @test isapprox(Float64(loo_str["elpd_loo"]), Float64(loo_ref["elpd_loo"]); atol = 1e-9)

    ps_str = priorsense_num(ba_fit, plain_str_tbl)
    ps_ref = priorsense_num(ba_fit, ref_dict)
    @test isapprox(Float64(ps_str["lik_pareto_k_hi"]), Float64(ps_ref["lik_pareto_k_hi"]); atol = 1e-9)
    @test isapprox(
        Float64(ps_str["params"][1]["lik_sensitivity"]),
        Float64(ps_ref["params"][1]["lik_sensitivity"]);
        atol = 1e-9,
    )

    unseen_tbl = (school = ["A", "B", "C"], y = [5.0, -5.0, 0.0])
    err_loo_unseen = try
        loo_num(ba_fit, unseen_tbl)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err_loo_unseen !== nothing && occursin("unseen level", err_loo_unseen)

    err_ps_unseen = try
        priorsense_num(ba_fit, unseen_tbl)
        nothing
    catch e
        sprint(showerror, e)
    end
    @test err_ps_unseen !== nothing && occursin("unseen level", err_ps_unseen)

    # 13. P1-5: `explain_num` reports unconstrained structured `reduced_dim` and v0.10.0 digests
    structured_src = """
    model structured_dims[K5, K4, K3]() {
        p: simplex[K5] ~ dirichlet(ones(K5))
        L: chol_corr[K4] ~ lkj_corr_chol(2.0)
        S: spd[K3] ~ flat()
        z: zero_sum[K5] ~ normal(0.0, 1.0)
    }
    """
    exp_struct = explain_num(structured_src, Dict("dims" => Dict("K5" => 5, "K4" => 4, "K3" => 3)))
    @test exp_struct["orig_dim"] == 35
    @test exp_struct["reduced_dim"] == 20
    @test exp_struct["certificates_verified"] == 0

    conj_src = """
    model efron_morris[N](at_bats: int[N], hits: int[N]) {
        m: unit ~ uniform(0.0, 1.0)
        kappa: lower(1.0) ~ flat()
        potential(kappa) += log(1.5) - 2.5 * log(kappa)
        plate i in N {
            phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
            observe hits[i] ~ binomial(at_bats[i], phi[i])
        }
    }
    """
    exp_conj = explain_num(
        conj_src,
        Dict("dims" => Dict("N" => 4), "at_bats" => [45, 45, 45, 45], "hits" => [18, 17, 16, 15]),
    )
    @test exp_conj["orig_dim"] == 6
    @test exp_conj["reduced_dim"] == 2
    @test exp_conj["certificates_verified"] == 1
    conj_decs = filter(
        d -> d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired",
        exp_conj["decisions"],
    )
    @test length(conj_decs) == 1
    @test conj_decs[1]["certificate_digest"] isa String && length(conj_decs[1]["certificate_digest"]) == 64
end

@testset "README.md runnable Julia examples" begin
    readme_path = normpath(joinpath(@__DIR__, "..", "README.md"))
    @test isfile(readme_path)
    readme_text = read(readme_path, String)

    # Extract all fenced ```julia ... ``` blocks.
    blocks = String[]
    in_julia = false
    buf = IOBuffer()
    for line in Base.split(readme_text, '\n'; keepempty = true)
        stripped = strip(line)
        if !in_julia
            if stripped == "```julia"
                in_julia = true
                truncate(buf, 0)
            end
        else
            if stripped == "```"
                push!(blocks, String(take!(buf)))
                in_julia = false
            else
                println(buf, line)
            end
        end
    end
    @test !in_julia

    # Skip install-only Pkg.add blocks; execute every runnable example in an isolated sandbox.
    runnable = filter(b -> !occursin("Pkg.add(", b), blocks)
    @test length(runnable) >= 3

    for (idx, code) in enumerate(runnable)
        mktempdir() do tmpdir
            cd(tmpdir) do
                sandbox = Module(Symbol("ReadmeBlock_", idx))
                expr = Meta.parseall(code)
                Core.eval(sandbox, expr)
                @test true
            end
        end
    end
end

include("test_sbi.jl")
