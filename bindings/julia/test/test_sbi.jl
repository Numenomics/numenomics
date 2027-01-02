@testset "Pure-Rust SBI (.numsbi/v1) C ABI Bindings" begin
    n = 64
    train_y = Matrix{Float64}(undef, n, 2)
    train_theta = Matrix{Float64}(undef, n, 2)
    for i in 1:n
        t = ((i - 1) / n - 0.5) * 2.0
        th0 = t
        th1 = 0.5 + 0.3 * sin(2.0 * t)
        train_theta[i, 1] = th0
        train_theta[i, 2] = th1
        train_y[i, 1] = th0 + 0.1 * ((i - 1) % 5) - 0.2
        train_y[i, 2] = th1 - 0.1 * ((i - 1) % 3) + 0.1
    end

    model = sbi_fit(
        train_y,
        train_theta;
        seed = 7,
        config = Dict("max_epochs" => 2, "hidden_dim" => 16, "batch_size" => 16),
    )
    numsbi_json = sbi_to_numsbi(
        model;
        artifact_id = "julia-test-art",
        model_id = "julia-test-model",
        simulator_version = "v1.0.0",
    )

    # Verify valid & malformed JSON
    rec = sbi_verify(numsbi_json)
    @test rec["status"] == "ACCEPTED"
    @test rec["payload_kind"] == "Prism"
    @test rec["artifact_id"] == "julia-test-art"

    bad_rec = sbi_verify("{malformed")
    @test bad_rec["status"] == "REJECTED"
    @test bad_rec["errors"][1]["code"] == "NUMSBI_INVALID_JSON"

    # Reload via sbi_load, sample, log_prob, prior_shift, diagnose
    reloaded = sbi_load(numsbi_json)
    @test reloaded.d_y == 2
    @test reloaded.d_theta == 2

    obs = [0.0, 0.5]
    samp = sbi_sample(reloaded, obs; draws = 16, seed = 11)
    @test size(samp.draws) == (16, 2)
    @test length(samp.log_qs) == 16
    @test isfinite(samp.ood_score)

    lps = sbi_log_prob(reloaded, obs, [0.0 0.5; 0.1 0.4])
    @test length(lps) == 2
    @test all(isfinite, lps)

    # P0 guard: short / mismatched obs length must fail closed with ArgumentError (never OOB read)
    @test_throws ArgumentError sbi_sample(reloaded, [0.0]; draws = 4, seed = 1)
    @test_throws ArgumentError sbi_sample(reloaded, [0.0, 0.5, 1.0]; draws = 4, seed = 1)
    @test_throws ArgumentError sbi_log_prob(reloaded, [0.0], [0.0 0.5])
    @test_throws ArgumentError sbi_log_prob(reloaded, [0.0, 0.5, 1.0], [0.0 0.5])

    ps = sbi_prior_shift(samp.draws, zeros(16); n_out = 8, seed = 19)
    @test size(ps.draws) == (8, 2)
    @test isfinite(ps.ess) && ps.ess > 1.0
    @test_throws ArgumentError sbi_prior_shift(samp.draws, zeros(16); n_out = 0, seed = 19)
    @test_throws ArgumentError sbi_prior_shift(samp.draws, zeros(16); n_out = -4, seed = 19)

    diag = sbi_diagnose(reloaded; obs = obs)
    @test diag["ok"] == true
    @test diag["artifact_id"] == "julia-test-art"
    @test isfinite(diag["observation"]["ood_score"])

    close(reloaded)
    close(model)

    # Compare models: OOD abstention suppresses Bayes factors + Matrix "y" + PosteriorSampler rejected
    m0 = [[(-3.0 + ((i % 7) - 3.0) * 0.1), (-3.0 + (((i ÷ 7) % 7) - 3.0) * 0.1)] for i in 0:104]
    m1 = [[(3.0 + ((i % 7) - 3.0) * 0.1), (3.0 + (((i ÷ 7) % 7) - 3.0) * 0.1)] for i in 0:104]
    m0_mat = permutedims(reduce(hcat, m0))
    m1_mat = permutedims(reduce(hcat, m1))
    cmp_ood = sbi_compare(Dict(
        "models" => [Dict("name" => "left", "y" => m0_mat), Dict("name" => "right", "y" => m1_mat)],
        "obs" => [500.0, -500.0],
        "alpha_ood" => 0.05,
        "epochs" => 4,
        "hidden" => 16,
    ))
    @test cmp_ood["verdict"] == "OodAbstain"
    @test cmp_ood["bf_suppressed"] == true
    @test cmp_ood["log_bayes_factors"] === nothing

    @test_throws ErrorException sbi_compare(Dict(
        "models" => [
            Dict("name" => "left", "y" => m0, "capability" => "PosteriorSampler"),
            Dict("name" => "right", "y" => m1),
        ],
        "obs" => [0.0, 0.0],
    ))

    # sbi-policy/v1 verification and 3-tier escalation routing
    p1 = sbi_escalate(; ood_rejected = false, has_explicit_likelihood = true, psis_k_hat = 0.30)
    @test p1["schema"] == "sbi-policy/v1"
    @test p1["kind"] == "escalation"
    @test p1["route"] == "accept_amortized"
    @test sbi_verify_policy(p1; raise_on_reject = true)["status"] == "ACCEPTED"

    p15 = sbi_escalate(; ood_rejected = false, has_explicit_likelihood = true, psis_k_hat = 0.60)
    @test p15["route"] == "psis_reweight"
    @test sbi_verify_policy(p15; raise_on_reject = true)["status"] == "ACCEPTED"

    p2 = sbi_escalate(;
        ood_rejected = false,
        has_explicit_likelihood = true,
        psis_k_hat = 0.85,
        target_is_heavy_tailed = true,
        base_is_heavy_tailed = true,
    )
    @test p2["route"] == "escalate_mcmc_smc"
    @test sbi_verify_policy(p2; raise_on_reject = true)["status"] == "ACCEPTED"

    p3 = sbi_escalate(; ood_rejected = true, has_explicit_likelihood = false, tsnpe_defensive_beta = 0.15)
    @test p3["route"] == "tsnpe_defensive_round"
    @test sbi_verify_policy(p3; raise_on_reject = true)["status"] == "ACCEPTED"

    bad_cmf = Dict(
        "schema" => "sbi-policy/v1",
        "kind" => "non_fm",
        "method" => "conditional_mean_flow",
        "claimed_capability" => "normalized_posterior",
        "base_head_normalized" => false,
        "psis_gate_enabled" => false,
        "base_kl_nats_x100" => 0,
        "max_hybrid_kl_nats_x100" => 200,
        "target_is_multimodal_bayesian" => false,
    )
    rec_bad = sbi_verify_policy(bad_cmf)
    @test rec_bad["status"] == "REJECTED"
    @test rec_bad["errors"][1]["code"] == "NONFM_CMF_MUST_BE_SAMPLER"
    @test_throws ErrorException sbi_verify_policy(bad_cmf; raise_on_reject = true)

    @test sbi_verify_policy("{broken")["errors"][1]["code"] == "POLICY_INVALID_JSON"
    @test sbi_verify_policy("[]")["errors"][1]["code"] == "POLICY_INVALID_KIND"
    @test_throws ArgumentError sbi_escalate(; ood_rejected = false, has_explicit_likelihood = true, psis_k_hat = NaN)
    @test_throws ArgumentError sbi_escalate(; ood_rejected = false, has_explicit_likelihood = true, psis_k_hat = true)
    @test_throws ErrorException sbi_escalate(; ood_rejected = true, has_explicit_likelihood = false, tsnpe_defensive_beta = 0.0)
end
