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

@testset "Numenomics SBI GraphIr Dense CPU Runtime" begin
    zero_lin(in_d, out_d) = Dict(
        "in_dim" => in_d,
        "out_dim" => out_d,
        "weight" => zeros(Float64, in_d * out_d),
        "bias" => zeros(Float64, out_d),
    )
    blk = Dict(
        "act_log_scale" => [0.0, 0.0],
        "act_bias" => [0.0, 0.0],
        "perm_fwd" => [1, 0],
        "perm_inv" => [1, 0],
        "d1" => 1,
        "d2" => 1,
        "net1" => Dict("fc1" => zero_lin(3, 4), "fc2" => zero_lin(4, 4), "out" => zero_lin(4, 2)),
        "net2" => Dict("fc1" => zero_lin(3, 4), "fc2" => zero_lin(4, 4), "out" => zero_lin(4, 2)),
    )
    cfg = Dict(
        "param_dim" => 2,
        "obs_dim" => 2,
        "bounds" => [Dict("kind" => "bounded", "lo" => 0.0, "hi" => 1.0), Dict("kind" => "unbounded")],
        "scaler" => Dict(
            "mean" => [0.0, 0.0],
            "scale" => [1.0, 1.0],
            "used_isotropic" => true,
            "max_to_median_std_ratio" => 1.0,
        ),
        "stage0" => Dict(
            "kind" => "ridge",
            "param_dim" => 2,
            "obs_dim" => 2,
            "mean_u" => [0.0, 0.0],
            "mean_x" => [0.0, 0.0],
            "weight" => [0.0, 0.0, 0.0, 0.0],
            "chol_lower" => [1.0, 0.0, 0.0, 1.0],
            "log_det_whiten" => 0.0,
            "selected_ridge" => nothing,
        ),
        "flow" => Dict(
            "DualCouplingEnsemble" => Dict(
                "dim" => 2,
                "cond_dim" => 2,
                "stack_weights" => [1.0],
                "members" => [Dict("blocks" => [blk], "mobius" => nothing, "low_rank_base" => nothing)],
            ),
        ),
    )
    art = Dict(
        "provenance" => Dict(
            "schema" => "numsbi/v1",
            "artifact_id" => "jl-graph-ir",
            "model_id" => "demo-2d",
            "simulator_version" => "v1",
            "backend" => "BurnWgpuVulkan",
            "arch" => "NvidiaSm120Blackwell",
            "precision" => "NativeF32",
            "burn_ge_023" => false,
            "cuda_tf32_opt_out" => false,
            "shared_autotune_cache" => false,
            "capability" => "NormalizedPosterior",
            "support_charts_fitted_in_f64" => true,
            "calibration_computed_in_f64" => true,
            "parity_evidence" => Dict(
                "LogDensity" => Dict(
                    "n_probe" => 64,
                    "n_nonfinite" => 0,
                    "median_nats" => 1e-4,
                    "p90_nats" => 2e-4,
                    "max_nats" => 4e-4,
                    "cpu32_median_nats" => 1e-4,
                    "cpu32_p90_nats" => 2e-4,
                ),
            ),
            "grad_receipt" => Dict(
                "driver_build_id" => "burn-0.22.1-wgpu",
                "op_families_checked" => true,
                "full_batch_checked" => true,
                "n_nonfinite" => 0,
                "max_rel_err" => 1e-4,
            ),
        ),
        "payload" => Dict(
            "GraphIr" => Dict(
                "topology" => "GmmCouplingFlow",
                "param_dim" => 2,
                "causal_edges" => Any[],
                "coupling_visits" => [
                    Dict("mask" => [false, true], "edges" => [[0, 1]]),
                    Dict("mask" => [true, false], "edges" => [[1, 0]]),
                ],
                "required_inversion_depth" => 2,
                "inversion_depth_executed" => 2,
                "config_json" => Numenomics.JSON3.write(cfg),
                "tensors" => [Dict("name" => "ensemble.stack_weights", "shape" => [1], "data" => [1.0])],
            ),
        ),
    )
    art_json = Numenomics.JSON3.write(art)
    @test sbi_verify(art_json)["status"] == "ACCEPTED"
    m = sbi_load(art_json)
    try
        @test m.d_theta == 2
        @test m.d_y == 2
        samp = sbi_sample(m, [0.1, -0.2]; draws = 12, seed = 7)
        @test size(samp.draws) == (12, 2)
        @test length(samp.log_qs) == 12
        @test all(0.0 .< samp.draws[:, 1] .< 1.0)
        @test isnan(samp.ood_score)
        lps = sbi_log_prob(m, [0.1, -0.2], [0.5 0.0; -0.2 0.0])
        @test isfinite(lps[1])
        @test lps[2] == -Inf
        diag = sbi_diagnose(m; obs = [0.1, -0.2])
        @test diag["payload_kind"] == "GraphIr"
        @test diag["flow_kind"] == "DualCouplingEnsemble"
        @test isfinite(Float64(diag["observation"]["stage0_log_det_whiten"]))
    finally
        close(m)
    end
end
