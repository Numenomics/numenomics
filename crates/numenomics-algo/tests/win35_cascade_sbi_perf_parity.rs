//! Win #35 permanent parity, adversarial, and benchmark suite for `cascade_sbi.rs`.

use std::hint::black_box;
use std::time::Instant;

use numenomics_algo::cascade_sbi::{
    CascadeDeepSetSbi, CascadeFlow, CascadeFlowConfig, CascadeMdn, CascadeMdnConfig,
    CascadeSbiAuto, CascadeSbiAutoConfig, DeepSetConfig,
};
use numenomics_core::rng::{PhaseDomain, Substream};

fn make_synth_pairs(n: usize, d_y: usize, d_theta: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x3500_0001, 0);
    let mut theta = vec![0.0; n * d_theta];
    let mut y = vec![0.0; n * d_y];
    for i in 0..n {
        for j in 0..d_theta {
            theta[i * d_theta + j] = rng.normal_f64();
        }
        for j in 0..d_y {
            let t0 = theta[i * d_theta + (j % d_theta)];
            let t1 = theta[i * d_theta + ((j + 1) % d_theta)];
            y[i * d_y + j] = 0.8 * t0 + 0.3 * t1 * t1 + 0.25 * rng.normal_f64();
        }
    }
    (y, theta)
}

fn make_synth_deepsets(
    n_sets: usize,
    obs_per_set: usize,
    d_x: usize,
    d_theta: usize,
    seed: u64,
) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0x3500_0002, 0);
    let mut sets = Vec::with_capacity(n_sets);
    let mut theta = vec![0.0; n_sets * d_theta];
    for m in 0..n_sets {
        for j in 0..d_theta {
            theta[m * d_theta + j] = rng.normal_f64();
        }
        let mut s = vec![0.0; obs_per_set * d_x];
        for o in 0..obs_per_set {
            for j in 0..d_x {
                let mu = theta[m * d_theta + (j % d_theta)];
                let sc = (0.3 * theta[m * d_theta + ((j + 1) % d_theta)])
                    .exp()
                    .clamp(0.2, 3.0);
                s[o * d_x + j] = mu + sc * rng.normal_f64();
            }
        }
        sets.push(s);
    }
    (sets, theta)
}

fn time_median_ms(iters: usize, mut f: impl FnMut() -> f64) -> (f64, f64) {
    let mut checksum = black_box(f());
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        checksum += black_box(f());
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2], checksum)
}

/// Adversarial test 1: `CompiledMdnHead` parity (`< 1e-13`) across `d in {1, 4, 12, 13, 24}`
/// (crossing the `d <= 12` packed lower-tri / `d > 12` `faer::Par::Seq` GEMM boundary),
/// `K in {1, 8}`, non-multiple-of-128 batch sizes, extreme scales/offsets, and determinism.
#[test]
#[allow(clippy::too_many_lines)]
fn win35_compiled_mdn_head_parity_across_dims_k_and_extreme_scales() {
    for &d in &[1_usize, 4, 12, 13, 24] {
        for &k in &[1_usize, 8] {
            let d_y = 3;
            let (tr_y, tr_th) = make_synth_pairs(32, d_y, d, 5000 + (d as u64) * 17 + (k as u64));
            let cfg = CascadeMdnConfig {
                n_components: k,
                hidden_dim: 12,
                max_epochs: 2,
                batch_size: 16,
                patience: 0,
                val_fraction: 0.0,
                seed: 700 + (d as u64) * 13 + (k as u64),
                ..CascadeMdnConfig::default()
            };
            let (mdn, _) =
                CascadeMdn::fit(&tr_y, 32, d_y, &tr_th, d, &cfg).expect("fit mdn parity");
            let y_obs = &tr_y[0..d_y];

            // Test non-multiple-of-128 batch sizes crossing b<=2 and parallel >= 256 thresholds.
            for &n in &[0_usize, 1, 2, 7, 128, 129, 260] {
                let (_, q_th) = make_synth_pairs(n.max(1), d_y, d, 9000 + (n as u64));
                let slice = &q_th[0..n * d];
                let batch_a = mdn.log_density_batch(y_obs, slice, n).expect("mdn batch a");
                let batch_b = mdn.log_density_batch(y_obs, slice, n).expect("mdn batch b");
                assert_eq!(batch_a.len(), n);
                // Bit-exact determinism across repeated parallel/serial evaluations.
                for i in 0..n {
                    assert_eq!(batch_a[i].to_bits(), batch_b[i].to_bits());
                }
                // Check against point `log_density` on first 16 + last 4 samples (fast in debug).
                let check_indices: Vec<usize> =
                    (0..n.min(16)).chain(n.saturating_sub(4)..n).collect();
                for i in check_indices {
                    let pt = mdn
                        .log_density(y_obs, &slice[i * d..(i + 1) * d])
                        .expect("mdn point");
                    let err = (batch_a[i] - pt).abs();
                    let tol = 1e-13 * pt.abs().max(1.0);
                    assert!(
                        err < tol,
                        "CompiledMdnHead parity mismatch d={d} K={k} n={n} i={i}: batch={} pt={} err={err:e}",
                        batch_a[i],
                        pt
                    );
                }
            }
        }
    }

    // Extreme standardization scales (sd_th = 1e-6 and 1e4) and large mean offsets (mu_th = 1e8).
    for &d in &[4_usize, 16] {
        let d_y = 2;
        let (tr_y, tr_th) = make_synth_pairs(24, d_y, d, 8800 + d as u64);
        let cfg = CascadeMdnConfig {
            n_components: 4,
            hidden_dim: 12,
            max_epochs: 1,
            batch_size: 16,
            patience: 0,
            val_fraction: 0.0,
            seed: 8800 + d as u64,
            ..CascadeMdnConfig::default()
        };
        let (mdn, _) = CascadeMdn::fit(&tr_y, 24, d_y, &tr_th, d, &cfg).expect("fit mdn extreme");
        let mut val = serde_json::to_value(&mdn).expect("serialize mdn");
        let mut mu_th = vec![0.0_f64; d];
        let mut sd_th = vec![1.0_f64; d];
        for j in 0..d {
            mu_th[j] = if j % 2 == 0 { 1.0e8 } else { -5.0e6 };
            sd_th[j] = if j % 3 == 0 {
                1.0e-6
            } else if j % 3 == 1 {
                1.0e4
            } else {
                0.75
            };
        }
        let log_det: f64 = sd_th.iter().map(|s| s.ln()).sum();
        val["mu_th"] = serde_json::json!(mu_th);
        val["sd_th"] = serde_json::json!(sd_th);
        val["log_det_sd_th"] = serde_json::json!(log_det);
        let extreme_mdn: CascadeMdn = serde_json::from_value(val).expect("deserialize extreme mdn");

        let mut rng = Substream::new(8899 + d as u64, PhaseDomain::Pilot, 0, 0);
        let n = 16_usize;
        let mut q_th = vec![0.0; n * d];
        for i in 0..n {
            for j in 0..d {
                q_th[i * d + j] = mu_th[j] + sd_th[j] * rng.normal_f64();
            }
        }
        let y_obs = &tr_y[0..d_y];
        let batch = extreme_mdn
            .log_density_batch(y_obs, &q_th, n)
            .expect("extreme batch");
        for i in 0..n {
            let pt = extreme_mdn
                .log_density(y_obs, &q_th[i * d..(i + 1) * d])
                .expect("extreme pt");
            let err = (batch[i] - pt).abs();
            let tol = 1e-13 * pt.abs().max(1.0);
            assert!(
                err < tol,
                "extreme scale CompiledMdnHead d={d} i={i}: batch={} pt={} err={err:e}",
                batch[i],
                pt
            );
        }
    }
}

/// Adversarial test 2: `CascadeFlow::log_density_batch` & `sample_eval_batch` parity across
/// non-multiple-of-64 batch sizes (`N in {0, 1, 2, 7, 64, 65, 130}`), RQS vs Affine, empty vs
/// Haar-orthogonal rotations, linear tails outside `[-B, B]`, exact knot boundaries, and
/// S4/S10 extreme derivatives (`1e200`) with `K = 8` bins.
#[test]
#[allow(clippy::too_many_lines)]
fn win35_flow_batch_rotations_tails_boundaries_and_extreme_derivs() {
    let d_y = 3;
    let d_th = 4;
    let (tr_y, tr_th) = make_synth_pairs(32, d_y, d_th, 6100);
    let y_obs = &tr_y[0..d_y];

    for &use_rqs in &[true, false] {
        let cfg = CascadeFlowConfig {
            n_blocks: 3,
            hidden_dim: 12,
            max_epochs: 2,
            batch_size: 16,
            patience: 0,
            val_fraction: 0.0,
            seed: 6100 + u64::from(use_rqs),
            use_rqs,
            ..CascadeFlowConfig::default()
        };
        let (flow_rot, _) = CascadeFlow::fit(&tr_y, 32, d_y, &tr_th, d_th, &cfg).expect("fit flow");

        // Also build an empty-rotation variant (testing the zero-copy fast skip when `rot.is_empty()`).
        let mut flow_json = serde_json::to_value(&flow_rot).expect("serialize flow");
        for blk in flow_json["blocks"].as_array_mut().expect("blocks array") {
            blk["rot"] = serde_json::json!([]);
        }
        let flow_norot: CascadeFlow =
            serde_json::from_value(flow_json).expect("deserialize norot flow");

        for (label, flow) in [("haar_rot", &flow_rot), ("empty_rot", &flow_norot)] {
            for &n in &[0_usize, 1, 2, 7, 64, 65, 130] {
                let (_, mut q_th) = make_synth_pairs(n.max(1), d_y, d_th, 6200 + n as u64);
                // Inject linear-tail outliers (outside [-5, 5]) and exact boundary hits into batch.
                if n >= 3 {
                    for j in 0..d_th {
                        q_th[j] = 25.0 * if j % 2 == 0 { 1.0 } else { -1.0 };
                        q_th[d_th + j] = 5.0 * if j % 2 == 0 { 1.0 } else { -1.0 };
                        q_th[2 * d_th + j] = 0.0;
                    }
                }
                let slice = &q_th[0..n * d_th];
                let batch_a = flow
                    .log_density_batch(y_obs, slice, n)
                    .expect("flow batch a");
                let batch_b = flow
                    .log_density_batch(y_obs, slice, n)
                    .expect("flow batch b");
                assert_eq!(batch_a.len(), n);
                for i in 0..n {
                    assert!(batch_a[i].is_finite());
                    assert_eq!(batch_a[i].to_bits(), batch_b[i].to_bits());
                }
                let check_idx: Vec<usize> = (0..n.min(6)).chain(n.saturating_sub(3)..n).collect();
                for i in check_idx {
                    let pt = flow
                        .log_density(y_obs, &slice[i * d_th..(i + 1) * d_th])
                        .expect("flow pt");
                    let err = (batch_a[i] - pt).abs();
                    assert!(
                        err < 1e-12 * pt.abs().max(1.0),
                        "flow parity mismatch use_rqs={use_rqs} {label} n={n} i={i}: batch={} pt={} err={err:e}",
                        batch_a[i],
                        pt
                    );
                }
            }

            // Round-trip `sample_eval_batch` -> `log_density_batch` on parallel N = 130 (> 128).
            let (draws_a, lq_a) = flow
                .sample_eval_batch(y_obs, 1, 130, 4242)
                .expect("sample_eval_batch a");
            let (draws_b, lq_b) = flow
                .sample_eval_batch(y_obs, 1, 130, 4242)
                .expect("sample_eval_batch b");
            assert_eq!(
                draws_a, draws_b,
                "sample_eval_batch must be bit-deterministic"
            );
            assert_eq!(
                lq_a, lq_b,
                "sample_eval_batch log_q must be bit-deterministic"
            );
            let lq_rt = flow
                .log_density_batch(y_obs, &draws_a, 130)
                .expect("round-trip log_density_batch");
            for i in 0..130 {
                assert!(
                    (lq_rt[i] - lq_a[i]).abs() < 1e-10,
                    "round-trip mismatch use_rqs={use_rqs} {label} i={i}: rt={} orig={}",
                    lq_rt[i],
                    lq_a[i]
                );
            }
        }
    }

    // Extreme RQS derivative (1e200 S4/S10 guard) end-to-end inside a K=8 CascadeFlow.
    let cfg8 = CascadeFlowConfig {
        n_blocks: 2,
        hidden_dim: 8,
        max_epochs: 1,
        batch_size: 16,
        patience: 0,
        val_fraction: 0.0,
        seed: 6300,
        use_rqs: true,
        ..CascadeFlowConfig::default()
    };
    let (flow_base, _) =
        CascadeFlow::fit(&tr_y, 32, d_y, &tr_th, d_th, &cfg8).expect("fit flow base");
    let mut fj = serde_json::to_value(&flow_base).expect("to_value");
    let n_bins = 10_usize;
    let stride = 3 * n_bins - 1;
    for blk in fj["blocks"].as_array_mut().expect("blocks") {
        // Zero out l_out weights and set all interior derivative biases to 1e200!
        if let Some(w_arr) = blk["l_out"]["w"].as_array_mut() {
            for v in w_arr {
                *v = serde_json::json!(0.0);
            }
        }
        if let Some(b_arr) = blk["l_out"]["b"].as_array_mut() {
            let n_tr = b_arr.len() / stride;
            for k in 0..n_tr {
                for m in 0..(n_bins - 1) {
                    b_arr[k * stride + 2 * n_bins + m] = serde_json::json!(1.0e200);
                }
            }
        }
    }
    let extreme_flow: CascadeFlow = serde_json::from_value(fj).expect("extreme 1e200 flow");
    let (s_ext, lq_ext) = extreme_flow
        .sample(y_obs, 16, 999)
        .expect("extreme 1e200 sample");
    let lq_ext_batch = extreme_flow
        .log_density_batch(y_obs, &s_ext, 16)
        .expect("extreme 1e200 log_density_batch");
    for i in 0..16 {
        assert!(
            s_ext[i * d_th..(i + 1) * d_th]
                .iter()
                .all(|v| v.is_finite())
                && lq_ext[i].is_finite()
                && lq_ext_batch[i].is_finite(),
            "1e200 extreme-derivative flow produced non-finite output at {i}"
        );
    }
}

/// Adversarial test 3: `CascadeDeepSetSbi` full-batch pre-encoded training, variable-`N`
/// permutation invariance, determinism, and `CascadeSbiAuto` non-nested parallel training.
#[test]
fn win35_deepset_and_sbi_auto_parity_and_determinism() {
    // 1. Variable-N DeepSet training with full-batch pre-encoded path.
    let mut rng = Substream::new(2026_3503, PhaseDomain::Pilot, 0, 0);
    let n_sets = 36_usize;
    let d_x = 3_usize;
    let d_th = 4_usize;
    let mut raw_sets: Vec<Vec<f64>> = Vec::with_capacity(n_sets);
    let mut tr_th = Vec::with_capacity(n_sets * d_th);
    for m in 0..n_sets {
        let n_obs = 3 + (m % 15); // variable N in 3..=17
        let mut th = vec![0.0; d_th];
        for v in &mut th {
            *v = rng.normal_f64();
        }
        tr_th.extend_from_slice(&th);
        let mut s = vec![0.0; n_obs * d_x];
        for o in 0..n_obs {
            for j in 0..d_x {
                s[o * d_x + j] = th[j % d_th] + 0.4 * rng.normal_f64();
            }
        }
        raw_sets.push(s);
    }
    let set_refs: Vec<&[f64]> = raw_sets.iter().map(Vec::as_slice).collect();
    let ds_cfg = DeepSetConfig {
        embed_dim: 12,
        summary_dim: 8,
        hidden_dim: 16,
        n_components: 2,
        max_epochs: 4,
        batch_size: 12,
        patience: 0,
        val_fraction: 0.15,
        seed: 3503,
        ..DeepSetConfig::default()
    };
    let (ds_a, sum_a) =
        CascadeDeepSetSbi::fit(&set_refs, d_x, &tr_th, d_th, &ds_cfg).expect("fit ds a");
    let (ds_b, sum_b) =
        CascadeDeepSetSbi::fit(&set_refs, d_x, &tr_th, d_th, &ds_cfg).expect("fit ds b");
    assert!(sum_a.best_val_nll.is_finite());
    assert!((sum_a.best_val_nll - sum_b.best_val_nll).abs() < 1e-12);
    assert!((sum_a.final_train_nll - sum_b.final_train_nll).abs() < 1e-12);

    // Exact permutation invariance on N = 11 set.
    let obs = &raw_sets[8];
    let n_obs = obs.len() / d_x;
    let mut perm_obs = Vec::with_capacity(obs.len());
    for i in (0..n_obs).rev() {
        perm_obs.extend_from_slice(&obs[i * d_x..(i + 1) * d_x]);
    }
    let enc_a = ds_a.encoder.encode_set(obs, n_obs).expect("enc a");
    let enc_b = ds_a.encoder.encode_set(&perm_obs, n_obs).expect("enc b");
    for (k, (&a, &b)) in enc_a.iter().zip(enc_b.iter()).enumerate() {
        assert!((a - b).abs() < 1e-12, "perm mismatch at {k}: {a} vs {b}");
    }
    let (draws, lqs) = ds_a.sample(obs, n_obs, 16, 55).expect("ds sample");
    let (draws2, lqs2) = ds_b.sample(obs, n_obs, 16, 55).expect("ds sample b");
    for i in 0..16 {
        assert!((lqs[i] - lqs2[i]).abs() < 1e-10);
        let pt = ds_a
            .log_density(obs, n_obs, &draws[i * d_th..(i + 1) * d_th])
            .expect("ds pt");
        assert!((pt - lqs[i]).abs() < 1e-12);
        for j in 0..d_th {
            assert!((draws[i * d_th + j] - draws2[i * d_th + j]).abs() < 1e-10);
        }
    }

    // 2. Compact CascadeSbiAuto fit exercising outer parallel pool with non-nested inner workers.
    let (auto_y, auto_th) = make_synth_pairs(40, 3, 3, 3504);
    let auto_cfg = CascadeSbiAutoConfig {
        n_components: 2,
        n_flow_blocks: 2,
        hidden_dim: 12,
        max_epochs: 3,
        seed: 3504,
    };
    let (auto_m, auto_sum) =
        CascadeSbiAuto::fit(&auto_y, 40, 3, &auto_th, 3, &auto_cfg).expect("fit auto");
    assert!(auto_sum.best_val_nll.is_finite());
    let (s_auto, lq_auto) = auto_m
        .sample_eval_batch(&auto_y[0..3], 1, 12, 888)
        .expect("auto sample");
    for i in 0..12 {
        let pt = auto_m
            .log_density(&auto_y[0..3], &s_auto[i * 3..(i + 1) * 3])
            .expect("auto pt");
        assert!(
            (pt - lq_auto[i]).abs() < 1e-10,
            "auto log_density mismatch at {i}: {pt} vs {}",
            lq_auto[i]
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
#[ignore = "Run explicitly in --release under flock ~/.cache/10wh/timing.lock for Win #35 timings"]
fn bench_win35_timings() {
    let threads = std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "default".to_owned());
    println!("=== Win #35 cascade_sbi benchmark (RAYON_NUM_THREADS={threads}) ===");

    // 1. CascadeFlow::log_density_batch & sample_eval_batch
    {
        let (tr_y, tr_th) = make_synth_pairs(256, 16, 16, 101);
        let cfg = CascadeFlowConfig {
            n_blocks: 6,
            hidden_dim: 128,
            max_epochs: 1,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.0,
            seed: 101,
            use_rqs: true,
            ..CascadeFlowConfig::default()
        };
        let (flow, _) = CascadeFlow::fit(&tr_y, 256, 16, &tr_th, 16, &cfg).expect("fit flow 16d");
        let (q_y, q_th) = make_synth_pairs(4000, 16, 16, 201);
        let (ms, chk) = time_median_ms(5, || {
            let lq = flow
                .log_density_batch(&q_y[..16], &q_th, 4000)
                .expect("ldb");
            lq.iter().sum()
        });
        println!("flow_ldb_rqs_16d_h128_4k:    {ms:8.2} ms  (sum={chk:.4})");

        let (ms_s, chk_s) = time_median_ms(5, || {
            let (s, lq) = flow
                .sample_eval_batch(&q_y[..16], 1, 4000, 777)
                .expect("seb");
            s[0] + lq.iter().sum::<f64>()
        });
        println!("flow_seb_rqs_16d_h128_4k:    {ms_s:8.2} ms  (sum={chk_s:.4})");
    }

    {
        let (tr_y, tr_th) = make_synth_pairs(256, 8, 8, 102);
        let cfg = CascadeFlowConfig {
            n_blocks: 6,
            hidden_dim: 64,
            max_epochs: 1,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.0,
            seed: 102,
            use_rqs: true,
            ..CascadeFlowConfig::default()
        };
        let (flow, _) = CascadeFlow::fit(&tr_y, 256, 8, &tr_th, 8, &cfg).expect("fit flow 8d");
        let (q_y, q_th) = make_synth_pairs(4000, 8, 8, 202);
        let (ms, chk) = time_median_ms(5, || {
            let lq = flow.log_density_batch(&q_y[..8], &q_th, 4000).expect("ldb");
            lq.iter().sum()
        });
        println!("flow_ldb_rqs_8d_h64_4k:      {ms:8.2} ms  (sum={chk:.4})");
    }

    {
        let (tr_y, tr_th) = make_synth_pairs(256, 8, 8, 103);
        let cfg = CascadeFlowConfig {
            n_blocks: 6,
            hidden_dim: 64,
            max_epochs: 1,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.0,
            seed: 103,
            use_rqs: false,
            ..CascadeFlowConfig::default()
        };
        let (flow, _) = CascadeFlow::fit(&tr_y, 256, 8, &tr_th, 8, &cfg).expect("fit aff 8d");
        let (q_y, q_th) = make_synth_pairs(4000, 8, 8, 203);
        let (ms, chk) = time_median_ms(5, || {
            let lq = flow.log_density_batch(&q_y[..8], &q_th, 4000).expect("ldb");
            lq.iter().sum()
        });
        println!("flow_ldb_aff_8d_h64_4k:      {ms:8.2} ms  (sum={chk:.4})");
    }

    // 2. CascadeMdn::log_density_batch
    {
        let (tr_y, tr_th) = make_synth_pairs(256, 16, 16, 104);
        let cfg = CascadeMdnConfig {
            n_components: 8,
            hidden_dim: 128,
            max_epochs: 1,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.0,
            seed: 104,
            ..CascadeMdnConfig::default()
        };
        let (mdn, _) = CascadeMdn::fit(&tr_y, 256, 16, &tr_th, 16, &cfg).expect("fit mdn 16d");
        let (q_y, q_th) = make_synth_pairs(10_000, 16, 16, 204);
        let (ms, chk) = time_median_ms(5, || {
            let lq = mdn
                .log_density_batch(&q_y[..16], &q_th, 10_000)
                .expect("mdn ldb");
            lq.iter().sum()
        });
        println!("mdn_ldb_16d_k8_h128_10k:     {ms:8.2} ms  (sum={chk:.4})");
    }

    {
        let (tr_y, tr_th) = make_synth_pairs(256, 16, 32, 105);
        let cfg = CascadeMdnConfig {
            n_components: 8,
            hidden_dim: 128,
            max_epochs: 1,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.0,
            seed: 105,
            ..CascadeMdnConfig::default()
        };
        let (mdn, _) = CascadeMdn::fit(&tr_y, 256, 16, &tr_th, 32, &cfg).expect("fit mdn 32d");
        let (q_y, q_th) = make_synth_pairs(10_000, 16, 32, 205);
        let (ms, chk) = time_median_ms(5, || {
            let lq = mdn
                .log_density_batch(&q_y[..16], &q_th, 10_000)
                .expect("mdn ldb");
            lq.iter().sum()
        });
        println!("mdn_ldb_32d_k8_10k:          {ms:8.2} ms  (sum={chk:.4})");
    }

    // 3. Training fit
    {
        let (tr_y, tr_th) = make_synth_pairs(2000, 16, 16, 301);
        let cfg = CascadeFlowConfig {
            n_blocks: 6,
            hidden_dim: 128,
            max_epochs: 10,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.10,
            seed: 301,
            use_rqs: true,
            ..CascadeFlowConfig::default()
        };
        let t0 = Instant::now();
        let (_, sum) = CascadeFlow::fit(&tr_y, 2000, 16, &tr_th, 16, &cfg).expect("train flow 16d");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "fit_flow_rqs_16d_h128_ep10:  {ms:8.2} ms  (val_nll={:.4}, ep={})",
            sum.best_val_nll, sum.epochs_run
        );
    }

    {
        let (tr_y, tr_th) = make_synth_pairs(2000, 8, 8, 302);
        let cfg = CascadeFlowConfig {
            n_blocks: 6,
            hidden_dim: 64,
            max_epochs: 20,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.10,
            seed: 302,
            use_rqs: true,
            ..CascadeFlowConfig::default()
        };
        let t0 = Instant::now();
        let (_, sum) = CascadeFlow::fit(&tr_y, 2000, 8, &tr_th, 8, &cfg).expect("train flow 8d");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "fit_flow_rqs_8d_h64_ep20:    {ms:8.2} ms  (val_nll={:.4}, ep={})",
            sum.best_val_nll, sum.epochs_run
        );
    }

    {
        let (tr_y, tr_th) = make_synth_pairs(2000, 16, 16, 303);
        let cfg = CascadeMdnConfig {
            n_components: 8,
            hidden_dim: 128,
            max_epochs: 15,
            batch_size: 128,
            patience: 0,
            val_fraction: 0.10,
            seed: 303,
            ..CascadeMdnConfig::default()
        };
        let t0 = Instant::now();
        let (_, sum) = CascadeMdn::fit(&tr_y, 2000, 16, &tr_th, 16, &cfg).expect("train mdn 16d");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "fit_mdn_16d_k8_h128_ep15:    {ms:8.2} ms  (val_nll={:.4}, ep={})",
            sum.best_val_nll, sum.epochs_run
        );
    }

    {
        let (sets_own, tr_th) = make_synth_deepsets(600, 50, 4, 8, 304);
        let set_refs: Vec<&[f64]> = sets_own.iter().map(Vec::as_slice).collect();
        let cfg = DeepSetConfig {
            embed_dim: 32,
            summary_dim: 16,
            hidden_dim: 48,
            n_components: 4,
            max_epochs: 15,
            batch_size: 64,
            patience: 0,
            val_fraction: 0.10,
            seed: 304,
            ..DeepSetConfig::default()
        };
        let t0 = Instant::now();
        let (_, sum) =
            CascadeDeepSetSbi::fit(&set_refs, 4, &tr_th, 8, &cfg).expect("train deepset");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "fit_deepset_600x50_d8_ep15:  {ms:8.2} ms  (val_nll={:.4}, ep={})",
            sum.best_val_nll, sum.epochs_run
        );
    }

    {
        let (tr_y, tr_th) = make_synth_pairs(1000, 8, 8, 305);
        let cfg = CascadeSbiAutoConfig {
            n_components: 4,
            n_flow_blocks: 6,
            hidden_dim: 64,
            max_epochs: 20,
            seed: 305,
        };
        let t0 = Instant::now();
        let (_, sum) = CascadeSbiAuto::fit(&tr_y, 1000, 8, &tr_th, 8, &cfg).expect("train auto");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "fit_sbi_auto_8d_h64_ep20:    {ms:8.2} ms  (val_nll={:.4}, sel={})",
            sum.best_val_nll, sum.selected_model
        );
    }
}
