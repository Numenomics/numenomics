//! GPU-vs-CPU parity evidence and training-time gradient receipt builders mirroring
//! `numenomics_sbi::prism::artifact_v1` and `NumenomicsPlan.SbiGpuArtifactRef`.

use numenomics_sbi::prism::artifact_v1::{
    ArtifactCapability, GradParityReceipt, ParityEvidence, TrainBackendKind,
    grad_receipt_admissible, parity_evidence_admissible,
};

/// Compute `(median, p90, max)` of absolute differences `|a[i] - b[i]|`, plus non-finite count.
#[must_use]
pub fn quantiles_abs_diff(a: &[f64], b: &[f64]) -> (usize, f64, f64, f64) {
    assert_eq!(a.len(), b.len(), "parity slices must have equal length");
    let mut diffs = Vec::with_capacity(a.len());
    let mut n_nonfinite = 0_usize;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let d = (va - vb).abs();
        if d.is_finite() {
            diffs.push(d);
        } else {
            n_nonfinite += 1;
        }
    }
    if diffs.is_empty() {
        return (n_nonfinite, f64::INFINITY, f64::INFINITY, f64::INFINITY);
    }
    diffs.sort_by(f64::total_cmp);
    let n = diffs.len();
    let median = diffs[n / 2];
    let p90 = diffs[((n - 1) * 90) / 100];
    let max = diffs[n - 1];
    (n_nonfinite, median, p90, max)
}

/// Build typed [`ParityEvidence::LogDensity`] from GPU `f32`, CPU `f32`, and CPU `f64` probe scores.
#[must_use]
pub fn build_log_density_parity_evidence(
    gpu32_log_q: &[f64],
    cpu32_log_q: &[f64],
    cpu64_log_q: &[f64],
) -> ParityEvidence {
    let n_probe = gpu32_log_q.len();
    let (nf_gpu, median_nats, p90_nats, max_nats) = quantiles_abs_diff(gpu32_log_q, cpu64_log_q);
    let (nf_cpu32, cpu32_median_nats, cpu32_p90_nats, _) =
        quantiles_abs_diff(cpu32_log_q, cpu64_log_q);
    ParityEvidence::LogDensity {
        n_probe,
        n_nonfinite: nf_gpu + nf_cpu32,
        median_nats,
        p90_nats,
        max_nats,
        cpu32_median_nats,
        cpu32_p90_nats,
    }
}

/// Build a [`GradParityReceipt`] from Burn `f32` vs CPU `f64` reference gradients.
#[must_use]
pub fn build_grad_parity_receipt(
    driver_build_id: impl Into<String>,
    op_families_checked: bool,
    full_batch_checked: bool,
    gpu_grads: &[f64],
    cpu64_grads: &[f64],
    rel_tol: f64,
) -> GradParityReceipt {
    assert_eq!(gpu_grads.len(), cpu64_grads.len());
    let mut n_nonfinite = 0_usize;
    let mut max_rel_err = 0.0_f64;
    for (&g, &r) in gpu_grads.iter().zip(cpu64_grads.iter()) {
        if !g.is_finite() || !r.is_finite() {
            n_nonfinite += 1;
            continue;
        }
        let rel = (g - r).abs() / (1.0 + r.abs());
        if rel > max_rel_err {
            max_rel_err = rel;
        }
    }
    let within_tol = n_nonfinite == 0 && max_rel_err <= rel_tol;
    GradParityReceipt {
        driver_build_id: driver_build_id.into(),
        op_families_checked: op_families_checked && within_tol,
        full_batch_checked: full_batch_checked && within_tol,
        n_nonfinite,
        max_rel_err,
    }
}

/// Convenience assertion verifying both forward parity and training gradient receipts.
#[must_use]
pub fn receipts_pass_contract(
    backend: TrainBackendKind,
    cap: ArtifactCapability,
    ev: &ParityEvidence,
    grad: &GradParityReceipt,
) -> bool {
    parity_evidence_admissible(backend, cap, ev) && grad_receipt_admissible(backend, grad)
}
