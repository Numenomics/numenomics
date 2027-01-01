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

/// Build a [`GradParityReceipt`] from separate per-operation VJP parity slices
/// (`op_gpu_grads` vs `op_cpu64_grads`) and full-model batch VJP parity slices
/// (`batch_gpu_grads` vs `batch_cpu64_grads`).
///
/// Fails closed if either slice pair is empty, contains non-finite entries, has mismatched
/// lengths, or if `rel_tol` is non-finite / non-positive.
#[must_use]
pub fn build_grad_parity_receipt(
    driver_build_id: impl Into<String>,
    op_gpu_grads: &[f64],
    op_cpu64_grads: &[f64],
    batch_gpu_grads: &[f64],
    batch_cpu64_grads: &[f64],
    rel_tol: f64,
) -> GradParityReceipt {
    fn check_slice_pair(gpu: &[f64], cpu64: &[f64], rel_tol: f64) -> (bool, usize, f64) {
        if gpu.is_empty() || gpu.len() != cpu64.len() || !rel_tol.is_finite() || rel_tol <= 0.0 {
            return (false, gpu.len().abs_diff(cpu64.len()), f64::INFINITY);
        }
        let mut n_nonfinite = 0_usize;
        let mut max_rel_err = 0.0_f64;
        for (&g, &r) in gpu.iter().zip(cpu64.iter()) {
            if !g.is_finite() || !r.is_finite() {
                n_nonfinite += 1;
                continue;
            }
            let rel = (g - r).abs() / (1.0 + r.abs());
            if rel > max_rel_err {
                max_rel_err = rel;
            }
        }
        let ok = n_nonfinite == 0 && max_rel_err <= rel_tol;
        (ok, n_nonfinite, max_rel_err)
    }

    let (op_ok, op_nf, op_err) = check_slice_pair(op_gpu_grads, op_cpu64_grads, rel_tol);
    let (batch_ok, batch_nf, batch_err) =
        check_slice_pair(batch_gpu_grads, batch_cpu64_grads, rel_tol);
    let max_rel_err = if op_err.is_finite() && batch_err.is_finite() {
        op_err.max(batch_err)
    } else {
        f64::INFINITY
    };
    GradParityReceipt {
        driver_build_id: driver_build_id.into(),
        op_families_checked: op_ok,
        full_batch_checked: batch_ok,
        n_nonfinite: op_nf + batch_nf,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grad_parity_receipt_fails_closed_on_empty_slices_or_invalid_tol() {
        let empty_op = build_grad_parity_receipt("test", &[], &[], &[1.0], &[1.0], 1e-2);
        assert!(!empty_op.op_families_checked);
        assert!(empty_op.full_batch_checked);
        assert!(!grad_receipt_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            &empty_op
        ));

        let empty_both = build_grad_parity_receipt("test", &[], &[], &[], &[], 1e-2);
        assert!(!empty_both.op_families_checked && !empty_both.full_batch_checked);
        assert!(!grad_receipt_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            &empty_both
        ));

        let nan_tol = build_grad_parity_receipt("test", &[1.0], &[1.0], &[1.0], &[1.0], f64::NAN);
        assert!(!nan_tol.op_families_checked && !nan_tol.full_batch_checked);
        assert!(!grad_receipt_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            &nan_tol
        ));

        let zero_tol = build_grad_parity_receipt("test", &[1.0], &[1.0], &[1.0], &[1.0], 0.0);
        assert!(!zero_tol.op_families_checked && !zero_tol.full_batch_checked);

        let valid = build_grad_parity_receipt("test", &[1.0001], &[1.0], &[-0.5001], &[-0.5], 1e-2);
        assert!(valid.op_families_checked && valid.full_batch_checked);
        assert!(grad_receipt_admissible(
            TrainBackendKind::BurnWgpuVulkan,
            &valid
        ));
    }
}
