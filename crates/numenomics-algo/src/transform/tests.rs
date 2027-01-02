use faer::Mat;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_core::special::log_add_exp;

use super::affine::build_dense_whitening;
use super::builder::run_basin_audit;
use super::discovery::{
    discover_funnel_transform_highd, funnel_topological_order, run_typical_set_scout,
};
use super::shear::try_fit_quadratic_shear;
use super::*;
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensitySemantics, DerivativeSource, ExecutionAffinity,
    OracleDescriptor, OracleKind,
};

/// Coupled 300D hierarchical Gaussian:
/// `mu = theta[0] ~ N(2.5, 1.0)`, `theta[j] | mu ~ N(mu, sigma_j^2)` with tight
/// off-diagonal coupling across all 299 children (`sigma_j = 0.05` on half, `0.2` on half).
/// Under 8 Rademacher probes, off-diagonal coupling produces wildly noisy scales;
/// the high-D fast path must NOT freeze Rademacher noise into `affine`.
struct CoupledHierarchicalGaussian {
    dim: usize,
    mu_prior_mean: f64,
    child_prec: Vec<f64>,
}

impl CoupledHierarchicalGaussian {
    fn new(dim: usize) -> Self {
        let mut child_prec = vec![1.0; dim];
        for (j, slot) in child_prec.iter_mut().enumerate().skip(1) {
            let sigma = if j % 2 == 0 { 0.05 } else { 0.2 };
            *slot = 1.0 / (sigma * sigma);
        }
        Self {
            dim,
            mu_prior_mean: 2.5,
            child_prec,
        }
    }
}

impl DensityEvaluator for CoupledHierarchicalGaussian {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mu = theta[0];
        let d_mu = mu - self.mu_prior_mean;
        let mut lp = -0.5 * d_mu * d_mu;
        for j in 1..self.dim {
            let diff = theta[j] - mu;
            lp -= 0.5 * self.child_prec[j] * diff * diff;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for CoupledHierarchicalGaussian {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mu = theta[0];
        let d_mu = mu - self.mu_prior_mean;
        let mut lp = -0.5 * d_mu * d_mu;
        let mut g0 = -d_mu;
        for j in 1..self.dim {
            let diff = theta[j] - mu;
            let prec = self.child_prec[j];
            lp -= 0.5 * prec * diff * diff;
            let gj = -prec * diff;
            grad_out[j] = gj;
            g0 -= gj;
        }
        grad_out[0] = g0;
        Ok(EvalOutcome::Finite(lp))
    }
}

fn make_desc(dim: usize) -> OracleDescriptor {
    OracleDescriptor {
        name: format!("test_highd_{dim}"),
        dim,
        kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
        affinity: ExecutionAffinity::ConcurrentWorkers,
        capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        grad_source: Some(DerivativeSource::Analytical),
        hessian_source: None,
        param_names: (0..dim).map(|j| format!("theta_{j}")).collect(),
    }
}

#[test]
fn highd_coupled_hierarchical_gaussian_avoids_noisy_rademacher_whitening() {
    let dim = 300;
    let mut eval = CoupledHierarchicalGaussian::new(dim);
    let desc = make_desc(dim);
    let opts = Phase1Options::default();

    let tf = build_frozen_transform(&mut eval, &desc, 2026_0504, &opts)
        .expect("high-D build_frozen_transform must succeed");

    assert_eq!(tf.dim, dim);
    assert_eq!(tf.charts.len(), 1);

    // Verify affine scales are never frozen with wild Rademacher noise:
    // either exact identity (1.0) or strictly bounded damped [1/sqrt(10), 1/sqrt(0.1)].
    let min_allowed_scale = 10.0_f64.sqrt().recip() - 1e-12;
    let max_allowed_scale = 0.1_f64.sqrt().recip() + 1e-12;
    match &tf.affine.op {
        AffineOperator::Diagonal { scale, log_det } => {
            assert_eq!(scale.len(), dim);
            assert!(log_det.is_finite());
            if tf.mode_converged {
                for &s in scale {
                    assert!(
                        (min_allowed_scale..=max_allowed_scale).contains(&s),
                        "high-D scale {s} outside conservative damped bounds [{min_allowed_scale}, {max_allowed_scale}]"
                    );
                }
            } else {
                for &s in scale {
                    assert!(
                        (s - 1.0).abs() < 1e-12,
                        "unconverged high-D transform must freeze identity scale, got {s}"
                    );
                }
                assert!(log_det.abs() < 1e-12);
            }
            // Ratio max/min scale must remain tame (<= 10.0), unlike noisy Rademacher (> 50x).
            let s_min = scale.iter().copied().fold(f64::INFINITY, f64::min);
            let s_max = scale.iter().copied().fold(0.0_f64, f64::max);
            assert!(
                s_max / s_min <= 10.0 + 1e-9,
                "high-D scale spread too wide: max={s_max}, min={s_min}"
            );
        }
        other => panic!("expected Diagonal affine whitening for dim >= 256, got {other:?}"),
    }

    // Verify L-BFGS warm-start actually moved center into higher density than the origin.
    let mut g_buf = vec![0.0; dim];
    let origin = vec![0.0; dim];
    let lp_origin = match eval.log_density_grad(&origin, &mut g_buf).unwrap() {
        EvalOutcome::Finite(v) => v,
        EvalOutcome::OutsideSupport => panic!("origin must be finite"),
    };
    let lp_center = match eval.log_density_grad(&tf.affine.shift, &mut g_buf).unwrap() {
        EvalOutcome::Finite(v) => v,
        EvalOutcome::OutsideSupport => panic!("center must be finite"),
    };
    assert!(
        lp_center >= lp_origin,
        "warm-start center lp ({lp_center}) should be >= origin lp ({lp_origin})"
    );
}

/// Well-conditioned 260D diagonal Gaussian to exercise the converged damped L-BFGS branch
/// and bounded `phase1_cap` budget compliance at `dim >= 256`.
struct WellConditionedDiagGaussian {
    mean: Vec<f64>,
    prec: Vec<f64>,
}

impl DensityEvaluator for WellConditionedDiagGaussian {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for j in 0..self.mean.len() {
            let d = theta[j] - self.mean[j];
            lp -= 0.5 * self.prec[j] * d * d;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for WellConditionedDiagGaussian {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for j in 0..self.mean.len() {
            let d = theta[j] - self.mean[j];
            lp -= 0.5 * self.prec[j] * d * d;
            grad_out[j] = -self.prec[j] * d;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

#[test]
fn highd_well_conditioned_gaussian_centers_cleanly_and_bounds_scales() {
    let dim = 260;
    let mean = vec![1.5; dim];
    let prec: Vec<f64> = (0..dim)
        .map(|j| if j % 2 == 0 { 0.5 } else { 4.0 })
        .collect();
    let mut eval = WellConditionedDiagGaussian { mean, prec };
    let desc = make_desc(dim);
    let opts = Phase1Options {
        max_evals: 80,
        ..Phase1Options::default()
    };

    let tf = build_frozen_transform(&mut eval, &desc, 2026_0505, &opts)
        .expect("high-D well-conditioned transform must succeed");

    assert_eq!(tf.dim, dim);
    assert!(
        tf.phase1_evals <= 50,
        "high-D fast path should respect bounded O(d) budget, used {} evals",
        tf.phase1_evals
    );
    let min_allowed_scale = 10.0_f64.sqrt().recip() - 1e-12;
    let max_allowed_scale = 0.1_f64.sqrt().recip() + 1e-12;
    match &tf.affine.op {
        AffineOperator::Diagonal { scale, .. } => {
            for &s in scale {
                assert!(
                    (min_allowed_scale..=max_allowed_scale).contains(&s),
                    "damped scale {s} outside bounds"
                );
            }
        }
        other => panic!("expected Diagonal affine whitening, got {other:?}"),
    }
}

/// 1,000D block-correlated Gaussian (`rho = 0.85`, heterogeneous scales, shifted mean).
struct CorrGauss1000 {
    dim: usize,
    rho: f64,
}

impl DensityEvaluator for CorrGauss1000 {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let inv_det = 1.0 / (1.0 - self.rho * self.rho);
        let mut lp = 0.0;
        for b in 0..(self.dim / 2) {
            let i = 2 * b;
            let j = i + 1;
            let xi = (theta[i] - 0.5) / 0.5;
            let xj = f64::midpoint(theta[j], 1.0);
            lp -= 0.5 * inv_det * (xi * xi - 2.0 * self.rho * xi * xj + xj * xj);
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for CorrGauss1000 {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let inv_det = 1.0 / (1.0 - self.rho * self.rho);
        let mut lp = 0.0;
        for b in 0..(self.dim / 2) {
            let i = 2 * b;
            let j = i + 1;
            let xi = (theta[i] - 0.5) / 0.5;
            let xj = f64::midpoint(theta[j], 1.0);
            lp -= 0.5 * inv_det * (xi * xi - 2.0 * self.rho * xi * xj + xj * xj);
            grad_out[i] = -inv_det * (xi - self.rho * xj) / 0.5;
            grad_out[j] = -inv_det * (xj - self.rho * xi) / 2.0;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

/// 1,000D independent Sinh-Arcsinh non-Gaussian target (`delta = 0.7, eps = 0.5`).
struct SinhArcsinh1000 {
    dim: usize,
    delta: f64,
    eps: f64,
}

impl DensityEvaluator for SinhArcsinh1000 {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for &x in theta {
            let u = self.delta * x.asinh() - self.eps;
            let z = u.sinh();
            let ch = u.cosh();
            lp += -0.5 * z * z + ch.ln() - 0.5 * (1.0 + x * x).ln();
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for SinhArcsinh1000 {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for (j, &x) in theta.iter().enumerate() {
            let u = self.delta * x.asinh() - self.eps;
            let z = u.sinh();
            let ch = u.cosh();
            let s2 = 1.0 + x * x;
            let du_dx = self.delta / s2.sqrt();
            lp += -0.5 * z * z + ch.ln() - 0.5 * s2.ln();
            grad_out[j] = (-z * ch + u.tanh()) * du_dx - x / s2;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

/// 1,000D Neal's Funnel: `theta[0] ~ N(0, 3^2)`, `theta[i] | theta[0] ~ N(0, exp(theta[0]))`.
struct NealFunnel1000 {
    dim: usize,
}

impl DensityEvaluator for NealFunnel1000 {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let v = theta[0];
        let inv_var = (-v).exp();
        if !inv_var.is_finite() {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let sum_sq: f64 = theta[1..].iter().map(|&x| x * x).sum();
        #[allow(clippy::cast_precision_loss)]
        let n_ch = (self.dim - 1) as f64;
        let lp = -(v * v) / 18.0 - 0.5 * n_ch * v - 0.5 * inv_var * sum_sq;
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl GradEvaluator for NealFunnel1000 {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let v = theta[0];
        let inv_var = (-v).exp();
        if !inv_var.is_finite() {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let mut sum_sq = 0.0;
        for j in 1..self.dim {
            let x = theta[j];
            sum_sq += x * x;
            grad_out[j] = -inv_var * x;
        }
        #[allow(clippy::cast_precision_loss)]
        let n_ch = (self.dim - 1) as f64;
        grad_out[0] = -v / 9.0 - 0.5 * n_ch + 0.5 * inv_var * sum_sq;
        let lp = -(v * v) / 18.0 - 0.5 * n_ch * v - 0.5 * inv_var * sum_sq;
        if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

#[test]
fn highd_funnel_detector_zero_fp_on_1000d_gauss_and_sinh_arcsinh() {
    let dim = 1000;
    let seed = 2026_0510;

    // 1. CorrGauss1000 must exit via Gate #1 in <= 12 evals with 0 edges.
    let mut gauss = CorrGauss1000 { dim, rho: 0.85 };
    let mut eval_g = CountingEval::new(&mut gauss);
    let scout_g =
        run_typical_set_scout(&mut eval_g, dim, seed).expect("scout on CorrGauss1000 must succeed");
    let before_g = eval_g.eval_count;
    let funnel_g = discover_funnel_transform_highd(&mut eval_g, &scout_g, seed, 40)
        .expect("high-D funnel detector on CorrGauss1000 must succeed");
    let used_g = eval_g.eval_count - before_g;
    assert!(
        funnel_g.is_identity() && funnel_g.children.is_empty(),
        "CorrGauss1000 must produce 0 funnel edges, got {}",
        funnel_g.children.len()
    );
    assert!(
        used_g <= 12,
        "CorrGauss1000 must exit in <= 12 evals via Gate #1, used {used_g}"
    );

    // 2. SinhArcsinh1000 must exit via Gate #2 in <= 16 evals with 0 edges.
    let mut sas = SinhArcsinh1000 {
        dim,
        delta: 0.7,
        eps: 0.5,
    };
    let mut eval_s = CountingEval::new(&mut sas);
    let scout_s = run_typical_set_scout(&mut eval_s, dim, seed)
        .expect("scout on SinhArcsinh1000 must succeed");
    let before_s = eval_s.eval_count;
    let funnel_s = discover_funnel_transform_highd(&mut eval_s, &scout_s, seed, 40)
        .expect("high-D funnel detector on SinhArcsinh1000 must succeed");
    let used_s = eval_s.eval_count - before_s;
    assert!(
        funnel_s.is_identity() && funnel_s.children.is_empty(),
        "SinhArcsinh1000 must produce 0 funnel edges, got {}",
        funnel_s.children.len()
    );
    assert!(
        used_s <= 16,
        "SinhArcsinh1000 must exit in <= 16 evals via Gate #2, used {used_s}"
    );
}

#[test]
fn highd_funnel_detector_recovers_1000d_neal_funnel_within_40_evals() {
    let dim = 1000;
    let seed = 2026_0511;
    let mut neal = NealFunnel1000 { dim };
    let mut eval = CountingEval::new(&mut neal);
    let scout =
        run_typical_set_scout(&mut eval, dim, seed).expect("scout on NealFunnel1000 must succeed");
    let before = eval.eval_count;
    let funnel = discover_funnel_transform_highd(&mut eval, &scout, seed, 40)
        .expect("high-D funnel detector on NealFunnel1000 must succeed");
    let used = eval.eval_count - before;

    assert!(
        used <= 45,
        "1000D Neal funnel detection must stay within budget (<= 45 evals), used {used}"
    );
    assert!(
        funnel.children.len() >= 950,
        "expected >= 950/999 funnel children on 1000D Neal funnel, got {}",
        funnel.children.len()
    );
    assert_eq!(funnel.order.len(), dim);
    let pos_parent = funnel
        .order
        .iter()
        .position(|&idx| idx == 0)
        .expect("parent 0 must appear in topological order");
    for ch in &funnel.children {
        assert_eq!(ch.parent_idx, 0, "expected parent_idx == 0");
        assert!(
            (ch.alpha - 0.5).abs() < 0.05,
            "expected alpha ~ 0.5, got {}",
            ch.alpha
        );
        assert!(
            ch.anchor_c.abs() < 0.5,
            "expected Laplace anchor c_0 ~ 0.0, got {}",
            ch.anchor_c
        );
        let pos_child = funnel
            .order
            .iter()
            .position(|&idx| idx == ch.child_idx)
            .expect("child must appear in topological order");
        assert!(
            pos_parent < pos_child,
            "parent must precede child in topological order"
        );
    }

    // Also verify end-to-end build_frozen_transform wires the high-D funnel detector cleanly.
    let mut neal_e2e = NealFunnel1000 { dim };
    let desc = make_desc(dim);
    let tf = build_frozen_transform(&mut neal_e2e, &desc, seed, &Phase1Options::default())
        .expect("build_frozen_transform on 1000D Neal funnel must succeed");
    assert!(
        tf.funnel.children.len() >= 950,
        "end-to-end 1000D Neal funnel should recover >= 950 children, got {}",
        tf.funnel.children.len()
    );
}

/// Rotated 12D 2-mode Gaussian mixture (`90/10` weights, Mahalanobis separation `sep = 8.0`).
struct Rotated12dMixture {
    dim: usize,
    q_rows: Vec<Vec<f64>>,
    eig_vars: Vec<f64>,
    mu0: Vec<f64>,
    mu1: Vec<f64>,
    log_w0: f64,
    log_w1: f64,
}

impl Rotated12dMixture {
    fn new() -> Self {
        let dim = 12;
        // Deterministic dense Householder reflection Q = I - 2 v v^T / ||v||^2.
        let mut v = vec![0.0_f64; dim];
        for (j, slot) in v.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let x = (j as f64) + 1.0;
            *slot = if j % 2 == 0 { x } else { -0.7 * x };
        }
        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        let mut q_rows = vec![vec![0.0_f64; dim]; dim];
        for i in 0..dim {
            for j in 0..dim {
                let delta = if i == j { 1.0 } else { 0.0 };
                q_rows[i][j] = delta - 2.0 * v[i] * v[j] / v_norm_sq;
            }
        }
        // Anisotropic eigenvalues spanning [0.25, 4.0] in rotated eigenbasis.
        let eig_vars: Vec<f64> = (0..dim)
            .map(|j| {
                #[allow(clippy::cast_precision_loss)]
                let t = (j as f64) / ((dim - 1) as f64);
                0.25_f64 * 16.0_f64.powf(t)
            })
            .collect();
        let mu0 = vec![0.0_f64; dim];
        // Place second mode at exact whitened Mahalanobis separation sep = 8.0 along rotated
        // eigen-direction `q_col_0`: mu1 = 8.0 * sqrt(eig_vars[0]) * Q e_0.
        let sep = 8.0;
        let mu1: Vec<f64> = (0..dim)
            .map(|i| sep * eig_vars[0].sqrt() * q_rows[i][0])
            .collect();
        Self {
            dim,
            q_rows,
            eig_vars,
            mu0,
            mu1,
            log_w0: 0.90_f64.ln(),
            log_w1: 0.10_f64.ln(),
        }
    }

    fn comp_lp_grad(&self, theta: &[f64], mu: &[f64]) -> (f64, Vec<f64>) {
        let mut y = vec![0.0_f64; self.dim];
        // y = Q^T (theta - mu)
        for k in 0..self.dim {
            let mut acc = 0.0;
            for i in 0..self.dim {
                acc += self.q_rows[i][k] * (theta[i] - mu[i]);
            }
            y[k] = acc;
        }
        let mut lp = 0.0;
        let mut scaled = vec![0.0_f64; self.dim];
        for k in 0..self.dim {
            let inv_v = 1.0 / self.eig_vars[k];
            lp -= 0.5 * y[k] * y[k] * inv_v;
            scaled[k] = -y[k] * inv_v;
        }
        // grad = Q * scaled
        let mut grad = vec![0.0_f64; self.dim];
        for i in 0..self.dim {
            let mut acc = 0.0;
            for k in 0..self.dim {
                acc += self.q_rows[i][k] * scaled[k];
            }
            grad[i] = acc;
        }
        (lp, grad)
    }
}

impl DensityEvaluator for Rotated12dMixture {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let (lp0, _) = self.comp_lp_grad(theta, &self.mu0);
        let (lp1, _) = self.comp_lp_grad(theta, &self.mu1);
        Ok(EvalOutcome::Finite(log_add_exp(
            self.log_w0 + lp0,
            self.log_w1 + lp1,
        )))
    }
}

impl GradEvaluator for Rotated12dMixture {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let (lp0, g0) = self.comp_lp_grad(theta, &self.mu0);
        let (lp1, g1) = self.comp_lp_grad(theta, &self.mu1);
        let a0 = self.log_w0 + lp0;
        let a1 = self.log_w1 + lp1;
        let lp = log_add_exp(a0, a1);
        let r0 = (a0 - lp).exp();
        let r1 = (a1 - lp).exp();
        for j in 0..self.dim {
            grad_out[j] = r0 * g0[j] + r1 * g1[j];
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

#[test]
fn basin_audit_discovers_missed_rotated_12d_mode() {
    let seed = 2026_0512;
    let mut target = Rotated12dMixture::new();
    let dim = target.dim;
    let mu0 = target.mu0.clone();
    let mu1 = target.mu1.clone();

    // 1. Direct Phase 1D basin audit test: start with ONLY Mode 0 known (simulating a missed
    //    rotated minor mode) and verify `run_basin_audit` discovers Mode 1.
    {
        let mut eval = CountingEval::new(&mut target);
        let funnel = FunnelTransform::identity(dim);
        let mut g_tmp = vec![0.0; dim];
        let EvalOutcome::Finite(lp0) = eval.eval_grad(&mu0, &mut g_tmp).unwrap() else {
            panic!("mu0 must be finite");
        };
        let dprec0 = vec![1.0; dim];
        let aff0 = build_dense_whitening(&mut eval, &funnel, &mu0, &dprec0)
            .expect("dense whitening at mu0 must succeed");
        let mut kept_modes = vec![(mu0.clone(), lp0, true, dprec0)];
        let mut chart_affines = vec![Some(aff0)];

        run_basin_audit(
            &mut eval,
            &funnel,
            &mut kept_modes,
            &mut chart_affines,
            seed,
            80,
            1.0,
            None,
        )
        .expect("basin audit must succeed");

        assert!(
            kept_modes.len() >= 2,
            "Phase 1D basin audit must discover the missed rotated 12D mode, kept {}",
            kept_modes.len()
        );
        let found_mu1 = kept_modes.iter().any(|m| {
            let d_sq: f64 =
                m.0.iter()
                    .zip(mu1.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
            d_sq.sqrt() < 0.25
        });
        assert!(found_mu1, "basin audit did not locate Mode 1 near mu1");
    }

    // 2. End-to-end `build_frozen_transform` on the rotated 12D 90/10 mixture finds BOTH modes.
    let mut target_e2e = Rotated12dMixture::new();
    let desc = make_desc(dim);
    let opts = Phase1Options {
        enable_funnel_transform: false,
        ..Phase1Options::default()
    };
    let tf = build_frozen_transform(&mut target_e2e, &desc, seed, &opts)
        .expect("build_frozen_transform on rotated 12D mixture must succeed");
    assert!(
        tf.charts.len() >= 2,
        "expected >= 2 charts on rotated 12D 2-mode mixture, got {}",
        tf.charts.len()
    );
    let near_mu0 = tf.charts.iter().any(|ch| {
        let d_sq: f64 = ch
            .center
            .iter()
            .zip(mu0.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        d_sq.sqrt() < 0.25
    });
    let near_mu1 = tf.charts.iter().any(|ch| {
        let d_sq: f64 = ch
            .center
            .iter()
            .zip(mu1.iter())
            .map(|(&a, &b)| (a - b) * (a - b))
            .sum();
        d_sq.sqrt() < 0.25
    });
    assert!(
        near_mu0 && near_mu1,
        "expected charts covering both mu0 (found={near_mu0}) and mu1 (found={near_mu1})"
    );
}

#[test]
fn quadratic_shear_full_lower_triangular_roundtrip_and_vjp_exact() {
    // 4D orthonormal basis (Householder reflection) on free_indices = [0, 1, 2, 3]
    // with diagonal AND off-diagonal cross-terms across multiple rows c = 1, 2, 3.
    let v_h = [0.5_f64, -0.3, 0.7, -0.4];
    let v_n2: f64 = v_h.iter().map(|x| x * x).sum();
    let mut basis = vec![vec![0.0_f64; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            let d = if row == col { 1.0 } else { 0.0 };
            basis[col][row] = d - 2.0 * v_h[row] * v_h[col] / v_n2;
        }
    }
    let shear = QuadraticShear {
        dim: 5,
        free_indices: vec![0, 2, 3, 4],
        basis,
        coeffs: vec![
            (1, 0, 0, 0.42),
            (2, 0, 0, -0.31),
            (2, 0, 1, 0.67),
            (2, 1, 1, 0.25),
            (3, 0, 1, -0.55),
            (3, 0, 2, 0.38),
            (3, 1, 2, -0.44),
            (3, 2, 2, 0.19),
        ],
        rho_before: 0.8,
        rho_after: 0.01,
    };
    assert!(shear.is_active());
    assert!(!shear.is_identity());

    let z = [0.65_f64, -1.2, -0.48, 0.91, -0.33];
    let w = shear.forward(&z);
    let z_rt = shear.inverse(&w);
    for j in 0..5 {
        assert!(
            (z[j] - z_rt[j]).abs() < 1e-12,
            "roundtrip mismatch at {j}: {} vs {}",
            z[j],
            z_rt[j]
        );
    }

    // Exact VJP check against central finite differences.
    let g_w = [0.7_f64, -0.5, 1.1, -0.8, 0.4];
    let g_z = shear.vjp(&z, &g_w);
    let eps = 1e-6;
    for j in 0..5 {
        let mut zp = z;
        let mut zm = z;
        zp[j] += eps;
        zm[j] -= eps;
        let wp = shear.forward(&zp);
        let wm = shear.forward(&zm);
        let fp: f64 = wp.iter().zip(g_w.iter()).map(|(a, b)| a * b).sum();
        let fm: f64 = wm.iter().zip(g_w.iter()).map(|(a, b)| a * b).sum();
        let fd = (fp - fm) / (2.0 * eps);
        assert!(
            (g_z[j] - fd).abs() < 1e-8,
            "VJP mismatch at {j}: analytic={} vs fd={fd}",
            g_z[j]
        );
    }
}

struct Rotated3dParabola {
    alpha: f64,
}

impl DensityEvaluator for Rotated3dParabola {
    fn dim(&self) -> usize {
        3
    }
    fn log_density(&mut self, th: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let inv_s2 = 2.0_f64.sqrt().recip();
        let x1 = inv_s2 * (th[0] + th[1]);
        let r = th[2] - self.alpha * x1 * x1;
        Ok(EvalOutcome::Finite(
            -0.5 * th[0] * th[0] - 0.5 * th[1] * th[1] - 0.5 * r * r,
        ))
    }
}

impl GradEvaluator for Rotated3dParabola {
    fn log_density_grad(
        &mut self,
        th: &[f64],
        g: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let inv_s2 = 2.0_f64.sqrt().recip();
        let x1 = inv_s2 * (th[0] + th[1]);
        let r = th[2] - self.alpha * x1 * x1;
        let dr_dx = -2.0 * self.alpha * x1 * inv_s2;
        g[0] = -th[0] - r * dr_dx;
        g[1] = -th[1] - r * dr_dx;
        g[2] = -r;
        Ok(EvalOutcome::Finite(
            -0.5 * th[0] * th[0] - 0.5 * th[1] * th[1] - 0.5 * r * r,
        ))
    }
}

#[test]
fn quadratic_shear_deserializes_legacy_3tuple_format() {
    let legacy_json = r#"{
        "dim": 2,
        "free_indices": [0, 1],
        "basis": [[1.0, 0.0], [0.0, 1.0]],
        "coeffs": [[1, 0, 0.75]],
        "rho_before": 0.9,
        "rho_after": 0.1
    }"#;
    let shear: QuadraticShear =
        serde_json::from_str(legacy_json).expect("legacy 3-tuple QuadraticShear must deserialize");
    assert_eq!(shear.coeffs, vec![(1, 0, 0, 0.75)]);
    assert!(shear.is_active());
    let w = shear.forward(&[2.0, 1.0]);
    assert!((w[0] - 2.0).abs() < 1e-12 && (w[1] - 4.0).abs() < 1e-12);
}

#[test]
fn quadratic_shear_recovers_exact_rotated_3d_parabola() {
    let mut target = Rotated3dParabola { alpha: 3.0 };
    let mut eval = CountingEval::new(&mut target);
    let funnel = FunnelTransform::identity(3);
    let affine = AffineWhitening::identity(3);
    let shear = try_fit_quadratic_shear(&mut eval, &funnel, &affine, 42, None)
        .expect("try_fit_quadratic_shear");
    assert!(
        shear.is_active(),
        "expected shear active on rotated 3D parabola"
    );
    assert!(
        shear.rho_after < 1e-3,
        "expected near-exact flattening (rho_after < 1e-3), got {}",
        shear.rho_after
    );
}

struct Rosenbrock5Pair10d {
    b: f64,
}

impl DensityEvaluator for Rosenbrock5Pair10d {
    fn dim(&self) -> usize {
        10
    }
    fn log_density(&mut self, th: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for k in 0..5 {
            let x0 = th[2 * k];
            let x1 = th[2 * k + 1];
            let r = x1 - x0 * x0;
            lp += -0.5 * (x0 - 1.0).powi(2) - self.b * r * r;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

impl GradEvaluator for Rosenbrock5Pair10d {
    fn log_density_grad(
        &mut self,
        th: &[f64],
        g: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut lp = 0.0;
        for k in 0..5 {
            let x0 = th[2 * k];
            let x1 = th[2 * k + 1];
            let r = x1 - x0 * x0;
            lp += -0.5 * (x0 - 1.0).powi(2) - self.b * r * r;
            g[2 * k] = -(x0 - 1.0) + 4.0 * self.b * x0 * r;
            g[2 * k + 1] = -2.0 * self.b * r;
        }
        Ok(EvalOutcome::Finite(lp))
    }
}

#[test]
fn quadratic_shear_recovers_5pair_10d_rosenbrock() {
    let mut target = Rosenbrock5Pair10d { b: 50.0 };
    let desc = make_desc(10);
    let tf = build_frozen_transform(&mut target, &desc, 42, &Phase1Options::default())
        .expect("build_frozen_transform");
    assert!(
        tf.shear.is_active(),
        "expected shear active on 5-pair 10D Rosenbrock"
    );
    assert!(
        tf.shear.rho_after < 1e-3,
        "expected near-exact flattening (rho_after < 1e-3) on 5-pair 10D Rosenbrock, got {}",
        tf.shear.rho_after
    );
    assert!(
        !tf.pathfinder_starts.is_empty() && tf.pathfinder_starts.len() <= 4,
        "expected 1..=4 Pathfinder starts on 10D Rosenbrock, got {}",
        tf.pathfinder_starts.len()
    );
}

#[test]
fn highd_and_mid_d_pathfinder_starts_and_identity_fallback_contract() {
    // 1. High-D (dim = 300): multi-path Pathfinder populates 1..=4 finite starts
    //    and keeps total Phase 1 evals <= 145.
    let dim = 300;
    let mut eval = CoupledHierarchicalGaussian::new(dim);
    let desc = make_desc(dim);
    let tf = build_frozen_transform(&mut eval, &desc, 2026_0520, &Phase1Options::default())
        .expect("high-D build_frozen_transform must succeed");
    assert!(
        tf.phase1_evals <= 145,
        "high-D multi-path Pathfinder Phase 1 evals should stay <= 145, got {}",
        tf.phase1_evals
    );
    assert!(
        !tf.pathfinder_starts.is_empty() && tf.pathfinder_starts.len() <= 4,
        "expected 1..=4 Pathfinder starts in high-D, got {}",
        tf.pathfinder_starts.len()
    );

    // 2. Do-no-harm identity geometry fallback (`drop_funnel = true` and `false`) + `physical_to_z`.
    let id_drop = tf.with_identity_geometry_for_mcmc(true);
    assert!(id_drop.funnel.is_identity());
    assert_eq!(id_drop.affine.op, AffineOperator::Identity);
    assert!(id_drop.shear.is_identity());
    assert_eq!(id_drop.charts.len(), 1);
    assert_eq!(id_drop.charts[0].scale.op, AffineOperator::Identity);
    assert_eq!(id_drop.pathfinder_starts, tf.pathfinder_starts);
    assert_eq!(id_drop.phase1_evals, tf.phase1_evals);
    assert_eq!(id_drop.phase1_nonfinite, tf.phase1_nonfinite);

    let th0 = &id_drop.pathfinder_starts[0];
    let z0 = id_drop
        .physical_to_z(th0)
        .expect("physical_to_z must succeed on finite start");
    assert_eq!(z0, *th0);
    let (th0_rt, ld0) = id_drop.forward(&z0);
    assert_eq!(th0_rt, *th0);
    assert!(ld0.abs() < 1e-12);
    assert!(id_drop.physical_to_z(&[f64::NAN; 300]).is_none());
    assert!(id_drop.physical_to_z(&[0.0; 10]).is_none());

    let id_keep = tf.with_identity_geometry_for_mcmc(false);
    assert_eq!(id_keep.funnel, tf.funnel);
    assert_eq!(id_keep.affine.op, AffineOperator::Identity);
    assert!(id_keep.shear.is_identity());

    // 3. Mid-D (128 < dim < 256): uses Diagonal whitening (no Lanczos DPLR) and collects Pathfinder starts.
    let mid_dim = 160;
    let mean = vec![0.75; mid_dim];
    let prec: Vec<f64> = (0..mid_dim)
        .map(|j| if j % 2 == 0 { 0.5 } else { 2.0 })
        .collect();
    let mut mid_eval = WellConditionedDiagGaussian { mean, prec };
    let mid_desc = make_desc(mid_dim);
    let mid_opts = Phase1Options {
        enable_funnel_transform: false,
        ..Phase1Options::default()
    };
    let mid_tf = build_frozen_transform(&mut mid_eval, &mid_desc, 2026_0521, &mid_opts)
        .expect("mid-D build_frozen_transform must succeed");
    assert!(
        matches!(mid_tf.affine.op, AffineOperator::Diagonal { .. }),
        "expected Diagonal whitening for 128 < dim < 256, got {:?}",
        mid_tf.affine.op
    );
    assert_ne!(
        mid_tf.pathfinder_starts.len(),
        0,
        "expected non-empty mid-D Pathfinder starts"
    );
}

fn sample_10d_neal_funnel_draws(n_draws: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let dim = 10;
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 7, 0);
    let mut pos_hist = Vec::with_capacity(n_draws);
    let mut grad_hist = Vec::with_capacity(n_draws);
    for _ in 0..n_draws {
        let v = 3.0 * rng.normal_f64();
        let sd_child = (0.5 * v).exp();
        let inv_var = (-v).exp();
        let mut q = vec![0.0_f64; dim];
        let mut g = vec![0.0_f64; dim];
        q[0] = v;
        let mut sum_sq = 0.0;
        for i in 1..dim {
            let x = sd_child * rng.normal_f64();
            q[i] = x;
            sum_sq += x * x;
            g[i] = -inv_var * x;
        }
        #[allow(clippy::cast_precision_loss)]
        let n_ch = (dim - 1) as f64;
        g[0] = -v / 9.0 - 0.5 * n_ch + 0.5 * inv_var * sum_sq;
        pos_hist.push(q);
        grad_hist.push(g);
    }
    (pos_hist, grad_hist)
}

#[test]
fn fit_funnel_from_warmup_draws_recovers_10d_neal_funnel_and_permuted() {
    let dim = 10;
    let (pos_hist, grad_hist) = sample_10d_neal_funnel_draws(300, 2026_0530);

    // 1. Canonical ordering (parent at index 0).
    let funnel = fit_funnel_from_warmup_draws(&pos_hist, &grad_hist, dim);
    assert_eq!(
        funnel.children.len(),
        dim - 1,
        "expected all 9 children recovered, got {}",
        funnel.children.len()
    );
    for ch in &funnel.children {
        assert_eq!(ch.parent_idx, 0, "expected parent_idx == 0");
        assert!(
            (0.35..=0.45 + 1e-12).contains(&ch.alpha),
            "expected accurate funnel slope near 0.45 cap, got {}",
            ch.alpha
        );
        assert!(ch.log_b.is_none());
    }

    // 2. Permuted coordinates (move parent v from index 0 to index 7).
    let perm = [3_usize, 8, 1, 9, 4, 2, 6, 0, 5, 7];
    let pos_perm: Vec<Vec<f64>> = pos_hist
        .iter()
        .map(|q| perm.iter().map(|&old| q[old]).collect())
        .collect();
    let grad_perm: Vec<Vec<f64>> = grad_hist
        .iter()
        .map(|g| perm.iter().map(|&old| g[old]).collect())
        .collect();
    let funnel_perm = fit_funnel_from_warmup_draws(&pos_perm, &grad_perm, dim);
    assert_eq!(
        funnel_perm.children.len(),
        dim - 1,
        "expected all 9 children recovered under coordinate permutation, got {}",
        funnel_perm.children.len()
    );
    let pos_p = funnel_perm
        .order
        .iter()
        .position(|&idx| idx == 7)
        .expect("permuted parent 7 must be in order");
    for ch in &funnel_perm.children {
        assert_eq!(
            ch.parent_idx, 7,
            "expected permuted parent_idx == 7, got {}",
            ch.parent_idx
        );
        assert!(
            (0.35..=0.45 + 1e-12).contains(&ch.alpha),
            "expected permuted slope near 0.45 cap, got {}",
            ch.alpha
        );
        let pos_c = funnel_perm
            .order
            .iter()
            .position(|&idx| idx == ch.child_idx)
            .expect("child must be in order");
        assert!(
            pos_p < pos_c,
            "parent must precede child in topological order"
        );
    }
}

#[test]
fn fit_funnel_from_warmup_draws_roundtrip_and_vjp_exact() {
    let dim = 10;
    let (pos_hist, grad_hist) = sample_10d_neal_funnel_draws(300, 2026_0532);
    let perm = [3_usize, 8, 1, 9, 4, 2, 6, 0, 5, 7];
    let pos_perm: Vec<Vec<f64>> = pos_hist
        .iter()
        .map(|q| perm.iter().map(|&old| q[old]).collect())
        .collect();
    let grad_perm: Vec<Vec<f64>> = grad_hist
        .iter()
        .map(|g| perm.iter().map(|&old| g[old]).collect())
        .collect();
    let funnel_perm = fit_funnel_from_warmup_draws(&pos_perm, &grad_perm, dim);
    assert_eq!(funnel_perm.children.len(), dim - 1);

    let u_test = [0.7_f64, -0.4, 1.1, -0.8, 0.3, 0.9, -1.2, 1.4, -0.5, 0.2];
    let (theta, log_det) = funnel_perm.forward(&u_test);
    let u_rt = funnel_perm.inverse(&theta);
    for j in 0..dim {
        assert!(
            (u_test[j] - u_rt[j]).abs() < 1e-12,
            "forward/inverse roundtrip mismatch at {j}: {} vs {}",
            u_test[j],
            u_rt[j]
        );
    }
    assert!(log_det.is_finite());

    // Check VJP with Jacobian against central finite differences of f(u) = g_theta . T(u) + log|det DT(u)|.
    let g_theta = [0.5_f64, -0.9, 0.3, 1.2, -0.4, 0.8, -0.6, 0.7, -1.1, 0.25];
    let g_u = funnel_perm.vjp_with_jacobian(&u_test, &theta, &g_theta);
    let eps = 1e-6;
    for j in 0..dim {
        let mut up = u_test;
        let mut um = u_test;
        up[j] += eps;
        um[j] -= eps;
        let (tp, ldp) = funnel_perm.forward(&up);
        let (tm, ldm) = funnel_perm.forward(&um);
        let fp = dot(&tp, &g_theta) + ldp;
        let fm = dot(&tm, &g_theta) + ldm;
        let fd = (fp - fm) / (2.0 * eps);
        assert!(
            (g_u[j] - fd).abs() < 1e-7,
            "VJP mismatch at {j}: analytic={} vs fd={fd}",
            g_u[j]
        );
    }
}

#[test]
fn fit_funnel_from_warmup_draws_zero_fp_on_20d_correlated_gaussian() {
    let dim = 20;
    let n_draws = 300;
    let rho = 0.85_f64;
    let mut rng = Substream::new(2026_0531, PhaseDomain::Pilot, 8, 0);

    // AR(1) correlated 20D Gaussian: q_0 ~ N(0, 1), q_j = rho * q_{j-1} + sqrt(1 - rho^2) * z_j,
    // with heterogeneous coordinate scales and exact precision-matrix gradients.
    let scales: Vec<f64> = (0..dim)
        .map(|j| {
            #[allow(clippy::cast_precision_loss)]
            let t = (j as f64) / ((dim - 1) as f64);
            0.3 * 10.0_f64.powf(t)
        })
        .collect();
    let means: Vec<f64> = (0..dim)
        .map(|j| {
            #[allow(clippy::cast_precision_loss)]
            let x = (j as f64) - 5.0;
            0.5 * x
        })
        .collect();

    // Exact tridiagonal precision matrix for standardized AR(1) process.
    let inv_omr2 = 1.0 / (1.0 - rho * rho);
    let mut pos_hist = Vec::with_capacity(n_draws);
    let mut grad_hist = Vec::with_capacity(n_draws);
    let noise_sd = (1.0 - rho * rho).sqrt();

    for _ in 0..n_draws {
        let mut z = vec![0.0_f64; dim];
        z[0] = rng.normal_f64();
        for j in 1..dim {
            z[j] = rho * z[j - 1] + noise_sd * rng.normal_f64();
        }
        let q: Vec<f64> = (0..dim).map(|j| means[j] + scales[j] * z[j]).collect();
        let mut g = vec![0.0_f64; dim];
        for j in 0..dim {
            let mut pz = if j == 0 || j == dim - 1 {
                inv_omr2 * z[j]
            } else {
                (1.0 + rho * rho) * inv_omr2 * z[j]
            };
            if j > 0 {
                pz -= rho * inv_omr2 * z[j - 1];
            }
            if j + 1 < dim {
                pz -= rho * inv_omr2 * z[j + 1];
            }
            g[j] = -pz / scales[j];
        }
        pos_hist.push(q);
        grad_hist.push(g);
    }

    let funnel = fit_funnel_from_warmup_draws(&pos_hist, &grad_hist, dim);
    assert!(
        funnel.is_identity() && funnel.children.is_empty(),
        "expected zero false positives on 20D correlated Gaussian, got {} children: {:?}",
        funnel.children.len(),
        funnel.children
    );
}

// =========================================================================
// Formal Verification Finding F-2: Exact DPLR Woodbury Inverse & Transpose
// =========================================================================

fn make_non_orthonormal_dplr_fixture() -> (Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>) {
    let shift = vec![1.2, -0.7, 0.4, -1.5, 2.1, -0.3];
    let d_inv_sqrt = vec![0.45, 1.35, 0.8, 2.2, 0.6, 1.75];
    let bulk = 1.6_f64;
    // Include > bulk, < bulk, and == bulk (Delta_j = 0) eigenvalues.
    let ritz_vals = vec![0.25, 6.25, 1.6, 0.09];
    // Deliberately non-orthonormal V: non-unit column norms (0.7..1.4) and off-diagonal
    // Gram entries ~0.3+.
    let v_cols: [[f64; 6]; 4] = [
        [0.85, 0.35, -0.25, 0.40, 0.15, -0.20],
        [0.45, 0.70, 0.30, -0.15, 0.25, 0.10],
        [-0.20, 0.30, 0.90, 0.45, -0.35, 0.25],
        [0.35, -0.10, 0.25, 0.65, 0.55, 0.40],
    ];
    let g01 = dot(&v_cols[0], &v_cols[1]);
    let g00 = dot(&v_cols[0], &v_cols[0]);
    assert!(
        g01.abs() > 0.25 && (g00 - 1.0).abs() > 0.05,
        "test fixture V must be strongly non-orthonormal (g00={g00}, g01={g01})"
    );
    let mut ritz_vecs = Vec::with_capacity(24);
    for col in &v_cols {
        ritz_vecs.extend_from_slice(col);
    }
    (shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs)
}

#[test]
fn dplr_woodbury_exact_for_non_orthonormal_v() {
    let d = 6;
    let (shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs) = make_non_orthonormal_dplr_fixture();
    let aff = AffineWhitening::try_from_dplr(shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs)
        .expect("non-singular non-orthonormal DPLR must succeed");
    assert_eq!(aff.validate(), Ok(()));

    let x = [0.73, -1.41, 0.29, 2.05, -0.88, 1.17];
    let y = [-0.52, 0.94, 1.63, -0.31, 0.47, -1.28];
    let g = [1.1, -0.6, 0.85, -1.9, 0.22, 0.64];

    // 1. forward(inverse(u)) == u and inverse(forward(w)) == w
    let x_rt = aff.inverse(&aff.forward(&x));
    let y_rt = aff.forward(&aff.inverse(&y));
    // 2. apply_linear(solve_linear(x)) == x and solve_linear(apply_linear(x)) == x
    let sx = aff.apply_linear(&x);
    let x_lin_rt = aff.solve_linear(&sx);
    let y_lin_rt = aff.apply_linear(&aff.solve_linear(&y));
    // 3. vjp(solve_linear_transpose(g)) == g and solve_linear_transpose(vjp(g)) == g
    let g_rt1 = aff.vjp(&aff.solve_linear_transpose(&g));
    let g_rt2 = aff.solve_linear_transpose(&aff.vjp(&g));
    for i in 0..d {
        assert!((x[i] - x_rt[i]).abs() < 1e-12);
        assert!((y[i] - y_rt[i]).abs() < 1e-12);
        assert!((x[i] - x_lin_rt[i]).abs() < 1e-12);
        assert!((y[i] - y_lin_rt[i]).abs() < 1e-12);
        assert!((g[i] - g_rt1[i]).abs() < 1e-12);
        assert!((g[i] - g_rt2[i]).abs() < 1e-12);
    }

    // 4. Adjoint identities: <S x, y> == <x, S^T y> and <S^{-1} x, y> == <x, S^{-T} y>
    assert!((dot(&sx, &y) - dot(&x, &aff.vjp(&y))).abs() < 1e-12);
    assert!(
        (dot(&aff.solve_linear(&x), &y) - dot(&x, &aff.solve_linear_transpose(&y))).abs() < 1e-12
    );

    // 5. Verify exact log|det S| against both explicit dense matrix determinant
    //    and central-difference numerical Jacobian of forward(x).
    let mut s_dense = Mat::<f64>::zeros(d, d);
    let mut j_num = Mat::<f64>::zeros(d, d);
    // Exact binary step 2^-18 eliminates step-size representation error on affine forward(x).
    let eps = 2.0_f64.powi(-18);
    for j in 0..d {
        let mut ej = vec![0.0; d];
        ej[j] = 1.0;
        let col = aff.apply_linear(&ej);
        let mut xp = x;
        let mut xm = x;
        xp[j] += eps;
        xm[j] -= eps;
        let fp = aff.forward(&xp);
        let fm = aff.forward(&xm);
        for i in 0..d {
            s_dense[(i, j)] = col[i];
            j_num[(i, j)] = (fp[i] - fm[i]) / (2.0 * eps);
        }
    }
    let dense_log_det = s_dense.determinant().abs().ln();
    let num_jac_log_det = j_num.determinant().abs().ln();
    assert!(
        (aff.log_det() - dense_log_det).abs() < 1e-12,
        "stored={} vs dense={dense_log_det}",
        aff.log_det()
    );
    assert!(
        (aff.log_det() - num_jac_log_det).abs() < 1e-9,
        "stored={} vs num_jac={num_jac_log_det}",
        aff.log_det()
    );
}

#[test]
fn dplr_woodbury_legacy_json_and_defensive_mixture_grad() {
    let d = 6;
    let (shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs) = make_non_orthonormal_dplr_fixture();
    let aff = AffineWhitening::try_from_dplr(
        shift.clone(),
        d_inv_sqrt.clone(),
        bulk,
        ritz_vals.clone(),
        ritz_vecs.clone(),
    )
    .expect("valid DPLR");
    let x = [0.73, -1.41, 0.29, 2.05, -0.88, 1.17];
    let g = [1.1, -0.6, 0.85, -1.9, 0.22, 0.64];
    let u = aff.forward(&x);

    // Legacy JSON deserialization without `woodbury_k` still produces exact Woodbury inverse.
    let legacy_json = serde_json::json!({
        "dim": d,
        "shift": shift,
        "op": {
            "Dplr": {
                "d_inv_sqrt": d_inv_sqrt,
                "bulk": bulk,
                "ritz_vals": ritz_vals,
                "ritz_vecs": ritz_vecs,
                "log_det": aff.log_det()
            }
        }
    });
    let legacy_aff: AffineWhitening =
        serde_json::from_value(legacy_json).expect("legacy DPLR JSON must deserialize");
    assert_eq!(legacy_aff.validate(), Ok(()));
    let legacy_inv = legacy_aff.inverse(&u);
    let legacy_st = legacy_aff.solve_linear_transpose(&g);
    let exact_st = aff.solve_linear_transpose(&g);
    for i in 0..d {
        assert!((x[i] - legacy_inv[i]).abs() < 1e-12);
        assert!((exact_st[i] - legacy_st[i]).abs() < 1e-12);
    }

    // End-to-end Gaussian quadratic-form gradient check with a non-orthonormal DPLR chart:
    // f(z) = -0.5 * ||L^{-1}(z - shift)||^2 has grad_z f(z) = -L^{-T} L^{-1}(z - shift).
    let mut chart_scale = aff;
    chart_scale.shift.fill(0.0);
    let log_q = |z: &[f64]| -> f64 {
        let mut diff = vec![0.0; d];
        for i in 0..d {
            diff[i] = z[i] - shift[i];
        }
        let eps_v = chart_scale.inverse(&diff);
        -0.5 * eps_v.iter().map(|v| v * v).sum::<f64>() - chart_scale.log_det()
    };
    let z_pt = [0.5, -0.8, 0.3, -1.1, 1.4, -0.2];
    let mut diff = vec![0.0; d];
    for i in 0..d {
        diff[i] = z_pt[i] - shift[i];
    }
    let eps_v = chart_scale.inverse(&diff);
    let neg_eps: Vec<f64> = eps_v.iter().map(|&v| -v).collect();
    let grad = chart_scale.solve_linear_transpose(&neg_eps);
    let eps = 1e-6;
    for j in 0..d {
        let mut zp = z_pt;
        let mut zm = z_pt;
        zp[j] += eps;
        zm[j] -= eps;
        let fd = (log_q(&zp) - log_q(&zm)) / (2.0 * eps);
        assert!(
            (grad[j] - fd).abs() < 1e-6,
            "DPLR quadratic-form grad[{j}] mismatch: analytic={} vs fd={fd}",
            grad[j]
        );
    }
}

#[test]
fn dplr_rejects_singular_mk_and_falls_back_to_diagonal() {
    // beta = 1.0, ritz_val = 4.0 => delta = 0.5 - 1.0 = -0.5.
    // With ||v||^2 = 2.0, M_1 = 1.0 + (-0.5) * 2.0 = 0.0 (exact singularity).
    let shift = vec![0.0, 0.0];
    let d_inv_sqrt = vec![1.5, 0.75];
    let ritz_vals = vec![4.0];
    let ritz_vecs = vec![1.0, 1.0]; // ||v||^2 = 2.0

    let err = AffineWhitening::try_from_dplr(
        shift.clone(),
        d_inv_sqrt.clone(),
        1.0,
        ritz_vals.clone(),
        ritz_vecs.clone(),
    );
    assert!(
        err.is_err(),
        "expected singular M_k to be rejected, got {err:?}"
    );

    let fallback =
        AffineWhitening::from_dplr_or_diagonal(shift, d_inv_sqrt, 1.0, ritz_vals, ritz_vecs);
    assert!(
        matches!(fallback.op, AffineOperator::Diagonal { .. }),
        "expected Diagonal fallback for singular M_k, got {:?}",
        fallback.op
    );
    assert_eq!(fallback.validate(), Ok(()));

    // Also test k == 0 DPLR edge case.
    let empty_k =
        AffineWhitening::try_from_dplr(vec![0.5, -0.5], vec![2.0, 0.5], 4.0, vec![], vec![])
            .expect("k == 0 DPLR must succeed");
    assert_eq!(empty_k.validate(), Ok(()));
    let u = empty_k.forward(&[1.0, -2.0]);
    let rt = empty_k.inverse(&u);
    assert!((rt[0] - 1.0).abs() < 1e-12 && (rt[1] + 2.0).abs() < 1e-12);
}

// =========================================================================
// Formal Verification Finding F-1 & M2-F4: FunnelTransform & Topological Sort
// =========================================================================

fn make_valid_funnel_child(c: usize, p: usize, loc_parents: Vec<(usize, f64, f64)>) -> FunnelChild {
    FunnelChild {
        child_idx: c,
        parent_idx: p,
        alpha: 0.5,
        anchor_c: 0.0,
        log_a: 0.0,
        log_b: Some(-1.0),
        fit_r2: 0.98,
        loc_offset: 0.25,
        loc_parents,
    }
}

fn make_valid_plan() -> FrozenTransform {
    // Eight-schools-like 5D plan: R = {0, 1, 2}, C = {3, 4}, order = [2, 0, 1, 4, 3].
    let funnel = FunnelTransform::try_from_parts(
        5,
        vec![2, 0, 1, 4, 3],
        vec![
            make_valid_funnel_child(3, 0, vec![(1, 0.5, 0.0)]),
            make_valid_funnel_child(4, 0, vec![(1, -0.3, 0.1), (2, 0.2, -0.4)]),
        ],
    )
    .expect("valid funnel");
    let inv_s2 = 2.0_f64.sqrt().recip();
    let shear = QuadraticShear {
        dim: 5,
        free_indices: vec![1, 2],
        basis: vec![vec![inv_s2, inv_s2], vec![-inv_s2, inv_s2]],
        coeffs: vec![(1, 0, 0, 0.25)],
        rho_before: 0.5,
        rho_after: 0.1,
    };
    FrozenTransform {
        dim: 5,
        funnel,
        affine: AffineWhitening::identity(5),
        shear,
        charts: vec![
            LocalChart {
                center: vec![0.0; 5],
                scale: AffineWhitening::identity(5),
                weight: 0.5,
                mode_lp: -2.0,
            },
            LocalChart {
                center: vec![1.0; 5],
                scale: AffineWhitening::identity(5),
                weight: 0.3,
                mode_lp: -2.5,
            },
            LocalChart {
                center: vec![-1.0; 5],
                scale: AffineWhitening::identity(5),
                weight: 0.2,
                mode_lp: -3.0,
            },
        ],
        pathfinder_starts: vec![vec![0.1; 5]],
        mode_converged: true,
        phase1_evals: 42,
        phase1_nonfinite: 0,
    }
}

#[test]
fn plan_validation_accepts_valid_and_empty_plans() {
    let plan = make_valid_plan();
    assert_eq!(plan.validate(), Ok(()));

    let empty_funnel = FunnelTransform::try_from_parts(0, vec![], vec![]).expect("empty funnel");
    assert_eq!(empty_funnel.validate(), Ok(()));
    let empty_plan = FrozenTransform {
        dim: 0,
        funnel: empty_funnel,
        affine: AffineWhitening::identity(0),
        shear: QuadraticShear::identity(0),
        charts: vec![LocalChart {
            center: vec![],
            scale: AffineWhitening::identity(0),
            weight: 1.0,
            mode_lp: 0.0,
        }],
        pathfinder_starts: vec![],
        mode_converged: true,
        phase1_evals: 0,
        phase1_nonfinite: 0,
    };
    assert_eq!(empty_plan.validate(), Ok(()));

    // Verify funnel_topological_order includes location-parent edges cleanly.
    let order = funnel_topological_order(5, &[(0, 3), (1, 3), (0, 4), (2, 4), (1, 4)]);
    let tf = FunnelTransform::from_parts(
        5,
        order,
        vec![
            make_valid_funnel_child(3, 0, vec![(1, 0.5, 0.0)]),
            make_valid_funnel_child(4, 0, vec![(1, -0.3, 0.1), (2, 0.2, -0.4)]),
        ],
    );
    assert_eq!(tf.validate(), Ok(()));
}

#[test]
fn funnel_validation_rejects_all_pudding_mutants() {
    // Mutant 1: order length mismatch
    let mut f = make_valid_plan().funnel;
    f.order = vec![2, 0, 1, 4];
    assert!(f.validate().is_err());
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4], f.children.clone()).is_err());

    // Mutant 2: order index out of range
    let mut f = make_valid_plan().funnel;
    f.order = vec![2, 0, 1, 4, 5];
    assert!(f.validate().is_err());

    // Mutant 3: duplicate index in order
    let mut f = make_valid_plan().funnel;
    f.order = vec![2, 0, 1, 4, 4];
    assert!(f.validate().is_err());

    // Mutant 4: duplicate child_idx
    let mut children = make_valid_plan().funnel.children;
    children.push(make_valid_funnel_child(3, 1, vec![]));
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children.clone()).is_err());
    let mut dup_f = make_valid_plan().funnel;
    dup_f.children = children;
    assert!(dup_f.validate().is_err());

    // Mutant 5: out-of-range child_idx / parent_idx / loc_idx
    let mut children = make_valid_plan().funnel.children;
    children[0].parent_idx = 7;
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    let mut children = make_valid_plan().funnel.children;
    children[0].child_idx = 9;
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    let mut children = make_valid_plan().funnel.children;
    children[0].loc_parents = vec![(5, 0.1, 0.0)];
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    // Mutant 6: self-loop and 2-cycle / parent not before child in order
    let mut children = make_valid_plan().funnel.children;
    children[0].parent_idx = 3;
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    let cycle_children = vec![
        make_valid_funnel_child(3, 4, vec![]),
        make_valid_funnel_child(4, 3, vec![]),
    ];
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], cycle_children).is_err());

    // Mutant 7: location parent is a scale child (M2-F4), or equals scale parent, or non-finite weight
    let mut children = make_valid_plan().funnel.children;
    children[0].loc_parents = vec![(4, 0.2, 0.0)];
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    let mut children = make_valid_plan().funnel.children;
    children[0].loc_parents = vec![(0, 0.2, 0.0)];
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    let mut children = make_valid_plan().funnel.children;
    children[0].loc_parents = vec![(1, f64::NAN, 0.0)];
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

    // Mutant 8: R after C in order
    let children = make_valid_plan().funnel.children;
    assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 4, 1, 3], children).is_err());

    // Numerical parameter mutants (non-finite alpha, anchor_c, log_a, log_b, loc_offset)
    for mutate in [
        |c: &mut FunnelChild| c.alpha = f64::NAN,
        |c: &mut FunnelChild| c.anchor_c = f64::INFINITY,
        |c: &mut FunnelChild| c.log_a = f64::NEG_INFINITY,
        |c: &mut FunnelChild| c.log_b = Some(f64::NAN),
        |c: &mut FunnelChild| c.loc_offset = f64::INFINITY,
        |c: &mut FunnelChild| c.fit_r2 = f64::NAN,
    ] {
        let mut children = make_valid_plan().funnel.children;
        mutate(&mut children[0]);
        assert!(
            FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err(),
            "expected non-finite FunnelChild parameter to be rejected"
        );
    }
}

#[test]
#[should_panic(expected = "FunnelTransform::from_parts invariant violation")]
fn funnel_from_parts_enforces_validation_on_construction() {
    let mut children = make_valid_plan().funnel.children;
    // Attach scale child 4 as a location parent of scale child 3 (violates M2-F4 / F-1).
    children[0].loc_parents = vec![(4, 0.2, 0.0)];
    let _ = FunnelTransform::from_parts(5, vec![2, 0, 1, 4, 3], children);
}

#[test]
fn frozen_transform_validation_rejects_bad_affine_shear_and_charts() {
    // Empty charts
    let mut p = make_valid_plan();
    p.charts.clear();
    assert!(p.validate().is_err());

    // Non-positive and NaN chart weight
    let mut p = make_valid_plan();
    p.charts[1].weight = 0.0;
    p.charts[0].weight = 0.8;
    assert!(p.validate().is_err());

    let mut p = make_valid_plan();
    p.charts[1].weight = f64::NAN;
    assert!(p.validate().is_err());

    // Weights not summing to 1
    let mut p = make_valid_plan();
    p.charts[2].weight = 0.1;
    assert!(p.validate().is_err());

    // Bad chart center dimension
    let mut p = make_valid_plan();
    p.charts[0].center.pop();
    assert!(p.validate().is_err());

    // Bad shear: p >= c (violates strict lower-triangularity)
    let mut p = make_valid_plan();
    p.shear.coeffs = vec![(1, 1, 1, 0.2)];
    assert!(p.validate().is_err());

    // Bad shear: p > q
    let mut p = make_valid_plan();
    p.shear.coeffs = vec![(1, 1, 0, 0.2)];
    assert!(p.validate().is_err());

    // Bad shear: out-of-bounds free_indices
    let mut p = make_valid_plan();
    p.shear.free_indices = vec![1, 5];
    assert!(p.validate().is_err());

    // Bad shear: non-orthonormal basis
    let mut p = make_valid_plan();
    p.shear.basis = vec![vec![1.0, 0.0], vec![0.5, 0.5]];
    assert!(p.validate().is_err());

    // Bad affine: non-positive diagonal scale
    let mut p = make_valid_plan();
    p.affine = AffineWhitening {
        dim: 5,
        shift: vec![0.0; 5],
        op: AffineOperator::Diagonal {
            scale: vec![1.0, 0.0, 1.0, 1.0, 1.0],
            log_det: 0.0,
        },
    };
    assert!(p.validate().is_err());

    // Bad affine: stale DPLR log_det
    let mut p = make_valid_plan();
    let mut dplr = AffineWhitening::try_from_dplr(
        vec![0.0; 5],
        vec![1.0; 5],
        1.0,
        vec![2.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0],
    )
    .expect("valid dplr");
    if let AffineOperator::Dplr { log_det, .. } = &mut dplr.op {
        *log_det += 1.0;
    }
    p.affine = dplr;
    assert!(p.validate().is_err());
}

// =========================================================================
// Formal Verification Finding F-6: stage_chain_id Range Guard & Injectivity
// =========================================================================

#[test]
fn stage_chain_id_const_valid_for_all_14_stages() {
    const STAGES: [u32; 14] = [
        STAGE_SCOUT,
        STAGE_FUNNEL,
        STAGE_CHART,
        STAGE_WHITEN,
        STAGE_QTM,
        STAGE_GATE_PILOT,
        STAGE_TIER0_PROD,
        STAGE_TIER1_PILOT,
        STAGE_TIER1_PROD,
        STAGE_SMC_PILOT,
        STAGE_SMC_PROD,
        STAGE_NUTS,
        STAGE_BRIDGE,
        STAGE_BASIN,
    ];
    const MAX_LOCAL: u32 = (1 << 20) - 1;
    const FIRST_ID: u32 = stage_chain_id(STAGE_SCOUT, 0);
    const LAST_ID: u32 = stage_chain_id(STAGE_BASIN, MAX_LOCAL);
    assert_eq!(FIRST_ID, 1 << 20);
    assert_eq!(LAST_ID, (14 << 20) | MAX_LOCAL);

    let mut seen = std::collections::HashSet::new();
    for &stage in &STAGES {
        assert!((1..=14).contains(&stage));
        for local in [0, 1, 0x000F_0000, MAX_LOCAL] {
            let id = stage_chain_id(stage, local);
            assert_eq!(id >> 20, stage);
            assert_eq!(id & 0x000F_FFFF, local);
            assert!(seen.insert(id), "duplicate stage_chain_id {id}");
        }
    }
}

#[test]
#[should_panic(expected = "stage_tag must be < 2^12")]
fn stage_chain_id_rejects_stage_tag_overflow() {
    let _ = stage_chain_id(1 << 12, 0);
}

#[test]
#[should_panic(expected = "local_id must be < 2^20")]
fn stage_chain_id_rejects_local_id_overflow() {
    let _ = stage_chain_id(STAGE_FUNNEL, 1 << 20);
}
