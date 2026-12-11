//! Unified `StateGraph`: MBAR over arbitrary state collections plus weighted GLS
//! reconciliation of pairwise log-ratios with the exact cycle-residual chi-square.
//!
//! States can be tempering rungs, split halves, independent islands, or mapped mode charts
//! — anything with an evaluable unnormalized log-density `ln q_k`.
//!
//! * [`mbar`] solves the self-consistent MBAR equations (Shirts & Chodera 2008; the
//!   reverse-logistic-regression MLE of Geyer 1994) by gauge-fixed Newton iteration on the
//!   convex dual, returning `ln Z_k`, relative masses, the asymptotic covariance
//!   `Theta = W^T (I - W N W^T)^+ W` and per-state importance weights.
//! * [`StateGraph::solve`] reconciles independent pairwise estimates `r_ij ~ ln Z_j - ln Z_i`
//!   with variances `v_ij` by weighted least squares on the graph Laplacian. The residual
//!   sum of squares is the **holonomy** of the estimates around cycles: under correct,
//!   independent, Gaussian edge estimators it is exactly `chi^2_{E - (V - C)}`
//!   (`C` connected components), so the reported `p_value` is a calibrated consistency test.

use serde::{Deserialize, Serialize};

use crate::error::VNextError;
use crate::linalg;
use crate::num::{chi2_sf, logsumexp};

/// MBAR solution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MbarSolution {
    /// `ln Z_k` up to the gauge `ln Z_0 = log_z0` (the value supplied to [`mbar`]).
    pub log_z: Vec<f64>,
    /// Asymptotic covariance of `ln Z` (`K x K`, row-major; gauge-invariant differences).
    pub cov: Vec<f64>,
    /// Relative masses `Z_k / sum_j Z_j`.
    pub masses: Vec<f64>,
    /// Newton iterations used.
    pub iterations: usize,
    /// Final max-norm of the self-consistency residual (relative to counts).
    pub residual: f64,
}

impl MbarSolution {
    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.log_z.len()
    }

    /// Variance of `ln Z_j - ln Z_i`.
    pub fn var_diff(&self, i: usize, j: usize) -> f64 {
        let k = self.n_states();
        (self.cov[i * k + i] + self.cov[j * k + j] - 2.0 * self.cov[i * k + j]).max(0.0)
    }
}

/// Solve MBAR for `K` states from pooled samples.
///
/// `log_q[k][n]` is `ln q_k(x_n)` for every pooled sample `n` (samples from all states
/// concatenated); `counts[k]` is the number of samples drawn from state `k`. The gauge is
/// `ln Z_0 = log_z0` (pass the known log-normalizer of state 0, or `0` for ratios).
///
/// The Newton solver is fused and allocation-free after one `n x K` weight buffer:
/// weights and the dual objective are recomputed in place with streaming log-sum-exp
/// (no per-sample `Vec` per iteration or line-search trial), and iteration stops when
/// a full-rank (Cholesky) Newton step satisfies both the decrement certificate
/// `lambda^2 / 2 <= gap_tol` and the derived step bound
/// `||delta f||_inf <= sqrt(2 * gap_tol)` (see [`mbar_with_gap_tol`]); a singular
/// Hessian can therefore never certify convergence.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] on shape errors and [`VNextError::Numerical`] if the
/// Newton iteration fails to converge (disconnected states with zero overlap).
pub fn mbar(log_q: &[Vec<f64>], counts: &[usize], log_z0: f64) -> Result<MbarSolution, VNextError> {
    mbar_with_gap_tol(log_q, counts, log_z0, f64::EPSILON)
}

/// [`mbar`] with an explicit objective-gap tolerance for the Newton-decrement
/// stopping rule `lambda^2 / 2 <= gap_tol`, additionally requiring the Newton
/// step `||delta f||_inf <= sqrt(2 * gap_tol)` from a full-rank Cholesky solve
/// (the decrement alone does not bound `||f - f*||` under flat curvature).
/// Contract callers pass half their `ln Z` variance budget,
/// `alpha * eps^2 / 2` (half the budget for optimisation error, half for
/// statistics), which makes the step bound `eps * sqrt(alpha)`; the default
/// [`mbar`] tolerance is unit roundoff.
///
/// # Errors
/// Returns [`VNextError::InvalidInput`] on shape errors, a negative/non-finite
/// `gap_tol`, or [`VNextError::Numerical`] on non-convergence.
pub fn mbar_with_gap_tol(
    log_q: &[Vec<f64>],
    counts: &[usize],
    log_z0: f64,
    gap_tol: f64,
) -> Result<MbarSolution, VNextError> {
    if !(gap_tol.is_finite() && gap_tol >= 0.0) {
        return Err(VNextError::InvalidInput(
            "mbar: gap tolerance must be finite and nonnegative".into(),
        ));
    }
    mbar_inner(log_q, counts, log_z0, gap_tol)
}

fn mbar_inner(
    log_q: &[Vec<f64>],
    counts: &[usize],
    log_z0: f64,
    gap_tol: f64,
) -> Result<MbarSolution, VNextError> {
    let k = log_q.len();
    if k == 0 || counts.len() != k {
        return Err(VNextError::InvalidInput(
            "mbar: empty or mismatched states".into(),
        ));
    }
    let n = log_q[0].len();
    if log_q.iter().any(|r| r.len() != n) || counts.iter().sum::<usize>() != n || n == 0 {
        return Err(VNextError::InvalidInput(
            "mbar: every state row must cover all pooled samples and counts must sum to N".into(),
        ));
    }
    let nk: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    let ln_nk: Vec<f64> = nk.iter().map(|&c| c.ln()).collect();
    // g_k = -ln Z_k (gauge g_0 = -log_z0); initialize from one self-consistent sweep.
    let mut g = vec![0.0; k];
    // One reused SoA weight buffer `W[s * k + j]`, refilled in place (S4): the fused
    // log-sum-exp streams over states without allocating per-sample term vectors.
    let mut wbuf = vec![0.0_f64; n * k];
    let fill_weights = |g: &[f64], w: &mut [f64]| {
        for s in 0..n {
            let mut mx = f64::NEG_INFINITY;
            for j in 0..k {
                if counts[j] > 0 {
                    mx = mx.max(ln_nk[j] + g[j] + log_q[j][s]);
                }
            }
            let mut sum = 0.0_f64;
            for j in 0..k {
                if counts[j] > 0 {
                    sum += (ln_nk[j] + g[j] + log_q[j][s] - mx).exp();
                }
            }
            let den = mx + sum.ln();
            for j in 0..k {
                w[s * k + j] = (g[j] + log_q[j][s] - den).exp();
            }
        }
    };
    let col_sums = |w: &[f64]| -> Vec<f64> {
        let mut col = vec![0.0_f64; k];
        for s in 0..n {
            for j in 0..k {
                col[j] += w[s * k + j];
            }
        }
        col
    };
    // Self-consistent warm start (two sweeps).
    for _ in 0..2 {
        fill_weights(&g, &mut wbuf);
        let col = col_sums(&wbuf);
        for i in 0..k {
            if col[i] > 0.0 {
                g[i] -= col[i].ln();
            }
        }
        let shift = g[0];
        for gi in &mut g {
            *gi -= shift;
        }
    }
    let objective = |g: &[f64]| -> f64 {
        let mut f = 0.0;
        for s in 0..n {
            let mut mx = f64::NEG_INFINITY;
            for j in 0..k {
                if counts[j] > 0 {
                    mx = mx.max(ln_nk[j] + g[j] + log_q[j][s]);
                }
            }
            let mut sum = 0.0_f64;
            for j in 0..k {
                if counts[j] > 0 {
                    sum += (ln_nk[j] + g[j] + log_q[j][s] - mx).exp();
                }
            }
            f += mx + sum.ln();
        }
        f - (0..k).map(|j| nk[j] * g[j]).sum::<f64>()
    };
    let mut iterations = 0;
    let residual: f64;
    let mut decrement_converged = false;
    // Step-norm tolerance derived from the gap tolerance, not a free constant:
    // the contract `lambda^2 / 2 <= gap_tol` with `gap_tol = alpha * eps^2 / 2`
    // bounds the remaining *objective* gap, but `||f - f*||` also needs the
    // Newton correction itself small. `sqrt(2 * gap_tol) = eps * sqrt(alpha)`
    // is the log-normalizer scale the gap budget was expressed in, so both
    // criteria are required (curvature can make the decrement tiny far from
    // the optimum when the Hessian is nearly flat).
    let step_tol = (2.0 * gap_tol).sqrt();
    // Gauge: the first sampled state; unsampled states do not enter the dual objective and
    // are recovered afterwards from the self-consistent formula.
    let free: Vec<usize> = (0..k).filter(|&j| counts[j] > 0).skip(1).collect();
    let m = free.len();
    for it in 0..200 {
        iterations = it + 1;
        fill_weights(&g, &mut wbuf);
        let col = col_sums(&wbuf);
        let grad: Vec<f64> = (0..k).map(|j| nk[j] * col[j] - nk[j]).collect();
        if m == 0 {
            break;
        }
        // Hessian H_ab = N_a delta_ab col_a - sum_n N_a W_na N_b W_nb on free coordinates.
        let mut h = vec![0.0; m * m];
        for (a, &fa) in free.iter().enumerate() {
            for (b, &fb) in free.iter().enumerate() {
                let cross: f64 = (0..n)
                    .map(|s| wbuf[s * k + fa] * wbuf[s * k + fb])
                    .sum::<f64>()
                    * nk[fa]
                    * nk[fb];
                h[a * m + b] = if a == b { nk[fa] * col[fa] } else { 0.0 } - cross;
            }
        }
        let rhs: Vec<f64> = free.iter().map(|&fa| -grad[fa]).collect();
        // Full-rank Newton step only via a successful Cholesky factorisation.
        // A singular/rank-deficient Hessian (disconnected or saturated states)
        // must never manufacture a zero decrement through a pseudo-inverse:
        // fall back to the count-scaled gradient step `-grad_j / N_j` (the
        // self-consistent sweep direction, a descent direction for this convex
        // dual) purely as a line-search direction, never as a convergence proof.
        let mut chol = h.clone();
        let (step, full_rank) = if linalg::cholesky(&mut chol, m).is_ok() {
            (linalg::chol_solve(&chol, m, &rhs), true)
        } else {
            (
                free.iter()
                    .map(|&fa| -grad[fa] / nk[fa])
                    .collect::<Vec<f64>>(),
                false,
            )
        };
        let step_inf: f64 = step.iter().fold(0.0_f64, |mx, &v| mx.max(v.abs()));
        // Newton decrement lambda^2 = grad^T H^{-1} grad = -grad_free . step bounds
        // the remaining objective gap by ~lambda^2 / 2 (Boyd & Vandenberghe).
        // Accept it only with a full-rank step whose own size is within the
        // derived step tolerance: with flat curvature the decrement alone is
        // tiny arbitrarily far from `f*` (the step is not).
        let decrement2: f64 = free
            .iter()
            .zip(&step)
            .map(|(&fa, &st)| -grad[fa] * st)
            .sum();
        if full_rank
            && step.iter().all(|v| v.is_finite())
            && decrement2.is_finite()
            && decrement2 >= 0.0
            && 0.5 * decrement2 <= gap_tol
            && step_inf <= step_tol
        {
            decrement_converged = true;
            break;
        }
        if step_inf == 0.0 || !step.iter().all(|v| v.is_finite()) {
            break;
        }
        let f0 = objective(&g);
        let mut t = 1.0;
        let mut accepted = false;
        for _ in 0..60 {
            let mut trial = g.clone();
            for (a, &fa) in free.iter().enumerate() {
                trial[fa] += t * step[a];
            }
            let f1 = objective(&trial);
            if f1.is_finite() && f1 <= f0 + 1e-12 * f0.abs().max(1.0) {
                g = trial;
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    // Report (and gate on) the residual at the final iterate, not the stale
    // pre-step gradient of the last loop pass.
    {
        fill_weights(&g, &mut wbuf);
        let col = col_sums(&wbuf);
        residual = (0..k)
            .map(|j| ((nk[j] * col[j] - nk[j]) / nk[j].max(1.0)).abs())
            .fold(0.0, f64::max);
    }
    if (m > 0 && !decrement_converged) || (m == 0 && !(residual < 1e-6)) {
        return Err(VNextError::Numerical(format!(
            "mbar did not converge with full-rank certificate (residual {residual:.3e}); states may have no overlap"
        )));
    }
    {
        fill_weights(&g, &mut wbuf);
        let col = col_sums(&wbuf);
        for i in (0..k).filter(|&j| counts[j] == 0) {
            let s = col[i];
            if !(s.is_finite() && s > 0.0) {
                return Err(VNextError::Numerical(format!(
                    "mbar unsampled state {i} has non-positive overlap weight sum ({s:.3e})"
                )));
            }
            g[i] -= s.ln();
        }
        let shift = g[0];
        for gi in &mut g {
            *gi -= shift;
        }
    }
    let log_z: Vec<f64> = g.iter().map(|&gi| -gi + log_z0).collect();
    // Asymptotic covariance Theta = W^T (I - W N W^T)^+ W via the K x K eigensystem of W^T W.
    fill_weights(&g, &mut wbuf);
    let mut wtw = vec![0.0; k * k];
    for s in 0..n {
        for a in 0..k {
            for b in 0..k {
                wtw[a * k + b] += wbuf[s * k + a] * wbuf[s * k + b];
            }
        }
    }
    let (vals, vecs) = linalg::sym_eig(&wtw, k);
    let sig: Vec<f64> = vals.iter().map(|&v| v.max(0.0).sqrt()).collect();
    // M = I - Sigma V^T N V Sigma
    let mut mm = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..k {
            let vnv: f64 = (0..k)
                .map(|j| vecs[j * k + a] * nk[j] * vecs[j * k + b])
                .sum();
            mm[a * k + b] = if a == b { 1.0 } else { 0.0 } - sig[a] * vnv * sig[b];
        }
    }
    let mp = linalg::sym_pinv(&mm, k);
    // Theta = V Sigma M^+ Sigma V^T
    let mut cov = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s = 0.0;
            for a in 0..k {
                for b in 0..k {
                    s += vecs[i * k + a] * sig[a] * mp[a * k + b] * sig[b] * vecs[j * k + b];
                }
            }
            cov[i * k + j] = s;
        }
    }
    // Gauge-fix the covariance onto state 0: `Theta` from the pseudo-inverse
    // carries an arbitrary common-mode component `s * 11^T` (the gauge null
    // space), which cancels in every `var_diff` but makes individual entries
    // meaningless. `D_ij = Theta_ij - Theta_i0 - Theta_0j + Theta_00` is the
    // covariance of the gauge-fixed differences `ln Z_i - ln Z_0` (row/column
    // 0 exactly zero, diagonals the variances `var_diff(0, i)`), leaving all
    // difference variances unchanged.
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(VNextError::Numerical(
            "mbar produced a non-finite covariance; states may be singular".into(),
        ));
    }
    {
        let gauge_row: Vec<f64> = (0..k).map(|j| cov[j]).collect();
        let gauge_col: Vec<f64> = (0..k).map(|i| cov[i * k]).collect();
        let c00 = cov[0];
        for i in 0..k {
            for j in 0..k {
                cov[i * k + j] = cov[i * k + j] - gauge_col[i] - gauge_row[j] + c00;
            }
        }
    }
    // A singular system must not surface as a bogus Ok: singular Hessians are
    // already rejected above (no full-rank step, no decrement acceptance, and
    // the final residual gate), and here the returned covariance must be
    // finite with non-negative diagonals. Tiny negative projected diagonals
    // from the pseudo-inverse gauge leakage are clamped to zero, exactly as
    // `var_diff` already clamped the corresponding difference variance.
    if log_z.iter().any(|v| !v.is_finite()) {
        return Err(VNextError::Numerical(
            "mbar produced non-finite log-normalizers; states may be singular".into(),
        ));
    }
    for i in 0..k {
        if cov[i * k + i] < 0.0 {
            cov[i * k + i] = 0.0;
        }
    }
    let lse = logsumexp(&log_z);
    let masses = log_z.iter().map(|&l| (l - lse).exp()).collect();
    Ok(MbarSolution {
        log_z,
        cov,
        masses,
        iterations,
        residual,
    })
}

/// Normalized MBAR weights of the pooled samples under state `i` (for expectations
/// `E_i[h] = sum_n w_n h(x_n)`).
pub fn mbar_state_weights(
    log_q: &[Vec<f64>],
    counts: &[usize],
    sol: &MbarSolution,
    i: usize,
) -> Vec<f64> {
    let k = log_q.len();
    let n = log_q[0].len();
    // Streaming log-sum-exp over sampled states (no per-sample allocation).
    let lw: Vec<f64> = (0..n)
        .map(|s| {
            let mut mx = f64::NEG_INFINITY;
            for j in 0..k {
                if counts[j] > 0 {
                    mx = mx.max((counts[j] as f64).ln() - sol.log_z[j] + log_q[j][s]);
                }
            }
            let mut sum = 0.0_f64;
            for j in 0..k {
                if counts[j] > 0 {
                    sum += ((counts[j] as f64).ln() - sol.log_z[j] + log_q[j][s] - mx).exp();
                }
            }
            log_q[i][s] - (mx + sum.ln())
        })
        .collect();
    crate::num::normalize_log_weights(&lw)
}

/// Pairwise Bennett acceptance ratio (two-state MBAR): returns `(ln Z_j - ln Z_i, variance)`.
///
/// `lq_i_at_i[n]`, `lq_j_at_i[n]` evaluate both states at samples from `i`;
/// `lq_i_at_j`, `lq_j_at_j` at samples from `j`.
///
/// # Errors
/// Propagates [`mbar`] errors.
pub fn bar_pair(
    lq_i_at_i: &[f64],
    lq_j_at_i: &[f64],
    lq_i_at_j: &[f64],
    lq_j_at_j: &[f64],
) -> Result<(f64, f64), VNextError> {
    let row_i: Vec<f64> = lq_i_at_i.iter().chain(lq_i_at_j).copied().collect();
    let row_j: Vec<f64> = lq_j_at_i.iter().chain(lq_j_at_j).copied().collect();
    let sol = mbar(&[row_i, row_j], &[lq_i_at_i.len(), lq_i_at_j.len()], 0.0)?;
    Ok((sol.log_z[1] - sol.log_z[0], sol.var_diff(0, 1)))
}

/// One measured edge `r ~ ln Z_to - ln Z_from` with variance `var`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Edge {
    /// Source state.
    pub from: usize,
    /// Destination state.
    pub to: usize,
    /// Measured log-ratio.
    pub log_ratio: f64,
    /// Variance of the measurement.
    pub var: f64,
}

/// GLS reconciliation result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlsSolution {
    /// Reconciled potentials `ln Z_k` (gauge: first state of each component at its anchor).
    pub log_z: Vec<f64>,
    /// Marginal standard errors of the potentials (relative to the gauge).
    pub se: Vec<f64>,
    /// Cycle-residual (holonomy) chi-square.
    pub holonomy_chi2: f64,
    /// Degrees of freedom `E - (V - C)`.
    pub dof: usize,
    /// `Pr(chi^2_dof >= holonomy_chi2)`.
    pub p_value: f64,
    /// Standardized residual of every edge.
    pub standardized_residuals: Vec<f64>,
    /// Number of connected components.
    pub components: usize,
}

/// A graph of states with measured pairwise log-ratio edges.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StateGraph {
    /// State labels.
    pub labels: Vec<String>,
    /// Known anchors `(state, ln Z)` fixing the gauge (default: state 0 at 0).
    pub anchors: Vec<(usize, f64)>,
    /// Edges.
    pub edges: Vec<Edge>,
}

impl StateGraph {
    /// Graph with `n` states labelled `s0..`.
    pub fn new(n: usize) -> Self {
        Self {
            labels: (0..n).map(|i| format!("s{i}")).collect(),
            anchors: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.labels.len()
    }

    /// Fix `ln Z_state = value`.
    pub fn anchor(&mut self, state: usize, value: f64) {
        self.anchors.push((state, value));
    }

    /// Add a measured edge.
    pub fn add_edge(&mut self, from: usize, to: usize, log_ratio: f64, var: f64) {
        self.edges.push(Edge {
            from,
            to,
            log_ratio,
            var,
        });
    }

    /// Weighted GLS reconciliation and holonomy chi-square.
    ///
    /// # Errors
    /// Returns [`VNextError::InvalidInput`] for out-of-range states or non-positive variances.
    pub fn solve(&self) -> Result<GlsSolution, VNextError> {
        let v = self.n_states();
        if v == 0 {
            return Err(VNextError::InvalidInput("empty state graph".into()));
        }
        for e in &self.edges {
            if e.from >= v || e.to >= v || e.from == e.to {
                return Err(VNextError::InvalidInput(format!("bad edge {e:?}")));
            }
            if !(e.var > 0.0) || !e.var.is_finite() || !e.log_ratio.is_finite() {
                return Err(VNextError::InvalidInput(format!(
                    "edge {}->{} needs finite ratio and positive variance",
                    e.from, e.to
                )));
            }
        }
        // Connected components (union-find).
        let mut parent: Vec<usize> = (0..v).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for e in &self.edges {
            let (a, b) = (find(&mut parent, e.from), find(&mut parent, e.to));
            if a != b {
                parent[a] = b;
            }
        }
        let roots: Vec<usize> = (0..v).map(|i| find(&mut parent, i)).collect();
        let mut comp_ids: Vec<usize> = roots.clone();
        comp_ids.sort_unstable();
        comp_ids.dedup();
        let components = comp_ids.len();
        // Gauge node per component: an anchored state if any, else the smallest index.
        let mut gauge: Vec<Option<(usize, f64)>> = vec![None; v];
        for &(s, val) in &self.anchors {
            let r = roots[s];
            if gauge[r].is_none() {
                gauge[r] = Some((s, val));
            }
        }
        for i in 0..v {
            let r = roots[i];
            if gauge[r].is_none() {
                gauge[r] = Some((i, 0.0));
            }
        }
        let is_gauge: Vec<bool> = (0..v)
            .map(|i| gauge[roots[i]].is_some_and(|(s, _)| s == i))
            .collect();
        let free: Vec<usize> = (0..v).filter(|&i| !is_gauge[i]).collect();
        let pos: Vec<Option<usize>> = {
            let mut p = vec![None; v];
            for (k, &i) in free.iter().enumerate() {
                p[i] = Some(k);
            }
            p
        };
        let m = free.len();
        let mut lap = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        let fixed = |i: usize| gauge[roots[i]].map_or(0.0, |(_, val)| val);
        for e in &self.edges {
            let w = 1.0 / e.var;
            // residual r - (phi_to - phi_from)
            match (pos[e.from], pos[e.to]) {
                (Some(a), Some(b)) => {
                    lap[a * m + a] += w;
                    lap[b * m + b] += w;
                    lap[a * m + b] -= w;
                    lap[b * m + a] -= w;
                    rhs[b] += w * e.log_ratio;
                    rhs[a] -= w * e.log_ratio;
                }
                (None, Some(b)) => {
                    lap[b * m + b] += w;
                    rhs[b] += w * (e.log_ratio + fixed(e.from));
                }
                (Some(a), None) => {
                    lap[a * m + a] += w;
                    rhs[a] += w * (fixed(e.to) - e.log_ratio);
                }
                (None, None) => {}
            }
        }
        let mut l = lap.clone();
        let (phi_free, cov) = if m == 0 {
            (Vec::new(), Vec::new())
        } else if linalg::cholesky(&mut l, m).is_ok() {
            (linalg::chol_solve(&l, m, &rhs), linalg::chol_inverse(&l, m))
        } else {
            let p = linalg::sym_pinv(&lap, m);
            (linalg::matvec(&p, m, m, &rhs), p)
        };
        let mut log_z = vec![0.0; v];
        let mut se = vec![0.0; v];
        for i in 0..v {
            if let Some(k) = pos[i] {
                log_z[i] = phi_free[k];
                se[i] = cov[k * m + k].max(0.0).sqrt();
            } else {
                log_z[i] = fixed(i);
            }
        }
        let mut chi2 = 0.0;
        let mut std_res = Vec::with_capacity(self.edges.len());
        for e in &self.edges {
            let r = e.log_ratio - (log_z[e.to] - log_z[e.from]);
            chi2 += r * r / e.var;
            std_res.push(r / e.var.sqrt());
        }
        let dof = self.edges.len().saturating_sub(v - components);
        Ok(GlsSolution {
            log_z,
            se,
            holonomy_chi2: chi2,
            dof,
            p_value: chi2_sf(chi2, dof),
            standardized_residuals: std_res,
            components,
        })
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::{mbar, mbar_with_gap_tol};

    /// S4: fused MBAR recovers identical-state ratios exactly, and the
    /// Newton-decrement gap tolerance (`alpha * eps^2 / 2` contract form) stops at
    /// a solution agreeing with the tight-residual solve.
    #[test]
    fn mbar_fused_solve_and_gap_tolerance() {
        // Two states: ln q0 = -x^2/2, ln q1 = -(x-1)^2/2 - ln 2 (unnormalized
        // scales chosen so Z1/Z0 = 2 * sqrt(2 pi) / sqrt(2 pi) = 2 in the pooled
        // deterministic sample below only approximately; the exact check is the
        // tol-vs-tight agreement plus the identical-rows identity).
        let xs: Vec<f64> = (0..200)
            .map(|i| -3.0 + 6.0 * f64::from(i) / 199.0)
            .collect();
        let lq0: Vec<f64> = xs.iter().map(|x| -0.5 * x * x).collect();
        let lq1: Vec<f64> = xs
            .iter()
            .map(|x| -0.5 * (x - 1.0) * (x - 1.0) - 2.0_f64.ln())
            .collect();
        let counts = [100usize, 100];
        let tight = mbar(&[lq0.clone(), lq1.clone()], &counts, 0.0).unwrap();
        let tol = 0.05_f64.powi(2) * 0.05 / 2.0; // alpha * eps^2 / 2 with alpha = eps = 0.05
        let loose = mbar_with_gap_tol(&[lq0.clone(), lq1.clone()], &counts, 0.0, tol).unwrap();
        for j in 0..2 {
            assert!(
                (tight.log_z[j] - loose.log_z[j]).abs() < 0.05,
                "state {j}: tight {} vs gap-tol {}",
                tight.log_z[j],
                loose.log_z[j]
            );
        }
        assert!(loose.iterations <= tight.iterations + 1);
        // Identical rows: log-ratio exactly the gauge difference.
        let same = mbar(&[lq0.clone(), lq0.clone()], &counts, 0.0).unwrap();
        assert!((same.log_z[1] - same.log_z[0]).abs() < 1e-9);
        assert!(mbar_with_gap_tol(&[lq1], &counts[..1], 0.0, -1.0).is_err());
        assert!(mbar_with_gap_tol(&[lq0], &counts[..1], 0.0, f64::NAN).is_err());
    }

    /// S3: a saturated (rank-deficient) Hessian must not manufacture a zero
    /// Newton decrement and a false `Ok` with residual `1.0` and a negative
    /// covariance diagonal. The explicit singular/non-convergence error is
    /// returned instead (matching the pre-gap-tolerance solver).
    #[test]
    fn mbar_singular_hessian_does_not_return_bogus_ok() {
        let qs = vec![vec![0.0; 4], vec![1000.0, 1000.0, -1000.0, -1000.0]];
        match mbar(&qs, &[3, 1], 0.0) {
            Err(crate::error::VNextError::Numerical(_)) => {}
            Ok(sol) => {
                // Tolerated only if it is the true optimum with a valid
                // covariance — never the bogus residual-1.0 point.
                let exact = 1000.0 - 3.0_f64.ln();
                assert!(
                    (sol.log_z[1] - exact).abs() < 1e-6
                        && sol.residual < 1e-6
                        && sol
                            .cov
                            .iter()
                            .enumerate()
                            .all(|(i, &v)| { i % 3 != 0 || v >= 0.0 }),
                    "bogus Ok: {sol:?} (exact log_z[1] = {exact})"
                );
            }
            Err(e) => panic!("unexpected error kind: {e:?}"),
        }
    }

    /// S4: with weakly overlapping states the objective gap meets
    /// `alpha * eps^2 / 2` far from the optimum (flat curvature), so the
    /// stopping rule must also bound the Newton step. With
    /// `alpha = eps = 0.05` the loose solve lands within `eps` of the exact
    /// `log_z[1] = 2`.
    #[test]
    fn mbar_gap_tol_bounds_log_z_under_flat_curvature() {
        let qs = vec![vec![0.0; 4], vec![17.0, 17.0, -13.0, -13.0]];
        let tol = 0.05_f64.powi(2) * 0.05 / 2.0; // alpha * eps^2 / 2, alpha = eps = 0.05
        let loose = mbar_with_gap_tol(&qs, &[2, 2], 0.0, tol).unwrap();
        assert!(
            (loose.log_z[1] - 2.0).abs() <= 0.05,
            "log_z[1] {} vs exact 2 (residual {})",
            loose.log_z[1],
            loose.residual
        );
        let tight = mbar(&qs, &[2, 2], 0.0).unwrap();
        assert!(
            (tight.log_z[1] - 2.0).abs() <= 0.05,
            "tight log_z[1] {} vs exact 2",
            tight.log_z[1]
        );
    }

    #[test]
    fn mbar_rejects_singular_balanced_no_overlap_without_certificate() {
        let qs = vec![vec![0.0; 4], vec![1000.0, 1000.0, -1000.0, -1000.0]];
        assert!(
            matches!(
                mbar(&qs, &[2, 2], 0.0),
                Err(crate::VNextError::Numerical(_))
            ),
            "mbar must reject disconnected balanced states lacking a full-rank certificate"
        );
        let tol = 0.05_f64.powi(2) * 0.05 / 2.0;
        assert!(
            matches!(
                mbar_with_gap_tol(&qs, &[2, 2], 0.0, tol),
                Err(crate::VNextError::Numerical(_))
            ),
            "mbar_with_gap_tol must reject disconnected balanced states lacking a full-rank certificate"
        );
    }
}
