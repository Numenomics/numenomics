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
/// # Errors
/// Returns [`VNextError::InvalidInput`] on shape errors and [`VNextError::Numerical`] if the
/// Newton iteration fails to converge (disconnected states with zero overlap).
pub fn mbar(log_q: &[Vec<f64>], counts: &[usize], log_z0: f64) -> Result<MbarSolution, VNextError> {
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
    let weights = |g: &[f64]| -> Vec<Vec<f64>> {
        // W[n][k] = exp(g_k + u_kn) / sum_j N_j exp(g_j + u_jn)
        (0..n)
            .map(|s| {
                let terms: Vec<f64> = (0..k)
                    .map(|j| {
                        if counts[j] == 0 {
                            f64::NEG_INFINITY
                        } else {
                            ln_nk[j] + g[j] + log_q[j][s]
                        }
                    })
                    .collect();
                let den = logsumexp(&terms);
                (0..k).map(|j| (g[j] + log_q[j][s] - den).exp()).collect()
            })
            .collect()
    };
    // Self-consistent warm start (two sweeps).
    for _ in 0..2 {
        let w = weights(&g);
        for i in 0..k {
            let s: f64 = w.iter().map(|r| r[i]).sum();
            if s > 0.0 {
                g[i] -= s.ln();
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
            let terms: Vec<f64> = (0..k)
                .map(|j| {
                    if counts[j] == 0 {
                        f64::NEG_INFINITY
                    } else {
                        ln_nk[j] + g[j] + log_q[j][s]
                    }
                })
                .collect();
            f += logsumexp(&terms);
        }
        f - (0..k).map(|j| nk[j] * g[j]).sum::<f64>()
    };
    let mut iterations = 0;
    let mut residual = f64::INFINITY;
    // Gauge: the first sampled state; unsampled states do not enter the dual objective and
    // are recovered afterwards from the self-consistent formula.
    let free: Vec<usize> = (0..k).filter(|&j| counts[j] > 0).skip(1).collect();
    let m = free.len();
    for it in 0..200 {
        iterations = it + 1;
        let w = weights(&g);
        let col: Vec<f64> = (0..k).map(|j| w.iter().map(|r| r[j]).sum()).collect();
        let grad: Vec<f64> = (0..k).map(|j| nk[j] * col[j] - nk[j]).collect();
        residual = (0..k)
            .map(|j| (grad[j] / nk[j].max(1.0)).abs())
            .fold(0.0, f64::max);
        if residual < 1e-12 || m == 0 {
            break;
        }
        // Hessian H_ab = N_a delta_ab col_a - sum_n N_a W_na N_b W_nb on free coordinates.
        let mut h = vec![0.0; m * m];
        for (a, &fa) in free.iter().enumerate() {
            for (b, &fb) in free.iter().enumerate() {
                let cross: f64 = w.iter().map(|r| r[fa] * r[fb]).sum::<f64>() * nk[fa] * nk[fb];
                h[a * m + b] = if a == b { nk[fa] * col[fa] } else { 0.0 } - cross;
            }
        }
        let rhs: Vec<f64> = free.iter().map(|&fa| -grad[fa]).collect();
        let step = linalg::spd_solve_or_pinv(&h, m, &rhs);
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
    if !(residual < 1e-6) {
        return Err(VNextError::Numerical(format!(
            "mbar did not converge (residual {residual:.3e}); states may have no overlap"
        )));
    }
    {
        let w = weights(&g);
        for i in (0..k).filter(|&j| counts[j] == 0) {
            let s: f64 = w.iter().map(|r| r[i]).sum();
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
    let w = weights(&g);
    let mut wtw = vec![0.0; k * k];
    for r in &w {
        for a in 0..k {
            for b in 0..k {
                wtw[a * k + b] += r[a] * r[b];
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
    let lw: Vec<f64> = (0..n)
        .map(|s| {
            let terms: Vec<f64> = (0..k)
                .filter(|&j| counts[j] > 0)
                .map(|j| (counts[j] as f64).ln() - sol.log_z[j] + log_q[j][s])
                .collect();
            log_q[i][s] - logsumexp(&terms)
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
