//! MegaKernel Surrogate-SMC (N3).
//!
//! Tempered SMC whose mutation never differentiates the exact target:
//!
//! 1. At each stage the log-likelihood ratio `a(theta) = ln pi - ln q0` of the reweighted
//!    cloud is regressed on a quadratic (weighted least squares), with the Hessian projected
//!    onto the negative semidefinite cone so the tempered surrogate
//!    `s_beta = q0 exp(beta a_hat)` is a proper Gaussian.
//! 2. `K` inner HMC steps target `s_beta` (surrogate gradients are free).
//! 3. A second-stage Metropolis test with `min(1, pi_beta(theta') s_beta(theta) / (pi_beta(theta) s_beta(theta')))`
//!    (Liu's surrogate-transition method; Christen & Fox 2005) restores exact
//!    `pi_beta`-invariance with **one exact value evaluation** per move.
//!
//! As in [`crate::tce::smc`], an adaptive pass picks the ladder and fits surrogates; the
//! frozen production pass replays ladder, surrogates and step sizes with fresh randomness,
//! so the evidence estimate is unbiased.

use numenomics_core::rng::PhaseDomain;

use crate::linalg;
use crate::num::{cess_fraction, normalize_log_weights};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target};
use crate::tce::hmc::{
    HMC_OPTIMAL_ACCEPT, Metric, Point, Potential, QUARTER_PERIOD, hmc_transition,
};
use crate::tce::proposal::Proposal;
use crate::tce::smc::{SmcSettings, StageRecord, next_beta};
use numenomics_core::special::log_sum_exp;

/// Quadratic surrogate `a_hat(x) = c + g^T x + x^T H x / 2` with `H <= 0`.
#[derive(Clone, Debug, PartialEq)]
pub struct QuadSurrogate {
    /// Constant.
    pub c: f64,
    /// Linear term.
    pub g: Vec<f64>,
    /// Symmetric NSD Hessian (row-major).
    pub h: Vec<f64>,
}

impl QuadSurrogate {
    fn eval(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let d = x.len();
        let hx = linalg::matvec(&self.h, d, d, x);
        for i in 0..d {
            grad[i] = self.g[i] + hx[i];
        }
        self.c
            + self.g.iter().zip(x).map(|(a, b)| a * b).sum::<f64>()
            + 0.5 * x.iter().zip(&hx).map(|(a, b)| a * b).sum::<f64>()
    }

    /// Weighted least-squares fit of `aux` on quadratic features.
    pub fn fit(xs: &[&[f64]], aux: &[f64], w: &[f64]) -> Option<Self> {
        let d = xs.first()?.len();
        let pairs: Vec<(usize, usize)> = (0..d).flat_map(|a| (a..d).map(move |b| (a, b))).collect();
        let np = 1 + d + pairs.len();
        let mut xtx = vec![0.0; np * np];
        let mut xty = vec![0.0; np];
        let mut n_eff = 0usize;
        for ((x, &y), &wi) in xs.iter().zip(aux).zip(w) {
            if !(y.is_finite() && wi > 0.0) {
                continue;
            }
            n_eff += 1;
            let mut f = Vec::with_capacity(np);
            f.push(1.0);
            f.extend_from_slice(x);
            for &(a, b) in &pairs {
                f.push(if a == b {
                    0.5 * x[a] * x[a]
                } else {
                    x[a] * x[b]
                });
            }
            for u in 0..np {
                xty[u] += wi * f[u] * y;
                for v in 0..np {
                    xtx[u * np + v] += wi * f[u] * f[v];
                }
            }
        }
        if n_eff <= np {
            return None;
        }
        let sol = linalg::spd_solve_or_pinv(&xtx, np, &xty);
        if sol.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut h = vec![0.0; d * d];
        for (c, &(a, b)) in pairs.iter().enumerate() {
            h[a * d + b] = sol[1 + d + c];
            h[b * d + a] = sol[1 + d + c];
        }
        let (vals, vecs) = linalg::sym_eig(&h, d);
        let h = linalg::eig_rebuild(&vals, &vecs, d, |l| l.min(0.0));
        Some(Self {
            c: sol[0],
            g: sol[1..=d].to_vec(),
            h,
        })
    }
}

/// Frozen per-stage parameters of the surrogate pass.
#[derive(Clone, Debug, PartialEq)]
pub struct SurrogateStage {
    /// Inverse temperature.
    pub beta: f64,
    /// Surrogate (`None`: flat `a_hat = 0`, i.e. an independent `q0`-HMC proposal).
    pub surrogate: Option<QuadSurrogate>,
    /// Inner HMC step size.
    pub eps: f64,
    /// Metric.
    pub metric: Metric,
}

struct SurPot<'a> {
    q0: &'a dyn Proposal,
    s: Option<&'a QuadSurrogate>,
    beta: f64,
}

impl Potential for SurPot<'_> {
    fn dim(&self) -> usize {
        self.q0.dim()
    }
    fn eval(&self, x: &[f64], grad: &mut [f64]) -> (f64, f64) {
        let lq = self.q0.log_prob_grad(x, grad);
        if let Some(s) = self.s {
            let mut gs = vec![0.0; x.len()];
            let a = s.eval(x, &mut gs);
            for (g, v) in grad.iter_mut().zip(&gs) {
                *g += self.beta * v;
            }
            (lq + self.beta * a, 0.0)
        } else {
            (lq, 0.0)
        }
    }
}

/// Particle with exact `ln q0` and `aux = ln pi - ln q0`.
#[derive(Clone, Debug, PartialEq)]
pub struct SurParticle {
    /// Position.
    pub x: Vec<f64>,
    /// `ln q0(x)`.
    pub lq: f64,
    /// `ln pi(x) - ln q0(x)`.
    pub aux: f64,
}

/// Surrogate-SMC pass output.
#[derive(Clone, Debug)]
pub struct SurrogateRun {
    /// `ln Z` estimate.
    pub log_z: f64,
    /// Stage diagnostics (`accept_rate` = second-stage acceptance).
    pub stages: Vec<StageRecord>,
    /// Final particles.
    pub particles: Vec<SurParticle>,
    /// Exact target evaluations (values + gradients) used.
    pub exact_evals: u64,
    /// Reached `beta = 1`.
    pub completed: bool,
}

/// One pass of Surrogate-SMC with `inner_steps` surrogate HMC steps per exact evaluation.
#[allow(clippy::too_many_lines)]
pub fn surrogate_smc_pass(
    target: &dyn Target,
    q0: &dyn Proposal,
    settings: &SmcSettings,
    inner_steps: usize,
    frozen: Option<&[SurrogateStage]>,
    island: u64,
) -> (Vec<SurrogateStage>, SurrogateRun) {
    let counter = EvalCounter::new();
    let tgt = Counted::new(target, &counter);
    let phase = if frozen.is_some() {
        PhaseDomain::Production
    } else {
        PhaseDomain::Pilot
    };
    let n = settings.n_particles();
    let d = q0.dim();
    let mut cloud: Vec<SurParticle> = par_map(n, |i| {
        let mut rng = sampling::stream(
            settings.seed,
            phase,
            (island << 24) + i as u64,
            StreamTag::Proposal,
            0,
        );
        let x = q0.sample(&mut rng);
        let lq = q0.log_prob(&x);
        let lp = tgt.log_density(&x);
        SurParticle {
            x,
            lq,
            aux: lp - lq,
        }
    });
    let mut beta = 0.0;
    let mut log_z = 0.0;
    let mut stages = Vec::new();
    let mut params = Vec::new();
    let mut eps = 1.0 / (d.max(1) as f64).powf(0.25);
    let mut t = 0usize;
    let completed;
    loop {
        if let Some(fp) = frozen {
            if t >= fp.len() {
                completed = beta >= 1.0;
                break;
            }
        } else if beta >= 1.0 {
            completed = true;
            break;
        }
        if counter.total() as usize >= settings.max_evals {
            completed = false;
            break;
        }
        let w_prev = vec![1.0 / n as f64; n];
        let aux: Vec<f64> = cloud.iter().map(|p| p.aux).collect();
        let new_beta = frozen.map_or_else(
            || next_beta(&aux, &w_prev, beta, settings.cess_fraction),
            |fp| fp[t].beta,
        );
        let dl: Vec<f64> = aux
            .iter()
            .map(|a| {
                if a.is_finite() {
                    (new_beta - beta) * a
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let cess = cess_fraction(&w_prev, &dl);
        let log_inc = log_sum_exp(&dl) - (n as f64).ln();
        log_z += log_inc;
        let w = normalize_log_weights(&dl);
        let mut rrng = sampling::stream(
            settings.seed ^ (u64::from(phase.as_u32()) << 40),
            PhaseDomain::Resampling,
            island,
            StreamTag::Resample,
            t as u64,
        );
        let idx = sampling::systematic_resample(&mut rrng, &w, settings.lanes);
        let mut uniq = idx.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let sp = if let Some(fp) = frozen {
            fp[t].clone()
        } else {
            let xs: Vec<&[f64]> = cloud.iter().map(|p| p.x.as_slice()).collect();
            SurrogateStage {
                beta: new_beta,
                surrogate: QuadSurrogate::fit(&xs, &aux, &w),
                eps,
                metric: Metric::from_samples(&xs, Some(&w)),
            }
        };
        let pot = SurPot {
            q0,
            s: sp.surrogate.as_ref(),
            beta: new_beta,
        };
        let s_log = |x: &[f64]| {
            let mut g = vec![0.0; x.len()];
            pot.eval(x, &mut g).0
        };
        let p_steps = settings.steps_per_lane;
        let lanes: Vec<(Vec<SurParticle>, f64, f64)> = par_map(settings.lanes, |m| {
            let mut rng = sampling::stream(
                settings.seed,
                phase,
                (island << 24) + m as u64,
                StreamTag::Kernel,
                t as u64 + 1,
            );
            let mut cur = cloud[idx[m]].clone();
            let mut chain = vec![cur.clone()];
            let (mut acc2, mut acc1) = (0.0, 0.0);
            for _ in 1..p_steps {
                // Inner surrogate chain from cur.
                let Some(mut sp_pt) = Point::new(&pot, cur.x.clone()) else {
                    chain.push(cur.clone());
                    continue;
                };
                let s0 = sp_pt.lp;
                for _ in 0..inner_steps.max(1) {
                    // Random (not low-discrepancy) jitter: the inner kernel is then a mixture
                    // of reversible kernels, hence reversible, as the second stage requires.
                    let u = rng.uniform_f64();
                    let l = ((2.0 * u * QUARTER_PERIOD) / sp.eps)
                        .ceil()
                        .clamp(1.0, 1024.0) as usize;
                    let o = hmc_transition(&pot, &sp_pt, sp.eps, l, &sp.metric, &mut rng);
                    acc1 += o.accept_prob / inner_steps.max(1) as f64;
                    sp_pt = o.next;
                }
                let s1 = s_log(&sp_pt.x);
                let lq1 = q0.log_prob(&sp_pt.x);
                let lp1 = tgt.log_density(&sp_pt.x);
                let aux1 = lp1 - lq1;
                let lpi0 = cur.lq + new_beta * cur.aux;
                let lpi1 = lq1 + new_beta * aux1;
                let log_r = (lpi1 - lpi0) - (s1 - s0);
                let u = rng.uniform_f64();
                if lp1.is_finite() && u.ln() < log_r {
                    cur = SurParticle {
                        x: sp_pt.x,
                        lq: lq1,
                        aux: aux1,
                    };
                    acc2 += 1.0;
                }
                chain.push(cur.clone());
            }
            (chain, acc2, acc1)
        });
        let moves = (settings.lanes * p_steps.saturating_sub(1)).max(1) as f64;
        let acc2: f64 = lanes.iter().map(|l| l.1).sum::<f64>() / moves;
        let acc1: f64 = lanes.iter().map(|l| l.2).sum::<f64>() / moves;
        cloud = lanes.into_iter().flat_map(|l| l.0).collect();
        if frozen.is_none() {
            eps = (sp.eps * (acc1 - HMC_OPTIMAL_ACCEPT).exp()).max(f64::MIN_POSITIVE);
        }
        stages.push(StageRecord {
            beta: new_beta,
            log_increment: log_inc,
            cess_fraction: cess,
            accept_rate: acc2,
            collapsed: uniq.len() == 1 && settings.lanes > 1,
            unique_ancestors: uniq.len(),
        });
        params.push(sp);
        beta = new_beta;
        t += 1;
    }
    (
        params,
        SurrogateRun {
            log_z,
            stages,
            particles: cloud,
            exact_evals: counter.total(),
            completed,
        },
    )
}

/// Adaptive pass followed by `islands` frozen production passes; returns
/// `(mean-Z log evidence, per-island runs)`.
pub fn surrogate_smc(
    target: &dyn Target,
    q0: &dyn Proposal,
    settings: &SmcSettings,
    inner_steps: usize,
    islands: usize,
) -> (f64, Vec<SurrogateRun>) {
    let (frozen, _) = surrogate_smc_pass(target, q0, settings, inner_steps, None, 0);
    let runs: Vec<SurrogateRun> = (0..islands.max(1))
        .map(|i| {
            surrogate_smc_pass(
                target,
                q0,
                settings,
                inner_steps,
                Some(&frozen),
                i as u64 + 1,
            )
            .1
        })
        .collect();
    let lz: Vec<f64> = runs.iter().map(|r| r.log_z).collect();
    (log_sum_exp(&lz) - (lz.len() as f64).ln(), runs)
}
