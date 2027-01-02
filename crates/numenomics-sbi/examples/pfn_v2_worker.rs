//! Native NDJSON stdio worker for `numenomics.pfn_v2_worker.v1`.
//!
//! Exposes the pure-Rust `numenomics_sbi::pfn_v2` Track A (`FrozenPfnV2` + H5 `BaggedMartingalePosterior`)
//! and Track B (`RawPredictivePfn` = H4 Neural-LoFi Schur + BIC-gated H6a `BornRuleFtt`) engines with
//! LRU session caching so `apin.pfn_suite.v2` evaluates exact densities in a single IPC round-trip.

#![allow(clippy::similar_names, clippy::too_many_lines)]

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::time::Instant;

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::pfn_v2::{
    BaggedMartingalePosterior, FrozenPfnV2, PosteriorCapability, PredictiveLawV2, RawPredictivePfn,
    VisiblePosteriorContext, VisiblePredictiveRequest,
};
use serde::Deserialize;
use serde_json::{Value, json};

const SESSION_LRU_CAP: usize = 4;

fn float_to_json(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v.is_sign_positive() {
        json!("inf")
    } else {
        json!("-inf")
    }
}

fn vec2d_to_json(flat: &[f64], rows: usize, cols: usize) -> Value {
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row: Vec<Value> = flat[r * cols..(r + 1) * cols]
            .iter()
            .map(|&v| float_to_json(v))
            .collect();
        out.push(Value::Array(row));
    }
    Value::Array(out)
}

fn flatten_2d(rows: &[Vec<f64>]) -> Result<(Vec<f64>, usize, usize), String> {
    let n = rows.len();
    if n == 0 {
        return Err("empty 2D array".into());
    }
    let cols = rows[0].len();
    let mut flat = Vec::with_capacity(n * cols);
    for r in rows {
        if r.len() != cols {
            return Err(format!(
                "ragged 2D array: expected {cols} cols, got {}",
                r.len()
            ));
        }
        flat.extend_from_slice(r);
    }
    Ok((flat, n, cols))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ContextYInput {
    Vec1D(Vec<f64>),
    Mat2D(Vec<Vec<f64>>),
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Request {
    Ping,
    LoadWeights {
        family_id: String,
        weights_path: String,
    },
    InferPosterior {
        mode: String,
        family_id: String,
        context_x: Vec<Vec<f64>>,
        context_y: ContextYInput,
        theta_dim: usize,
        #[serde(default)]
        context_mask: Option<Vec<Vec<f64>>>,
        #[serde(default)]
        group_ids: Option<Vec<i64>>,
        n_draws: usize,
        seed: u64,
        #[serde(default)]
        loop_budget: Option<usize>,
        #[serde(default)]
        session_id: Option<String>,
    },
    LogProbPosterior {
        session_id: String,
        points: Vec<Vec<f64>>,
    },
    InferPredictive {
        mode: String,
        x_ctx: Vec<Vec<f64>>,
        y_ctx: Vec<f64>,
        x_query: Vec<Vec<f64>>,
        #[serde(default)]
        binary: bool,
        #[serde(default)]
        x_ctx_mask: Option<Vec<Vec<f64>>>,
        #[serde(default)]
        x_query_mask: Option<Vec<Vec<f64>>>,
        n_draws: usize,
        seed: u64,
        #[serde(default)]
        session_id: Option<String>,
    },
    LogProbPredictive {
        session_id: String,
        y_points: Vec<Vec<f64>>,
        #[serde(default)]
        marginal: bool,
    },
}

struct TrackASession {
    /// Immutable `Arc` to the exact `FrozenPfnV2` weights that produced this conditioned state.
    model: Arc<FrozenPfnV2>,
    mu_fiber: Vec<f64>,
    chol_fiber: Vec<f64>,
    log_det_l: f64,
    ctx_vec: Vec<f64>,
}

struct LruMap<V> {
    cap: usize,
    order: VecDeque<String>,
    entries: HashMap<String, V>,
}

impl<V> LruMap<V> {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            order: VecDeque::with_capacity(cap + 1),
            entries: HashMap::with_capacity(cap + 1),
        }
    }

    fn insert(&mut self, key: String, val: V) {
        if self.entries.contains_key(&key) {
            self.order.retain(|k| k != &key);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, val);
        while self.order.len() > self.cap {
            if let Some(old) = self.order.pop_front() {
                self.entries.remove(&old);
            }
        }
    }

    fn remove(&mut self, key: &str) {
        if self.entries.remove(key).is_some() {
            self.order.retain(|k| k != key);
        }
    }

    /// True LRU: promotes accessed key to most-recently-used position.
    fn get_mut_lru(&mut self, key: &str) -> Option<&V> {
        if self.entries.contains_key(key) {
            self.order.retain(|k| k != key);
            self.order.push_back(key.to_string());
        }
        self.entries.get(key)
    }
}

struct WorkerState {
    models: HashMap<String, Arc<FrozenPfnV2>>,
    track_a_sessions: LruMap<TrackASession>,
    track_b_sessions: LruMap<PredictiveLawV2>,
    raw_pfn: RawPredictivePfn,
    martingale: BaggedMartingalePosterior,
}

impl WorkerState {
    fn new() -> Self {
        Self {
            models: HashMap::new(),
            track_a_sessions: LruMap::new(SESSION_LRU_CAP),
            track_b_sessions: LruMap::new(SESSION_LRU_CAP),
            raw_pfn: RawPredictivePfn::default(),
            martingale: BaggedMartingalePosterior::default(),
        }
    }

    fn handle(&mut self, line: &str) -> Result<Value, String> {
        let req: Request = serde_json::from_str(line).map_err(|e| format!("invalid json: {e}"))?;
        match req {
            Request::Ping => Ok(json!({
                "ok": true,
                "protocol": "numenomics.pfn_v2_worker.v1",
                "capabilities": ["track_a_frozen", "track_a_martingale", "track_b_lofi_ftt"]
            })),
            Request::LoadWeights {
                family_id,
                weights_path,
            } => {
                let raw = fs::read_to_string(&weights_path)
                    .map_err(|e| format!("failed to read {weights_path}: {e}"))?;
                let mut model: FrozenPfnV2 = serde_json::from_str(&raw)
                    .map_err(|e| format!("invalid FrozenPfnV2 json: {e}"))?;
                model
                    .canonicalize_and_validate()
                    .map_err(|e| e.to_string())?;
                let theta_dim = model.theta_dim;
                let checksum = model.weight_checksum.clone();
                self.models.insert(family_id.clone(), Arc::new(model));
                Ok(json!({
                    "ok": true,
                    "family_id": family_id,
                    "sha256": checksum,
                    "theta_dim": theta_dim,
                    "capability": "normalized_posterior"
                }))
            }
            Request::InferPosterior {
                mode,
                family_id,
                context_x,
                context_y,
                theta_dim,
                context_mask,
                group_ids,
                n_draws,
                seed,
                loop_budget,
                session_id,
            } => {
                let t0 = Instant::now();
                let (x_flat, n, x_dim) = flatten_2d(&context_x)?;
                let (y_flat, y_dim) = match context_y {
                    ContextYInput::Vec1D(v) => {
                        if v.len() != n {
                            return Err("context_y length != context_x rows".into());
                        }
                        (v, 1usize)
                    }
                    ContextYInput::Mat2D(m2) => {
                        let (yf, yn, yd) = flatten_2d(&m2)?;
                        if yn != n {
                            return Err("context_y rows != context_x rows".into());
                        }
                        (yf, yd)
                    }
                };
                let mask_flat = match context_mask {
                    Some(cm) => {
                        let (mf, mn, md) = flatten_2d(&cm)?;
                        if mn != n || md != x_dim {
                            return Err("context_mask shape mismatch".into());
                        }
                        Some(mf)
                    }
                    None => None,
                };
                if let Some(gs) = &group_ids
                    && gs.len() != n
                {
                    return Err("group_ids length != context_x rows".into());
                }
                let ctx = VisiblePosteriorContext {
                    n_context: n,
                    x_dim,
                    y_dim,
                    theta_dim,
                    context_x: &x_flat,
                    context_y: &y_flat,
                    context_mask: mask_flat.as_deref(),
                    group_ids: group_ids.as_deref(),
                };
                let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);

                match mode.as_str() {
                    "frozen_flow" => {
                        let model =
                            self.models.get(&family_id).cloned().ok_or_else(|| {
                                format!("no weights loaded for family '{family_id}'")
                            })?;
                        let cond = model
                            .condition(&ctx, loop_budget)
                            .map_err(|e| e.to_string())?;
                        let est = cond.sample(n_draws, &mut rng).map_err(|e| e.to_string())?;
                        let base_tau = model.base_tau;
                        if let Some(sid) = session_id.clone() {
                            let mu_fiber = cond.mu_fiber;
                            let chol_fiber = cond.chol_fiber;
                            let log_det_l = cond.log_det_l;
                            let ctx_vec = cond.ctx_vec;
                            self.track_a_sessions.insert(
                                sid,
                                TrackASession {
                                    model: Arc::clone(&model),
                                    mu_fiber,
                                    chol_fiber,
                                    log_det_l,
                                    ctx_vec,
                                },
                            );
                        }
                        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let loop_res: Option<Vec<Value>> = if est.loop_residuals.is_empty() {
                            None
                        } else {
                            Some(
                                est.loop_residuals
                                    .iter()
                                    .map(|&v| float_to_json(v))
                                    .collect(),
                            )
                        };
                        Ok(json!({
                            "ok": true,
                            "capability": "normalized_posterior",
                            "draws": vec2d_to_json(&est.draws, est.n_draws, est.theta_dim),
                            "ood_score": est.ood_score.map(float_to_json),
                            "loop_residuals": loop_res,
                            "session_id": session_id,
                            "metadata": {
                                "wall_ms": wall_ms,
                                "base_tau": base_tau
                            }
                        }))
                    }
                    "martingale" => {
                        if let Some(sid) = session_id.as_deref() {
                            self.track_a_sessions.remove(sid);
                        }
                        let est = self
                            .martingale
                            .sample(&ctx, n_draws, &mut rng)
                            .map_err(|e| e.to_string())?;
                        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        Ok(json!({
                            "ok": true,
                            "capability": "posterior_sampler",
                            "draws": vec2d_to_json(&est.draws, est.n_draws, est.theta_dim),
                            "ood_score": est.ood_score.map(float_to_json),
                            "loop_residuals": Value::Null,
                            "session_id": session_id,
                            "metadata": {
                                "wall_ms": wall_ms
                            }
                        }))
                    }
                    other => Err(format!("unknown Track A mode '{other}'")),
                }
            }
            Request::LogProbPosterior { session_id, points } => {
                let sess = self
                    .track_a_sessions
                    .get_mut_lru(&session_id)
                    .ok_or_else(|| format!("unknown Track A session_id '{session_id}'"))?;
                let mut lqs = Vec::with_capacity(points.len());
                for pt in &points {
                    let lp = sess
                        .model
                        .log_prob_detached(
                            pt,
                            &sess.mu_fiber,
                            &sess.chol_fiber,
                            sess.log_det_l,
                            &sess.ctx_vec,
                        )
                        .map_err(|e| e.to_string())?;
                    lqs.push(float_to_json(lp));
                }
                Ok(json!({
                    "ok": true,
                    "log_q": lqs
                }))
            }
            Request::InferPredictive {
                mode,
                x_ctx,
                y_ctx,
                x_query,
                binary,
                x_ctx_mask,
                x_query_mask,
                n_draws,
                seed,
                session_id,
            } => {
                let t0 = Instant::now();
                let (xc_flat, n, p) = flatten_2d(&x_ctx)?;
                let (xq_flat, m, pq) = flatten_2d(&x_query)?;
                if pq != p || y_ctx.len() != n {
                    return Err("Track B input dimension mismatch".into());
                }
                let mc_flat = match x_ctx_mask {
                    Some(cm) => {
                        let (mf, mn, mp) = flatten_2d(&cm)?;
                        if mn != n || mp != p {
                            return Err("x_ctx_mask shape mismatch".into());
                        }
                        Some(mf)
                    }
                    None => None,
                };
                let mq_flat = match x_query_mask {
                    Some(qm) => {
                        let (mf, mm, mp) = flatten_2d(&qm)?;
                        if mm != m || mp != p {
                            return Err("x_query_mask shape mismatch".into());
                        }
                        Some(mf)
                    }
                    None => None,
                };
                let req_v = VisiblePredictiveRequest {
                    n_context: n,
                    m_queries: m,
                    p_dim: p,
                    x_ctx: &xc_flat,
                    y_ctx: &y_ctx,
                    x_query: &xq_flat,
                    binary,
                    x_ctx_mask: mc_flat.as_deref(),
                    x_query_mask: mq_flat.as_deref(),
                };
                let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
                if mode != "lofi_ftt" {
                    return Err(format!(
                        "unsupported Track B mode '{mode}' (expected 'lofi_ftt')"
                    ));
                }
                let (law, est) = self
                    .raw_pfn
                    .infer(&req_v, n_draws, &mut rng)
                    .map_err(|e| e.to_string())?;
                if let Some(sid) = session_id.clone() {
                    self.track_b_sessions.insert(sid, law);
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let cap_str = match est.capability {
                    PosteriorCapability::NormalizedPosterior => "normalized_posterior",
                    PosteriorCapability::PosteriorSampler => "posterior_sampler",
                };
                Ok(json!({
                    "ok": true,
                    "capability": cap_str,
                    "draws": vec2d_to_json(&est.draws, est.n_draws, est.m_queries),
                    "ood_score": est.ood_score.map(float_to_json),
                    "session_id": session_id,
                    "metadata": {
                        "wall_ms": wall_ms,
                        "branch": est.branch,
                        "nu_hat": est.nu_hat.map(float_to_json)
                    }
                }))
            }
            Request::LogProbPredictive {
                session_id,
                y_points,
                marginal,
            } => {
                let law = self
                    .track_b_sessions
                    .get_mut_lru(&session_id)
                    .ok_or_else(|| format!("unknown Track B session_id '{session_id}'"))?;
                if marginal {
                    let mut rows = Vec::with_capacity(y_points.len());
                    for y in &y_points {
                        let mlps = law.marginal_log_prob_all(y).map_err(|e| e.to_string())?;
                        rows.push(Value::Array(mlps.into_iter().map(float_to_json).collect()));
                    }
                    Ok(json!({
                        "ok": true,
                        "marginal_log_p": rows
                    }))
                } else {
                    let mut jlps = Vec::with_capacity(y_points.len());
                    for y in &y_points {
                        let jlp = law.joint_log_prob(y).map_err(|e| e.to_string())?;
                        jlps.push(float_to_json(jlp));
                    }
                    Ok(json!({
                        "ok": true,
                        "joint_log_p": jlps
                    }))
                }
            }
        }
    }
}

fn main() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut worker = WorkerState::new();

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let resp = match worker.handle(trimmed) {
            Ok(v) => v,
            Err(err) => json!({ "ok": false, "error": err }),
        };
        serde_json::to_writer(&mut out, &resp).map_err(io::Error::other)?;
        out.write_all(b"\n")?;
        out.flush()?;
    }
    Ok(())
}
