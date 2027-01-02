//! H6b Heavy-Tail Measure-Operator Set Encoder + GOAT OT-Prior Sink + O(N) Huber Gram + Edgeworth `1/sqrt(N)`.

use super::linalg::{LayerNormWeights, LinearWeights, Result, invalid, silu, softplus};
use crate::SbiError;
use serde::{Deserialize, Serialize};

/// Serializable weights for the H6b permutation-invariant O(N) set context encoder.
/// Matches Python `HeavyTailMeasureOpEncoder` layer-for-layer for exact `< 1e-5` parity.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HeavyTailMeasureOpEncoder {
    pub obs_dim: usize,
    pub d_model: usize,
    pub d_ctx: usize,
    pub n_heads: usize,
    pub n_seeds: usize,
    pub gram_heads: usize,
    pub gram_dim: usize,
    pub use_quad: bool,
    pub in_proj_0: LinearWeights,
    pub in_proj_1: LinearWeights,
    pub in_proj_2: LinearWeights,
    /// Flat seed table of shape `(n_seeds, d_model)`.
    pub seeds: Vec<f64>,
    pub q_proj: LinearWeights,
    pub k_proj: LinearWeights,
    pub v_proj: LinearWeights,
    pub out_attn: LinearWeights,
    /// Per-head raw tail exponent of length `n_heads`.
    pub raw_nu: Vec<f64>,
    /// Flat sink log-mass of shape `(n_heads, n_seeds)`.
    pub sink_log_mass: Vec<f64>,
    /// Flat sink value of shape `(n_heads, head_dim)`.
    pub sink_value: Vec<f64>,
    pub raw_huber_c: f64,
    pub gram_k: LinearWeights,
    pub gram_v: LinearWeights,
    pub out_proj_0: LinearWeights,
    pub out_proj_1: LinearWeights,
    pub out_ln: LayerNormWeights,
}

impl HeavyTailMeasureOpEncoder {
    pub fn validate(&self) -> Result<()> {
        if self.obs_dim == 0
            || self.d_model == 0
            || self.d_ctx == 0
            || self.n_heads == 0
            || self.n_seeds == 0
            || self.gram_heads == 0
            || self.gram_dim == 0
        {
            return Err(invalid("measure-op encoder dimensions must be positive"));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(invalid("d_model must be divisible by n_heads"));
        }
        let hd = self.d_model / self.n_heads;
        let seeds_len = self
            .n_seeds
            .checked_mul(self.d_model)
            .ok_or_else(|| invalid("measure-op n_seeds * d_model overflow"))?;
        let sink_mass_len = self
            .n_heads
            .checked_mul(self.n_seeds)
            .ok_or_else(|| invalid("measure-op n_heads * n_seeds overflow"))?;
        let sink_val_len = self
            .n_heads
            .checked_mul(hd)
            .ok_or_else(|| invalid("measure-op n_heads * hd overflow"))?;
        if self.seeds.len() != seeds_len
            || self.raw_nu.len() != self.n_heads
            || self.sink_log_mass.len() != sink_mass_len
            || self.sink_value.len() != sink_val_len
            || !self.raw_huber_c.is_finite()
            || !self.seeds.iter().all(|v| v.is_finite())
            || !self.raw_nu.iter().all(|v| v.is_finite())
            || !self.sink_log_mass.iter().all(|v| v.is_finite())
            || !self.sink_value.iter().all(|v| v.is_finite())
        {
            return Err(invalid(
                "measure-op attention parameter shape or finiteness mismatch",
            ));
        }
        for lin in [
            &self.in_proj_0,
            &self.in_proj_1,
            &self.in_proj_2,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.out_attn,
            &self.gram_k,
            &self.gram_v,
            &self.out_proj_0,
            &self.out_proj_1,
        ] {
            lin.validate()?;
        }
        self.out_ln.validate()?;
        let quad_dim = if self.use_quad {
            self.obs_dim
                .checked_add(1)
                .and_then(|v| self.obs_dim.checked_mul(v))
                .map(|v| v / 2)
                .ok_or_else(|| invalid("measure-op quad_dim overflow"))?
        } else {
            0
        };
        let gram_out = self
            .gram_heads
            .checked_mul(self.gram_dim)
            .ok_or_else(|| invalid("measure-op gram_heads * gram_dim overflow"))?;
        let gram_sq = gram_out
            .checked_mul(self.gram_dim)
            .ok_or_else(|| invalid("measure-op gram_heads * gram_dim^2 overflow"))?;
        let two_d_model = self
            .d_model
            .checked_mul(2)
            .ok_or_else(|| invalid("measure-op 2 * d_model overflow"))?;
        let in_fused = seeds_len
            .checked_add(two_d_model)
            .and_then(|v| v.checked_add(self.obs_dim))
            .and_then(|v| v.checked_add(gram_sq))
            .and_then(|v| v.checked_add(quad_dim))
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| invalid("measure-op in_fused overflow"))?;
        if self.in_proj_0.in_dim != self.obs_dim
            || self.in_proj_0.out_dim != self.d_model
            || self.in_proj_1.in_dim != self.d_model
            || self.in_proj_1.out_dim != self.d_model
            || self.in_proj_2.in_dim != self.d_model
            || self.in_proj_2.out_dim != self.d_model
            || self.q_proj.in_dim != self.d_model
            || self.q_proj.out_dim != self.d_model
            || self.k_proj.in_dim != self.d_model
            || self.k_proj.out_dim != self.d_model
            || self.v_proj.in_dim != self.d_model
            || self.v_proj.out_dim != self.d_model
            || self.out_attn.in_dim != self.d_model
            || self.out_attn.out_dim != self.d_model
            || self.gram_k.in_dim != self.d_model
            || self.gram_k.out_dim != gram_out
            || self.gram_v.in_dim != self.d_model
            || self.gram_v.out_dim != gram_out
            || self.out_proj_0.in_dim != in_fused
            || self.out_proj_0.out_dim != self.out_proj_1.in_dim
            || self.out_proj_1.out_dim != self.d_ctx
            || self.out_ln.weight.len() != self.d_ctx
        {
            return Err(invalid("measure-op encoder layer dimension chain mismatch"));
        }
        Ok(())
    }

    /// Encode `n` rows (`rows_flat` of shape `(n, obs_dim)`), optional `valid_mask` of length `n`.
    /// Strictly `O(n * d_model)` and exact row-permutation invariant.
    pub fn encode(
        &self,
        rows_flat: &[f64],
        n: usize,
        valid_mask: Option<&[bool]>,
    ) -> Result<Vec<f64>> {
        if rows_flat.len() != n * self.obs_dim {
            return Err(SbiError::DimensionMismatch {
                expected: n * self.obs_dim,
                actual: rows_flat.len(),
            });
        }
        if let Some(vm) = valid_mask
            && vm.len() != n
        {
            return Err(SbiError::DimensionMismatch {
                expected: n,
                actual: vm.len(),
            });
        }
        let d_m = self.d_model;
        let hd = d_m / self.n_heads;
        let c_hub = softplus(self.raw_huber_c) + 1.0;

        // 1. Per-row embedding H + Huber weights + first/second moments + quad stats
        let mut h_all = vec![0.0; n * d_m];
        let mut w_hub = vec![0.0; n];
        let mut valid_f = vec![0.0; n];
        let mut n_eff = 0.0_f64;
        let mut w_sum = 0.0_f64;

        let mut buf0 = vec![0.0; d_m];
        let mut buf1 = vec![0.0; d_m];
        let mut mean_h = vec![0.0; d_m];
        let mut mean_x = vec![0.0; self.obs_dim];

        for i in 0..n {
            let is_valid = valid_mask.is_none_or(|m| m[i]);
            let mf = if is_valid { 1.0 } else { 0.0 };
            valid_f[i] = mf;
            n_eff += mf;

            let x = &rows_flat[i * self.obs_dim..(i + 1) * self.obs_dim];
            let x_norm =
                (x.iter().map(|&v| v * v).sum::<f64>() / (self.obs_dim as f64) + 1e-6).sqrt();
            let wh = 1.0 / (1.0 + (x_norm / c_hub).powi(2)).sqrt();
            w_hub[i] = wh;
            let we = mf * wh;
            w_sum += we;

            self.in_proj_0.forward(x, &mut buf0);
            for v in &mut buf0 {
                *v = silu(*v);
            }
            self.in_proj_1.forward(&buf0, &mut buf1);
            for v in &mut buf1 {
                *v = silu(*v);
            }
            let h_slot = &mut h_all[i * d_m..(i + 1) * d_m];
            self.in_proj_2.forward(&buf1, h_slot);

            if is_valid {
                for j in 0..d_m {
                    mean_h[j] += we * h_slot[j];
                }
                for j in 0..self.obs_dim {
                    mean_x[j] += we * x[j];
                }
            }
        }
        let n_eff_c = n_eff.max(1.0);
        let w_sum_c = w_sum.max(1e-4);
        for v in &mut mean_h {
            *v /= w_sum_c;
        }
        for v in &mut mean_x {
            *v /= w_sum_c;
        }

        let mut var_h = vec![0.0; d_m];
        let quad_dim = if self.use_quad {
            (self.obs_dim * (self.obs_dim + 1)) / 2
        } else {
            0
        };
        let mut quad_stats = vec![0.0; quad_dim];

        for i in 0..n {
            if valid_f[i] < 0.5 {
                continue;
            }
            let we = valid_f[i] * w_hub[i];
            let h_row = &h_all[i * d_m..(i + 1) * d_m];
            for j in 0..d_m {
                let diff = h_row[j] - mean_h[j];
                var_h[j] += we * diff * diff;
            }
            if self.use_quad {
                let x = &rows_flat[i * self.obs_dim..(i + 1) * self.obs_dim];
                let mut idx = 0;
                for a in 0..self.obs_dim {
                    let xa = we * x[a];
                    for &xb in &x[a..self.obs_dim] {
                        quad_stats[idx] += xa * xb;
                        idx += 1;
                    }
                }
            }
        }
        let std_h: Vec<f64> = var_h.iter().map(|&v| (v / w_sum_c + 1e-6).sqrt()).collect();
        for v in &mut quad_stats {
            *v /= w_sum_c;
        }

        // 2. Heavy-Tail Rational/Student-t Measure-Operator Attention + GOAT OT-Prior Sink
        let mut q_all = vec![0.0; self.n_seeds * d_m];
        for s in 0..self.n_seeds {
            self.q_proj.forward(
                &self.seeds[s * d_m..(s + 1) * d_m],
                &mut q_all[s * d_m..(s + 1) * d_m],
            );
        }
        let mut k_buf = vec![0.0; d_m];
        let mut v_buf = vec![0.0; d_m];
        // Accumulate unnormalized weighted values & denominators per (head, seed)
        let mut denom = vec![0.0; self.n_heads * self.n_seeds];
        let mut num_v = vec![0.0; self.n_heads * self.n_seeds * hd];

        let nus: Vec<f64> = self.raw_nu.iter().map(|&r| 1.5 + softplus(r)).collect();

        // Also fuse Huber O(N) bilinear Gram pooling in the same streaming pass!
        let g_total = self.gram_heads * self.gram_dim;
        let mut gk_buf = vec![0.0; g_total];
        let mut gv_buf = vec![0.0; g_total];
        let mut gram_pool = vec![0.0; self.gram_heads * self.gram_dim * self.gram_dim];

        for i in 0..n {
            if valid_f[i] < 0.5 {
                continue;
            }
            let h_row = &h_all[i * d_m..(i + 1) * d_m];
            self.k_proj.forward(h_row, &mut k_buf);
            self.v_proj.forward(h_row, &mut v_buf);

            for head in 0..self.n_heads {
                let nu = nus[head];
                let exp_pow = -0.5 * (nu + 1.0);
                let k_h = &k_buf[head * hd..(head + 1) * hd];
                let v_h = &v_buf[head * hd..(head + 1) * hd];
                for s in 0..self.n_seeds {
                    let q_hs = &q_all[s * d_m + head * hd..s * d_m + (head + 1) * hd];
                    let mut dist2 = 0.0;
                    for j in 0..hd {
                        let d = q_hs[j] - k_h[j];
                        dist2 += d * d;
                    }
                    dist2 = (dist2 / (hd as f64)).max(0.0);
                    let w_att = (1.0 + dist2 / nu).powf(exp_pow);
                    let hs_idx = head * self.n_seeds + s;
                    denom[hs_idx] += w_att;
                    let slot = &mut num_v[hs_idx * hd..(hs_idx + 1) * hd];
                    for j in 0..hd {
                        slot[j] += w_att * v_h[j];
                    }
                }
            }

            // Huber-weighted Gram pool
            let we = valid_f[i] * w_hub[i];
            self.gram_k.forward(h_row, &mut gk_buf);
            self.gram_v.forward(h_row, &mut gv_buf);
            let gd = self.gram_dim;
            for gh in 0..self.gram_heads {
                let gk_h = &gk_buf[gh * gd..(gh + 1) * gd];
                let gv_h = &gv_buf[gh * gd..(gh + 1) * gd];
                let base = gh * gd * gd;
                for a in 0..gd {
                    let gka = we * gk_h[a];
                    for b in 0..gd {
                        gram_pool[base + a * gd + b] += gka * gv_h[b];
                    }
                }
            }
        }
        for v in &mut gram_pool {
            *v /= w_sum_c;
        }

        // Add GOAT OT-Prior sink and project pooled seeds via out_attn
        let sqrt_n = n_eff_c.sqrt();
        let mut sink_frac_sum = 0.0;
        let mut pooled_seeds = vec![0.0; self.n_seeds * d_m];
        for head in 0..self.n_heads {
            let sv_h = &self.sink_value[head * hd..(head + 1) * hd];
            for s in 0..self.n_seeds {
                let hs_idx = head * self.n_seeds + s;
                let sink_w = self.sink_log_mass[hs_idx].exp() * sqrt_n * 0.25;
                let tot_d = denom[hs_idx] + sink_w + 1e-6;
                let attn_sink = sink_w / tot_d;
                sink_frac_sum += attn_sink;
                let src = &num_v[hs_idx * hd..(hs_idx + 1) * hd];
                let dst = &mut pooled_seeds[s * d_m + head * hd..s * d_m + (head + 1) * hd];
                for j in 0..hd {
                    dst[j] = src[j] / tot_d + attn_sink * sv_h[j];
                }
            }
        }
        let sink_frac = sink_frac_sum / ((self.n_heads * self.n_seeds) as f64);

        let mut pooled_vec = vec![0.0; self.n_seeds * d_m];
        for s in 0..self.n_seeds {
            self.out_attn.forward(
                &pooled_seeds[s * d_m..(s + 1) * d_m],
                &mut pooled_vec[s * d_m..(s + 1) * d_m],
            );
        }

        // Concatenate [pooled_vec, mean_h, std_h, mean_x, gram_pool, quad_stats?, inv_sqrt_n, sink_frac]
        let inv_sqrt_n = 1.0 / sqrt_n;
        let mut fused = Vec::with_capacity(
            pooled_vec.len() + 2 * d_m + self.obs_dim + gram_pool.len() + quad_dim + 2,
        );
        fused.extend_from_slice(&pooled_vec);
        fused.extend_from_slice(&mean_h);
        fused.extend_from_slice(&std_h);
        fused.extend_from_slice(&mean_x);
        fused.extend_from_slice(&gram_pool);
        if self.use_quad {
            fused.extend_from_slice(&quad_stats);
        }
        fused.push(inv_sqrt_n);
        fused.push(sink_frac);

        let mut h_out = self.out_proj_0.forward_vec(&fused);
        for v in &mut h_out {
            *v = silu(*v);
        }
        let mut c = self.out_proj_1.forward_vec(&h_out);
        self.out_ln.forward_in_place(&mut c);
        Ok(c)
    }
}
