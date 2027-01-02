//! Portable WGSL compute mega-kernels (SoA + Philox-4x32-10 + Dekker DF) and static checker.

use serde::{Deserialize, Serialize};

use crate::device::GpuError;

// ============================================================================
// 4. Validated Portable WGSL Mega-Kernels (SoA + Philox-4x32-10 + Dekker DF)
// ============================================================================

/// Single source of truth for the production WGSL Dekker double-float (`vec2<f32>`)
/// definitions shared verbatim between [`PERSISTENT_CHEES_HMC_SOA_WGSL`] and
/// [`DEKKER_DF_PROBE_WGSL`] (zero copy-paste drift).
macro_rules! wgsl_dekker_df_defs {
    () => {
        r"
// Dekker double-float (vec2<f32>: x = hi, y = lo) for exact MH energy verification.
fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - (s - a);
    return vec2<f32>(s, e);
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn df_two_prod(lhs: f32, rhs: f32) -> vec2<f32> {
    let p = lhs * rhs;
    var a = lhs;
    var b = rhs;
    var scale = 1.0f;
    if (max(abs(lhs), abs(rhs)) >= 8.3056465e34f || abs(p) > 1.7014117e38f) {
        scale = 8192.0f;
        if (abs(lhs) >= abs(rhs)) {
            a = a / scale;
        } else {
            b = b / scale;
        }
    }
    let c_a = 4097.0f * a;
    let a_hi = c_a - (c_a - a);
    let a_lo = a - a_hi;
    let c_b = 4097.0f * b;
    let b_hi = c_b - (c_b - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p / scale) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    return vec2<f32>(p, err * scale);
}

// Dekker double-float addition: internal `df_quick_two_sum(a, b)` requires `|a| >= |b|`;
// carries an `O(2^-48)` error bound under near-cancellation.
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = df_two_sum(a.x, b.x);
    let t = df_two_sum(a.y, b.y);
    let c = df_quick_two_sum(s.x, s.y + t.x);
    return df_quick_two_sum(c.x, c.y + t.y);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = df_two_prod(a.x, b.x);
    let err = p.y + (a.x * b.y + a.y * b.x);
    return df_quick_two_sum(p.x, err);
}

// Dekker double-float strict comparison `a < b` with `O(2^-48)` error bound (never collapses to f32).
// Exact comparison holds when `|a - b|` exceeds the `df_sub` rounding error, or on single-`f32` inputs.
fn df_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
    let d = df_sub(a, b);
    return (d.x < 0.0f) || (d.x == 0.0f && d.y < 0.0f);
}
"
    };
}

/// Shared WGSL Dekker double-float (`vec2<f32>`) helper definitions used verbatim by both
/// [`PERSISTENT_CHEES_HMC_SOA_WGSL`] and [`DEKKER_DF_PROBE_WGSL`].
pub const WGSL_DEKKER_DF_DEFS: &str = wgsl_dekker_df_defs!();

/// Minimal WGSL compute shader probing the exact production [`WGSL_DEKKER_DF_DEFS`]
/// (`df_quick_two_sum`, `df_two_sum`, `df_two_prod`, `df_add`, `df_sub`, `df_mul`, `df_lt`)
/// on runtime storage-buffer inputs so shader compilers (WGSL/SPIR-V/Metal/DXC) cannot
/// constant-fold operands (WGSL §15.7 / Jeannerod & Zimmermann ARITH 2025, hal-04875749).
pub const DEKKER_DF_PROBE_WGSL: &str = concat!(
    wgsl_dekker_df_defs!(),
    r"
struct DfProbeCase {
    op: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    a_hi: f32,
    a_lo: f32,
    b_hi: f32,
    b_lo: f32,
}

struct DfProbeOut {
    hi: f32,
    lo: f32,
}

@group(0) @binding(0) var<storage, read> cases: array<DfProbeCase>;
@group(0) @binding(1) var<storage, read_write> outputs: array<DfProbeOut>;

@compute @workgroup_size(64)
fn dekker_df_probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&cases)) {
        return;
    }
    let c = cases[idx];
    let a = vec2<f32>(c.a_hi, c.a_lo);
    let b = vec2<f32>(c.b_hi, c.b_lo);
    var res = vec2<f32>(0.0f, 0.0f);
    if (c.op == 0u) {
        res = df_two_sum(c.a_hi, c.b_hi);
    } else if (c.op == 1u) {
        res = df_two_prod(c.a_hi, c.b_hi);
    } else if (c.op == 2u) {
        res = df_add(a, b);
    } else if (c.op == 3u) {
        res = df_sub(a, b);
    } else if (c.op == 4u) {
        res = df_mul(a, b);
    } else if (c.op == 5u) {
        res = df_quick_two_sum(c.a_hi, c.b_hi);
    } else if (c.op == 6u) {
        let lt = df_lt(a, b);
        res = vec2<f32>(select(0.0f, 1.0f, lt), 0.0f);
    }
    outputs[idx] = DfProbeOut(res.x, res.y);
}
"
);

/// **WGSL Mega-Kernel 1:** Persistent multi-step branchless ChEES-HMC in coalesced SoA
/// layout (`[dim, stride]`), with counter-based `Philox-4x32-10` RNG, partial momentum
/// refreshment, `f32` inner leapfrog forces, target-kind dispatch (diagonal anisotropic
/// Gaussian & coupled-pair hybrid Rosenbrock), and exact Dekker double-float (`vec2<f32>`)
/// Hamiltonian energy difference + Metropolis–Hastings comparison (no `f32` accept/reject).
/// Zero per-step host readback, zero `var<workgroup>` arrays (Vulkan 1.3 `spirv-val` compatible).
pub const PERSISTENT_CHEES_HMC_SOA_WGSL: &str = concat!(
    r"
struct HmcParams {
    n_particles: u32,
    dim: u32,
    stride: u32,
    n_steps: u32,
    n_leapfrog: u32,
    key0: u32,
    key1: u32,
    step_offset_lo: u32,
    step_size: f32,
    rho: f32,
    sqrt_one_minus_rho2: f32,
    halton_jitter: u32,
    target_kind: u32,
    param_a: f32,
    param_b: f32,
    step_offset_hi: u32,
}

@group(0) @binding(0) var<uniform> params: HmcParams;
@group(0) @binding(1) var<storage, read_write> q_soa: array<f32>;
@group(0) @binding(2) var<storage, read_write> p_soa: array<f32>;
@group(0) @binding(3) var<storage, read> target_mean: array<f32>;
@group(0) @binding(4) var<storage, read> target_inv_var: array<f32>;
@group(0) @binding(5) var<storage, read> inv_mass: array<f32>;
@group(0) @binding(6) var<storage, read_write> accept_counts: array<u32>; // [0..n]: accepts, [n..2*n]: divergences
@group(0) @binding(7) var<storage, read_write> q_prop_soa: array<f32>;
@group(0) @binding(8) var<storage, read_write> p_prop_soa: array<f32>;

// Exact 32x32 -> 64-bit unsigned multiply returning (lo, hi) in pure WGSL.
fn mul_u32_wide(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var c = ctr_in;
    var k = key_in;
    for (var r: u32 = 0u; r < 10u; r = r + 1u) {
        let p0 = mul_u32_wide(0xD2511F53u, c.x);
        let p1 = mul_u32_wide(0xCD9E8D57u, c.z);
        c = vec4<u32>(p1.y ^ c.y ^ k.x, p1.x, p0.y ^ c.w ^ k.y, p0.x);
        if (r < 9u) {
            k = vec2<u32>(k.x + 0x9E3779B9u, k.y + 0xBB67AE85u);
        }
    }
    return c;
}

fn u32_to_open_uniform(w: u32) -> f32 {
    return f32(((w >> 9u) << 1u) | 1u) * 5.960464477539063e-8f;
}

fn halton_base2_u64(lo_in: u32, hi_in: u32) -> f32 {
    var lo = lo_in;
    var hi = hi_in;
    var f: f32 = 0.5f;
    var r: f32 = 0.0f;
    for (var bit: u32 = 0u; bit < 32u; bit = bit + 1u) {
        if ((lo & 1u) == 1u) {
            r = r + f;
        }
        lo = lo >> 1u;
        f = f * 0.5f;
        if (lo == 0u && hi == 0u) {
            return r;
        }
    }
    while (hi > 0u) {
        if ((hi & 1u) == 1u) {
            r = r + f;
        }
        hi = hi >> 1u;
        f = f * 0.5f;
    }
    return r;
}
",
    wgsl_dekker_df_defs!(),
    r"
fn load_q(use_prop: bool, idx: u32) -> f32 {
    if (use_prop) {
        return q_prop_soa[idx];
    }
    return q_soa[idx];
}

// Potential energy U(q) = -log p(q) (up to additive constant) in Dekker double-float.
fn eval_potential_df(pid: u32, use_prop: bool) -> vec2<f32> {
    var pot = vec2<f32>(0.0f, 0.0f);
    if (params.target_kind == 0u) {
        for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
            let qj = load_q(use_prop, j * params.stride + pid);
            let diff = df_sub(vec2<f32>(qj, 0.0f), vec2<f32>(target_mean[j], 0.0f));
            let term = df_mul(df_mul(diff, diff), vec2<f32>(0.5f * target_inv_var[j], 0.0f));
            pot = df_add(pot, term);
        }
    } else {
        var pair: u32 = 0u;
        while (pair + 1u < params.dim) {
            let x0 = load_q(use_prop, pair * params.stride + pid);
            let x1 = load_q(use_prop, (pair + 1u) * params.stride + pid);
            let r1 = df_sub(vec2<f32>(params.param_a, 0.0f), vec2<f32>(x0, 0.0f));
            let x0_sq = df_two_prod(x0, x0);
            let r2 = df_sub(vec2<f32>(x1, 0.0f), x0_sq);
            let t1 = df_mul(r1, r1);
            let t2 = df_mul(df_mul(r2, r2), vec2<f32>(params.param_b, 0.0f));
            pot = df_add(pot, df_add(t1, t2));
            pair = pair + 2u;
        }
    }
    return pot;
}

// Kick momentum `p_prop_soa` by `step_mult * grad log p(q_prop_soa)` in f32 forces.
fn kick_prop_momentum(pid: u32, step_mult: f32) {
    if (params.target_kind == 0u) {
        for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
            let idx = j * params.stride + pid;
            let g = -target_inv_var[j] * (q_prop_soa[idx] - target_mean[j]);
            p_prop_soa[idx] = p_prop_soa[idx] + step_mult * g;
        }
    } else {
        var pair: u32 = 0u;
        while (pair + 1u < params.dim) {
            let idx0 = pair * params.stride + pid;
            let idx1 = (pair + 1u) * params.stride + pid;
            let x0 = q_prop_soa[idx0];
            let x1 = q_prop_soa[idx1];
            let r1 = params.param_a - x0;
            let r2 = x1 - x0 * x0;
            let g0 = 2.0f * r1 + 4.0f * params.param_b * x0 * r2;
            let g1 = -2.0f * params.param_b * r2;
            p_prop_soa[idx0] = p_prop_soa[idx0] + step_mult * g0;
            p_prop_soa[idx1] = p_prop_soa[idx1] + step_mult * g1;
            pair = pair + 2u;
        }
    }
}

@compute @workgroup_size(64)
fn persistent_chees_hmc_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.n_particles) {
        return;
    }

    var accepted: u32 = 0u;
    var divergent: u32 = 0u;
    let eps = params.step_size;
    let half_eps = 0.5f * eps;
    let two_pi: f32 = 6.283185307179586f;

    for (var s: u32 = 0u; s < params.n_steps; s = s + 1u) {
        let step_lo = params.step_offset_lo + s;
        let step_carry = select(0u, 1u, step_lo < params.step_offset_lo);
        let step_hi = params.step_offset_hi + step_carry;
        var l_steps: u32 = params.n_leapfrog;
        if (params.halton_jitter != 0u && params.n_leapfrog > 1u) {
            let h_lo = step_lo + 1u;
            let h_carry = select(0u, 1u, h_lo < step_lo);
            let h_hi = step_hi + h_carry;
            let h = halton_base2_u64(h_lo, h_hi);
            l_steps = clamp(u32(ceil(h * f32(params.n_leapfrog))), 1u, params.n_leapfrog);
        }

        // 1. Partial momentum refreshment + copy current state into proposal SoA buffers
        //    + initial kinetic energy K0 in Dekker double-float.
        var lane: u32 = 0u;
        var kin0 = vec2<f32>(0.0f, 0.0f);
        var d: u32 = 0u;
        while (d < params.dim) {
            let rnd = philox4x32_10(vec4<u32>(lane, step_lo, step_hi, pid), vec2<u32>(params.key0, params.key1));
            lane = lane + 1u;
            let u1 = u32_to_open_uniform(rnd.x);
            let u2 = u32_to_open_uniform(rnd.y);
            let rad = sqrt(-2.0f * log(u1));
            let z0 = rad * cos(two_pi * u2);
            let z1 = rad * sin(two_pi * u2);

            let idx0 = d * params.stride + pid;
            let im0 = inv_mass[d];
            let p0 = params.rho * p_soa[idx0] + params.sqrt_one_minus_rho2 * z0 / sqrt(im0);
            p_soa[idx0] = p0;
            q_prop_soa[idx0] = q_soa[idx0];
            p_prop_soa[idx0] = p0;
            kin0 = df_add(kin0, df_mul(df_two_prod(p0, p0), vec2<f32>(0.5f * im0, 0.0f)));

            if (d + 1u < params.dim) {
                let d1 = d + 1u;
                let idx1 = d1 * params.stride + pid;
                let im1 = inv_mass[d1];
                let p1 = params.rho * p_soa[idx1] + params.sqrt_one_minus_rho2 * z1 / sqrt(im1);
                p_soa[idx1] = p1;
                q_prop_soa[idx1] = q_soa[idx1];
                p_prop_soa[idx1] = p1;
                kin0 = df_add(kin0, df_mul(df_two_prod(p1, p1), vec2<f32>(0.5f * im1, 0.0f)));
            }
            d = d + 2u;
        }
        let h0 = df_add(eval_potential_df(pid, false), kin0);

        // 2. Branchless symplectic velocity-Verlet leapfrog in f32 forces on proposal buffers.
        kick_prop_momentum(pid, half_eps);
        for (var lf: u32 = 0u; lf < l_steps; lf = lf + 1u) {
            for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
                let idx = j * params.stride + pid;
                q_prop_soa[idx] = q_prop_soa[idx] + eps * inv_mass[j] * p_prop_soa[idx];
            }
            let mult = select(eps, half_eps, lf + 1u == l_steps);
            kick_prop_momentum(pid, mult);
        }

        // Compute proposed Hamiltonian H1 in Dekker double-float.
        var kin1 = vec2<f32>(0.0f, 0.0f);
        for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
            let idx = j * params.stride + pid;
            let pj = p_prop_soa[idx];
            kin1 = df_add(kin1, df_mul(df_two_prod(pj, pj), vec2<f32>(0.5f * inv_mass[j], 0.0f)));
        }
        let h1 = df_add(eval_potential_df(pid, true), kin1);

        // 3. Exact Dekker double-float Metropolis-Hastings accept/reject + symmetric divergence guard
        //    (`|delta_h| > 1000.0` for detailed balance; matches CPU `CHEES_DIVERGENCE_ENERGY_THRESHOLD = 1000.0`).
        let dh_df = df_sub(h0, h1);
        let h1_finite = (h1.x == h1.x) && (h1.y == h1.y) && (abs(h1.x) < 3.4e38f);
        let dh_finite = (dh_df.x == dh_df.x) && (dh_df.y == dh_df.y) && (abs(dh_df.x) < 3.4e38f);
        let delta_h = -(dh_df.x + dh_df.y);
        let is_div = !h1_finite || !dh_finite || !(abs(delta_h) <= 1000.0f);
        if (is_div) {
            divergent = divergent + 1u;
        }
        let mh_rnd = philox4x32_10(vec4<u32>(0xFFFFFFFFu, step_lo, step_hi, pid), vec2<u32>(params.key0, params.key1));
        let u_mh = u32_to_open_uniform(mh_rnd.x);
        let log_u_df = vec2<f32>(log(u_mh), 0.0f);
        let do_accept = !is_div && df_lt(log_u_df, dh_df);
        if (do_accept) {
            accepted = accepted + 1u;
            for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
                let idx = j * params.stride + pid;
                q_soa[idx] = q_prop_soa[idx];
                p_soa[idx] = p_prop_soa[idx];
            }
        } else {
            // Flip momentum on reject for exact detailed balance under partial refreshment.
            for (var j: u32 = 0u; j < params.dim; j = j + 1u) {
                let idx = j * params.stride + pid;
                p_soa[idx] = -p_soa[idx];
            }
        }
    }

    accept_counts[pid] = accepted;
    accept_counts[params.n_particles + pid] = divergent;
}
"
);

/// **WGSL Mega-Kernel 2:** GPU-resident Waste-Free Tempered SMC step in coalesced SoA layout
/// (batched incremental log-weight computation + systematic resampling gather).
pub const WASTE_FREE_TEMPERED_SMC_SOA_WGSL: &str = r"
struct SmcParams {
    n_particles: u32,
    n_ancestors: u32,
    dim: u32,
    stride: u32,
    delta_beta: f32,
    u0: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> params: SmcParams;
@group(0) @binding(1) var<storage, read> log_target: array<f32>;
@group(0) @binding(2) var<storage, read> log_prior: array<f32>;
@group(0) @binding(3) var<storage, read_write> log_weights: array<f32>;
@group(0) @binding(4) var<storage, read> cdf: array<f32>;
@group(0) @binding(5) var<storage, read_write> ancestor_indices: array<u32>;
@group(0) @binding(6) var<storage, read> q_in_soa: array<f32>;
@group(0) @binding(7) var<storage, read_write> q_out_soa: array<f32>;

@compute @workgroup_size(64)
fn smc_log_weights_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    if (pid >= params.n_particles) {
        return;
    }
    log_weights[pid] = params.delta_beta * (log_target[pid] - log_prior[pid]);
}

@compute @workgroup_size(64)
fn smc_systematic_resample_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let aid = gid.x;
    if (aid >= params.n_ancestors) {
        return;
    }
    // Find `last_positive_idx`: the first index where `cdf[idx] >= total_mass` (i.e. the
    // last particle with strictly positive CDF increment) in O(log N), then bound both
    // the search and fallback by `last_positive_idx` so CDF undershoot (< 1.0) or trailing
    // zero-weight/-inf slots can never be selected (#333).
    let total_mass = cdf[params.n_particles - 1u];
    var lp_lo: u32 = 0u;
    var lp_hi: u32 = params.n_particles - 1u;
    while (lp_lo < lp_hi) {
        let mid = lp_lo + ((lp_hi - lp_lo) >> 1u);
        if (cdf[mid] < total_mass) {
            lp_lo = mid + 1u;
        } else {
            lp_hi = mid;
        }
    }
    let last_positive_idx = lp_lo;

    // Require strict `u < cdf[idx]` (advance while `cdf[mid] <= u`) bounded by
    // `last_positive_idx` so `u == 0.0` skips leading zero-weight slots and CDF undershoot
    // falls back to `last_positive_idx`.
    let u = ((params.u0 + f32(aid)) / f32(params.n_ancestors)) * total_mass;
    var lo: u32 = 0u;
    var hi: u32 = last_positive_idx;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        if (cdf[mid] <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    ancestor_indices[aid] = lo;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        q_out_soa[d * params.stride + aid] = q_in_soa[d * params.stride + lo];
    }
}
";

/// **WGSL Mega-Kernel 3:** Batched Plate Block Conditional SIR evaluating `N * K` independent
/// low-`d` block proposals in one coalesced flat SoA launch `[block_dim, stride]` with
/// per-block log-evidence, categorical resampling, and Rao-Blackwellized mean accumulation.
pub const BATCHED_BLOCK_CSIR_SOA_WGSL: &str = r"
struct BlockCsirParams {
    n_blocks: u32,
    n_candidates: u32,
    block_dim: u32,
    stride: u32,
    is_conditional: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: BlockCsirParams;
@group(0) @binding(1) var<storage, read> proposals_soa: array<f32>;
@group(0) @binding(2) var<storage, read> log_weights: array<f32>;
@group(0) @binding(3) var<storage, read> uniform_draws: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_log_z: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_selected_idx: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_rb_mean_soa: array<f32>;

@compute @workgroup_size(64)
fn batched_block_csir_soa(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bid = gid.x;
    if (bid >= params.n_blocks) {
        return;
    }
    let k_count = params.n_candidates;
    let base = bid * k_count;

    // 1. Numerically stable max log-weight and partition sum across all K candidates
    //    for exact CSIR categorical resampling and Rao-Blackwellized moments.
    let neg_max_f32: f32 = -3.4028234e38f;
    let pos_max_f32: f32 = 3.4028234e38f;
    var max_lw = log_weights[base];
    var has_bad_lw: bool = !(max_lw == max_lw) || (max_lw > pos_max_f32);
    for (var k: u32 = 1u; k < k_count; k = k + 1u) {
        let lw = log_weights[base + k];
        if (!(lw == lw) || (lw > pos_max_f32)) {
            has_bad_lw = true;
        }
        max_lw = max(max_lw, lw);
    }
    var sum_w: f32 = 0.0f;
    if (!has_bad_lw && max_lw >= neg_max_f32) {
        for (var k: u32 = 0u; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                sum_w = sum_w + exp(lw - max_lw);
            }
        }
    }
    let block_extinct: bool = has_bad_lw || !(sum_w > 0.0f) || !(sum_w == sum_w) || (sum_w > pos_max_f32);

    // 2. Unbiased block evidence log Z_hat_i: in conditional mode (incumbent at slot 0),
    //    average strictly over the K - 1 fresh candidates (slots 1..K); in unconditional
    //    mode, average over all K fresh candidates (slots 0..K).
    //    When all fresh candidates have -inf log-weight, return -inf directly without NaN.
    let ev_start: u32 = select(0u, 1u, params.is_conditional != 0u);
    let ev_count: u32 = k_count - ev_start;
    var max_ev = log_weights[base + ev_start];
    for (var k: u32 = ev_start + 1u; k < k_count; k = k + 1u) {
        max_ev = max(max_ev, log_weights[base + k]);
    }
    if (max_ev < neg_max_f32) {
        out_log_z[bid] = max_ev;
    } else {
        var sum_ev: f32 = 0.0f;
        for (var k: u32 = ev_start; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                sum_ev = sum_ev + exp(lw - max_ev);
            }
        }
        out_log_z[bid] = max_ev + log(sum_ev) - log(f32(ev_count));
    }

    // 3. Categorical transition resampling over all K candidates.
    //    On block weight extinction (all -inf or any NaN/+inf), emit explicit sentinel
    //    `0xFFFFFFFFu` so the host fails closed with `GpuError::WeightExtinction` (#333).
    //    Otherwise track `last_finite` and require strict `threshold < acc` only on finite
    //    positive-weight slots so `u == 0.0` or CDF rounding can never select a `-inf` slot.
    var chosen: u32 = 0xFFFFFFFFu;
    if (!block_extinct) {
        let threshold = uniform_draws[bid] * sum_w;
        var acc: f32 = 0.0f;
        var last_finite: u32 = 0u;
        var picked: bool = false;
        for (var k: u32 = 0u; k < k_count; k = k + 1u) {
            let lw = log_weights[base + k];
            if (lw >= neg_max_f32) {
                let w = exp(lw - max_lw);
                if (w > 0.0f) {
                    last_finite = k;
                    acc = acc + w;
                    if (!picked && threshold < acc) {
                        chosen = k;
                        picked = true;
                    }
                }
            }
        }
        if (!picked) {
            chosen = last_finite;
        }
    }
    out_selected_idx[bid] = chosen;

    // 4. Rao-Blackwellized posterior mean accumulation across all K candidates.
    for (var d: u32 = 0u; d < params.block_dim; d = d + 1u) {
        var mu: f32 = 0.0f;
        let row = d * params.stride;
        if (!block_extinct) {
            let inv_sum_w = 1.0f / sum_w;
            for (var k: u32 = 0u; k < k_count; k = k + 1u) {
                let lw = log_weights[base + k];
                if (lw >= neg_max_f32) {
                    let w = exp(lw - max_lw) * inv_sum_w;
                    mu = mu + w * proposals_soa[row + base + k];
                }
            }
        } else {
            mu = proposals_soa[row + base];
        }
        out_rb_mean_soa[d * params.n_blocks + bid] = mu;
    }
}
";

/// Validation report for the three Cascade vNext WGSL compute mega-kernels.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WgslValidationReport {
    /// Static structural validation passed for all 3 shaders.
    pub static_checks_passed: bool,
    /// Real `wgpu` / Naga shader compilation & pipeline creation passed on a Vulkan device.
    pub wgpu_compiled: bool,
    /// Name of the Vulkan adapter that compiled the shaders, or `"CPU-static-only"`.
    pub adapter_name: String,
    /// Validated entry points.
    pub entry_points: Vec<String>,
}

pub(super) fn check_wgsl_balanced_and_has(src: &str, required: &[&str]) -> Result<(), GpuError> {
    let mut depth: i32 = 0;
    for ch in src.chars() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(GpuError::VulkanComputeError {
                        message: "WGSL shader has unmatched closing brace".to_owned(),
                    });
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(GpuError::VulkanComputeError {
            message: format!("WGSL shader has {depth} unclosed braces"),
        });
    }
    for token in required {
        if !src.contains(token) {
            return Err(GpuError::VulkanComputeError {
                message: format!("WGSL shader missing required construct: {token}"),
            });
        }
    }
    Ok(())
}
