//! Unified compiled fast-path dispatch and lock-free thread-local + shared cache.

use std::cell::RefCell;
use std::sync::{Arc, OnceLock, RwLock};

use numenomics_core::rng::Substream;

use crate::error::IrResult;
use crate::graph::{FactorKind, FactorNode, PrecisionKind, SlotSource, TNode, UnOp};
use crate::scalar::Real;

use super::arrowhead_dynamic::{DynamicBlockArrowhead, try_build_dynamic_block_arrowhead};
use super::arrowhead_hoisted::{BlockArrowhead, try_build_block_arrowhead};
use super::assemble::{GaussianMarginalSpec, MemberForm, ScalarFamily};
use super::hoist::{FastEval, FastSlotGrads, MAX_ARROWHEAD_BLOCK, extract_hoisted_form};
use super::multigroup::{HoistedMultiGroup, build_multigroup};
use super::spectral_2group::{SpectralTwoGroup, try_build_spectral};

// ---------------------------------------------------------------------------------------
// Unified compiled fast-path dispatch + lock-free thread-local + shared cache
// ---------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(super) enum CompiledFastPathInner {
    SpectralTwoGroup(Box<SpectralTwoGroup>),
    BlockArrowhead(BlockArrowhead),
    MultiGroup(HoistedMultiGroup),
    DynamicBlockArrowhead(Box<DynamicBlockArrowhead>),
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledFastPath(pub(super) CompiledFastPathInner);

impl CompiledFastPath {
    pub(super) const fn kind_name(&self) -> &'static str {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(_) => "spectral_2group",
            CompiledFastPathInner::BlockArrowhead(_) => "block_arrowhead",
            CompiledFastPathInner::MultiGroup(_) => "multigroup_hoisted",
            CompiledFastPathInner::DynamicBlockArrowhead(_) => "dynamic_block_arrowhead",
        }
    }

    pub(crate) fn compile(spec: &GaussianMarginalSpec) -> Option<Self> {
        if let Some(mut form) = extract_hoisted_form(spec) {
            let any_coord_scales = form.groups.iter().any(|g| !g.coord_scales.is_empty());
            let any_rank1 = form.groups.iter().any(|g| g.rank1.is_some());
            // Priority:
            // 1. Spectral 2-Group when K == 2 (and d <= 256, constant design).
            // 2. Block-Arrowhead Schur when leaf blocks b_j <= 8 and hub H <= 16 (constant design).
            // 3. Pre-Hoisted Multi-Group (constant design, packed Rank1Batch, or per-coord scaled).
            if !any_coord_scales {
                if form.groups.len() == 2
                    && form.dim <= 256
                    && (!any_rank1 || form.materialize_rank1_for_legacy(form.dim))
                    && let Some(sp) = try_build_spectral(&form)
                {
                    return Some(Self(CompiledFastPathInner::SpectralTwoGroup(Box::new(sp))));
                }
                if (!any_rank1 || form.materialize_rank1_for_legacy(MAX_ARROWHEAD_BLOCK))
                    && let Some(ba) = try_build_block_arrowhead(&form)
                {
                    return Some(Self(CompiledFastPathInner::BlockArrowhead(ba)));
                }
            }
            if let Some(mg) = build_multigroup(form) {
                return Some(Self(CompiledFastPathInner::MultiGroup(mg)));
            }
        }
        // 4. Dynamic Block-Arrowhead Schur (general dynamically-parameterized blocks with
        //    leaf blocks b_j <= 8 and hubs H <= 16, including small blocks d <= 8 with H == 0).
        try_build_dynamic_block_arrowhead(spec)
            .map(|dba| Self(CompiledFastPathInner::DynamicBlockArrowhead(Box::new(dba))))
    }

    pub(super) fn eval_generic<T: Real>(&self, src: &dyn SlotSource<T>) -> IrResult<FastEval<T>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => sp.eval_generic(src),
            CompiledFastPathInner::BlockArrowhead(ba) => ba.eval_generic(src),
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_generic(src),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.eval_generic(src),
        }
    }

    pub(super) fn eval_val_grad(
        &self,
        src: &dyn SlotSource<f64>,
    ) -> IrResult<FastEval<(f64, FastSlotGrads)>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => sp.eval_val_grad(src),
            CompiledFastPathInner::BlockArrowhead(ba) => ba.eval_val_grad(src),
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_val_grad(src),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.eval_val_grad(src),
        }
    }

    /// Evaluate marginal log-density and accumulate constrained-slot gradients directly into
    /// `slot_grad` without intermediate [`FastSlotGrads`] allocation.
    pub(crate) fn eval_val_grad_into(
        &self,
        src: &dyn SlotSource<f64>,
        slot_grad: &mut [f64],
    ) -> IrResult<FastEval<f64>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => match sp.eval_val_grad(src)? {
                FastEval::Ok((v, grads)) => {
                    grads.scatter_into(slot_grad);
                    Ok(FastEval::Ok(v))
                }
                FastEval::Fallback => Ok(FastEval::Fallback),
            },
            CompiledFastPathInner::BlockArrowhead(ba) => match ba.eval_val_grad(src)? {
                FastEval::Ok((v, grads)) => {
                    grads.scatter_into(slot_grad);
                    Ok(FastEval::Ok(v))
                }
                FastEval::Fallback => Ok(FastEval::Fallback),
            },
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_val_grad_into(src, slot_grad),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => {
                dba.eval_val_grad_into(src, slot_grad)
            }
        }
    }

    /// Evaluate marginal log-density in `f64` via the compiled fast path (bit-identical to
    /// [`Self::eval_val_grad_into`]).
    pub(crate) fn eval_val_f64(&self, src: &dyn SlotSource<f64>) -> IrResult<FastEval<f64>> {
        match &self.0 {
            CompiledFastPathInner::MultiGroup(mg) => mg.eval_val_f64(src),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.eval_val_f64(src),
            _ => self.eval_generic(src),
        }
    }

    pub(crate) fn sample_conditional(
        &self,
        src: &dyn SlotSource<f64>,
        rng: &mut Substream,
    ) -> IrResult<FastEval<Vec<f64>>> {
        match &self.0 {
            CompiledFastPathInner::SpectralTwoGroup(sp) => sp.sample_conditional(src, rng),
            CompiledFastPathInner::BlockArrowhead(ba) => ba.sample_conditional(src, rng),
            CompiledFastPathInner::MultiGroup(mg) => mg.sample_conditional(src, rng),
            CompiledFastPathInner::DynamicBlockArrowhead(dba) => dba.sample_conditional(src, rng),
        }
    }
}

/// Complete 128-bit content hash (no pointer addresses, no sampling).
/// Used as a fast pre-filter before exact bit-level full structural equality verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SpecHash128 {
    h1: u64,
    h2: u64,
}

#[inline]
fn mix64(h: &mut u64, x: u64) {
    *h ^= x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    *h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
}

#[inline]
fn mix64_alt(h: &mut u64, x: u64) {
    *h ^= x.wrapping_add(0x517C_C1B7_2722_0A95);
    *h = h.rotate_right(31).wrapping_mul(0xBF58_476D_1CE4_E5B9);
}

#[inline]
fn mix_f64_slice(xs: &[f64], h1: &mut u64, h2: &mut u64) {
    mix64(h1, xs.len() as u64);
    mix64_alt(h2, xs.len() as u64);
    for &x in xs {
        let bits = x.to_bits();
        mix64(h1, bits);
        mix64_alt(h2, bits);
    }
}

#[inline]
fn f64_bits_eq(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

#[inline]
fn f64_slice_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x.to_bits() == y.to_bits())
}

fn tnode_bits_eq(a: &TNode, b: &TNode) -> bool {
    match (*a, *b) {
        (TNode::Const(x), TNode::Const(y)) => f64_bits_eq(x, y),
        (TNode::Slot(x), TNode::Slot(y)) => x == y,
        (TNode::Hole, TNode::Hole) => true,
        (TNode::Un(op1, a1), TNode::Un(op2, a2)) => op1 == op2 && a1 == a2,
        (TNode::Bin(op1, a1, b1), TNode::Bin(op2, a2, b2)) => op1 == op2 && a1 == a2 && b1 == b2,
        _ => false,
    }
}

fn affine_eq(a: &crate::graph::AffineForm, b: &crate::graph::AffineForm) -> bool {
    a.offset == b.offset && a.terms == b.terms
}

fn scalar_family_bits_eq(a: &ScalarFamily, b: &ScalarFamily) -> bool {
    match (a, b) {
        (ScalarFamily::Normal, ScalarFamily::Normal)
        | (ScalarFamily::StdNormal, ScalarFamily::StdNormal) => true,
        (
            ScalarFamily::Wiener {
                rt: rt1,
                boundary: b1,
            },
            ScalarFamily::Wiener {
                rt: rt2,
                boundary: b2,
            },
        ) => f64_bits_eq(*rt1, *rt2) && b1 == b2,
        _ => false,
    }
}

fn member_form_bits_eq(a: &MemberForm, b: &MemberForm) -> bool {
    match (a, b) {
        (MemberForm::Scalar { r: r1, family: f1 }, MemberForm::Scalar { r: r2, family: f2 }) => {
            affine_eq(r1, r2) && scalar_family_bits_eq(f1, f2)
        }
        (MemberForm::LinearGaussian { cols: c1 }, MemberForm::LinearGaussian { cols: c2 }) => {
            c1 == c2
        }
        (MemberForm::Mvn { r: r1 }, MemberForm::Mvn { r: r2 }) => {
            r1.len() == r2.len() && r1.iter().zip(r2).all(|(x, y)| affine_eq(x, y))
        }
        _ => false,
    }
}

fn factor_kind_bits_eq(a: &FactorKind, b: &FactorKind) -> bool {
    match (a, b) {
        (FactorKind::Normal, FactorKind::Normal)
        | (FactorKind::StdNormal, FactorKind::StdNormal) => true,
        (
            FactorKind::WienerFirstPassage {
                rt: rt1,
                boundary: b1,
            },
            FactorKind::WienerFirstPassage {
                rt: rt2,
                boundary: b2,
            },
        ) => f64_bits_eq(*rt1, *rt2) && b1 == b2,
        (FactorKind::LinearGaussian(l1), FactorKind::LinearGaussian(l2)) => {
            l1.n == l2.n
                && l1.p == l2.p
                && l1.offset == l2.offset
                && l1.noise == l2.noise
                && f64_slice_bits_eq(&l1.y, &l2.y)
                && f64_slice_bits_eq(&l1.design, &l2.design)
                && match (&l1.hoisted, &l2.hoisted) {
                    (None, None) => true,
                    (Some(h1), Some(h2)) => {
                        f64_slice_bits_eq(&h1.gram, &h2.gram)
                            && f64_slice_bits_eq(&h1.aty, &h2.aty)
                            && f64_slice_bits_eq(&h1.at1, &h2.at1)
                            && f64_bits_eq(h1.yty, h2.yty)
                            && f64_bits_eq(h1.sum_y, h2.sum_y)
                    }
                    _ => false,
                }
        }
        (FactorKind::MultiNormalPrec(m1), FactorKind::MultiNormalPrec(m2)) => {
            m1.d == m2.d
                && match (&m1.prec, &m2.prec) {
                    (PrecisionKind::Diagonal, PrecisionKind::Diagonal) => true,
                    (
                        PrecisionKind::DenseScaled {
                            q0: q1,
                            log_det_q0: l1,
                        },
                        PrecisionKind::DenseScaled {
                            q0: q2,
                            log_det_q0: l2,
                        },
                    ) => f64_bits_eq(*l1, *l2) && f64_slice_bits_eq(q1, q2),
                    (
                        PrecisionKind::SemiDefiniteScaled {
                            q0: q1,
                            rank: r1,
                            log_pdet_q0: l1,
                        },
                        PrecisionKind::SemiDefiniteScaled {
                            q0: q2,
                            rank: r2,
                            log_pdet_q0: l2,
                        },
                    ) => r1 == r2 && f64_bits_eq(*l1, *l2) && f64_slice_bits_eq(q1, q2),
                    _ => false,
                }
        }
        (FactorKind::AggregatedCell(a1), FactorKind::AggregatedCell(a2)) => {
            a1.count == a2.count
                && a1.member.args == a2.member.args
                && a1.member.tape.nodes.len() == a2.member.tape.nodes.len()
                && a1
                    .member
                    .tape
                    .nodes
                    .iter()
                    .zip(&a2.member.tape.nodes)
                    .all(|(x, y)| tnode_bits_eq(x, y))
                && factor_kind_bits_eq(&a1.member.kind, &a2.member.kind)
        }
        // Conservative miss for any unexpected member factor kind.
        _ => false,
    }
}

/// Exact bit-level structural equality across every field that influences `CompiledFastPath`.
fn spec_structurally_eq(a: &GaussianMarginalSpec, b: &GaussianMarginalSpec) -> bool {
    if a.dim != b.dim
        || a.hoisted != b.hoisted
        || a.members.len() != b.members.len()
        || a.forms.len() != b.forms.len()
    {
        return false;
    }
    for (fa, fb) in a.forms.iter().zip(&b.forms) {
        if !member_form_bits_eq(fa, fb) {
            return false;
        }
    }
    for (ma, mb) in a.members.iter().zip(&b.members) {
        if ma.args != mb.args
            || ma.tape.nodes.len() != mb.tape.nodes.len()
            || !ma
                .tape
                .nodes
                .iter()
                .zip(&mb.tape.nodes)
                .all(|(x, y)| tnode_bits_eq(x, y))
            || !factor_kind_bits_eq(&ma.kind, &mb.kind)
        {
            return false;
        }
    }
    true
}

fn hash_member_full(m: &FactorNode, form: &MemberForm, h1: &mut u64, h2: &mut u64) {
    mix64(h1, m.args.len() as u64);
    for &a in &m.args {
        mix64(h1, u64::from(a));
    }
    mix64_alt(h2, m.tape.nodes.len() as u64);
    for node in &m.tape.nodes {
        match *node {
            TNode::Const(v) => {
                let bits = v.to_bits();
                mix64(h1, bits ^ 0x0101_0000);
                mix64_alt(h2, bits);
            }
            TNode::Slot(s) => {
                mix64(h1, (s as u64) ^ 0x1111_0000);
                mix64_alt(h2, s as u64);
            }
            TNode::Hole => {
                mix64(h1, 0x2222_0000);
                mix64_alt(h2, 0x2222_0000);
            }
            TNode::Un(op, a) => {
                let (tag, extra): (u64, u64) = match op {
                    UnOp::Neg => (1, 0),
                    UnOp::Abs => (2, 0),
                    UnOp::Exp => (3, 0),
                    UnOp::Ln => (4, 0),
                    UnOp::Sqrt => (5, 0),
                    UnOp::Square => (6, 0),
                    UnOp::Recip => (7, 0),
                    UnOp::Sin => (8, 0),
                    UnOp::Cos => (9, 0),
                    UnOp::Atan => (10, 0),
                    UnOp::Ln1p => (11, 0),
                    UnOp::Expm1 => (12, 0),
                    UnOp::Softplus => (13, 0),
                    UnOp::Sigmoid => (14, 0),
                    UnOp::LogSigmoid => (15, 0),
                    UnOp::Erf => (16, 0),
                    UnOp::NormalLcdf => (17, 0),
                    UnOp::NormalLccdf => (18, 0),
                    UnOp::Lgamma => (19, 0),
                    UnOp::PowI(n) => (20, u64::from(n.cast_unsigned())),
                    UnOp::AssertPosFinite => (21, 0),
                    UnOp::Log1pSq => (22, 0),
                    UnOp::BesselIve(n) => (23, u64::from(n.cast_unsigned())),
                };
                let v = (tag << 32) | u64::from(a) | 0x3333_0000_0000_0000;
                mix64(h1, v);
                mix64_alt(h2, extra ^ v);
            }
            TNode::Bin(op, a, b) => {
                let v = ((op as u64) << 40) | (u64::from(a) << 20) | u64::from(b);
                mix64(h1, v);
                mix64_alt(h2, v);
            }
        }
    }
    match &m.kind {
        FactorKind::Normal => mix64(h1, 0xA001),
        FactorKind::StdNormal => mix64(h1, 0xA002),
        FactorKind::WienerFirstPassage { rt, boundary } => {
            mix64(h1, 0xA003);
            mix64(h1, rt.to_bits());
            mix64_alt(h2, *boundary as u64);
        }
        FactorKind::LinearGaussian(lg) => {
            mix64(h1, 0xA004);
            mix64(h1, lg.n as u64);
            mix64_alt(h2, lg.p as u64);
            mix64(h1, lg.offset as u64);
            mix64_alt(h2, lg.noise as u64);
            mix_f64_slice(&lg.y, h1, h2);
            mix_f64_slice(&lg.design, h1, h2);
            if let Some(h) = &lg.hoisted {
                mix64(h1, 1);
                mix_f64_slice(&h.gram, h1, h2);
                mix_f64_slice(&h.aty, h1, h2);
                mix_f64_slice(&h.at1, h1, h2);
                mix64(h1, h.yty.to_bits());
                mix64_alt(h2, h.sum_y.to_bits());
            } else {
                mix64(h1, 0);
            }
        }
        FactorKind::MultiNormalPrec(mv) => {
            mix64(h1, 0xA005);
            mix64(h1, mv.d as u64);
            match &mv.prec {
                PrecisionKind::Diagonal => mix64_alt(h2, 1),
                PrecisionKind::DenseScaled { q0, log_det_q0 } => {
                    mix64_alt(h2, 2);
                    mix64(h1, log_det_q0.to_bits());
                    mix_f64_slice(q0, h1, h2);
                }
                PrecisionKind::SemiDefiniteScaled {
                    q0,
                    rank,
                    log_pdet_q0,
                } => {
                    mix64_alt(h2, 3);
                    mix64(h1, *rank as u64);
                    mix64_alt(h2, log_pdet_q0.to_bits());
                    mix_f64_slice(q0, h1, h2);
                }
            }
        }
        FactorKind::AggregatedCell(cell) => {
            mix64(h1, 0xA006);
            mix64_alt(h2, cell.count);
            hash_member_full(&cell.member, form, h1, h2);
        }
        _ => mix64(h1, 0xAFFF),
    }
    match form {
        MemberForm::Scalar { r, family } => {
            mix64(h1, 0xB001);
            mix64(h1, u64::from(r.offset));
            mix64_alt(h2, r.terms.len() as u64);
            for &(k, c) in &r.terms {
                mix64(h1, (k as u64) ^ (u64::from(c) << 32));
            }
            match family {
                ScalarFamily::Normal => mix64_alt(h2, 1),
                ScalarFamily::StdNormal => mix64_alt(h2, 2),
                ScalarFamily::Wiener { rt, boundary } => {
                    mix64_alt(h2, 3);
                    mix64(h1, rt.to_bits());
                    mix64_alt(h2, *boundary as u64);
                }
            }
        }
        MemberForm::LinearGaussian { cols } => {
            mix64(h1, 0xB002);
            mix64_alt(h2, cols.len() as u64);
            for c in cols {
                mix64(h1, c.map_or(u64::MAX, |k| k as u64));
            }
        }
        MemberForm::Mvn { r } => {
            mix64(h1, 0xB003);
            mix64_alt(h2, r.len() as u64);
            for ri in r {
                mix64(h1, u64::from(ri.offset));
                mix64_alt(h2, ri.terms.len() as u64);
                for &(k, c) in &ri.terms {
                    mix64(h1, (k as u64) ^ (u64::from(c) << 32));
                }
            }
        }
    }
}

fn hash_spec_full(spec: &GaussianMarginalSpec) -> SpecHash128 {
    let mut h1 = 0x243F_6A88_85A3_08D3_u64;
    let mut h2 = 0x1319_8A2E_0370_7344_u64;
    mix64(&mut h1, spec.dim as u64);
    mix64_alt(&mut h2, u64::from(spec.hoisted));
    mix64(&mut h1, spec.members.len() as u64);
    mix64_alt(&mut h2, spec.forms.len() as u64);
    for (m, form) in spec.members.iter().zip(&spec.forms) {
        hash_member_full(m, form, &mut h1, &mut h2);
    }
    SpecHash128 { h1, h2 }
}

type FastPathCacheSlot = Option<Arc<CompiledFastPath>>;

#[derive(Clone)]
struct CachedFastPathEntry {
    hash: SpecHash128,
    snapshot: Arc<GaussianMarginalSpec>,
    compiled: FastPathCacheSlot,
}

const TLS_CACHE_CAP: usize = 8;
const GLOBAL_CACHE_CAP: usize = 64;

thread_local! {
    static TLS_FAST_PATH: RefCell<Vec<CachedFastPathEntry>> =
        const { RefCell::new(Vec::new()) };
}

fn global_cache() -> &'static RwLock<Vec<CachedFastPathEntry>> {
    static CACHE: OnceLock<RwLock<Vec<CachedFastPathEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(Vec::new()))
}

/// Borrow the cached compiled fast path verified by full content hash AND exact bit-level
/// structural equality against an owned snapshot (zero false hits under in-place mutation or
/// allocator address reuse).
pub(super) fn with_fast_path<R>(
    spec: &GaussianMarginalSpec,
    f: impl FnOnce(Option<&CompiledFastPath>) -> R,
) -> R {
    let hash = hash_spec_full(spec);
    let mut f = Some(f);
    // L1: thread-local borrow verified by full structural equality.
    let tls_result = TLS_FAST_PATH.with(|cell| {
        let guard = cell.borrow();
        guard
            .iter()
            .find(|e| e.hash == hash && spec_structurally_eq(spec, &e.snapshot))
            .map(|e| (f.take().unwrap())(e.compiled.as_deref()))
    });
    if let Some(res) = tls_result {
        return res;
    }
    // L2: shared global cache verified by full structural equality.
    let shared_hit = global_cache().read().ok().and_then(|guard| {
        guard
            .iter()
            .find(|e| e.hash == hash && spec_structurally_eq(spec, &e.snapshot))
            .cloned()
    });
    let entry = if let Some(hit) = shared_hit {
        hit
    } else {
        let compiled = CompiledFastPath::compile(spec).map(Arc::new);
        let entry = CachedFastPathEntry {
            hash,
            snapshot: Arc::new(spec.clone()),
            compiled,
        };
        if let Ok(mut guard) = global_cache().write()
            && !guard
                .iter()
                .any(|e| e.hash == hash && spec_structurally_eq(spec, &e.snapshot))
        {
            if guard.len() >= GLOBAL_CACHE_CAP {
                guard.remove(0);
            }
            guard.push(entry.clone());
        }
        entry
    };
    TLS_FAST_PATH.with(|cell| {
        if let Ok(mut v) = cell.try_borrow_mut() {
            if v.len() >= TLS_CACHE_CAP {
                v.remove(0);
            }
            v.push(entry.clone());
        }
    });
    (f.take().unwrap())(entry.compiled.as_deref())
}
