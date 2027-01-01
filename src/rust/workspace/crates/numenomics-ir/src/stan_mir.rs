//! Zero-dependency lifting of `stanc3 --debug-mir` (plus `--info` JSON) into a
//! [`FactorGraph`].
//!
//! Lifting levels:
//!
//! * **L0** — opaque fallback: typed parameter blocks plus one
//!   [`FactorKind::OpaqueLeaf`] over every slot (unsupported control flow or transforms).
//! * **L1** — dependency graph: `prepare_data` is interpreted exactly, `log_prob` is
//!   executed symbolically (data-bounded `for` loops unrolled, `id[]` index arrays
//!   resolved), each `target +=` statement becomes factors; statements outside the
//!   whitelist become opaque leaves over their exact (conservative) slot dependencies.
//!   Plates and Hessian sparsity follow from the graph.
//! * **L2** — every statement is whitelisted (`normal`, `std_normal`, `student_t`,
//!   `cauchy`, `lognormal`, `exponential`, `gamma`, `inv_gamma`, `beta`, `wiener`,
//!   `bernoulli_logit`, `poisson`, `ordered_logistic`, `ordered_probit`, `categorical`,
//!   `categorical_logit`, `multinomial`, `multinomial_logit`, `binomial`,
//!   `binomial_logit`, `normal_id_glm`, `bernoulli_logit_glm`, plus expression-valued
//!   `*_lpdf`, `log_mix`, `log_sum_exp`, `normal_lcdf`/`normal_lccdf` and `log_diff_exp`):
//!   the graph is fully white-box. Data-design normal likelihoods (including
//!   `normal_id_glm`) are recognized as [`FactorKind::LinearGaussian`]; Wiener walls
//!   (`ndt_i < min_j rt_ij`) are then extracted by the planner.
//!
//! Storage conventions follow Stan's unconstrained parameter order: vectors and matrices
//! are column-major, arrays are row-major.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value as Json;

mod density;

use crate::compiled_density::{CompiledDensity, DensityBuilder};
use crate::error::{IrError, IrResult};
use crate::graph::{
    BinOp, BlockId, Expr, FactorGraph, FactorKind, LinearGaussianSpec, LocalTape, NoiseKind,
    OffsetKind, OpaqueLeafSpec, UnOp,
};
use crate::schema::{SupportConstraint, VarType};
use crate::wiener::Boundary;
use density::{CondEval, Curved};

// =======================================================================================
// S-expressions
// =======================================================================================

/// A parsed s-expression (`<opaque>` and quoted strings are atoms).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sexp {
    /// Atom.
    Atom(String),
    /// List.
    List(Vec<Sexp>),
}

impl Sexp {
    /// Parse one s-expression (the whole input).
    ///
    /// # Errors
    /// Returns [`IrError::Parse`] on unbalanced parentheses, unterminated strings, or
    /// trailing input.
    pub fn parse(text: &str) -> IrResult<Self> {
        let b = text.as_bytes();
        let err = |offset: usize, m: &str| IrError::Parse {
            offset,
            message: m.into(),
        };
        let mut stack: Vec<Vec<Self>> = Vec::new();
        let mut done: Option<Self> = None;
        let mut i = 0;
        let mut push = |node: Self, stack: &mut Vec<Vec<Self>>, at: usize| -> IrResult<()> {
            if let Some(top) = stack.last_mut() {
                top.push(node);
                Ok(())
            } else if done.is_none() {
                done = Some(node);
                Ok(())
            } else {
                Err(err(at, "trailing input after the top-level expression"))
            }
        };
        while i < b.len() {
            match b[i] {
                c if c.is_ascii_whitespace() => i += 1,
                b'(' => {
                    stack.push(Vec::new());
                    i += 1;
                }
                b')' => {
                    let items = stack.pop().ok_or_else(|| err(i, "unbalanced ')'"))?;
                    push(Self::List(items), &mut stack, i)?;
                    i += 1;
                }
                b'"' => {
                    let start = i;
                    let mut s = String::new();
                    i += 1;
                    loop {
                        match b.get(i) {
                            None => return Err(err(start, "unterminated string")),
                            Some(b'"') => break,
                            Some(b'\\') => {
                                if let Some(&c) = b.get(i + 1) {
                                    s.push(char::from(c));
                                }
                                i += 2;
                            }
                            Some(_) => {
                                let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
                                s.push_str(&text[i..i + ch_len]);
                                i += ch_len;
                            }
                        }
                    }
                    i += 1;
                    push(Self::Atom(s), &mut stack, start)?;
                }
                _ => {
                    let start = i;
                    while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'(' && b[i] != b')'
                    {
                        i += 1;
                    }
                    push(Self::Atom(text[start..i].to_string()), &mut stack, start)?;
                }
            }
        }
        if !stack.is_empty() {
            return Err(err(b.len(), "unclosed '('"));
        }
        done.ok_or_else(|| err(0, "empty input"))
    }

    /// Atom text.
    #[must_use]
    pub fn atom(&self) -> Option<&str> {
        if let Self::Atom(a) = self {
            Some(a)
        } else {
            None
        }
    }

    /// List items.
    #[must_use]
    pub fn list(&self) -> Option<&[Self]> {
        if let Self::List(l) = self {
            Some(l)
        } else {
            None
        }
    }

    /// First atom of a list.
    #[must_use]
    pub fn head(&self) -> Option<&str> {
        self.list().and_then(|l| l.first()).and_then(Self::atom)
    }

    /// Value of a `(key value)` field inside a record list.
    #[must_use]
    pub fn field(&self, key: &str) -> Option<&Self> {
        self.list()?
            .iter()
            .find(|x| x.head() == Some(key))
            .and_then(|x| x.list())
            .and_then(|l| l.get(1))
    }

    /// Expression type recorded in a `((pattern P) (meta ((type_ T) ..)))` wrapper.
    fn meta_type(&self) -> Option<&str> {
        let l = self.list()?;
        if l.len() != 2 || l[0].head() != Some("pattern") || l[1].head() != Some("meta") {
            return None;
        }
        l[1].list()?.get(1)?.field("type_")?.atom()
    }

    /// Remove `((pattern P) (meta M))` wrappers recursively. A `TargetPE` whose operand is
    /// typed as a scalar keeps that fact as a trailing [`SCALAR_TARGET`] atom.
    #[must_use]
    pub fn strip_meta(self) -> Self {
        match self {
            Self::Atom(_) => self,
            Self::List(items) => {
                if items.len() == 2
                    && items[0].head() == Some("pattern")
                    && items[1].head() == Some("meta")
                {
                    if let Some(Self::List(p)) = items.into_iter().next()
                        && let Some(inner) = p.into_iter().nth(1)
                    {
                        return inner.strip_meta();
                    }
                    return Self::List(vec![]);
                }
                // `target +=` sums its operand, so only a scalar-typed operand may be split at
                // its top-level `+` / `-` (scalar broadcasting would otherwise change weights).
                let scalar_target = items.len() == 2
                    && items[0].atom() == Some("TargetPE")
                    && matches!(items[1].meta_type(), Some("UReal" | "UInt"));
                let mut out: Vec<Self> = items.into_iter().map(Self::strip_meta).collect();
                if scalar_target {
                    out.push(Self::Atom(SCALAR_TARGET.into()));
                }
                Self::List(out)
            }
        }
    }

    fn show(&self) -> String {
        match self {
            Self::Atom(a) => a.clone(),
            Self::List(l) => format!(
                "({})",
                l.iter().map(Self::show).collect::<Vec<_>>().join(" ")
            ),
        }
    }
}

/// Marker appended by [`Sexp::strip_meta`] to `(TargetPE e)` when `e` has a scalar type.
const SCALAR_TARGET: &str = "ScalarTarget";

fn unsupported(what: impl Into<String>) -> IrError {
    IrError::UnsupportedMir(what.into())
}

// =======================================================================================
// --info JSON
// =======================================================================================

/// Parsed `stanc --info` output.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StanInfo {
    /// Parameter names with their number of dimensions.
    pub parameters: BTreeMap<String, usize>,
    /// Data input names with their number of dimensions.
    pub inputs: BTreeMap<String, usize>,
    /// Distributions used by the model.
    pub distributions: Vec<String>,
    /// Functions used by the model.
    pub functions: Vec<String>,
}

/// Parse `stanc --info` JSON.
///
/// # Errors
/// Returns [`IrError::Parse`] on malformed JSON.
pub fn parse_info(text: &str) -> IrResult<StanInfo> {
    let v: Json = serde_json::from_str(text).map_err(|e| IrError::Parse {
        offset: e.column(),
        message: e.to_string(),
    })?;
    let dims = |key: &str| -> BTreeMap<String, usize> {
        v.get(key)
            .and_then(Json::as_object)
            .map_or(BTreeMap::new(), |o| {
                o.iter()
                    .map(|(k, x)| {
                        (
                            k.clone(),
                            x.get("dimensions")
                                .and_then(Json::as_u64)
                                .and_then(|d| usize::try_from(d).ok())
                                .unwrap_or(0),
                        )
                    })
                    .collect()
            })
    };
    let strings = |key: &str| -> Vec<String> {
        v.get(key).and_then(Json::as_array).map_or(Vec::new(), |a| {
            a.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
    };
    Ok(StanInfo {
        parameters: dims("parameters"),
        inputs: dims("inputs"),
        distributions: strings("distributions"),
        functions: strings("functions"),
    })
}

// =======================================================================================
// Tensors
// =======================================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Scalar,
    Vector,
    RowVector,
    Matrix,
    Array(Element),
}

/// The trailing dimensions of a Stan array belong to its element. All preceding
/// dimensions are array axes, including for nested `SArray` declarations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Element {
    Scalar,
    Vector,
    RowVector,
    Matrix,
}

impl Kind {
    fn array_of(self) -> Self {
        Self::Array(match self {
            Self::Scalar => Element::Scalar,
            Self::Vector => Element::Vector,
            Self::RowVector => Element::RowVector,
            Self::Matrix => Element::Matrix,
            Self::Array(element) => element,
        })
    }

    fn indexed(self, kept: &[bool]) -> IrResult<Self> {
        let (element, rank) = match self {
            Self::Scalar => return Err(unsupported("indexing a scalar")),
            Self::Array(Element::Scalar) => (Self::Scalar, 0),
            Self::Array(Element::Vector) | Self::Vector => (Self::Vector, 1),
            Self::Array(Element::RowVector) | Self::RowVector => (Self::RowVector, 1),
            Self::Array(Element::Matrix) | Self::Matrix => (Self::Matrix, 2),
        };
        let (outer, inner) = kept.split_at(kept.len() - rank);
        let selected = match inner {
            [true, true] => Self::Matrix,
            [false, true] => Self::RowVector,
            [true, false] => Self::Vector,
            [true] => element,
            _ => Self::Scalar,
        };
        Ok(if outer.contains(&true) {
            selected.array_of()
        } else {
            selected
        })
    }
}

#[derive(Clone, Debug)]
struct Tensor {
    kind: Kind,
    shape: Vec<usize>,
    data: Vec<Expr>,
    int: bool,
}

impl Tensor {
    fn scalar(e: Expr, int: bool) -> Self {
        Self {
            kind: Kind::Scalar,
            shape: vec![],
            data: vec![e],
            int,
        }
    }

    fn zeros(kind: Kind, shape: Vec<usize>, int: bool) -> Self {
        let n = shape.iter().product();
        Self {
            kind,
            shape,
            data: vec![Expr::Const(0.0); n],
            int,
        }
    }

    fn vector(kind: Kind, data: Vec<Expr>, int: bool) -> Self {
        Self {
            kind,
            shape: vec![data.len()],
            data,
            int,
        }
    }

    fn numel(&self) -> usize {
        self.data.len()
    }

    fn is_scalar(&self) -> bool {
        self.kind == Kind::Scalar
    }

    fn consts(&self) -> IrResult<Vec<f64>> {
        self.data
            .iter()
            .map(|e| {
                if let Some(v) = e.as_const() {
                    return Ok(v);
                }
                let mut slots = Vec::new();
                e.collect_slots(&mut slots);
                if slots.is_empty() {
                    let v = e.eval_f64(&|_| f64::NAN);
                    if !v.is_nan() {
                        return Ok(v);
                    }
                }
                Err(unsupported(
                    "parameter-dependent value where data is required",
                ))
            })
            .collect()
    }

    fn as_const(&self) -> IrResult<f64> {
        if self.numel() != 1 {
            return Err(unsupported("expected a scalar"));
        }
        self.consts().map(|v| v[0])
    }

    fn as_int(&self) -> IrResult<i64> {
        let x = self.as_const()?;
        #[allow(clippy::cast_possible_truncation)]
        let k = x as i64;
        #[allow(clippy::cast_precision_loss)]
        let back = k as f64;
        if (back - x).abs() > 0.0 {
            return Err(unsupported(format!("expected an integer, got {x}")));
        }
        Ok(k)
    }

    fn map(&self, f: &dyn Fn(Expr) -> Expr) -> Self {
        Self {
            kind: self.kind,
            shape: self.shape.clone(),
            data: self.data.iter().cloned().map(f).collect(),
            int: false,
        }
    }

    fn slots(&self) -> Vec<usize> {
        let mut slots = BTreeSet::new();
        let mut seen: HashSet<*const Expr> = HashSet::new();
        let mut stack: Vec<&Expr> = self.data.iter().collect();
        while let Some(e) = stack.pop() {
            match e {
                Expr::Slot(s) => {
                    slots.insert(*s);
                }
                Expr::Un(_, a) => {
                    if seen.insert(Arc::as_ptr(a)) {
                        stack.push(a);
                    }
                }
                Expr::Bin(_, a, b) => {
                    // Shared subexpressions (matrix products, recurrences) are visited once.
                    for c in [a, b] {
                        if seen.insert(Arc::as_ptr(c)) {
                            stack.push(c);
                        }
                    }
                }
                Expr::Const(_) | Expr::Hole => {}
            }
        }
        slots.into_iter().collect()
    }
}

fn offset_of(kind: Kind, shape: &[usize], idx: &[usize]) -> usize {
    if matches!(kind, Kind::Array(_)) {
        idx.iter().zip(shape).fold(0, |acc, (&i, &s)| acc * s + i)
    } else {
        let mut off = 0;
        let mut stride = 1;
        for (&i, &s) in idx.iter().zip(shape) {
            off += i * stride;
            stride *= s;
        }
        off
    }
}

fn mul_e(a: Expr, b: Expr) -> Expr {
    if a.as_const() == Some(0.0) || b.as_const() == Some(0.0) {
        Expr::Const(0.0)
    } else {
        a * b
    }
}

fn sum_e(it: impl IntoIterator<Item = Expr>) -> Expr {
    let mut level: Vec<Expr> = it.into_iter().collect();
    if level.is_empty() {
        return Expr::Const(0.0);
    }
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        let mut drain = level.into_iter();
        while let Some(a) = drain.next() {
            if let Some(b) = drain.next() {
                next.push(a + b);
            } else {
                next.push(a);
            }
        }
        level = next;
    }
    level.pop().expect("non-empty")
}

#[derive(Clone, Debug)]
enum Sel {
    One(usize),
    Many(Vec<usize>),
    All,
    From(usize),
}

fn positions(t: &Tensor, sels: &[Sel]) -> IrResult<(Vec<usize>, Kind, Vec<usize>)> {
    let nd = t.shape.len();
    if sels.len() > nd {
        return Err(unsupported(format!(
            "{} indices on a {nd}-dimensional value",
            sels.len()
        )));
    }
    let mut lists = Vec::with_capacity(nd);
    let mut kept = Vec::with_capacity(nd);
    for d in 0..nd {
        let check = |i: usize| {
            if i < t.shape[d] {
                Ok(i)
            } else {
                Err(IrError::Data(format!(
                    "index {} out of range 1..={}",
                    i + 1,
                    t.shape[d]
                )))
            }
        };
        match sels.get(d) {
            Some(Sel::One(i)) => {
                lists.push(vec![check(*i)?]);
                kept.push(false);
            }
            Some(Sel::Many(v)) => {
                lists.push(v.iter().map(|&i| check(i)).collect::<IrResult<Vec<_>>>()?);
                kept.push(true);
            }
            None | Some(Sel::All) => {
                lists.push((0..t.shape[d]).collect());
                kept.push(true);
            }
            Some(Sel::From(a)) => {
                lists.push((*a..t.shape[d]).collect());
                kept.push(true);
            }
        }
    }
    let shape: Vec<usize> = (0..nd)
        .filter(|&d| kept[d])
        .map(|d| lists[d].len())
        .collect();
    let kind = t.kind.indexed(&kept)?;
    let total: usize = lists.iter().map(Vec::len).product();
    let mut out = Vec::with_capacity(total);
    let mut counter = vec![0usize; nd];
    // A selected matrix is column-major even when its source array is row-major.
    let mut order: Vec<_> = (0..nd).collect();
    if matches!(kind, Kind::Array(_)) {
        order.reverse();
    }
    let mut src = vec![0usize; nd];
    for _ in 0..total {
        for d in 0..nd {
            src[d] = lists[d][counter[d]];
        }
        out.push(offset_of(t.kind, &t.shape, &src));
        for &d in &order {
            counter[d] += 1;
            if counter[d] < lists[d].len() {
                break;
            }
            counter[d] = 0;
        }
    }
    Ok((out, kind, shape))
}

// =======================================================================================
// Lifting result
// =======================================================================================

/// Lifting level reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LiftLevel {
    /// Opaque fallback.
    L0,
    /// Dependency graph with opaque leaves.
    L1,
    /// Fully white-box whitelisted factors.
    L2,
}

/// Per-`target +=` statement lifting record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatementLift {
    /// Statement ordinal in `log_prob` execution order.
    pub index: usize,
    /// Distribution / description.
    pub description: String,
    /// Factors produced.
    pub factors: usize,
    /// Reason the statement became an opaque leaf, if it did.
    pub opaque_reason: Option<String>,
}

/// How one Stan parameter maps into the graph.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParamBinding {
    /// Stan name.
    pub name: String,
    /// Block id.
    pub block: BlockId,
    /// Stan transform (as written in the MIR).
    pub transform: String,
    /// `true` if the block extent scales with a data size.
    pub replicated: bool,
}

/// Row-major leading affine reparameterization `u = A * z + b` peeled from `log_prob` (Pass 0).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffinePeel {
    /// Problem dimension `D`.
    pub dim: usize,
    /// Row-major `D x D` linear map `A`.
    pub matrix_a: Vec<f64>,
    /// Row-major `D x D` verified inverse `A^{-1}`.
    pub matrix_a_inv: Vec<f64>,
    /// Translation vector `b` of length `D`.
    pub shift_b: Vec<f64>,
    /// `ln |det A|`.
    pub log_abs_det_a: f64,
    /// Name of the peeled variable `u`.
    pub peeled_var: String,
}

impl AffinePeel {
    /// The map `z -> A z + b`, or `None` unless `A` has a numerically verified inverse and
    /// `shift_b` is finite of length `dim`.
    #[must_use]
    pub fn new(matrix_a: Vec<f64>, shift_b: Vec<f64>, dim: usize, var: &str) -> Option<Self> {
        if shift_b.len() != dim || shift_b.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let (matrix_a_inv, log_abs_det_a) = invert_matrix_row_major(&matrix_a, dim)?;
        if !log_abs_det_a.is_finite() {
            return None;
        }
        Some(Self {
            dim,
            matrix_a,
            matrix_a_inv,
            shift_b,
            log_abs_det_a,
            peeled_var: var.to_string(),
        })
    }

    /// `true` iff this peel has the same `(dim, peeled_var, matrix_a, shift_b)` as a
    /// freshly extracted leading affine map and carries a structurally valid finite inverse
    /// and log-determinant. By matrix inverse uniqueness, matching `(A, b)` lets a
    /// subsequent peel pass reuse `matrix_a_inv` and `log_abs_det_a` in `O(d^2)` without
    /// repeating `O(d^3)` inversion.
    #[must_use]
    pub(crate) fn matches_linear_map(
        &self,
        matrix_a: &[f64],
        shift_b: &[f64],
        dim: usize,
        var: &str,
    ) -> bool {
        self.dim == dim
            && self.peeled_var == var
            && self.matrix_a.len() == matrix_a.len()
            && self.shift_b.len() == shift_b.len()
            && self.matrix_a_inv.len() == dim * dim
            && self.log_abs_det_a.is_finite()
            && self
                .matrix_a
                .iter()
                .zip(matrix_a)
                .all(|(x, y)| x.to_bits() == y.to_bits())
            && self
                .shift_b
                .iter()
                .zip(shift_b)
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// The composition `self . first`, i.e. `z -> A2 (A1 z + b1) + b2`, with inverse
    /// `A1^{-1} A2^{-1}` and `ln|det A2| + ln|det A1|`. `None` if dimensions mismatch, any
    /// entry is non-finite, or the composed inverse does not verify numerically.
    #[must_use]
    pub fn after(&self, first: &Self) -> Option<Self> {
        let d = self.dim;
        if d == 0
            || first.dim != d
            || self.matrix_a.len() != d * d
            || first.matrix_a.len() != d * d
            || self.matrix_a_inv.len() != d * d
            || first.matrix_a_inv.len() != d * d
            || self.shift_b.len() != d
            || first.shift_b.len() != d
        {
            return None;
        }
        if self.matrix_a.iter().any(|x| !x.is_finite())
            || first.matrix_a.iter().any(|x| !x.is_finite())
            || self.matrix_a_inv.iter().any(|x| !x.is_finite())
            || first.matrix_a_inv.iter().any(|x| !x.is_finite())
            || self.shift_b.iter().any(|x| !x.is_finite())
            || first.shift_b.iter().any(|x| !x.is_finite())
            || !self.log_abs_det_a.is_finite()
            || !first.log_abs_det_a.is_finite()
        {
            return None;
        }
        let matrix_a = matmul_row_major(&self.matrix_a, &first.matrix_a, d);
        let matrix_a_inv = matmul_row_major(&first.matrix_a_inv, &self.matrix_a_inv, d);
        let shift_b = (0..d)
            .map(|i| {
                let row = &self.matrix_a[i * d..(i + 1) * d];
                let shift: f64 = row.iter().zip(&first.shift_b).map(|(a, b)| a * b).sum();
                self.shift_b[i] + shift
            })
            .collect::<Vec<_>>();
        let log_abs_det_a = self.log_abs_det_a + first.log_abs_det_a;
        (matrix_a.iter().all(|x| x.is_finite())
            && matrix_a_inv.iter().all(|x| x.is_finite())
            && shift_b.iter().all(|x| x.is_finite())
            && log_abs_det_a.is_finite()
            && is_inverse(&matrix_a, &matrix_a_inv, d))
        .then(|| Self {
            dim: d,
            matrix_a,
            matrix_a_inv,
            shift_b,
            log_abs_det_a,
            peeled_var: self.peeled_var.clone(),
        })
    }
}

fn matmul_row_major(a: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    if d == 0 {
        return Vec::new();
    }
    #[cfg(feature = "faer")]
    {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        let mut out = vec![0.0; d * d];
        matmul(
            MatMut::from_row_major_slice_mut(&mut out, d, d),
            Accum::Replace,
            MatRef::from_row_major_slice(a, d, d),
            MatRef::from_row_major_slice(b, d, d),
            1.0_f64,
            Par::Seq,
        );
        out
    }
    #[cfg(not(feature = "faer"))]
    {
        let mut out = vec![0.0; d * d];
        for (row, a_row) in out.chunks_exact_mut(d).zip(a.chunks_exact(d)) {
            for (x, b_row) in a_row.iter().zip(b.chunks_exact(d)) {
                for (o, y) in row.iter_mut().zip(b_row) {
                    *o += x * y;
                }
            }
        }
        out
    }
}

/// Whether `a * inv` is the identity to `1e-8` in the maximum norm.
fn is_inverse(a: &[f64], inv: &[f64], d: usize) -> bool {
    d > 0
        && matmul_row_major(a, inv, d)
            .iter()
            .enumerate()
            .all(|(k, x)| (x - if k % (d + 1) == 0 { 1.0 } else { 0.0 }).abs() < 1e-8)
}

/// Options controlling `stanc3` MIR lifting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LiftOptions {
    /// When `true`, peel a leading affine change of variables `u = A * z + b` (Pass 0)
    /// so the rest of `log_prob` executes in sparse `u`-coordinates.
    pub peel_leading_affine: bool,
}

/// Lifting report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LiftReport {
    /// Level reached.
    pub level: LiftLevel,
    /// Why the model fell back to L0.
    pub l0_reason: Option<String>,
    /// `target +=` statements.
    pub statements: Vec<StatementLift>,
    /// Variables declared `DataOnly`.
    pub data_only: Vec<String>,
    /// Variables declared `AutoDiffable`.
    pub autodiffable: Vec<String>,
    /// Data integer arrays used as multi-indices (plate index arrays such as `id`).
    pub index_arrays: Vec<String>,
    /// Distributions used outside the L2 whitelist.
    pub unsupported_distributions: Vec<String>,
    /// `true` if `log_sum_exp` or `log_mix` was evaluated in `log_prob`.
    #[serde(default)]
    pub has_log_sum_exp: bool,
    /// `--info` metadata, if supplied.
    pub info: Option<StanInfo>,
}

/// Raw uncollapsed-GP likelihood candidate captured during symbolic MIR execution
/// (`f = alpha * (cholesky_decompose(R(u)) * z_gp)`, `y | f ~ Normal(mu(u) + f, sigma(u))`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawUncollapsedGp {
    /// Number of GP observations `N`.
    pub n_obs: usize,
    /// Constrained slots of the latent standard-normal vector `z_gp` (len `N`).
    pub z_slots: Vec<usize>,
    /// Row-major `N x N` symmetric nonnegative squared-distance matrix (`diag == 0`).
    pub sq_dist: Vec<f64>,
    /// Per-diagonal additive nugget/jitter `jitter_i >= 0` (len `N`).
    pub diag_jitter: Vec<f64>,
    /// Base kernel multiplier `R_scale(u)` in constrained slots.
    pub r_scale: Expr,
    /// Kernel rate `r_rate(u)` in constrained slots (`R_{ij} = r_scale * exp(r_rate * sq_dist_{ij}) + jitter_i * delta_{ij}`).
    pub r_rate: Expr,
    /// Outer factor multiplier `alpha(u)` in `A(u) = alpha(u) * chol(R(u))`.
    pub alpha: Expr,
    /// Residual offset `r_0(u) = y - mu(u)` (len `N`) in constrained slots (independent of `z_slots`).
    pub residual_offset: Vec<Expr>,
    /// Observation noise variance `sigma(u)^2` in constrained slots.
    pub sigma2: Expr,
    /// `true` iff the likelihood statement was a full `normal_lpdf` (not quadratic-only `dot_self`).
    pub includes_normal_norm: bool,
    /// Factor index in `FactorGraph` of the `OpaqueLeaf` emitted for this GP likelihood.
    pub opaque_factor_idx: usize,
}

/// Lifted model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiftedModel {
    /// The factor graph (plates detected).
    pub graph: FactorGraph,
    /// Report.
    pub report: LiftReport,
    /// Parameter bindings in Stan order.
    pub parameters: Vec<ParamBinding>,
    /// Peeled leading affine transform `u = A * z + b`, if Pass 0 fired.
    #[serde(default)]
    pub affine_peel: Option<AffinePeel>,
    /// Uncollapsed-GP likelihood candidates captured during symbolic MIR execution.
    #[serde(default)]
    pub uncollapsed_gps: Vec<RawUncollapsedGp>,
}

/// Lift a Stan model from its `--debug-mir` text, optional `--info` JSON, and Stan JSON data.
///
/// # Errors
/// Returns [`IrError::Parse`] for malformed inputs, [`IrError::Data`] for missing or
/// ill-shaped data, and [`IrError::UnsupportedMir`] if `prepare_data` cannot be
/// interpreted. Unsupported `log_prob` constructs and parameter transforms never error:
/// they lower the lifting level (L1 opaque leaves, or the L0 fallback).
pub fn lift_stan_mir(mir: &str, info: Option<&str>, data_json: &str) -> IrResult<LiftedModel> {
    lift_stan_mir_with_options(mir, info, data_json, LiftOptions::default())
}

/// Lift a Stan model with explicit [`LiftOptions`] (e.g., enabling Pass 0 affine peeling).
///
/// # Errors
/// Same as [`lift_stan_mir`].
pub fn lift_stan_mir_with_options(
    mir: &str,
    info: Option<&str>,
    data_json: &str,
    options: LiftOptions,
) -> IrResult<LiftedModel> {
    Prepared::new(mir, data_json)?.into_lift_with_options(info, options)
}

fn lift_exec_with_options(
    mut ex: Exec,
    params: &[ParamDecl],
    log_prob: &Sexp,
    info: Option<&str>,
    options: LiftOptions,
) -> IrResult<LiftedModel> {
    let info = info.map(parse_info).transpose()?;
    ex.peel_enabled = options.peel_leading_affine;
    let typed = ex.bind_parameters(params);
    let mut l0_reason = typed.as_ref().err().map(ToString::to_string);
    if l0_reason.is_none()
        && let Err(e) = ex.exec_log_prob(log_prob)
    {
        l0_reason = Some(e.to_string());
    }
    let mut report = LiftReport {
        level: LiftLevel::L2,
        l0_reason: None,
        statements: std::mem::take(&mut ex.statements),
        data_only: ex.data_only.iter().cloned().collect(),
        autodiffable: ex.autodiffable.iter().cloned().collect(),
        index_arrays: ex.index_arrays.iter().cloned().collect(),
        unsupported_distributions: ex.unsupported_dists.iter().cloned().collect(),
        has_log_sum_exp: ex.has_log_sum_exp,
        info: info.clone(),
    };
    if let Some(info) = &info {
        for d in &info.distributions {
            let base = d
                .trim_end_matches("_lupdf")
                .trim_end_matches("_lpdf")
                .trim_end_matches("_lupmf")
                .trim_end_matches("_lpmf");
            if !WHITELIST.contains(&base)
                && !report.unsupported_distributions.contains(&base.to_string())
            {
                report.unsupported_distributions.push(base.to_string());
            }
        }
    }
    let affine_peel = ex.affine_peel.take();
    let (mut graph, parameters, affine_peel, uncollapsed_gps) = if let Some(reason) = l0_reason {
        report.level = LiftLevel::L0;
        report.l0_reason = Some(reason);
        report.statements.clear();
        let (mut g, bindings) = ex.l0_blocks(params)?;
        let all: Vec<Expr> = (0..g.n_slots()).map(Expr::Slot).collect();
        g.add_factor(
            "log_prob",
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: "Stan log_prob (L0 opaque fallback)".into(),
                handle: None,
            }),
            &all,
        )?;
        (g, bindings, None, Vec::new())
    } else {
        if ex.graph.has_opaque() {
            report.level = LiftLevel::L1;
        }
        (
            std::mem::take(&mut ex.graph),
            std::mem::take(&mut ex.bindings),
            affine_peel,
            std::mem::take(&mut ex.uncollapsed_gps),
        )
    };
    graph.detect_plates();
    Ok(LiftedModel {
        graph,
        report,
        parameters,
        affine_peel,
        uncollapsed_gps,
    })
}

/// Unconstrained and constrained types and the transform of one parameter, in that order after
/// the name: `(name, constrained type, unconstrained type, transform)`.
type ParamDecl = (String, Sexp, Sexp, Sexp);

/// A parsed program after `prepare_data` has run, reusable across structural lifting and
/// density lowering without re-parsing MIR text or JSON data.
#[derive(Clone, Debug)]
pub(crate) struct Prepared {
    data_scope: Scope,
    user_fns: BTreeMap<String, UserFnEntry>,
    data_only: BTreeSet<String>,
    index_arrays: BTreeSet<String>,
    has_log_sum_exp: bool,
    budget: usize,
    params: Vec<ParamDecl>,
    log_prob: Sexp,
}

impl Prepared {
    pub(crate) fn new(mir: &str, data_json: &str) -> IrResult<Self> {
        let prog = Sexp::parse(mir)?.strip_meta();
        let data: Json = serde_json::from_str(data_json).map_err(|e| IrError::Parse {
            offset: e.column(),
            message: e.to_string(),
        })?;
        let section = |name: &str| -> Option<&Sexp> {
            prog.list()?
                .iter()
                .find(|s| s.head() == Some(name))
                .and_then(|s| s.list()?.get(1))
        };
        let input_vars = section("input_vars").ok_or_else(|| unsupported("missing input_vars"))?;
        let prepare = section("prepare_data").ok_or_else(|| unsupported("missing prepare_data"))?;
        let log_prob = section("log_prob").ok_or_else(|| unsupported("missing log_prob"))?;
        let outputs = section("output_vars").ok_or_else(|| unsupported("missing output_vars"))?;

        let mut ex = Exec::new();
        // User-defined functions.
        if let Some(fns) = section("functions_block") {
            parse_functions_block(fns, &mut ex.user_fns);
        }
        // Input declarations.
        for v in input_vars.list().unwrap_or(&[]) {
            let l = v.list().unwrap_or(&[]);
            if let (Some(name), Some(ty)) = (l.first().and_then(Sexp::atom), l.get(2)) {
                ex.inputs.insert(name.to_string(), ty.clone());
            }
        }
        ex.data = Some(data);
        ex.mode = Mode::Data;
        for s in prepare.list().unwrap_or(&[]) {
            ex.exec(s)?;
        }
        for name in ex.scopes[0].keys() {
            ex.data_only.insert(name.clone());
        }
        // Parameters.
        let mut params = Vec::new();
        for v in outputs.list().unwrap_or(&[]) {
            let l = v.list().unwrap_or(&[]);
            let (Some(name), Some(fields)) = (l.first().and_then(Sexp::atom), l.get(2)) else {
                continue;
            };
            if fields.field("out_block").and_then(Sexp::atom) != Some("Parameters") {
                continue;
            }
            params.push((
                name.to_string(),
                fields
                    .field("out_constrained_st")
                    .cloned()
                    .unwrap_or(Sexp::Atom("SReal".into())),
                fields
                    .field("out_unconstrained_st")
                    .cloned()
                    .unwrap_or(Sexp::Atom("SReal".into())),
                fields
                    .field("out_trans")
                    .cloned()
                    .unwrap_or(Sexp::Atom("Identity".into())),
            ));
        }
        let data_scope = ex.scopes.into_iter().next().unwrap_or_default();
        Ok(Self {
            data_scope,
            user_fns: ex.user_fns,
            data_only: ex.data_only,
            index_arrays: ex.index_arrays,
            has_log_sum_exp: ex.has_log_sum_exp,
            budget: ex.budget,
            params,
            log_prob: log_prob.clone(),
        })
    }

    fn into_exec(self) -> (Exec, Vec<ParamDecl>, Sexp) {
        let mut ex = Exec::new();
        ex.scopes[0] = self.data_scope;
        ex.user_fns = self.user_fns;
        ex.data_only = self.data_only;
        ex.index_arrays = self.index_arrays;
        ex.has_log_sum_exp = self.has_log_sum_exp;
        ex.budget = self.budget;
        (ex, self.params, self.log_prob)
    }

    fn to_exec(&self) -> Exec {
        let mut ex = Exec::new();
        ex.scopes[0].clone_from(&self.data_scope);
        ex.user_fns.clone_from(&self.user_fns);
        ex.data_only.clone_from(&self.data_only);
        ex.index_arrays.clone_from(&self.index_arrays);
        ex.has_log_sum_exp = self.has_log_sum_exp;
        ex.budget = self.budget;
        ex
    }

    pub(crate) fn lift_with_options(
        &self,
        info: Option<&str>,
        options: LiftOptions,
    ) -> IrResult<LiftedModel> {
        lift_exec_with_options(self.to_exec(), &self.params, &self.log_prob, info, options)
    }

    pub(crate) fn into_lift_with_options(
        self,
        info: Option<&str>,
        options: LiftOptions,
    ) -> IrResult<LiftedModel> {
        let (ex, params, log_prob) = self.into_exec();
        lift_exec_with_options(ex, &params, &log_prob, info, options)
    }

    pub(crate) fn into_density(self) -> Result<CompiledDensity, String> {
        let lift = || -> IrResult<DensityBuilder> {
            let (mut ex, params, log_prob) = self.into_exec();
            ex.density_only = true;
            ex.bind_parameters(&params)?;
            ex.exec_log_prob(&log_prob)?;
            ex.density
                .take()
                .ok_or_else(|| unsupported("a model without parameters"))
        };
        lift().map_err(|e| e.to_string())?.finish()
    }

    pub(crate) fn lift_density_peeled(
        &self,
        expected_peel: &AffinePeel,
    ) -> Result<CompiledDensity, String> {
        let lift = || -> IrResult<DensityBuilder> {
            let mut ex = self.to_exec();
            ex.density_only = true;
            ex.peel_enabled = true;
            ex.expected_peel = Some(expected_peel.clone());
            ex.bind_parameters(&self.params)?;
            ex.exec_log_prob(&self.log_prob)?;
            if ex.affine_peel.as_ref() != Some(expected_peel) {
                return Err(unsupported(
                    "peeled density affine map did not match structural peel",
                ));
            }
            ex.density
                .take()
                .ok_or_else(|| unsupported("a model without parameters"))
        };
        lift().map_err(|e| e.to_string())?.finish()
    }
}

const WHITELIST: [&str; 31] = [
    "bernoulli",
    "normal",
    "std_normal",
    "student_t",
    "wiener",
    "bernoulli_logit",
    "poisson",
    "poisson_log",
    "poisson_log_glm",
    "neg_binomial_2_log",
    "neg_binomial_2_log_glm",
    "gamma",
    "beta",
    "dirichlet",
    "ordered_logistic",
    "multi_normal_prec",
    "multi_normal_cholesky",
    "lkj_corr_cholesky",
    "cauchy",
    "lognormal",
    "inv_gamma",
    "exponential",
    "normal_id_glm",
    "bernoulli_logit_glm",
    "categorical",
    "categorical_logit",
    "multinomial",
    "multinomial_logit",
    "binomial",
    "binomial_logit",
    "ordered_probit",
];

// =======================================================================================
// Executor
// =======================================================================================

#[derive(Clone, Debug)]
struct GpKernelSym {
    n_obs: usize,
    sq_dist: Vec<f64>,
    diag_jitter: Vec<f64>,
    r_scale: Expr,
    r_rate: Expr,
    slots: Vec<usize>,
}

#[derive(Clone, Debug)]
enum GpVal {
    /// `scale * cholesky_decompose(R(u))` (`N x N`).
    CholFactor {
        kernel: Box<GpKernelSym>,
        scale: Expr,
        slots: Vec<usize>,
    },
    /// `offset + sign * scale * (cholesky_decompose(R(u)) * z_gp)` (`N`-vector).
    LatentVec {
        kernel: Box<GpKernelSym>,
        scale: Expr,
        sign: f64,
        z_slots: Vec<usize>,
        offset: Vec<Expr>,
        slots: Vec<usize>,
    },
    /// `coeff * dot_self(offset + sign * scale * (L_R * z_gp))` (scalar).
    QuadForm {
        kernel: Box<GpKernelSym>,
        scale: Expr,
        sign: f64,
        z_slots: Vec<usize>,
        offset: Vec<Expr>,
        coeff: Expr,
        slots: Vec<usize>,
    },
}

impl GpVal {
    fn slots(&self) -> &[usize] {
        match self {
            Self::CholFactor { slots, .. }
            | Self::LatentVec { slots, .. }
            | Self::QuadForm { slots, .. } => slots,
        }
    }
}

#[derive(Clone, Debug)]
enum Val {
    T(Tensor),
    /// Recognized symbolic GP intermediate (non-density mode only; degrades cleanly to opaque
    /// dependencies if consumed by any unsupported operation).
    Gp(GpVal),
    /// Value not representable symbolically; carries its slot dependencies.
    Opaque(Vec<usize>),
}

/// A program variable: its symbolic value plus the lazily computed slots it depends on.
#[derive(Clone, Debug)]
struct Variable {
    val: Val,
    slots: OnceCell<Vec<usize>>,
}

impl From<Val> for Variable {
    fn from(val: Val) -> Self {
        Self {
            val,
            slots: OnceCell::new(),
        }
    }
}

impl Variable {
    fn slots(&self) -> &[usize] {
        match &self.val {
            Val::T(t) => self.slots.get_or_init(|| t.slots()),
            Val::Gp(g) => g.slots(),
            Val::Opaque(d) => d,
        }
    }
}

type Scope = BTreeMap<String, Variable>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Data,
    Model,
}

#[derive(Clone, Debug)]
struct UserFn {
    args: Vec<String>,
    body: Vec<Sexp>,
    may_touch_target: bool,
}

#[derive(Clone, Debug)]
enum UserFnEntry {
    Unique(UserFn),
    /// Multiple definitions share the same name (Stan overloading); treat conservatively as
    /// opaque because we do not perform full type-signature resolution.
    Ambiguous {
        may_touch_target: bool,
    },
}

fn sexp_syntactic_may_touch_target(s: &Sexp) -> bool {
    let mut stack = vec![s];
    while let Some(cur) = stack.pop() {
        let Some(l) = cur.list() else { continue };
        match cur.head() {
            Some("TargetPE") => return true,
            Some("FunApp" | "NRFunApp") => {
                if let Some(f) = l.get(1) {
                    match f.head() {
                        Some("UserDefined") => {
                            if f.list()
                                .and_then(|x| x.get(1))
                                .and_then(Sexp::atom)
                                .is_some_and(|n| n.ends_with("_lp"))
                            {
                                return true;
                            }
                        }
                        Some("StanLib") => {
                            if matches!(
                                f.list().and_then(|x| x.get(1)).and_then(Sexp::atom),
                                Some("reject" | "fatal_error")
                            ) {
                                return true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        stack.extend(l.iter());
    }
    false
}

fn parse_functions_block(fns: &Sexp, out: &mut BTreeMap<String, UserFnEntry>) {
    for fdef in fns.list().unwrap_or(&[]) {
        let Some(name) = fdef.field("fdname").and_then(Sexp::atom) else {
            continue;
        };
        let args: Vec<String> = fdef
            .field("fdargs")
            .and_then(Sexp::list)
            .unwrap_or(&[])
            .iter()
            .filter_map(|a| a.list().and_then(|al| al.get(1)).and_then(Sexp::atom))
            .map(String::from)
            .collect();
        let Some(raw_body) = fdef.field("fdbody") else {
            continue;
        };
        let unwrapped = match raw_body {
            Sexp::Atom(a) if a == "None" => continue,
            Sexp::List(l) if l.is_empty() => continue,
            Sexp::List(l) if l.len() == 2 && l[0].atom() == Some("Some") => &l[1],
            Sexp::List(l)
                if l.len() == 1
                    && l[0].head().is_some_and(|h| {
                        matches!(
                            h,
                            "Block" | "SList" | "Return" | "Decl" | "For" | "IfElse" | "Assignment"
                        )
                    }) =>
            {
                &l[0]
            }
            other => other,
        };
        let body = match unwrapped.head() {
            Some("Block" | "SList") => unwrapped
                .list()
                .and_then(|l| l.get(1))
                .and_then(Sexp::list)
                .unwrap_or(&[])
                .to_vec(),
            _ => vec![unwrapped.clone()],
        };
        let this_touches =
            name.ends_with("_lp") || body.iter().any(sexp_syntactic_may_touch_target);
        match out.get_mut(name) {
            Some(UserFnEntry::Ambiguous { may_touch_target }) => {
                *may_touch_target |= this_touches;
            }
            Some(UserFnEntry::Unique(existing)) => {
                let prev = existing.may_touch_target;
                out.insert(
                    name.to_string(),
                    UserFnEntry::Ambiguous {
                        may_touch_target: prev || this_touches,
                    },
                );
            }
            None => {
                out.insert(
                    name.to_string(),
                    UserFnEntry::Unique(UserFn {
                        args,
                        body,
                        may_touch_target: this_touches,
                    }),
                );
            }
        }
    }
}

/// Invert a row-major `d x d` matrix via blocked partial-pivoting LU (`faer`, `Par::Seq`)
/// when the `faer` feature is enabled, or scalar Gauss-Jordan with partial pivoting otherwise.
/// Returns `(matrix_a_inv, log_abs_det_a)` iff `||A * A_inv - I||_inf < 1e-8` and finite.
fn invert_matrix_row_major(a: &[f64], d: usize) -> Option<(Vec<f64>, f64)> {
    if a.len() != d * d || d == 0 || a.iter().any(|x| !x.is_finite()) {
        return None;
    }
    #[cfg(feature = "faer")]
    {
        invert_matrix_row_major_faer(a, d)
    }
    #[cfg(not(feature = "faer"))]
    {
        invert_matrix_row_major_scalar(a, d)
    }
}

#[cfg(feature = "faer")]
fn invert_matrix_row_major_faer(a: &[f64], d: usize) -> Option<(Vec<f64>, f64)> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::lu::partial_pivoting::{factor, inverse};
    use faer::{MatMut, MatRef, Par, Spec};

    // Row-major `A` is column-major `A^T`. Factoring and inverting `A^T` directly in
    // column-major storage yields `(A^T)^{-1} = (A^{-1})^T` in column-major order, which is
    // row-major `A^{-1}` with zero input/output transposes and `|det(A^T)| = |det(A)|`.
    let mut lu_buf = a.to_vec();
    let mut perm_fwd = vec![0usize; d];
    let mut perm_bwd = vec![0usize; d];

    let factor_req = factor::lu_in_place_scratch::<usize, f64>(d, d, Par::Seq, Spec::default());
    let inv_req = inverse::inverse_scratch::<usize, f64>(d, Par::Seq);
    let mut scratch = MemBuffer::new(factor_req.or(inv_req));

    let (_, row_perm) = factor::lu_in_place(
        MatMut::from_column_major_slice_mut(&mut lu_buf, d, d),
        &mut perm_fwd,
        &mut perm_bwd,
        Par::Seq,
        MemStack::new(&mut scratch),
        Spec::default(),
    );

    // `P * A^T = L * U` with `L` unit lower triangular and `|det P| = 1`, so
    // `ln |det A| = ln |det A^T| = sum_i ln |U_ii|`.
    let mut log_abs_det = 0.0_f64;
    for i in 0..d {
        let diag = lu_buf[i * d + i].abs();
        if !diag.is_finite() || diag == 0.0 {
            return None;
        }
        log_abs_det += diag.ln();
    }
    if !log_abs_det.is_finite() {
        return None;
    }

    let mut inv = vec![0.0; d * d];
    let lu_ref = MatRef::from_column_major_slice(&lu_buf, d, d);
    inverse::inverse(
        MatMut::from_column_major_slice_mut(&mut inv, d, d),
        lu_ref,
        lu_ref,
        row_perm,
        Par::Seq,
        MemStack::new(&mut scratch),
    );

    if inv.iter().any(|x| !x.is_finite()) {
        return None;
    }
    is_inverse(a, &inv, d).then_some((inv, log_abs_det))
}

#[cfg(not(feature = "faer"))]
fn invert_matrix_row_major_scalar(a: &[f64], d: usize) -> Option<(Vec<f64>, f64)> {
    let mut aug = vec![0.0; d * 2 * d];
    for i in 0..d {
        for j in 0..d {
            aug[i * 2 * d + j] = a[i * d + j];
        }
        aug[i * 2 * d + d + i] = 1.0;
    }
    let mut log_abs_det = 0.0;
    for col in 0..d {
        let mut piv_row = col;
        let mut piv_abs = aug[col * 2 * d + col].abs();
        for r in (col + 1)..d {
            let v = aug[r * 2 * d + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs == 0.0 {
            return None;
        }
        if piv_row != col {
            for k in 0..(2 * d) {
                aug.swap(col * 2 * d + k, piv_row * 2 * d + k);
            }
        }
        let piv = aug[col * 2 * d + col];
        log_abs_det += piv.abs().ln();
        for k in col..(2 * d) {
            aug[col * 2 * d + k] /= piv;
        }
        for r in 0..d {
            if r == col {
                continue;
            }
            let factor = aug[r * 2 * d + col];
            if factor == 0.0 {
                continue;
            }
            for k in col..(2 * d) {
                aug[r * 2 * d + k] -= factor * aug[col * 2 * d + k];
            }
        }
    }
    let mut inv = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let v = aug[i * 2 * d + d + j];
            if !v.is_finite() {
                return None;
            }
            inv[i * d + j] = v;
        }
    }
    (log_abs_det.is_finite() && is_inverse(a, &inv, d)).then_some((inv, log_abs_det))
}

fn sexp_uses_var(s: &Sexp, name: &str) -> bool {
    let mut stack = vec![s];
    while let Some(x) = stack.pop() {
        if let Some(l) = x.list() {
            if l.len() == 2
                && (l[0].atom() == Some("Var") || l[0].atom() == Some("LVariable"))
                && l[1].atom() == Some(name)
            {
                return true;
            }
            stack.extend(l.iter());
        }
    }
    false
}

fn stmt_slices_use_var(rest: &[Sexp], outer: &[&[Sexp]], name: &str) -> bool {
    rest.iter().any(|s| sexp_uses_var(s, name))
        || outer
            .iter()
            .any(|sl| sl.iter().any(|s| sexp_uses_var(s, name)))
}

struct Exec {
    /// Lower for evaluation ([`lift_density`]) instead of structure.
    density_only: bool,
    /// Receives every factor and value of a density lift, once the parameters are known.
    density: Option<DensityBuilder>,
    /// Number of factors added to [`Self::density`] in [`Self::density_only`] mode.
    density_factors: usize,
    /// Simplex values and their log probabilities before exponentiation, for
    /// Dirichlet priors even when a probability would underflow.
    simplex_logs: Vec<(Vec<Expr>, Vec<Expr>)>,
    scopes: Vec<Scope>,
    inputs: BTreeMap<String, Sexp>,
    user_fns: BTreeMap<String, UserFnEntry>,
    return_val: Option<Tensor>,
    data: Option<Json>,
    mode: Mode,
    graph: FactorGraph,
    bindings: Vec<ParamBinding>,
    param_vals: BTreeMap<String, Tensor>,
    statements: Vec<StatementLift>,
    data_only: BTreeSet<String>,
    autodiffable: BTreeSet<String>,
    index_arrays: BTreeSet<String>,
    unsupported_dists: BTreeSet<String>,
    has_log_sum_exp: bool,
    in_user_fn: bool,
    in_target_expr: bool,
    peel_enabled: bool,
    affine_peel: Option<AffinePeel>,
    /// Pre-verified peel from the structural pass; when present, `try_peel_affine` verifies
    /// `(dim, peeled_var, matrix_a, shift_b)` in `O(d^2)` and reuses `matrix_a_inv` and
    /// `log_abs_det_a` instead of re-inverting `A`.
    expected_peel: Option<AffinePeel>,
    uncollapsed_gps: Vec<RawUncollapsedGp>,
    budget: usize,
    /// Set while a `for` loop is being unrolled in [`Mode::Model`].
    unrolling: Option<LoopCarried>,
}

/// Symbolic operations allowed for evaluating the data program.
const DATA_OP_BUDGET: usize = 50_000_000;

/// Symbolic operations allowed per top-level `log_prob` statement. A statement that runs out
/// is lowered to an opaque leaf; later statements start with a fresh budget.
const STATEMENT_OP_BUDGET: usize = 5_000_000;

/// Largest expression tree a lifted value may have.
const EXPR_NODE_LIMIT: usize = 65_536;

/// Maximum AST depth allowed for a symbolic expression before tripping the circuit breaker
/// (prevents stack overflow on long scalar accumulators such as `for (i in 1:30000) a += x;`).
const MAX_EXPR_DEPTH: usize = 512;

/// Largest expression tree a loop-carried value may grow to. Unrolling `x[t] = f(x[t-1])`
/// grows the tree of `x[t]` with every iteration (exponentially when `f` reads `x[t-1]` more
/// than once), and no structural pass can use such a chain.
const RECURRENCE_NODE_LIMIT: usize = 512;

/// Variables of the outermost `for` loop being unrolled that feed back into themselves.
#[derive(Debug, Default)]
struct LoopCarried {
    /// Loop-carried variables other than pure accumulators.
    recurrent: BTreeSet<String>,
    /// Variables only ever updated as `x = x + e` with `e` independent of `x`. Their trees
    /// grow by one summand per update; the value counts the updates so far.
    accumulators: BTreeMap<String, usize>,
}

impl LoopCarried {
    /// Find the assignment cycles of a loop body.
    fn of(body: &Sexp) -> Self {
        let mut edges: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        let mut additive: BTreeMap<&str, bool> = BTreeMap::new();
        for (name, rhs) in assignments(body) {
            edges.entry(name).or_default().extend(vars_read(rhs));
            *additive.entry(name).or_insert(true) &= is_accumulation(name, rhs);
        }
        let mut out = Self::default();
        for &name in edges.keys() {
            let mut seen = BTreeSet::new();
            let mut stack = vec![name];
            while let Some(v) = stack.pop() {
                for &r in edges.get(v).into_iter().flatten() {
                    if edges.contains_key(r) && seen.insert(r) {
                        stack.push(r);
                    }
                }
            }
            if !seen.contains(name) {
                continue;
            }
            // `x` accumulates if its only cycle is its own `x = x + e`.
            let feeds_back = edges[name]
                .iter()
                .any(|&r| r != name && edges.contains_key(r) && reaches(&edges, r, name));
            if additive[name] && !feeds_back {
                out.accumulators.insert(name.to_string(), 0);
            } else {
                out.recurrent.insert(name.to_string());
            }
        }
        out
    }
}

fn reaches(edges: &BTreeMap<&str, BTreeSet<&str>>, from: &str, to: &str) -> bool {
    let mut seen = BTreeSet::from([from]);
    let mut stack = vec![from];
    while let Some(v) = stack.pop() {
        if v == to {
            return true;
        }
        for &r in edges.get(v).into_iter().flatten() {
            if seen.insert(r) {
                stack.push(r);
            }
        }
    }
    false
}

/// `(variable, right-hand side)` of every assignment and initialized declaration in `s`.
fn assignments(s: &Sexp) -> Vec<(&str, &Sexp)> {
    let mut out = Vec::new();
    let mut stack = vec![s];
    while let Some(x) = stack.pop() {
        let Some(l) = x.list() else { continue };
        match x.head() {
            Some("Assignment") => {
                let name = l
                    .get(1)
                    .and_then(Sexp::list)
                    .and_then(<[Sexp]>::first)
                    .filter(|t| t.head() == Some("LVariable"))
                    .and_then(|t| t.list()?.get(1)?.atom());
                if let (Some(name), Some(rhs)) = (name, l.last()) {
                    out.push((name, rhs));
                }
            }
            Some("Decl") => {
                let init = x
                    .field("initialize")
                    .filter(|i| i.head() == Some("Assign"))
                    .and_then(|i| i.list()?.get(1));
                if let (Some(name), Some(rhs)) = (x.field("decl_id").and_then(Sexp::atom), init) {
                    out.push((name, rhs));
                }
            }
            _ => stack.extend(l),
        }
    }
    out
}

fn vars_read(e: &Sexp) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    let mut stack = vec![e];
    while let Some(x) = stack.pop() {
        if let Some(l) = x.list() {
            if let [Sexp::Atom(tag), Sexp::Atom(name)] = l
                && tag == "Var"
            {
                out.insert(name.as_str());
            }
            stack.extend(l);
        }
    }
    out
}

/// Whether `rhs` is `name + e` (in any order) with `e` independent of `name`.
fn is_accumulation(name: &str, rhs: &Sexp) -> bool {
    let mut summands = Vec::new();
    additive_summands(rhs, false, &mut summands);
    let mut reads = summands.iter().filter(|(_, t)| sexp_uses_var(t, name));
    let own = reads.next().is_some_and(|(negated, t)| {
        !negated
            && match t.head() {
                Some("Var") => true,
                Some("Indexed") => t
                    .list()
                    .is_some_and(|l| l.iter().skip(2).all(|i| !sexp_uses_var(i, name))),
                _ => false,
            }
    });
    own && reads.next().is_none()
}

impl Exec {
    fn new() -> Self {
        Self {
            density_only: false,
            density: None,
            density_factors: 0,
            simplex_logs: Vec::new(),
            scopes: vec![BTreeMap::new()],
            inputs: BTreeMap::new(),
            user_fns: BTreeMap::new(),
            return_val: None,
            data: None,
            mode: Mode::Data,
            graph: FactorGraph::new(),
            bindings: Vec::new(),
            param_vals: BTreeMap::new(),
            statements: Vec::new(),
            data_only: BTreeSet::new(),
            autodiffable: BTreeSet::new(),
            index_arrays: BTreeSet::new(),
            unsupported_dists: BTreeSet::new(),
            has_log_sum_exp: false,
            in_user_fn: false,
            in_target_expr: false,
            peel_enabled: false,
            affine_peel: None,
            expected_peel: None,
            uncollapsed_gps: Vec::new(),
            budget: DATA_OP_BUDGET,
            unrolling: None,
        }
    }

    fn exec_log_prob(&mut self, log_prob: &Sexp) -> IrResult<()> {
        self.mode = Mode::Model;
        self.scopes.push(BTreeMap::new());
        self.exec_log_prob_stmts(log_prob.list().unwrap_or(&[]), &[])
    }

    fn n_factors(&self) -> usize {
        if self.density_only {
            self.density_factors
        } else {
            self.graph.factors().len()
        }
    }

    /// Add a factor to the graph, or to the density of a density lift. The latter has no place
    /// for opaque leaves: they fail with their reason.
    fn add_factor(&mut self, label: String, kind: FactorKind, args: &[Expr]) -> IrResult<()> {
        if !self.density_only {
            return self.graph.add_factor(label, kind, args).map(|_| ());
        }
        if let FactorKind::OpaqueLeaf(spec) = &kind {
            return Err(unsupported(spec.name.clone()));
        }
        self.builder()?
            .add_factor(&kind, args)
            .map_err(|e| unsupported(format!("factor `{label}`: {e}")))?;
        self.density_factors += 1;
        Ok(())
    }

    fn tick(&mut self, n: usize) -> IrResult<()> {
        if n > self.budget {
            self.budget = 0;
            return Err(unsupported("unrolled program exceeds the operation budget"));
        }
        self.budget -= n;
        Ok(())
    }

    /// Unroll `for (var in lo:hi) body`.
    ///
    /// If a `log_prob` loop runs out of budget, the iterations lifted so far stay valid and
    /// the rest is havocked: every variable the body assigns becomes opaque, and if the body
    /// contributes to the target one opaque leaf stands for the remaining contributions.
    fn exec_for(&mut self, var: &str, lo: i64, hi: i64, body: &Sexp) -> IrResult<()> {
        let outermost = self.mode == Mode::Model && self.unrolling.is_none();
        if outermost {
            self.unrolling = Some(LoopCarried::of(body));
        }
        let mut result = Ok(());
        for k in lo..=hi {
            if self.return_val.is_some() {
                break;
            }
            self.scopes.push(Scope::new());
            #[allow(clippy::cast_precision_loss)]
            self.declare(var, Val::T(Tensor::scalar(Expr::Const(k as f64), true)));
            result = self.exec(body);
            self.scopes.pop();
            if result.is_ok() && self.budget == 0 {
                result = Err(unsupported("unrolled loop exceeds the operation budget"));
            }
            if result.is_err() {
                break;
            }
        }
        if outermost {
            self.unrolling = None;
            if self.budget == 0
                && !self.in_user_fn
                && !self.density_only
                && let Err(err) = &result
            {
                return self.havoc_loop(body, &err.to_string());
            }
        }
        result
    }

    /// Transitively test whether `s` may touch `target` (including via `_lp` / unknown /
    /// ambiguous user-defined functions or `reject` / `fatal_error`).
    fn stmt_may_touch_target(&self, s: &Sexp, visited_fns: &mut BTreeSet<String>) -> bool {
        let mut stack = vec![s];
        while let Some(cur) = stack.pop() {
            let Some(l) = cur.list() else { continue };
            match cur.head() {
                Some("TargetPE") => return true,
                Some("FunApp" | "NRFunApp") => {
                    if let Some(f) = l.get(1) {
                        match f.head() {
                            Some("UserDefined") => {
                                let Some(name) =
                                    f.list().and_then(|x| x.get(1)).and_then(Sexp::atom)
                                else {
                                    return true;
                                };
                                if name.ends_with("_lp") {
                                    return true;
                                }
                                if visited_fns.insert(name.to_string()) {
                                    match self.user_fns.get(name) {
                                        None | Some(UserFnEntry::Ambiguous { .. }) => {
                                            return true;
                                        }
                                        Some(UserFnEntry::Unique(uf)) => {
                                            if uf.may_touch_target {
                                                return true;
                                            }
                                            for stmt in &uf.body {
                                                if self.stmt_may_touch_target(stmt, visited_fns) {
                                                    return true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Some("StanLib") => {
                                if matches!(
                                    f.list().and_then(|x| x.get(1)).and_then(Sexp::atom),
                                    Some("reject" | "fatal_error")
                                ) {
                                    return true;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            stack.extend(l.iter());
        }
        false
    }

    /// Transitively test whether `expr` may touch `target` (including via `_lp` / unknown /
    /// ambiguous user-defined functions or `reject` / `fatal_error`).
    fn expr_may_touch_target(&self, expr: &Sexp, visited_fns: &mut BTreeSet<String>) -> bool {
        self.stmt_may_touch_target(expr, visited_fns)
    }

    /// Collect all parameter slots reachable from `e`, falling back to all slots when any
    /// referenced variable cannot be resolved or no slots are found.
    fn opaque_deps_for_expr(&self, e: &Sexp) -> Vec<usize> {
        let mut out = BTreeSet::new();
        let mut incomplete = false;
        let mut stack = vec![e];
        while let Some(x) = stack.pop() {
            if let Some(l) = x.list() {
                if l.len() == 2
                    && l[0].atom() == Some("Var")
                    && let Some(name) = l[1].atom()
                {
                    if let Some(v) = self.variable(name) {
                        out.extend(v.slots().iter().copied());
                    } else {
                        incomplete = true;
                    }
                }
                stack.extend(l.iter());
            }
        }
        if incomplete || out.is_empty() {
            (0..self.graph.n_slots()).collect()
        } else {
            out.into_iter().collect()
        }
    }

    /// If `expr` may touch `target` (directly or transitively via `_lp`, ambiguous, or unknown
    /// user functions, or `reject`/`fatal_error`), emit a conservative `OpaqueLeaf` covering all
    /// reachable parameter slots so Schur certification can never drop hidden side effects.
    fn emit_opaque_target_effect(&mut self, expr: &Sexp, context: &str) -> IrResult<()> {
        if self.mode != Mode::Model {
            return Ok(());
        }
        let mut visited_fns = BTreeSet::new();
        if !self.expr_may_touch_target(expr, &mut visited_fns) {
            return Ok(());
        }
        let slots = self.opaque_deps_for_expr(expr);
        let index = self.statements.len();
        let label = format!("opaque#{index}[{}]", self.n_factors());
        self.add_factor(
            label,
            FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: format!("hidden target effect in {context}"),
                handle: None,
            }),
            &slots.into_iter().map(Expr::Slot).collect::<Vec<_>>(),
        )?;
        if !self.in_user_fn {
            self.statements.push(StatementLift {
                index,
                description: format!("hidden target effect ({context})"),
                factors: 1,
                opaque_reason: Some(format!("potential target side effect in {context}")),
            });
        }
        Ok(())
    }

    fn havoc_loop(&mut self, body: &Sexp, reason: &str) -> IrResult<()> {
        let mut reads = self.deps(body);
        let assigned: BTreeSet<&str> = assignments(body).into_iter().map(|(n, _)| n).collect();
        for name in &assigned {
            if let Some(v) = self.variable(name) {
                reads.extend_from_slice(v.slots());
            }
        }
        reads.sort_unstable();
        reads.dedup();
        for name in assigned {
            if self.variable(name).is_some() {
                self.set(name, Val::Opaque(reads.clone()));
            }
        }
        let mut visited_fns = BTreeSet::new();
        if self.stmt_may_touch_target(body, &mut visited_fns) {
            let index = self.statements.len();
            self.add_factor(
                format!("opaque#{index}"),
                FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                    name: format!("loop: {reason}"),
                    handle: None,
                }),
                &reads.into_iter().map(Expr::Slot).collect::<Vec<_>>(),
            )?;
            self.statements.push(StatementLift {
                index,
                description: "loop remainder".into(),
                factors: 1,
                opaque_reason: Some(reason.to_string()),
            });
        }
        Ok(())
    }

    /// Reject the new value of a loop-carried variable once its expression tree has grown
    /// past what a structural pass can use, so that unrolling a recurrence stays linear.
    fn check_recurrence_growth(&mut self, name: &str, value: Tensor) -> IrResult<Tensor> {
        if self.density_only {
            // Values are already bound; no expression grows with the loop.
            return Ok(value);
        }
        let Some(carried) = &mut self.unrolling else {
            return Ok(value);
        };
        let limit = if let Some(updates) = carried.accumulators.get_mut(name) {
            // Checking at doubling update counts keeps the total cost linear, and checking
            // every 64 updates past MAX_EXPR_DEPTH caps accumulator depth strictly.
            *updates += 1;
            if !updates.is_power_of_two() && (*updates < MAX_EXPR_DEPTH || *updates % 64 != 0) {
                return Ok(value);
            }
            EXPR_NODE_LIMIT
        } else if carried.recurrent.contains(name) {
            RECURRENCE_NODE_LIMIT
        } else {
            return Ok(value);
        };
        if value.data.iter().any(|e| expr_nodes_exceed(e, limit)) {
            return Err(unsupported(format!(
                "loop-carried `{name}` exceeds {limit} expression nodes or depth {MAX_EXPR_DEPTH}"
            )));
        }
        Ok(value)
    }

    fn variable(&self, name: &str) -> Option<&Variable> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn lookup(&self, name: &str) -> Option<&Val> {
        self.variable(name).map(|v| &v.val)
    }

    fn set(&mut self, name: &str, v: Val) {
        for s in self.scopes.iter_mut().rev() {
            if let Some(slot) = s.get_mut(name) {
                *slot = v.into();
                return;
            }
        }
        self.declare(name, v);
    }

    fn declare(&mut self, name: &str, v: Val) {
        if let Some(s) = self.scopes.last_mut() {
            s.insert(name.to_string(), v.into());
        }
    }

    fn lookup_mut(&mut self, name: &str) -> Option<&mut Val> {
        let scope = self.scopes.iter_mut().rev();
        scope
            .into_iter()
            .find_map(|s| s.get_mut(name))
            .map(|v| &mut v.val)
    }

    /// Overwrite elements `pos` of a white-box variable in place.
    fn assign_elements(&mut self, name: &str, pos: &[usize], value: Tensor) -> IrResult<()> {
        if value.numel() != 1 && value.numel() != pos.len() {
            return Err(IrError::Data(format!(
                "size mismatch in indexed assignment to `{name}`"
            )));
        }
        let var = self.scopes.iter_mut().rev().find_map(|s| s.get_mut(name));
        let Some(Variable {
            val: Val::T(t),
            slots,
        }) = var
        else {
            return Err(unsupported(format!("assignment to undeclared `{name}`")));
        };
        slots.take();
        if value.numel() == 1 {
            for &p in pos {
                t.data[p] = value.data[0].clone();
            }
        } else {
            for (&p, v) in pos.iter().zip(value.data) {
                t.data[p] = v;
            }
        }
        Ok(())
    }

    /// Lower `name` to an opaque value over `reads` plus everything it already depended on.
    fn make_opaque(&mut self, name: &str, mut reads: Vec<usize>) {
        if let Some(old) = self.variable(name) {
            reads.extend_from_slice(old.slots());
        }
        reads.sort_unstable();
        reads.dedup();
        self.set(name, Val::Opaque(reads));
    }

    // ------------------------------------------------------------------ types & data

    fn sized_type(&mut self, t: &Sexp) -> IrResult<(Kind, Vec<usize>, bool)> {
        if let Some(a) = t.atom() {
            return match a {
                "SInt" => Ok((Kind::Scalar, vec![], true)),
                "SReal" => Ok((Kind::Scalar, vec![], false)),
                other => Err(unsupported(format!("type {other}"))),
            };
        }
        let l = t.list().unwrap_or(&[]);
        let dim = |ex: &mut Self, e: Option<&Sexp>| -> IrResult<usize> {
            let e = e.ok_or_else(|| unsupported("missing dimension"))?;
            let k = ex.eval(e)?.as_int()?;
            usize::try_from(k).map_err(|_| IrError::Data(format!("negative dimension {k}")))
        };
        match t.head() {
            Some("Sized") => self.sized_type(l.get(1).ok_or_else(|| unsupported("Sized"))?),
            Some("SVector") => Ok((Kind::Vector, vec![dim(self, l.last())?], false)),
            Some("SRowVector") => Ok((Kind::RowVector, vec![dim(self, l.last())?], false)),
            Some("SMatrix") => {
                let r = dim(self, l.get(l.len().saturating_sub(2)))?;
                let c = dim(self, l.last())?;
                Ok((Kind::Matrix, vec![r, c], false))
            }
            Some("SArray") => {
                let (element, inner, int) =
                    self.sized_type(l.get(1).ok_or_else(|| unsupported("SArray"))?)?;
                let n = dim(self, l.get(2))?;
                let mut shape = vec![n];
                shape.extend(inner);
                Ok((element.array_of(), shape, int))
            }
            _ => Err(unsupported(format!("type {}", t.show()))),
        }
    }

    fn json_value(&mut self, name: &str, ty: &Sexp) -> IrResult<Tensor> {
        let (kind, shape, int) = self.sized_type(ty)?;
        let v = self
            .data
            .as_ref()
            .and_then(|d| d.get(name))
            .cloned()
            .ok_or_else(|| IrError::Data(format!("missing data variable `{name}`")))?;
        let mut flat = Vec::new();
        flatten_json(&v, &mut flat, name)?;
        let n: usize = shape.iter().product();
        if flat.len() != n {
            return Err(IrError::Data(format!(
                "`{name}`: expected {n} values, got {}",
                flat.len()
            )));
        }
        if int && flat.iter().any(|x| x.fract().abs() > 0.0) {
            return Err(IrError::Data(format!("`{name}` must be integer")));
        }
        // JSON is row-major; matrices are stored column-major.
        let data = if kind == Kind::Matrix {
            let (r, c) = (shape[0], shape[1]);
            let mut out = vec![0.0; n];
            for i in 0..r {
                for j in 0..c {
                    out[i + r * j] = flat[i * c + j];
                }
            }
            out
        } else {
            flat
        };
        Ok(Tensor {
            kind,
            shape,
            data: data.into_iter().map(Expr::Const).collect(),
            int,
        })
    }

    // ------------------------------------------------------------------ parameters

    fn transform_of(&mut self, tr: &Sexp) -> IrResult<(Option<VarType>, Option<(Sexp, Sexp)>)> {
        // Returns either a native VarType or a (kind, args) substitution request.
        match tr.atom() {
            Some("Identity") => return Ok((Some(VarType::Continuous), None)),
            Some("Ordered") => {
                return Ok((Some(VarType::Constrained(SupportConstraint::Ordered)), None));
            }
            Some("Simplex") => {
                return Ok((Some(VarType::Constrained(SupportConstraint::Simplex)), None));
            }
            Some(other) => return Err(unsupported(format!("transform {other}"))),
            None => {}
        }
        let l = tr.list().unwrap_or(&[]);
        let arg = |i: usize| l.get(i).cloned().unwrap_or(Sexp::Atom("?".into()));
        let konst = |ex: &mut Self, e: &Sexp| -> Option<f64> {
            ex.eval(e)
                .ok()
                .filter(|t| t.numel() == 1)
                .and_then(|t| t.as_const().ok())
        };
        match tr.head() {
            Some("Lower") => match konst(self, &arg(1)) {
                Some(lo) => Ok((
                    Some(VarType::Constrained(SupportConstraint::LowerBound(lo))),
                    None,
                )),
                None => Ok((
                    None,
                    Some((Sexp::Atom("Lower".into()), Sexp::List(vec![arg(1)]))),
                )),
            },
            Some("Upper") => match konst(self, &arg(1)) {
                Some(hi) => Ok((
                    Some(VarType::Constrained(SupportConstraint::UpperBound(hi))),
                    None,
                )),
                None => Ok((
                    None,
                    Some((Sexp::Atom("Upper".into()), Sexp::List(vec![arg(1)]))),
                )),
            },
            Some("LowerUpper") => match (konst(self, &arg(1)), konst(self, &arg(2))) {
                (Some(lo), Some(hi)) => Ok((
                    Some(VarType::Constrained(SupportConstraint::Bounded { lo, hi })),
                    None,
                )),
                _ => Ok((
                    None,
                    Some((
                        Sexp::Atom("LowerUpper".into()),
                        Sexp::List(vec![arg(1), arg(2)]),
                    )),
                )),
            },
            Some("Offset") => Ok((
                None,
                Some((
                    Sexp::Atom("OffsetMultiplier".into()),
                    Sexp::List(vec![arg(1), lit(1.0)]),
                )),
            )),
            Some("Multiplier") => Ok((
                None,
                Some((
                    Sexp::Atom("OffsetMultiplier".into()),
                    Sexp::List(vec![lit(0.0), arg(1)]),
                )),
            )),
            Some("OffsetMultiplier") => Ok((
                None,
                Some((
                    Sexp::Atom("OffsetMultiplier".into()),
                    Sexp::List(vec![arg(1), arg(2)]),
                )),
            )),
            _ => Err(unsupported(format!("transform {}", tr.show()))),
        }
    }

    fn data_dependent_extent(t: &Sexp) -> bool {
        match t {
            Sexp::Atom(_) => false,
            Sexp::List(l) => {
                l.first().and_then(Sexp::atom) == Some("Var")
                    || l.iter().any(Self::data_dependent_extent)
            }
        }
    }

    /// Create typed blocks and bind parameter values (L1/L2).
    fn bind_parameters(&mut self, params: &[ParamDecl]) -> IrResult<()> {
        let mut subst: Vec<(String, Sexp, Sexp, usize)> = Vec::new();
        let mut curved: Vec<(String, Curved, Tensor)> = Vec::new();
        for (name, cst, _, tr) in params {
            let (kind, shape, _) = self.sized_type(cst)?;
            let replicated = Self::data_dependent_extent(cst);
            if let Some(c) = Curved::of(tr)
                && (self.density_only
                    || c == Curved::CholeskyCorr
                    || (c == Curved::Simplex
                        && shape.last().copied().unwrap_or(0) <= density::MAX_STRUCTURAL_SIMPLEX))
            {
                let n = c.unconstrained_len(kind, &shape)?;
                let real = VarType::Continuous;
                let id = self.graph.add_block(name.clone(), real, &[n], replicated)?;
                let off = self.graph.blocks()[id.0].con_offset;
                let raw = (off..off + n).map(Expr::Slot).collect();
                let raw = Tensor {
                    data: raw,
                    ..Tensor::zeros(kind, shape, false)
                };
                self.bindings.push(ParamBinding {
                    name: name.clone(),
                    block: id,
                    transform: tr.show(),
                    replicated,
                });
                curved.push((name.clone(), c, raw));
                continue;
            }
            let (vt, sub) = self.transform_of(tr)?;
            let ty = vt.unwrap_or(VarType::Continuous);
            if matches!(ty, VarType::Constrained(SupportConstraint::Simplex))
                && kind != Kind::Vector
            {
                return Err(unsupported("simplex on a non-vector"));
            }
            let id = self.graph.add_block(name.clone(), ty, &shape, replicated)?;
            let off = self.graph.blocks()[id.0].con_offset;
            let n: usize = shape.iter().product();
            // Stan reads each parameter matrix column-major, while an array stores
            // all axes row-major until indexing extracts a standalone matrix.
            let data = if kind == Kind::Array(Element::Matrix) {
                let (r, c) = (shape[shape.len() - 2], shape[shape.len() - 1]);
                (0..n)
                    .map(|i| {
                        let base = i - i % (r * c);
                        Expr::Slot(off + base + i % c * r + (i - base) / c)
                    })
                    .collect()
            } else {
                (off..off + n).map(Expr::Slot).collect()
            };
            let t = Tensor {
                kind,
                shape,
                data,
                int: false,
            };
            self.param_vals.insert(name.clone(), t);
            self.bindings.push(ParamBinding {
                name: name.clone(),
                block: id,
                transform: tr.show(),
                replicated,
            });
            if let Some((k, args)) = sub {
                subst.push((name.clone(), k, args, off));
            }
        }
        if self.density_only {
            self.density = Some(DensityBuilder::new(&self.graph).map_err(unsupported)?);
        }
        for (name, c, raw) in curved {
            let value = self.constrain(&name, c, raw)?;
            self.param_vals.insert(name, value);
        }
        // Parameter-dependent bounds and offset/multiplier transforms: exact substitution
        // with explicit log-Jacobian factors (after all raw blocks exist).
        self.scopes.push(BTreeMap::new());
        let current: Vec<(String, Tensor)> = self
            .param_vals
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (n2, t) in current {
            self.declare(&n2, Val::T(t));
        }
        for (name, k, args, _) in subst {
            let raw = self.param_vals[&name].clone();
            let a: Vec<Tensor> = args
                .list()
                .unwrap_or(&[])
                .iter()
                .map(|e| self.eval(e))
                .collect::<IrResult<_>>()?;
            let get = |t: &Tensor, i: usize| {
                if t.numel() == 1 {
                    t.data[0].clone()
                } else {
                    t.data[i].clone()
                }
            };
            let mut vals = Vec::with_capacity(raw.numel());
            let mut jac = Vec::with_capacity(raw.numel());
            for (i, y) in raw.data.iter().enumerate() {
                let (x, lj) = match k.atom() {
                    Some("Lower") => (get(&a[0], i) + y.clone().exp(), y.clone()),
                    Some("Upper") => (get(&a[0], i) - y.clone().exp(), y.clone()),
                    Some("LowerUpper") => {
                        let (lo, hi) = (get(&a[0], i), get(&a[1], i));
                        let w = hi - lo.clone();
                        (
                            lo + w.clone() * y.clone().sigmoid(),
                            w.ln() + y.clone().log_sigmoid() + (-y.clone()).log_sigmoid(),
                        )
                    }
                    _ => {
                        let (o, m) = (get(&a[0], i), get(&a[1], i));
                        (o + m.clone() * y.clone(), m.ln())
                    }
                };
                vals.push(x);
                jac.push(lj);
            }
            let jsum = sum_e(jac);
            if jsum.as_const().is_none_or(|c| c.abs() > 0.0) {
                self.add_factor(format!("jacobian({name})"), FactorKind::Expression, &[jsum])?;
            }
            let t = self.settle(Tensor { data: vals, ..raw })?;
            self.param_vals.insert(name, t);
        }
        self.scopes.pop();
        Ok(())
    }

    fn l0_blocks(&mut self, params: &[ParamDecl]) -> IrResult<(FactorGraph, Vec<ParamBinding>)> {
        let mut g = FactorGraph::new();
        let mut b = Vec::new();
        for (name, cst, unc, tr) in params {
            let (_, shape, _) = self.sized_type(unc).or_else(|_| self.sized_type(cst))?;
            let replicated = Self::data_dependent_extent(cst);
            let n: usize = shape.iter().product();
            let id = g.add_block(name.clone(), VarType::Continuous, &[n], replicated)?;
            b.push(ParamBinding {
                name: name.clone(),
                block: id,
                transform: format!("unconstrained({})", tr.show()),
                replicated,
            });
        }
        Ok((g, b))
    }

    // ------------------------------------------------------------------ statements

    fn exec_log_prob_stmts(&mut self, stmts: &[Sexp], outer: &[&[Sexp]]) -> IrResult<()> {
        for (idx, s) in stmts.iter().enumerate() {
            if self.return_val.is_some() {
                break;
            }
            let rest = &stmts[idx + 1..];
            self.budget = STATEMENT_OP_BUDGET;
            match s.head() {
                Some("Block" | "SList") => {
                    let inner = s
                        .list()
                        .and_then(|l| l.get(1))
                        .and_then(Sexp::list)
                        .unwrap_or(&[]);
                    self.scopes.push(BTreeMap::new());
                    let mut next_outer: Vec<&[Sexp]> = Vec::with_capacity(outer.len() + 1);
                    next_outer.push(rest);
                    next_outer.extend_from_slice(outer);
                    let r = self.exec_log_prob_stmts(inner, &next_outer);
                    self.scopes.pop();
                    r?;
                }
                Some("Decl") if self.peel_enabled => {
                    let name = s
                        .field("decl_id")
                        .and_then(Sexp::atom)
                        .ok_or_else(|| unsupported("Decl without id"))?
                        .to_string();
                    let ad = s
                        .field("decl_adtype")
                        .and_then(Sexp::atom)
                        .unwrap_or("DataOnly");
                    let init_expr = s.field("initialize").and_then(|i| {
                        if i.head() == Some("Assign") {
                            i.list().and_then(|l| l.get(1))
                        } else {
                            None
                        }
                    });
                    if let Some(rhs) = init_expr
                        && self.try_peel_affine(&name, rhs, rest, outer, true)
                    {
                        if ad == "AutoDiffable" {
                            self.autodiffable.insert(name);
                        } else {
                            self.data_only.insert(name);
                        }
                    } else {
                        self.exec(s)?;
                    }
                }
                Some("Assignment") if self.peel_enabled => {
                    let l = s.list().unwrap_or(&[]);
                    let peeled = if let (Some(lhs), Some(rhs)) = (l.get(1), l.last()) {
                        let lv = lhs.list().unwrap_or(&[]);
                        let target = lv.first();
                        let idx_list = lv.get(1).and_then(Sexp::list).unwrap_or(&[]);
                        if idx_list.is_empty()
                            && let Some(t) = target
                            && t.head() == Some("LVariable")
                            && let Some(name) =
                                t.list().and_then(|tl| tl.get(1)).and_then(Sexp::atom)
                        {
                            self.try_peel_affine(name, rhs, rest, outer, false)
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !peeled {
                        self.exec(s)?;
                    }
                }
                _ => {
                    self.exec(s)?;
                }
            }
        }
        Ok(())
    }

    /// Pass 0: absorb `target_name = A * source + b` into the affine peel, where `source` is
    /// the parameter vector or, after an earlier peel, the variable that peel produced.
    ///
    /// Successive maps compose, `(A2, b2) . (A1, b1) = (A2 A1, A2 b1 + b2)`, and slots
    /// `0..d` then denote the new variable. That is only valid while nothing else is
    /// expressed in the old coordinates, so `source` must still hold exact identity slots
    /// `0..d`, the parameter must have `Identity` transform on the first peel, `source` must
    /// not be read afterwards (unless this statement overwrites it in the same scope), and
    /// no factor or live variable may depend on the slots yet.
    fn try_peel_affine(
        &mut self,
        target_name: &str,
        rhs: &Sexp,
        rest: &[Sexp],
        outer: &[&[Sexp]],
        is_decl: bool,
    ) -> bool {
        if !self.peel_enabled || self.n_factors() != 0 {
            return false;
        }
        if self.bindings.len() != 1 {
            return false;
        }
        let b = &self.bindings[0];
        let blk = &self.graph.blocks()[b.block.0];
        if !matches!(blk.ty, VarType::Continuous)
            || blk.con_dim != blk.unc_dim
            || blk.unc_dim < 2
            || blk.con_offset != 0
            || blk.unc_offset != 0
        {
            return false;
        }
        // Reject non-identity parameter transforms (e.g. `<offset=...>`, `<multiplier=...>`)
        // on the first peel so we never drop an affine offset/multiplier baked into the block.
        if self.affine_peel.is_none() && b.transform != "Identity" {
            return false;
        }
        let d = blk.unc_dim;
        let z_name = b.name.clone();
        if target_name == z_name {
            return false;
        }
        let source = self
            .affine_peel
            .as_ref()
            .map_or_else(|| z_name.clone(), |p| p.peeled_var.clone());
        // Require `source` to hold the exact unmodified identity vector `[Slot(0), ..., Slot(d-1)]`.
        match self.lookup(&source) {
            Some(Val::T(src_t))
                if src_t.kind == Kind::Vector
                    && src_t.shape == [d]
                    && src_t.data.len() == d
                    && src_t
                        .data
                        .iter()
                        .enumerate()
                        .all(|(i, e)| *e == Expr::Slot(i)) => {}
            _ => return false,
        }
        if is_decl {
            // A local `Decl` only shadows within the current `Block`; outer statements still
            // observe the pre-block bindings of both `source` and any shadowed `target_name`.
            if stmt_slices_use_var(&[], outer, &source) {
                return false;
            }
            if target_name != source && stmt_slices_use_var(rest, &[], &source) {
                return false;
            }
            if self.variable(target_name).is_some() && stmt_slices_use_var(&[], outer, target_name)
            {
                return false;
            }
        } else if target_name != source && stmt_slices_use_var(rest, outer, &source) {
            return false;
        }
        // Nothing read later may be expressed in the slots yet. Earlier links of a chain of
        // maps still are, but are dead: `z` and every older source passed the check above.
        for (k, v) in self.scopes.iter().flatten() {
            if *k != z_name
                && *k != source
                && v.slots().iter().any(|&s| s < d || self.density_only)
                && stmt_slices_use_var(rest, outer, k)
            {
                return false;
            }
        }
        let Some((matrix_a, shift_b)) = self.match_leading_affine(rhs, &source, d) else {
            return false;
        };
        let map = if self.affine_peel.is_none()
            && let Some(expected) = &self.expected_peel
            && expected.matches_linear_map(&matrix_a, &shift_b, d, target_name)
        {
            expected.clone()
        } else {
            let Some(m) = AffinePeel::new(matrix_a, shift_b, d, target_name) else {
                return false;
            };
            match &self.affine_peel {
                None => m,
                Some(first) => match m.after(first) {
                    Some(composed) => composed,
                    None => return false,
                },
            }
        };
        self.affine_peel = Some(map);
        let u_tensor = Tensor {
            kind: Kind::Vector,
            shape: vec![d],
            data: (0..d).map(Expr::Slot).collect(),
            int: false,
        };
        if is_decl {
            self.declare(target_name, Val::T(u_tensor));
        } else {
            self.set(target_name, Val::T(u_tensor));
        }
        true
    }

    fn match_leading_affine(
        &mut self,
        rhs: &Sexp,
        z_name: &str,
        d: usize,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let is_var_z = |e: &Sexp| -> bool {
            e.head() == Some("Var")
                && e.list().and_then(|l| l.get(1)).and_then(Sexp::atom) == Some(z_name)
        };
        let eval_const_mat = |ex: &mut Self, e: &Sexp| -> Option<Vec<f64>> {
            let t = ex.eval(e).ok()?;
            if t.kind != Kind::Matrix || t.shape != [d, d] {
                return None;
            }
            let col_major = t.consts().ok()?;
            if col_major.len() != d * d || col_major.iter().any(|x| !x.is_finite()) {
                return None;
            }
            let mut row_major = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    row_major[i * d + j] = col_major[i + d * j];
                }
            }
            Some(row_major)
        };
        let eval_const_vec = |ex: &mut Self, e: &Sexp| -> Option<Vec<f64>> {
            let t = ex.eval(e).ok()?;
            let c = t.consts().ok()?;
            if c.iter().any(|x| !x.is_finite()) {
                return None;
            }
            if c.len() == d {
                Some(c)
            } else if c.len() == 1 {
                Some(vec![c[0]; d])
            } else {
                None
            }
        };
        let match_az = |ex: &mut Self, e: &Sexp| -> Option<Vec<f64>> {
            let l = e.list()?;
            if e.head() != Some("FunApp") {
                return None;
            }
            let f = l.get(1)?;
            if f.head() != Some("StanLib")
                || f.list().and_then(|x| x.get(1)).and_then(Sexp::atom) != Some("Times__")
            {
                return None;
            }
            let args = l.get(2)?.list()?;
            if args.len() != 2 || !is_var_z(&args[1]) {
                return None;
            }
            eval_const_mat(ex, &args[0])
        };
        if let Some(a) = match_az(self, rhs) {
            return Some((a, vec![0.0; d]));
        }
        let l = rhs.list()?;
        if rhs.head() != Some("FunApp") {
            return None;
        }
        let f = l.get(1)?;
        if f.head() != Some("StanLib") {
            return None;
        }
        let op = f.list().and_then(|x| x.get(1)).and_then(Sexp::atom)?;
        let args = l.get(2)?.list()?;
        if args.len() != 2 {
            return None;
        }
        match op {
            "Plus__" => {
                if let Some(a) = match_az(self, &args[0])
                    && let Some(b) = eval_const_vec(self, &args[1])
                {
                    Some((a, b))
                } else if let Some(a) = match_az(self, &args[1])
                    && let Some(b) = eval_const_vec(self, &args[0])
                {
                    Some((a, b))
                } else {
                    None
                }
            }
            "Minus__" => {
                if let Some(a) = match_az(self, &args[0])
                    && let Some(mut b) = eval_const_vec(self, &args[1])
                {
                    for x in &mut b {
                        *x = -*x;
                    }
                    Some((a, b))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn exec_block(&mut self, stmts: &Sexp) -> IrResult<()> {
        self.scopes.push(BTreeMap::new());
        let list = stmts.list().unwrap_or(&[]);
        let mut r = Ok(());
        for (idx, s) in list.iter().enumerate() {
            if self.return_val.is_some() {
                break;
            }
            if self.in_user_fn && self.density.is_some() && s.head() == Some("IfElse") {
                match self.try_exec_dynamic_if(s, &list[idx + 1..]) {
                    Ok(Some(())) => break,
                    Ok(None) => continue,
                    Err(e) => {
                        r = Err(e);
                        break;
                    }
                }
            }
            r = self.exec(s);
            if r.is_err() {
                break;
            }
        }
        self.scopes.pop();
        r
    }

    fn deps(&self, e: &Sexp) -> Vec<usize> {
        let mut out = BTreeSet::new();
        let mut stack = vec![e];
        while let Some(x) = stack.pop() {
            if let Some(l) = x.list() {
                if l.len() == 2
                    && l[0].atom() == Some("Var")
                    && let Some(name) = l[1].atom()
                    && let Some(v) = self.variable(name)
                {
                    out.extend(v.slots().iter().copied());
                }
                stack.extend(l.iter());
            }
        }
        out.into_iter().collect()
    }

    #[allow(clippy::too_many_lines)]
    fn exec(&mut self, s: &Sexp) -> IrResult<()> {
        self.tick(1)?;
        let l = s.list().unwrap_or(&[]);
        match s.head() {
            Some("Decl") => {
                let name = s
                    .field("decl_id")
                    .and_then(Sexp::atom)
                    .ok_or_else(|| unsupported("Decl without id"))?
                    .to_string();
                let ad = s
                    .field("decl_adtype")
                    .and_then(Sexp::atom)
                    .unwrap_or("DataOnly");
                if self.mode == Mode::Model && !self.in_user_fn {
                    if ad == "AutoDiffable" {
                        self.autodiffable.insert(name.clone());
                    } else {
                        self.data_only.insert(name.clone());
                    }
                    if let Some(t) = self.param_vals.get(&name) {
                        let t = t.clone();
                        self.declare(&name, Val::T(t));
                        return Ok(());
                    }
                }
                if self.mode == Mode::Data
                    && self.lookup(&name).is_none()
                    && let Some(ty) = self.inputs.get(&name).cloned()
                {
                    let t = self.json_value(&name, &ty)?;
                    self.declare(&name, Val::T(t));
                    return Ok(());
                }
                let ty = s
                    .field("decl_type")
                    .ok_or_else(|| unsupported("Decl without type"))?
                    .clone();
                let init = s.field("initialize");
                let v = if let Some(e) = init.and_then(|i| {
                    if i.head() == Some("Assign") {
                        i.list().and_then(|l| l.get(1))
                    } else {
                        None
                    }
                }) {
                    match self
                        .eval(e)
                        .and_then(|v| self.check_recurrence_growth(&name, v))
                    {
                        Ok(t) => Val::T(t),
                        Err(_) if self.mode == Mode::Model && !self.density_only => {
                            if let Some(gp) = self.try_eval_gp(e) {
                                Val::Gp(gp)
                            } else {
                                self.emit_opaque_target_effect(e, &format!("decl `{name}`"))?;
                                Val::Opaque(self.deps(e))
                            }
                        }
                        Err(err) => return Err(err),
                    }
                } else {
                    let (kind, shape, int) = self.sized_type(&ty)?;
                    Val::T(Tensor::zeros(kind, shape, int))
                };
                self.declare(&name, v);
                Ok(())
            }
            Some("Assignment") => {
                let lhs = l.get(1).ok_or_else(|| unsupported("Assignment"))?;
                let rhs = l.last().ok_or_else(|| unsupported("Assignment"))?;
                let lv = lhs.list().unwrap_or(&[]);
                let target = lv.first().ok_or_else(|| unsupported("lvalue"))?;
                if target.head() != Some("LVariable") {
                    return Err(unsupported(format!("lvalue {}", target.show())));
                }
                let name = target
                    .list()
                    .and_then(|t| t.get(1))
                    .and_then(Sexp::atom)
                    .ok_or_else(|| unsupported("lvalue"))?
                    .to_string();
                let idx = lv.get(1).and_then(Sexp::list).unwrap_or(&[]);
                let value = match self
                    .eval(rhs)
                    .and_then(|v| self.check_recurrence_growth(&name, v))
                {
                    Ok(v) => v,
                    Err(e) if self.mode == Mode::Data || self.density_only => return Err(e),
                    Err(_) => {
                        if idx.is_empty()
                            && let Some(gp) = self.try_eval_gp(rhs)
                        {
                            self.set(&name, Val::Gp(gp));
                            return Ok(());
                        }
                        self.emit_opaque_target_effect(rhs, &format!("assignment to `{name}`"))?;
                        let reads = self.deps(rhs);
                        self.make_opaque(&name, reads);
                        return Ok(());
                    }
                };
                let whole_shape = match self.lookup(&name) {
                    Some(Val::T(t)) => t.shape.clone(),
                    Some(Val::Gp(_)) | None if idx.is_empty() => {
                        self.set(&name, Val::T(value));
                        return Ok(());
                    }
                    Some(Val::Opaque(_) | Val::Gp(_)) => {
                        let reads = value.slots();
                        self.make_opaque(&name, reads);
                        return Ok(());
                    }
                    None => {
                        return Err(unsupported(format!("assignment to undeclared `{name}`")));
                    }
                };
                if idx.is_empty() {
                    let n: usize = whole_shape.iter().product();
                    if value.numel() != n && !value.is_scalar() {
                        return Err(IrError::Data(format!("size mismatch assigning `{name}`")));
                    }
                    let int = value.int;
                    let all: Vec<usize> = (0..n).collect();
                    self.assign_elements(&name, &all, value)?;
                    if !int && let Some(Val::T(t)) = self.lookup_mut(&name) {
                        t.int = false;
                    }
                } else {
                    let sels = self.selectors(idx)?;
                    let Some(Val::T(t)) = self.lookup(&name) else {
                        return Err(unsupported("lvalue"));
                    };
                    let (pos, _, _) = positions(t, &sels)?;
                    self.tick(pos.len())?;
                    self.assign_elements(&name, &pos, value)?;
                }
                Ok(())
            }
            Some("Block" | "SList") => self.exec_block(l.get(1).unwrap_or(&Sexp::List(vec![]))),
            Some("Profile") => self.exec_block(l.get(2).unwrap_or(&Sexp::List(vec![]))),
            Some("For") => {
                let var = s
                    .field("loopvar")
                    .and_then(Sexp::atom)
                    .ok_or_else(|| unsupported("For"))?
                    .to_string();
                let lo = self
                    .eval(s.field("lower").ok_or_else(|| unsupported("For"))?)?
                    .as_int()?;
                let hi = self
                    .eval(s.field("upper").ok_or_else(|| unsupported("For"))?)?
                    .as_int()?;
                let body = s.field("body").ok_or_else(|| unsupported("For"))?;
                self.exec_for(&var, lo, hi, body)
            }
            Some("IfElse") => {
                let c = self.eval(l.get(1).ok_or_else(|| unsupported("IfElse"))?)?;
                let c = c
                    .as_const()
                    .map_err(|_| unsupported("parameter-dependent branch"))?;
                if c.abs() > 0.0 {
                    self.exec(l.get(2).ok_or_else(|| unsupported("IfElse"))?)
                } else if let Some(e) = l.get(3).and_then(Sexp::list).and_then(<[Sexp]>::first) {
                    self.exec(e)
                } else {
                    Ok(())
                }
            }
            Some("Return") => {
                let expr_opt = l.get(1).and_then(|arg| match arg {
                    Sexp::Atom(a) if a == "None" => None,
                    Sexp::List(inner) if inner.is_empty() => None,
                    Sexp::List(inner) if inner.len() == 2 && inner[0].atom() == Some("Some") => {
                        Some(&inner[1])
                    }
                    Sexp::List(inner) if inner.len() == 1 && matches!(inner[0], Sexp::List(_)) => {
                        Some(&inner[0])
                    }
                    other => Some(other),
                });
                if let Some(expr) = expr_opt {
                    let v = self.eval(expr)?;
                    self.return_val = Some(v);
                }
                Ok(())
            }
            Some("NRFunApp") => {
                let f = l.get(1).ok_or_else(|| unsupported("NRFunApp"))?;
                match f.head() {
                    Some("CompilerInternal") => {
                        if let Some(args) = l.get(2).and_then(Sexp::list) {
                            for arg in args {
                                self.emit_opaque_target_effect(arg, "compiler internal arg")?;
                            }
                        }
                        Ok(())
                    }
                    Some("StanLib") => match f.list().and_then(|x| x.get(1)).and_then(Sexp::atom) {
                        Some("print") => {
                            if let Some(args) = l.get(2).and_then(Sexp::list) {
                                for arg in args {
                                    self.emit_opaque_target_effect(arg, "print arg")?;
                                }
                            }
                            Ok(())
                        }
                        Some("reject" | "fatal_error") => Err(unsupported("reject/fatal_error")),
                        other => Err(unsupported(format!("statement {}", other.unwrap_or("?")))),
                    },
                    _ => Err(unsupported(format!("statement {}", f.show()))),
                }
            }
            Some("TargetPE") => {
                if self.mode != Mode::Model {
                    return Err(unsupported("target += outside log_prob"));
                }
                let e = l.get(1).ok_or_else(|| unsupported("TargetPE"))?;
                let saved = std::mem::replace(&mut self.in_target_expr, true);
                let res = self.target(e, l.get(2).and_then(Sexp::atom) == Some(SCALAR_TARGET));
                self.in_target_expr = saved;
                res
            }
            Some("Skip") => Ok(()),
            Some(other) => Err(unsupported(format!("statement {other}"))),
            None => match s {
                Sexp::Atom(a) if a == "Skip" => Ok(()),
                Sexp::List(v) if v.is_empty() => Ok(()),
                _ => Err(unsupported(format!("statement {}", s.show()))),
            },
        }
    }

    fn selectors(&mut self, idx: &[Sexp]) -> IrResult<Vec<Sel>> {
        let mut out = Vec::with_capacity(idx.len());
        for ix in idx {
            let one = |ex: &mut Self, e: &Sexp| -> IrResult<usize> {
                let k = ex.eval(e)?.as_int()?;
                usize::try_from(k - 1).map_err(|_| IrError::Data(format!("index {k} < 1")))
            };
            let l = ix.list().unwrap_or(&[]);
            match ix.head().or_else(|| ix.atom()) {
                Some("Single") => out.push(Sel::One(one(
                    self,
                    l.get(1).ok_or_else(|| unsupported("Single"))?,
                )?)),
                Some("MultiIndex") => {
                    let e = l.get(1).ok_or_else(|| unsupported("MultiIndex"))?;
                    collect_vars(e, &mut self.index_arrays);
                    let t = self.eval(e)?;
                    let v = t
                        .consts()?
                        .into_iter()
                        .map(|x| {
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let k = x as usize;
                            if x >= 1.0 {
                                Ok(k - 1)
                            } else {
                                Err(IrError::Data(format!("index {x} < 1")))
                            }
                        })
                        .collect::<IrResult<Vec<_>>>()?;
                    out.push(Sel::Many(v));
                }
                Some("All" | "Omni") => out.push(Sel::All),
                Some("Upfrom") => {
                    let a = one(self, l.get(1).ok_or_else(|| unsupported("Upfrom"))?)?;
                    out.push(Sel::From(a));
                }
                Some("Between") => {
                    let a = one(self, l.get(1).ok_or_else(|| unsupported("Between"))?)?;
                    let b = one(self, l.get(2).ok_or_else(|| unsupported("Between"))?)?;
                    out.push(Sel::Many((a..=b).collect()));
                }
                _ => return Err(unsupported(format!("index {}", ix.show()))),
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------ expressions

    #[allow(clippy::too_many_lines)]
    fn eval(&mut self, e: &Sexp) -> IrResult<Tensor> {
        self.tick(1)?;
        let l = e.list().unwrap_or(&[]);
        match e.head() {
            Some("Var") => {
                let name = l
                    .get(1)
                    .and_then(Sexp::atom)
                    .ok_or_else(|| unsupported("Var"))?;
                match self.lookup(name) {
                    Some(Val::T(t)) => Ok(t.clone()),
                    Some(Val::Opaque(_) | Val::Gp(_)) => {
                        Err(unsupported(format!("`{name}` is not white-box")))
                    }
                    None => Err(unsupported(format!("unknown variable `{name}`"))),
                }
            }
            Some("Lit") => {
                let ty = l.get(1).and_then(Sexp::atom).unwrap_or("");
                let v = l.get(2).and_then(Sexp::atom).unwrap_or("");
                match ty {
                    "Int" | "Real" => {
                        let x: f64 = v.parse().map_err(|_| unsupported(format!("literal {v}")))?;
                        Ok(Tensor::scalar(Expr::Const(x), ty == "Int"))
                    }
                    _ => Err(unsupported(format!("literal type {ty}"))),
                }
            }
            Some("Promotion") => {
                let mut t = self.eval(l.get(1).ok_or_else(|| unsupported("Promotion"))?)?;
                t.int = false;
                Ok(t)
            }
            Some("TernaryIf") => {
                let cond = l.get(1).ok_or_else(|| unsupported("TernaryIf"))?;
                let then_e = l.get(2).ok_or_else(|| unsupported("TernaryIf"))?;
                let else_e = l.get(3).ok_or_else(|| unsupported("TernaryIf"))?;
                match self.eval_cond(cond)? {
                    CondEval::Static(take_then) => {
                        self.eval(if take_then { then_e } else { else_e })
                    }
                    CondEval::Dynamic(cmp, lhs, rhs) => {
                        self.density_ternary(cmp, lhs, rhs, then_e, else_e)
                    }
                }
            }
            Some("EAnd" | "EOr") => {
                let a = self
                    .eval(l.get(1).ok_or_else(|| unsupported("EAnd"))?)?
                    .as_const()?;
                let b = self
                    .eval(l.get(2).ok_or_else(|| unsupported("EAnd"))?)?
                    .as_const()?;
                let r = if e.head() == Some("EAnd") {
                    a.abs() > 0.0 && b.abs() > 0.0
                } else {
                    a.abs() > 0.0 || b.abs() > 0.0
                };
                Ok(Tensor::scalar(Expr::Const(if r { 1.0 } else { 0.0 }), true))
            }
            Some("Indexed") => {
                let base = l.get(1).ok_or_else(|| unsupported("Indexed"))?;
                let sels = self.selectors(l.get(2).and_then(Sexp::list).unwrap_or(&[]))?;
                let pick = |t: &Tensor| -> IrResult<Tensor> {
                    let (pos, kind, shape) = positions(t, &sels)?;
                    Ok(Tensor {
                        kind,
                        shape,
                        data: pos.into_iter().map(|p| t.data[p].clone()).collect(),
                        int: t.int,
                    })
                };
                // Indexing a variable borrows it: only the selected elements are copied.
                let named = (base.head() == Some("Var"))
                    .then(|| base.list().and_then(|b| b.get(1)).and_then(Sexp::atom))
                    .flatten();
                let out = match named.and_then(|name| self.lookup(name)) {
                    Some(Val::T(t)) => pick(t)?,
                    _ => pick(&self.eval(base)?)?,
                };
                self.tick(out.numel())?;
                Ok(out)
            }
            Some("FunApp") => {
                let f = l.get(1).ok_or_else(|| unsupported("FunApp"))?;
                let args: Vec<Sexp> = l.get(2).and_then(Sexp::list).unwrap_or(&[]).to_vec();
                match f.head() {
                    Some("StanLib") => {
                        let name = f
                            .list()
                            .and_then(|x| x.get(1))
                            .and_then(Sexp::atom)
                            .unwrap_or("")
                            .to_string();
                        if self.mode == Mode::Model && (name == "log_sum_exp" || name == "log_mix")
                        {
                            self.has_log_sum_exp = true;
                        }
                        if self.density_only && name == "integrate_ode_rk45" {
                            return self.integrate_ode(&args);
                        }
                        let vals = match args
                            .iter()
                            .map(|a| self.eval(a))
                            .collect::<IrResult<Vec<_>>>()
                        {
                            Ok(v) => v,
                            Err(err) => {
                                if !self.in_target_expr {
                                    self.emit_opaque_target_effect(e, &format!("call `{name}`"))?;
                                }
                                return Err(err);
                            }
                        };
                        let n: usize = vals.iter().map(Tensor::numel).sum();
                        if self.density.is_some() {
                            self.tick(n)?;
                            return self.density_function(&name, &vals);
                        }
                        self.tick(n.saturating_add(matmul_cost(&name, &vals)))?;
                        let res = stanlib(&name, &vals)?;
                        let limit = if name == "log_sum_exp" || name == "log_mix" {
                            1024
                        } else {
                            EXPR_NODE_LIMIT
                        };
                        if res.data.iter().any(|ex| expr_nodes_exceed(ex, limit)) {
                            return Err(unsupported(format!(
                                "symbolic expression for `{name}` exceeds node limit"
                            )));
                        }
                        Ok(res)
                    }
                    Some("UserDefined") => {
                        let name = match f
                            .list()
                            .and_then(|x| x.get(1))
                            .and_then(Sexp::atom)
                            .ok_or_else(|| unsupported("UserDefined without name"))
                        {
                            Ok(n) => n.to_string(),
                            Err(err) => {
                                if !self.in_target_expr {
                                    self.emit_opaque_target_effect(e, "user fn")?;
                                }
                                return Err(err);
                            }
                        };
                        let uf = match self.user_fns.get(&name) {
                            Some(UserFnEntry::Unique(uf)) => uf.clone(),
                            Some(UserFnEntry::Ambiguous { .. }) => {
                                if !self.in_target_expr {
                                    self.emit_opaque_target_effect(
                                        e,
                                        &format!("overloaded user fn `{name}`"),
                                    )?;
                                }
                                return Err(unsupported(format!(
                                    "overloaded/ambiguous user function `{name}`"
                                )));
                            }
                            None => {
                                if !self.in_target_expr {
                                    self.emit_opaque_target_effect(
                                        e,
                                        &format!("unknown user fn `{name}`"),
                                    )?;
                                }
                                return Err(unsupported(format!("unknown user function `{name}`")));
                            }
                        };
                        if args.len() != uf.args.len() {
                            if !self.in_target_expr {
                                self.emit_opaque_target_effect(e, &format!("user fn `{name}`"))?;
                            }
                            return Err(unsupported(format!(
                                "user function `{name}` expects {} args, got {}",
                                uf.args.len(),
                                args.len()
                            )));
                        }
                        let vals = match args
                            .iter()
                            .map(|a| self.eval(a))
                            .collect::<IrResult<Vec<_>>>()
                        {
                            Ok(v) => v,
                            Err(err) => {
                                if !self.in_target_expr {
                                    self.emit_opaque_target_effect(
                                        e,
                                        &format!("user fn `{name}`"),
                                    )?;
                                }
                                return Err(err);
                            }
                        };
                        let result = self.call_user_function(&name, uf, vals);
                        if result.is_err() && !self.in_target_expr {
                            self.emit_opaque_target_effect(e, &format!("user fn `{name}`"))?;
                        }
                        result
                    }
                    Some("CompilerInternal") => {
                        let which = f
                            .list()
                            .and_then(|x| x.get(1))
                            .map_or("", |x| x.atom().or_else(|| x.head()).unwrap_or(""));
                        let vals = match args
                            .iter()
                            .map(|a| self.eval(a))
                            .collect::<IrResult<Vec<_>>>()
                        {
                            Ok(v) => v,
                            Err(err) => {
                                if !self.in_target_expr {
                                    self.emit_opaque_target_effect(
                                        e,
                                        &format!("compiler internal `{which}`"),
                                    )?;
                                }
                                return Err(err);
                            }
                        };
                        match which {
                            "FnMakeArray" | "FnMakeRowVec" => {
                                if vals.iter().any(|v| !v.is_scalar()) {
                                    return stack(which == "FnMakeArray", &vals);
                                }
                                let int = vals.iter().all(|v| v.int);
                                let kind = if which == "FnMakeArray" {
                                    Kind::Array(Element::Scalar)
                                } else {
                                    Kind::RowVector
                                };
                                Ok(Tensor::vector(
                                    kind,
                                    vals.into_iter().map(|v| v.data[0].clone()).collect(),
                                    int,
                                ))
                            }
                            other => Err(unsupported(format!("compiler internal {other}"))),
                        }
                    }
                    _ => Err(unsupported(format!("function {}", f.show()))),
                }
            }
            _ => Err(unsupported(format!("expression {}", e.show()))),
        }
    }

    /// Run a user function on evaluated arguments, one per parameter.
    fn call_user_function(
        &mut self,
        name: &str,
        uf: UserFn,
        vals: Vec<Tensor>,
    ) -> IrResult<Tensor> {
        let params = uf.args.into_iter().zip(vals);
        let arg_scope: Scope = params.map(|(p, v)| (p, Val::T(v).into())).collect();
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![arg_scope]);
        let saved_param_vals = std::mem::take(&mut self.param_vals);
        let saved_in_user_fn = std::mem::replace(&mut self.in_user_fn, true);
        let saved_ret = self.return_val.take();
        let saved_unrolling = self.unrolling.take();
        let mut result = Ok(());
        for (idx, stmt) in uf.body.iter().enumerate() {
            if self.return_val.is_some() {
                break;
            }
            if self.density.is_some() && stmt.head() == Some("IfElse") {
                match self.try_exec_dynamic_if(stmt, &uf.body[idx + 1..]) {
                    Ok(Some(())) => break,
                    Ok(None) => continue,
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            }
            result = self.exec(stmt);
            if result.is_err() {
                break;
            }
        }
        let ret = std::mem::replace(&mut self.return_val, saved_ret);
        self.in_user_fn = saved_in_user_fn;
        self.unrolling = saved_unrolling;
        self.param_vals = saved_param_vals;
        self.scopes = saved_scopes;
        result?;
        ret.ok_or_else(|| unsupported(format!("user function `{name}` did not return a value")))
    }

    // ------------------------------------------------------------------ target +=

    fn target(&mut self, e: &Sexp, scalar: bool) -> IrResult<()> {
        let index = self.statements.len();
        let l = e.list().unwrap_or(&[]);
        let dist = (e.head() == Some("FunApp"))
            .then(|| l.get(1))
            .flatten()
            .filter(|f| f.head() == Some("StanLib"))
            .and_then(|f| f.list().and_then(|x| x.get(1)).and_then(Sexp::atom))
            .and_then(|n| {
                if n == "wiener_lccdf" {
                    return Some(n.to_string());
                }
                ["_lupdf", "_lpdf", "_lupmf", "_lpmf"]
                    .iter()
                    .find_map(|suf| n.strip_suffix(suf))
                    .map(String::from)
            });
        let description = dist
            .clone()
            .unwrap_or_else(|| "target += expression".to_string());
        let before = self.n_factors();
        if dist.is_none() && scalar {
            let opaque_reason = self.target_additive(e, index)?;
            self.statements.push(StatementLift {
                index,
                description,
                factors: self.n_factors() - before,
                opaque_reason,
            });
            return Ok(());
        }
        let result = match &dist {
            Some(d) => {
                let args: Vec<Sexp> = l.get(2).and_then(Sexp::list).unwrap_or(&[]).to_vec();
                match args
                    .iter()
                    .map(|a| self.eval(a))
                    .collect::<IrResult<Vec<_>>>()
                {
                    Ok(v) => match self.distribution(d, &v, index) {
                        Ok(()) => Ok(()),
                        // White-box arguments, unsupported density: keep element-wise
                        // structure with one opaque leaf per vectorized element.
                        Err(err) => self.elementwise_opaque(d, &v, index, &err).map_or(
                            Err(err.clone()),
                            |()| {
                                self.unsupported_dists.insert(d.clone());
                                Err(IrError::UnsupportedMir(format!(
                                    "elementwise opaque: {err}"
                                )))
                            },
                        ),
                    },
                    Err(err) => Err(err),
                }
            }
            None => self.eval(e).and_then(|t| {
                let s = sum_e(t.data);
                if expr_nodes_exceed(&s, EXPR_NODE_LIMIT) {
                    return Err(unsupported(
                        "non-scalar target += expression exceeds node or depth limit",
                    ));
                }
                // Constant terms are kept as a slot-free log-offset factor: they shift
                // `ln p` (and the absolute evidence) exactly as Stan's `target` does.
                if s.as_const() != Some(0.0) {
                    self.add_factor(format!("target#{index}"), FactorKind::Expression, &[s])?;
                }
                Ok(())
            }),
        };
        let opaque_reason = match result {
            Ok(()) => None,
            Err(IrError::UnsupportedMir(msg)) if msg.starts_with("elementwise opaque: ") => {
                Some(msg.trim_start_matches("elementwise opaque: ").to_string())
            }
            Err(err) => {
                // distribution() validates before adding any factor, so nothing to roll
                // back. Lower to one opaque leaf over the statement's exact dependencies.
                let gp_cand = if !self.density_only && dist.as_deref() == Some("normal") {
                    l.get(2)
                        .and_then(Sexp::list)
                        .and_then(|args| self.try_match_normal_gp(args))
                } else {
                    None
                };
                let deps = self.deps(e);
                if let Some(d) = &dist {
                    self.unsupported_dists.insert(d.clone());
                }
                let factor_idx = self.graph.factors().len();
                self.add_factor(
                    format!("opaque#{index}"),
                    FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                        name: format!("{description}: {err}"),
                        handle: None,
                    }),
                    &deps.into_iter().map(Expr::Slot).collect::<Vec<_>>(),
                )?;
                if let Some(mut gp) = gp_cand {
                    gp.opaque_factor_idx = factor_idx;
                    self.uncollapsed_gps.push(gp);
                }
                Some(err.to_string())
            }
        };
        self.statements.push(StatementLift {
            index,
            description,
            factors: self.n_factors() - before,
            opaque_reason,
        });
        Ok(())
    }

    /// Lower a scalar `target += t_1 +/- t_2 +/- ...` summand by summand.
    ///
    /// Densities multiply, so each additive summand is its own factor: a summand that cannot
    /// be represented symbolically becomes one [`FactorKind::OpaqueLeaf`] over exactly its
    /// own slots, and never hides the structure of its siblings. Liftable summands keep
    /// their signs and are recombined into one expression factor (split only where it would
    /// exceed [`EXPR_NODE_LIMIT`]). Returns why summands became opaque, if any did.
    fn target_additive(&mut self, e: &Sexp, index: usize) -> IrResult<Option<String>> {
        let mut summands = Vec::new();
        additive_summands(e, false, &mut summands);
        let mut chunks: Vec<(Expr, usize)> = Vec::new();
        let mut opaque: Vec<(Vec<usize>, String, Option<RawUncollapsedGp>)> = Vec::new();
        let mut std_normals: Vec<Expr> = Vec::new();
        for (negated, term) in summands {
            if !self.density_only
                && !negated
                && let Some(("std_normal_lpdf" | "std_normal_lupdf", [arg])) = stanlib_call(term)
                && let Ok(t) = self.eval(arg)
            {
                std_normals.extend(t.data);
                continue;
            }
            let lifted = self.eval(term).and_then(|t| {
                if t.numel() == 1 {
                    Ok(t.data[0].clone())
                } else {
                    Err(unsupported("non-scalar summand of a scalar target"))
                }
            });
            match lifted {
                Ok(x) => {
                    let (n, depth_exceeded) =
                        x.bounded_size_and_depth(EXPR_NODE_LIMIT, MAX_EXPR_DEPTH);
                    if depth_exceeded || n > EXPR_NODE_LIMIT {
                        opaque.push((
                            self.deps(term),
                            "summand exceeds expression node or depth limit".to_string(),
                            None,
                        ));
                        continue;
                    }
                    match chunks.last_mut() {
                        Some((acc, size)) if *size + n < EXPR_NODE_LIMIT => {
                            *acc = if negated {
                                acc.clone() - x
                            } else {
                                acc.clone() + x
                            };
                            *size += n + 1;
                        }
                        _ => chunks.push((if negated { -x } else { x }, n + 1)),
                    }
                }
                Err(err) => {
                    let gp_cand = if self.density_only {
                        None
                    } else {
                        self.try_match_additive_gp(negated, term)
                    };
                    opaque.push((self.deps(term), err.to_string(), gp_cand));
                }
            }
        }
        let n_std = std_normals.len();
        for (k, x) in std_normals.into_iter().enumerate() {
            let label = if n_std == 1 {
                format!("std_normal#{index}")
            } else {
                format!("std_normal#{index}[{}]", k + 1)
            };
            self.add_factor(label, FactorKind::StdNormal, &[x])?;
        }
        let n_chunks = chunks.len();
        for (k, (x, _)) in chunks.into_iter().enumerate() {
            // Constant terms are kept as a slot-free log-offset factor: they shift `ln p`
            // (and the absolute evidence) exactly as Stan's `target` does.
            if x.as_const() != Some(0.0) {
                let label = if n_chunks == 1 {
                    format!("target#{index}")
                } else {
                    format!("target#{index}[{}]", k + 1)
                };
                self.add_factor(label, FactorKind::Expression, &[x])?;
            }
        }
        let n_opaque = opaque.len();
        let mut reasons = Vec::with_capacity(n_opaque);
        for (k, (deps, reason, gp_cand)) in opaque.into_iter().enumerate() {
            let label = if n_opaque == 1 {
                format!("opaque#{index}")
            } else {
                format!("opaque#{index}[{}]", k + 1)
            };
            let factor_idx = self.graph.factors().len();
            self.add_factor(
                label,
                FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                    name: format!("target += summand: {reason}"),
                    handle: None,
                }),
                &deps.into_iter().map(Expr::Slot).collect::<Vec<_>>(),
            )?;
            if let Some(mut gp) = gp_cand {
                gp.opaque_factor_idx = factor_idx;
                self.uncollapsed_gps.push(gp);
            }
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
        Ok((!reasons.is_empty()).then(|| reasons.join("; ")))
    }

    #[allow(clippy::too_many_lines)]
    fn distribution(&mut self, d: &str, vals: &[Tensor], index: usize) -> IrResult<()> {
        let need = |k: usize| {
            if vals.len() == k {
                Ok(())
            } else {
                Err(unsupported(format!("{d} with {} arguments", vals.len())))
            }
        };
        if d == "ordered_logistic" || d == "ordered_probit" {
            need(3)?;
            let (k, eta, c) = (&vals[0], &vals[1], &vals[2]);
            let ks = k.consts()?;
            let n_cat = c.numel() + 1;
            let len = ks.len().max(eta.numel());
            let mut specs = Vec::with_capacity(len);
            for i in 0..len {
                let kv = ks[if ks.len() == 1 { 0 } else { i }];
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let kk = kv as usize;
                if kv < 1.0 || kk > n_cat {
                    return Err(IrError::Data(format!(
                        "{d} outcome {kv} outside 1..={n_cat}"
                    )));
                }
                let mut args = vec![bcast(eta, i)];
                args.extend(c.data.iter().cloned());
                let kind = if d == "ordered_probit" {
                    FactorKind::OrderedProbit { k: kk, n_cat }
                } else {
                    FactorKind::OrderedLogistic { k: kk, n_cat }
                };
                specs.push((kind, args));
            }
            return self.add_all(d, index, specs);
        }
        if d == "categorical_logit" || d == "categorical" {
            need(2)?;
            return self.categorical(d, &vals[0], &vals[1], index);
        }
        if d == "multinomial_logit" || d == "multinomial" {
            need(2)?;
            let counts_f = vals[0].consts()?;
            let theta = &vals[1];
            if theta.numel() != counts_f.len() || counts_f.len() < 2 {
                return Err(IrError::Data(format!(
                    "{d}: counts/probability size mismatch ({} vs {})",
                    counts_f.len(),
                    theta.numel()
                )));
            }
            let mut counts = Vec::with_capacity(counts_f.len());
            for cf in counts_f {
                if cf < 0.0 || cf.fract().abs() > 0.0 {
                    return Err(IrError::Data(format!("{d}: count {cf} is not a count")));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ci = cf as u64;
                counts.push(ci);
            }
            let kind = if d == "multinomial_logit" {
                FactorKind::MultinomialLogit { counts }
            } else {
                FactorKind::Multinomial { counts }
            };
            return self.add_all(d, index, vec![(kind, theta.data.clone())]);
        }
        if d == "binomial" || d == "binomial_logit" {
            need(3)?;
            let ys = vals[0].consts()?;
            let ns = vals[1].consts()?;
            let third = &vals[2];
            let len = ys.len().max(third.numel()).max(ns.len());
            for v in [&ys, &ns] {
                if v.len() != 1 && v.len() != len {
                    return Err(IrError::Data(format!(
                        "{d}: argument sizes {} vs {len}",
                        v.len()
                    )));
                }
            }
            if third.numel() != 1 && third.numel() != len {
                return Err(IrError::Data(format!(
                    "{d}: argument sizes {} vs {len}",
                    third.numel()
                )));
            }
            let count_u64 = |x: f64, what: &str| -> IrResult<u64> {
                if x < 0.0 || x.fract().abs() > 0.0 {
                    return Err(IrError::Data(format!("{d}: {what} {x} is not a count")));
                }
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                Ok(x as u64)
            };
            let mut specs = Vec::with_capacity(len);
            for i in 0..len {
                let yv = count_u64(ys[if ys.len() == 1 { 0 } else { i }], "outcome")?;
                let nv = count_u64(ns[if ns.len() == 1 { 0 } else { i }], "trials")?;
                if yv > nv {
                    return Err(IrError::Data(format!(
                        "{d}: outcome {yv} exceeds trials {nv}"
                    )));
                }
                let kind = if d == "binomial" {
                    FactorKind::Binomial { y: yv, n: nv }
                } else {
                    FactorKind::BinomialLogit { y: yv, n: nv }
                };
                specs.push((kind, vec![bcast(third, i)]));
            }
            return self.add_all(d, index, specs);
        }
        if self.density_distribution(d, vals, index)? {
            return Ok(());
        }
        if d == "normal" && !self.density_only {
            need(3)?;
            if let Some(lg) = recognize_linear_gaussian(&vals[0], &vals[1], &vals[2]) {
                let (spec, args) = lg;
                self.add_factor(
                    format!("normal#{index}"),
                    FactorKind::LinearGaussian(Box::new(spec)),
                    &args,
                )?;
                return Ok(());
            }
        }
        if d == "normal_id_glm" {
            need(5)?;
            return self.normal_id_glm(vals, index);
        }
        if d == "bernoulli_logit_glm" {
            need(4)?;
            return self.bernoulli_logit_glm(vals, index);
        }
        if d == "poisson_log_glm" {
            need(4)?;
            return self.poisson_log_glm(vals, index);
        }
        if d == "neg_binomial_2_log" {
            need(3)?;
            return self.neg_binomial_2_log(vals, index);
        }
        if d == "neg_binomial_2_log_glm" {
            need(5)?;
            return self.neg_binomial_2_log_glm(vals, index);
        }
        let arity = match d {
            "normal" | "gamma" | "beta" | "cauchy" | "lognormal" | "inv_gamma" => 3,
            "std_normal" => 1,
            "student_t" => 4,
            "wiener" | "wiener_lccdf" => 5,
            "poisson" | "poisson_log" | "bernoulli" | "bernoulli_logit" | "exponential" => 2,
            _ => {
                return Err(unsupported(format!(
                    "distribution {d} outside the L2 whitelist"
                )));
            }
        };
        need(arity)?;
        let len = vals.iter().map(Tensor::numel).max().unwrap_or(1);
        for v in vals {
            if v.numel() != 1 && v.numel() != len {
                return Err(IrError::Data(format!(
                    "{d}: argument sizes {} vs {len}",
                    v.numel()
                )));
            }
        }
        let mut specs = Vec::with_capacity(len);
        for i in 0..len {
            let a = |j: usize| bcast(&vals[j], i);
            let konst = |j: usize| {
                a(j).as_const()
                    .ok_or_else(|| unsupported(format!("{d}: observed variate must be data")))
            };
            let spec = match d {
                "normal" => (FactorKind::Normal, vec![a(0), a(1), a(2)]),
                "std_normal" => (FactorKind::StdNormal, vec![a(0)]),
                "student_t" => (FactorKind::StudentT, vec![a(0), a(1), a(2), a(3)]),
                "gamma" => (FactorKind::Gamma, vec![a(0), a(1), a(2)]),
                "beta" => (FactorKind::Beta, vec![a(0), a(1), a(2)]),
                "cauchy" => (FactorKind::Cauchy, vec![a(0), a(1), a(2)]),
                "lognormal" => (FactorKind::LogNormal, vec![a(0), a(1), a(2)]),
                "inv_gamma" => (FactorKind::InvGamma, vec![a(0), a(1), a(2)]),
                "exponential" => (FactorKind::Exponential, vec![a(0), a(1)]),
                "wiener" => (
                    FactorKind::WienerFirstPassage {
                        rt: konst(0)?,
                        boundary: Boundary::Upper,
                    },
                    vec![a(1), a(2), a(3), a(4)],
                ),
                "wiener_lccdf" => (
                    FactorKind::WienerSurvival { rt: konst(0)? },
                    vec![a(1), a(2), a(3), a(4)],
                ),
                "poisson" | "poisson_log" => {
                    let k = konst(0)?;
                    if k < 0.0 || k.fract().abs() > 0.0 {
                        return Err(IrError::Data(format!("poisson count {k}")));
                    }
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let k = k as u64;
                    let lam = if d == "poisson" { a(1) } else { a(1).exp() };
                    (FactorKind::Poisson { k }, vec![lam])
                }
                _ => {
                    let y = konst(0)? > 0.5;
                    let kind = if d == "bernoulli" {
                        let y = u64::from(y);
                        FactorKind::Binomial { y, n: 1 }
                    } else {
                        FactorKind::BernoulliLogit { y }
                    };
                    (kind, vec![a(1)])
                }
            };
            specs.push(spec);
        }
        self.add_all(d, index, specs)
    }

    /// `y ~ normal_id_glm(x, alpha, beta, sigma)`: one [`FactorKind::LinearGaussian`] (data
    /// `y` and design `x`; scalar or per-row intercept; shared `sigma` or per-row
    /// log-variance `2 ln sigma_i`) so a shared-`sigma` likelihood hoists its sufficient
    /// statistics and `beta` can be Schur-eliminated. Parameter-dependent `y` / `x` fall back
    /// to one white-box normal factor per row.
    fn normal_id_glm(&mut self, vals: &[Tensor], index: usize) -> IrResult<()> {
        let (y, x, alpha, beta, sigma) = (&vals[0], &vals[1], &vals[2], &vals[3], &vals[4]);
        let (n, k) = glm_shape(x)?;
        glm_check("normal_id_glm", n, k, y, alpha, beta)?;
        if sigma.numel() != 1 && sigma.numel() != n {
            return Err(IrError::Data(format!(
                "normal_id_glm: sigma size {} vs {n} rows",
                sigma.numel()
            )));
        }
        if let (Ok(ys), Ok(xs), true) = (y.consts(), x.consts(), k > 0)
            && !(self.density_only && sigma.numel() > 1)
        {
            let mut design = vec![0.0; n * k];
            for r in 0..n {
                for j in 0..k {
                    design[r * k + j] = xs[glm_index(x, n, r, j)];
                }
            }
            let ys = if ys.len() == 1 { vec![ys[0]; n] } else { ys };
            let mut args: Vec<Expr> = beta.data.clone();
            let offset = if alpha.numel() == 1 {
                args.push(alpha.data[0].clone());
                OffsetKind::Scalar
            } else {
                args.extend(alpha.data.iter().cloned());
                OffsetKind::PerRow
            };
            let noise = if sigma.numel() == 1 {
                args.push(sigma.data[0].clone());
                NoiseKind::SharedSigma
            } else {
                args.extend(sigma.data.iter().map(|s| s.clone().ln() * Expr::c(2.0)));
                NoiseKind::PerRowLogVariance
            };
            let spec = LinearGaussianSpec {
                y: ys,
                design,
                n,
                p: k,
                offset,
                noise,
                hoisted: None,
            };
            self.add_factor(
                format!("normal_id_glm#{index}"),
                FactorKind::LinearGaussian(Box::new(spec)),
                &args,
            )?;
            return Ok(());
        }
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let specs = etas
            .into_iter()
            .enumerate()
            .map(|(r, eta)| (FactorKind::Normal, vec![bcast(y, r), eta, bcast(sigma, r)]))
            .collect();
        self.add_all("normal_id_glm", index, specs)
    }

    /// `y ~ categorical_logit(theta)` / `y ~ categorical(theta)`: one factor per trial.
    /// `theta` may be a shared vector (one category vector for every trial), a matrix
    /// `[N, K]` (row `i` is trial `i`, stored column-major), or a 2-D array (row-major).
    fn categorical(&mut self, d: &str, y: &Tensor, theta: &Tensor, index: usize) -> IrResult<()> {
        let ys = y.consts()?;
        let n_trials = ys.len();
        // (row, category) -> flat index into theta.data.
        let (n_cat, at): (usize, Box<dyn Fn(usize, usize) -> usize>) = match theta.kind {
            Kind::Matrix if theta.shape.len() == 2 => {
                let (rows, cols) = (theta.shape[0], theta.shape[1]);
                if rows != n_trials {
                    return Err(IrError::Data(format!(
                        "{d}: theta has {rows} rows for {n_trials} trials"
                    )));
                }
                (cols, Box::new(move |i, j| i + rows * j))
            }
            Kind::Array(_) if theta.shape.len() == 2 => {
                let (rows, cols) = (theta.shape[0], theta.shape[1]);
                if rows != n_trials {
                    return Err(IrError::Data(format!(
                        "{d}: theta has {rows} rows for {n_trials} trials"
                    )));
                }
                (cols, Box::new(move |i, j| i * cols + j))
            }
            Kind::Vector | Kind::RowVector | Kind::Array(_) => {
                // One shared category vector for all trials.
                (theta.numel(), Box::new(move |_i, j| j))
            }
            Kind::Scalar | Kind::Matrix => {
                return Err(IrError::Data(format!(
                    "{d}: theta is not a category vector/matrix"
                )));
            }
        };
        if n_cat < 2 {
            return Err(IrError::Data(format!("{d}: need at least 2 categories")));
        }
        let mut specs = Vec::with_capacity(n_trials);
        for (i, &kv) in ys.iter().enumerate() {
            if kv.fract().abs() > 0.0 || kv < 1.0 {
                return Err(IrError::Data(format!(
                    "{d}: outcome {kv} outside 1..={n_cat}"
                )));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let kk = kv as usize;
            if kk > n_cat {
                return Err(IrError::Data(format!(
                    "{d}: outcome {kv} outside 1..={n_cat}"
                )));
            }
            let args: Vec<Expr> = (0..n_cat).map(|j| theta.data[at(i, j)].clone()).collect();
            let kind = if d == "categorical_logit" {
                FactorKind::CategoricalLogit { k: kk, n_cat }
            } else {
                FactorKind::Categorical { k: kk, n_cat }
            };
            specs.push((kind, args));
        }
        self.add_all(d, index, specs)
    }

    /// `y ~ bernoulli_logit_glm(x, alpha, beta)`: one [`FactorKind::BernoulliLogit`] per row
    /// with the linear predictor `alpha_i + (X beta)_i` (via `ConstMatMul` in density mode).
    fn bernoulli_logit_glm(&mut self, vals: &[Tensor], index: usize) -> IrResult<()> {
        let (y, x, alpha, beta) = (&vals[0], &vals[1], &vals[2], &vals[3]);
        let (n, k) = glm_shape(x)?;
        glm_check("bernoulli_logit_glm", n, k, y, alpha, beta)?;
        let ys = y.consts()?;
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let mut specs = Vec::with_capacity(n);
        for (r, eta) in etas.into_iter().enumerate() {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            let success = (yr - 1.0).abs() == 0.0;
            if !(success || yr == 0.0) {
                return Err(IrError::Data(format!(
                    "bernoulli_logit_glm outcome {yr} outside {{0, 1}}"
                )));
            }
            specs.push((FactorKind::BernoulliLogit { y: success }, vec![eta]));
        }
        self.add_all("bernoulli_logit_glm", index, specs)
    }

    /// `y ~ poisson_log_glm(x, alpha, beta)`: one [`FactorKind::Poisson`] per row with
    /// log-rate `alpha_i + (X beta)_i` (via `ConstMatMul` in density mode).
    fn poisson_log_glm(&mut self, vals: &[Tensor], index: usize) -> IrResult<()> {
        let (y, x, alpha, beta) = (&vals[0], &vals[1], &vals[2], &vals[3]);
        let (n, k) = glm_shape(x)?;
        glm_check("poisson_log_glm", n, k, y, alpha, beta)?;
        let ys = y.consts()?;
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let mut specs = Vec::with_capacity(n);
        for (r, eta) in etas.into_iter().enumerate() {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            if yr < 0.0 || yr.fract().abs() > 0.0 {
                return Err(IrError::Data(format!("poisson_log_glm count {yr}")));
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let k_cnt = yr as u64;
            specs.push((FactorKind::Poisson { k: k_cnt }, vec![eta.exp()]));
        }
        self.add_all("poisson_log_glm", index, specs)
    }

    /// `y ~ neg_binomial_2_log(eta, phi)`: stable log-space negative binomial likelihood.
    fn neg_binomial_2_log(&mut self, vals: &[Tensor], index: usize) -> IrResult<()> {
        let (y, eta, phi) = (&vals[0], &vals[1], &vals[2]);
        let ys = y.consts()?;
        let n = ys.len().max(eta.numel()).max(phi.numel());
        if (ys.len() != 1 && ys.len() != n)
            || (eta.numel() != 1 && eta.numel() != n)
            || (phi.numel() != 1 && phi.numel() != n)
        {
            return Err(IrError::Data(format!(
                "neg_binomial_2_log: mismatched argument sizes vs {n}"
            )));
        }
        let mut specs = Vec::with_capacity(n);
        for r in 0..n {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            if yr < 0.0 || yr.fract().abs() > 0.0 {
                return Err(IrError::Data(format!("neg_binomial_2_log count {yr}")));
            }
            let term = neg_binomial_2_log_term(yr, bcast(eta, r), bcast(phi, r));
            specs.push((FactorKind::Expression, vec![term]));
        }
        self.add_all("neg_binomial_2_log", index, specs)
    }

    /// `y ~ neg_binomial_2_log_glm(x, alpha, beta, phi)`: negative binomial GLM via `glm_etas`.
    fn neg_binomial_2_log_glm(&mut self, vals: &[Tensor], index: usize) -> IrResult<()> {
        let (y, x, alpha, beta, phi) = (&vals[0], &vals[1], &vals[2], &vals[3], &vals[4]);
        let (n, k) = glm_shape(x)?;
        glm_check("neg_binomial_2_log_glm", n, k, y, alpha, beta)?;
        if phi.numel() != 1 && phi.numel() != n {
            return Err(IrError::Data(format!(
                "neg_binomial_2_log_glm: phi size {} vs {n}",
                phi.numel()
            )));
        }
        let ys = y.consts()?;
        let etas = self.glm_etas(x, n, alpha, beta)?;
        let mut specs = Vec::with_capacity(n);
        for (r, eta) in etas.into_iter().enumerate() {
            let yr = ys[if ys.len() == 1 { 0 } else { r }];
            if yr < 0.0 || yr.fract().abs() > 0.0 {
                return Err(IrError::Data(format!("neg_binomial_2_log_glm count {yr}")));
            }
            let term = neg_binomial_2_log_term(yr, eta, bcast(phi, r));
            specs.push((FactorKind::Expression, vec![term]));
        }
        self.add_all("neg_binomial_2_log_glm", index, specs)
    }

    /// One opaque leaf per element of a vectorized statement whose arguments are white-box
    /// (arguments are the element expressions, so a backend can evaluate each leaf).
    fn elementwise_opaque(
        &mut self,
        d: &str,
        vals: &[Tensor],
        index: usize,
        err: &IrError,
    ) -> Option<()> {
        let len = vals.iter().map(Tensor::numel).max().unwrap_or(1);
        if vals.iter().any(|v| v.numel() != 1 && v.numel() != len) {
            return None;
        }
        for i in 0..len {
            let args: Vec<Expr> = vals.iter().map(|v| bcast(v, i)).collect();
            let label = if len == 1 {
                format!("{d}#{index}")
            } else {
                format!("{d}#{index}[{}]", i + 1)
            };
            let leaf = FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                name: format!("{d}_lpdf: {err}"),
                handle: None,
            });
            self.add_factor(label, leaf, &args).ok()?;
        }
        Some(())
    }

    fn add_all(
        &mut self,
        d: &str,
        index: usize,
        specs: Vec<(FactorKind, Vec<Expr>)>,
    ) -> IrResult<()> {
        let n = specs.len();
        for (i, (kind, args)) in specs.into_iter().enumerate() {
            let label = if n == 1 {
                format!("{d}#{index}")
            } else {
                format!("{d}#{index}[{}]", i + 1)
            };
            self.add_factor(label, kind, &args)?;
        }
        Ok(())
    }
}

/// `(rows, cols)` of a GLM design (`matrix[n, k]`, or a `row_vector[k]` single row).
fn glm_shape(x: &Tensor) -> IrResult<(usize, usize)> {
    match x.kind {
        Kind::Matrix => Ok((x.shape[0], x.shape[1])),
        Kind::RowVector => Ok((1, x.numel())),
        _ => Err(unsupported("GLM design must be a matrix or row vector")),
    }
}

/// Storage index of design entry `(r, j)` (matrices are column-major).
fn glm_index(x: &Tensor, n: usize, r: usize, j: usize) -> usize {
    if x.kind == Kind::Matrix { r + n * j } else { j }
}

/// Size checks shared by the GLM lowerings (`y` and `alpha` may broadcast).
fn glm_check(
    d: &str,
    n: usize,
    k: usize,
    y: &Tensor,
    alpha: &Tensor,
    beta: &Tensor,
) -> IrResult<()> {
    let bad = |what: &str, got: usize, want: usize| {
        Err(IrError::Data(format!("{d}: {what} size {got} vs {want}")))
    };
    if y.numel() != n && y.numel() != 1 {
        return bad("outcome", y.numel(), n);
    }
    if alpha.numel() != n && alpha.numel() != 1 {
        return bad("intercept", alpha.numel(), n);
    }
    if beta.numel() != k {
        return bad("coefficient", beta.numel(), k);
    }
    Ok(())
}

/// Linear predictor `alpha_r + sum_j x_rj beta_j` of row `r`.
fn glm_eta(x: &Tensor, n: usize, alpha: &Tensor, beta: &Tensor, r: usize) -> Expr {
    let k = beta.numel();
    bcast(alpha, r)
        + sum_e((0..k).map(|j| mul_e(x.data[glm_index(x, n, r, j)].clone(), beta.data[j].clone())))
}

/// Bound symbolic `Expr` tree size and depth so recursive loops (e.g. HMM forward
/// `log_sum_exp`) and deep scalar accumulators lower cleanly to L1 `OpaqueLeaf` in
/// milliseconds without overflowing the stack.
fn expr_nodes_exceed(e: &Expr, limit: usize) -> bool {
    let (size, depth_exceeded) = e.bounded_size_and_depth(limit, MAX_EXPR_DEPTH);
    depth_exceeded || size > limit
}

/// Scalar products formed by `Times__` on two non-scalar operands (`0` for anything else).
fn matmul_cost(name: &str, v: &[Tensor]) -> usize {
    if name != "Times__" || v.len() != 2 || v[0].is_scalar() || v[1].is_scalar() {
        return 0;
    }
    let inner = match v[0].kind {
        Kind::Matrix => v[0].shape[1],
        Kind::RowVector => v[0].numel(),
        _ => 1,
    };
    v[0].numel()
        .saturating_mul(v[1].numel())
        .checked_div(inner)
        .unwrap_or(0)
}

/// Split `e` at its top-level `+`, `-` and unary signs into `(negated, summand)` pairs, left
/// to right. Only valid for scalar `e`, whose operands are then scalars too.
fn additive_summands<'a>(e: &'a Sexp, negated: bool, out: &mut Vec<(bool, &'a Sexp)>) {
    if let Some((op, args)) = stanlib_call(e) {
        match (op, args) {
            ("Plus__" | "PPlus__", [a]) => return additive_summands(a, negated, out),
            ("Minus__" | "PMinus__", [a]) => return additive_summands(a, !negated, out),
            ("Plus__", [a, b]) => {
                additive_summands(a, negated, out);
                return additive_summands(b, negated, out);
            }
            ("Minus__", [a, b]) => {
                additive_summands(a, negated, out);
                return additive_summands(b, !negated, out);
            }
            _ => {}
        }
    }
    if e.head() == Some("Promotion")
        && let Some(inner) = e.list().and_then(|l| l.get(1))
    {
        return additive_summands(inner, negated, out);
    }
    out.push((negated, e));
}

/// Name and arguments of a Stan library call.
fn stanlib_call(e: &Sexp) -> Option<(&str, &[Sexp])> {
    if e.head() != Some("FunApp") {
        return None;
    }
    let l = e.list()?;
    let f = l.get(1)?;
    if f.head() != Some("StanLib") {
        return None;
    }
    Some((
        f.list()?.get(1)?.atom()?,
        l.get(2).and_then(Sexp::list).unwrap_or(&[]),
    ))
}

/// Stable `ln(e^a + e^b)` handling `-inf` endpoints and extreme separation cleanly.
fn log_add_exp(a: Expr, b: Expr) -> Expr {
    a.log_add_exp(b)
}

/// Stable log-PMF of `neg_binomial_2_log(y | eta, phi)` for integer count `y >= 0`:
/// `lgamma(y + phi) - lgamma(phi) - lgamma(y + 1) + y * eta + phi * ln(phi) - (y + phi) * log_add_exp(eta, ln(phi))`.
fn neg_binomial_2_log_term(y: f64, eta: Expr, phi: Expr) -> Expr {
    let c = Expr::c;
    let lg = |e: Expr| e.apply(UnOp::Lgamma);
    let log_phi = phi.clone().ln();
    let lse = log_add_exp(eta.clone(), log_phi.clone());
    let y_plus_phi = c(y) + phi.clone();
    let base = phi.clone() * log_phi
        - y_plus_phi.clone() * lse
        - c(numenomics_core::special::lgamma(y + 1.0));
    if y == 0.0 {
        base
    } else {
        lg(y_plus_phi) - lg(phi) + c(y) * eta + base
    }
}

/// Expression-valued (summed, vectorized) log-density for use inside other expressions
/// (`log_mix(theta, normal_lpdf(..), ..)`, `log_sum_exp`, user arithmetic on densities).
/// Normalizing constants are always kept (`_lupdf` equals `_lpdf`, as for `~` statements).
fn lpdf_expr(name: &str, v: &[Tensor]) -> Option<IrResult<Tensor>> {
    let base = ["_lupdf", "_lpdf", "_lupmf", "_lpmf"]
        .iter()
        .find_map(|suf| name.strip_suffix(suf))?;
    let arity = match base {
        "std_normal" => 1,
        "exponential" | "bernoulli_logit" | "poisson_log" => 2,
        "normal" | "cauchy" | "lognormal" | "gamma" | "inv_gamma" | "beta"
        | "neg_binomial_2_log" => 3,
        "student_t" => 4,
        _ => return None,
    };
    Some(lpdf_sum(name, base, arity, v))
}

/// Static non-negativity proof for expression-form `exponential_lpdf` outcomes.
fn expr_nonnegative(e: &Expr) -> bool {
    use crate::graph::BinOp;
    match e {
        Expr::Const(v) => v.is_finite() && *v >= 0.0,
        Expr::Un(UnOp::Exp | UnOp::Square | UnOp::Sqrt | UnOp::Softplus | UnOp::Sigmoid, _) => true,
        Expr::Bin(BinOp::Add | BinOp::Mul | BinOp::Div, l, r) => {
            expr_nonnegative(l) && expr_nonnegative(r)
        }
        _ => false,
    }
}

/// Body of [`lpdf_expr`] for a recognized family `base` of the given arity.
fn lpdf_sum(name: &str, base: &str, arity: usize, v: &[Tensor]) -> IrResult<Tensor> {
    if v.len() != arity {
        return Err(unsupported(format!("{name} with {} arguments", v.len())));
    }
    let len = v.iter().map(Tensor::numel).max().unwrap_or(1);
    if v.iter().any(|t| t.numel() != 1 && t.numel() != len) {
        return Err(IrError::Data(format!("{name}: mismatched argument sizes")));
    }
    if base == "exponential" && (0..len).any(|i| !expr_nonnegative(&bcast(&v[0], i))) {
        return Err(unsupported(format!(
            "{name}: outcome is not statically nonnegative"
        )));
    }
    let c = Expr::c;
    let lg = |e: Expr| e.apply(UnOp::Lgamma);
    let terms = (0..len).map(|i| {
        let a = |j: usize| bcast(&v[j], i);
        match base {
            "std_normal" => c(-0.5) * a(0).square() - c(numenomics_core::special::HALF_LN_2PI),
            "normal" => {
                let z = (a(0) - a(1)) / a(2);
                c(-0.5) * z.square() - a(2).ln() - c(numenomics_core::special::HALF_LN_2PI)
            }
            "cauchy" => {
                let z = (a(0) - a(1)) / a(2);
                -c(numenomics_core::special::LN_PI) - a(2).ln() - z.square().apply(UnOp::Ln1p)
            }
            "lognormal" => {
                let lx = a(0).ln();
                let z = (lx.clone() - a(1)) / a(2);
                c(-0.5) * z.square() - a(2).ln() - c(numenomics_core::special::HALF_LN_2PI) - lx
            }
            "exponential" => a(1).ln() - a(1) * a(0),
            "bernoulli_logit" => a(0) * a(1) - a(1).softplus(),
            "poisson_log" => a(0) * a(1) - a(1).exp() - lg(a(0) + c(1.0)),
            "gamma" => a(1) * a(2).ln() - lg(a(1)) + (a(1) - c(1.0)) * a(0).ln() - a(2) * a(0),
            "inv_gamma" => a(1) * a(2).ln() - lg(a(1)) - (a(1) + c(1.0)) * a(0).ln() - a(2) / a(0),
            "beta" => {
                (a(1) - c(1.0)) * a(0).ln()
                    + (a(2) - c(1.0)) * (-a(0)).apply(UnOp::Ln1p)
                    + lg(a(1) + a(2))
                    - lg(a(1))
                    - lg(a(2))
            }
            "neg_binomial_2_log" => {
                let (y, eta, phi) = (a(0), a(1), a(2));
                if let Some(yv) = y.as_const() {
                    neg_binomial_2_log_term(yv, eta, phi)
                } else {
                    let log_phi = phi.clone().ln();
                    let lse = log_add_exp(eta.clone(), log_phi.clone());
                    let y_plus_phi = y.clone() + phi.clone();
                    lg(y_plus_phi.clone()) - lg(phi.clone()) - lg(y.clone() + c(1.0))
                        + y * eta
                        + phi * log_phi
                        - y_plus_phi * lse
                }
            }
            // student_t(x | nu, mu, sigma)
            _ => {
                let z = (a(0) - a(2)) / a(3);
                let half_nu1 = c(0.5) * (a(1) + c(1.0));
                lg(half_nu1.clone())
                    - lg(c(0.5) * a(1))
                    - c(0.5) * (c(core::f64::consts::PI) * a(1)).ln()
                    - a(3).ln()
                    - half_nu1 * (z.square() / a(1)).apply(UnOp::Ln1p)
            }
        }
    });
    Ok(Tensor::scalar(sum_e(terms), false))
}

/// Constant-argument `*_lcdf` / `*_lccdf` evaluation (covers standard `brms` half-distribution
/// truncation normalizers such as `student_t_lccdf(0 | 3, 0, 10)`). Non-constant arguments
/// return `None` so callers keep the conservative opaque-leaf fallback.
fn const_lcdf_lccdf_expr(name: &str, v: &[Tensor]) -> Option<IrResult<Tensor>> {
    let (base, is_ccdf) = if let Some(b) = name.strip_suffix("_lccdf") {
        (b, true)
    } else {
        (name.strip_suffix("_lcdf")?, false)
    };
    let arity = match base {
        "std_normal" => 1,
        "exponential" => 2,
        "normal" | "cauchy" => 3,
        "student_t" => 4,
        "wiener" if is_ccdf => 5,
        _ => return None,
    };
    if v.len() != arity {
        return Some(Err(unsupported(format!(
            "{name} with {} arguments",
            v.len()
        ))));
    }
    let len = v.iter().map(Tensor::numel).max().unwrap_or(1);
    if v.iter().any(|t| t.numel() != 1 && t.numel() != len) {
        return Some(Err(IrError::Data(format!(
            "{name}: mismatched argument sizes"
        ))));
    }
    let mut const_args = Vec::with_capacity(arity);
    for t in v {
        let Ok(cs) = t.consts() else {
            return None;
        };
        const_args.push(cs);
    }
    let mut total = 0.0_f64;
    for i in 0..len {
        let a = |j: usize| {
            let cs = &const_args[j];
            if cs.len() == 1 { cs[0] } else { cs[i] }
        };
        let term = match base {
            "std_normal" => {
                let z = a(0);
                if is_ccdf {
                    numenomics_core::special::normal_lccdf(z)
                } else {
                    numenomics_core::special::normal_lccdf(-z)
                }
            }
            "normal" => {
                let (y, mu, sigma) = (a(0), a(1), a(2));
                if !(sigma > 0.0 && sigma.is_finite()) {
                    return Some(Err(unsupported(format!("{name}: non-positive scale"))));
                }
                let z = (y - mu) / sigma;
                if is_ccdf {
                    numenomics_core::special::normal_lccdf(z)
                } else {
                    numenomics_core::special::normal_lccdf(-z)
                }
            }
            "cauchy" => {
                let (y, mu, sigma) = (a(0), a(1), a(2));
                if !(sigma > 0.0 && sigma.is_finite()) {
                    return Some(Err(unsupported(format!("{name}: non-positive scale"))));
                }
                let z = (y - mu) / sigma;
                let s = if is_ccdf { -z } else { z };
                if s >= 0.0 {
                    (0.5 + s.atan() / core::f64::consts::PI).ln()
                } else {
                    ((-s).recip().atan() / core::f64::consts::PI).ln()
                }
            }
            "exponential" => {
                let (y, beta) = (a(0), a(1));
                if !(beta > 0.0 && beta.is_finite()) {
                    return Some(Err(unsupported(format!("{name}: non-positive rate"))));
                }
                if y <= 0.0 {
                    if is_ccdf { 0.0 } else { f64::NEG_INFINITY }
                } else if is_ccdf {
                    -beta * y
                } else {
                    (-(-beta * y).exp_m1()).ln()
                }
            }
            "wiener" => {
                let v = crate::wiener::wiener_lccdf(a(0), a(1), a(2), a(3), a(4));
                if !v.is_finite() {
                    return Some(Err(unsupported(format!(
                        "{name}: invalid wiener_lccdf domain"
                    ))));
                }
                v
            }
            // student_t(y | nu, mu, sigma)
            _ => {
                let (y, nu, mu, sigma) = (a(0), a(1), a(2), a(3));
                if !(nu > 0.0 && nu.is_finite() && sigma > 0.0 && sigma.is_finite()) {
                    return Some(Err(unsupported(format!(
                        "{name}: non-positive dof or scale"
                    ))));
                }
                let z = (y - mu) / sigma;
                if z == 0.0 {
                    -core::f64::consts::LN_2
                } else {
                    let z2 = z * z;
                    let denom = nu + z2;
                    let x = nu / denom;
                    let one_minus_x = z2 / denom;
                    // Reject extreme degrees of freedom or tail regimes where `x` or `1 - x`
                    // loses precision in the incomplete beta function (Sol R2 S4).
                    if !(nu <= 1e6 && x > 1e-12 && one_minus_x > 1e-12) {
                        return Some(Err(unsupported(format!(
                            "{name}: numerical regime outside constant lccdf/lcdf domain"
                        ))));
                    }
                    let tail_p =
                        0.5 * numenomics_core::special::beta_inc(0.5 * nu, 0.5, x, one_minus_x);
                    if (is_ccdf && z > 0.0) || (!is_ccdf && z < 0.0) {
                        tail_p.ln()
                    } else {
                        (-tail_p).ln_1p()
                    }
                }
            }
        };
        if !term.is_finite() {
            return Some(Err(unsupported(format!("{name}: non-finite value"))));
        }
        total += term;
    }
    Some(Ok(Tensor::scalar(Expr::Const(total), false)))
}

fn lit(x: f64) -> Sexp {
    Sexp::List(vec![
        Sexp::Atom("Lit".into()),
        Sexp::Atom("Real".into()),
        Sexp::Atom(format!("{x}")),
    ])
}

fn bcast(t: &Tensor, i: usize) -> Expr {
    if t.numel() == 1 {
        t.data[0].clone()
    } else {
        t.data[i].clone()
    }
}

fn collect_vars(e: &Sexp, out: &mut BTreeSet<String>) {
    if let Some(l) = e.list() {
        if l.len() == 2
            && l[0].atom() == Some("Var")
            && let Some(n) = l[1].atom()
        {
            out.insert(n.to_string());
        }
        for x in l {
            collect_vars(x, out);
        }
    }
}

fn flatten_json(v: &Json, out: &mut Vec<f64>, name: &str) -> IrResult<()> {
    match v {
        Json::Number(n) => {
            out.push(
                n.as_f64()
                    .ok_or_else(|| IrError::Data(format!("`{name}`: bad number")))?,
            );
            Ok(())
        }
        Json::Array(a) => a.iter().try_for_each(|x| flatten_json(x, out, name)),
        Json::String(s) => {
            let x = match s.as_str() {
                "inf" | "Inf" | "Infinity" => f64::INFINITY,
                "-inf" | "-Inf" | "-Infinity" => f64::NEG_INFINITY,
                "NaN" | "nan" => f64::NAN,
                _ => return Err(IrError::Data(format!("`{name}`: non-numeric string"))),
            };
            out.push(x);
            Ok(())
        }
        _ => Err(IrError::Data(format!("`{name}`: unsupported JSON value"))),
    }
}

/// `y ~ normal(A x, sigma)` with data `y`, data design `A` (exact constant coefficients of
/// every parameter slot in the mean) and a shared `sigma`.
fn recognize_linear_gaussian(
    y: &Tensor,
    mean: &Tensor,
    sigma: &Tensor,
) -> Option<(LinearGaussianSpec, Vec<Expr>)> {
    let ys = y.consts().ok()?;
    let n = ys.len();
    if n < 2 || sigma.numel() != 1 || mean.numel() != n {
        return None;
    }
    let cols = mean.slots();
    if cols.is_empty() {
        return None;
    }
    let p = cols.len();
    let w_index = |s: usize| cols.iter().position(|&c| c == s);
    let mut design = vec![0.0; n * p];
    let mut yy = Vec::with_capacity(n);
    for (r, m) in mean.data.iter().enumerate() {
        let mut tape = LocalTape::new();
        let root = tape.push_expr(m);
        let form = tape.affine(root, &w_index)?;
        let off = tape.to_expr(form.offset).as_const()?;
        for (k, c) in form.terms {
            design[r * p + k] += tape.to_expr(c).as_const()?;
        }
        yy.push(ys[r] - off);
    }
    let mut args: Vec<Expr> = cols.iter().map(|&s| Expr::Slot(s)).collect();
    args.push(sigma.data[0].clone());
    Some((
        LinearGaussianSpec {
            y: yy,
            design,
            n,
            p,
            offset: OffsetKind::None,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        },
        args,
    ))
}

// =======================================================================================
// Stan library (symbolic)
// =======================================================================================

fn zip(a: &Tensor, b: &Tensor, f: &dyn Fn(Expr, Expr) -> Expr, int: bool) -> IrResult<Tensor> {
    let (kind, shape, n) = match (a.is_scalar(), b.is_scalar()) {
        (true, true) => (Kind::Scalar, vec![], 1),
        (true, false) => (b.kind, b.shape.clone(), b.numel()),
        (false, true) => (a.kind, a.shape.clone(), a.numel()),
        (false, false) => {
            if a.shape != b.shape {
                return Err(unsupported(format!(
                    "shape mismatch {:?} vs {:?}",
                    a.shape, b.shape
                )));
            }
            (a.kind, a.shape.clone(), a.numel())
        }
    };
    let data = (0..n).map(|i| f(bcast(a, i), bcast(b, i))).collect();
    Ok(Tensor {
        kind,
        shape,
        data,
        int,
    })
}

/// `{a, b, ...}` of equally shaped containers, or the matrix with rows `[a; b; ...]`.
fn stack(array: bool, parts: &[Tensor]) -> IrResult<Tensor> {
    let first = &parts[0];
    if parts
        .iter()
        .any(|p| (p.kind, &p.shape) != (first.kind, &first.shape))
    {
        return Err(unsupported("container of differently shaped values"));
    }
    if array {
        // Arrays are stored row-major throughout, matrices inside them included.
        let rows = |p: &Tensor| match p.kind {
            Kind::Matrix => transpose(p).map(|t| t.data),
            _ => Ok(p.data.clone()),
        };
        return Ok(Tensor {
            kind: first.kind.array_of(),
            shape: [&[parts.len()], &first.shape[..]].concat(),
            data: parts
                .iter()
                .map(rows)
                .collect::<IrResult<Vec<_>>>()?
                .concat(),
            int: parts.iter().all(|p| p.int),
        });
    }
    if first.kind != Kind::RowVector {
        return Err(unsupported("matrix of rows that are not row vectors"));
    }
    let cols = first.numel();
    Ok(Tensor {
        kind: Kind::Matrix,
        shape: vec![parts.len(), cols],
        data: (0..cols)
            .flat_map(|j| parts.iter().map(move |p| p.data[j].clone()))
            .collect(),
        int: false,
    })
}

fn cmp(a: &Tensor, b: &Tensor, f: fn(f64, f64) -> bool) -> IrResult<Tensor> {
    let (x, y) = (a.as_const()?, b.as_const()?);
    Ok(Tensor::scalar(
        Expr::Const(if f(x, y) { 1.0 } else { 0.0 }),
        true,
    ))
}

fn int_op(a: &Tensor, b: &Tensor, f: fn(i64, i64) -> Option<i64>) -> IrResult<Tensor> {
    let r = f(a.as_int()?, b.as_int()?)
        .ok_or_else(|| IrError::Data("integer division by zero".into()))?;
    #[allow(clippy::cast_precision_loss)]
    Ok(Tensor::scalar(Expr::Const(r as f64), true))
}

fn matmul(a: &Tensor, b: &Tensor) -> IrResult<Tensor> {
    use Kind::{Matrix, RowVector, Vector};
    match (a.kind, b.kind) {
        (RowVector, Vector) => {
            if a.numel() != b.numel() {
                return Err(unsupported("dot size mismatch"));
            }
            Ok(Tensor::scalar(
                sum_e((0..a.numel()).map(|i| mul_e(a.data[i].clone(), b.data[i].clone()))),
                false,
            ))
        }
        (Matrix, Vector) => {
            let (r, k) = (a.shape[0], a.shape[1]);
            if k != b.numel() {
                return Err(unsupported("matrix-vector size mismatch"));
            }
            let data = (0..r)
                .map(|i| sum_e((0..k).map(|j| mul_e(a.data[i + r * j].clone(), b.data[j].clone()))))
                .collect();
            Ok(Tensor::vector(Vector, data, false))
        }
        (RowVector, Matrix) => {
            let (k, c) = (b.shape[0], b.shape[1]);
            if k != a.numel() {
                return Err(unsupported("row-vector-matrix size mismatch"));
            }
            let data = (0..c)
                .map(|j| sum_e((0..k).map(|i| mul_e(a.data[i].clone(), b.data[i + k * j].clone()))))
                .collect();
            Ok(Tensor::vector(RowVector, data, false))
        }
        (Matrix, Matrix) => {
            let (r, k, c) = (a.shape[0], a.shape[1], b.shape[1]);
            if k != b.shape[0] {
                return Err(unsupported("matrix-matrix size mismatch"));
            }
            let mut data = vec![Expr::Const(0.0); r * c];
            for j in 0..c {
                for i in 0..r {
                    data[i + r * j] = sum_e(
                        (0..k).map(|l| mul_e(a.data[i + r * l].clone(), b.data[l + k * j].clone())),
                    );
                }
            }
            Ok(Tensor {
                kind: Matrix,
                shape: vec![r, c],
                data,
                int: false,
            })
        }
        (Vector, RowVector) => {
            let (r, c) = (a.numel(), b.numel());
            let mut data = vec![Expr::Const(0.0); r * c];
            for j in 0..c {
                for i in 0..r {
                    data[i + r * j] = mul_e(a.data[i].clone(), b.data[j].clone());
                }
            }
            Ok(Tensor {
                kind: Matrix,
                shape: vec![r, c],
                data,
                int: false,
            })
        }
        _ => Err(unsupported(format!(
            "product of {:?} and {:?}",
            a.kind, b.kind
        ))),
    }
}

fn transpose(a: &Tensor) -> IrResult<Tensor> {
    match a.kind {
        Kind::Scalar => Ok(a.clone()),
        Kind::Vector => Ok(Tensor {
            kind: Kind::RowVector,
            ..a.clone()
        }),
        Kind::RowVector => Ok(Tensor {
            kind: Kind::Vector,
            ..a.clone()
        }),
        Kind::Matrix => {
            let (r, c) = (a.shape[0], a.shape[1]);
            let mut data = vec![Expr::Const(0.0); r * c];
            for i in 0..r {
                for j in 0..c {
                    data[j + c * i] = a.data[i + r * j].clone();
                }
            }
            Ok(Tensor {
                kind: Kind::Matrix,
                shape: vec![c, r],
                data,
                int: a.int,
            })
        }
        Kind::Array(_) => Err(unsupported("transpose of an array")),
    }
}

#[allow(clippy::too_many_lines)]
fn stanlib(name: &str, v: &[Tensor]) -> IrResult<Tensor> {
    let arg = |i: usize| {
        v.get(i)
            .ok_or_else(|| unsupported(format!("{name}: missing argument {i}")))
    };
    let un = |op: UnOp| -> IrResult<Tensor> { Ok(arg(0)?.map(&|e| e.apply(op))) };
    let both_int = v.len() == 2 && v[0].int && v[1].int;
    match name {
        "Plus__" if v.len() == 1 => Ok(v[0].clone()),
        "PPlus__" => Ok(arg(0)?.clone()),
        "Plus__" => zip(arg(0)?, arg(1)?, &|a, b| a + b, both_int),
        "Minus__" | "PMinus__" if v.len() == 1 => {
            let mut t = v[0].map(&|e| -e);
            t.int = v[0].int;
            Ok(t)
        }
        "Minus__" => zip(arg(0)?, arg(1)?, &|a, b| a - b, both_int),
        "Times__" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if a.is_scalar() || b.is_scalar() {
                zip(a, b, &mul_e, both_int)
            } else {
                matmul(a, b)
            }
        }
        "EltTimes__" => zip(arg(0)?, arg(1)?, &mul_e, both_int),
        "Divide__" | "EltDivide__" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if both_int && a.is_scalar() && b.is_scalar() {
                return int_op(a, b, i64::checked_div);
            }
            if !b.is_scalar() && name == "Divide__" && !a.is_scalar() {
                return Err(unsupported("matrix division"));
            }
            zip(a, b, &|x, y| x / y, false)
        }
        "IntDivide__" => int_op(arg(0)?, arg(1)?, i64::checked_div),
        "Modulus__" | "Modulo__" => int_op(arg(0)?, arg(1)?, i64::checked_rem),
        "Pow__" | "EltPow__" | "pow" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if let (true, Ok(k)) = (b.is_scalar(), b.as_int())
                && let Ok(k) = i32::try_from(k)
            {
                let mut t = a.map(&|e| e.powi(k));
                t.int = a.int && k >= 0;
                return Ok(t);
            }
            zip(a, b, &|x, y| (y * x.ln()).exp(), false)
        }
        "Transpose__" | "transpose" => transpose(arg(0)?),
        "Less__" => cmp(arg(0)?, arg(1)?, |a, b| a < b),
        "Leq__" => cmp(arg(0)?, arg(1)?, |a, b| a <= b),
        "Greater__" => cmp(arg(0)?, arg(1)?, |a, b| a > b),
        "Geq__" => cmp(arg(0)?, arg(1)?, |a, b| a >= b),
        "Equals__" => cmp(arg(0)?, arg(1)?, |a, b| (a - b).abs() == 0.0),
        "NEquals__" => cmp(arg(0)?, arg(1)?, |a, b| (a - b).abs() > 0.0),
        "PNot__" => {
            let x = arg(0)?.as_const()?;
            Ok(Tensor::scalar(
                Expr::Const(if x.abs() > 0.0 { 0.0 } else { 1.0 }),
                true,
            ))
        }
        "And__" | "Or__" => {
            let (a, b) = (
                arg(0)?.as_const()?.abs() > 0.0,
                arg(1)?.as_const()?.abs() > 0.0,
            );
            let r = if name == "And__" { a && b } else { a || b };
            Ok(Tensor::scalar(Expr::Const(if r { 1.0 } else { 0.0 }), true))
        }
        "exp" => un(UnOp::Exp),
        "log" => un(UnOp::Ln),
        "sqrt" => un(UnOp::Sqrt),
        "square" => un(UnOp::Square),
        "inv" => un(UnOp::Recip),
        "inv_sqrt" => Ok(arg(0)?.map(&|e| e.sqrt().recip())),
        "sin" => un(UnOp::Sin),
        "cos" => un(UnOp::Cos),
        "atan" => un(UnOp::Atan),
        "log1p" => un(UnOp::Ln1p),
        "log1m" => Ok(arg(0)?.map(&|e| (-e).apply(UnOp::Ln1p))),
        "expm1" => un(UnOp::Expm1),
        "log1p_exp" => un(UnOp::Softplus),
        "inv_logit" => un(UnOp::Sigmoid),
        "log_inv_logit" => un(UnOp::LogSigmoid),
        "log1m_inv_logit" => Ok(arg(0)?.map(&|e| (-e).log_sigmoid())),
        "logit" => Ok(arg(0)?.map(&|e| e.clone().ln() - (-e).apply(UnOp::Ln1p))),
        "erf" => un(UnOp::Erf),
        "lgamma" => un(UnOp::Lgamma),
        "Phi" => Ok(arg(0)?.map(&|e| e.normal_lcdf().exp())),
        "fma" => {
            let ab = zip(arg(0)?, arg(1)?, &mul_e, false)?;
            zip(&ab, arg(2)?, &|x, y| x + y, false)
        }
        "pi" => Ok(Tensor::scalar(Expr::Const(core::f64::consts::PI), false)),
        "log2" if v.is_empty() => Ok(Tensor::scalar(Expr::Const(core::f64::consts::LN_2), false)),
        "log2" => Ok(arg(0)?.map(&|e| e.ln() * Expr::c(core::f64::consts::LOG2_E))),
        "tanh" => Ok(arg(0)?.map(&|e| Expr::c(2.0) * (Expr::c(2.0) * e).sigmoid() - Expr::c(1.0))),
        "cosh" => Ok(arg(0)?.map(&|e| {
            ((Expr::c(2.0) * e.clone()).softplus() - e - Expr::c(core::f64::consts::LN_2)).exp()
        })),
        "log1m_exp" => Ok(arg(0)?.map(&|e| Expr::c(0.0).log_diff_exp(e))),
        "fmin" => zip(arg(0)?, arg(1)?, &|a, b| a.fmin(b), false),
        "fmax" => zip(arg(0)?, arg(1)?, &|a, b| a.fmax(b), false),
        "hypot" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if a.consts().is_ok() && b.consts().is_ok() {
                zip(
                    a,
                    b,
                    &|x, y| {
                        Expr::c(
                            x.as_const()
                                .unwrap_or(f64::NAN)
                                .hypot(y.as_const().unwrap_or(f64::NAN)),
                        )
                    },
                    false,
                )
            } else {
                Err(unsupported("function `hypot`"))
            }
        }
        "softmax" | "log_softmax" => {
            let x = arg(0)?;
            if x.numel() == 0 {
                return Err(unsupported(format!("{name} of an empty container")));
            }
            let lse = x
                .data
                .iter()
                .cloned()
                .reduce(log_add_exp)
                .expect("non-empty");
            let data = x
                .data
                .iter()
                .map(|xi| {
                    let d = xi.clone() - lse.clone();
                    if name == "softmax" { d.exp() } else { d }
                })
                .collect();
            Ok(Tensor::vector(Kind::Vector, data, false))
        }
        "quad_form" | "quad_form_sym" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if a.kind != Kind::Matrix || a.shape[0] != a.shape[1] {
                return Err(unsupported(format!("{name} requires a square matrix")));
            }
            let ab = matmul(a, b)?;
            match b.kind {
                Kind::Vector if b.numel() == a.shape[0] => {
                    let dot =
                        sum_e((0..b.numel()).map(|i| mul_e(b.data[i].clone(), ab.data[i].clone())));
                    Ok(Tensor::scalar(dot, false))
                }
                Kind::Matrix if b.shape[0] == a.shape[0] => {
                    let bt = transpose(b)?;
                    matmul(&bt, &ab)
                }
                _ => Err(unsupported(format!("{name} shape mismatch"))),
            }
        }
        "abs" | "fabs" => un(UnOp::Abs),
        "sum" => {
            let t = arg(0)?;
            Ok(Tensor::scalar(sum_e(t.data.iter().cloned()), t.int))
        }
        "mean" => {
            let t = arg(0)?;
            if t.numel() == 0 {
                return Err(unsupported("mean of an empty container"));
            }
            #[allow(clippy::cast_precision_loss)]
            let n = t.numel() as f64;
            let total = sum_e(t.data.iter().cloned());
            let val = match total {
                Expr::Const(c) => Expr::Const(c / n),
                other => other * Expr::Const(1.0 / n),
            };
            Ok(Tensor::scalar(val, false))
        }
        "dot_self" => Ok(Tensor::scalar(
            sum_e(arg(0)?.data.iter().map(|e| e.clone().square())),
            false,
        )),
        "dot_product" => {
            let (a, b) = (arg(0)?, arg(1)?);
            if a.numel() != b.numel() {
                return Err(unsupported("dot_product size mismatch"));
            }
            Ok(Tensor::scalar(
                sum_e((0..a.numel()).map(|i| mul_e(a.data[i].clone(), b.data[i].clone()))),
                false,
            ))
        }
        "size" | "num_elements" | "rows" | "cols" => {
            let t = arg(0)?;
            let n = match name {
                "num_elements" => t.numel(),
                "cols" => match t.kind {
                    Kind::Matrix => t.shape[1],
                    Kind::RowVector => t.numel(),
                    _ => 1,
                },
                "rows" => match t.kind {
                    Kind::RowVector => 1,
                    _ => t.shape.first().copied().unwrap_or(1),
                },
                _ => t.shape.first().copied().unwrap_or(1),
            };
            #[allow(clippy::cast_precision_loss)]
            Ok(Tensor::scalar(Expr::Const(n as f64), true))
        }
        "dims" => {
            #[allow(clippy::cast_precision_loss)]
            let dims = arg(0)?.shape.iter().map(|&n| Expr::Const(n as f64));
            Ok(Tensor::vector(
                Kind::Array(Element::Scalar),
                dims.collect(),
                true,
            ))
        }
        "prod" => {
            let t = arg(0)?;
            let product = t.data.iter().cloned().reduce(mul_e);
            let product = product.unwrap_or(Expr::Const(1.0));
            Ok(Tensor::scalar(product, t.int))
        }
        "min" | "max" => {
            let all_const = if v.len() == 1 {
                arg(0)?.consts().ok()
            } else {
                arg(0)?
                    .as_const()
                    .ok()
                    .zip(arg(1)?.as_const().ok())
                    .map(|(a, b)| vec![a, b])
            };
            if let Some(vals) = all_const {
                let r = if name == "min" {
                    vals.iter().copied().fold(f64::INFINITY, f64::min)
                } else {
                    vals.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                };
                Ok(Tensor::scalar(Expr::Const(r), v.iter().all(|t| t.int)))
            } else {
                let items: Vec<Expr> = if v.len() == 1 {
                    arg(0)?.data.clone()
                } else if v.len() == 2 && arg(0)?.is_scalar() && arg(1)?.is_scalar() {
                    vec![arg(0)?.data[0].clone(), arg(1)?.data[0].clone()]
                } else {
                    return Err(unsupported(format!("{name} signature")));
                };
                let combine = |a: Expr, b: Expr| {
                    if name == "min" {
                        Expr::c(0.5) * (a.clone() + b.clone() - (a - b).apply(UnOp::Abs))
                    } else {
                        Expr::c(0.5) * (a.clone() + b.clone() + (a - b).apply(UnOp::Abs))
                    }
                };
                let val = items
                    .into_iter()
                    .reduce(combine)
                    .ok_or_else(|| unsupported(format!("{name} of an empty container")))?;
                Ok(Tensor::scalar(val, false))
            }
        }
        "to_vector" | "to_row_vector" | "to_array_1d" => {
            let t = arg(0)?;
            let kind = match name {
                "to_vector" => Kind::Vector,
                "to_row_vector" => Kind::RowVector,
                _ => Kind::Array(Element::Scalar),
            };
            // to_array_1d of a matrix is column-major as well; arrays are already row-major.
            Ok(Tensor::vector(
                kind,
                t.data.clone(),
                t.int && matches!(kind, Kind::Array(_)),
            ))
        }
        "rep_vector" | "rep_row_vector" | "rep_array" => {
            let x = arg(0)?;
            if !x.is_scalar() {
                return Err(unsupported(format!("{name} of a container")));
            }
            let n = usize::try_from(arg(1)?.as_int()?)
                .map_err(|_| IrError::Data("negative size".into()))?;
            let kind = match name {
                "rep_vector" => Kind::Vector,
                "rep_row_vector" => Kind::RowVector,
                _ => Kind::Array(Element::Scalar),
            };
            Ok(Tensor::vector(
                kind,
                vec![x.data[0].clone(); n],
                x.int && matches!(kind, Kind::Array(_)),
            ))
        }
        "to_matrix" => {
            let t = arg(0)?;
            if v.len() == 3 {
                let r = usize::try_from(arg(1)?.as_int()?)
                    .map_err(|_| IrError::Data("negative size".into()))?;
                let c = usize::try_from(arg(2)?.as_int()?)
                    .map_err(|_| IrError::Data("negative size".into()))?;
                if t.numel() != r * c {
                    return Err(IrError::Data(format!(
                        "to_matrix: {} elements cannot reshape to [{r}, {c}]",
                        t.numel()
                    )));
                }
                Ok(Tensor {
                    kind: Kind::Matrix,
                    shape: vec![r, c],
                    data: t.data.clone(),
                    int: false,
                })
            } else if v.len() == 1 {
                let shape = match t.kind {
                    Kind::Matrix => t.shape.clone(),
                    Kind::RowVector => vec![1, t.numel()],
                    Kind::Vector | Kind::Array(_) => vec![t.numel(), 1],
                    Kind::Scalar => return Err(unsupported("to_matrix of a scalar")),
                };
                Ok(Tensor {
                    kind: Kind::Matrix,
                    shape,
                    data: t.data.clone(),
                    int: false,
                })
            } else {
                Err(unsupported("to_matrix signature"))
            }
        }
        "rep_matrix" => {
            let x = arg(0)?;
            if v.len() == 2 {
                let n = usize::try_from(arg(1)?.as_int()?)
                    .map_err(|_| IrError::Data("negative size".into()))?;
                match x.kind {
                    Kind::RowVector => {
                        let c = x.numel();
                        let mut data = Vec::with_capacity(n * c);
                        for j in 0..c {
                            for _ in 0..n {
                                data.push(x.data[j].clone());
                            }
                        }
                        Ok(Tensor {
                            kind: Kind::Matrix,
                            shape: vec![n, c],
                            data,
                            int: false,
                        })
                    }
                    Kind::Vector => {
                        let r = x.numel();
                        let mut data = Vec::with_capacity(r * n);
                        for _ in 0..n {
                            data.extend(x.data.iter().cloned());
                        }
                        Ok(Tensor {
                            kind: Kind::Matrix,
                            shape: vec![r, n],
                            data,
                            int: false,
                        })
                    }
                    _ => Err(unsupported(
                        "2-arg rep_matrix expects a vector or row_vector",
                    )),
                }
            } else {
                let r = usize::try_from(arg(1)?.as_int()?)
                    .map_err(|_| IrError::Data("negative size".into()))?;
                let c = usize::try_from(arg(2)?.as_int()?)
                    .map_err(|_| IrError::Data("negative size".into()))?;
                if !x.is_scalar() {
                    return Err(unsupported("rep_matrix of a vector"));
                }
                Ok(Tensor {
                    kind: Kind::Matrix,
                    shape: vec![r, c],
                    data: vec![x.data[0].clone(); r * c],
                    int: false,
                })
            }
        }
        "diag_pre_multiply" | "diag_post_multiply" => {
            let (d, m) = if name == "diag_pre_multiply" {
                (arg(0)?, arg(1)?)
            } else {
                (arg(1)?, arg(0)?)
            };
            if m.kind != Kind::Matrix {
                return Err(unsupported(format!("{name} on a non-matrix")));
            }
            let (r, c) = (m.shape[0], m.shape[1]);
            let need = if name == "diag_pre_multiply" { r } else { c };
            if d.numel() != need {
                return Err(unsupported(format!("{name} size mismatch")));
            }
            let mut out = m.clone();
            out.int = false;
            for j in 0..c {
                for i in 0..r {
                    let k = if name == "diag_pre_multiply" { i } else { j };
                    out.data[i + r * j] = mul_e(d.data[k].clone(), m.data[i + r * j].clone());
                }
            }
            Ok(out)
        }
        "head" | "tail" | "segment" => {
            let t = arg(0)?;
            let len = t.numel();
            let (start, n) = match name {
                "head" => (0, usize::try_from(arg(1)?.as_int()?).unwrap_or(0)),
                "tail" => {
                    let n = usize::try_from(arg(1)?.as_int()?).unwrap_or(0);
                    (len.saturating_sub(n), n)
                }
                _ => (
                    usize::try_from(arg(1)?.as_int()? - 1).unwrap_or(0),
                    usize::try_from(arg(2)?.as_int()?).unwrap_or(0),
                ),
            };
            if start + n > len || t.shape.len() != 1 {
                return Err(IrError::Data(format!("{name} out of range")));
            }
            Ok(Tensor::vector(
                t.kind,
                t.data[start..start + n].to_vec(),
                t.int,
            ))
        }
        "normal_lcdf" | "normal_lccdf" => {
            // Stan's normal_lcdf(y | mu, sigma) sums ln Phi((y_i - mu_i)/sigma_i) into a scalar.
            let ccdf = name == "normal_lccdf";
            let terms = zip(arg(0)?, arg(1)?, &|a, b| a - b, false).and_then(|diff| {
                zip(
                    &diff,
                    arg(2)?,
                    &|a, b| {
                        let z = a / b;
                        if ccdf {
                            z.normal_lccdf()
                        } else {
                            z.normal_lcdf()
                        }
                    },
                    false,
                )
            })?;
            let sum = terms.data.into_iter().fold(Expr::c(0.0), |acc, e| acc + e);
            Ok(Tensor::scalar(sum, false))
        }
        "std_normal_lcdf" | "std_normal_lccdf" => {
            let ccdf = name == "std_normal_lccdf";
            let sum = arg(0)?.data.iter().fold(Expr::c(0.0), |acc, e| {
                let term = if ccdf {
                    e.clone().normal_lccdf()
                } else {
                    e.clone().normal_lcdf()
                };
                acc + term
            });
            Ok(Tensor::scalar(sum, false))
        }
        "log_diff_exp" => zip(arg(0)?, arg(1)?, &|a, b| a.log_diff_exp(b), false),
        "log_mix" => {
            // log_mix(theta, lp1, lp2) = ln(theta e^lp1 + (1 - theta) e^lp2).
            let (theta, l1, l2) = (arg(0)?, arg(1)?, arg(2)?);
            if !(theta.is_scalar() && l1.numel() == 1 && l2.numel() == 1) {
                return Err(unsupported("vectorized log_mix"));
            }
            let th = theta.data[0].clone();
            if let Some(tv) = th.as_const() {
                if tv == 0.0 {
                    return Ok(Tensor::scalar(l2.data[0].clone(), false));
                }
                if tv.to_bits() == 1.0_f64.to_bits() {
                    return Ok(Tensor::scalar(l1.data[0].clone(), false));
                }
            }
            let a = th.clone().ln() + l1.data[0].clone();
            let b = (-th).apply(UnOp::Ln1p) + l2.data[0].clone();
            Ok(Tensor::scalar(log_add_exp(a, b), false))
        }
        "log_sum_exp" => {
            let terms: Vec<Expr> = if v.len() == 1 {
                arg(0)?.data.clone()
            } else if v.len() == 2 && v[0].numel() == 1 && v[1].numel() == 1 {
                vec![v[0].data[0].clone(), v[1].data[0].clone()]
            } else {
                return Err(unsupported("log_sum_exp signature"));
            };
            let mut it = terms.into_iter();
            let first = it
                .next()
                .ok_or_else(|| unsupported("log_sum_exp of an empty container"))?;
            Ok(Tensor::scalar(it.fold(first, log_add_exp), false))
        }
        "cumulative_sum" => {
            let t = arg(0)?;
            let mut acc = Expr::Const(0.0);
            let data = t
                .data
                .iter()
                .map(|e| {
                    acc = acc.clone() + e.clone();
                    acc.clone()
                })
                .collect();
            Ok(Tensor { data, ..t.clone() })
        }
        "diag_matrix" => {
            let d = arg(0)?;
            let n = d.numel();
            let mut data = vec![Expr::c(0.0); n * n];
            for i in 0..n {
                data[i + n * i] = d.data[i].clone();
            }
            Ok(Tensor {
                kind: Kind::Matrix,
                shape: vec![n, n],
                data,
                int: false,
            })
        }
        "gp_exp_quad_cov" if v.len() == 3 && v[1].is_scalar() && v[2].is_scalar() => {
            let points = v[0].consts()?;
            let n = v[0].shape.first().copied().unwrap_or(0);
            let dim = points.len().checked_div(n).unwrap_or(0);
            if n == 0 || dim == 0 {
                return Err(unsupported("gp_exp_quad_cov empty input"));
            }
            let variance = v[1].data[0].clone().square();
            let rate = Expr::c(-0.5) / v[2].data[0].clone().square();
            let mut data = vec![Expr::c(0.0); n * n];
            for i in 0..n {
                data[i + n * i] = variance.clone();
                for j in 0..i {
                    let (p, q) = (&points[i * dim..][..dim], &points[j * dim..][..dim]);
                    let sq: f64 = p.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
                    let e = if sq == 0.0 {
                        variance.clone()
                    } else {
                        variance.clone() * (rate.clone() * Expr::c(sq)).exp()
                    };
                    data[i + n * j] = e.clone();
                    data[j + n * i] = e;
                }
            }
            Ok(Tensor {
                kind: Kind::Matrix,
                shape: vec![n, n],
                data,
                int: false,
            })
        }
        _ => lpdf_expr(name, v)
            .or_else(|| const_lcdf_lccdf_expr(name, v))
            .unwrap_or_else(|| Err(unsupported(format!("function `{name}`")))),
    }
}

// =======================================================================================
// Symbolic uncollapsed-GP recognition (`f = alpha * (cholesky_decompose(R(u)) * z_gp)`)
// =======================================================================================

fn eval_const_expr(e: &Expr) -> Option<f64> {
    if let Some(v) = e.as_const() {
        return v.is_finite().then_some(v);
    }
    let mut slots = Vec::new();
    e.collect_slots(&mut slots);
    if slots.is_empty() {
        let v = e.eval_f64(&|_| f64::NAN);
        if v.is_finite() {
            return Some(v);
        }
    }
    None
}

fn expr_slots_sorted(e: &Expr) -> Vec<usize> {
    let mut out = Vec::new();
    e.collect_slots(&mut out);
    out.sort_unstable();
    out.dedup();
    out
}

fn union_slots(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out.sort_unstable();
    out.dedup();
    out
}

fn expr_disjoint_from(e: &Expr, forbidden: &[usize]) -> bool {
    let s = expr_slots_sorted(e);
    !s.iter().any(|x| forbidden.contains(x))
}

/// Factor a parameter-dependent scalar product/quotient into `(const_factor, base_expr)`.
fn factor_const_mul(e: &Expr) -> Option<(f64, Expr)> {
    if eval_const_expr(e).is_some() {
        return None;
    }
    match e {
        Expr::Un(UnOp::Neg, a) => {
            if let Some((c, base)) = factor_const_mul(a) {
                Some((-c, base))
            } else {
                Some((-1.0, (**a).clone()))
            }
        }
        Expr::Bin(BinOp::Mul, a, b) => {
            if let Some(ca) = eval_const_expr(a) {
                if let Some((cb, base)) = factor_const_mul(b) {
                    Some((ca * cb, base))
                } else {
                    Some((ca, (**b).clone()))
                }
            } else if let Some(cb) = eval_const_expr(b) {
                if let Some((ca, base)) = factor_const_mul(a) {
                    Some((ca * cb, base))
                } else {
                    Some((cb, (**a).clone()))
                }
            } else {
                None
            }
        }
        Expr::Bin(BinOp::Div, a, b) => {
            if let Some(cb) = eval_const_expr(b)
                && cb != 0.0
            {
                if let Some((ca, base)) = factor_const_mul(a) {
                    Some((ca / cb, base))
                } else {
                    Some((1.0 / cb, (**a).clone()))
                }
            } else {
                eval_const_expr(a).map(|ca| (ca, (**b).clone().apply(UnOp::Recip)))
            }
        }
        _ => Some((1.0, e.clone())),
    }
}

/// Split `scale * exp(arg)` or `exp(arg)` into `(scale, arg)`.
fn split_scale_exp(e: &Expr) -> Option<(Expr, &Expr)> {
    match e {
        Expr::Un(UnOp::Exp, arg) => Some((Expr::c(1.0), arg)),
        Expr::Bin(BinOp::Mul, a, b) => {
            if let Expr::Un(UnOp::Exp, arg) = &**b {
                Some(((**a).clone(), arg))
            } else if let Expr::Un(UnOp::Exp, arg) = &**a {
                Some(((**b).clone(), arg))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn expr_eq_or_same_const(a: &Expr, b: &Expr) -> bool {
    if a == b {
        return true;
    }
    if let (Some(va), Some(vb)) = (eval_const_expr(a), eval_const_expr(b)) {
        return (va - vb).abs() <= 1e-15 * (1.0 + va.abs().max(vb.abs()));
    }
    false
}

/// Extract additive nonnegative constant jitter `j` from `diag == scale + j` (or `j + scale`).
fn extract_diag_jitter(diag: &Expr, scale: &Expr) -> Option<f64> {
    if expr_eq_or_same_const(diag, scale) {
        return Some(0.0);
    }
    if let Expr::Bin(BinOp::Add, a, b) = diag {
        if expr_eq_or_same_const(a, scale)
            && let Some(j) = eval_const_expr(b)
            && j >= 0.0
        {
            return Some(j);
        }
        if expr_eq_or_same_const(b, scale)
            && let Some(j) = eval_const_expr(a)
            && j >= 0.0
        {
            return Some(j);
        }
    }
    if let (Some(vd), Some(vs)) = (eval_const_expr(diag), eval_const_expr(scale)) {
        let j = vd - vs;
        if j.is_finite() && j >= -1e-15 {
            return Some(j.max(0.0));
        }
    }
    None
}

/// Recognize a symmetric `N x N` (`N >= 4`) squared-exponential GP kernel matrix
/// `R_{ij} = r_scale(u) * exp(r_rate(u) * sq_dist_{ij}) + diag_jitter_i * delta_{ij}`.
fn extract_gp_kernel(m: &Tensor) -> Option<GpKernelSym> {
    if m.kind != Kind::Matrix || m.shape.len() != 2 || m.shape[0] != m.shape[1] {
        return None;
    }
    let n = m.shape[0];
    if !(4..=512).contains(&n) {
        return None;
    }
    let at = |i: usize, j: usize| &m.data[i + n * j];
    // Verify symmetry.
    for i in 0..n {
        for j in 0..i {
            if !expr_eq_or_same_const(at(i, j), at(j, i)) {
                return None;
            }
        }
    }
    // Find the first parameter-dependent off-diagonal entry to establish `(r_scale, base)`.
    let mut template: Option<(Expr, Expr)> = None;
    'outer: for i in 0..n {
        for j in 0..i {
            if let Some((scale, exp_arg)) = split_scale_exp(at(i, j))
                && let Some((c, base)) = factor_const_mul(exp_arg)
                && c.is_finite()
                && c != 0.0
            {
                template = Some((scale, base));
                break 'outer;
            }
        }
    }
    let (r_scale, base) = template?;
    let mut raw_c = vec![0.0_f64; n * n];
    let mut has_pos = false;
    let mut has_neg = false;
    for i in 0..n {
        for j in 0..i {
            let entry = at(i, j);
            let coeff = if expr_eq_or_same_const(entry, &r_scale) {
                0.0
            } else {
                let (sc, exp_arg) = split_scale_exp(entry)?;
                if !expr_eq_or_same_const(&sc, &r_scale) {
                    return None;
                }
                let (c, b) = factor_const_mul(exp_arg)?;
                if b != base || !c.is_finite() {
                    return None;
                }
                c
            };
            if coeff > 0.0 {
                has_pos = true;
            } else if coeff < 0.0 {
                has_neg = true;
            }
            raw_c[i * n + j] = coeff;
            raw_c[j * n + i] = coeff;
        }
    }
    // Coefficients must have consistent sign (all <= 0 or all >= 0, not mixed).
    if (has_pos && has_neg) || (!has_pos && !has_neg) {
        return None;
    }
    let (sq_dist, r_rate) = if has_neg {
        (raw_c.into_iter().map(|c| -c).collect::<Vec<_>>(), -base)
    } else {
        (raw_c, base)
    };
    let mut diag_jitter = Vec::with_capacity(n);
    for i in 0..n {
        let j = extract_diag_jitter(at(i, i), &r_scale)?;
        diag_jitter.push(j);
    }
    let slots = union_slots(&expr_slots_sorted(&r_scale), &expr_slots_sorted(&r_rate));
    Some(GpKernelSym {
        n_obs: n,
        sq_dist,
        diag_jitter,
        r_scale,
        r_rate,
        slots,
    })
}

impl Exec {
    /// Attempt to evaluate an expression into a symbolic uncollapsed-GP value (`CholFactor`,
    /// `LatentVec`, or `QuadForm`). Returns `None` on anything outside the clean GP algebra.
    fn try_eval_gp(&mut self, e: &Sexp) -> Option<GpVal> {
        if self.density_only || self.mode != Mode::Model {
            return None;
        }
        let l = e.list()?;
        match e.head()? {
            "Var" => {
                let name = l.get(1)?.atom()?;
                match self.lookup(name) {
                    Some(Val::Gp(gp)) => Some(gp.clone()),
                    _ => None,
                }
            }
            "Promotion" => self.try_eval_gp(l.get(1)?),
            "FunApp" => {
                let (name, args) = stanlib_call(e)?;
                match (name, args) {
                    ("cholesky_decompose", [mat_expr]) => {
                        let mat = self.eval(mat_expr).ok()?;
                        let kernel = extract_gp_kernel(&mat)?;
                        let slots = kernel.slots.clone();
                        Some(GpVal::CholFactor {
                            kernel: Box::new(kernel),
                            scale: Expr::c(1.0),
                            slots,
                        })
                    }
                    ("Plus__" | "PPlus__", [a]) => self.try_eval_gp(a),
                    ("Minus__" | "PMinus__", [a]) => match self.try_eval_gp(a)? {
                        GpVal::CholFactor {
                            kernel,
                            scale,
                            slots,
                        } => Some(GpVal::CholFactor {
                            kernel,
                            scale: -scale,
                            slots,
                        }),
                        GpVal::LatentVec {
                            kernel,
                            scale,
                            sign,
                            z_slots,
                            offset,
                            slots,
                        } => Some(GpVal::LatentVec {
                            kernel,
                            scale,
                            sign: -sign,
                            z_slots,
                            offset: offset.into_iter().map(|x| -x).collect(),
                            slots,
                        }),
                        GpVal::QuadForm {
                            kernel,
                            scale,
                            sign,
                            z_slots,
                            offset,
                            coeff,
                            slots,
                        } => Some(GpVal::QuadForm {
                            kernel,
                            scale,
                            sign,
                            z_slots,
                            offset,
                            coeff: -coeff,
                            slots,
                        }),
                    },
                    ("Times__", [a, b]) => self.try_eval_gp_mul(a, b),
                    ("Divide__", [a, b]) => {
                        let denom_t = self.eval(b).ok()?;
                        if !denom_t.is_scalar() {
                            return None;
                        }
                        let denom = denom_t.data[0].clone();
                        let d_slots = expr_slots_sorted(&denom);
                        match self.try_eval_gp(a)? {
                            GpVal::QuadForm {
                                kernel,
                                scale,
                                sign,
                                z_slots,
                                offset,
                                coeff,
                                slots,
                            } => {
                                if !expr_disjoint_from(&denom, &z_slots) {
                                    return None;
                                }
                                Some(GpVal::QuadForm {
                                    kernel,
                                    scale,
                                    sign,
                                    z_slots,
                                    offset,
                                    coeff: coeff / denom,
                                    slots: union_slots(&slots, &d_slots),
                                })
                            }
                            GpVal::LatentVec {
                                kernel,
                                scale,
                                sign,
                                z_slots,
                                offset,
                                slots,
                            } => {
                                if !expr_disjoint_from(&denom, &z_slots) {
                                    return None;
                                }
                                Some(GpVal::LatentVec {
                                    kernel,
                                    scale: scale / denom.clone(),
                                    sign,
                                    z_slots,
                                    offset: offset.into_iter().map(|x| x / denom.clone()).collect(),
                                    slots: union_slots(&slots, &d_slots),
                                })
                            }
                            GpVal::CholFactor {
                                kernel,
                                scale,
                                slots,
                            } => Some(GpVal::CholFactor {
                                kernel,
                                scale: scale / denom,
                                slots: union_slots(&slots, &d_slots),
                            }),
                        }
                    }
                    ("Plus__", [a, b]) => self.try_eval_gp_add_sub(a, b, false),
                    ("Minus__", [a, b]) => self.try_eval_gp_add_sub(a, b, true),
                    ("dot_self", [v_expr]) => match self.try_eval_gp(v_expr)? {
                        GpVal::LatentVec {
                            kernel,
                            scale,
                            sign,
                            z_slots,
                            offset,
                            slots,
                        } => Some(GpVal::QuadForm {
                            kernel,
                            scale,
                            sign,
                            z_slots,
                            offset,
                            coeff: Expr::c(1.0),
                            slots,
                        }),
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn try_eval_gp_mul(&mut self, a: &Sexp, b: &Sexp) -> Option<GpVal> {
        if let Some(gp_a) = self.try_eval_gp(a) {
            let tb = self.eval(b).ok()?;
            match gp_a {
                GpVal::CholFactor {
                    kernel,
                    scale,
                    slots,
                } => {
                    if tb.is_scalar() {
                        let s = tb.data[0].clone();
                        let s_slots = expr_slots_sorted(&s);
                        return Some(GpVal::CholFactor {
                            kernel,
                            scale: mul_e(scale, s),
                            slots: union_slots(&slots, &s_slots),
                        });
                    }
                    // `L_R * z_gp`: `tb` must be an N-vector of distinct raw parameter slots
                    // disjoint from `kernel` and `scale`.
                    if tb.numel() != kernel.n_obs {
                        return None;
                    }
                    let mut z_slots = Vec::with_capacity(kernel.n_obs);
                    let mut seen = BTreeSet::new();
                    for expr in &tb.data {
                        let Expr::Slot(s) = *expr else {
                            return None;
                        };
                        if slots.contains(&s) || !seen.insert(s) {
                            return None;
                        }
                        z_slots.push(s);
                    }
                    let all_slots = union_slots(&slots, &z_slots);
                    let n = kernel.n_obs;
                    Some(GpVal::LatentVec {
                        kernel,
                        scale,
                        sign: 1.0,
                        z_slots,
                        offset: vec![Expr::c(0.0); n],
                        slots: all_slots,
                    })
                }
                GpVal::LatentVec {
                    kernel,
                    scale,
                    sign,
                    z_slots,
                    offset,
                    slots,
                } => {
                    if !tb.is_scalar() {
                        return None;
                    }
                    let s = tb.data[0].clone();
                    if !expr_disjoint_from(&s, &z_slots) {
                        return None;
                    }
                    let s_slots = expr_slots_sorted(&s);
                    Some(GpVal::LatentVec {
                        kernel,
                        scale: mul_e(scale, s.clone()),
                        sign,
                        z_slots,
                        offset: offset.into_iter().map(|x| mul_e(x, s.clone())).collect(),
                        slots: union_slots(&slots, &s_slots),
                    })
                }
                GpVal::QuadForm {
                    kernel,
                    scale,
                    sign,
                    z_slots,
                    offset,
                    coeff,
                    slots,
                } => {
                    if !tb.is_scalar() {
                        return None;
                    }
                    let s = tb.data[0].clone();
                    if !expr_disjoint_from(&s, &z_slots) {
                        return None;
                    }
                    let s_slots = expr_slots_sorted(&s);
                    Some(GpVal::QuadForm {
                        kernel,
                        scale,
                        sign,
                        z_slots,
                        offset,
                        coeff: mul_e(coeff, s),
                        slots: union_slots(&slots, &s_slots),
                    })
                }
            }
        } else if let Some(gp_b) = self.try_eval_gp(b) {
            let ta = self.eval(a).ok()?;
            if !ta.is_scalar() {
                return None;
            }
            let s = ta.data[0].clone();
            let s_slots = expr_slots_sorted(&s);
            match gp_b {
                GpVal::CholFactor {
                    kernel,
                    scale,
                    slots,
                } => Some(GpVal::CholFactor {
                    kernel,
                    scale: mul_e(s, scale),
                    slots: union_slots(&slots, &s_slots),
                }),
                GpVal::LatentVec {
                    kernel,
                    scale,
                    sign,
                    z_slots,
                    offset,
                    slots,
                } => {
                    if !expr_disjoint_from(&s, &z_slots) {
                        return None;
                    }
                    Some(GpVal::LatentVec {
                        kernel,
                        scale: mul_e(s.clone(), scale),
                        sign,
                        z_slots,
                        offset: offset.into_iter().map(|x| mul_e(s.clone(), x)).collect(),
                        slots: union_slots(&slots, &s_slots),
                    })
                }
                GpVal::QuadForm {
                    kernel,
                    scale,
                    sign,
                    z_slots,
                    offset,
                    coeff,
                    slots,
                } => {
                    if !expr_disjoint_from(&s, &z_slots) {
                        return None;
                    }
                    Some(GpVal::QuadForm {
                        kernel,
                        scale,
                        sign,
                        z_slots,
                        offset,
                        coeff: mul_e(s, coeff),
                        slots: union_slots(&slots, &s_slots),
                    })
                }
            }
        } else {
            None
        }
    }

    fn try_eval_gp_add_sub(&mut self, a: &Sexp, b: &Sexp, is_sub: bool) -> Option<GpVal> {
        let broadcast_vec = |t: &Tensor, n: usize, z_slots: &[usize]| -> Option<Vec<Expr>> {
            if t.numel() != 1 && t.numel() != n {
                return None;
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let e = bcast(t, i);
                if !expr_disjoint_from(&e, z_slots) {
                    return None;
                }
                out.push(e);
            }
            Some(out)
        };
        if let Some(GpVal::LatentVec {
            kernel,
            scale,
            sign,
            z_slots,
            offset,
            slots,
        }) = self.try_eval_gp(a)
        {
            let tb = self.eval(b).ok()?;
            let bv = broadcast_vec(&tb, kernel.n_obs, &z_slots)?;
            let b_slots = tb.slots();
            let new_offset = offset
                .into_iter()
                .zip(bv)
                .map(|(o, v)| if is_sub { o - v } else { o + v })
                .collect();
            Some(GpVal::LatentVec {
                kernel,
                scale,
                sign,
                z_slots,
                offset: new_offset,
                slots: union_slots(&slots, &b_slots),
            })
        } else if let Some(GpVal::LatentVec {
            kernel,
            scale,
            sign,
            z_slots,
            offset,
            slots,
        }) = self.try_eval_gp(b)
        {
            let ta = self.eval(a).ok()?;
            let av = broadcast_vec(&ta, kernel.n_obs, &z_slots)?;
            let a_slots = ta.slots();
            let new_offset = av
                .into_iter()
                .zip(offset)
                .map(|(v, o)| if is_sub { v - o } else { v + o })
                .collect();
            let new_sign = if is_sub { -sign } else { sign };
            Some(GpVal::LatentVec {
                kernel,
                scale,
                sign: new_sign,
                z_slots,
                offset: new_offset,
                slots: union_slots(&slots, &a_slots),
            })
        } else {
            None
        }
    }

    /// Match `y ~ normal(mu + f, sigma)` (or `normal_lpdf(y, mu + f, sigma)`).
    fn try_match_normal_gp(&mut self, args: &[Sexp]) -> Option<RawUncollapsedGp> {
        if args.len() != 3 {
            return None;
        }
        let GpVal::LatentVec {
            kernel,
            scale,
            sign,
            z_slots,
            offset,
            ..
        } = self.try_eval_gp(&args[1])?
        else {
            return None;
        };
        let y_t = self.eval(&args[0]).ok()?;
        let sig_t = self.eval(&args[2]).ok()?;
        if !sig_t.is_scalar() || (y_t.numel() != 1 && y_t.numel() != kernel.n_obs) {
            return None;
        }
        let sigma = sig_t.data[0].clone();
        if !expr_disjoint_from(&sigma, &z_slots) {
            return None;
        }
        let mut residual_offset = Vec::with_capacity(kernel.n_obs);
        for i in 0..kernel.n_obs {
            let yi = bcast(&y_t, i);
            if !expr_disjoint_from(&yi, &z_slots) {
                return None;
            }
            // Residual is `(y - offset) - (sign * scale) * L_R * z_gp`;
            // normalize sign onto `residual_offset` since `||a - (-A) z||^2 == ||(-a) - A z||^2`.
            let diff = yi - offset[i].clone();
            residual_offset.push(if sign < 0.0 { -diff } else { diff });
        }
        Some(RawUncollapsedGp {
            n_obs: kernel.n_obs,
            z_slots,
            sq_dist: kernel.sq_dist,
            diag_jitter: kernel.diag_jitter,
            r_scale: kernel.r_scale,
            r_rate: kernel.r_rate,
            alpha: scale,
            residual_offset,
            sigma2: sigma.square(),
            includes_normal_norm: true,
            opaque_factor_idx: 0,
        })
    }

    /// Match either a quadratic-only `-0.5 * dot_self(r) * inv_s2` summand or a `normal_lpdf`
    /// summand inside `target_additive`.
    fn try_match_additive_gp(&mut self, negated: bool, term: &Sexp) -> Option<RawUncollapsedGp> {
        if !negated
            && let Some(("normal_lpdf" | "normal_lupdf", args)) = stanlib_call(term)
            && let Some(gp) = self.try_match_normal_gp(args)
        {
            return Some(gp);
        }
        let GpVal::QuadForm {
            kernel,
            scale,
            sign,
            z_slots,
            offset,
            coeff,
            ..
        } = self.try_eval_gp(term)?
        else {
            return None;
        };
        // Effective multiplier on `||r||^2` is `m = if negated { -coeff } else { coeff }`.
        // Gaussian quadratic `-0.5 * ||r||^2 / sigma^2` has `inv_sigma2 = -2 * m`, `sigma2 = 1 / (-2 * m)`.
        let inv_sigma2 = if negated {
            Expr::c(2.0) * coeff
        } else {
            Expr::c(-2.0) * coeff
        };
        // `r = offset + sign * A * z`; normalize to `||r_0 - A * z||^2` with `r_0 = (-sign) * offset`.
        let residual_offset = offset
            .into_iter()
            .map(|o| if sign > 0.0 { -o } else { o })
            .collect();
        Some(RawUncollapsedGp {
            n_obs: kernel.n_obs,
            z_slots,
            sq_dist: kernel.sq_dist,
            diag_jitter: kernel.diag_jitter,
            r_scale: kernel.r_scale,
            r_rate: kernel.r_rate,
            alpha: scale,
            residual_offset,
            sigma2: inv_sigma2.apply(UnOp::Recip),
            includes_normal_norm: false,
            opaque_factor_idx: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::special::{HALF_LN_2PI, LN_PI, lgamma};

    fn ln_normal(x: f64, mu: f64, s: f64) -> f64 {
        let z = (x - mu) / s;
        -0.5 * z * z - s.ln() - HALF_LN_2PI
    }

    fn scalar_slot(s: usize) -> Tensor {
        Tensor::scalar(Expr::Slot(s), false)
    }

    fn consts(kind: Kind, xs: &[f64]) -> Tensor {
        Tensor::vector(kind, xs.iter().map(|&x| Expr::c(x)).collect(), false)
    }

    #[test]
    fn simplex_arrays_count_coordinates_per_vector() {
        let simplex = Curved::Simplex;
        let vectors = Kind::Vector.array_of();
        assert_eq!(simplex.unconstrained_len(vectors, &[2, 3, 5]).unwrap(), 24);
        assert_eq!(simplex.unconstrained_len(vectors, &[3, 1]).unwrap(), 0);
        assert_eq!(simplex.unconstrained_len(vectors, &[0, 3]).unwrap(), 0);
        assert!(simplex.unconstrained_len(vectors, &[2, 0]).is_err());
        assert!(simplex.unconstrained_len(vectors, &[3]).is_err());
        for kind in [Kind::Scalar, Kind::RowVector, Kind::Matrix] {
            assert!(simplex.unconstrained_len(kind.array_of(), &[2, 3]).is_err());
        }
    }

    #[test]
    fn array_indices_preserve_element_axes_and_orientation() {
        let mut ex = Exec::new();
        for (ty, kind) in [
            ("(SVector AoS (Lit Int 3))", Kind::Vector),
            ("(SRowVector AoS (Lit Int 3))", Kind::RowVector),
            ("(SMatrix AoS (Lit Int 2) (Lit Int 3))", Kind::Matrix),
            ("(SArray SReal (Lit Int 3))", Kind::Array(Element::Scalar)),
        ] {
            let ty =
                Sexp::parse(&format!("(SArray (SArray {ty} (Lit Int 4)) (Lit Int 2))")).unwrap();
            let (array, shape, int) = ex.sized_type(&ty).unwrap();
            let t = Tensor::zeros(array, shape, int);
            let one = Sel::One(1);
            let (_, slice, dims) = positions(&t, &[one.clone(), Sel::Many(vec![3, 0])]).unwrap();
            assert_eq!(slice, kind.array_of());
            assert_eq!(dims[0], 2);
            let (pos, element, dims) = positions(&t, &[one.clone(), one.clone()]).unwrap();
            assert_eq!(element, kind);
            assert_eq!(dims, t.shape[2..]);
            if kind == Kind::Matrix {
                assert_eq!(pos, [30, 33, 31, 34, 32, 35]);
                let (_, rows, _) = positions(&t, &[Sel::All, one.clone(), one.clone()]).unwrap();
                assert_eq!(rows, Kind::RowVector.array_of());
                let (_, col, _) =
                    positions(&t, &[one.clone(), one.clone(), Sel::All, one]).unwrap();
                assert_eq!(col, Kind::Vector);
            }
        }
    }

    #[test]
    fn matrix_array_literals_round_trip_through_indexing() {
        let matrix = Tensor {
            kind: Kind::Matrix,
            shape: vec![2, 3],
            data: (0..6).map(Expr::Slot).collect(),
            int: false,
        };
        let array = stack(true, &[matrix.clone(), matrix.clone()]).unwrap();
        let (pos, kind, shape) = positions(&array, &[Sel::One(1)]).unwrap();
        assert_eq!((kind, shape), (Kind::Matrix, matrix.shape));
        assert_eq!(
            pos.into_iter()
                .map(|i| array.data[i].clone())
                .collect::<Vec<_>>(),
            matrix.data
        );
    }

    #[test]
    fn array_parameters_preserve_stan_matrix_layout_and_linear_algebra() {
        // Nested array[2, 3] matrix[2, 3]: each 2x3 matrix is column-major in Stan slots
        // (6 consecutive slots per matrix), stored row-major inside the array, and
        // extracted back to column-major Kind::Matrix on indexing.
        let mut ex = Exec::new();
        let cst = Sexp::parse(
            "(SArray (SArray (SMatrix AoS (Lit Int 2) (Lit Int 3)) (Lit Int 3)) (Lit Int 2))",
        )
        .unwrap();
        let id = Sexp::Atom("Identity".into());
        ex.bind_parameters(&[("W".into(), cst.clone(), cst, id)])
            .unwrap();
        let w = ex.param_vals["W"].clone();
        assert_eq!(w.kind, Kind::Array(Element::Matrix));
        assert_eq!(w.shape, vec![2, 3, 2, 3]);
        for m0 in 0..2 {
            for m1 in 0..3 {
                let (pos, kind, shape) = positions(&w, &[Sel::One(m0), Sel::One(m1)]).unwrap();
                assert_eq!((kind, shape), (Kind::Matrix, vec![2, 3]));
                let base = (m0 * 3 + m1) * 6;
                let got: Vec<Expr> = pos.into_iter().map(|i| w.data[i].clone()).collect();
                let want: Vec<Expr> = (base..base + 6).map(Expr::Slot).collect();
                assert_eq!(got, want, "slot mismatch at W[{m0}, {m1}]");

                // Extracted matrix supports transpose and matmul cleanly.
                let mat = Tensor {
                    kind,
                    shape: vec![2, 3],
                    data: got,
                    int: false,
                };
                let mt = transpose(&mat).unwrap();
                assert_eq!((mt.kind, mt.shape), (Kind::Matrix, vec![3, 2]));
                let v = consts(Kind::Vector, &[1.0, 2.0, 3.0]);
                let mv = matmul(&mat, &v).unwrap();
                assert_eq!((mv.kind, mv.shape), (Kind::Vector, vec![2]));
            }
        }
    }

    #[test]
    fn expression_lpdfs_match_closed_forms() {
        let slots = [0.7, -0.2, 1.3, 2.5];
        let at = |t: &Tensor| t.data[0].eval_f64(&|s| slots[s]);
        let v = |idx: &[usize]| idx.iter().map(|&s| scalar_slot(s)).collect::<Vec<_>>();
        let (x, a, b) = (slots[0], slots[1], slots[2]);
        let cases: Vec<(&str, Vec<Tensor>, f64)> = vec![
            ("normal_lpdf", v(&[0, 1, 2]), ln_normal(x, a, b)),
            ("normal_lupdf", v(&[0, 1, 2]), ln_normal(x, a, b)),
            ("std_normal_lpdf", v(&[0]), ln_normal(x, 0.0, 1.0)),
            (
                "cauchy_lpdf",
                v(&[0, 1, 2]),
                -LN_PI - b.ln() - ((x - a) / b).powi(2).ln_1p(),
            ),
            (
                "lognormal_lpdf",
                v(&[0, 1, 2]),
                ln_normal(x.ln(), a, b) - x.ln(),
            ),
            (
                "exponential_lpdf",
                vec![Tensor::scalar(Expr::c(x), false), scalar_slot(2)],
                b.ln() - b * x,
            ),
            (
                "gamma_lpdf",
                v(&[0, 3, 2]),
                2.5 * b.ln() - lgamma(2.5) + 1.5 * x.ln() - b * x,
            ),
            (
                "inv_gamma_lpdf",
                v(&[0, 3, 2]),
                2.5 * b.ln() - lgamma(2.5) - 3.5 * x.ln() - b / x,
            ),
            (
                "student_t_lpdf",
                v(&[0, 3, 1, 2]),
                lgamma(1.75)
                    - lgamma(1.25)
                    - 0.5 * (core::f64::consts::PI * 2.5).ln()
                    - b.ln()
                    - 1.75 * (((x - a) / b).powi(2) / 2.5).ln_1p(),
            ),
        ];
        for (name, args, want) in cases {
            let got = at(&stanlib(name, &args).unwrap());
            assert!((got - want).abs() < 1e-13, "{name}: {got} vs {want}");
        }
        // Vectorized: summed over elements with scalar broadcasting.
        let y = consts(Kind::Vector, &[0.1, -0.4, 2.0]);
        let got = at(&stanlib("normal_lpdf", &[y, scalar_slot(1), scalar_slot(2)]).unwrap());
        let want: f64 = [0.1, -0.4, 2.0].iter().map(|&y| ln_normal(y, a, b)).sum();
        assert!((got - want).abs() < 1e-13);
        // Wrong arity, unverified exponential support, and unknown families stay errors.
        assert!(stanlib("normal_lpdf", &v(&[0, 1])).is_err());
        assert!(stanlib("exponential_lpdf", &v(&[0, 2])).is_err());
        assert!(
            stanlib(
                "exponential_lpdf",
                &[Tensor::scalar(Expr::c(-0.5), false), scalar_slot(2)]
            )
            .is_err()
        );
        assert!(stanlib("weibull_lpdf", &v(&[0, 1, 2])).is_err());
    }

    #[test]
    fn log_mix_and_log_sum_exp_are_exact_and_stable() {
        let slots = [0.3, -1.2, -0.4];
        let at = |t: &Tensor| t.data[0].eval_f64(&|s| slots[s]);
        let mix = stanlib("log_mix", &[scalar_slot(0), scalar_slot(1), scalar_slot(2)]).unwrap();
        let want = (0.3 * (-1.2f64).exp() + 0.7 * (-0.4f64).exp()).ln();
        assert!((at(&mix) - want).abs() < 1e-14);
        // Far-apart components: no overflow / cancellation.
        let big = [0.5, -800.0, 3.0];
        let mix = stanlib("log_mix", &[scalar_slot(0), scalar_slot(1), scalar_slot(2)]).unwrap();
        let got = mix.data[0].eval_f64(&|s| big[s]);
        assert!((got - (0.5f64.ln() + 3.0)).abs() < 1e-12, "{got}");
        let lse = stanlib("log_sum_exp", &[consts(Kind::Vector, &[1.0, 2.0, -3.0])]).unwrap();
        let want = (1f64.exp() + 2f64.exp() + (-3f64).exp()).ln();
        assert!((at(&lse) - want).abs() < 1e-14);
        assert!(
            stanlib(
                "log_mix",
                &[
                    consts(Kind::Vector, &[0.5, 0.5]),
                    scalar_slot(1),
                    scalar_slot(2)
                ]
            )
            .is_err()
        );
    }

    /// Graph with `alpha` (scalar), `beta` (`k`), `sigma` slots for GLM lowering tests.
    fn glm_exec(k: usize) -> (Exec, Vec<Tensor>) {
        let mut ex = Exec::new();
        let alpha = ex
            .graph
            .add_block("alpha", VarType::Continuous, &[], false)
            .unwrap();
        let beta = ex
            .graph
            .add_block("beta", VarType::Continuous, &[k], false)
            .unwrap();
        let sigma = ex
            .graph
            .add_block("sigma", VarType::Continuous, &[], false)
            .unwrap();
        let t_alpha = Tensor::scalar(ex.graph.var(alpha, 0), false);
        let t_beta = Tensor::vector(
            Kind::Vector,
            (0..k).map(|j| ex.graph.var(beta, j)).collect(),
            false,
        );
        let t_sigma = Tensor::scalar(ex.graph.var(sigma, 0), false);
        (ex, vec![t_alpha, t_beta, t_sigma])
    }

    fn design(n: usize, k: usize) -> (Tensor, Vec<f64>) {
        // Column-major storage, row-major copy for the reference.
        let row_major: Vec<f64> = (0..n * k)
            .map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0)
            .collect();
        let mut col = vec![Expr::c(0.0); n * k];
        for r in 0..n {
            for j in 0..k {
                col[r + n * j] = Expr::c(row_major[r * k + j]);
            }
        }
        (
            Tensor {
                kind: Kind::Matrix,
                shape: vec![n, k],
                data: col,
                int: false,
            },
            row_major,
        )
    }

    #[test]
    fn normal_id_glm_lowers_to_hoistable_linear_gaussian() {
        let (n, k) = (6, 3);
        let (mut ex, p) = glm_exec(k);
        let (x, xr) = design(n, k);
        let ys = [0.3, -1.0, 2.2, 0.0, 1.1, -0.5];
        let y = consts(Kind::Vector, &ys);
        let vals = [y, x, p[0].clone(), p[1].clone(), p[2].clone()];
        ex.distribution("normal_id_glm", &vals, 0).unwrap();
        assert_eq!(ex.graph.factors().len(), 1);
        let FactorKind::LinearGaussian(spec) = &ex.graph.factors()[0].kind else {
            panic!("expected a LinearGaussian factor");
        };
        assert_eq!(spec.offset, OffsetKind::Scalar);
        assert_eq!(spec.noise, NoiseKind::SharedSigma);
        assert!(spec.hoistable(), "scalar intercept + shared sigma hoists");
        let theta = [0.4, 0.5, -0.25, 1.5, 0.8];
        let lp = ex.graph.eval_log_density(&theta).unwrap();
        let want: f64 = (0..n)
            .map(|r| {
                let mu = theta[0] + (0..k).map(|j| xr[r * k + j] * theta[1 + j]).sum::<f64>();
                ln_normal(ys[r], mu, theta[4])
            })
            .sum();
        assert!((lp - want).abs() < 1e-12, "{lp} vs {want}");
        // Per-row sigma: heteroscedastic per-row log-variance, same density.
        let (mut ex, p) = glm_exec(k);
        let sig = Tensor::vector(
            Kind::Vector,
            (0..n)
                .map(|r| p[2].data[0].clone() * Expr::c(1.0 + 0.1 * r as f64))
                .collect(),
            false,
        );
        let vals = [
            consts(Kind::Vector, &ys),
            design(n, k).0,
            p[0].clone(),
            p[1].clone(),
            sig,
        ];
        ex.distribution("normal_id_glm", &vals, 0).unwrap();
        let FactorKind::LinearGaussian(spec) = &ex.graph.factors()[0].kind else {
            panic!("expected a LinearGaussian factor");
        };
        assert_eq!(spec.noise, NoiseKind::PerRowLogVariance);
        let lp = ex.graph.eval_log_density(&theta).unwrap();
        let want: f64 = (0..n)
            .map(|r| {
                let mu = theta[0] + (0..k).map(|j| xr[r * k + j] * theta[1 + j]).sum::<f64>();
                ln_normal(ys[r], mu, theta[4] * (1.0 + 0.1 * r as f64))
            })
            .sum();
        assert!((lp - want).abs() < 1e-12, "{lp} vs {want}");
        // Size mismatch is a data error.
        let (mut ex, p) = glm_exec(k + 1);
        let vals = [
            consts(Kind::Vector, &ys),
            design(n, k).0,
            p[0].clone(),
            p[1].clone(),
            p[2].clone(),
        ];
        assert!(ex.distribution("normal_id_glm", &vals, 0).is_err());
    }

    #[test]
    fn bernoulli_logit_glm_lowers_to_per_row_logits() {
        let (n, k) = (5, 2);
        let (mut ex, p) = glm_exec(k);
        let (x, xr) = design(n, k);
        let ys = [1.0, 0.0, 0.0, 1.0, 1.0];
        let vals = [
            consts(Kind::Array(Element::Scalar), &ys),
            x,
            p[0].clone(),
            p[1].clone(),
        ];
        ex.distribution("bernoulli_logit_glm", &vals, 3).unwrap();
        assert_eq!(ex.graph.factors().len(), n);
        let theta = [0.2, -0.7, 1.1, 0.0];
        let lp = ex.graph.eval_log_density(&theta).unwrap();
        let want: f64 = (0..n)
            .map(|r| {
                let eta = theta[0] + (0..k).map(|j| xr[r * k + j] * theta[1 + j]).sum::<f64>();
                if ys[r] > 0.5 {
                    -numenomics_core::special::softplus(-eta)
                } else {
                    -numenomics_core::special::softplus(eta)
                }
            })
            .sum();
        assert!((lp - want).abs() < 1e-12, "{lp} vs {want}");
        let (mut ex, p) = glm_exec(k);
        let vals = [
            consts(Kind::Array(Element::Scalar), &[2.0; 5]),
            design(n, k).0,
            p[0].clone(),
            p[1].clone(),
        ];
        assert!(ex.distribution("bernoulli_logit_glm", &vals, 0).is_err());
    }

    #[test]
    fn one_dimensional_families_lower_to_dedicated_factors() {
        for (d, kind) in [
            ("cauchy", "cauchy"),
            ("lognormal", "lognormal"),
            ("inv_gamma", "inv_gamma"),
            ("exponential", "exponential"),
        ] {
            let mut ex = Exec::new();
            let b = ex
                .graph
                .add_block(
                    "x",
                    VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                    &[2],
                    false,
                )
                .unwrap();
            let x = Tensor::vector(
                Kind::Vector,
                vec![ex.graph.var(b, 0), ex.graph.var(b, 1)],
                false,
            );
            let mut vals = vec![x, Tensor::scalar(Expr::c(1.5), false)];
            if d != "exponential" {
                vals.push(Tensor::scalar(Expr::c(0.8), false));
            }
            ex.distribution(d, &vals, 0).unwrap();
            assert_eq!(ex.graph.factors().len(), 2);
            assert!(ex.graph.factors().iter().all(|f| f.kind.name() == kind));
            // Arity is checked (the elementwise-opaque fallback handles the rest).
            vals.push(Tensor::scalar(Expr::c(1.0), false));
            assert!(ex.distribution(d, &vals, 1).is_err());
        }
    }

    #[test]
    fn mean_and_const_lccdf_enable_brms_glm_l2() {
        // mean() over constant data and symbolic parameters.
        let xs = consts(Kind::Vector, &[2.0, 4.0, 6.0, 8.0]);
        assert!((stanlib("mean", &[xs]).unwrap().as_const().unwrap() - 5.0).abs() < 1e-14);
        assert!(stanlib("mean", &[consts(Kind::Vector, &[])]).is_err());

        // Constant truncation normalizers used by brms half-t / half-normal / half-cauchy priors.
        let st_half = stanlib(
            "student_t_lccdf",
            &[
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(3.0), false),
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(10.0), false),
            ],
        )
        .unwrap()
        .as_const()
        .unwrap();
        assert!((st_half + core::f64::consts::LN_2).abs() < 1e-14);

        // student_t(nu = 1) equals Cauchy: P(T > 1) = 0.25.
        let st_cauchy = stanlib(
            "student_t_lccdf",
            &[
                Tensor::scalar(Expr::c(1.0), false),
                Tensor::scalar(Expr::c(1.0), false),
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(1.0), false),
            ],
        )
        .unwrap()
        .as_const()
        .unwrap();
        assert!((st_cauchy - 0.25_f64.ln()).abs() < 1e-12, "{st_cauchy}");

        let norm_tail = stanlib(
            "normal_lccdf",
            &[
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(2.5), false),
            ],
        )
        .unwrap()
        .as_const()
        .unwrap();
        assert!((norm_tail + core::f64::consts::LN_2).abs() < 1e-14);

        // Deep-tail accuracy beyond z = 5 (Sol R1 S3): exact erfc Lentz CF, no inaccurate series.
        let norm_51 = stanlib(
            "normal_lccdf",
            &[
                Tensor::scalar(Expr::c(5.1), false),
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(1.0), false),
            ],
        )
        .unwrap()
        .as_const()
        .unwrap();
        assert!((norm_51 - (-15.588_487_091_9)).abs() < 1e-9, "{norm_51}");

        let exp_ccdf = stanlib(
            "exponential_lccdf",
            &[
                Tensor::scalar(Expr::c(2.0), false),
                Tensor::scalar(Expr::c(1.5), false),
            ],
        )
        .unwrap()
        .as_const()
        .unwrap();
        assert!((exp_ccdf + 3.0).abs() < 1e-14);

        // Extreme nu where x = nu / (nu + z^2) rounds to 1 must be conservatively rejected (Sol R2 S4).
        assert!(
            stanlib(
                "student_t_lccdf",
                &[
                    Tensor::scalar(Expr::c(1.0), false),
                    Tensor::scalar(Expr::c(1e16), false),
                    Tensor::scalar(Expr::c(0.0), false),
                    Tensor::scalar(Expr::c(1.0), false),
                ],
            )
            .is_err()
        );

        // Parameter-dependent lccdf still refuses lifting (conservative opaque fallback).
        assert!(
            stanlib(
                "student_t_lccdf",
                &[
                    scalar_slot(0),
                    Tensor::scalar(Expr::c(3.0), false),
                    Tensor::scalar(Expr::c(0.0), false),
                    Tensor::scalar(Expr::c(10.0), false),
                ],
            )
            .is_err()
        );
    }

    #[test]
    fn categorical_multinomial_binomial_and_ordered_probit_lift_whitebox() {
        use crate::graph::FactorKind as FK;
        use crate::schema::VarType;

        // --- categorical_logit: shared logit vector, vector of outcomes. ---
        let mut ex = Exec::new();
        let eta = ex
            .graph
            .add_block("eta", VarType::Continuous, &[3], false)
            .unwrap();
        let eta_t = Tensor::vector(
            Kind::Vector,
            (0..3).map(|j| ex.graph.var(eta, j)).collect(),
            false,
        );
        let y_t = consts(Kind::Vector, &[1.0, 2.0, 3.0, 2.0]);
        ex.distribution("categorical_logit", &[y_t, eta_t.clone()], 0)
            .unwrap();
        assert!(!ex.graph.has_opaque());
        assert_eq!(ex.graph.factors().len(), 4);
        assert!(
            ex.graph
                .factors()
                .iter()
                .all(|f| matches!(f.kind, FK::CategoricalLogit { n_cat: 3, .. }))
        );
        let theta = [0.4f64, -0.7, 1.1];
        let lse = numenomics_core::special::log_sum_exp(&theta);
        let expect: f64 = [1usize, 2, 3, 2].iter().map(|&k| theta[k - 1] - lse).sum();
        let got = ex.graph.eval_log_density(&theta).unwrap();
        assert!((got - expect).abs() < 1e-12, "{got} vs {expect}");
        assert!(WHITELIST.contains(&"categorical_logit"));

        // --- multinomial_logit: one factor over the counts. ---
        let mut ex2 = Exec::new();
        let th = ex2
            .graph
            .add_block("th", VarType::Continuous, &[3], false)
            .unwrap();
        let th_t = Tensor::vector(
            Kind::Vector,
            (0..3).map(|j| ex2.graph.var(th, j)).collect(),
            false,
        );
        let counts_t = consts(Kind::Vector, &[2.0, 1.0, 1.0]);
        ex2.distribution("multinomial_logit", &[counts_t, th_t], 0)
            .unwrap();
        assert_eq!(ex2.graph.factors().len(), 1);
        assert!(matches!(
            ex2.graph.factors()[0].kind,
            FK::MultinomialLogit { ref counts } if counts == &[2, 1, 1]
        ));
        let got2 = ex2.graph.eval_log_density(&theta).unwrap();
        // ln(4!/(2!1!1!)) + 2*eta1 + eta2 + eta3 - 4*lse
        let expect2 = (24f64 / 2.0).ln() + 2.0 * theta[0] + theta[1] + theta[2] - 4.0 * lse;
        assert!((got2 - expect2).abs() < 1e-12, "{got2} vs {expect2}");

        // --- binomial_logit: y of n at one logit. ---
        let mut ex3 = Exec::new();
        let e3 = ex3
            .graph
            .add_block("e", VarType::Continuous, &[], false)
            .unwrap();
        ex3.distribution(
            "binomial_logit",
            &[
                Tensor::scalar(Expr::c(3.0), true),
                Tensor::scalar(Expr::c(10.0), true),
                Tensor::scalar(ex3.graph.var(e3, 0), false),
            ],
            0,
        )
        .unwrap();
        assert!(matches!(
            ex3.graph.factors()[0].kind,
            FK::BinomialLogit { y: 3, n: 10 }
        ));
        let eta1 = 0.8f64;
        let got3 = ex3.graph.eval_log_density(&[eta1]).unwrap();
        let expect3 = (120f64).ln()
            + 3.0 * numenomics_core::special::log_sigmoid(eta1)
            + 7.0 * numenomics_core::special::log_sigmoid(-eta1);
        assert!((got3 - expect3).abs() < 1e-12, "{got3} vs {expect3}");
        assert!(WHITELIST.contains(&"binomial_logit") && WHITELIST.contains(&"multinomial_logit"));

        // --- ordered_probit: interior category via log_diff_exp of normal log-CDFs. ---
        let mut ex4 = Exec::new();
        let eta4 = ex4
            .graph
            .add_block("eta", VarType::Continuous, &[], false)
            .unwrap();
        let cut4 = ex4
            .graph
            .add_block("cut", VarType::Continuous, &[2], false)
            .unwrap();
        let cut_t = Tensor::vector(
            Kind::Vector,
            (0..2).map(|j| ex4.graph.var(cut4, j)).collect(),
            false,
        );
        ex4.distribution(
            "ordered_probit",
            &[
                Tensor::scalar(Expr::c(2.0), true),
                Tensor::scalar(ex4.graph.var(eta4, 0), false),
                cut_t,
            ],
            0,
        )
        .unwrap();
        assert!(matches!(
            ex4.graph.factors()[0].kind,
            FK::OrderedProbit { k: 2, n_cat: 3 }
        ));
        assert!(!ex4.graph.has_opaque());
        let theta4 = [0.3f64, -0.5, 0.9];
        let expect4 = numenomics_core::special::log_diff_exp(
            numenomics_core::special::normal_lcdf(theta4[2] - theta4[0]),
            numenomics_core::special::normal_lcdf(theta4[1] - theta4[0]),
        );
        let got4 = ex4.graph.eval_log_density(&theta4).unwrap();
        assert!((got4 - expect4).abs() < 1e-12, "{got4} vs {expect4}");
        assert!(WHITELIST.contains(&"ordered_probit"));
    }

    #[test]
    fn symbolic_normal_lcdf_and_log_diff_exp_in_stanlib() {
        // normal_lcdf(y | mu, sigma) with parameter-dependent y lifts symbolically.
        let t = stanlib(
            "normal_lcdf",
            &[
                scalar_slot(0),
                Tensor::scalar(Expr::c(0.5), false),
                Tensor::scalar(Expr::c(2.0), false),
            ],
        )
        .unwrap();
        let v = t.data[0].eval_f64(&|s| [1.7, 0.0, 0.0][s]);
        let expect = numenomics_core::special::normal_lcdf((1.7 - 0.5) / 2.0);
        assert!((v - expect).abs() < 1e-13, "{v} vs {expect}");
        // Extreme tail through the symbolic path.
        let t = stanlib(
            "normal_lccdf",
            &[
                Tensor::scalar(Expr::c(20.0), false),
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(1.0), false),
            ],
        )
        .unwrap();
        let v = t.data[0].eval_f64(&|_| 0.0);
        assert!(v.is_finite() && (v - numenomics_core::special::normal_lccdf(20.0)).abs() < 1e-12);
        // log_diff_exp(a, b) symbolic.
        let t = stanlib("log_diff_exp", &[scalar_slot(0), scalar_slot(1)]).unwrap();
        let v = t.data[0].eval_f64(&|s| [-19.5, -20.5][s]);
        assert!(
            (v - numenomics_core::special::log_diff_exp(-19.5, -20.5)).abs() < 1e-13,
            "{v}"
        );
        assert!(v.is_finite());
    }

    #[test]
    fn sol_r1_regressions_categorical_probit_binomial_vector_lcdf_interval() {
        use crate::graph::{Expr, FactorGraph, FactorKind};
        use crate::interval::Interval;
        use crate::schema::{SupportConstraint, VarType};

        // S1: Categorical 1-based indexing on [0.2, 0.3, 0.5].
        for (k, p_expected) in [(1usize, 0.2_f64), (2, 0.3), (3, 0.5)] {
            let mut g = FactorGraph::new();
            let _ = g
                .add_block("dummy", VarType::Continuous, &[], false)
                .unwrap();
            g.add_factor(
                "cat",
                FactorKind::Categorical { k, n_cat: 3 },
                &[Expr::c(0.2), Expr::c(0.3), Expr::c(0.5)],
            )
            .unwrap();
            let lp = g.eval_log_density(&[0.0]).unwrap();
            assert!((lp - p_expected.ln()).abs() < 1e-12, "k={k}: got {lp}");
        }

        // S2: OrderedProbit positive-tail reflection ([30, 31], [38, 39], [40, 41]).
        for (c1, c2) in [(30.0_f64, 31.0), (38.0, 39.0), (40.0, 41.0)] {
            let mut g = FactorGraph::new();
            let eta = g.add_block("eta", VarType::Continuous, &[], false).unwrap();
            let s_eta = g.blocks()[eta.0].con_offset;
            g.add_factor(
                "op",
                FactorKind::OrderedProbit { k: 2, n_cat: 3 },
                &[Expr::slot(s_eta), Expr::c(c1), Expr::c(c2)],
            )
            .unwrap();
            let mut grad = [0.0];
            let lp = g.eval_log_density_grad(&[0.0], &mut grad).unwrap();
            assert!(lp.is_finite(), "({c1},{c2}): non-finite lp {lp}");
            assert!(
                grad[0].is_finite(),
                "({c1},{c2}): non-finite grad {}",
                grad[0]
            );
            if (c1 - 40.0).abs() < 1e-9 {
                assert!((lp - (-804.608_442)).abs() < 1e-3, "got {lp}");
            }
        }

        // S3: Binomial endpoints (0, 4, 0) and (4, 4, 1) give log prob 0.0 (not NaN).
        for (y, n, p) in [(0u64, 4u64, 0.0_f64), (4, 4, 1.0)] {
            let mut g = FactorGraph::new();
            let _ = g
                .add_block("dummy", VarType::Continuous, &[], false)
                .unwrap();
            g.add_factor("bin", FactorKind::Binomial { y, n }, &[Expr::c(p)])
                .unwrap();
            let lp = g.eval_log_density(&[0.0]).unwrap();
            assert!(
                lp.is_finite() && lp.abs() < 1e-12,
                "({y},{n},{p}): got {lp}"
            );
        }

        // S4: Vectorized normal_lcdf sums into a scalar.
        let t = stanlib(
            "normal_lcdf",
            &[
                Tensor::vector(Kind::Vector, vec![Expr::c(0.0), Expr::c(0.0)], false),
                Tensor::scalar(Expr::c(0.0), false),
                Tensor::scalar(Expr::c(1.0), false),
            ],
        )
        .unwrap();
        assert!(t.is_scalar(), "normal_lcdf must return a scalar sum");
        let v = t.data[0].eval_f64(&|_| 0.0) + 1.0;
        let expected = 2.0 * numenomics_core::special::normal_lcdf(0.0) + 1.0;
        assert!(
            (v - expected).abs() < 1e-12,
            "vectorized normal_lcdf sum: got {v} vs {expected}"
        );

        // S5: Constant NormalLcdf preserves outward interval enclosure.
        let mut g = FactorGraph::new();
        let _ = g
            .add_block(
                "x",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        g.add_factor(
            "lcdf",
            FactorKind::Expression,
            &[Expr::c(3.0).normal_lcdf()],
        )
        .unwrap();
        let enc = g.eval_interval_enclosure(&[Interval::point(0.0)]).unwrap();
        let truth = -0.001_350_809_964_748_193_8_f64;
        assert!(
            enc.lo <= truth && truth <= enc.hi,
            "interval [{}, {}] must contain true ln Phi(3) = {truth}",
            enc.lo,
            enc.hi
        );

        // S6: Constant wiener_lccdf evaluates accurately via const_lcdf_lccdf_expr, and
        // FactorKind::WienerSurvival evaluates with exact value and Dual gradient.
        let t_w = stanlib(
            "wiener_lccdf",
            &[
                Tensor::scalar(Expr::c(0.8), false),
                Tensor::scalar(Expr::c(1.2), false),
                Tensor::scalar(Expr::c(0.15), false),
                Tensor::scalar(Expr::c(0.5), false),
                Tensor::scalar(Expr::c(1.5), false),
            ],
        )
        .unwrap();
        let w_val = t_w.data[0].eval_f64(&|_| 0.0);
        let w_expected = crate::wiener::wiener_lccdf(0.8, 1.2, 0.15, 0.5, 1.5);
        assert!(
            (w_val - w_expected).abs() < 1e-13,
            "const wiener_lccdf: got {w_val} vs {w_expected}"
        );

        let mut g_w = FactorGraph::new();
        let _ = g_w
            .add_block(
                "alpha",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        let _ = g_w
            .add_block(
                "tau",
                VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 0.5 }),
                &[],
                false,
            )
            .unwrap();
        let _ = g_w
            .add_block(
                "beta",
                VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 1.0 }),
                &[],
                false,
            )
            .unwrap();
        let _ = g_w
            .add_block("delta", VarType::Continuous, &[], false)
            .unwrap();
        g_w.add_factor(
            "surv",
            FactorKind::WienerSurvival { rt: 0.8 },
            &[Expr::slot(0), Expr::slot(1), Expr::slot(2), Expr::slot(3)],
        )
        .unwrap();
        let u_pt = [1.2_f64.ln(), (0.15_f64 / 0.35).ln(), 0.0, 1.5];
        let mut grad = [0.0; 4];
        let lp = g_w.eval_log_density_grad(&u_pt, &mut grad).unwrap();
        assert!(lp.is_finite() && grad.iter().all(|g| g.is_finite()));

        // NaN non-decision time must propagate NaN through FactorKind::WienerSurvival.
        let mut g_nan = FactorGraph::new();
        let _ = g_nan
            .add_block("alpha", VarType::Continuous, &[], false)
            .unwrap();
        let _ = g_nan
            .add_block("ndt", VarType::Continuous, &[], false)
            .unwrap();
        let _ = g_nan
            .add_block("beta", VarType::Continuous, &[], false)
            .unwrap();
        let _ = g_nan
            .add_block("delta", VarType::Continuous, &[], false)
            .unwrap();
        g_nan
            .add_factor(
                "surv_nan",
                FactorKind::WienerSurvival { rt: 0.8 },
                &[Expr::slot(0), Expr::slot(1), Expr::slot(2), Expr::slot(3)],
            )
            .unwrap();
        let lp_nan = g_nan.eval_log_density(&[1.2, f64::NAN, 0.5, 1.5]).unwrap();
        assert!(
            lp_nan.is_nan(),
            "WienerSurvival with ndt=NaN must return NaN, got {lp_nan}"
        );
    }
}
