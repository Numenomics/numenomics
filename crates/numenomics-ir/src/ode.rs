//! Non-stiff initial value problems with forward sensitivities, step for step as Stan's
//! `ode_rk45` / `integrate_ode_rk45` solves them.
//!
//! A numerical solution is a function of the solver, not of the equation alone: at the loose
//! tolerances used in models, two correct solvers differ in the third or fourth digit. The
//! compiled density must agree with the oracle to rounding, so this module reproduces
//! Boost.Odeint's controlled dense-output Dormand-Prince 5(4) stepper: the same tableau, error
//! norm (over states and sensitivities), step controller, first step and interpolation.

use core::cell::RefCell;

use crate::graph::expr::{apply_bin, apply_un};
use crate::graph::{BinOp, UnOp};
use crate::program::{Program, ProgramScratch};

/// Maximum value-vector size compiled into the flat zero-dispatch scalar RHS path.
const MAX_FLAT_VALS: usize = 256;
/// Maximum cached compiled RHS plans per thread.
const FLAT_CACHE_CAP: usize = 8;

/// Run-length coalesced homogeneous op kind for branch-free flat evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlatRunKind {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Abs,
    Square,
    Recip,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
    Tanh,
    OtherUn(UnOp),
    OtherBin(BinOp),
}

/// Coalesced run of consecutive identical scalar ops in `FlatOdeRhs::args[start..end]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FlatRun {
    kind: FlatRunKind,
    start: u16,
    end: u16,
}

/// Pre-flattened zero-dispatch scalar evaluator for small ODE RHS [`Program`]s.
///
/// Consecutive identical opcodes are coalesced into [`FlatRun`]s to eliminate indirect-branch
/// mispredictions while keeping direct `u16` value indices and zero `Index::read` / `vmath`
/// dispatch overhead. Constants are already loaded bit-for-bit into `ProgramScratch::vals` by
/// [`Program::prepare`].
#[derive(Clone, Debug)]
struct FlatOdeRhs {
    n_vals: usize,
    runs: Vec<FlatRun>,
    /// Packed `(dst, a, b)` slot indices; `b` is unused for unary ops.
    args: Vec<(u16, u16, u16)>,
}

impl FlatOdeRhs {
    #[inline]
    fn from_un_kind(op: UnOp) -> FlatRunKind {
        match op {
            UnOp::Neg => FlatRunKind::Neg,
            UnOp::Abs => FlatRunKind::Abs,
            UnOp::Square => FlatRunKind::Square,
            UnOp::Recip => FlatRunKind::Recip,
            UnOp::Sqrt => FlatRunKind::Sqrt,
            UnOp::Exp => FlatRunKind::Exp,
            UnOp::Ln => FlatRunKind::Ln,
            UnOp::Sin => FlatRunKind::Sin,
            UnOp::Cos => FlatRunKind::Cos,
            other => FlatRunKind::OtherUn(other),
        }
    }

    #[inline]
    fn from_bin_kind(op: BinOp) -> FlatRunKind {
        match op {
            BinOp::Add => FlatRunKind::Add,
            BinOp::Sub => FlatRunKind::Sub,
            BinOp::Mul => FlatRunKind::Mul,
            BinOp::Div => FlatRunKind::Div,
            other => FlatRunKind::OtherBin(other),
        }
    }

    fn push_op(&mut self, kind: FlatRunKind, dst: u16, a: u16, b: u16) {
        let idx = u16::try_from(self.args.len()).expect("flat args fit in u16");
        self.args.push((dst, a, b));
        if let Some(last) = self.runs.last_mut()
            && last.kind == kind
        {
            last.end = idx + 1;
        } else {
            self.runs.push(FlatRun {
                kind,
                start: idx,
                end: idx + 1,
            });
        }
    }

    /// Try to compile `program` into a flat scalar instruction list. Returns `None` if the
    /// program exceeds `MAX_FLAT_VALS` or contains any `ArrayMap` or unsupported construct.
    fn try_compile(program: &Program) -> Option<Self> {
        if program.operations() > MAX_FLAT_VALS {
            return None;
        }
        let repr = format!("{program:?}");
        parse_flat_ode_rhs(&repr)
    }

    #[inline]
    fn eval(&self, vals: &mut [f64]) {
        let v = &mut vals[..self.n_vals];
        for run in &self.runs {
            let slice = &self.args[run.start as usize..run.end as usize];
            match run.kind {
                FlatRunKind::Add => {
                    for &(d, a, b) in slice {
                        v[d as usize] = v[a as usize] + v[b as usize];
                    }
                }
                FlatRunKind::Sub => {
                    for &(d, a, b) in slice {
                        v[d as usize] = v[a as usize] - v[b as usize];
                    }
                }
                FlatRunKind::Mul => {
                    for &(d, a, b) in slice {
                        v[d as usize] = v[a as usize] * v[b as usize];
                    }
                }
                FlatRunKind::Div => {
                    for &(d, a, b) in slice {
                        v[d as usize] = v[a as usize] / v[b as usize];
                    }
                }
                FlatRunKind::Neg => {
                    for &(d, a, _) in slice {
                        v[d as usize] = -v[a as usize];
                    }
                }
                FlatRunKind::Abs => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].abs();
                    }
                }
                FlatRunKind::Square => {
                    for &(d, a, _) in slice {
                        let x = v[a as usize];
                        v[d as usize] = x * x;
                    }
                }
                FlatRunKind::Recip => {
                    for &(d, a, _) in slice {
                        v[d as usize] = 1.0 / v[a as usize];
                    }
                }
                FlatRunKind::Sqrt => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].sqrt();
                    }
                }
                FlatRunKind::Exp => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].exp();
                    }
                }
                FlatRunKind::Ln => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].ln();
                    }
                }
                FlatRunKind::Sin => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].sin();
                    }
                }
                FlatRunKind::Cos => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].cos();
                    }
                }
                FlatRunKind::Tanh => {
                    for &(d, a, _) in slice {
                        v[d as usize] = v[a as usize].tanh();
                    }
                }
                FlatRunKind::OtherUn(u) => {
                    for &(d, a, _) in slice {
                        v[d as usize] = apply_un(u, &v[a as usize]);
                    }
                }
                FlatRunKind::OtherBin(bi) => {
                    for &(d, a, b) in slice {
                        v[d as usize] = apply_bin(bi, v[a as usize], v[b as usize]);
                    }
                }
            }
        }
    }
}

/// Minimal parser for `Program`'s derived `Debug` representation. Only structural metadata and
/// integer indices are parsed; floating-point constants are never re-parsed because
/// [`Program::prepare`] already loads them bit-for-bit into `ProgramScratch::vals`.
struct DebugParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

#[derive(Clone, Debug)]
enum ParsedIndex {
    Run(usize),
    Same(usize),
    List(Vec<usize>),
}

impl ParsedIndex {
    fn get(&self, k: usize) -> Option<usize> {
        match self {
            Self::Run(s) => s.checked_add(k),
            Self::Same(i) => Some(*i),
            Self::List(ids) => ids.get(k).copied(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum ParsedOpKind {
    Un(UnOp),
    Tanh,
    Bin(BinOp),
}

impl<'a> DebugParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn consume(&mut self, lit: &str) -> Option<()> {
        self.skip_ws();
        let b = lit.as_bytes();
        if self.bytes.get(self.pos..self.pos + b.len()) == Some(b) {
            self.pos += b.len();
            Some(())
        } else {
            None
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_ident(&mut self) -> Option<&'a str> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len()
            && (self.bytes[self.pos].is_ascii_alphanumeric() || self.bytes[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            None
        } else {
            core::str::from_utf8(&self.bytes[start..self.pos]).ok()
        }
    }

    fn parse_usize(&mut self) -> Option<usize> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        core::str::from_utf8(&self.bytes[start..self.pos])
            .ok()?
            .parse()
            .ok()
    }

    fn parse_i32(&mut self) -> Option<i32> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let digits = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == digits {
            return None;
        }
        core::str::from_utf8(&self.bytes[start..self.pos])
            .ok()?
            .parse()
            .ok()
    }

    /// Skip a balanced `[...]` list (used to skip `constants: [...]` without parsing floats).
    fn skip_bracketed(&mut self) -> Option<()> {
        self.consume("[")?;
        let mut depth = 1_usize;
        while self.pos < self.bytes.len() && depth > 0 {
            match self.bytes[self.pos] {
                b'[' => depth += 1,
                b']' => depth -= 1,
                _ => {}
            }
            self.pos += 1;
        }
        (depth == 0).then_some(())
    }

    fn parse_un_op(&mut self) -> Option<UnOp> {
        let name = self.parse_ident()?;
        match name {
            "Neg" => Some(UnOp::Neg),
            "Abs" => Some(UnOp::Abs),
            "Exp" => Some(UnOp::Exp),
            "Ln" => Some(UnOp::Ln),
            "Sqrt" => Some(UnOp::Sqrt),
            "Square" => Some(UnOp::Square),
            "Recip" => Some(UnOp::Recip),
            "Sin" => Some(UnOp::Sin),
            "Cos" => Some(UnOp::Cos),
            "Ln1p" => Some(UnOp::Ln1p),
            "Expm1" => Some(UnOp::Expm1),
            "Softplus" => Some(UnOp::Softplus),
            "Sigmoid" => Some(UnOp::Sigmoid),
            "LogSigmoid" => Some(UnOp::LogSigmoid),
            "Erf" => Some(UnOp::Erf),
            "NormalLcdf" => Some(UnOp::NormalLcdf),
            "NormalLccdf" => Some(UnOp::NormalLccdf),
            "Lgamma" => Some(UnOp::Lgamma),
            "PowI" => {
                self.consume("(")?;
                let k = self.parse_i32()?;
                self.consume(")")?;
                Some(UnOp::PowI(k))
            }
            _ => None,
        }
    }

    fn parse_bin_op(&mut self) -> Option<BinOp> {
        match self.parse_ident()? {
            "Add" => Some(BinOp::Add),
            "Sub" => Some(BinOp::Sub),
            "Mul" => Some(BinOp::Mul),
            "Div" => Some(BinOp::Div),
            "LogAddExp" => Some(BinOp::LogAddExp),
            "LogDiffExp" => Some(BinOp::LogDiffExp),
            _ => None,
        }
    }

    fn parse_op_kind(&mut self) -> Option<ParsedOpKind> {
        match self.parse_ident()? {
            "Un" => {
                self.consume("(")?;
                let op = self.parse_un_op()?;
                self.consume(")")?;
                Some(ParsedOpKind::Un(op))
            }
            "Tanh" => Some(ParsedOpKind::Tanh),
            "Bin" => {
                self.consume("(")?;
                let op = self.parse_bin_op()?;
                self.consume(")")?;
                Some(ParsedOpKind::Bin(op))
            }
            _ => None,
        }
    }

    fn parse_index(&mut self) -> Option<ParsedIndex> {
        match self.parse_ident()? {
            "Run" => {
                self.consume("(")?;
                let s = self.parse_usize()?;
                self.consume(")")?;
                Some(ParsedIndex::Run(s))
            }
            "Same" => {
                self.consume("(")?;
                let i = self.parse_usize()?;
                self.consume(")")?;
                Some(ParsedIndex::Same(i))
            }
            "List" => {
                self.consume("(")?;
                self.consume("[")?;
                let mut ids = Vec::new();
                if self.peek() != Some(b']') {
                    loop {
                        ids.push(self.parse_usize()?);
                        if self.peek() == Some(b',') {
                            self.pos += 1;
                            if self.peek() == Some(b']') {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.consume("]")?;
                self.consume(")")?;
                Some(ParsedIndex::List(ids))
            }
            _ => None,
        }
    }

    fn parse_steps(&mut self) -> Option<Vec<(ParsedOpKind, usize, usize)>> {
        self.consume("[")?;
        let mut steps = Vec::new();
        if self.peek() != Some(b']') {
            loop {
                self.consume("Step")?;
                self.consume("{")?;
                self.consume("op:")?;
                let op = self.parse_op_kind()?;
                self.consume(",")?;
                self.consume("a:")?;
                let a = self.parse_usize()?;
                self.consume(",")?;
                self.consume("b:")?;
                let b = self.parse_usize()?;
                if self.peek() == Some(b',') {
                    self.pos += 1;
                }
                self.consume("}")?;
                steps.push((op, a, b));
                if self.peek() == Some(b',') {
                    self.pos += 1;
                    if self.peek() == Some(b']') {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.consume("]")?;
        Some(steps)
    }
}

enum ParsedBatchOp {
    Un(UnOp, ParsedIndex),
    Tanh(ParsedIndex),
    Bin(BinOp, ParsedIndex, ParsedIndex),
    Steps(Vec<(ParsedOpKind, usize, usize)>),
}

fn parse_flat_ode_rhs(repr: &str) -> Option<FlatOdeRhs> {
    let mut p = DebugParser::new(repr);
    p.consume("Program")?;
    p.consume("{")?;
    p.consume("id:")?;
    let _id = p.parse_usize()?;
    p.consume(",")?;
    p.consume("n_slots:")?;
    let _n_slots = p.parse_usize()?;
    p.consume(",")?;
    p.consume("constants:")?;
    p.skip_bracketed()?;
    p.consume(",")?;
    p.consume("n_vals:")?;
    let n_vals = p.parse_usize()?;
    if n_vals > MAX_FLAT_VALS {
        return None;
    }
    p.consume(",")?;
    p.consume("n_aux:")?;
    let _n_aux = p.parse_usize()?;
    p.consume(",")?;
    p.consume("batches:")?;
    p.consume("[")?;

    let mut flat = FlatOdeRhs {
        n_vals,
        runs: Vec::new(),
        args: Vec::with_capacity(n_vals),
    };
    if p.peek() != Some(b']') {
        loop {
            p.consume("Batch")?;
            p.consume("{")?;
            p.consume("op:")?;
            let batch_op = match p.parse_ident()? {
                "Un" => {
                    p.consume("(")?;
                    let u = p.parse_un_op()?;
                    p.consume(",")?;
                    let idx = p.parse_index()?;
                    p.consume(")")?;
                    ParsedBatchOp::Un(u, idx)
                }
                "Tanh" => {
                    p.consume("(")?;
                    let idx = p.parse_index()?;
                    p.consume(")")?;
                    ParsedBatchOp::Tanh(idx)
                }
                "Bin" => {
                    p.consume("(")?;
                    let b = p.parse_bin_op()?;
                    p.consume(",")?;
                    let ia = p.parse_index()?;
                    p.consume(",")?;
                    let ib = p.parse_index()?;
                    p.consume(")")?;
                    ParsedBatchOp::Bin(b, ia, ib)
                }
                "Steps" => {
                    p.consume("(")?;
                    let steps = p.parse_steps()?;
                    p.consume(")")?;
                    ParsedBatchOp::Steps(steps)
                }
                // `Map(...)` or any future op falls back to `Program::run`.
                _ => return None,
            };
            p.consume(",")?;
            p.consume("out:")?;
            let out = p.parse_usize()?;
            p.consume(",")?;
            p.consume("n:")?;
            let n = p.parse_usize()?;
            p.consume(",")?;
            p.consume("aux:")?;
            let _aux = p.parse_usize()?;
            if p.peek() == Some(b',') {
                p.pos += 1;
            }
            p.consume("}")?;

            if out.checked_add(n)? > n_vals {
                return None;
            }
            match batch_op {
                ParsedBatchOp::Un(u, idx) => {
                    let kind = FlatOdeRhs::from_un_kind(u);
                    for k in 0..n {
                        let a = idx.get(k)?;
                        if a >= out {
                            return None;
                        }
                        let dst = u16::try_from(out + k).ok()?;
                        let src = u16::try_from(a).ok()?;
                        flat.push_op(kind, dst, src, 0);
                    }
                }
                ParsedBatchOp::Tanh(idx) => {
                    for k in 0..n {
                        let a = idx.get(k)?;
                        if a >= out {
                            return None;
                        }
                        let dst = u16::try_from(out + k).ok()?;
                        let src = u16::try_from(a).ok()?;
                        flat.push_op(FlatRunKind::Tanh, dst, src, 0);
                    }
                }
                ParsedBatchOp::Bin(bi, ia, ib) => {
                    let kind = FlatOdeRhs::from_bin_kind(bi);
                    for k in 0..n {
                        let a = ia.get(k)?;
                        let b = ib.get(k)?;
                        if a >= out || b >= out {
                            return None;
                        }
                        let dst = u16::try_from(out + k).ok()?;
                        let sa = u16::try_from(a).ok()?;
                        let sb = u16::try_from(b).ok()?;
                        flat.push_op(kind, dst, sa, sb);
                    }
                }
                ParsedBatchOp::Steps(steps) => {
                    if steps.len() != n {
                        return None;
                    }
                    for (k, (kind, a, b)) in steps.into_iter().enumerate() {
                        let d_idx = out + k;
                        let dst = u16::try_from(d_idx).ok()?;
                        match kind {
                            ParsedOpKind::Un(u) => {
                                if a >= d_idx {
                                    return None;
                                }
                                let sa = u16::try_from(a).ok()?;
                                flat.push_op(FlatOdeRhs::from_un_kind(u), dst, sa, 0);
                            }
                            ParsedOpKind::Tanh => {
                                if a >= d_idx {
                                    return None;
                                }
                                let sa = u16::try_from(a).ok()?;
                                flat.push_op(FlatRunKind::Tanh, dst, sa, 0);
                            }
                            ParsedOpKind::Bin(bi) => {
                                if a >= d_idx || b >= d_idx {
                                    return None;
                                }
                                let sa = u16::try_from(a).ok()?;
                                let sb = u16::try_from(b).ok()?;
                                flat.push_op(FlatOdeRhs::from_bin_kind(bi), dst, sa, sb);
                            }
                        }
                    }
                }
            }

            if p.peek() == Some(b',') {
                p.pos += 1;
                if p.peek() == Some(b']') {
                    break;
                }
            } else {
                break;
            }
        }
    }
    p.consume("]")?;
    if p.peek() == Some(b',') {
        p.pos += 1;
    }
    p.consume("}")?;
    Some(flat)
}

struct CachedFlatRhs {
    program: Program,
    flat: Option<FlatOdeRhs>,
}

#[derive(Default)]
struct OdeThreadState {
    scratch: ProgramScratch,
    flat_cache: Vec<CachedFlatRhs>,
}

impl OdeThreadState {
    fn lookup_or_compile(&mut self, program: &Program) -> Option<&FlatOdeRhs> {
        if let Some(pos) = self.flat_cache.iter().position(|e| e.program == *program) {
            if pos > 0 {
                self.flat_cache.swap(0, pos);
            }
            return self.flat_cache[0].flat.as_ref();
        }
        let flat = FlatOdeRhs::try_compile(program);
        if self.flat_cache.len() >= FLAT_CACHE_CAP {
            self.flat_cache.pop();
        }
        self.flat_cache.insert(
            0,
            CachedFlatRhs {
                program: program.clone(),
                flat,
            },
        );
        self.flat_cache[0].flat.as_ref()
    }
}

thread_local! {
    /// Reusable RHS scratch and flat-program cache per thread so repeated [`Rk45::solve`] calls
    /// perform zero heap allocations while remaining thread-safe and re-entrant.
    static ODE_STATE: RefCell<OdeThreadState> = RefCell::new(OdeThreadState::default());
}

fn with_ode_state<R>(f: impl FnOnce(&mut OdeThreadState) -> R) -> R {
    ODE_STATE.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = OdeThreadState::default();
            f(&mut fallback)
        }
    })
}

/// Boost's `failed_step_checker`: a step fails after this many rejected trials.
const MAX_REJECTIONS: usize = 500;
/// Stan's initial step size.
const FIRST_STEP: f64 = 0.1;

/// Nonzero entry of the Jacobian of the right-hand side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JacobianEntry {
    pub(crate) state: usize,
    /// Differentiated argument: states first, then parameters.
    pub(crate) arg: usize,
    /// Value position in the right-hand side program.
    pub(crate) at: u32,
}

/// `dz/dt = f(t, z, theta)`, `z(t0) = z0`, as a map from `(z0, theta)` to `z(ts)`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rk45 {
    pub(crate) n_states: usize,
    pub(crate) n_params: usize,
    /// Whether the initial state and the parameters depend on model parameters. Stan
    /// integrates sensitivities for exactly those, and they take part in the error control.
    pub(crate) active: [bool; 2],
    pub(crate) t0: f64,
    /// Output times, ascending and after `t0`.
    pub(crate) ts: Vec<f64>,
    pub(crate) rel_tol: f64,
    pub(crate) abs_tol: f64,
    /// Steps allowed between two output times.
    pub(crate) max_steps: usize,
    /// Computes `f` and its Jacobian from the slots `t, z, theta`.
    pub(crate) rhs: Program,
    pub(crate) derivatives: Vec<u32>,
    pub(crate) jacobian: Vec<JacobianEntry>,
}

/// Maximum Jacobian entries packed into zero-allocation stack arrays inside [`Coupled`].
const MAX_PACKED_JAC: usize = 32;

/// Right-hand side of the coupled system: `n` states, then the sensitivities of each state.
struct Coupled<'a> {
    ode: &'a Rk45,
    flat: Option<&'a FlatOdeRhs>,
    scratch: &'a mut ProgramScratch,
    /// Pre-packed `(val_idx, dst_row_off, src_row_off)` for state-state Jacobian entries.
    state_jac: [(u16, u16, u16); MAX_PACKED_JAC],
    n_state_jac: usize,
    /// Pre-packed `(val_idx, dst_idx)` for state-parameter Jacobian entries.
    param_jac: [(u16, u16); MAX_PACKED_JAC],
    n_param_jac: usize,
    use_packed_jac: bool,
}

impl<'a> Coupled<'a> {
    fn new(
        ode: &'a Rk45,
        theta: &[f64],
        flat: Option<&'a FlatOdeRhs>,
        scratch: &'a mut ProgramScratch,
    ) -> Self {
        ode.rhs.prepare(scratch);
        scratch.vals[1 + ode.n_states..][..theta.len()].copy_from_slice(theta);

        let n = ode.n_states;
        let ns = ode.n_sens();
        let active_params = ode.active[1];
        let param_base = ns.saturating_sub(ode.n_params);
        let mut state_jac = [(0_u16, 0_u16, 0_u16); MAX_PACKED_JAC];
        let mut param_jac = [(0_u16, 0_u16); MAX_PACKED_JAC];
        let mut n_state_jac = 0;
        let mut n_param_jac = 0;
        let mut use_packed_jac = true;
        for e in &ode.jacobian {
            let Ok(at) = u16::try_from(e.at) else {
                use_packed_jac = false;
                break;
            };
            if e.arg < n {
                let (Ok(dst), Ok(src)) = (u16::try_from(e.state * ns), u16::try_from(e.arg * ns))
                else {
                    use_packed_jac = false;
                    break;
                };
                if n_state_jac == MAX_PACKED_JAC {
                    use_packed_jac = false;
                    break;
                }
                state_jac[n_state_jac] = (at, dst, src);
                n_state_jac += 1;
            } else if active_params {
                let Ok(dst) = u16::try_from(e.state * ns + param_base + e.arg - n) else {
                    use_packed_jac = false;
                    break;
                };
                if n_param_jac == MAX_PACKED_JAC {
                    use_packed_jac = false;
                    break;
                }
                param_jac[n_param_jac] = (at, dst);
                n_param_jac += 1;
            }
        }

        Self {
            ode,
            flat,
            scratch,
            state_jac,
            n_state_jac,
            param_jac,
            n_param_jac,
            use_packed_jac,
        }
    }

    #[inline]
    fn eval(&mut self, t: f64, x: &[f64], dx: &mut [f64]) {
        let n = self.ode.n_states;
        let ns = self.ode.n_sens();
        self.scratch.vals[0] = t;
        self.scratch.vals[1..=n].copy_from_slice(&x[..n]);
        if let Some(flat) = self.flat {
            flat.eval(&mut self.scratch.vals);
        } else {
            self.ode.rhs.run(self.scratch);
        }
        let vals = &self.scratch.vals;
        for (d, &p) in dx.iter_mut().zip(&self.ode.derivatives) {
            *d = vals[p as usize];
        }
        let (sens, d_sens) = (&x[n..], &mut dx[n..]);
        d_sens.fill(0.0);
        if self.use_packed_jac {
            for &(at, dst, src) in &self.state_jac[..self.n_state_jac] {
                let v = vals[at as usize];
                let row = &mut d_sens[dst as usize..dst as usize + ns];
                let s_row = &sens[src as usize..src as usize + ns];
                for (d, &s) in row.iter_mut().zip(s_row) {
                    *d += v * s;
                }
            }
            for &(at, dst) in &self.param_jac[..self.n_param_jac] {
                d_sens[dst as usize] += vals[at as usize];
            }
        } else {
            let active_params = self.ode.active[1];
            let param_base = ns.saturating_sub(self.ode.n_params);
            for e in &self.ode.jacobian {
                let v = vals[e.at as usize];
                let row = &mut d_sens[e.state * ns..e.state * ns + ns];
                if e.arg < n {
                    let src = &sens[e.arg * ns..e.arg * ns + ns];
                    for (d, &s) in row.iter_mut().zip(src) {
                        *d += v * s;
                    }
                } else if active_params {
                    row[param_base + e.arg - n] += v;
                }
            }
        }
    }
}

/// `out = x + sum_j k[j] * d[j]`.
#[inline]
fn combine<const K: usize>(out: &mut [f64], x: &[f64], k: [f64; K], d: [&[f64]; K]) {
    let m = out.len();
    let (x, d) = (&x[..m], d.map(|d| &d[..m]));
    for i in 0..m {
        let mut v = x[i];
        for j in 0..K {
            v += k[j] * d[j][i];
        }
        out[i] = v;
    }
}

impl Rk45 {
    pub(crate) const fn n_in(&self) -> usize {
        self.n_states + self.n_params
    }

    pub(crate) const fn n_out(&self) -> usize {
        self.n_states * self.ts.len()
    }

    /// Sensitivities per state.
    const fn n_sens(&self) -> usize {
        let states = if self.active[0] { self.n_states } else { 0 };
        states + if self.active[1] { self.n_params } else { 0 }
    }

    const fn coupled_len(&self) -> usize {
        self.n_states * (1 + self.n_sens())
    }

    pub(crate) const fn n_work(&self) -> usize {
        self.n_out() * self.n_sens() + 11 * self.coupled_len()
    }

    /// Write `z(ts)` to `out` and its Jacobian to the front of `work`. Returns `false` where
    /// Stan reports a failed integration.
    pub(crate) fn solve(&self, arg: &[f64], out: &mut [f64], work: &mut [f64]) -> bool {
        if arg.iter().any(|x| !x.is_finite()) {
            return false;
        }
        with_ode_state(|state| {
            let flat = state.lookup_or_compile(&self.rhs).is_some();
            // Split borrow between `flat_cache` (immutable after lookup) and `scratch` (mutable).
            let flat_ref = if flat {
                state.flat_cache[0].flat.as_ref()
            } else {
                None
            };
            self.solve_with_scratch(arg, out, work, flat_ref, &mut state.scratch)
        })
    }

    fn solve_with_scratch(
        &self,
        arg: &[f64],
        out: &mut [f64],
        work: &mut [f64],
        flat: Option<&FlatOdeRhs>,
        scratch: &mut ProgramScratch,
    ) -> bool {
        const ERROR_WEIGHTS: [f64; 6] = error_weights();
        // `5.0_f64.powi(-5) == 1.0 / 3125.0`, at which `0.9 * error^(-1/5) == 4.5` exactly.
        const MIN_GROW_ERROR: f64 = 1.0 / 3125.0;
        const MAX_GROW_FACTOR: f64 = 4.5;
        // `(0.9 / 0.2)^3 == 91.125`, above which `(0.9 * error^(-1/3)).max(0.2) == 0.2` exactly.
        const MAX_SHRINK_ERROR: f64 = 91.125;

        let (n, ns, m) = (self.n_states, self.n_sens(), self.coupled_len());
        let (z0, theta) = arg.split_at(n);
        let mut f = Coupled::new(self, theta, flat, scratch);
        let (jac, rest) = work.split_at_mut(self.n_out() * ns);
        let mut buffers = rest.chunks_exact_mut(m);
        let mut next = || buffers.next().expect("eleven buffers");
        let (mut x, mut x_new, tmp) = (next(), next(), next());
        // `k[0]` and `k[6]` are the derivatives at the two ends of the current step.
        let (mut k1, k2, k3, k4, k5, k6, mut k7) =
            (next(), next(), next(), next(), next(), next(), next());
        let dense = next();
        x.fill(0.0);
        x[..n].copy_from_slice(z0);
        if self.active[0] {
            for i in 0..n {
                x[n + i * ns + i] = 1.0;
            }
        }

        let last = self.ts[self.ts.len() - 1];
        let reached = |a: f64, b: f64| a - b <= f64::EPSILON;
        let (mut t_old, mut t, mut dt) = (self.t0, self.t0, FIRST_STEP);
        let mut fresh = true;
        let (mut done, mut steps) = (0, 0);
        loop {
            while done < self.ts.len() && reached(self.ts[done], t) {
                let h = t - t_old;
                let b = interpolation((self.ts[done] - t_old) / h).map(|b| h * b);
                // `x_new` holds the state at the start of the step just taken.
                combine(dense, x_new, b, [k1, k3, k4, k5, k6, k7]);
                out[done * n..][..n].copy_from_slice(&dense[..n]);
                jac[done * n * ns..][..n * ns].copy_from_slice(&dense[n..]);
                (done, steps) = (done + 1, 0);
            }
            if done == self.ts.len() {
                return true;
            }
            if !reached(t + dt, last) {
                // Finish exactly on the last output time.
                (dt, fresh) = (last - t, true);
            }
            if steps == self.max_steps {
                return false;
            }
            steps += 1;
            if fresh {
                f.eval(t, x, k1);
                fresh = false;
            } else {
                // First same as last: the derivative at the end starts the next step.
                core::mem::swap(&mut k1, &mut k7);
            }
            t_old = t;
            let mut rejected = 0;
            loop {
                let h = dt;
                combine(tmp, x, [h * 0.2], [k1]);
                f.eval(t + h * 0.2, tmp, k2);
                combine(tmp, x, [h * (3.0 / 40.0), h * (9.0 / 40.0)], [k1, k2]);
                f.eval(t + h * 0.3, tmp, k3);
                let b = [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0].map(|b| h * b);
                combine(tmp, x, b, [k1, k2, k3]);
                f.eval(t + h * 0.8, tmp, k4);
                let b = [
                    19372.0 / 6561.0,
                    -25360.0 / 2187.0,
                    64448.0 / 6561.0,
                    -212.0 / 729.0,
                ];
                combine(tmp, x, b.map(|b| h * b), [k1, k2, k3, k4]);
                f.eval(t + h * (8.0 / 9.0), tmp, k5);
                let b = [
                    9017.0 / 3168.0,
                    -355.0 / 33.0,
                    46732.0 / 5247.0,
                    49.0 / 176.0,
                    -5103.0 / 18656.0,
                ];
                combine(tmp, x, b.map(|b| h * b), [k1, k2, k3, k4, k5]);
                f.eval(t + h, tmp, k6);
                combine(x_new, x, FIFTH_ORDER.map(|b| h * b), [k1, k3, k4, k5, k6]);
                f.eval(t + h, x_new, k7);

                let e = ERROR_WEIGHTS.map(|b| h * b);
                let abs_h = h.abs();
                let (xm, k1m, k3m, k4m, k5m, k6m, k7m) = (
                    &x[..m],
                    &k1[..m],
                    &k3[..m],
                    &k4[..m],
                    &k5[..m],
                    &k6[..m],
                    &k7[..m],
                );
                let mut error = 0.0_f64;
                for i in 0..m {
                    let diff = e[0] * k1m[i]
                        + e[1] * k3m[i]
                        + e[2] * k4m[i]
                        + e[3] * k5m[i]
                        + e[4] * k6m[i]
                        + e[5] * k7m[i];
                    let size = xm[i].abs() + abs_h * k1m[i].abs();
                    let ratio = diff.abs() / (self.abs_tol + self.rel_tol * size);
                    if ratio > error || ratio.is_nan() {
                        error = ratio;
                    }
                }
                if error > 1.0 {
                    dt *= if error >= MAX_SHRINK_ERROR {
                        0.2
                    } else {
                        (0.9 / error.cbrt()).max(0.2)
                    };
                    rejected += 1;
                    if rejected == MAX_REJECTIONS {
                        return false;
                    }
                    continue;
                }
                t += h;
                if error < 0.5 {
                    dt *= if error <= MIN_GROW_ERROR {
                        MAX_GROW_FACTOR
                    } else {
                        0.9 * (-0.2 * error.ln()).exp()
                    };
                }
                break;
            }
            // A state that is not finite never becomes finite again.
            if !x_new.iter().all(|x| x.is_finite()) {
                return false;
            }
            core::mem::swap(&mut x, &mut x_new);
        }
    }

    /// See [`ArrayMap::vjp`](crate::array_map::ArrayMap::vjp).
    pub(crate) fn vjp(&self, work: &[f64], g_out: &[f64], g_in: &mut [f64]) {
        let ns = self.n_sens();
        let active = &mut g_in[if self.active[0] { 0 } else { self.n_states }..][..ns];
        for (o, &g) in g_out.iter().enumerate() {
            for (a, s) in active.iter_mut().zip(&work[o * ns..][..ns]) {
                *a += g * s;
            }
        }
    }
}

/// Fifth-order weights of stages 1, 3, 4, 5, 6.
const FIFTH_ORDER: [f64; 5] = [
    35.0 / 384.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
];

/// Fifth minus fourth order weights of stages 1, 3, 4, 5, 6, 7.
const fn error_weights() -> [f64; 6] {
    let [c1, c3, c4, c5, c6] = FIFTH_ORDER;
    [
        c1 - 5179.0 / 57600.0,
        c3 - 7571.0 / 16695.0,
        c4 - 393.0 / 640.0,
        c5 + 92097.0 / 339_200.0,
        c6 - 187.0 / 2100.0,
        -1.0 / 40.0,
    ]
}

/// Weights of stages 1, 3, 4, 5, 6, 7 for the state at the fraction `theta` of a step.
fn interpolation(theta: f64) -> [f64; 6] {
    let [b1, b3, b4, b5, b6] = FIFTH_ORDER;
    let x1 = 5.0 * (2_558_722_523.0 - 31_403_016.0 * theta) / 11_282_082_432.0;
    let x3 = 100.0 * (882_725_551.0 - 15_701_508.0 * theta) / 32_700_410_799.0;
    let x4 = 25.0 * (443_332_067.0 - 31_403_016.0 * theta) / 1_880_347_072.0;
    let x5 = 32_805.0 * (23_143_187.0 - 3_489_224.0 * theta) / 199_316_789_632.0;
    let x6 = 55.0 * (29_972_135.0 - 7_076_736.0 * theta) / 822_651_844.0;
    let x7 = 10.0 * (7_414_447.0 - 829_305.0 * theta) / 29_380_423.0;
    let (m, sq) = (theta - 1.0, theta * theta);
    let (a, b, c, d) = (sq * (3.0 - 2.0 * theta), sq * m, sq * m * m, theta * m * m);
    [
        a * b1 - c * x1 + d,
        a * b3 + c * x3,
        a * b4 - c * x4,
        a * b5 + c * x5,
        a * b6 - c * x6,
        b + c * x7,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array_map::ArrayMap;
    use crate::graph::Expr;
    use crate::program::ProgramBuilder;

    #[allow(clippy::too_many_arguments)]
    fn build_ode(
        n_states: usize,
        n_params: usize,
        active: [bool; 2],
        t0: f64,
        ts: Vec<f64>,
        rel_tol: f64,
        abs_tol: f64,
        max_steps: usize,
        rhs_exprs: &[Expr],
    ) -> Rk45 {
        let mut pb = ProgramBuilder::new(1 + n_states + n_params, Vec::new());
        let args: Vec<u32> = (1..=n_states + n_params).map(|s| pb.slot(s)).collect();
        let mut roots = Vec::new();
        for e in rhs_exprs {
            roots.push(pb.expr(e).unwrap());
        }
        let mut entries = Vec::new();
        for state in 0..n_states {
            let g = pb.gradient(roots[state], &args).unwrap();
            for (arg, d) in g.into_iter().enumerate() {
                if let Some(d) = d {
                    entries.push((state, arg));
                    roots.push(d);
                }
            }
        }
        let (rhs, position) = pb.finish(&roots);
        let at = |id: u32| position[id as usize];
        let derivatives = roots[..n_states].iter().map(|&r| at(r)).collect();
        let jacobian = entries
            .iter()
            .zip(&roots[n_states..])
            .map(|(&(state, arg), &d)| JacobianEntry {
                state,
                arg,
                at: at(d),
            })
            .collect();
        Rk45 {
            n_states,
            n_params,
            active,
            t0,
            ts,
            rel_tol,
            abs_tol,
            max_steps,
            rhs,
            derivatives,
            jacobian,
        }
    }

    fn assert_flat_matches_program_run(ode: &Rk45, arg: &[f64], expect_flat: bool) {
        let flat = FlatOdeRhs::try_compile(&ode.rhs);
        assert_eq!(flat.is_some(), expect_flat, "flat compilation expectation");

        let mut out_ref = vec![0.0; ode.n_out()];
        let mut work_ref = vec![0.0; ode.n_work()];
        let mut sc_ref = ProgramScratch::default();
        let ok_ref = ode.solve_with_scratch(arg, &mut out_ref, &mut work_ref, None, &mut sc_ref);

        let mut out_fast = vec![0.0; ode.n_out()];
        let mut work_fast = vec![0.0; ode.n_work()];
        let ok_fast = ode.solve(arg, &mut out_fast, &mut work_fast);

        assert_eq!(ok_fast, ok_ref, "solve status mismatch");
        if ok_ref {
            let ns = ode.n_sens();
            let jac_len = ode.n_out() * ns;
            for (i, (&a, &b)) in out_fast.iter().zip(&out_ref).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-13 * (1.0 + b.abs()),
                    "out[{i}]: fast={a:e} ref={b:e}"
                );
            }
            for (i, (&a, &b)) in work_fast[..jac_len]
                .iter()
                .zip(&work_ref[..jac_len])
                .enumerate()
            {
                assert!(
                    (a - b).abs() <= 1e-13 * (1.0 + b.abs()),
                    "jac[{i}]: fast={a:e} ref={b:e}"
                );
            }
        }
    }

    #[test]
    fn lotka_volterra_2state_and_edge_cases_match_program_run() {
        // Slots: 0 = t, 1 = u, 2 = v, 3 = alpha, 4 = beta, 5 = gamma, 6 = delta
        let (u, v) = (Expr::Slot(1), Expr::Slot(2));
        let (alpha, beta, gamma, delta) =
            (Expr::Slot(3), Expr::Slot(4), Expr::Slot(5), Expr::Slot(6));
        let rhs = [
            (alpha - beta * v.clone()) * u.clone(),
            (-gamma + delta * u) * v,
        ];
        let ts: Vec<f64> = (1..=20).map(f64::from).collect();
        let arg = [30.0, 4.0, 0.55, 0.028, 0.84, 0.026];

        // Standard 20 time points with full sensitivities (m = 2 + 2*(2+4) = 14)
        let ode = build_ode(2, 4, [true, true], 0.0, ts, 1e-6, 1e-6, 10_000, &rhs);
        assert_flat_matches_program_run(&ode, &arg, true);

        // Tight tolerance / stiff-ish long horizon
        let ode_tight = build_ode(
            2,
            4,
            [true, true],
            0.0,
            vec![0.5, 2.0, 5.0, 10.0],
            1e-10,
            1e-10,
            100_000,
            &rhs,
        );
        assert_flat_matches_program_run(&ode_tight, &arg, true);

        // Single output time (n_times = 1)
        let ode_one = build_ode(2, 4, [true, true], 0.0, vec![1.5], 1e-6, 1e-6, 10_000, &rhs);
        assert_flat_matches_program_run(&ode_one, &arg, true);

        // Tiny t_span
        let ode_tiny = build_ode(
            2,
            4,
            [true, true],
            0.0,
            vec![1e-6, 2e-6],
            1e-8,
            1e-8,
            10_000,
            &rhs,
        );
        assert_flat_matches_program_run(&ode_tiny, &arg, true);

        // Zero initial states
        let zero_arg = [0.0, 0.0, 0.55, 0.028, 0.84, 0.026];
        assert_flat_matches_program_run(&ode_one, &zero_arg, true);
    }

    #[test]
    fn sir_3state_ode_matches_program_run() {
        // Slots: 0 = t, 1 = S, 2 = I, 3 = R, 4 = beta, 5 = gamma
        let (s, i) = (Expr::Slot(1), Expr::Slot(2));
        let (beta, gamma) = (Expr::Slot(4), Expr::Slot(5));
        let n_pop = Expr::c(1000.0);
        let inf = beta * s * i.clone() / n_pop;
        let rec = gamma * i;
        let rhs = [-inf.clone(), inf - rec.clone(), rec];
        let ts: Vec<f64> = (1..=14).map(f64::from).collect();
        let ode = build_ode(3, 2, [true, true], 0.0, ts, 1e-7, 1e-7, 50_000, &rhs);
        assert_flat_matches_program_run(&ode, &[999.0, 1.0, 0.0, 0.45, 0.15], true);
    }

    #[test]
    fn fallback_path_handles_array_map_and_large_rhs() {
        // Build a small Program containing an ArrayMap (`LogSumExpRows`), which must fall back.
        let mut pb = ProgramBuilder::new(4, Vec::new());
        let (s1, s2, s3) = (pb.slot(1), pb.slot(2), pb.slot(3));
        let out_lse = pb.call(
            ArrayMap::LogSumExpRows { rows: 1, cols: 3 },
            vec![s1, s2, s3],
        )[0];
        let neg = pb.un(UnOp::Neg, out_lse);
        let (rhs, pos) = pb.finish(&[neg]);
        let ode = Rk45 {
            n_states: 2,
            n_params: 1,
            active: [false, true],
            t0: 0.0,
            ts: vec![0.5, 1.0],
            rel_tol: 1e-6,
            abs_tol: 1e-6,
            max_steps: 1000,
            rhs,
            derivatives: vec![pos[neg as usize], pos[neg as usize]],
            jacobian: Vec::new(),
        };
        assert_flat_matches_program_run(&ode, &[1.0, 0.5, 0.2], false);

        // Also build an oversized scalar Program (`operations() > MAX_FLAT_VALS`) -> fallback.
        let mut pb_big = ProgramBuilder::new(3, Vec::new());
        let mut acc = pb_big.slot(1);
        let p = pb_big.slot(2);
        for k in 0..=MAX_FLAT_VALS {
            let c = pb_big.constant(1e-4 * (k as f64 + 1.0));
            let prod = pb_big.bin(BinOp::Mul, acc, c);
            acc = pb_big.bin(BinOp::Add, prod, p);
        }
        let neg_big = pb_big.un(UnOp::Neg, acc);
        let (rhs_big, pos_big) = pb_big.finish(&[neg_big]);
        let ode_big = Rk45 {
            n_states: 1,
            n_params: 1,
            active: [false, true],
            t0: 0.0,
            ts: vec![0.25],
            rel_tol: 1e-6,
            abs_tol: 1e-6,
            max_steps: 1000,
            rhs: rhs_big,
            derivatives: vec![pos_big[neg_big as usize]],
            jacobian: Vec::new(),
        };
        assert_flat_matches_program_run(&ode_big, &[0.5, 0.1], false);
    }

    #[test]
    #[ignore = "microbenchmark"]
    fn bench_ode_flat_vs_program_run() {
        use std::hint::black_box;
        use std::time::Instant;

        fn median_us(mut f: impl FnMut()) -> f64 {
            let t0 = Instant::now();
            let mut n = 0_u32;
            while t0.elapsed().as_millis() < 40 {
                f();
                n += 1;
            }
            let n = (n / 2).max(1);
            let mut v: Vec<f64> = (0..9)
                .map(|_| {
                    let ts = Instant::now();
                    for _ in 0..n {
                        f();
                    }
                    ts.elapsed().as_secs_f64() * 1e6 / f64::from(n)
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v[4]
        }

        // 1. Lotka-Volterra (2-state, 4-param, 20 time points, m=14)
        let (u, v) = (Expr::Slot(1), Expr::Slot(2));
        let (alpha, beta, gamma, delta) =
            (Expr::Slot(3), Expr::Slot(4), Expr::Slot(5), Expr::Slot(6));
        let lv_rhs = [
            (alpha - beta * v.clone()) * u.clone(),
            (-gamma + delta * u) * v,
        ];
        let lv_ode = build_ode(
            2,
            4,
            [true, true],
            0.0,
            (1..=20).map(f64::from).collect(),
            1e-5,
            1e-3,
            500,
            &lv_rhs,
        );
        let lv_arg = [30.0, 4.0, 0.55, 0.028, 0.84, 0.026];
        let lv_flat = FlatOdeRhs::try_compile(&lv_ode.rhs).expect("lv flat");
        eprintln!(
            "LV rhs: n_vals={} runs={} args={} rhs_debug={:?}",
            lv_flat.n_vals,
            lv_flat.runs.len(),
            lv_flat.args.len(),
            lv_ode.rhs
        );

        let mut out = vec![0.0; lv_ode.n_out()];
        let mut work = vec![0.0; lv_ode.n_work()];
        let mut sc = ProgramScratch::default();
        let lv_old = median_us(|| {
            black_box(lv_ode.solve_with_scratch(
                black_box(&lv_arg),
                &mut out,
                &mut work,
                None,
                &mut sc,
            ));
        });
        let lv_new = median_us(|| {
            black_box(lv_ode.solve(black_box(&lv_arg), &mut out, &mut work));
        });
        eprintln!(
            "BENCH_RK45 lotka_volterra (20 ts, m=14): old={lv_old:.2} us  new={lv_new:.2} us  speedup={:.2}x",
            lv_old / lv_new
        );

        // Also benchmark pure RHS eval (Coupled::eval) old vs new:
        let mut dx = vec![0.0; lv_ode.coupled_len()];
        let x_state = vec![1.0_f64; lv_ode.coupled_len()];
        let mut f_old = Coupled::new(&lv_ode, &lv_arg[2..], None, &mut sc);
        let rhs_old = median_us(|| {
            for _ in 0..240 {
                f_old.eval(1.0, black_box(&x_state), &mut dx);
            }
            black_box(&dx);
        });
        let mut f_new = Coupled::new(&lv_ode, &lv_arg[2..], Some(&lv_flat), &mut sc);
        let rhs_new = median_us(|| {
            for _ in 0..240 {
                f_new.eval(1.0, black_box(&x_state), &mut dx);
            }
            black_box(&dx);
        });
        eprintln!(
            "BENCH_RHS_240 lotka_volterra: old={rhs_old:.2} us  new={rhs_new:.2} us  speedup={:.2}x",
            rhs_old / rhs_new
        );

        // 2. SIR 3-state ODE (14 time points)
        let (s, i) = (Expr::Slot(1), Expr::Slot(2));
        let (beta_s, gamma_s) = (Expr::Slot(4), Expr::Slot(5));
        let inf = beta_s * s * i.clone() / Expr::c(1000.0);
        let rec = gamma_s * i;
        let sir_rhs = [-inf.clone(), inf - rec.clone(), rec];
        let sir_ode = build_ode(
            3,
            2,
            [true, true],
            0.0,
            (1..=14).map(f64::from).collect(),
            1e-6,
            1e-6,
            10_000,
            &sir_rhs,
        );
        let sir_arg = [999.0, 1.0, 0.0, 0.45, 0.15];
        let mut sir_out = vec![0.0; sir_ode.n_out()];
        let mut sir_work = vec![0.0; sir_ode.n_work()];
        let sir_old = median_us(|| {
            black_box(sir_ode.solve_with_scratch(
                black_box(&sir_arg),
                &mut sir_out,
                &mut sir_work,
                None,
                &mut sc,
            ));
        });
        let sir_new = median_us(|| {
            black_box(sir_ode.solve(black_box(&sir_arg), &mut sir_out, &mut sir_work));
        });
        eprintln!(
            "BENCH_RK45 sir_3state (14 ts): old={sir_old:.2} us  new={sir_new:.2} us  speedup={:.2}x",
            sir_old / sir_new
        );
    }
}
