//! Tono flat word-array proof certificates and decoupled `O(nodes)` replay verifier.
//!
//! Zero `unsafe`, zero search, overflow-checked `i64` linear arithmetic for
//! side-conditions emitted by untrusted optimizer passes (e.g. strict posterior
//! precision `1/tau^2 + n_g/sigma^2 > 0` in block-diagonal Gaussian elimination).

use thiserror::Error;

/// Magic header word identifying a Tono flat word-array certificate (`"TONOCERT"`).
pub const TONO_MAGIC: i64 = 0x544F_4E4F_4345_5254;
/// Format version of the Tono certificate encoding.
pub const TONO_VERSION: i64 = 1;

/// Maximum permitted flat word-array length for a Tono certificate (`slean`-style bound).
pub const MAX_TONO_WORDS: usize = 4096;
/// Maximum permitted operation count (`num_nodes`) in a Tono certificate header.
pub const MAX_TONO_OPS: usize = 512;

/// Opcode: load a trusted assumption fact by index (`OP_ASSUME, assumption_idx`).
pub const OP_ASSUME: i64 = 1;
/// Opcode: nonnegative Farkas linear combination (`OP_FARKAS_COMBINE, k, (fact_idx, weight)*k`).
pub const OP_FARKAS_COMBINE: i64 = 2;
/// Opcode: strict positivity of reciprocal square (`OP_POS_INV_SQ, src_fact_idx, dst_var`).
pub const OP_POS_INV_SQ: i64 = 3;
/// Opcode: nonnegativity of `num / den^2` (`OP_NONNEG_DIV_SQ, num_fact_idx, den_fact_idx, dst_var`).
pub const OP_NONNEG_DIV_SQ: i64 = 4;
/// Opcode: assert derived fact entails the obligation goal (`OP_ASSERT_GOAL, fact_idx`).
pub const OP_ASSERT_GOAL: i64 = 5;

/// Trusted definition of nonlinear derived atoms permitted in the linear domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TonoAtomKind {
    /// Base variable atom.
    Var,
    /// Derived atom representing `1 / x_{src}^2`, requiring `x_{src} > 0`.
    InvSq(usize),
    /// Derived atom representing `x_{num} / x_{den}^2`, requiring `x_{num} >= 0` and `x_{den} > 0`.
    NonNegDivSq {
        /// Index of the nonnegative numerator variable.
        num: usize,
        /// Index of the strictly positive denominator variable.
        den: usize,
    },
}

/// Canonical linear inequality: `sum_k coeffs[k] * x_k >= rhs` (or `>` if `strict`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TonoLinearFact {
    /// Linear coefficients aligned with the obligation's atom table.
    pub coeffs: Vec<i64>,
    /// Right-hand side bound.
    pub rhs: i64,
    /// When `true`, represents strict inequality `>`; otherwise `>=`.
    pub strict: bool,
}

impl TonoLinearFact {
    /// Constructs a unit lower-bound fact `x_{var} >= rhs` (or `> rhs` when `strict`).
    #[must_use]
    pub fn var_bound(num_vars: usize, var: usize, rhs: i64, strict: bool) -> Self {
        let mut coeffs = vec![0_i64; num_vars];
        coeffs[var] = 1;
        Self {
            coeffs,
            rhs,
            strict,
        }
    }

    /// Evaluates whether `assignment` satisfies this linear inequality without overflow.
    #[must_use]
    pub fn is_satisfied_by(&self, assignment: &[i64]) -> bool {
        if self.coeffs.len() != assignment.len() {
            return false;
        }
        let mut lhs = 0_i64;
        for (&c, &x) in self.coeffs.iter().zip(assignment) {
            let Some(term) = c.checked_mul(x) else {
                return false;
            };
            let Some(sum) = lhs.checked_add(term) else {
                return false;
            };
            lhs = sum;
        }
        if self.strict {
            lhs > self.rhs
        } else {
            lhs >= self.rhs
        }
    }
}

/// Problem descriptor trusted by the decoupled `O(nodes)` certificate replayer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TonoObligationSpec {
    /// Human-readable obligation identifier.
    pub name: &'static str,
    /// Variable and derived-atom names aligned with `atom_kinds`.
    pub var_names: &'static [&'static str],
    /// Trusted atom semantics for each linear coordinate.
    pub atom_kinds: Vec<TonoAtomKind>,
    /// Assumed facts addressable via [`OP_ASSUME`].
    pub assumptions: Vec<TonoLinearFact>,
    /// Target inequality that must be entailed via [`OP_ASSERT_GOAL`].
    pub goal: TonoLinearFact,
}

/// Deterministic rejection reason returned by [`replay_tono_cert`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum TonoError {
    /// Certificate word slice exceeded [`MAX_TONO_WORDS`].
    #[error("Tono certificate length {len} exceeds MAX_TONO_WORDS ({max_words})")]
    OversizedPayload {
        /// Observed slice length in `i64` words.
        len: usize,
        /// Configured upper bound ([`MAX_TONO_WORDS`]).
        max_words: usize,
    },
    /// Header operation count exceeded [`MAX_TONO_OPS`].
    #[error("Tono certificate op count {num_nodes} exceeds MAX_TONO_OPS ({max_ops})")]
    TooManyOps {
        /// Observed `num_nodes` header word.
        num_nodes: usize,
        /// Configured upper bound ([`MAX_TONO_OPS`]).
        max_ops: usize,
    },
    /// Certificate magic or version does not match this verifier.
    #[error("bad Tono header: magic={magic:#x}, version={version}")]
    BadHeader {
        /// Observed magic word.
        magic: i64,
        /// Observed version word.
        version: i64,
    },
    /// Certificate ended before completing the expected word stream.
    #[error("truncated Tono certificate reading {label} at word {cursor}")]
    Truncated {
        /// Field being decoded.
        label: &'static str,
        /// Word offset where EOF occurred.
        cursor: usize,
    },
    /// A count or index word was negative or did not fit in `usize`.
    #[error("invalid negative or out-of-range {label}: {value}")]
    NegativeSize {
        /// Field being decoded.
        label: &'static str,
        /// Invalid word value.
        value: i64,
    },
    /// Variable count in certificate or spec did not match.
    #[error("Tono variable count mismatch: cert={cert_vars}, spec={spec_vars}")]
    VarCountMismatch {
        /// Variable count recorded in certificate header.
        cert_vars: usize,
        /// Expected variable count from obligation spec.
        spec_vars: usize,
    },
    /// [`OP_ASSUME`] referenced an out-of-range assumption index.
    #[error("node {node}: unknown assumption index {index}")]
    UnknownAssumption {
        /// Failing node index.
        node: usize,
        /// Requested assumption index.
        index: usize,
    },
    /// A proof step referenced an out-of-range derived fact index.
    #[error("node {node}: bad fact index {index}")]
    BadFactIndex {
        /// Failing node index.
        node: usize,
        /// Requested fact index.
        index: usize,
    },
    /// [`OP_FARKAS_COMBINE`] carried a negative multiplier.
    #[error("node {node}: negative Farkas weight {weight}")]
    NegativeFarkasWeight {
        /// Failing node index.
        node: usize,
        /// Negative weight word.
        weight: i64,
    },
    /// Checked `i64` arithmetic overflowed during certificate replay.
    #[error("node {node}: arithmetic overflow in {context}")]
    ArithmeticOverflow {
        /// Failing node index.
        node: usize,
        /// Overflowing operation label.
        context: &'static str,
    },
    /// Nonlinear rule targeted a variable with incompatible [`TonoAtomKind`].
    #[error("node {node}: var {target_var} is not a {expected} atom")]
    InvalidAtomKind {
        /// Failing node index.
        node: usize,
        /// Target atom coordinate.
        target_var: usize,
        /// Expected atom classification.
        expected: &'static str,
    },
    /// A nonlinear rule premise did not establish the required bound.
    #[error("node {node}: unsound premise ({detail})")]
    UnsoundPremise {
        /// Failing node index.
        node: usize,
        /// Reason the premise was rejected.
        detail: &'static str,
    },
    /// [`OP_ASSERT_GOAL`] referenced a fact that does not entail the goal.
    #[error("node {node}: derived fact does not entail goal")]
    GoalNotEntailed {
        /// Failing node index.
        node: usize,
    },
    /// Encountered an unrecognized opcode word.
    #[error("node {node}: unknown opcode {opcode}")]
    UnknownOpcode {
        /// Failing node index.
        node: usize,
        /// Opcode word.
        opcode: i64,
    },
    /// Extra unconsumed words remained after decoding `num_nodes` nodes.
    #[error("trailing Tono certificate words: consumed {cursor} of {total}")]
    TrailingWords {
        /// Number of words consumed.
        cursor: usize,
        /// Total slice length.
        total: usize,
    },
    /// Certificate finished without executing [`OP_ASSERT_GOAL`].
    #[error("Tono certificate never asserted goal")]
    GoalNeverAsserted,
}

/// Returns the trusted obligation spec for block-diagonal Gaussian posterior precision:
/// `tau > 0, sigma > 0, n_g >= 0 |- 1/tau^2 + n_g/sigma^2 > 0`.
#[must_use]
pub fn block_diag_precision_obligation() -> TonoObligationSpec {
    const VAR_NAMES: &[&str] = &["tau", "sigma", "n_g", "inv_tau_sq", "n_g_div_sigma_sq"];
    TonoObligationSpec {
        name: "logquad.block_diag.precision_pos",
        var_names: VAR_NAMES,
        atom_kinds: vec![
            TonoAtomKind::Var,
            TonoAtomKind::Var,
            TonoAtomKind::Var,
            TonoAtomKind::InvSq(0),
            TonoAtomKind::NonNegDivSq { num: 2, den: 1 },
        ],
        assumptions: vec![
            TonoLinearFact::var_bound(5, 0, 0, true),  // tau > 0
            TonoLinearFact::var_bound(5, 1, 0, true),  // sigma > 0
            TonoLinearFact::var_bound(5, 2, 0, false), // n_g >= 0
        ],
        goal: TonoLinearFact {
            coeffs: vec![0, 0, 0, 1, 1],
            rhs: 0,
            strict: true,
        },
    }
}

/// Emits the canonical 25-word Tono certificate proving
/// `tau > 0, sigma > 0, n_g >= 0 |- 1/tau^2 + n_g/sigma^2 > 0`.
#[must_use]
pub fn emit_block_diag_precision_cert() -> Vec<i64> {
    vec![
        TONO_MAGIC,
        TONO_VERSION,
        5, // num_vars
        7, // num_nodes
        OP_ASSUME,
        0, // fact 0: tau > 0
        OP_ASSUME,
        1, // fact 1: sigma > 0
        OP_ASSUME,
        2, // fact 2: n_g >= 0
        OP_POS_INV_SQ,
        0,
        3, // fact 3: 1/tau^2 > 0
        OP_NONNEG_DIV_SQ,
        2,
        1,
        4, // fact 4: n_g/sigma^2 >= 0
        OP_FARKAS_COMBINE,
        2,
        3,
        1,
        4,
        1, // fact 5: 1 * fact_3 + 1 * fact_4 > 0
        OP_ASSERT_GOAL,
        5, // assert fact 5 entails 1/tau^2 + n_g/sigma^2 > 0
    ]
}

/// Returns the trusted obligation spec for Pass 4 certified dense RBF GP positivity
/// (`NumenomicsPPL.DenseGp.prior_posDef`, `noise_spd`, `length_pos`):
/// `jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`.
#[must_use]
pub fn dense_gp_positivity_obligation() -> TonoObligationSpec {
    const VAR_NAMES: &[&str] = &["jitter", "ell", "sigma", "inv_ell_sq", "inv_sigma_sq"];
    TonoObligationSpec {
        name: "pass4.dense_gp.positivity",
        var_names: VAR_NAMES,
        atom_kinds: vec![
            TonoAtomKind::Var,
            TonoAtomKind::Var,
            TonoAtomKind::Var,
            TonoAtomKind::InvSq(1),
            TonoAtomKind::InvSq(2),
        ],
        assumptions: vec![
            TonoLinearFact::var_bound(5, 0, 0, true), // jitter > 0
            TonoLinearFact::var_bound(5, 1, 0, true), // ell > 0
            TonoLinearFact::var_bound(5, 2, 0, true), // sigma > 0
        ],
        goal: TonoLinearFact {
            coeffs: vec![1, 0, 0, 1, 1],
            rhs: 0,
            strict: true,
        },
    }
}

/// Emits the canonical 26-word Tono certificate proving
/// `jitter > 0, ell > 0, sigma > 0 |- jitter + 1/ell^2 + 1/sigma^2 > 0`.
#[must_use]
pub fn emit_dense_gp_positivity_cert() -> Vec<i64> {
    vec![
        TONO_MAGIC,
        TONO_VERSION,
        5, // num_vars
        7, // num_nodes
        OP_ASSUME,
        0, // fact 0: jitter > 0
        OP_ASSUME,
        1, // fact 1: ell > 0
        OP_ASSUME,
        2, // fact 2: sigma > 0
        OP_POS_INV_SQ,
        1,
        3, // fact 3: 1/ell^2 > 0
        OP_POS_INV_SQ,
        2,
        4, // fact 4: 1/sigma^2 > 0
        OP_FARKAS_COMBINE,
        3,
        0,
        1,
        3,
        1,
        4,
        1, // fact 5: 1*jitter + 1*(1/ell^2) + 1*(1/sigma^2) > 0
        OP_ASSERT_GOAL,
        5, // assert fact 5 entails goal
    ]
}

/// Replays a flat Tono word-array certificate against `spec` in `O(nodes)` time with zero search.
///
/// # Errors
/// Returns a deterministic [`TonoError`] on any oversized payload, excessive op count,
/// header mismatch, truncation, trailing words, negative Farkas weight, overflow,
/// unsound premise, or failed goal entailment.
pub fn replay_tono_cert(cert: &[i64], spec: &TonoObligationSpec) -> Result<(), TonoError> {
    if cert.len() > MAX_TONO_WORDS {
        return Err(TonoError::OversizedPayload {
            len: cert.len(),
            max_words: MAX_TONO_WORDS,
        });
    }
    let mut cursor = 0_usize;
    let magic = read_word(cert, &mut cursor, "magic")?;
    let version = read_word(cert, &mut cursor, "version")?;
    if magic != TONO_MAGIC || version != TONO_VERSION {
        return Err(TonoError::BadHeader { magic, version });
    }
    let num_vars = read_usize(cert, &mut cursor, "num_vars")?;
    let num_nodes = read_usize(cert, &mut cursor, "num_nodes")?;
    if num_nodes > MAX_TONO_OPS {
        return Err(TonoError::TooManyOps {
            num_nodes,
            max_ops: MAX_TONO_OPS,
        });
    }
    if num_vars != spec.atom_kinds.len() || spec.goal.coeffs.len() != num_vars {
        return Err(TonoError::VarCountMismatch {
            cert_vars: num_vars,
            spec_vars: spec.atom_kinds.len(),
        });
    }

    let mut facts: Vec<TonoLinearFact> = Vec::with_capacity(num_nodes);
    let mut asserted = false;

    for node in 0..num_nodes {
        let opcode = read_word(cert, &mut cursor, "opcode")?;
        match opcode {
            OP_ASSUME => {
                let index = read_usize(cert, &mut cursor, "assumption index")?;
                let fact = spec
                    .assumptions
                    .get(index)
                    .ok_or(TonoError::UnknownAssumption { node, index })?;
                if fact.coeffs.len() != num_vars {
                    return Err(TonoError::VarCountMismatch {
                        cert_vars: num_vars,
                        spec_vars: fact.coeffs.len(),
                    });
                }
                facts.push(fact.clone());
            }
            OP_FARKAS_COMBINE => {
                let combined = replay_farkas_combine(cert, &mut cursor, node, num_vars, &facts)?;
                facts.push(combined);
            }
            OP_POS_INV_SQ => {
                let derived = replay_pos_inv_sq(cert, &mut cursor, node, spec, &facts)?;
                facts.push(derived);
            }
            OP_NONNEG_DIV_SQ => {
                let derived = replay_nonneg_div_sq(cert, &mut cursor, node, spec, &facts)?;
                facts.push(derived);
            }
            OP_ASSERT_GOAL => {
                let index = read_usize(cert, &mut cursor, "goal fact index")?;
                let fact = facts
                    .get(index)
                    .ok_or(TonoError::BadFactIndex { node, index })?;
                if !entails(fact, &spec.goal) {
                    return Err(TonoError::GoalNotEntailed { node });
                }
                asserted = true;
            }
            _ => return Err(TonoError::UnknownOpcode { node, opcode }),
        }
    }

    if cursor != cert.len() {
        return Err(TonoError::TrailingWords {
            cursor,
            total: cert.len(),
        });
    }
    if asserted {
        Ok(())
    } else {
        Err(TonoError::GoalNeverAsserted)
    }
}

fn replay_farkas_combine(
    cert: &[i64],
    cursor: &mut usize,
    node: usize,
    num_vars: usize,
    facts: &[TonoLinearFact],
) -> Result<TonoLinearFact, TonoError> {
    let arity = read_usize(cert, cursor, "farkas arity")?;
    let mut coeffs = vec![0_i64; num_vars];
    let mut rhs = 0_i64;
    let mut strict = false;
    for _ in 0..arity {
        let index = read_usize(cert, cursor, "fact index")?;
        let weight = read_word(cert, cursor, "Farkas weight")?;
        if weight < 0 {
            return Err(TonoError::NegativeFarkasWeight { node, weight });
        }
        let fact = facts
            .get(index)
            .ok_or(TonoError::BadFactIndex { node, index })?;
        for (acc, &c) in coeffs.iter_mut().zip(&fact.coeffs) {
            let term = c.checked_mul(weight).ok_or(TonoError::ArithmeticOverflow {
                node,
                context: "checked_mul in coeffs",
            })?;
            *acc = acc.checked_add(term).ok_or(TonoError::ArithmeticOverflow {
                node,
                context: "checked_add in coeffs",
            })?;
        }
        let rhs_term = fact
            .rhs
            .checked_mul(weight)
            .ok_or(TonoError::ArithmeticOverflow {
                node,
                context: "checked_mul in rhs",
            })?;
        rhs = rhs
            .checked_add(rhs_term)
            .ok_or(TonoError::ArithmeticOverflow {
                node,
                context: "checked_add in rhs",
            })?;
        strict |= weight > 0 && fact.strict;
    }
    Ok(TonoLinearFact {
        coeffs,
        rhs,
        strict,
    })
}

fn replay_pos_inv_sq(
    cert: &[i64],
    cursor: &mut usize,
    node: usize,
    spec: &TonoObligationSpec,
    facts: &[TonoLinearFact],
) -> Result<TonoLinearFact, TonoError> {
    let src_idx = read_usize(cert, cursor, "inv_sq premise")?;
    let dst_var = read_usize(cert, cursor, "inv_sq target")?;
    let Some(TonoAtomKind::InvSq(src_var)) = spec.atom_kinds.get(dst_var).copied() else {
        return Err(TonoError::InvalidAtomKind {
            node,
            target_var: dst_var,
            expected: "InvSq",
        });
    };
    let src = facts.get(src_idx).ok_or(TonoError::BadFactIndex {
        node,
        index: src_idx,
    })?;
    if !is_unit_var_bound(src, src_var, true) {
        return Err(TonoError::UnsoundPremise {
            node,
            detail: "InvSq requires strict source bound > 0",
        });
    }
    Ok(TonoLinearFact::var_bound(
        spec.atom_kinds.len(),
        dst_var,
        0,
        true,
    ))
}

fn replay_nonneg_div_sq(
    cert: &[i64],
    cursor: &mut usize,
    node: usize,
    spec: &TonoObligationSpec,
    facts: &[TonoLinearFact],
) -> Result<TonoLinearFact, TonoError> {
    let num_idx = read_usize(cert, cursor, "num premise")?;
    let den_idx = read_usize(cert, cursor, "den premise")?;
    let dst_var = read_usize(cert, cursor, "div_sq target")?;
    let Some(TonoAtomKind::NonNegDivSq { num, den }) = spec.atom_kinds.get(dst_var).copied() else {
        return Err(TonoError::InvalidAtomKind {
            node,
            target_var: dst_var,
            expected: "NonNegDivSq",
        });
    };
    let num_fact = facts.get(num_idx).ok_or(TonoError::BadFactIndex {
        node,
        index: num_idx,
    })?;
    let den_fact = facts.get(den_idx).ok_or(TonoError::BadFactIndex {
        node,
        index: den_idx,
    })?;
    if !is_unit_var_bound(num_fact, num, false) || !is_unit_var_bound(den_fact, den, true) {
        return Err(TonoError::UnsoundPremise {
            node,
            detail: "NonNegDivSq requires num >= 0 and den > 0",
        });
    }
    Ok(TonoLinearFact::var_bound(
        spec.atom_kinds.len(),
        dst_var,
        0,
        false,
    ))
}

fn entails(derived: &TonoLinearFact, goal: &TonoLinearFact) -> bool {
    derived.coeffs == goal.coeffs
        && (derived.rhs > goal.rhs || (derived.rhs == goal.rhs && (derived.strict || !goal.strict)))
}

fn is_unit_var_bound(fact: &TonoLinearFact, var: usize, require_strict: bool) -> bool {
    let coeffs_ok = fact
        .coeffs
        .iter()
        .enumerate()
        .all(|(i, &c)| if i == var { c == 1 } else { c == 0 });
    coeffs_ok && (fact.rhs > 0 || (fact.rhs == 0 && (!require_strict || fact.strict)))
}

fn read_word(cert: &[i64], cursor: &mut usize, label: &'static str) -> Result<i64, TonoError> {
    let word = cert.get(*cursor).copied().ok_or(TonoError::Truncated {
        label,
        cursor: *cursor,
    })?;
    *cursor += 1;
    Ok(word)
}

fn read_usize(cert: &[i64], cursor: &mut usize, label: &'static str) -> Result<usize, TonoError> {
    let value = read_word(cert, cursor, label)?;
    usize::try_from(value).map_err(|_| TonoError::NegativeSize { label, value })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FARKAS_W0_WORD: usize = 20;
    const FARKAS_IDX1_WORD: usize = 21;
    const FARKAS_W1_WORD: usize = 22;

    #[test]
    fn block_diag_precision_cert_is_25_words_and_replays() {
        let cert = emit_block_diag_precision_cert();
        let spec = block_diag_precision_obligation();
        assert_eq!(cert.len(), 25);
        assert_eq!(replay_tono_cert(&cert, &spec), Ok(()));
        assert!(spec.goal.is_satisfied_by(&[1, 1, 0, 1, 0]));
        assert!(!spec.goal.is_satisfied_by(&[1, 1, 0, 0, 0]));
    }

    #[test]
    fn rejects_tampered_zero_farkas_weight() {
        let mut cert = emit_block_diag_precision_cert();
        cert[FARKAS_W0_WORD] = 0;
        let spec = block_diag_precision_obligation();
        assert!(matches!(
            replay_tono_cert(&cert, &spec),
            Err(TonoError::GoalNotEntailed { node: 6 })
        ));
    }

    #[test]
    fn rejects_tampered_negative_farkas_weight() {
        let mut cert = emit_block_diag_precision_cert();
        cert[FARKAS_W0_WORD] = -1;
        let spec = block_diag_precision_obligation();
        assert_eq!(
            replay_tono_cert(&cert, &spec),
            Err(TonoError::NegativeFarkasWeight {
                node: 5,
                weight: -1,
            })
        );
    }

    #[test]
    fn rejects_farkas_i64_max_plus_one_overflow() {
        let mut cert = emit_block_diag_precision_cert();
        cert[FARKAS_W0_WORD] = i64::MAX;
        cert[FARKAS_IDX1_WORD] = 3;
        cert[FARKAS_W1_WORD] = 1;
        let spec = block_diag_precision_obligation();
        assert!(matches!(
            replay_tono_cert(&cert, &spec),
            Err(TonoError::ArithmeticOverflow { node: 5, .. })
        ));
    }

    #[test]
    fn rejects_bad_header_truncation_and_trailing_word() {
        let spec = block_diag_precision_obligation();
        let mut bad_magic = emit_block_diag_precision_cert();
        bad_magic[0] = 0;
        assert!(matches!(
            replay_tono_cert(&bad_magic, &spec),
            Err(TonoError::BadHeader { .. })
        ));

        let truncated = &emit_block_diag_precision_cert()[..10];
        assert!(matches!(
            replay_tono_cert(truncated, &spec),
            Err(TonoError::Truncated { .. })
        ));

        let mut trailing = emit_block_diag_precision_cert();
        trailing.push(0);
        assert_eq!(
            replay_tono_cert(&trailing, &spec),
            Err(TonoError::TrailingWords {
                cursor: 25,
                total: 26,
            })
        );
    }

    #[test]
    fn rejects_oversized_payload_and_too_many_ops() {
        let spec = block_diag_precision_obligation();
        let oversized = vec![0_i64; MAX_TONO_WORDS + 1];
        assert_eq!(
            replay_tono_cert(&oversized, &spec),
            Err(TonoError::OversizedPayload {
                len: MAX_TONO_WORDS + 1,
                max_words: MAX_TONO_WORDS,
            })
        );

        let too_many_ops = [
            TONO_MAGIC,
            TONO_VERSION,
            5,
            i64::try_from(MAX_TONO_OPS + 1).expect("MAX_TONO_OPS fits in i64"),
        ];
        assert_eq!(
            replay_tono_cert(&too_many_ops, &spec),
            Err(TonoError::TooManyOps {
                num_nodes: MAX_TONO_OPS + 1,
                max_ops: MAX_TONO_OPS,
            })
        );
    }

    #[test]
    fn replays_canonical_dense_gp_positivity_cert_and_rejects_tampering() {
        let spec = dense_gp_positivity_obligation();
        let cert = emit_dense_gp_positivity_cert();
        assert_eq!(cert.len(), 26);
        assert_eq!(replay_tono_cert(&cert, &spec), Ok(()));

        // Zeroing the jitter Farkas weight breaks exact goal entailment.
        let mut tampered = cert.clone();
        tampered[19] = 0;
        assert!(matches!(
            replay_tono_cert(&tampered, &spec),
            Err(TonoError::GoalNotEntailed { node: 6 })
        ));

        // Negative Farkas weight is rejected immediately.
        let mut neg = cert;
        neg[21] = -1;
        assert!(matches!(
            replay_tono_cert(&neg, &spec),
            Err(TonoError::NegativeFarkasWeight {
                node: 5,
                weight: -1,
            })
        ));
    }
}
