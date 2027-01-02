//! Dimension table: maps Stan size expressions to named `.num` dimensions.
//!
//! Two sizes are the same dimension exactly when their linear forms over the
//! integer data (and constant-indexed 1D integer data arrays such as
//! `knots_1[1]` or `Jmo[1]`) agree, so `N_obs + N_mis`, `N_mis + N_obs`,
//! repeated `knots_1[1]`, and a `transformed data` alias of any of them share
//! one `.num` dimension.

use crate::ast::{StanBinOp, StanExpr, StanIndex, StanNum, StanUnOp};
use crate::refusal::{Refusal, refuse};
use std::collections::{BTreeMap, BTreeSet};

/// Atomic integer data quantity appearing in a [`LinearForm`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum DimAtom {
    /// Scalar integer data variable `N`.
    Var(String),
    /// Constant 1-based element `array[index]` of a 1D integer data array (`index >= 1`).
    Indexed { array: String, index: usize },
}

impl DimAtom {
    fn identifier(&self) -> String {
        match self {
            Self::Var(name) => name.clone(),
            Self::Indexed { array, index } => format!("{array}_{index}"),
        }
    }

    fn describe(&self, zero_based: bool) -> String {
        match self {
            Self::Var(name) => name.clone(),
            Self::Indexed { array, index } => {
                let shown = if zero_based { index - 1 } else { *index };
                format!("{array}[{shown}]")
            }
        }
    }
}

/// `constant + Σ coefficient · atom` over integer data variables and
/// constant-indexed 1D integer data array elements.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LinearForm {
    constant: i64,
    terms: BTreeMap<DimAtom, i64>,
}

impl LinearForm {
    pub(crate) fn constant(value: i64) -> Self {
        Self {
            constant: value,
            terms: BTreeMap::new(),
        }
    }

    pub(crate) fn variable(name: &str) -> Self {
        Self {
            constant: 0,
            terms: BTreeMap::from([(DimAtom::Var(name.to_owned()), 1)]),
        }
    }

    pub(crate) fn indexed(array: &str, index: usize) -> Self {
        Self {
            constant: 0,
            terms: BTreeMap::from([(
                DimAtom::Indexed {
                    array: array.to_owned(),
                    index,
                },
                1,
            )]),
        }
    }

    pub(crate) fn add_scaled(mut self, other: &Self, scale: i64) -> Option<Self> {
        self.constant = self
            .constant
            .checked_add(other.constant.checked_mul(scale)?)?;
        for (atom, coef) in &other.terms {
            let entry = self.terms.entry(atom.clone()).or_insert(0);
            *entry = entry.checked_add(coef.checked_mul(scale)?)?;
        }
        self.terms.retain(|_, coef| *coef != 0);
        Some(self)
    }

    pub(crate) fn as_constant(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    pub(crate) const fn constant_term(&self) -> i64 {
        self.constant
    }

    pub(crate) fn terms(&self) -> impl Iterator<Item = (&DimAtom, i64)> {
        self.terms.iter().map(|(a, &c)| (a, c))
    }

    pub(crate) fn has_indexed(&self) -> bool {
        self.terms
            .keys()
            .any(|atom| matches!(atom, DimAtom::Indexed { .. }))
    }

    pub(crate) fn mentions(&self, name: &str) -> bool {
        self.terms.contains_key(&DimAtom::Var(name.to_owned()))
    }

    pub(crate) fn substitute(&self, var: &str, replacement: &Self) -> Option<Self> {
        let key = DimAtom::Var(var.to_owned());
        let Some(&coef) = self.terms.get(&key) else {
            return Some(self.clone());
        };
        let mut out = self.clone();
        out.terms.remove(&key);
        out.add_scaled(replacement, coef)
    }

    pub(crate) fn as_variable(&self) -> Option<&str> {
        match (self.constant, self.terms.iter().next(), self.terms.len()) {
            (0, Some((DimAtom::Var(name), 1)), 1) => Some(name),
            _ => None,
        }
    }

    pub(crate) fn mentions_any(&self, pred: impl Fn(&str) -> bool) -> bool {
        self.terms
            .keys()
            .any(|atom| matches!(atom, DimAtom::Var(name) if pred(name)))
    }

    /// When this linear form is `constant + coef * Var(name)` with a single scalar-variable term
    /// (and no indexed-array atoms), returns `(name, coef, constant)`.
    pub(crate) fn single_var_solution(&self) -> Option<(&str, i64, i64)> {
        if self.terms.len() != 1 {
            return None;
        }
        match self.terms.iter().next()? {
            (DimAtom::Var(name), &coef) if coef != 0 => Some((name.as_str(), coef, self.constant)),
            _ => None,
        }
    }

    fn as_indexed(&self) -> Option<(&str, usize)> {
        match (self.constant, self.terms.iter().next(), self.terms.len()) {
            (0, Some((DimAtom::Indexed { array, index }, 1)), 1) => Some((array, *index)),
            _ => None,
        }
    }

    /// `N_obs_plus_N_mis`, `K_minus_1`, `knots_1_1_minus_1`-style identifier text.
    fn identifier(&self) -> String {
        let mut out = String::new();
        let mut push = |negative: bool, atom: &str| {
            match (out.is_empty(), negative) {
                (true, false) => {}
                (true, true) => out.push_str("minus_"),
                (false, false) => out.push_str("_plus_"),
                (false, true) => out.push_str("_minus_"),
            }
            out.push_str(atom);
        };
        // Positive terms first, so `1 - K + N` reads `N_minus_K_plus_1`.
        for sign in [1, -1] {
            for (atom, coef) in self.terms.iter().filter(|(_, c)| c.signum() == sign) {
                let name = atom.identifier();
                match coef.unsigned_abs() {
                    1 => push(sign < 0, &name),
                    n => push(sign < 0, &format!("{name}_times_{n}")),
                }
            }
        }
        if self.constant != 0 {
            push(self.constant < 0, &self.constant.unsigned_abs().to_string());
        }
        out
    }

    fn describe_with(&self, zero_based: bool) -> String {
        let mut out = String::new();
        let mut push = |negative: bool, atom: &str| {
            match (out.is_empty(), negative) {
                (true, false) => {}
                (true, true) => out.push('-'),
                (false, false) => out.push_str(" + "),
                (false, true) => out.push_str(" - "),
            }
            out.push_str(atom);
        };
        for sign in [1, -1] {
            for (atom, coef) in self.terms.iter().filter(|(_, c)| c.signum() == sign) {
                let label = atom.describe(zero_based);
                match coef.unsigned_abs() {
                    1 => push(sign < 0, &label),
                    n => push(sign < 0, &format!("{label} * {n}")),
                }
            }
        }
        if self.constant != 0 {
            push(self.constant < 0, &self.constant.unsigned_abs().to_string());
        }
        if out.is_empty() { "0".to_owned() } else { out }
    }

    /// Stan-like text for diagnostics (`N_obs + N_mis`, `knots_1[1] - 1`).
    pub(crate) fn describe(&self) -> String {
        self.describe_with(false)
    }

    /// `.num`-like 0-based text for diagnostics (`knots_1[0] - 1`).
    fn describe_zero_based(&self) -> String {
        self.describe_with(true)
    }
}

fn literal_index(expr: &StanExpr) -> Option<i64> {
    match expr {
        StanExpr::Num(StanNum::Int(n)) => Some(*n),
        StanExpr::Paren(inner) => literal_index(inner),
        StanExpr::Unary {
            op: StanUnOp::Neg,
            expr: inner,
        } => literal_index(inner)?.checked_neg(),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DimOrigin {
    /// A Stan integer data variable (canonical dynamic dimension).
    Data,
    /// A Stan integer data variable unified equal to another canonical data dimension.
    UnifiedData { target: String },
    /// A Stan integer data variable statically specialized to a positive literal `n`
    /// (canonical `.num` dimension for static size `n`).
    SpecializedStatic(usize),
    /// A Stan integer data variable statically specialized to `n` when another data dim
    /// is already canonical for `n` (still emitted as `name = n` in the header so data
    /// binding validates it).
    StaticAlias(usize),
    /// A literal size.
    Static(usize),
    /// A constant-indexed 1D integer data array element (`arr[index]`, 1-based).
    IndexedData { array: String, index: usize },
    /// A computed affine size that the caller must bind consistently.
    Derived,
    /// A computed `max(lhs, rhs)` or `min(lhs, rhs)` over affine integer data sizes.
    DerivedExtrema {
        is_max: bool,
        lhs: LinearForm,
        rhs: LinearForm,
    },
}

#[derive(Debug, Clone)]
struct DimEntry {
    name: String,
    form: Option<LinearForm>,
    origin: DimOrigin,
}

impl DimEntry {
    const fn is_data_origin(&self) -> bool {
        matches!(
            self.origin,
            DimOrigin::Data
                | DimOrigin::UnifiedData { .. }
                | DimOrigin::SpecializedStatic(_)
                | DimOrigin::StaticAlias(_)
        )
    }

    const fn is_canonical(&self) -> bool {
        !matches!(
            self.origin,
            DimOrigin::UnifiedData { .. } | DimOrigin::StaticAlias(_)
        )
    }
}

/// Every dimension the program can mention, in `.num` header order.
#[derive(Debug, Default)]
pub(crate) struct DimTable {
    entries: Vec<DimEntry>,
    /// Integer data and `transformed data` integers with a linear form.
    forms: BTreeMap<String, LinearForm>,
    /// `transformed data` integer aliases defined as `max(a, b)` or `min(a, b)` over linear forms.
    extrema_aliases: BTreeMap<String, (bool, LinearForm, LinearForm)>,
    /// Declared 1D integer `data` arrays (`name -> optional static length`).
    int_data_arrays: BTreeMap<String, Option<i64>>,
    /// Declared scalar integer `data` variables with compile-time constant `<lower, upper>` bounds.
    data_int_bounds: BTreeMap<String, (Option<i64>, Option<i64>)>,
    /// Declaration order of scalar integer `data` variables (determines canonical representative).
    data_decl_order: BTreeMap<String, usize>,
    /// Normalized substitutions for unified/specialized `data` integer dimensions (`D -> Var(canon)` or `Const(K)`).
    substitutions: BTreeMap<String, LinearForm>,
    /// Source line where each `data` dimension was first unified or specialized.
    unify_lines: BTreeMap<String, usize>,
    /// Shifted `transformed data` container-build affine constraints (`D_target == LinearForm`),
    /// checked for global algebraic consistency with `substitutions`.
    affine_constraints: BTreeMap<String, (LinearForm, usize)>,
    /// Preferred names for computed sizes (`transformed data` aliases).
    aliases: Vec<(LinearForm, String)>,
    /// Identifiers a synthetic dimension must not reuse.
    taken: BTreeSet<String>,
}

impl DimTable {
    pub(crate) fn new(taken: BTreeSet<String>) -> Self {
        Self {
            taken,
            ..Self::default()
        }
    }

    /// Makes integer data `name` usable in size expressions, recording any compile-time
    /// constant `<lower=..., upper=...>` bounds declared on it in `data {}`.
    pub(crate) fn add_int_data_with_bounds(
        &mut self,
        name: &str,
        lower: Option<i64>,
        upper: Option<i64>,
    ) {
        self.forms
            .insert(name.to_owned(), LinearForm::variable(name));
        let order = self.data_decl_order.len();
        self.data_decl_order.entry(name.to_owned()).or_insert(order);
        self.data_int_bounds.insert(name.to_owned(), (lower, upper));
    }

    /// Makes a 1D integer `data` array usable as a constant-indexed size (`name[c]`).
    pub(crate) fn add_int_data_array(&mut self, name: &str, static_len: Option<i64>) {
        self.int_data_arrays.insert(name.to_owned(), static_len);
    }

    /// Declares integer data `name` as a dimension of its own, with optional constant bounds.
    pub(crate) fn add_data_dim_with_bounds(
        &mut self,
        name: &str,
        lower: Option<i64>,
        upper: Option<i64>,
    ) {
        self.add_int_data_with_bounds(name, lower, upper);
        if !self.entries.iter().any(|e| e.name == name) {
            self.entries.push(DimEntry {
                name: name.to_owned(),
                form: Some(LinearForm::variable(name)),
                origin: DimOrigin::Data,
            });
        }
    }

    /// Records `int name = init;` when `init` is a linear or `max(a, b)`/`min(a, b)` size expression.
    pub(crate) fn add_alias(&mut self, name: &str, init: &StanExpr) -> bool {
        if let Ok(form) = self.try_linear_form(init) {
            self.aliases.push((form.clone(), name.to_owned()));
            self.forms.insert(name.to_owned(), form);
            return true;
        }
        if let Some((is_max, lhs, rhs)) = self.try_extrema_forms(init) {
            if let (Some(a), Some(b)) = (lhs.as_constant(), rhs.as_constant()) {
                let form = LinearForm::constant(if is_max { a.max(b) } else { a.min(b) });
                self.aliases.push((form.clone(), name.to_owned()));
                self.forms.insert(name.to_owned(), form);
                return true;
            }
            self.extrema_aliases
                .insert(name.to_owned(), (is_max, lhs, rhs));
            return true;
        }
        false
    }

    /// Whether `name` is a `transformed data` integer that stands for a size.
    pub(crate) fn is_alias(&self, name: &str) -> bool {
        self.aliases.iter().any(|(_, alias)| alias == name)
            || self.extrema_aliases.contains_key(name)
    }

    /// Whether `name` was declared as a scalar integer in `data {}`.
    pub(crate) fn is_data_int(&self, name: &str) -> bool {
        self.data_int_bounds.contains_key(name)
    }

    /// Applies all recorded unification/specialization substitutions to `form`.
    pub(crate) fn normalize(&self, form: &LinearForm) -> Option<LinearForm> {
        let mut out = form.clone();
        for _ in 0..=self.substitutions.len() {
            let mut changed = false;
            for (var, replacement) in &self.substitutions {
                if out.mentions(var) {
                    out = out.substitute(var, replacement)?;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Some(out)
    }

    /// Linear form of a Stan size expression without applying unification substitutions.
    pub(crate) fn raw_form_of(&self, expr: &StanExpr) -> Option<LinearForm> {
        self.try_linear_form(expr).ok()
    }

    /// Linear form of a Stan size expression, normalized through any unified dimensions.
    pub(crate) fn form_of(&self, expr: &StanExpr) -> Option<LinearForm> {
        let raw = self.try_linear_form(expr).ok()?;
        self.normalize(&raw)
    }

    /// Linear form of a previously registered dimension name.
    pub(crate) fn dim_form(&self, name: &str) -> Option<LinearForm> {
        self.entry(name).and_then(|e| e.form.clone())
    }

    /// If `name` is a derived `max(a, b)` / `min(a, b)` dimension, returns `(is_max, lhs, rhs)`.
    pub(crate) fn extrema_forms(&self, name: &str) -> Option<(bool, LinearForm, LinearForm)> {
        match &self.entry(name)?.origin {
            DimOrigin::DerivedExtrema { is_max, lhs, rhs } => {
                Some((*is_max, lhs.clone(), rhs.clone()))
            }
            _ => None,
        }
    }

    /// Collects every scalar `data` integer currently in `root`'s equivalence class (including `root`).
    fn equivalence_class(&self, root: &str) -> Vec<String> {
        let mut members = vec![root.to_owned()];
        for (var, rhs) in &self.substitutions {
            if rhs.as_variable() == Some(root) {
                members.push(var.clone());
            }
        }
        members
    }

    /// Validates that static size `k` satisfies the declared `<lower, upper>` bounds of every
    /// data integer in `members`.
    fn check_static_bounds(&self, members: &[String], k: i64) -> Result<(), Refusal> {
        if k <= 0 {
            let label = members.first().map_or("dimension", String::as_str);
            return refuse(
                format!("impossible static specialization for dimension {label}"),
                format!(
                    "`.num` dimensions must be positive, so `{label}` cannot be specialized to `{k}`"
                ),
            );
        }
        for name in members {
            let Some(&(lower, upper)) = self.data_int_bounds.get(name) else {
                continue;
            };
            if let Some(lo) = lower
                && k < lo
            {
                return refuse(
                    format!("conflicting static specialization for dimension {name}"),
                    format!(
                        "specialized size `{k}` violates declared lower bound `<lower={lo}>` on `{name}`"
                    ),
                );
            }
            if let Some(hi) = upper
                && k > hi
            {
                return refuse(
                    format!("conflicting static specialization for dimension {name}"),
                    format!(
                        "specialized size `{k}` violates declared upper bound `<upper={hi}>` on `{name}`"
                    ),
                );
            }
        }
        Ok(())
    }

    /// Checks that combining two equivalence classes does not yield an empty constant bound interval.
    fn check_class_bounds_compatible(
        &self,
        class_a: &[String],
        class_b: &[String],
    ) -> Result<(), Refusal> {
        let mut max_lo: Option<(i64, &str)> = None;
        let mut min_hi: Option<(i64, &str)> = None;
        for name in class_a.iter().chain(class_b) {
            let Some(&(lo, hi)) = self.data_int_bounds.get(name) else {
                continue;
            };
            if let Some(l) = lo
                && max_lo.is_none_or(|(prev, _)| l > prev)
            {
                max_lo = Some((l, name.as_str()));
            }
            if let Some(h) = hi
                && min_hi.is_none_or(|(prev, _)| h < prev)
            {
                min_hi = Some((h, name.as_str()));
            }
        }
        if let (Some((lo, lo_name)), Some((hi, hi_name))) = (max_lo, min_hi)
            && lo > hi
        {
            return refuse(
                format!("conflicting data dimension constraint on {lo_name} and {hi_name}"),
                format!(
                    "`{lo_name}` has `<lower={lo}>` which conflicts with `{hi_name}`'s `<upper={hi}>`"
                ),
            );
        }
        Ok(())
    }

    /// Solves a single-variable linear difference `coef * Var(v) + constant == 0` when `v` is a
    /// declared scalar `data` integer, rejecting non-integer solutions and arithmetic overflow.
    fn solve_single_var_linear(
        &self,
        diff: &LinearForm,
        lhs_desc: &str,
        rhs_desc: &str,
    ) -> Result<Option<(String, i64)>, Refusal> {
        let Some((var, coef, constant)) = diff.single_var_solution() else {
            return Ok(None);
        };
        if !self.is_data_int(var) {
            return Ok(None);
        }
        if constant % coef != 0 {
            return refuse(
                format!("conflicting static specialization for dimension {var}"),
                format!("`{lhs_desc}` == `{rhs_desc}` has no integer solution for `{var}`"),
            );
        }
        let Some(k) = constant.checked_div(coef).and_then(i64::checked_neg) else {
            return refuse(
                format!("conflicting data dimension constraint on {var}"),
                "inferred dimension constraints overflowed",
            );
        };
        Ok(Some((var.to_owned(), k)))
    }

    /// Verifies that all recorded `affine_constraints` remain globally consistent under the
    /// current `substitutions`, propagating any forced single-variable static specializations
    /// (e.g. `Kc == K - 1` combined with `Kc == 2` => `K == 3`) to a fixed point.
    #[allow(clippy::too_many_lines)]
    fn verify_and_propagate_affine_constraints(&mut self, line: usize) -> Result<(), Refusal> {
        let max_rounds = self.affine_constraints.len().saturating_add(2);
        for _ in 0..max_rounds {
            let mut norm_eqs: BTreeMap<String, LinearForm> = BTreeMap::new();
            let mut pending_spec: Option<(String, i64, usize)> = None;
            let snapshot: Vec<(String, LinearForm, usize)> = self
                .affine_constraints
                .iter()
                .map(|(k, (f, l))| (k.clone(), f.clone(), *l))
                .collect();

            for (lhs_var, rhs_form, c_line) in &snapshot {
                let Some(norm_lhs) = self.normalize(&LinearForm::variable(lhs_var)) else {
                    return refuse(
                        format!("conflicting data dimension constraint on {lhs_var}"),
                        "inferred dimension constraints overflowed",
                    );
                };
                let Some(norm_rhs) = self.normalize(rhs_form) else {
                    return refuse(
                        format!("conflicting data dimension constraint on {lhs_var}"),
                        "inferred dimension constraints overflowed",
                    );
                };
                let Some(diff) = norm_lhs.clone().add_scaled(&norm_rhs, -1) else {
                    return refuse(
                        format!("conflicting data dimension constraint on {lhs_var}"),
                        "inferred dimension constraints overflowed",
                    );
                };
                if let Some(c) = diff.as_constant() {
                    if c != 0 {
                        return refuse(
                            format!("conflicting data dimension constraint on {lhs_var}"),
                            format!(
                                "`{lhs_var}` cannot satisfy both `{}` and `{}`",
                                norm_lhs.describe(),
                                norm_rhs.describe(),
                            ),
                        );
                    }
                    continue;
                }
                if let Some((var, k)) =
                    self.solve_single_var_linear(&diff, &norm_lhs.describe(), &norm_rhs.describe())?
                {
                    pending_spec = Some((var, k, (*c_line).max(line)));
                    break;
                }
                if let Some(target_var) = norm_lhs.as_variable() {
                    if norm_rhs.mentions(target_var) {
                        return refuse(
                            format!("conflicting data dimension constraint on {lhs_var}"),
                            format!(
                                "cannot constrain `{lhs_var}` to `{}` given existing dimension constraints",
                                rhs_form.describe(),
                            ),
                        );
                    }
                    if let Some(prev) = norm_eqs.get(target_var)
                        && *prev != norm_rhs
                    {
                        return refuse(
                            format!("conflicting data dimension constraint on {lhs_var}"),
                            format!(
                                "`{lhs_var}` was already constrained to `{}` and cannot also equal `{}`",
                                prev.describe(),
                                norm_rhs.describe(),
                            ),
                        );
                    }
                    norm_eqs.insert(target_var.to_owned(), norm_rhs);
                }
            }

            if let Some((var, k, spec_line)) = pending_spec {
                let members = self.equivalence_class(&var);
                self.check_static_bounds(&members, k)?;
                let const_form = LinearForm::constant(k);
                for name in &members {
                    self.substitutions.insert(name.clone(), const_form.clone());
                    self.unify_lines.entry(name.clone()).or_insert(spec_line);
                }
                continue;
            }

            // Check for transitive cycles across normalized affine equations.
            for (lhs_var, rhs_form) in &norm_eqs {
                let mut expanded = rhs_form.clone();
                for _ in 0..=norm_eqs.len() {
                    let mut changed = false;
                    for (k, v) in &norm_eqs {
                        if expanded.mentions(k) {
                            let Some(next) = expanded.substitute(k, v) else {
                                return refuse(
                                    format!("conflicting data dimension constraint on {lhs_var}"),
                                    "inferred dimension constraints overflowed",
                                );
                            };
                            expanded = next;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                if expanded.mentions(lhs_var) && expanded != LinearForm::variable(lhs_var) {
                    return refuse(
                        format!("conflicting data dimension constraint on {lhs_var}"),
                        format!(
                            "cyclic dimension constraint involving `{lhs_var}` and `{}`",
                            rhs_form.describe(),
                        ),
                    );
                }
                if expanded.as_constant().is_some_and(|c| c <= 0) {
                    return refuse(
                        format!("impossible data dimension constraint on {lhs_var}"),
                        format!(
                            "`.num` dimensions must be positive, so `{lhs_var}` cannot equal `{}`",
                            rhs_form.describe(),
                        ),
                    );
                }
            }
            return Ok(());
        }
        refuse(
            "conflicting data dimension constraint",
            "inferred dimension constraints did not converge",
        )
    }

    /// Records a shifted `transformed data` or affine constraint (`target_var == expected_len_form`)
    /// and validates global algebraic consistency with all existing unifications and constraints.
    pub(crate) fn record_affine_constraint(
        &mut self,
        target_var: &str,
        expected_len_form: &LinearForm,
        line: usize,
    ) -> Result<(), Refusal> {
        if !self.is_data_int(target_var) {
            return Ok(());
        }
        let Some(norm_expected) = self.normalize(expected_len_form) else {
            return refuse(
                format!("conflicting data dimension constraint on {target_var}"),
                "inferred dimension constraints overflowed",
            );
        };
        if let Some((existing, _)) = self.affine_constraints.get(target_var) {
            let Some(norm_existing) = self.normalize(existing) else {
                return refuse(
                    format!("conflicting data dimension constraint on {target_var}"),
                    "inferred dimension constraints overflowed",
                );
            };
            if norm_existing == norm_expected {
                return Ok(());
            }
            return refuse(
                format!("conflicting data dimension constraint on {target_var}"),
                format!(
                    "`{target_var}` was already constrained to `{}` and cannot also equal `{}`",
                    existing.describe(),
                    expected_len_form.describe(),
                ),
            );
        }
        let saved_substs = self.substitutions.clone();
        let saved_lines = self.unify_lines.clone();
        self.affine_constraints
            .insert(target_var.to_owned(), (expected_len_form.clone(), line));
        if let Err(err) = self.verify_and_propagate_affine_constraints(line) {
            self.affine_constraints.remove(target_var);
            self.substitutions = saved_substs;
            self.unify_lines = saved_lines;
            return Err(err);
        }
        Ok(())
    }

    /// Specializes the entire equivalence class of data variable `root` to positive constant `k`.
    fn specialize_data_dim(&mut self, root: &str, k: i64, line: usize) -> Result<(), Refusal> {
        let members = self.equivalence_class(root);
        self.check_static_bounds(&members, k)?;
        let saved_substs = self.substitutions.clone();
        let saved_lines = self.unify_lines.clone();
        let const_form = LinearForm::constant(k);
        for name in &members {
            self.substitutions.insert(name.clone(), const_form.clone());
            self.unify_lines.entry(name.clone()).or_insert(line);
        }
        if let Err(err) = self.verify_and_propagate_affine_constraints(line) {
            self.substitutions = saved_substs;
            self.unify_lines = saved_lines;
            return Err(err);
        }
        Ok(())
    }

    /// Unifies two dynamic data dimensions `d1` and `d2`, picking the earlier-declared one as
    /// canonical representative and re-normalizing existing substitutions.
    fn unify_data_dims(&mut self, d1: &str, d2: &str, line: usize) -> Result<(), Refusal> {
        let class1 = self.equivalence_class(d1);
        let class2 = self.equivalence_class(d2);
        self.check_class_bounds_compatible(&class1, &class2)?;
        let o1 = self.data_decl_order.get(d1).copied().unwrap_or(usize::MAX);
        let o2 = self.data_decl_order.get(d2).copied().unwrap_or(usize::MAX);
        let (canon, alias, alias_class) = if (o1, d1) <= (o2, d2) {
            (d1, d2, class2)
        } else {
            (d2, d1, class1)
        };
        let saved_substs = self.substitutions.clone();
        let saved_lines = self.unify_lines.clone();
        let target_form = LinearForm::variable(canon);
        for member in &alias_class {
            self.substitutions
                .insert(member.clone(), target_form.clone());
        }
        self.unify_lines.entry(alias.to_owned()).or_insert(line);
        if let Err(err) = self.verify_and_propagate_affine_constraints(line) {
            self.substitutions = saved_substs;
            self.unify_lines = saved_lines;
            return Err(err);
        }
        Ok(())
    }

    /// Attempts to unify two Stan dimension linear forms (`raw_lhs == raw_rhs`).
    ///
    /// - Solves any single-variable linear equality involving a `data` integer dim `D`
    ///   (e.g. `D == K`, `D - 1 == K`, `2 * D == 4`), failing closed on non-integer solutions,
    ///   non-positive sizes (`K <= 0`), or declared `<lower, upper>` bound violations.
    /// - When `allow_data_eq` is `true`, also unifies two distinct `data` integer dims `D1 == D2`
    ///   and tracks affine constraints (`D == E + c`) for consistency/propagation. When `false`
    ///   (e.g. multivariate distribution event axes), distinct dynamic data dims are left
    ///   un-unified so shape mismatches fail closed.
    /// - Fails closed on conflicting specializations or algebraic contradictions involving data
    ///   dims (`D == 2` & `D == 3`, `N == N + 1`).
    pub(crate) fn unify_forms(
        &mut self,
        raw_lhs: &LinearForm,
        raw_rhs: &LinearForm,
        allow_data_eq: bool,
        line: usize,
    ) -> Result<(), Refusal> {
        let Some(norm_lhs) = self.normalize(raw_lhs) else {
            return refuse(
                "conflicting dimension constraint",
                "inferred dimension constraints overflowed",
            );
        };
        let Some(norm_rhs) = self.normalize(raw_rhs) else {
            return refuse(
                "conflicting dimension constraint",
                "inferred dimension constraints overflowed",
            );
        };
        if norm_lhs == norm_rhs {
            return Ok(());
        }
        let Some(diff) = norm_lhs.clone().add_scaled(&norm_rhs, -1) else {
            return refuse(
                "conflicting dimension constraint",
                "inferred dimension constraints overflowed",
            );
        };
        let involves_data_int = raw_lhs.mentions_any(|v| self.is_data_int(v))
            || raw_rhs.mentions_any(|v| self.is_data_int(v));
        if let Some(c) = diff.as_constant()
            && c != 0
        {
            if involves_data_int {
                if let (Some(a), Some(b)) = (norm_lhs.as_constant(), norm_rhs.as_constant()) {
                    let dim_name = raw_lhs
                        .as_variable()
                        .or_else(|| raw_rhs.as_variable())
                        .unwrap_or("dimension");
                    return refuse(
                        format!("conflicting static specialization for dimension {dim_name}"),
                        format!(
                            "`{}` and `{}` resolve to incompatible static sizes `{a}` and `{b}`",
                            raw_lhs.describe(),
                            raw_rhs.describe(),
                        ),
                    );
                }
                return refuse(
                    "conflicting dimension constraint",
                    format!(
                        "`{}` cannot equal `{}`",
                        raw_lhs.describe(),
                        raw_rhs.describe(),
                    ),
                );
            }
            return Ok(());
        }
        if let Some((var, k)) =
            self.solve_single_var_linear(&diff, &raw_lhs.describe(), &raw_rhs.describe())?
        {
            return self.specialize_data_dim(&var, k, line);
        }
        if !allow_data_eq {
            return Ok(());
        }
        if let (Some(v1), Some(v2)) = (norm_lhs.as_variable(), norm_rhs.as_variable())
            && self.is_data_int(v1)
            && self.is_data_int(v2)
        {
            let (v1, v2) = (v1.to_owned(), v2.to_owned());
            return self.unify_data_dims(&v1, &v2, line);
        }
        // Record affine data constraints `D == E + c` (when neither mentions the other and no
        // indexed array atoms appear) so contradictions or later static specializations propagate
        // immediately while unspecialized dynamic mismatches still fail closed during lowering.
        if let Some(v) = norm_lhs.as_variable()
            && self.is_data_int(v)
            && !norm_rhs.mentions(v)
            && !norm_rhs.has_indexed()
        {
            let v = v.to_owned();
            return self.record_affine_constraint(&v, &norm_rhs, line);
        }
        if let Some(v) = norm_rhs.as_variable()
            && self.is_data_int(v)
            && !norm_lhs.mentions(v)
            && !norm_lhs.has_indexed()
        {
            let v = v.to_owned();
            return self.record_affine_constraint(&v, &norm_lhs, line);
        }
        Ok(())
    }

    /// Commits all collected dimension unifications and static specializations into `entries`,
    /// `forms`, and `aliases` before lowering begins.
    pub(crate) fn finalize_unifications(&mut self) {
        if self.substitutions.is_empty() {
            return;
        }
        // Ensure every substituted `data` integer (and any canonical target it maps to) has an
        // entry in `self.entries`, preserving `data {}` declaration order.
        let mut needed: Vec<String> = self.substitutions.keys().cloned().collect();
        for rhs in self.substitutions.values() {
            if let Some(target) = rhs.as_variable() {
                needed.push(target.to_owned());
            }
        }
        needed.sort_by_key(|name| {
            self.data_decl_order
                .get(name)
                .copied()
                .unwrap_or(usize::MAX)
        });
        needed.dedup();
        for name in needed {
            if !self.entries.iter().any(|e| e.name == name) {
                self.entries.push(DimEntry {
                    name: name.clone(),
                    form: Some(LinearForm::variable(&name)),
                    origin: DimOrigin::Data,
                });
            }
        }
        // Keep `data`-origin entries in deterministic `data {}` declaration order.
        self.entries.sort_by_key(|e| {
            self.data_decl_order
                .get(&e.name)
                .copied()
                .unwrap_or(usize::MAX)
        });

        let mut claimed_static = BTreeSet::new();
        for entry in &mut self.entries {
            let Some(subst) = self.substitutions.get(&entry.name) else {
                continue;
            };
            if let Some(k) = subst.as_constant()
                && let Ok(k_usize) = usize::try_from(k)
            {
                entry.form = Some(LinearForm::constant(k));
                entry.origin = if claimed_static.insert(k_usize) {
                    DimOrigin::SpecializedStatic(k_usize)
                } else {
                    DimOrigin::StaticAlias(k_usize)
                };
            } else if let Some(target) = subst.as_variable() {
                entry.form = Some(LinearForm::variable(target));
                entry.origin = DimOrigin::UnifiedData {
                    target: target.to_owned(),
                };
            }
        }

        // Normalize `forms`, `aliases`, and `extrema_aliases` through `substitutions`.
        let forms_keys: Vec<String> = self.forms.keys().cloned().collect();
        for key in forms_keys {
            if let Some(form) = self.forms.get(&key)
                && let Some(norm) = self.normalize(form)
            {
                self.forms.insert(key, norm);
            }
        }
        let normalized_aliases: Vec<(LinearForm, String)> = self
            .aliases
            .iter()
            .map(|(form, name)| {
                let norm = self.normalize(form).unwrap_or_else(|| form.clone());
                (norm, name.clone())
            })
            .collect();
        self.aliases = normalized_aliases;
        let normalized_extrema: BTreeMap<String, (bool, LinearForm, LinearForm)> = self
            .extrema_aliases
            .iter()
            .map(|(name, (is_max, lhs, rhs))| {
                let a = self.normalize(lhs).unwrap_or_else(|| lhs.clone());
                let b = self.normalize(rhs).unwrap_or_else(|| rhs.clone());
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                (name.clone(), (*is_max, lo, hi))
            })
            .collect();
        self.extrema_aliases = normalized_extrema;
    }

    /// Import warnings documenting every static specialization and inferred data-dimension
    /// equality committed by [`Self::finalize_unifications`].
    pub(crate) fn unification_warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        for entry in &self.entries {
            let line = self.unify_lines.get(&entry.name).copied().unwrap_or(1);
            match &entry.origin {
                DimOrigin::SpecializedStatic(k) | DimOrigin::StaticAlias(k) => {
                    out.push(format!(
                        "Line {line}: data dimension `{}` is statically specialized to `{k}`; bind `{} = {k}` (or omit it) when supplying data.",
                        entry.name, entry.name
                    ));
                }
                DimOrigin::UnifiedData { target } => {
                    out.push(format!(
                        "Line {line}: inferred data dimension constraint `{} == {target}`; both dimensions must match when binding data.",
                        entry.name
                    ));
                }
                _ => {}
            }
        }
        out
    }

    /// Returns the canonical `.num` dimension name for `name` after unification.
    pub(crate) fn canonical_dim(&self, name: &str) -> String {
        let Some(entry) = self.entry(name) else {
            return name.to_owned();
        };
        match &entry.origin {
            DimOrigin::UnifiedData { target } => target.clone(),
            DimOrigin::StaticAlias(n) => self
                .entries
                .iter()
                .find(|e| e.is_canonical() && matches!(e.origin, DimOrigin::SpecializedStatic(m) | DimOrigin::Static(m) if m == *n))
                .map_or_else(|| name.to_owned(), |e| e.name.clone()),
            _ => name.to_owned(),
        }
    }

    /// Returns an existing canonical dimension with `form`, or creates a static dimension
    /// when `form` is a positive constant. Returns `Ok(None)` for non-static
    /// derived forms not already in the table (avoiding unbound derived dims).
    pub(crate) fn find_existing_or_static(
        &mut self,
        form: &LinearForm,
    ) -> Result<Option<String>, Refusal> {
        let form = self.normalize(form).unwrap_or_else(|| form.clone());
        if let Some(entry) = self
            .entries
            .iter()
            .find(|e| e.is_canonical() && e.form.as_ref() == Some(&form))
        {
            return Ok(Some(entry.name.clone()));
        }
        if let Some(n) = form.as_constant() {
            let Some(n) = usize::try_from(n).ok().filter(|n| *n > 0) else {
                return refuse(format!("slice length {n}"), "slice length must be positive");
            };
            let alias = self
                .aliases
                .iter()
                .find(|(f, _)| *f == form)
                .map(|(_, name)| name.clone());
            let name = alias.unwrap_or_else(|| self.fresh(format!("Dim{n}")));
            self.entries.push(DimEntry {
                name: name.clone(),
                form: Some(form),
                origin: DimOrigin::Static(n),
            });
            return Ok(Some(name));
        }
        Ok(None)
    }

    /// Creates a distinct static dimension `Dim{n}_... = n` (used when two axes
    /// of a multi-dimensional slice share the same static length).
    pub(crate) fn fresh_static(&mut self, n: usize) -> String {
        let name = self.fresh(format!("Dim{n}"));
        self.entries.push(DimEntry {
            name: name.clone(),
            form: Some(LinearForm::constant(
                i64::try_from(n).expect("static dim fits i64"),
            )),
            origin: DimOrigin::Static(n),
        });
        name
    }

    fn try_extrema_forms(&self, expr: &StanExpr) -> Option<(bool, LinearForm, LinearForm)> {
        let mut inner = expr;
        while let StanExpr::Paren(e) = inner {
            inner = e;
        }
        let (is_max, a, b) = match inner {
            StanExpr::Ident(name) => self.extrema_aliases.get(name).cloned()?,
            StanExpr::Call { name, args }
                if matches!(name.as_str(), "max" | "min") && args.len() == 2 =>
            {
                let a = self.try_linear_form(&args[0]).ok()?;
                let b = self.try_linear_form(&args[1]).ok()?;
                (name == "max", a, b)
            }
            _ => return None,
        };
        let a = self.normalize(&a).unwrap_or(a);
        let b = self.normalize(&b).unwrap_or(b);
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        Some((is_max, lo, hi))
    }

    fn try_linear_form(&self, expr: &StanExpr) -> Result<LinearForm, Refusal> {
        let computed = || -> Result<LinearForm, Refusal> {
            refuse(
                "computed size",
                "sizes must be integer data, constant-indexed 1D integer data arrays (`arr[1]`), literals, or sums and constant multiples of them; pass the computed size as integer data",
            )
        };
        match expr {
            StanExpr::Num(StanNum::Int(n)) => Ok(LinearForm::constant(*n)),
            StanExpr::Ident(name) => self.forms.get(name).cloned().map_or_else(computed, Ok),
            StanExpr::Paren(inner) => self.try_linear_form(inner),
            StanExpr::Index { base, indices } => {
                let mut unparen = base.as_ref();
                while let StanExpr::Paren(inner) = unparen {
                    unparen = inner;
                }
                let StanExpr::Ident(array) = unparen else {
                    return refuse(
                        "indexed size",
                        "only 1D integer `data` arrays indexed by a positive integer literal are supported as sizes",
                    );
                };
                let Some(&static_len) = self.int_data_arrays.get(array) else {
                    return refuse(
                        format!("indexed size `{array}[...]`"),
                        "only declared 1D integer `data` arrays indexed by a positive integer literal are supported as sizes",
                    );
                };
                let [StanIndex::At(idx_expr)] = indices.as_slice() else {
                    return refuse(
                        format!("indexed size `{array}[...]`"),
                        "only single-index lookups (`arr[c]`) on 1D integer `data` arrays are supported as sizes",
                    );
                };
                let Some(idx_val) = literal_index(idx_expr) else {
                    return refuse(
                        format!("dynamically indexed size `{array}[...]`"),
                        "indexed data array sizes must use a positive integer literal index (e.g. `knots_1[1]`)",
                    );
                };
                if idx_val < 1 {
                    return refuse(
                        format!("non-positive indexed size `{array}[{idx_val}]`"),
                        "Stan array indices are 1-based and must be positive integer literals (>= 1)",
                    );
                }
                if let Some(len) = static_len
                    && idx_val > len
                {
                    return refuse(
                        format!("out-of-bounds indexed size `{array}[{idx_val}]`"),
                        format!("index {idx_val} exceeds static length {len} of `{array}`"),
                    );
                }
                let Ok(idx_usize) = usize::try_from(idx_val) else {
                    return refuse(
                        format!("indexed size `{array}[{idx_val}]`"),
                        "index exceeds platform size limit",
                    );
                };
                Ok(LinearForm::indexed(array, idx_usize))
            }
            StanExpr::Unary {
                op: StanUnOp::Neg,
                expr: inner,
            } => {
                let inner_form = self.try_linear_form(inner)?;
                LinearForm::default()
                    .add_scaled(&inner_form, -1)
                    .map_or_else(computed, Ok)
            }
            StanExpr::Binary { op, lhs, rhs } => {
                let (l, r) = (self.try_linear_form(lhs)?, self.try_linear_form(rhs)?);
                let result = match op {
                    StanBinOp::Add => l.add_scaled(&r, 1),
                    StanBinOp::Sub => l.add_scaled(&r, -1),
                    StanBinOp::Mul => match (l.as_constant(), r.as_constant()) {
                        (Some(c), _) => LinearForm::default().add_scaled(&r, c),
                        (_, Some(c)) => LinearForm::default().add_scaled(&l, c),
                        _ => None,
                    },
                    StanBinOp::Div | StanBinOp::IntDiv => {
                        match (l.as_constant(), r.as_constant()) {
                            (Some(a), Some(b)) if b != 0 => {
                                a.checked_div(b).map(LinearForm::constant)
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                result.map_or_else(computed, Ok)
            }
            _ => computed(),
        }
    }

    /// Resolves a size expression to its canonical `.num` dimension name, creating a
    /// static, indexed-data, extrema, or derived dimension on first use.
    pub(crate) fn resolve(&mut self, size: &StanExpr) -> Result<String, Refusal> {
        if let Some((is_max, lhs, rhs)) = self.try_extrema_forms(size) {
            if let (Some(a), Some(b)) = (lhs.as_constant(), rhs.as_constant()) {
                let c = if is_max { a.max(b) } else { a.min(b) };
                return self.resolve(&StanExpr::Num(StanNum::Int(c)));
            }
            if lhs == rhs
                && let Some(entry) = self
                    .entries
                    .iter()
                    .find(|e| e.is_canonical() && e.form.as_ref() == Some(&lhs))
            {
                return Ok(entry.name.clone());
            }
            let origin = DimOrigin::DerivedExtrema {
                is_max,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            };
            if let Some(entry) = self.entries.iter().find(|e| e.origin == origin) {
                return Ok(entry.name.clone());
            }
            let alias = self
                .extrema_aliases
                .iter()
                .find(|(_, v)| v.0 == is_max && v.1 == lhs && v.2 == rhs)
                .map(|(k, _)| k.clone());
            let prefix = if is_max { "max" } else { "min" };
            let name = alias.unwrap_or_else(|| {
                self.fresh(format!(
                    "{prefix}_{}_{}",
                    lhs.identifier(),
                    rhs.identifier()
                ))
            });
            self.entries.push(DimEntry {
                name: name.clone(),
                form: None,
                origin,
            });
            return Ok(name);
        }
        let raw = self.try_linear_form(size)?;
        let Some(form) = self.normalize(&raw) else {
            return refuse(
                "size expression overflow",
                "dimension expression overflowed i64 after unification",
            );
        };
        if let Some(entry) = self
            .entries
            .iter()
            .find(|e| e.is_canonical() && e.form.as_ref() == Some(&form))
        {
            return Ok(entry.name.clone());
        }
        let alias = self
            .aliases
            .iter()
            .find(|(f, _)| *f == form)
            .map(|(_, name)| name.clone());
        let (origin, name) = if let Some(n) = form.as_constant() {
            let Some(n) = usize::try_from(n).ok().filter(|n| *n > 0) else {
                return refuse(
                    format!("size {n}"),
                    "`.num` static dimensions must be positive",
                );
            };
            (
                DimOrigin::Static(n),
                alias.unwrap_or_else(|| self.fresh(format!("Dim{n}"))),
            )
        } else if let Some(name) = form.as_variable() {
            (DimOrigin::Data, name.to_owned())
        } else if let Some((array, index)) = form.as_indexed() {
            let base_name = format!("{array}_{index}");
            (
                DimOrigin::IndexedData {
                    array: array.to_owned(),
                    index,
                },
                alias.unwrap_or_else(|| self.fresh(base_name)),
            )
        } else {
            (
                DimOrigin::Derived,
                alias.unwrap_or_else(|| self.fresh(form.identifier())),
            )
        };
        self.entries.push(DimEntry {
            name: name.clone(),
            form: Some(form),
            origin,
        });
        Ok(name)
    }

    fn fresh(&mut self, mut name: String) -> String {
        while !self.taken.insert(name.clone()) {
            name.push('_');
        }
        name
    }

    fn entry(&self, name: &str) -> Option<&DimEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Size of a static dimension (including statically specialized data dimensions).
    pub(crate) fn static_size(&self, name: &str) -> Option<usize> {
        match self.entry(name)?.origin {
            DimOrigin::Static(n) | DimOrigin::SpecializedStatic(n) | DimOrigin::StaticAlias(n) => {
                Some(n)
            }
            DimOrigin::Data
            | DimOrigin::UnifiedData { .. }
            | DimOrigin::IndexedData { .. }
            | DimOrigin::Derived
            | DimOrigin::DerivedExtrema { .. } => None,
        }
    }

    /// Whether `name` is integer data emitted in the `.num` header rather than as a data field.
    pub(crate) fn is_data_dim(&self, name: &str) -> bool {
        self.entry(name).is_some_and(DimEntry::is_data_origin)
    }

    /// Used dimensions whose defining [`LinearForm`] mentions at least one
    /// constant-indexed 1D integer data array element, paired with that form so
    /// the emitter can attach a zero-parameter runtime equality guard.
    pub(crate) fn indexed_guard_entries(
        &self,
        used: &BTreeSet<String>,
    ) -> Vec<(String, LinearForm)> {
        self.entries
            .iter()
            .filter_map(|e| {
                let form = e.form.as_ref()?;
                (used.contains(&e.name) && form.has_indexed())
                    .then(|| (e.name.clone(), form.clone()))
            })
            .collect()
    }

    /// Used derived `max(a, b)` / `min(a, b)` dimensions paired with their defining forms so
    /// the emitter can attach a zero-parameter runtime equality guard.
    pub(crate) fn extrema_guard_entries(
        &self,
        used: &BTreeSet<String>,
    ) -> Vec<(String, bool, LinearForm, LinearForm)> {
        self.entries
            .iter()
            .filter_map(|e| {
                if !used.contains(&e.name) {
                    return None;
                }
                if let DimOrigin::DerivedExtrema { is_max, lhs, rhs } = &e.origin {
                    Some((e.name.clone(), *is_max, lhs.clone(), rhs.clone()))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Pairs `(alias_dim, target_dim)` for every dynamic `data` dimension unified equal to
    /// another canonical `data` dimension, so the emitter can attach a zero-parameter runtime
    /// equality guard `sum(ones(alias_dim)) == sum(ones(target_dim))`.
    pub(crate) fn unified_data_guard_entries(&self) -> Vec<(String, String)> {
        self.entries
            .iter()
            .filter_map(|e| match &e.origin {
                DimOrigin::UnifiedData { target } => Some((e.name.clone(), target.clone())),
                _ => None,
            })
            .collect()
    }

    /// `.num` header entries, plus a binding note for every indexed or derived dimension.
    /// Data dimensions are always listed; synthetic ones only when `used`.
    pub(crate) fn header(
        &self,
        used: &BTreeSet<String>,
        seq: &BTreeSet<String>,
    ) -> (Vec<String>, Vec<String>) {
        let mut decls = Vec::new();
        let mut notes = Vec::new();
        for entry in &self.entries {
            if !entry.is_data_origin() && !used.contains(&entry.name) {
                continue;
            }
            let name = &entry.name;
            let prefix = if seq.contains(name) { "seq " } else { "" };
            decls.push(match entry.origin {
                DimOrigin::Static(n)
                | DimOrigin::SpecializedStatic(n)
                | DimOrigin::StaticAlias(n) => format!("{prefix}{name} = {n}"),
                DimOrigin::Data
                | DimOrigin::UnifiedData { .. }
                | DimOrigin::IndexedData { .. }
                | DimOrigin::Derived
                | DimOrigin::DerivedExtrema { .. } => {
                    format!("{prefix}{name}")
                }
            });
            match &entry.origin {
                DimOrigin::IndexedData { array, index } => {
                    let zero_based = index - 1;
                    notes.push(format!(
                        "Size `{array}[{index}]` is emitted as its own dimension `{name}` (corresponding to 0-based `{array}[{zero_based}]`); bind `{name}` to that value if not inferred from data shapes."
                    ));
                }
                DimOrigin::Derived if entry.form.as_ref().is_some_and(LinearForm::has_indexed) => {
                    let form = entry.form.as_ref().expect("Derived has LinearForm");
                    notes.push(format!(
                        "Size `{}` is emitted as its own dimension `{name}` (checked at runtime against 0-based `{}`); bind `{name}` to that value.",
                        form.describe(),
                        form.describe_zero_based()
                    ));
                }
                DimOrigin::Derived => {
                    let form = entry.form.as_ref().expect("Derived has LinearForm");
                    notes.push(format!(
                        "Size `{}` is emitted as its own dimension `{name}`; bind `{name}` to that value.",
                        form.describe()
                    ));
                }
                DimOrigin::DerivedExtrema { is_max, lhs, rhs } => {
                    let op = if *is_max { "max" } else { "min" };
                    notes.push(format!(
                        "Size `{op}({}, {})` is emitted as its own dimension `{name}` (checked at runtime against `{op}({}, {})`); bind `{name}` to that value.",
                        lhs.describe(),
                        rhs.describe(),
                        lhs.describe(),
                        rhs.describe()
                    ));
                }
                DimOrigin::Data
                | DimOrigin::UnifiedData { .. }
                | DimOrigin::SpecializedStatic(_)
                | DimOrigin::StaticAlias(_)
                | DimOrigin::Static(_) => {}
            }
        }
        (decls, notes)
    }
}
