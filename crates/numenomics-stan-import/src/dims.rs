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

    fn as_variable(&self) -> Option<&str> {
        match (self.constant, self.terms.iter().next(), self.terms.len()) {
            (0, Some((DimAtom::Var(name), 1)), 1) => Some(name),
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
    /// A Stan integer data variable.
    Data,
    /// A literal size.
    Static(usize),
    /// A constant-indexed 1D integer data array element (`arr[index]`, 1-based).
    IndexedData { array: String, index: usize },
    /// A computed size that the caller must bind consistently.
    Derived,
}

#[derive(Debug, Clone)]
struct DimEntry {
    name: String,
    form: LinearForm,
    origin: DimOrigin,
}

/// Every dimension the program can mention, in `.num` header order.
#[derive(Debug, Default)]
pub(crate) struct DimTable {
    entries: Vec<DimEntry>,
    /// Integer data and `transformed data` integers with a linear form.
    forms: BTreeMap<String, LinearForm>,
    /// Declared 1D integer `data` arrays (`name -> optional static length`).
    int_data_arrays: BTreeMap<String, Option<i64>>,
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

    /// Makes integer data `name` usable in size expressions.
    pub(crate) fn add_int_data(&mut self, name: &str) {
        self.forms
            .insert(name.to_owned(), LinearForm::variable(name));
    }

    /// Makes a 1D integer `data` array usable as a constant-indexed size (`name[c]`).
    pub(crate) fn add_int_data_array(&mut self, name: &str, static_len: Option<i64>) {
        self.int_data_arrays.insert(name.to_owned(), static_len);
    }

    /// Declares integer data `name` as a dimension of its own.
    pub(crate) fn add_data_dim(&mut self, name: &str) {
        self.add_int_data(name);
        self.entries.push(DimEntry {
            name: name.to_owned(),
            form: LinearForm::variable(name),
            origin: DimOrigin::Data,
        });
    }

    /// Records `int name = init;` when `init` is a size expression.
    pub(crate) fn add_alias(&mut self, name: &str, init: &StanExpr) -> bool {
        let Ok(form) = self.try_linear_form(init) else {
            return false;
        };
        self.aliases.push((form.clone(), name.to_owned()));
        self.forms.insert(name.to_owned(), form);
        true
    }

    /// Whether `name` is a `transformed data` integer that stands for a size.
    pub(crate) fn is_alias(&self, name: &str) -> bool {
        self.aliases.iter().any(|(_, alias)| alias == name)
    }

    /// Linear form of a Stan size expression, if it is affine over integer data.
    pub(crate) fn form_of(&self, expr: &StanExpr) -> Option<LinearForm> {
        self.try_linear_form(expr).ok()
    }

    /// Linear form of a previously registered dimension name.
    pub(crate) fn dim_form(&self, name: &str) -> Option<LinearForm> {
        self.entry(name).map(|e| e.form.clone())
    }

    /// Returns an existing dimension with `form`, or creates a static dimension
    /// when `form` is a positive constant. Returns `Ok(None)` for non-static
    /// derived forms not already in the table (avoiding unbound derived dims).
    pub(crate) fn find_existing_or_static(
        &mut self,
        form: &LinearForm,
    ) -> Result<Option<String>, Refusal> {
        if let Some(entry) = self.entries.iter().find(|e| e.form == *form) {
            return Ok(Some(entry.name.clone()));
        }
        if let Some(n) = form.as_constant() {
            let Some(n) = usize::try_from(n).ok().filter(|n| *n > 0) else {
                return refuse(format!("slice length {n}"), "slice length must be positive");
            };
            let alias = self
                .aliases
                .iter()
                .find(|(f, _)| *f == *form)
                .map(|(_, name)| name.clone());
            let name = alias.unwrap_or_else(|| self.fresh(format!("Dim{n}")));
            self.entries.push(DimEntry {
                name: name.clone(),
                form: form.clone(),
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
            form: LinearForm::constant(i64::try_from(n).expect("static dim fits i64")),
            origin: DimOrigin::Static(n),
        });
        name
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

    /// Resolves a size expression to its `.num` dimension name, creating a
    /// static, indexed-data, or derived dimension on first use.
    pub(crate) fn resolve(&mut self, size: &StanExpr) -> Result<String, Refusal> {
        let form = self.try_linear_form(size)?;
        if let Some(entry) = self.entries.iter().find(|e| e.form == form) {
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
            form,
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

    /// Size of a static dimension.
    pub(crate) fn static_size(&self, name: &str) -> Option<usize> {
        match self.entry(name)?.origin {
            DimOrigin::Static(n) => Some(n),
            DimOrigin::Data | DimOrigin::IndexedData { .. } | DimOrigin::Derived => None,
        }
    }

    /// Whether `name` is integer data that the program uses as a dimension.
    pub(crate) fn is_data_dim(&self, name: &str) -> bool {
        self.entry(name)
            .is_some_and(|e| e.origin == DimOrigin::Data)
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
            .filter(|e| used.contains(&e.name) && e.form.has_indexed())
            .map(|e| (e.name.clone(), e.form.clone()))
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
            if entry.origin != DimOrigin::Data && !used.contains(&entry.name) {
                continue;
            }
            let name = &entry.name;
            let prefix = if seq.contains(name) { "seq " } else { "" };
            decls.push(match entry.origin {
                DimOrigin::Static(n) => format!("{prefix}{name} = {n}"),
                DimOrigin::Data | DimOrigin::IndexedData { .. } | DimOrigin::Derived => {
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
                DimOrigin::Derived if entry.form.has_indexed() => {
                    notes.push(format!(
                        "Size `{}` is emitted as its own dimension `{name}` (checked at runtime against 0-based `{}`); bind `{name}` to that value.",
                        entry.form.describe(),
                        entry.form.describe_zero_based()
                    ));
                }
                DimOrigin::Derived => {
                    notes.push(format!(
                        "Size `{}` is emitted as its own dimension `{name}`; bind `{name}` to that value.",
                        entry.form.describe()
                    ));
                }
                DimOrigin::Data | DimOrigin::Static(_) => {}
            }
        }
        (decls, notes)
    }
}
