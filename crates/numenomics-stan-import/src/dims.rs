//! Dimension table: maps Stan size expressions to named `.num` dimensions.
//!
//! Two sizes are the same dimension exactly when their linear forms over the
//! integer data agree, so `N_obs + N_mis`, `N_mis + N_obs` and a
//! `transformed data` alias of either share one `.num` dimension.

use crate::ast::{StanBinOp, StanExpr, StanNum, StanUnOp};
use crate::refusal::{Refusal, refuse};
use std::collections::{BTreeMap, BTreeSet};

/// `constant + Σ coefficient · variable` over integer data variables.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LinearForm {
    constant: i64,
    terms: BTreeMap<String, i64>,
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
            terms: BTreeMap::from([(name.to_owned(), 1)]),
        }
    }

    pub(crate) fn add_scaled(mut self, other: &Self, scale: i64) -> Option<Self> {
        self.constant = self
            .constant
            .checked_add(other.constant.checked_mul(scale)?)?;
        for (name, coef) in &other.terms {
            let entry = self.terms.entry(name.clone()).or_insert(0);
            *entry = entry.checked_add(coef.checked_mul(scale)?)?;
        }
        self.terms.retain(|_, coef| *coef != 0);
        Some(self)
    }

    pub(crate) fn as_constant(&self) -> Option<i64> {
        self.terms.is_empty().then_some(self.constant)
    }

    pub(crate) fn mentions(&self, name: &str) -> bool {
        self.terms.contains_key(name)
    }

    pub(crate) fn substitute(&self, var: &str, replacement: &Self) -> Option<Self> {
        let Some(&coef) = self.terms.get(var) else {
            return Some(self.clone());
        };
        let mut out = self.clone();
        out.terms.remove(var);
        out.add_scaled(replacement, coef)
    }

    fn as_variable(&self) -> Option<&str> {
        match (self.constant, self.terms.iter().next(), self.terms.len()) {
            (0, Some((name, 1)), 1) => Some(name),
            _ => None,
        }
    }

    /// `N_obs_plus_N_mis`, `K_minus_1`, `2_times_K`-style identifier text.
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
            for (name, coef) in self.terms.iter().filter(|(_, c)| c.signum() == sign) {
                match coef.unsigned_abs() {
                    1 => push(sign < 0, name),
                    n => push(sign < 0, &format!("{name}_times_{n}")),
                }
            }
        }
        if self.constant != 0 {
            push(self.constant < 0, &self.constant.unsigned_abs().to_string());
        }
        out
    }

    /// Stan-like text for diagnostics (`N_obs + N_mis`).
    pub(crate) fn describe(&self) -> String {
        let id = self.identifier();
        if id.is_empty() {
            return "0".to_owned();
        }
        id.replace("_plus_", " + ")
            .replace("_minus_", " - ")
            .replace("_times_", " * ")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DimOrigin {
    /// A Stan integer data variable.
    Data,
    /// A literal size.
    Static(usize),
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
        let Some(form) = self.linear_form(init) else {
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
        self.linear_form(expr)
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

    fn linear_form(&self, expr: &StanExpr) -> Option<LinearForm> {
        match expr {
            StanExpr::Num(StanNum::Int(n)) => Some(LinearForm::constant(*n)),
            StanExpr::Ident(name) => self.forms.get(name).cloned(),
            StanExpr::Paren(inner) => self.linear_form(inner),
            StanExpr::Unary {
                op: StanUnOp::Neg,
                expr: inner,
            } => LinearForm::default().add_scaled(&self.linear_form(inner)?, -1),
            StanExpr::Binary { op, lhs, rhs } => {
                let (l, r) = (self.linear_form(lhs)?, self.linear_form(rhs)?);
                match op {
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
                }
            }
            _ => None,
        }
    }

    /// Resolves a size expression to its `.num` dimension name, creating a
    /// static or derived dimension on first use.
    pub(crate) fn resolve(&mut self, size: &StanExpr) -> Result<String, Refusal> {
        let Some(form) = self.linear_form(size) else {
            return refuse(
                "computed size",
                "sizes must be integer data, literals, or sums and constant multiples of them; pass the computed size as integer data",
            );
        };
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
            DimOrigin::Data | DimOrigin::Derived => None,
        }
    }

    /// Whether `name` is integer data that the program uses as a dimension.
    pub(crate) fn is_data_dim(&self, name: &str) -> bool {
        self.entry(name)
            .is_some_and(|e| e.origin == DimOrigin::Data)
    }

    /// `.num` header entries, plus a binding note for every derived dimension.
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
                DimOrigin::Data | DimOrigin::Derived => format!("{prefix}{name}"),
            });
            if entry.origin == DimOrigin::Derived {
                notes.push(format!(
                    "Size `{}` is emitted as its own dimension `{name}`; bind `{name}` to that value.",
                    entry.form.describe()
                ));
            }
        }
        (decls, notes)
    }
}
