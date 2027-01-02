use super::syntax::collect_written_names;
use super::{Block, Emitter};
use crate::StanImportError;
use crate::ast::StanStmt;
use crate::expr::Expr;
use crate::refusal::Refusal;
use crate::translate::Name;
use std::collections::BTreeSet;

impl Emitter {
    // ---- Generated quantities ---------------------------------------------

    /// Marks every variable written or mutated inside a rejected `generated quantities`
    /// statement (such as a parameter-dependent `if` or `while`) as `Name::Refused`, so
    /// an earlier initializer binding is never silently emitted as a stale constant.
    pub(super) fn taint_written_vars(&mut self, stmt: &StanStmt, err: &StanImportError) {
        let mut mutated = BTreeSet::new();
        collect_written_names(stmt, &mut mutated);
        for var in mutated {
            self.scope
                .names
                .insert(var.clone(), Name::Refused(err.clone()));
            self.locals_meta.remove(&var);
            self.scope.rng_gq_vars.remove(&var);
            self.scope.rng_local_vars.remove(&var);
            self.scope.rng_local_consumed.remove(&var);
        }
    }

    /// Generated quantities cannot change the posterior, so one without a
    /// `.num` form is omitted with a warning.
    pub(super) fn generated_quantities(&mut self, stmts: &[StanStmt]) -> Vec<(String, Expr)> {
        self.block = Block::GeneratedQuantities;
        self.scope.in_generated_quantities = true;
        let mut last_error = None;
        for (index, stmt) in stmts.iter().enumerate() {
            if let Err(err) = self.statement(stmt, &stmts[index + 1..]) {
                self.taint_written_vars(stmt, &err);
                last_error = Some(err);
            }
        }
        let reserved_emit_names: BTreeSet<String> = self
            .globals
            .iter()
            .cloned()
            .chain(
                self.leaves
                    .iter()
                    .filter_map(|l| l.defines().map(str::to_owned)),
            )
            .collect();
        let mut seen_emits = BTreeSet::new();
        let mut emits = Vec::new();
        for stmt in stmts {
            let StanStmt::Decl(decl) = stmt else {
                continue;
            };
            let result = if reserved_emit_names.contains(&decl.name)
                || !seen_emits.insert(decl.name.clone())
            {
                Err(Refusal::new(
                    format!("emit `{}` collides with an existing model variable", decl.name),
                    "`.num` `emit` names must be distinct from data, parameters, and deterministic bindings",
                )
                .at(decl.line))
            } else {
                match self.scope.names.get(&decl.name).cloned() {
                    Some(Name::Value(value)) => {
                        let mut facts = self.facts.clone();
                        value
                            .lift_comps()
                            .and_then(|value| facts.check(&value, &self.scope.dims).map(|()| value))
                            .inspect(|_| self.facts = facts)
                            .map_err(|r| r.at(decl.line))
                    }
                    Some(Name::Refused(err)) => Err(err),
                    _ => Err(last_error.clone().unwrap_or_else(|| {
                        Refusal::new("unassigned variable", "it never receives a value")
                            .at(decl.line)
                    })),
                }
            };
            match result {
                Ok(value) => emits.push((decl.name.clone(), value)),
                Err(err) => self.warnings.push(format!(
                    "Line {}: generated quantity `{}` is omitted; the posterior is unaffected ({err}).",
                    decl.line, decl.name
                )),
            }
        }
        self.scope.in_generated_quantities = false;
        emits
    }
}
