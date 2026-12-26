//! Recognizes emissions that are sums of weighted squares of functions linear in the data.
//!
//! The emission of one state is the same expression at every time, with other data. Nodes that
//! occur at all times are its parameters. In them, the expression is expanded into monomials,
//! whose coefficients are the data.

use std::collections::{BTreeMap, HashMap, HashSet};

use numenomics_core::hmm::{Emissions, Form};

use super::{Chain, Sum};
use crate::graph::{BinOp, TNode, UnOp};
use crate::program::{ProgramBuilder, Row};

/// Most times that are searched for common nodes.
const SAMPLES: usize = 8;
/// Most data columns of one linear form. Beyond, the emissions are computed as written.
const MAX_COLUMNS: usize = 4;
/// Most squares, such as independent normal observations of one state.
const MAX_SQUARES: usize = 8;
/// Deepest expression that is expanded.
const MAX_DEPTH: u32 = 32;

/// Powers of nodes, ascending.
type Monomial = Vec<(u32, i32)>;
type Polynomial = BTreeMap<Monomial, f64>;

/// `linear + sum_q weight_q square_q^2`.
#[derive(Default)]
struct Density {
    linear: Polynomial,
    squares: Vec<Square>,
}

struct Square {
    /// Coefficient and monomial.
    weight: (f64, Monomial),
    form: Polynomial,
}

/// A [`Form`] of one state of one chain.
#[derive(Default)]
struct Linear {
    intercept: Polynomial,
    /// Offset by time.
    offset: Vec<f64>,
    /// Data by time, and what it multiplies.
    columns: Vec<(Vec<f64>, Polynomial)>,
}

fn times(m: &Monomial, node: u32, power: i32) -> Monomial {
    let mut m = m.clone();
    match m.binary_search_by_key(&node, |f| f.0) {
        Ok(i) => {
            m[i].1 += power;
            if m[i].1 == 0 {
                m.remove(i);
            }
        }
        Err(i) => m.insert(i, (node, power)),
    }
    m
}

/// Coefficients that are the same at all times belong to the intercept.
fn split(by_time: &[Option<&Polynomial>]) -> Option<Linear> {
    let mut data: BTreeMap<&Monomial, Vec<f64>> = BTreeMap::new();
    for (t, p) in by_time.iter().enumerate() {
        for (m, &c) in p.iter().copied().flatten() {
            data.entry(m).or_insert_with(|| vec![0.0; by_time.len()])[t] = c;
        }
    }
    let mut out = Linear::default();
    for (m, x) in data {
        if x.iter().all(|v| v.to_bits() == x[0].to_bits()) {
            out.intercept.insert(m.clone(), x[0]);
        } else if m.is_empty() {
            out.offset = x;
        } else if let Some((_, slope)) = out.columns.iter_mut().find(|c| c.0 == x) {
            slope.insert(m.clone(), 1.0);
        } else if out.columns.len() == MAX_COLUMNS {
            return None;
        } else {
            out.columns.push((x, BTreeMap::from([(m.clone(), 1.0)])));
        }
    }
    Some(out)
}

impl ProgramBuilder {
    /// Emissions of `chains` over the last `steps` transitions, and the nodes of their
    /// parameters, if they have this form.
    pub(super) fn emissions(
        &mut self,
        chains: &[Chain],
        steps: usize,
    ) -> Option<(Emissions, Vec<u32>)> {
        let k = chains[0].states();
        // By state, then by chain, like a row of emissions.
        let mut linear: Vec<Linear> = Vec::new();
        let mut squares: Vec<Vec<((f64, Monomial), Linear)>> = Vec::new();
        for j in 0..k {
            for c in chains {
                let sums: Vec<&Sum> = c.emissions.iter().map(|e| &e[j]).collect();
                let (l, s) = self.density_by_time(&sums)?;
                linear.push(l);
                squares.push(s);
            }
        }
        let count = squares[0].len();
        if squares.iter().any(|s| s.len() != count) {
            return None;
        }
        let mut params = Vec::new();
        let first = self.form(&linear, steps, &mut params);
        let mut forms = Vec::with_capacity(count);
        for _ in 0..count {
            let (weights, form): (Vec<_>, Vec<_>) = squares.iter_mut().map(|s| s.remove(0)).unzip();
            for (c, m) in weights {
                params.push(self.polynomial(&BTreeMap::from([(m, c)])));
            }
            forms.push(self.form(&form, steps, &mut params));
        }
        Some((Emissions::new(steps, linear.len(), first, forms), params))
    }

    /// Lay out one form of every state and chain and append its parameters.
    fn form(&mut self, entries: &[Linear], steps: usize, params: &mut Vec<u32>) -> Form {
        let width = entries.len();
        // Shorter chains are aligned at the end.
        let by_row = |of: &dyn Fn(&Linear) -> Option<&Vec<f64>>| {
            let mut out = vec![0.0; steps * width];
            for (w, x) in entries.iter().enumerate() {
                for (t, &v) in of(x).into_iter().flatten().rev().enumerate() {
                    out[(steps - 1 - t) * width + w] = v;
                }
            }
            out
        };
        for x in entries {
            params.push(self.polynomial(&x.intercept));
        }
        let offset = entries.iter().any(|x| !x.offset.is_empty());
        let offset = offset.then(|| by_row(&|x| Some(&x.offset)));
        let columns = entries.iter().map(|x| x.columns.len()).max().unwrap_or(0);
        let nothing = Polynomial::new();
        for m in 0..columns {
            for x in entries {
                let slope = x.columns.get(m).map_or(&nothing, |c| &c.1);
                params.push(self.polynomial(slope));
            }
        }
        let column = |m: usize| by_row(&|x| x.columns.get(m).map(|c| &c.0));
        Form {
            offset,
            columns: (0..columns).map(column).collect(),
        }
    }

    #[allow(clippy::type_complexity)]
    fn density_by_time(&self, sums: &[&Sum]) -> Option<(Linear, Vec<((f64, Monomial), Linear)>)> {
        let fixed = self.common_nodes(sums);
        let mut densities = Vec::with_capacity(sums.len());
        for sum in sums {
            let mut d = Density::default();
            for &(x, negative) in *sum {
                let sign = if negative { -1.0 } else { 1.0 };
                self.expand(x, &fixed, (sign, &Monomial::new()), true, MAX_DEPTH, &mut d)?;
            }
            densities.push(d);
        }
        let linear: Vec<_> = densities.iter().map(|d| Some(&d.linear)).collect();
        let linear = split(&linear)?;
        let count = densities.iter().map(|d| d.squares.len()).max()?;
        let mut squares = Vec::with_capacity(count);
        for q in 0..count {
            let mut weight = None;
            let mut forms = Vec::with_capacity(sums.len());
            for (d, sum) in densities.iter().zip(sums) {
                let square = d.squares.get(q);
                // Only a time without any emission may lack a square.
                if square.is_none() && !sum.is_empty() {
                    return None;
                }
                if let Some(s) = square
                    && *weight.get_or_insert_with(|| s.weight.clone()) != s.weight
                {
                    return None;
                }
                forms.push(square.map(|s| &s.form));
            }
            squares.push((weight?, split(&forms)?));
        }
        Some((linear, squares))
    }

    /// Nodes that all `sums` depend on, as far as some of them tell.
    fn common_nodes(&self, sums: &[&Sum]) -> HashSet<u32> {
        let mut uses: HashMap<u32, usize> = HashMap::new();
        let mut samples = 0;
        for sum in sums.iter().step_by(sums.len().div_ceil(SAMPLES)) {
            let mut seen: HashSet<u32> = HashSet::new();
            let mut stack: Vec<u32> = sum.iter().map(|t| t.0).collect();
            while let Some(x) = stack.pop() {
                if seen.insert(x) {
                    *uses.entry(x).or_default() += 1;
                    self.for_each_operand(x, |a| stack.push(a));
                }
            }
            samples += 1;
        }
        uses.retain(|_, n| *n == samples);
        uses.into_keys().collect()
    }

    /// Add `scale * x` to `out`, unless `x` has another form.
    fn expand(
        &self,
        x: u32,
        fixed: &HashSet<u32>,
        (c, m): (f64, &Monomial),
        squares: bool,
        depth: u32,
        out: &mut Density,
    ) -> Option<()> {
        let depth = depth.checked_sub(1)?;
        if let Some(v) = self.as_const(x) {
            *out.linear.entry(m.clone()).or_default() += c * v;
            return Some(());
        }
        if fixed.contains(&x) {
            *out.linear.entry(times(m, x, 1)).or_default() += c;
            return Some(());
        }
        let mut add =
            |x: u32, c: f64, m: &Monomial| self.expand(x, fixed, (c, m), squares, depth, out);
        match self.node(x) {
            TNode::Un(UnOp::Neg, a) => add(a, -c, m),
            TNode::Bin(BinOp::Add, a, b) => add(a, c, m).and_then(|()| add(b, c, m)),
            TNode::Bin(BinOp::Sub, a, b) => add(a, c, m).and_then(|()| add(b, -c, m)),
            TNode::Bin(BinOp::Mul, a, b) => {
                for (a, b) in [(a, b), (b, a)] {
                    if let Some(v) = self.as_const(a) {
                        return add(b, c * v, m);
                    }
                    if fixed.contains(&a) {
                        return add(b, c, &times(m, a, 1));
                    }
                }
                None
            }
            TNode::Bin(BinOp::Div, a, b) => match self.as_const(b) {
                Some(v) if v != 0.0 => add(a, c / v, m),
                None if fixed.contains(&b) => add(a, c, &times(m, b, -1)),
                Some(_) | None => None,
            },
            TNode::Un(UnOp::Square, a) if squares && out.squares.len() < MAX_SQUARES => {
                let mut inner = Density::default();
                let one = (1.0, &Monomial::new());
                self.expand(a, fixed, one, false, depth, &mut inner)?;
                out.squares.push(Square {
                    weight: (c, m.clone()),
                    form: inner.linear,
                });
                Some(())
            }
            _ => None,
        }
    }

    /// Node computing a polynomial.
    fn polynomial(&mut self, p: &Polynomial) -> u32 {
        let mut row = Row {
            c: 0.0,
            terms: Vec::new(),
        };
        for (m, &c) in p {
            let mut acc = None;
            for &(x, power) in m {
                let x = self.un(UnOp::PowI(power), x);
                acc = Some(acc.map_or(x, |acc| self.bin(BinOp::Mul, acc, x)));
            }
            match acc {
                Some(x) => row.terms.push((x, c)),
                None => row.c += c,
            }
        }
        self.materialize(&row)
    }
}
