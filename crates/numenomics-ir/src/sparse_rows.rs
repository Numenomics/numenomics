//! Many rows `c_i + sum_j k_ij x[a_ij]` of a few terms each, as one array operation.
//!
//! These are the linear predictors of models with crossed group effects. As a chain of additions
//! every term costs a gather, a load and a store of the running sum, and the same again in the
//! reverse pass. [`SparseRows`] goes over the terms by column and picks the loop by how a column
//! reads its atoms.

use numenomics_core::vmath::{self, Operand};

/// Rough CPU cycles per element, forward and reverse pass together, on one scale with the costs of
/// the batches in `program.rs`. They only have to rank programs that compute the same values.
pub(crate) mod cycles {
    /// An addition or product over contiguous operands.
    pub(crate) const VECTOR: f64 = 0.8;
    /// One operand read through a list of positions, and its adjoint added back.
    pub(crate) const INDEXED: f64 = 3.0;
    /// Start of a batch, or of a stretch of rows that read one atom.
    pub(crate) const START: f64 = 12.0;
}

/// Which atom each row of a column reads.
#[derive(Clone, Debug, PartialEq)]
enum Atoms {
    /// The same one.
    One(usize),
    /// `(atom, end)` of consecutive stretches of rows that read one atom.
    Stretches(Vec<(u32, u32)>),
    Each(Vec<u32>),
}

#[derive(Clone, Debug, PartialEq)]
struct Column {
    atoms: Atoms,
    /// `None` if all are one.
    coefs: Option<Vec<f64>>,
}

/// See the [module docs](self).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SparseRows {
    n_in: usize,
    n_out: usize,
    /// Constant offset per row (`None` when all entries are `+0.0`).
    c: Option<Vec<f64>>,
    /// Columns with coefficients or a single atom per stretch.
    columns: Vec<Column>,
    /// Columns that read an atom per row with coefficient one.
    plain: Vec<Vec<u32>>,
}

impl SparseRows {
    /// Rows with constants `c`; each column holds the atom, below `n_in`, and the coefficient of
    /// every row.
    ///
    /// # Panics
    /// Panics if a column does not have one entry per row or reads past `n_in`.
    #[allow(clippy::float_cmp)] // Only coefficients of exactly one / zero offsets are elided.
    pub(crate) fn new(n_in: usize, c: Vec<f64>, columns: Vec<(Vec<u32>, Vec<f64>)>) -> Self {
        let n_out = c.len();
        let c = c
            .iter()
            .any(|&v| v.to_bits() != 0.0_f64.to_bits())
            .then_some(c);
        let mut out = Self {
            n_in,
            n_out,
            c,
            columns: Vec::new(),
            plain: Vec::new(),
        };
        for (atoms, coefs) in columns {
            let n = out.n_out;
            assert!(atoms.len() == n && coefs.len() == n, "ragged column");
            assert!(
                atoms.iter().all(|&a| (a as usize) < n_in),
                "atom out of range"
            );
            let coefs = coefs.iter().any(|&k| k != 1.0).then_some(coefs);
            let stretches: Vec<(u32, u32)> = atoms
                .chunk_by(|a, b| a == b)
                .scan(0, |end, s| {
                    *end += u32::try_from(s.len()).expect("more than u32::MAX rows");
                    Some((s[0], *end))
                })
                .collect();
            let atoms = match stretches[..] {
                [] => continue,
                [(a, _)] => Atoms::One(a as usize),
                _ if stretches.len() * MIN_STRETCH <= n => Atoms::Stretches(stretches),
                _ if coefs.is_none() => {
                    out.plain.push(atoms);
                    continue;
                }
                _ => Atoms::Each(atoms),
            };
            out.columns.push(Column { atoms, coefs });
        }
        // Order columns canonically so unit `One` / `Stretches` lead when `c` is zero,
        // enabling a single-pass initializing write instead of zero-fill + read-modify-write.
        out.columns
            .sort_by_key(|col| match (&col.atoms, &col.coefs) {
                (Atoms::One(_), None) => 0_u8,
                (Atoms::Stretches(_), None) => 1,
                (Atoms::One(_), Some(_)) => 2,
                (Atoms::Stretches(_), Some(_)) => 3,
                (Atoms::Each(_), _) => 4,
            });
        out
    }

    pub(crate) const fn n_in(&self) -> usize {
        self.n_in
    }

    pub(crate) const fn n_out(&self) -> usize {
        self.n_out
    }

    /// Mix all immutable structural content of [`SparseRows`] into `h`.
    pub(crate) fn mix_fingerprint(&self, h: &mut u64) {
        use crate::program::fnv_mix_u64;
        let Self {
            n_in,
            n_out,
            c,
            columns,
            plain,
        } = self;
        fnv_mix_u64(h, *n_in as u64);
        fnv_mix_u64(h, *n_out as u64);
        match c {
            None => fnv_mix_u64(h, 0),
            Some(cs) => {
                fnv_mix_u64(h, 1);
                fnv_mix_u64(h, cs.len() as u64);
                for &v in cs {
                    fnv_mix_u64(h, v.to_bits());
                }
            }
        }
        fnv_mix_u64(h, columns.len() as u64);
        for col in columns {
            let Column { atoms, coefs } = col;
            match atoms {
                Atoms::One(a) => {
                    fnv_mix_u64(h, 1);
                    fnv_mix_u64(h, *a as u64);
                }
                Atoms::Stretches(st) => {
                    fnv_mix_u64(h, 2);
                    fnv_mix_u64(h, st.len() as u64);
                    for &(a, end) in st {
                        fnv_mix_u64(h, u64::from(a));
                        fnv_mix_u64(h, u64::from(end));
                    }
                }
                Atoms::Each(es) => {
                    fnv_mix_u64(h, 3);
                    fnv_mix_u64(h, es.len() as u64);
                    for &e in es {
                        fnv_mix_u64(h, u64::from(e));
                    }
                }
            }
            match coefs {
                None => fnv_mix_u64(h, 0),
                Some(ks) => {
                    fnv_mix_u64(h, 1);
                    fnv_mix_u64(h, ks.len() as u64);
                    for &k in ks {
                        fnv_mix_u64(h, k.to_bits());
                    }
                }
            }
        }
        fnv_mix_u64(h, plain.len() as u64);
        for p in plain {
            fnv_mix_u64(h, p.len() as u64);
            for &a in p {
                fnv_mix_u64(h, u64::from(a));
            }
        }
    }

    /// Estimated [`cycles`] of one forward and one reverse pass.
    pub(crate) fn cost(&self) -> f64 {
        let n = self.n_out() as f64;
        let column = |c: &Column| match &c.atoms {
            Atoms::One(_) => cycles::START + cycles::VECTOR * n,
            Atoms::Stretches(s) => {
                let per_row = if c.coefs.is_some() {
                    1.5 * cycles::VECTOR
                } else {
                    cycles::VECTOR
                };
                cycles::START * s.len() as f64 + per_row * n
            }
            Atoms::Each(_) => cycles::START + (cycles::VECTOR + cycles::INDEXED) * n,
        };
        let init_cost = if self.c.is_some() || self.columns.is_empty() {
            cycles::VECTOR * n
        } else {
            0.0
        };
        cycles::START
            + init_cost
            + self.columns.iter().map(column).sum::<f64>()
            + cycles::INDEXED * n * self.plain.len() as f64
    }

    pub(crate) fn forward(&self, x: &[f64], out: &mut [f64]) {
        if let Some(c) = &self.c {
            out.copy_from_slice(c);
            self.add_linear_from(x, out, 0);
        } else {
            self.forward_linear(x, out);
        }
    }

    /// Linear part of [`Self::forward`] (omitting constant offset `self.c`), used for tangent HVP.
    pub(crate) fn forward_linear(&self, dx: &[f64], d_out: &mut [f64]) {
        let dx = &dx[..self.n_in];
        if let Some(first) = self.columns.first() {
            match (&first.atoms, &first.coefs) {
                (Atoms::One(a), None) => {
                    d_out.fill(dx[*a]);
                    self.add_linear_from(dx, d_out, 1);
                    return;
                }
                (Atoms::One(a), Some(k)) => {
                    let v = dx[*a];
                    for (o, &ki) in d_out.iter_mut().zip(k) {
                        *o = ki * v;
                    }
                    self.add_linear_from(dx, d_out, 1);
                    return;
                }
                (Atoms::Stretches(s), None) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let end_u = end as usize;
                        d_out[start..end_u].fill(dx[a as usize]);
                        start = end_u;
                    }
                    self.add_linear_from(dx, d_out, 1);
                    return;
                }
                (Atoms::Stretches(s), Some(k)) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let v = dx[a as usize];
                        let end_u = end as usize;
                        for (o, &ki) in d_out[start..end_u].iter_mut().zip(&k[start..end_u]) {
                            *o = ki * v;
                        }
                        start = end_u;
                    }
                    self.add_linear_from(dx, d_out, 1);
                    return;
                }
                (Atoms::Each(_), _) => {}
            }
        }
        d_out.fill(0.0);
        self.add_linear_from(dx, d_out, 0);
    }

    fn add_linear_from(&self, x: &[f64], out: &mut [f64], start_col: usize) {
        let x = &x[..self.n_in];
        for column in &self.columns[start_col..] {
            match (&column.atoms, &column.coefs) {
                (Atoms::One(a), Some(k)) => {
                    vmath::add_product(out, k, Operand::Same(x[*a]));
                }
                (Atoms::One(a), None) => out.iter_mut().for_each(|o| *o += x[*a]),
                (Atoms::Stretches(s), None) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let v = x[a as usize];
                        out[start..end as usize].iter_mut().for_each(|o| *o += v);
                        start = end as usize;
                    }
                }
                (Atoms::Stretches(s), Some(k)) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let v = x[a as usize];
                        let end_u = end as usize;
                        vmath::add_product(
                            &mut out[start..end_u],
                            &k[start..end_u],
                            Operand::Same(v),
                        );
                        start = end_u;
                    }
                }
                (Atoms::Each(atoms), k) => {
                    let k = k.as_deref().unwrap_or(&[]);
                    for ((o, &a), &k) in out.iter_mut().zip(atoms).zip(k) {
                        *o += k * x[a as usize];
                    }
                }
            }
        }
        let mut rest = &self.plain[..];
        while let [a, b, tail @ ..] = rest {
            for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
                *o += x[a as usize] + x[b as usize];
            }
            rest = tail;
        }
        for a in rest {
            for (o, &a) in out.iter_mut().zip(a) {
                *o += x[a as usize];
            }
        }
    }

    /// Add the transpose applied to `g` to `g_in`.
    pub(crate) fn vjp(&self, g: &[f64], g_in: &mut [f64]) {
        let g_in = &mut g_in[..self.n_in];
        for column in &self.columns {
            match (&column.atoms, &column.coefs) {
                (Atoms::One(a), k) => {
                    let k = k.as_deref().map_or(Operand::Same(1.0), Operand::Slice);
                    g_in[*a] += vmath::sum_product(g, k);
                }
                (Atoms::Stretches(s), k) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let end_u = end as usize;
                        let part = &g[start..end_u];
                        let weight = k
                            .as_deref()
                            .map_or(Operand::Same(1.0), |ks| Operand::Slice(&ks[start..end_u]));
                        g_in[a as usize] += vmath::sum_product(part, weight);
                        start = end_u;
                    }
                }
                (Atoms::Each(atoms), k) => {
                    let k = k.as_deref().unwrap_or(&[]);
                    for ((&g, &a), &k) in g.iter().zip(atoms).zip(k) {
                        g_in[a as usize] += k * g;
                    }
                }
            }
        }
        let mut rest = &self.plain[..];
        while let [a, b, tail @ ..] = rest {
            for ((&g, &a), &b) in g.iter().zip(a).zip(b) {
                g_in[a as usize] += g;
                g_in[b as usize] += g;
            }
            rest = tail;
        }
        for a in rest {
            for (&g, &a) in g.iter().zip(a) {
                g_in[a as usize] += g;
            }
        }
    }

    /// 4-wide lockstep forward pass reading `self.c`, `self.columns`, and `self.plain` once
    /// across 4 chains stored in `AoSoA` `[n][4]` layout.
    pub(crate) fn forward_4wide(&self, x: &[[f64; 4]], out: &mut [[f64; 4]]) {
        if let Some(c) = &self.c {
            for (o, &ci) in out.iter_mut().zip(c) {
                *o = [ci; 4];
            }
        } else {
            out.fill([0.0; 4]);
        }
        let x = &x[..self.n_in];
        for column in &self.columns {
            match (&column.atoms, &column.coefs) {
                (Atoms::One(a), Some(k)) => {
                    let v = x[*a];
                    for (o, &ki) in out.iter_mut().zip(k) {
                        for l in 0..4 {
                            o[l] += ki * v[l];
                        }
                    }
                }
                (Atoms::One(a), None) => {
                    let v = x[*a];
                    for o in out.iter_mut() {
                        for l in 0..4 {
                            o[l] += v[l];
                        }
                    }
                }
                (Atoms::Stretches(s), None) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let v = x[a as usize];
                        let end_u = end as usize;
                        for o in &mut out[start..end_u] {
                            for l in 0..4 {
                                o[l] += v[l];
                            }
                        }
                        start = end_u;
                    }
                }
                (Atoms::Stretches(s), Some(k)) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let v = x[a as usize];
                        let end_u = end as usize;
                        for (o, &ki) in out[start..end_u].iter_mut().zip(&k[start..end_u]) {
                            for l in 0..4 {
                                o[l] += ki * v[l];
                            }
                        }
                        start = end_u;
                    }
                }
                (Atoms::Each(atoms), k) => {
                    let k = k.as_deref().unwrap_or(&[]);
                    for ((o, &a), &ki) in out.iter_mut().zip(atoms).zip(k) {
                        let v = x[a as usize];
                        for l in 0..4 {
                            o[l] += ki * v[l];
                        }
                    }
                }
            }
        }
        for a in &self.plain {
            for (o, &ai) in out.iter_mut().zip(a) {
                let v = x[ai as usize];
                for l in 0..4 {
                    o[l] += v[l];
                }
            }
        }
    }

    /// 4-wide lockstep VJP reading indices and coefficients once across 4 chains.
    pub(crate) fn vjp_4wide(&self, g: &[[f64; 4]], g_in: &mut [[f64; 4]]) {
        let g_in = &mut g_in[..self.n_in];
        for column in &self.columns {
            match (&column.atoms, &column.coefs) {
                (Atoms::One(a), Some(k)) => {
                    let mut acc = [0.0_f64; 4];
                    for (gi, &ki) in g.iter().zip(k) {
                        for l in 0..4 {
                            acc[l] += ki * gi[l];
                        }
                    }
                    for l in 0..4 {
                        g_in[*a][l] += acc[l];
                    }
                }
                (Atoms::One(a), None) => {
                    let mut acc = [0.0_f64; 4];
                    for gi in g {
                        for l in 0..4 {
                            acc[l] += gi[l];
                        }
                    }
                    for l in 0..4 {
                        g_in[*a][l] += acc[l];
                    }
                }
                (Atoms::Stretches(s), None) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let end_u = end as usize;
                        let mut acc = [0.0_f64; 4];
                        for gi in &g[start..end_u] {
                            for l in 0..4 {
                                acc[l] += gi[l];
                            }
                        }
                        for l in 0..4 {
                            g_in[a as usize][l] += acc[l];
                        }
                        start = end_u;
                    }
                }
                (Atoms::Stretches(s), Some(k)) => {
                    let mut start = 0;
                    for &(a, end) in s {
                        let end_u = end as usize;
                        let mut acc = [0.0_f64; 4];
                        for (gi, &ki) in g[start..end_u].iter().zip(&k[start..end_u]) {
                            for l in 0..4 {
                                acc[l] += ki * gi[l];
                            }
                        }
                        for l in 0..4 {
                            g_in[a as usize][l] += acc[l];
                        }
                        start = end_u;
                    }
                }
                (Atoms::Each(atoms), k) => {
                    let k = k.as_deref().unwrap_or(&[]);
                    for ((gi, &a), &ki) in g.iter().zip(atoms).zip(k) {
                        let dst = &mut g_in[a as usize];
                        for l in 0..4 {
                            dst[l] += ki * gi[l];
                        }
                    }
                }
            }
        }
        for a in &self.plain {
            for (gi, &ai) in g.iter().zip(a) {
                let dst = &mut g_in[ai as usize];
                for l in 0..4 {
                    dst[l] += gi[l];
                }
            }
        }
    }
}

/// Mean number of rows per stretch from which a loop over stretches pays off.
pub(crate) const MIN_STRETCH: usize = 8;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "atom out of range")]
    fn an_atom_past_the_inputs_is_refused_when_the_rows_are_built() {
        let _ = SparseRows::new(3, vec![0.0; 2], vec![(vec![0, 3], vec![1.0; 2])]);
    }

    #[test]
    #[should_panic(expected = "ragged column")]
    fn ragged_column_is_refused() {
        let _ = SparseRows::new(3, vec![0.0; 2], vec![(vec![0, 1, 2], vec![1.0; 2])]);
    }

    #[test]
    fn rows_without_terms_and_without_rows() {
        let mut out = [0.0; 2];
        SparseRows::new(0, vec![1.0, 2.0], Vec::new()).forward(&[], &mut out);
        assert_eq!(out.map(f64::to_bits), [1.0_f64, 2.0].map(f64::to_bits));
        let none = SparseRows::new(1, Vec::new(), vec![(Vec::new(), Vec::new())]);
        none.forward(&[1.0], &mut []);
        let mut g = [0.0];
        none.vjp(&[], &mut g);
        assert_eq!(g[0].to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn duplicate_atoms_zero_and_negative_weights_match_reference_and_finite_differences() {
        // 24 rows across 7 inputs (input 6 intentionally unused):
        // - col 0: Atoms::One with unit coefs
        // - col 1: Atoms::One with zero & negative coefs
        // - col 2: Atoms::Stretches (2 stretches of length 12 >= MIN_STRETCH)
        // - col 3: Atoms::Each with zero, negative, and fractional coefs
        // - cols 4, 5, 6: plain (3 unit-coef irregular columns -> hits pair + tail loops),
        //   with deliberate duplicate atoms in the same row (including col 4 == col 5 on even rows)
        let n = 24;
        let n_in = 7;
        let c: Vec<f64> = (0..n).map(|i| -0.5 + 0.1 * i as f64).collect();
        let col0 = (vec![0_u32; n], vec![1.0; n]);
        let col1 = (
            vec![1_u32; n],
            (0..n)
                .map(|i| match i % 3 {
                    0 => 0.0,
                    1 => -2.5,
                    _ => 1.25,
                })
                .collect(),
        );
        let col2 = (
            (0..n).map(|i| if i < 12 { 2 } else { 3 }).collect(),
            vec![1.0; n],
        );
        let col3 = (
            (0_u32..24).map(|i| i % 5).collect(),
            (0..n)
                .map(|i| {
                    if i % 4 == 0 {
                        0.0
                    } else {
                        -1.5 + 0.3 * i as f64
                    }
                })
                .collect(),
        );
        let col4 = ((0_u32..24).map(|i| i % 5).collect(), vec![1.0; n]);
        let col5 = (
            (0_u32..24)
                .map(|i| if i % 2 == 0 { i % 5 } else { (i + 2) % 6 })
                .collect(),
            vec![1.0; n],
        );
        let col6 = ((0_u32..24).map(|i| (i * 3) % 6).collect(), vec![1.0; n]);
        let cols = vec![col0, col1, col2, col3, col4, col5, col6];

        let sr = SparseRows::new(n_in, c.clone(), cols.clone());
        assert_eq!(sr.plain.len(), 3);
        assert!(
            sr.columns
                .iter()
                .any(|col| matches!(col.atoms, Atoms::Stretches(_)))
        );
        assert!(
            sr.columns
                .iter()
                .any(|col| matches!(col.atoms, Atoms::Each(_)))
        );

        let x = [0.7, -1.3, 2.1, -0.4, 0.9, -1.8, 42.0];
        let g: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7 - 2.0).cos()).collect();

        // Naive reference forward and VJP.
        let mut ref_out = c.clone();
        let mut ref_gin = vec![0.25_f64; n_in];
        for (atoms, coefs) in &cols {
            for i in 0..n {
                ref_out[i] += coefs[i] * x[atoms[i] as usize];
                ref_gin[atoms[i] as usize] += coefs[i] * g[i];
            }
        }

        let mut out = vec![0.0; n];
        sr.forward(&x, &mut out);
        for i in 0..n {
            assert!(
                (out[i] - ref_out[i]).abs() < 1e-13,
                "row {i}: {} vs {}",
                out[i],
                ref_out[i]
            );
        }

        // Verify vjp accumulates onto pre-existing g_in and leaves unused input 6 untouched.
        let mut g_in = vec![0.25_f64; n_in];
        sr.vjp(&g, &mut g_in);
        for p in 0..n_in {
            assert!(
                (g_in[p] - ref_gin[p]).abs() < 1e-12,
                "input {p}: {} vs {}",
                g_in[p],
                ref_gin[p]
            );
        }
        assert_eq!(g_in[6].to_bits(), 0.25_f64.to_bits());

        // Central finite-difference verification of g' * forward(x).
        let dot = |x_pt: &[f64]| -> f64 {
            let mut y = vec![0.0; n];
            sr.forward(x_pt, &mut y);
            y.iter().zip(&g).map(|(a, b)| a * b).sum()
        };
        let mut vjp_only = vec![0.0; n_in];
        sr.vjp(&g, &mut vjp_only);
        let h = 1e-5;
        for p in 0..n_in {
            let mut xp = x;
            let mut xm = x;
            xp[p] += h;
            xm[p] -= h;
            let fd = (dot(&xp) - dot(&xm)) / (2.0 * h);
            assert!(
                (vjp_only[p] - fd).abs() < 1e-8,
                "fd input {p}: {} vs {fd}",
                vjp_only[p]
            );
        }
    }

    #[test]
    fn nan_and_inf_propagate_in_forward_and_vjp() {
        let n = 16;
        let c = vec![0.0; n];
        let atoms_stretch: Vec<u32> = (0..n).map(|i| u32::from(i >= 8)).collect();
        let atoms_each: Vec<u32> = (0_u32..16).map(|i| i % 4).collect();
        let coefs_each: Vec<f64> = (0..n).map(|i| if i == 0 { 0.0 } else { 2.0 }).collect();
        let sr = SparseRows::new(
            4,
            c,
            vec![
                (atoms_stretch, vec![1.0; n]),
                (atoms_each, coefs_each),
                ((0_u32..16).map(|i| i % 4).collect(), vec![1.0; n]),
            ],
        );

        // Inf in input 0: row 0 has 0.0 * inf -> NaN; other rows reading input 0 -> +inf;
        // rows 9..16 not reading input 0 remain finite.
        let mut out = vec![0.0; n];
        sr.forward(&[f64::INFINITY, 1.0, 2.0, 3.0], &mut out);
        assert!(out[0].is_nan());
        assert_eq!(out[1], f64::INFINITY);
        assert!(out[9].is_finite());

        // NaN in input 3 reaches only rows with i % 4 == 3.
        sr.forward(&[1.0, 2.0, 3.0, f64::NAN], &mut out);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v.is_nan(), i % 4 == 3, "row {i}: {v}");
        }

        // Inf / NaN in reverse adjoint g propagate only to inputs read by those rows.
        let mut g = vec![1.0; n];
        g[9] = f64::NAN; // reads input 1 (stretch, each, plain)
        let mut g_in = vec![0.0; 4];
        sr.vjp(&g, &mut g_in);
        assert!(g_in[1].is_nan());
        assert!(g_in[0].is_finite());
        assert!(g_in[2].is_finite());
        assert!(g_in[3].is_finite());
    }

    #[test]
    fn weighted_stretches_and_zero_offset_init_match_reference_across_sizes() {
        for &(n, n_in) in &[(2, 2), (3, 3), (4, 4), (64, 8), (1000, 32)] {
            for zero_c in [true, false] {
                let c: Vec<f64> = if zero_c {
                    vec![0.0; n]
                } else {
                    (0..n).map(|i| -0.3 + 0.01 * (i as f64)).collect()
                };
                let col_unsorted: Vec<u32> = (0..n)
                    .map(|i| u32::try_from((i * 37 + 13) % n_in).unwrap())
                    .collect();
                let col_w_atoms: Vec<u32> = (0..n)
                    .map(|i| u32::try_from(((i * n_in) / n.max(1)).min(n_in - 1)).unwrap())
                    .collect();
                let col_w_coefs: Vec<f64> =
                    (0..n).map(|i| -1.2 + 0.07 * ((i % 23) as f64)).collect();
                let cols = vec![
                    (col_unsorted.clone(), vec![1.0; n]),
                    (col_w_atoms.clone(), col_w_coefs.clone()),
                ];
                let sr = SparseRows::new(n_in, c.clone(), cols.clone());
                let x: Vec<f64> = (0..n_in).map(|i| ((i as f64) * 0.73).sin()).collect();
                let g: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).cos()).collect();
                let mut ref_out = c.clone();
                let mut ref_gin = vec![0.0; n_in];
                for (atoms, coefs) in &cols {
                    for i in 0..n {
                        ref_out[i] += coefs[i] * x[atoms[i] as usize];
                        ref_gin[atoms[i] as usize] += coefs[i] * g[i];
                    }
                }
                let mut out = vec![0.0; n];
                sr.forward(&x, &mut out);
                for i in 0..n {
                    assert!(
                        (out[i] - ref_out[i]).abs() < 1e-13 * ref_out[i].abs().max(1.0),
                        "n={n} zero_c={zero_c} row {i}: {} vs {}",
                        out[i],
                        ref_out[i]
                    );
                }
                let mut g_in = vec![0.0; n_in];
                sr.vjp(&g, &mut g_in);
                for j in 0..n_in {
                    assert!(
                        (g_in[j] - ref_gin[j]).abs() < 1e-12 * ref_gin[j].abs().max(1.0),
                        "n={n} zero_c={zero_c} grad {j}: {} vs {}",
                        g_in[j],
                        ref_gin[j]
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_rows_mix_fingerprint_covers_n_out_and_offset_option() {
        let fp = |sr: &SparseRows| {
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            sr.mix_fingerprint(&mut h);
            h
        };
        // Different `n_out` with zero offsets (`c: None`) and empty columns MUST produce distinct fingerprints.
        let sr_empty_2 = SparseRows::new(4, vec![0.0; 2], Vec::new());
        let sr_empty_3 = SparseRows::new(4, vec![0.0; 3], Vec::new());
        assert_ne!(
            fp(&sr_empty_2),
            fp(&sr_empty_3),
            "SparseRows::mix_fingerprint must hash n_out"
        );

        // `c: None` (+0.0 elided) vs `c: Some([-0.0, 0.0])` MUST produce distinct fingerprints.
        let cols = vec![(vec![0_u32, 1_u32], vec![1.0, 1.0])];
        let sr_none = SparseRows::new(4, vec![0.0, 0.0], cols.clone());
        let sr_some = SparseRows::new(4, vec![-0.0, 0.0], cols);
        assert_ne!(
            fp(&sr_none),
            fp(&sr_some),
            "SparseRows::mix_fingerprint must encode Option tag for c"
        );
    }
}
