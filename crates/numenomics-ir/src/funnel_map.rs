//! A hierarchical non-centering as one program of its input.

use numenomics_core::vmath::Operand;

use crate::graph::{BinOp, UnOp};
use crate::model_graph::{CompiledScalarExpr, StructuralFunnelEdge};
use crate::program::{Index, Program, ProgramBuilder, ProgramScratch, node_id};

/// The change of coordinates `v -> u` of a list of funnel edges,
///
/// ```text
/// u[c] = mu_c(u) + exp(alpha_c phi_c(u)) v[c]     for every child c,
/// u[j] = v[j]                                     otherwise,
/// ```
///
/// with its log-Jacobian and its gradient.
///
/// All edges together are one straight-line program of `v`. Equal subexpressions of different
/// edges are computed once, and equal operations that do not depend on each other run as one
/// vector loop, however the edges are nested. The result equals
/// [`apply_funnel_forward`](crate::apply_funnel_forward) up to rounding.
#[derive(Clone, Debug)]
pub struct FunnelMap {
    program: Program,
    /// Coordinates `c` with an edge, ascending.
    children: Vec<u32>,
    /// Position of `u[c]` for each of `children`.
    values: Index,
    /// The different log-scales and the sum of `alpha` over the edges that share them.
    log_scales: Index,
    weights: Vec<f64>,
}

/// Reusable buffers of [`FunnelMap`].
#[derive(Clone, Debug, Default)]
pub struct FunnelMapScratch(ProgramScratch);

impl FunnelMap {
    /// Compile `edges` over `dim` coordinates; `alpha[i]` belongs to `edges[i]`.
    ///
    /// # Errors
    /// Returns the reason if the edges are no triangular map: a child that is out of range, has
    /// two edges, or is read by its own or an earlier edge. Its log-Jacobian would not be the
    /// sum of the log-scales.
    ///
    /// # Panics
    /// Panics if `alpha` and `edges` differ in length.
    pub fn compile(
        edges: &[StructuralFunnelEdge],
        alpha: &[f64],
        dim: usize,
    ) -> Result<Self, String> {
        assert_eq!(edges.len(), alpha.len());
        let mut b = ProgramBuilder::new(dim, Vec::new());
        let mut u: Vec<u32> = (0..dim).map(|j| b.slot(j)).collect();
        let mut pending = vec![false; dim];
        for e in edges {
            match pending.get_mut(e.child) {
                Some(p) if !*p => *p = true,
                _ => return Err(format!("coordinate {} cannot be a child", e.child)),
            }
        }
        // `(u[c], phi_c, alpha_c)` by child.
        let mut children: Vec<(usize, u32, u32, f64)> = Vec::with_capacity(edges.len());
        for (e, &alpha) in edges.iter().zip(alpha) {
            let mut value = |expr: &CompiledScalarExpr| -> Result<u32, String> {
                let nodes = b.import_with(&expr.tape, |_, s| match pending.get(s) {
                    Some(false) => Ok(u[s]),
                    _ => Err(format!("coordinate {s} is read before it is known")),
                })?;
                Ok(nodes[expr.root as usize])
            };
            let phi = value(&e.log_scale_expr)?;
            let mu = e.loc_expr.as_ref().map(&mut value).transpose()?;
            let k = b.constant(alpha);
            let log_scale = b.bin(BinOp::Mul, phi, k);
            let scale = b.un(UnOp::Exp, log_scale);
            let mut x = b.bin(BinOp::Mul, u[e.child], scale);
            if let Some(mu) = mu {
                x = b.bin(BinOp::Add, mu, x);
            }
            u[e.child] = x;
            pending[e.child] = false;
            children.push((e.child, x, phi, alpha));
        }
        children.sort_unstable_by_key(|c| c.0);
        let mut log_scales: Vec<(u32, f64)> = children.iter().map(|c| (c.2, c.3)).collect();
        log_scales.sort_by_key(|s| s.0);
        log_scales.dedup_by(|x, kept| {
            let same = x.0 == kept.0;
            if same {
                kept.1 += x.1;
            }
            same
        });
        let values = children.iter().map(|c| c.1);
        let roots: Vec<u32> = values.chain(log_scales.iter().map(|s| s.0)).collect();
        let (program, position) = b.finish(&roots);
        let at: Vec<u32> = roots.iter().map(|&r| position[r as usize]).collect();
        let (values, log_scale_at) = at.split_at(children.len());
        Ok(Self {
            program,
            children: children.iter().map(|c| node_id(c.0)).collect(),
            values: Index::new(values),
            log_scales: Index::new(log_scale_at),
            weights: log_scales.into_iter().map(|s| s.1).collect(),
        })
    }

    /// Write `u` for `v`; returns `ln |det du/dv|`.
    ///
    /// # Panics
    /// Panics if `v` or `u` do not have the compiled length.
    pub fn forward(&self, v: &[f64], u: &mut [f64], scratch: &mut FunnelMapScratch) -> f64 {
        let sc = &mut scratch.0;
        self.program.forward(sc, |slots| slots.copy_from_slice(v));
        u.copy_from_slice(v);
        let x = self.values.slice(&sc.vals, self.children.len(), &mut sc.ta);
        for (&c, &x) in self.children.iter().zip(x) {
            u[c as usize] = x;
        }
        let phi = self
            .log_scales
            .slice(&sc.vals, self.weights.len(), &mut sc.ta);
        phi.iter().zip(&self.weights).map(|(p, w)| p * w).sum()
    }

    /// Gradient in `v` of `f(u(v)) + ln |det du/dv|` at the point of the last [`Self::forward`]
    /// with this `scratch`, from the gradient `grad_u` of `f`.
    ///
    /// # Panics
    /// Panics if `grad_u` or `grad_v` do not have the compiled length.
    pub fn pull_back(&self, grad_u: &[f64], grad_v: &mut [f64], scratch: &mut FunnelMapScratch) {
        let dim = self.program.n_slots();
        assert_eq!((grad_u.len(), grad_v.len()), (dim, dim));
        let sc = &mut scratch.0;
        self.program.clear_adjoints(sc);
        // A child's own slot is its `v`; its gradient enters at the position of `u`.
        sc.adj[..dim].copy_from_slice(grad_u);
        sc.ta.clear();
        sc.ta
            .extend(self.children.iter().map(|&c| grad_u[c as usize]));
        for &c in &self.children {
            sc.adj[c as usize] = 0.0;
        }
        let one = Operand::Same(1.0);
        self.values.scatter_add(&mut sc.adj, &sc.ta, one);
        self.log_scales.scatter_add(&mut sc.adj, &self.weights, one);
        self.program.reverse(sc);
        grad_v.copy_from_slice(&sc.adj[..dim]);
    }
}
