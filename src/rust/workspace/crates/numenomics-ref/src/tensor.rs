//! Simple, self-contained named-dimension tensor representation for the Reference Interpreter.

use numenomics_model::{DimId, FaultKind, Outcome, ReduceOp, SourceSpan, combine_dims_nary};
use std::collections::BTreeMap;

/// Scalar runtime value in the Reference Interpreter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scalar {
    /// Real number (`f64`).
    Real(f64),
    /// Signed integer (also used for `Index(dim)` and `Finite(dim)`).
    Int(i64),
    /// Boolean value.
    Bool(bool),
}

impl Scalar {
    /// Converts `Real` or `Int` into `f64`, or returns a domain fault for `Bool`.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if `self` is `Scalar::Bool`.
    #[allow(clippy::cast_precision_loss)]
    pub fn as_f64(self, site: SourceSpan) -> Result<f64, Outcome> {
        match self {
            Self::Real(v) => Ok(v),
            Self::Int(i) => Ok(i as f64),
            Self::Bool(_) => Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: "expected numeric value, found Bool".into(),
            }),
        }
    }

    /// Extracts an integer value.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if `self` is not `Scalar::Int`.
    pub fn as_i64(self, site: SourceSpan) -> Result<i64, Outcome> {
        match self {
            Self::Int(i) => Ok(i),
            _ => Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!("expected integer value, found {self:?}"),
            }),
        }
    }

    /// Extracts a boolean value.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if `self` is not `Scalar::Bool`.
    pub fn as_bool(self, site: SourceSpan) -> Result<bool, Outcome> {
        match self {
            Self::Bool(b) => Ok(b),
            _ => Err(Outcome::Fault {
                site,
                kind: FaultKind::DomainError,
                message: format!("expected Bool value, found {self:?}"),
            }),
        }
    }
}

/// Row-major named-dimension tensor used exclusively inside `numenomics-ref`.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// Named dimension IDs matching `shape` axis-by-axis.
    pub dims: Vec<DimId>,
    /// Concrete axis lengths.
    pub shape: Vec<usize>,
    /// Row-major flattened elements.
    pub data: Vec<Scalar>,
}

impl Tensor {
    /// Constructs a 0-dimensional scalar tensor.
    #[must_use]
    pub fn scalar(val: Scalar) -> Self {
        Self {
            dims: Vec::new(),
            shape: Vec::new(),
            data: vec![val],
        }
    }

    /// Constructs a real-valued tensor.
    #[must_use]
    pub fn from_f64(dims: Vec<DimId>, shape: Vec<usize>, values: &[f64]) -> Self {
        Self {
            dims,
            shape,
            data: values.iter().copied().map(Scalar::Real).collect(),
        }
    }

    /// Constructs an integer-valued tensor.
    #[must_use]
    pub fn from_i64(dims: Vec<DimId>, shape: Vec<usize>, values: &[i64]) -> Self {
        Self {
            dims,
            shape,
            data: values.iter().copied().map(Scalar::Int).collect(),
        }
    }

    /// Returns `true` if this tensor is a 0D scalar.
    #[must_use]
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Extracts the single scalar value from a 0D tensor.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if `self` is not a 0-dimensional scalar tensor.
    pub fn to_scalar(&self, site: SourceSpan) -> Result<Scalar, Outcome> {
        if self.data.len() == 1 && self.dims.is_empty() {
            Ok(self.data[0])
        } else {
            Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!("expected scalar tensor, got shape {:?}", self.shape),
            })
        }
    }

    /// Extracts all elements as `Vec<f64>`.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if any element cannot be converted to `f64`.
    pub fn to_f64_vec(&self, site: SourceSpan) -> Result<Vec<f64>, Outcome> {
        let mut out = Vec::with_capacity(self.data.len());
        for &s in &self.data {
            out.push(s.as_f64(site)?);
        }
        Ok(out)
    }

    /// Computes row-major strides for `self.shape`.
    #[must_use]
    pub fn strides(&self) -> Vec<usize> {
        compute_strides(&self.shape)
    }

    /// Broadcasts `self` to `(out_dims, out_shape)` under strict order-preserving `DimId`
    /// subsequence alignment.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if `self.dims` is not compatible with `(out_dims, out_shape)`.
    pub fn broadcast_to(
        &self,
        out_dims: &[DimId],
        out_shape: &[usize],
        site: SourceSpan,
    ) -> Result<Self, Outcome> {
        if self.dims == out_dims {
            if self.shape != out_shape {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!("shape mismatch {:?} vs {out_shape:?}", self.shape),
                });
            }
            return Ok(self.clone());
        }
        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        if self.is_scalar() {
            return Ok(Self {
                dims: out_dims.to_vec(),
                shape: out_shape.to_vec(),
                data: vec![self.data[0]; total],
            });
        }
        let axis_map = axis_positions(&self.dims, out_dims, site)?;
        let out_strides = compute_strides(out_shape);
        let src_strides = self.strides();
        let mut out_data = Vec::with_capacity(total);
        for flat in 0..total {
            let coords = unflatten(flat, &out_strides, out_shape);
            let mut src_flat = 0;
            for (si, &out_ax) in axis_map.iter().enumerate() {
                src_flat += coords[out_ax] * src_strides[si];
            }
            out_data.push(self.data[src_flat]);
        }
        Ok(Self {
            dims: out_dims.to_vec(),
            shape: out_shape.to_vec(),
            data: out_data,
        })
    }

    /// Explicitly broadcasts `self` along a new dimension `dim` of size `len`.
    #[must_use]
    pub fn expand(&self, dim: DimId, len: usize) -> Self {
        if self.dims.contains(&dim) {
            return self.clone();
        }
        let mut new_dims = self.dims.clone();
        new_dims.push(dim);
        let mut new_shape = self.shape.clone();
        new_shape.push(len);
        let mut data = Vec::with_capacity(self.data.len() * len);
        for &val in &self.data {
            for _ in 0..len {
                data.push(val);
            }
        }
        Self {
            dims: new_dims,
            shape: new_shape,
            data,
        }
    }

    /// Gathers along the `axis`-th occurrence of `dim` using `index`.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if `dim` is missing or any index is out of bounds.
    pub fn gather(
        &self,
        dim: DimId,
        axis: usize,
        index: &Self,
        site: SourceSpan,
    ) -> Result<Self, Outcome> {
        let positions: Vec<usize> = self
            .dims
            .iter()
            .enumerate()
            .filter_map(|(pos, &d)| (d == dim).then_some(pos))
            .collect();
        let Some(&remove_pos) = positions.get(axis) else {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "tensor dims {:?} lack dim {dim:?} occurrence {axis}",
                    self.dims
                ),
            });
        };
        let axis_len = self.shape[remove_pos];

        let mut out_dims = Vec::with_capacity(self.dims.len() - 1 + index.dims.len());
        out_dims.extend_from_slice(&self.dims[..remove_pos]);
        out_dims.extend_from_slice(&index.dims);
        out_dims.extend_from_slice(&self.dims[remove_pos + 1..]);

        let mut out_shape = Vec::with_capacity(out_dims.len());
        out_shape.extend_from_slice(&self.shape[..remove_pos]);
        out_shape.extend_from_slice(&index.shape);
        out_shape.extend_from_slice(&self.shape[remove_pos + 1..]);

        let total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let src_strides = self.strides();
        let idx_strides = index.strides();
        let out_strides = compute_strides(&out_shape);
        let idx_rank = index.dims.len();

        let mut out_data = Vec::with_capacity(total);
        for flat in 0..total {
            let coords = unflatten(flat, &out_strides, &out_shape);
            let idx_coords = &coords[remove_pos..remove_pos + idx_rank];
            let idx_flat = flatten(idx_coords, &idx_strides);
            let raw_idx = index.data[idx_flat].as_i64(site)?;
            if raw_idx < 0 || usize::try_from(raw_idx).is_err_and(|_| true) {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::IndexOutOfBounds,
                    message: format!("negative index {raw_idx} for dim {dim:?}"),
                });
            }
            #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
            let g_idx = raw_idx as usize;
            if g_idx >= axis_len {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::IndexOutOfBounds,
                    message: format!(
                        "index {g_idx} out of bounds for dim {dim:?} (len {axis_len})"
                    ),
                });
            }

            let mut src_flat = g_idx * src_strides[remove_pos];
            for r in 0..remove_pos {
                src_flat += coords[r] * src_strides[r];
            }
            for r in (remove_pos + 1)..self.dims.len() {
                src_flat += coords[r - 1 + idx_rank] * src_strides[r];
            }
            out_data.push(self.data[src_flat]);
        }

        Ok(Self {
            dims: out_dims,
            shape: out_shape,
            data: out_data,
        })
    }

    /// Applies an elementwise binary function aligning strictly by `DimId` identity.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if dimensions are incompatible or `f` faults.
    pub fn zip_map<F>(lhs: &Self, rhs: &Self, site: SourceSpan, mut f: F) -> Result<Self, Outcome>
    where
        F: FnMut(Scalar, Scalar) -> Result<Scalar, Outcome>,
    {
        // Fast path: identical dim lists
        if lhs.dims == rhs.dims {
            if lhs.shape != rhs.shape {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!("shape mismatch {:?} vs {:?}", lhs.shape, rhs.shape),
                });
            }
            let mut out = Vec::with_capacity(lhs.data.len());
            for (&a, &b) in lhs.data.iter().zip(&rhs.data) {
                out.push(f(a, b)?);
            }
            return Ok(Self {
                dims: lhs.dims.clone(),
                shape: lhs.shape.clone(),
                data: out,
            });
        }

        // Scalar fast paths
        if lhs.is_scalar() {
            let a = lhs.data[0];
            let mut out = Vec::with_capacity(rhs.data.len());
            for &b in &rhs.data {
                out.push(f(a, b)?);
            }
            return Ok(Self {
                dims: rhs.dims.clone(),
                shape: rhs.shape.clone(),
                data: out,
            });
        }
        if rhs.is_scalar() {
            let b = rhs.data[0];
            let mut out = Vec::with_capacity(lhs.data.len());
            for &a in &lhs.data {
                out.push(f(a, b)?);
            }
            return Ok(Self {
                dims: lhs.dims.clone(),
                shape: lhs.shape.clone(),
                data: out,
            });
        }

        // Strict order-preserving DimId-identity subsequence broadcast (matches Pass 0).
        let (out_dims, out_shape) =
            combine_broadcast_dims(&lhs.dims, &lhs.shape, &rhs.dims, &rhs.shape, site)?;

        let out_strides = compute_strides(&out_shape);
        let lhs_strides = lhs.strides();
        let rhs_strides = rhs.strides();
        let lhs_axis_map = axis_positions(&lhs.dims, &out_dims, site)?;
        let rhs_axis_map = axis_positions(&rhs.dims, &out_dims, site)?;

        let total: usize = out_shape.iter().product();
        let mut out_data = Vec::with_capacity(total);
        for flat in 0..total {
            let coords = unflatten(flat, &out_strides, &out_shape);
            let mut l_flat = 0;
            for (li, &out_axis) in lhs_axis_map.iter().enumerate() {
                l_flat += coords[out_axis] * lhs_strides[li];
            }
            let mut r_flat = 0;
            for (ri, &out_axis) in rhs_axis_map.iter().enumerate() {
                r_flat += coords[out_axis] * rhs_strides[ri];
            }
            out_data.push(f(lhs.data[l_flat], rhs.data[r_flat])?);
        }

        Ok(Self {
            dims: out_dims,
            shape: out_shape,
            data: out_data,
        })
    }

    /// Reduces `self` along the named `reduce_dims`.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if any dimension in `reduce_dims` is missing or the reduction is non-finite.
    pub fn reduce(
        &self,
        op: ReduceOp,
        reduce_dims: &[DimId],
        site: SourceSpan,
    ) -> Result<Self, Outcome> {
        self.reduce_with_opts(op, reduce_dims, site, false)
    }

    /// Reduces `self` along the named `reduce_dims`, optionally allowing exact `-inf`
    /// propagation from `-inf` inputs during `emit` evaluation.
    ///
    /// # Errors
    /// Returns [`Outcome::Fault`] if any dimension in `reduce_dims` is missing or the reduction is non-finite.
    pub(crate) fn reduce_with_opts(
        &self,
        op: ReduceOp,
        reduce_dims: &[DimId],
        site: SourceSpan,
        allow_log_zero: bool,
    ) -> Result<Self, Outcome> {
        let mut out_dims = Vec::new();
        let mut out_shape = Vec::new();
        let mut keep_axes = Vec::new();
        let mut red_axes = Vec::new();
        let mut red_remaining: Vec<DimId> = reduce_dims.to_vec();

        for (ax, (&d, &len)) in self.dims.iter().zip(&self.shape).enumerate() {
            if let Some(pos) = red_remaining.iter().position(|&rd| rd == d) {
                red_remaining.remove(pos);
                red_axes.push((ax, len));
            } else {
                keep_axes.push(ax);
                out_dims.push(d);
                out_shape.push(len);
            }
        }
        if !red_remaining.is_empty() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "cannot reduce dims {red_remaining:?} missing from {:?}",
                    self.dims
                ),
            });
        }

        let out_total: usize = out_shape
            .iter()
            .product::<usize>()
            .max(usize::from(out_shape.is_empty()));
        let red_shape: Vec<usize> = red_axes.iter().map(|&(_, l)| l).collect();
        let red_total: usize = red_shape
            .iter()
            .product::<usize>()
            .max(usize::from(red_shape.is_empty()));
        let out_strides = compute_strides(&out_shape);
        let red_strides = compute_strides(&red_shape);
        let src_strides = self.strides();

        let mut out_data = Vec::with_capacity(out_total);
        for o_flat in 0..out_total {
            let o_coords = unflatten(o_flat, &out_strides, &out_shape);
            let mut vals = Vec::with_capacity(red_total);
            for r_flat in 0..red_total {
                let r_coords = unflatten(r_flat, &red_strides, &red_shape);
                let mut src_flat = 0;
                for (&ax, &c) in keep_axes.iter().zip(&o_coords) {
                    src_flat += c * src_strides[ax];
                }
                for (&(ax, _), &c) in red_axes.iter().zip(&r_coords) {
                    src_flat += c * src_strides[ax];
                }
                vals.push(self.data[src_flat].as_f64(site)?);
            }
            let acc = reduce_slice_with_opts(op, &vals, site, allow_log_zero)?;
            out_data.push(Scalar::Real(acc));
        }

        Ok(Self {
            dims: out_dims,
            shape: out_shape,
            data: out_data,
        })
    }
}

/// Evaluates an Einstein tensor contraction `inputs -> output` strictly by `DimId` identity.
///
/// # Errors
/// Returns [`Outcome::Fault`] on label/dimension mismatches or non-finite contraction results.
pub fn eval_contract(
    inputs: &[(&Tensor, &[u8])],
    output: &[u8],
    site: SourceSpan,
) -> Result<Tensor, Outcome> {
    let mut label_info: BTreeMap<u8, (DimId, usize)> = BTreeMap::new();
    for (tensor, labels) in inputs {
        if tensor.dims.len() != labels.len() {
            return Err(Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!(
                    "contract operand rank {} != label count {}",
                    tensor.dims.len(),
                    labels.len()
                ),
            });
        }
        for ((&lbl, &dim), &len) in labels.iter().zip(&tensor.dims).zip(&tensor.shape) {
            if let Some(&(prev_dim, prev_len)) = label_info.get(&lbl) {
                if prev_dim != dim || prev_len != len {
                    return Err(Outcome::Fault {
                        site,
                        kind: FaultKind::DimensionMismatch,
                        message: format!(
                            "contract label {lbl} mismatched ({prev_dim:?}/{prev_len} vs {dim:?}/{len})"
                        ),
                    });
                }
            } else {
                label_info.insert(lbl, (dim, len));
            }
        }
    }

    let mut out_dims = Vec::with_capacity(output.len());
    let mut out_shape = Vec::with_capacity(output.len());
    for &lbl in output {
        let &(dim, len) = label_info.get(&lbl).ok_or_else(|| Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: format!("contract output label {lbl} not in inputs"),
        })?;
        out_dims.push(dim);
        out_shape.push(len);
    }

    let contract_labels: Vec<(u8, usize)> = label_info
        .iter()
        .filter(|(lbl, _)| !output.contains(lbl))
        .map(|(&lbl, &(_, len))| (lbl, len))
        .collect();
    let contract_shape: Vec<usize> = contract_labels.iter().map(|&(_, l)| l).collect();

    let out_total: usize = out_shape
        .iter()
        .product::<usize>()
        .max(usize::from(out_shape.is_empty()));
    let contract_total: usize = contract_shape
        .iter()
        .product::<usize>()
        .max(usize::from(contract_shape.is_empty()));
    let out_strides = compute_strides(&out_shape);
    let contract_strides = compute_strides(&contract_shape);

    let in_strides: Vec<Vec<usize>> = inputs.iter().map(|(t, _)| t.strides()).collect();
    let mut out_data = Vec::with_capacity(out_total);

    let mut label_vals: BTreeMap<u8, usize> = BTreeMap::new();
    for o_flat in 0..out_total {
        let o_coords = unflatten(o_flat, &out_strides, &out_shape);
        let mut sum = 0.0_f64;
        for c_flat in 0..contract_total {
            let c_coords = unflatten(c_flat, &contract_strides, &contract_shape);
            label_vals.clear();
            for (&lbl, &c) in output.iter().zip(&o_coords) {
                label_vals.insert(lbl, c);
            }
            for (&(lbl, _), &c) in contract_labels.iter().zip(&c_coords) {
                label_vals.insert(lbl, c);
            }
            let mut prod = 1.0_f64;
            for ((tensor, labels), strides) in inputs.iter().zip(&in_strides) {
                let mut idx = 0;
                for (&lbl, &st) in labels.iter().zip(strides) {
                    idx += label_vals[&lbl] * st;
                }
                prod *= tensor.data[idx].as_f64(site)?;
            }
            sum += prod;
        }
        if !sum.is_finite() {
            return Err(Outcome::Fault {
                site,
                kind: if sum.is_nan() {
                    FaultKind::NaN
                } else {
                    FaultKind::Infinity
                },
                message: "non-finite value produced in Contract".into(),
            });
        }
        out_data.push(Scalar::Real(sum));
    }

    Ok(Tensor {
        dims: out_dims,
        shape: out_shape,
        data: out_data,
    })
}

fn reduce_slice_with_opts(
    op: ReduceOp,
    vals: &[f64],
    site: SourceSpan,
    allow_log_zero: bool,
) -> Result<f64, Outcome> {
    if vals.is_empty() {
        return Err(Outcome::Fault {
            site,
            kind: FaultKind::DomainError,
            message: "reduction over empty dimension".into(),
        });
    }
    let res = match op {
        ReduceOp::Sum => vals.iter().copied().sum(),
        ReduceOp::Prod => vals.iter().copied().product(),
        ReduceOp::Mean => {
            #[allow(clippy::cast_precision_loss)]
            let n = vals.len() as f64;
            vals.iter().copied().sum::<f64>() / n
        }
        ReduceOp::Max => vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ReduceOp::Min => vals.iter().copied().fold(f64::INFINITY, f64::min),
        ReduceOp::LogSumExp => crate::math::log_sum_exp(vals),
    };
    let propagated_log_zero = allow_log_zero
        && res == f64::NEG_INFINITY
        && matches!(
            op,
            ReduceOp::Sum | ReduceOp::Min | ReduceOp::Max | ReduceOp::LogSumExp
        )
        && vals.contains(&f64::NEG_INFINITY);
    if !res.is_finite() && !propagated_log_zero {
        return Err(Outcome::Fault {
            site,
            kind: if res.is_nan() {
                FaultKind::NaN
            } else {
                FaultKind::Infinity
            },
            message: format!("non-finite result in reduction {op:?}"),
        });
    }
    Ok(res)
}

/// Combines two tensor dimension layouts under strict order-preserving `DimId` subsequence
/// broadcasting (matching Pass 0 `combine_dims_strict`).
///
/// # Errors
/// Returns [`Outcome::Fault`] on shape mismatch, repeated-axis broadcast, transposed axes,
/// out-of-order subsets, or disjoint dims.
pub(crate) fn combine_broadcast_dims(
    lhs_dims: &[DimId],
    lhs_shape: &[usize],
    rhs_dims: &[DimId],
    rhs_shape: &[usize],
    site: SourceSpan,
) -> Result<(Vec<DimId>, Vec<usize>), Outcome> {
    combine_broadcast_dims_nary(&[(lhs_dims, lhs_shape), (rhs_dims, rhs_shape)], site)
}

/// Combines one or more tensor layouts under strict order-preserving `DimId` subsequence
/// broadcasting (matching Pass 0 `combine_dims_nary`).
///
/// # Errors
/// Returns [`Outcome::Fault`] on shape mismatch, repeated-axis broadcast, transposed axes,
/// out-of-order subsets, or disjoint dims.
pub(crate) fn combine_broadcast_dims_nary(
    layouts: &[(&[DimId], &[usize])],
    site: SourceSpan,
) -> Result<(Vec<DimId>, Vec<usize>), Outcome> {
    let dim_lists: Vec<&[DimId]> = layouts.iter().map(|(d, _)| *d).collect();
    let out_dims = combine_dims_nary(&dim_lists).map_err(|message| Outcome::Fault {
        site,
        kind: FaultKind::DimensionMismatch,
        message,
    })?;
    if out_dims.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let out_shape = layouts
        .iter()
        .find(|(d, _)| *d == out_dims.as_slice())
        .map(|(_, s)| s.to_vec())
        .ok_or_else(|| Outcome::Fault {
            site,
            kind: FaultKind::DimensionMismatch,
            message: format!("missing shape for broadcast dims {out_dims:?}"),
        })?;
    for &(dims, shape) in layouts {
        if dims == out_dims.as_slice() {
            if shape != out_shape.as_slice() {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!("shape mismatch {out_shape:?} vs {shape:?}"),
                });
            }
            continue;
        }
        let positions = axis_positions(dims, &out_dims, site)?;
        for (&ss, &pos) in shape.iter().zip(&positions) {
            if out_shape[pos] != ss {
                return Err(Outcome::Fault {
                    site,
                    kind: FaultKind::DimensionMismatch,
                    message: format!(
                        "mismatched size for dim {:?} ({ss} vs {}) in elementwise map",
                        out_dims[pos], out_shape[pos]
                    ),
                });
            }
        }
    }
    Ok((out_dims, out_shape))
}

/// Maps each axis in `sub` to its corresponding axis in `sup` in strict forward order
/// (handling repeated axes identically when `sub == sup` and advancing past each matched axis).
///
/// # Errors
/// Returns [`Outcome::Fault`] if `sub` is not an order-preserving subsequence of `sup`.
pub(crate) fn axis_positions(
    sub: &[DimId],
    sup: &[DimId],
    site: SourceSpan,
) -> Result<Vec<usize>, Outcome> {
    if sub == sup {
        return Ok((0..sub.len()).collect());
    }
    let mut map = Vec::with_capacity(sub.len());
    let mut start = 0usize;
    for &d in sub {
        let rel = sup[start..]
            .iter()
            .position(|&x| x == d)
            .ok_or_else(|| Outcome::Fault {
                site,
                kind: FaultKind::DimensionMismatch,
                message: format!("dim {d:?} not found in order in target dims {sup:?}"),
            })?;
        let pos = start + rel;
        map.push(pos);
        start = pos + 1;
    }
    Ok(map)
}

#[must_use]
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}

#[must_use]
pub fn unflatten(mut flat: usize, strides: &[usize], shape: &[usize]) -> Vec<usize> {
    let mut coords = Vec::with_capacity(shape.len());
    for (&st, &len) in strides.iter().zip(shape) {
        if len == 0 {
            coords.push(0);
        } else {
            coords.push(flat / st);
            flat %= st;
        }
    }
    coords
}

#[must_use]
pub fn flatten(coords: &[usize], strides: &[usize]) -> usize {
    coords.iter().zip(strides).map(|(&c, &s)| c * s).sum()
}
