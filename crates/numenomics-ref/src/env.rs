//! Runtime data and parameter environments for `numenomics-ref`.

use std::collections::BTreeMap;

/// Data values bound to a [`numenomics_model::Model`]'s `Dim`s and `VarKind::Data` variables.
#[derive(Debug, Clone, Default)]
pub struct DataEnv {
    /// Concrete sizes for dynamic dimensions (by dimension name).
    pub dim_sizes: BTreeMap<String, usize>,
    /// Real-valued data arrays (row-major flattened) keyed by variable name.
    pub reals: BTreeMap<String, Vec<f64>>,
    /// Integer / index-map data arrays (row-major flattened) keyed by variable name.
    pub ints: BTreeMap<String, Vec<i64>>,
}

impl DataEnv {
    /// Creates an empty data environment.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::new(),
            ints: BTreeMap::new(),
        }
    }

    /// Binds a named dimension size.
    #[must_use]
    pub fn with_dim(mut self, name: impl Into<String>, size: usize) -> Self {
        self.dim_sizes.insert(name.into(), size);
        self
    }

    /// Binds a real scalar or row-major tensor data variable.
    #[must_use]
    pub fn with_reals(mut self, name: impl Into<String>, values: Vec<f64>) -> Self {
        self.reals.insert(name.into(), values);
        self
    }

    /// Binds a scalar real data variable.
    #[must_use]
    pub fn with_real(mut self, name: impl Into<String>, value: f64) -> Self {
        self.reals.insert(name.into(), vec![value]);
        self
    }

    /// Binds an integer / index-map data variable (`0`-based validated indices).
    #[must_use]
    pub fn with_ints(mut self, name: impl Into<String>, values: Vec<i64>) -> Self {
        self.ints.insert(name.into(), values);
        self
    }

    /// Binds a `usize` index-map data variable (`0`-based validated indices).
    #[must_use]
    #[allow(clippy::cast_possible_wrap)]
    pub fn with_indices(mut self, name: impl Into<String>, indices: &[usize]) -> Self {
        self.ints
            .insert(name.into(), indices.iter().map(|&i| i as i64).collect());
        self
    }

    /// Binds a boolean data variable (stored as `0`/`1` integers for compatibility).
    #[must_use]
    pub fn with_bools(mut self, name: impl Into<String>, values: &[bool]) -> Self {
        self.ints
            .insert(name.into(), values.iter().map(|&b| i64::from(b)).collect());
        self
    }

    /// Binds a scalar boolean data variable.
    #[must_use]
    pub fn with_bool(mut self, name: impl Into<String>, value: bool) -> Self {
        self.ints.insert(name.into(), vec![i64::from(value)]);
        self
    }
}

/// Constrained parameter point (continuous + optional discrete `Finite` assignments).
#[derive(Debug, Clone, Default)]
pub struct ParamEnv {
    /// Continuous parameter values (row-major flattened) keyed by variable name.
    pub reals: BTreeMap<String, Vec<f64>>,
    /// Discrete `Finite(dim)` latent assignments (`0..K-1`) keyed by variable name.
    pub discrete: BTreeMap<String, Vec<usize>>,
}

impl ParamEnv {
    /// Creates an empty parameter environment.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reals: BTreeMap::new(),
            discrete: BTreeMap::new(),
        }
    }

    /// Inserts a scalar continuous parameter.
    #[must_use]
    pub fn with_real(mut self, name: impl Into<String>, value: f64) -> Self {
        self.reals.insert(name.into(), vec![value]);
        self
    }

    /// Inserts a vector/tensor continuous parameter (row-major flattened).
    #[must_use]
    pub fn with_reals(mut self, name: impl Into<String>, values: Vec<f64>) -> Self {
        self.reals.insert(name.into(), values);
        self
    }

    /// Inserts a discrete `Finite(dim)` latent assignment.
    #[must_use]
    pub fn with_discrete(mut self, name: impl Into<String>, values: Vec<usize>) -> Self {
        self.discrete.insert(name.into(), values);
        self
    }
}
