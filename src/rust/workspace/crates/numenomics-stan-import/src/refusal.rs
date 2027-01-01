//! A refusal before it is attached to a source line.

use crate::StanImportError;

/// Why a construct has no faithful `.num` form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) construct: String,
    pub(crate) hint: String,
}

impl Refusal {
    pub(crate) fn new(construct: impl Into<String>, hint: impl Into<String>) -> Self {
        Self {
            construct: construct.into(),
            hint: hint.into(),
        }
    }

    pub(crate) fn at(self, line: usize) -> StanImportError {
        StanImportError::Unsupported {
            line,
            construct: self.construct,
            hint: self.hint,
        }
    }
}

pub(crate) fn refuse<T>(
    construct: impl Into<String>,
    hint: impl Into<String>,
) -> Result<T, Refusal> {
    Err(Refusal::new(construct, hint))
}
