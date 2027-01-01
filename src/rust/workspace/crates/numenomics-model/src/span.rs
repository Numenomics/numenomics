//! Source span tracking preserved across every IR rewrite pass.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Identifier for a source file or module within a compilation session.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct FileId(pub u32);

/// Byte-offset span `[start, end)` inside a source file.
///
/// Spans are preserved across compiler passes for diagnostics and `explain()`
/// provenance, and are intentionally excluded from canonical IR content hashes
/// so that semantically identical models from `.num`, R, and Python produce
/// byte-identical hashes.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct SourceSpan {
    /// Owning source file identifier.
    pub file_id: FileId,
    /// Inclusive byte offset start.
    pub start: u32,
    /// Exclusive byte offset end.
    pub end: u32,
}

impl SourceSpan {
    /// Synthetic span for programmatically constructed IR nodes.
    pub const SYNTHETIC: Self = Self {
        file_id: FileId(0),
        start: 0,
        end: 0,
    };

    /// Creates a new byte-offset span.
    #[must_use]
    pub const fn new(file_id: FileId, start: u32, end: u32) -> Self {
        Self {
            file_id,
            start,
            end,
        }
    }

    /// Returns the hull covering `self` and `other` when both are in the same file.
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        if self.file_id.0 == other.file_id.0 {
            let start = if self.start < other.start {
                self.start
            } else {
                other.start
            };
            let end = if self.end > other.end {
                self.end
            } else {
                other.end
            };
            Self {
                file_id: self.file_id,
                start,
                end,
            }
        } else {
            self
        }
    }

    /// Returns `true` if this is the zero-length synthetic span.
    #[must_use]
    pub const fn is_synthetic(self) -> bool {
        self.file_id.0 == 0 && self.start == 0 && self.end == 0
    }
}

impl fmt::Display for SourceSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "file#{}:{}..{}", self.file_id.0, self.start, self.end)
    }
}

/// Union of source spans retained when a rewrite merges multiple IR nodes.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SpanSet {
    spans: Vec<SourceSpan>,
}

impl SpanSet {
    /// Creates an empty span set.
    #[must_use]
    pub const fn new() -> Self {
        Self { spans: Vec::new() }
    }

    /// Creates a span set containing a single span.
    #[must_use]
    pub fn single(span: SourceSpan) -> Self {
        Self { spans: vec![span] }
    }

    /// Inserts a span into the set, keeping spans sorted and deduplicated.
    pub fn insert(&mut self, span: SourceSpan) {
        if let Err(idx) = self.spans.binary_search(&span) {
            self.spans.insert(idx, span);
        }
    }

    /// Unions `other` into `self`.
    pub fn union_with(&mut self, other: &Self) {
        for &span in &other.spans {
            self.insert(span);
        }
    }

    /// Returns all tracked spans in sorted order.
    #[must_use]
    pub fn as_slice(&self) -> &[SourceSpan] {
        &self.spans
    }
}
