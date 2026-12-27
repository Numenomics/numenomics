//! Anneal-style verification receipts (`NDJSON` audit output) and Couplet-style
//! assumption ledger reconciliation with `Revised` drift detection.
//!
//! Zero `unsafe`, zero external JSON dependency, pure-Rust FIPS 180-4 SHA-256
//! digests via [`numenomics_model::CanonicalEncoder`] / [`numenomics_model::ContentHash`].

use numenomics_model::CanonicalEncoder;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Schema version tag for [`VerificationReceipt`].
pub const RECEIPT_SCHEMA_VERSION: &str = "numenomics-receipt/v1";

/// Schema version tag for [`AssumptionLedger`].
pub const LEDGER_SCHEMA_VERSION: &str = "numenomics-ledger/v1";

/// One formally proved and replay-verified rewrite recorded in a [`VerificationReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenRewriteEntry {
    /// Canonical rewrite rule identifier (e.g., `logquad.block_diag_eliminate`).
    pub rule: String,
    /// Fully qualified Lean 4 theorem name in `pudding`.
    pub theorem: String,
    /// Hex-encoded SHA-256 digest of the verified `RewriteCertificate`.
    pub cert_digest: String,
    /// Hex-encoded SHA-256 content hash of the pre-rewrite density.
    pub pre_hash: String,
    /// Hex-encoded SHA-256 content hash of the post-rewrite density.
    pub post_hash: String,
}

impl ProvenRewriteEntry {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.rule);
        enc.write_str(&self.theorem);
        enc.write_str(&self.cert_digest);
        enc.write_str(&self.pre_hash);
        enc.write_str(&self.post_hash);
    }
}

/// One trusted assumption (`Evidence::Assumed`) recorded in a [`VerificationReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssumedEntry {
    /// Stable assumption key tracked across compilations in [`AssumptionLedger`].
    pub key: String,
    /// Originating subsystem or authority (e.g., `stan-import`).
    pub by: String,
    /// Human-readable rationale explaining why the assumption is required.
    pub reason: String,
}

impl AssumedEntry {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.key);
        enc.write_str(&self.by);
        enc.write_str(&self.reason);
    }
}

/// One unverified or empirically tested pass step recorded in a [`VerificationReceipt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnverifiedEntry {
    /// Fixed compiler pass index (`0..=7`).
    pub pass: u8,
    /// Rule or pass identifier.
    pub rule: String,
    /// Reason this step is not formally certificate-verified.
    pub reason: String,
}

impl UnverifiedEntry {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_tag(self.pass);
        enc.write_str(&self.rule);
        enc.write_str(&self.reason);
    }
}

/// Tamper-evident verification receipt summarizing proved rewrites, explicit
/// assumptions, and unverified steps for a compiled model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReceipt {
    /// Receipt format version ([`RECEIPT_SCHEMA_VERSION`]).
    pub schema_version: String,
    /// Human-readable model name.
    pub model_name: String,
    /// Hex-encoded SHA-256 content hash of the originating Level 1 `Model`.
    pub model_hash: String,
    /// Replay-verified rewrites backed by formal Lean 4 theorems.
    pub proven: Vec<ProvenRewriteEntry>,
    /// Explicit assumptions outside the formal proof chain.
    pub assumed: Vec<AssumedEntry>,
    /// Unverified or empirically tested steps.
    pub unverified: Vec<UnverifiedEntry>,
    /// `true` iff every emitted rewrite certificate replayed cleanly.
    pub all_certificates_verified: bool,
    /// Lowercase hex SHA-256 digest binding every canonical field of this receipt.
    pub receipt_digest: String,
}

impl VerificationReceipt {
    /// Constructs a new [`VerificationReceipt`] and computes its deterministic SHA-256 digest.
    #[must_use]
    pub fn new(
        model_name: impl Into<String>,
        model_hash: impl Into<String>,
        proven: Vec<ProvenRewriteEntry>,
        assumed: Vec<AssumedEntry>,
        unverified: Vec<UnverifiedEntry>,
        all_certificates_verified: bool,
    ) -> Self {
        let mut receipt = Self {
            schema_version: RECEIPT_SCHEMA_VERSION.to_string(),
            model_name: model_name.into(),
            model_hash: model_hash.into(),
            proven,
            assumed,
            unverified,
            all_certificates_verified,
            receipt_digest: String::new(),
        };
        receipt.receipt_digest = receipt.compute_digest();
        receipt
    }

    /// Recomputes the canonical lowercase-hex SHA-256 digest over all payload fields.
    #[must_use]
    pub fn compute_digest(&self) -> String {
        let mut enc = CanonicalEncoder::new("numenomics.receipt.v1");
        enc.write_str(&self.schema_version);
        enc.write_str(&self.model_name);
        enc.write_str(&self.model_hash);
        enc.write_slice(&self.proven, |e, entry| entry.encode_canonical(e));
        enc.write_slice(&self.assumed, |e, entry| entry.encode_canonical(e));
        enc.write_slice(&self.unverified, |e, entry| entry.encode_canonical(e));
        enc.write_bool(self.all_certificates_verified);
        enc.finish_hash().to_hex()
    }

    /// Returns `true` iff `self.receipt_digest` matches [`Self::compute_digest`].
    #[must_use]
    pub fn verify_digest(&self) -> bool {
        self.compute_digest() == self.receipt_digest
    }

    /// Serializes this receipt as Tenet-style newline-delimited JSON (`NDJSON`):
    /// one header line followed by one line per `proven`, `assumed`, and
    /// `unverified` record for streaming external audit tools.
    #[must_use]
    pub fn to_ndjson(&self) -> String {
        let mut out = String::new();
        out.push_str(r#"{"kind":"header","schema_version":"#);
        push_json_string(&mut out, &self.schema_version);
        out.push_str(r#","model_name":"#);
        push_json_string(&mut out, &self.model_name);
        out.push_str(r#","model_hash":"#);
        push_json_string(&mut out, &self.model_hash);
        let _ = write!(
            out,
            r#","all_certificates_verified":{},"proven_count":{},"assumed_count":{},"unverified_count":{},"receipt_digest":"#,
            self.all_certificates_verified,
            self.proven.len(),
            self.assumed.len(),
            self.unverified.len()
        );
        push_json_string(&mut out, &self.receipt_digest);
        out.push_str("}\n");

        for entry in &self.proven {
            out.push_str(r#"{"kind":"proven","rule":"#);
            push_json_string(&mut out, &entry.rule);
            out.push_str(r#","theorem":"#);
            push_json_string(&mut out, &entry.theorem);
            out.push_str(r#","cert_digest":"#);
            push_json_string(&mut out, &entry.cert_digest);
            out.push_str(r#","pre_hash":"#);
            push_json_string(&mut out, &entry.pre_hash);
            out.push_str(r#","post_hash":"#);
            push_json_string(&mut out, &entry.post_hash);
            out.push_str("}\n");
        }

        for entry in &self.assumed {
            out.push_str(r#"{"kind":"assumed","key":"#);
            push_json_string(&mut out, &entry.key);
            out.push_str(r#","by":"#);
            push_json_string(&mut out, &entry.by);
            out.push_str(r#","reason":"#);
            push_json_string(&mut out, &entry.reason);
            out.push_str("}\n");
        }

        for entry in &self.unverified {
            let _ = write!(
                out,
                r#"{{"kind":"unverified","pass":{},"rule":"#,
                entry.pass
            );
            push_json_string(&mut out, &entry.rule);
            out.push_str(r#","reason":"#);
            push_json_string(&mut out, &entry.reason);
            out.push_str("}\n");
        }

        out
    }
}

/// Reconciliation state of an assumption entry in [`AssumptionLedger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LedgerStatus {
    /// Previously recorded assumption whose model hash, authority, and reason are unchanged.
    Accepted,
    /// Assumption seen for the first time.
    New,
    /// Previously recorded assumption whose model hash, authority, or reason drifted.
    Revised,
}

/// Tracked assumption record stored inside [`AssumptionLedger`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LedgerEntry {
    /// Stable assumption identifier.
    pub key: String,
    /// Name of the model associated with the latest reconciliation.
    pub model_name: String,
    /// Hex-encoded SHA-256 content hash of the model at the latest reconciliation.
    pub model_hash: String,
    /// Originating subsystem or authority.
    pub by: String,
    /// Human-readable assumption rationale.
    pub reason: String,
    /// Reconciliation status produced by the latest [`AssumptionLedger::reconcile_ledger`] call.
    pub status: LedgerStatus,
}

/// Persistent Couplet-style ledger tracking explicit assumptions across compilations
/// to surface silent drift via [`LedgerStatus::Revised`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssumptionLedger {
    /// Ledger format version ([`LEDGER_SCHEMA_VERSION`]).
    pub schema_version: String,
    /// Assumption entries keyed deterministically by `AssumedEntry::key`.
    pub entries: BTreeMap<String, LedgerEntry>,
}

impl Default for AssumptionLedger {
    fn default() -> Self {
        Self {
            schema_version: LEDGER_SCHEMA_VERSION.to_string(),
            entries: BTreeMap::new(),
        }
    }
}

impl AssumptionLedger {
    /// Creates an empty [`AssumptionLedger`] stamped with [`LEDGER_SCHEMA_VERSION`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Reconciles every [`AssumedEntry`] in `receipt` against this ledger, updating
    /// stored records and returning the reconciled entries in receipt order.
    ///
    /// - Absent key -> inserted with [`LedgerStatus::New`].
    /// - Present key with identical `model_hash`, `by`, and `reason` -> [`LedgerStatus::Accepted`].
    /// - Present key with changed `model_hash`, `by`, or `reason` -> marked
    ///   [`LedgerStatus::Revised`] and updated with the new values.
    pub fn reconcile_ledger(&mut self, receipt: &VerificationReceipt) -> Vec<LedgerEntry> {
        let mut reconciled = Vec::with_capacity(receipt.assumed.len());
        for assumed in &receipt.assumed {
            let updated = if let Some(existing) = self.entries.get_mut(&assumed.key) {
                let unchanged = existing.model_hash == receipt.model_hash
                    && existing.by == assumed.by
                    && existing.reason == assumed.reason;
                existing.model_name.clone_from(&receipt.model_name);
                if unchanged {
                    existing.status = LedgerStatus::Accepted;
                } else {
                    existing.model_hash.clone_from(&receipt.model_hash);
                    existing.by.clone_from(&assumed.by);
                    existing.reason.clone_from(&assumed.reason);
                    existing.status = LedgerStatus::Revised;
                }
                existing.clone()
            } else {
                let entry = LedgerEntry {
                    key: assumed.key.clone(),
                    model_name: receipt.model_name.clone(),
                    model_hash: receipt.model_hash.clone(),
                    by: assumed.by.clone(),
                    reason: assumed.reason.clone(),
                    status: LedgerStatus::New,
                };
                self.entries.insert(assumed.key.clone(), entry.clone());
                entry
            };
            reconciled.push(updated);
        }
        reconciled
    }
}

fn push_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r"\\"),
            '\u{0008}' => out.push_str(r"\b"),
            '\u{000C}' => out.push_str(r"\f"),
            '\n' => out.push_str(r"\n"),
            '\r' => out.push_str(r"\r"),
            '\t' => out.push_str(r"\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, r"\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_receipt(model_hash: &str, assumed: Vec<AssumedEntry>) -> VerificationReceipt {
        VerificationReceipt::new(
            "eight_schools",
            model_hash,
            vec![ProvenRewriteEntry {
                rule: "logquad.block_diag_eliminate".into(),
                theorem: "NumenomicsPPL.logQuad_blockDiag_sound".into(),
                cert_digest: "aa".repeat(32),
                pre_hash: "bb".repeat(32),
                post_hash: "cc".repeat(32),
            }],
            assumed,
            vec![UnverifiedEntry {
                pass: 6,
                rule: "bijectors.apply".into(),
                reason: "tested against reference interpreter".into(),
            }],
            true,
        )
    }

    fn stan_assumption(reason: &str) -> AssumedEntry {
        AssumedEntry {
            key: "stan_import.schools".into(),
            by: "stan-import".into(),
            reason: reason.into(),
        }
    }

    #[test]
    fn receipt_digest_is_deterministic_and_tamper_evident() {
        let r1 = sample_receipt(&"11".repeat(32), vec![stan_assumption("imported model")]);
        let r2 = sample_receipt(&"11".repeat(32), vec![stan_assumption("imported model")]);
        assert_eq!(r1.schema_version, RECEIPT_SCHEMA_VERSION);
        assert_eq!(r1.receipt_digest.len(), 64);
        assert_eq!(r1.receipt_digest, r2.receipt_digest);
        assert!(r1.verify_digest());

        let r3 = sample_receipt(&"22".repeat(32), vec![stan_assumption("imported model")]);
        assert_ne!(r1.receipt_digest, r3.receipt_digest);

        let mut tampered = r1;
        tampered.all_certificates_verified = false;
        assert!(!tampered.verify_digest());
    }

    #[test]
    fn receipt_to_ndjson_emits_header_and_per_entry_lines() {
        let receipt = sample_receipt(
            &"ab".repeat(32),
            vec![AssumedEntry {
                key: "a\"b\\c".into(),
                by: "stan-import".into(),
                reason: "line1\nline2\t\u{0001}".into(),
            }],
        );
        let ndjson = receipt.to_ndjson();
        assert!(ndjson.ends_with('\n'));

        let lines: Vec<&str> = ndjson.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(
            lines[0].starts_with(r#"{"kind":"header","schema_version":"numenomics-receipt/v1""#)
        );
        assert!(lines[0].contains(r#""proven_count":1,"assumed_count":1,"unverified_count":1"#));
        assert!(lines[0].contains(&receipt.receipt_digest));
        assert!(lines[1].starts_with(r#"{"kind":"proven","rule":"logquad.block_diag_eliminate""#));
        assert!(lines[2].starts_with(r#"{"kind":"assumed","key":"a\"b\\c""#));
        assert!(lines[2].contains(r#""reason":"line1\nline2\t\u0001""#));
        assert!(lines[3].starts_with(r#"{"kind":"unverified","pass":6,"rule":"bijectors.apply""#));
    }

    #[test]
    fn ledger_reconcile_transitions_new_accepted_revised() {
        let mut ledger = AssumptionLedger::new();
        assert_eq!(ledger.schema_version, LEDGER_SCHEMA_VERSION);
        assert!(ledger.entries.is_empty());

        let hash_v1 = "11".repeat(32);
        let hash_v2 = "22".repeat(32);

        // First sighting -> New.
        let r1 = sample_receipt(&hash_v1, vec![stan_assumption("initial import")]);
        let out1 = ledger.reconcile_ledger(&r1);
        assert_eq!(out1.len(), 1);
        assert_eq!(out1[0].status, LedgerStatus::New);
        assert_eq!(out1[0].model_hash, hash_v1);
        assert_eq!(
            ledger.entries["stan_import.schools"].status,
            LedgerStatus::New
        );

        // Same model_hash, by, and reason -> Accepted.
        let out2 = ledger.reconcile_ledger(&r1);
        assert_eq!(out2[0].status, LedgerStatus::Accepted);
        assert_eq!(out2[0].model_hash, hash_v1);

        // Changed model_hash -> Revised and stored hash updated.
        let r2 = sample_receipt(&hash_v2, vec![stan_assumption("initial import")]);
        let out3 = ledger.reconcile_ledger(&r2);
        assert_eq!(out3[0].status, LedgerStatus::Revised);
        assert_eq!(out3[0].model_hash, hash_v2);
        assert_eq!(ledger.entries["stan_import.schools"].model_hash, hash_v2);

        // Re-reconciling the updated receipt -> Accepted again.
        let out4 = ledger.reconcile_ledger(&r2);
        assert_eq!(out4[0].status, LedgerStatus::Accepted);

        // Changed reason with same hash -> Revised.
        let r3 = sample_receipt(&hash_v2, vec![stan_assumption("updated import rationale")]);
        let out5 = ledger.reconcile_ledger(&r3);
        assert_eq!(out5[0].status, LedgerStatus::Revised);
        assert_eq!(out5[0].reason, "updated import rationale");

        // Changed authority (`by`) with same hash and reason -> Revised.
        let r4 = sample_receipt(
            &hash_v2,
            vec![AssumedEntry {
                key: "stan_import.schools".into(),
                by: "manual-override".into(),
                reason: "updated import rationale".into(),
            }],
        );
        let out6 = ledger.reconcile_ledger(&r4);
        assert_eq!(out6[0].status, LedgerStatus::Revised);
        assert_eq!(out6[0].by, "manual-override");
    }
}
