//! Selected-step buffer ledger and integer attribution decision. An emitting member can be
//! credited only when all members in its real command buffer have the same eligible signature.

pub(crate) mod window;

use crate::array::train_trace::{HeadOp, Phase, Role, Tag};
use std::collections::BTreeMap;
use std::sync::Arc;

const INCOMPLETE: &str = "train-s4: Stage 0 GPU time attribution incomplete";
const NO_WINNER: &str = "train-s4: Stage 0 did not qualify a backward kernel";
/// Eligibility requires at least one fifth (20%) of full optimizer-step GPU time.
const MIN_STEP_SHARE_DENOMINATOR: u128 = 5;
pub(crate) const CANDIDATES: [&str; 3] = ["3A Exact", "3A Fast", "3B Fast"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Signature {
    pub tag: Option<Arc<Tag>>,
    pub decoder_quantized: bool,
}

impl Signature {
    pub(crate) fn role(&self) -> &Role {
        self.tag.as_ref().map_or(&Role::Unknown, |tag| &tag.role)
    }

    pub(crate) fn bucket(&self) -> String {
        match self.role() {
            Role::Head(_, HeadOp::HiddenGradient) => "head_dh_gemm".into(),
            Role::Head(_, _)
                if self
                    .tag
                    .as_ref()
                    .is_some_and(|tag| tag.phase == Phase::Backward) =>
            {
                "head_tail_vjp".into()
            }
            Role::Head(_, _)
                if self
                    .tag
                    .as_ref()
                    .is_some_and(|tag| tag.phase == Phase::Replay) =>
            {
                "head_replay".into()
            }
            Role::AttentionForward(_) => "attn_fwd".into(),
            Role::AttentionScores(a)
            | Role::AttentionValue(a)
            | Role::AttentionGqa(a)
            | Role::AttentionFold(a, _) => {
                let mask = match a.mask {
                    crate::AttnMask::None => "none",
                    crate::AttnMask::Causal { window: 0, .. } => "global",
                    crate::AttnMask::Causal { .. } => "swa",
                    crate::AttnMask::BidirectionalWindow { .. } => "bidirectional",
                };
                format!(
                    "attn_vjp({},{mask},{},{})",
                    a.layer,
                    a.dim,
                    a.query.1 - a.query.0
                )
            }
            Role::Moe(_) => "decoder_moe".into(),
            Role::Decoder(_) if self.decoder_quantized => "decoder_quant".into(),
            Role::Decoder(_) => "decoder_dense".into(),
            _ => "other".into(),
        }
    }

    fn possible_candidates(&self) -> [bool; 3] {
        let phase = self.tag.as_ref().map(|tag| tag.phase);
        match self.role() {
            Role::Unknown => [true; 3],
            Role::AmbiguousHeadTailJoin => [true, false, false],
            Role::Head(h, HeadOp::Tail)
                if matches!(phase, Some(Phase::Replay | Phase::Backward)) =>
            {
                [h.exact, false, false]
            }
            Role::Head(h, HeadOp::Projection) if phase == Some(Phase::Replay) => {
                [false, h.fast, false]
            }
            Role::Head(h, HeadOp::HiddenGradient) => [false, h.fast, false],
            Role::AttentionScores(a) | Role::AttentionGqa(a) | Role::AttentionFold(a, _) => {
                [false, false, a.eligible]
            }
            // The stock VJP constructs P·V, but only its two cotangent GEMMs run
            // during backward. P·V itself is neither a score replay nor a candidate.
            Role::AttentionValue(a) => [false, false, a.eligible && phase == Some(Phase::Backward)],
            _ => [false; 3],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Timing {
    Measured(u64),
    TimestampUnavailable,
    WaitFailed,
    Dropped,
}

impl Timing {
    pub(crate) fn ns(self) -> Option<u64> {
        match self {
            Self::Measured(ns) => Some(ns),
            _ => None,
        }
    }

    pub(crate) fn status(self) -> &'static str {
        match self {
            Self::Measured(_) => "measured",
            Self::TimestampUnavailable => "timestamp_unavailable",
            Self::WaitFailed => "wait_failed",
            Self::Dropped => "dropped",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Buffer {
    pub ordinal: usize,
    pub dispatches: usize,
    pub timing: Timing,
    pub members: Vec<Signature>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub ns: u64,
    pub buffers: usize,
    pub dispatches: usize,
}

impl Totals {
    fn add(&mut self, record: &Buffer) -> Option<()> {
        self.ns = self.ns.checked_add(record.timing.ns()?)?;
        self.buffers = self.buffers.checked_add(1)?;
        self.dispatches = self.dispatches.checked_add(record.dispatches)?;
        Some(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub(crate) records: Vec<Buffer>,
    pub(crate) measured: Totals,
    pub(crate) failure: Option<&'static str>,
    pub(crate) buckets: BTreeMap<String, Totals>,
    pub(crate) phases: BTreeMap<String, Totals>,
    pub(crate) credited: [u64; 3],
    pub(crate) possible_extra: [u64; 3],
    pub(crate) unknown_ns: u64,
    pub(crate) mixed_ns: u64,
    pub(crate) ledger_ns: u64,
    pub(crate) decision: Decision,
    pub(crate) swap_used_bytes: (Option<u64>, Option<u64>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Decision {
    #[default]
    Incomplete,
    NoWinner,
    Winner(usize),
}

impl Report {
    pub(super) fn new(
        records: Vec<Buffer>,
        measured: Totals,
        failure: Option<&'static str>,
    ) -> Self {
        let mut report = Self {
            records,
            measured,
            failure,
            buckets: BTreeMap::new(),
            phases: BTreeMap::new(),
            credited: [0; 3],
            possible_extra: [0; 3],
            unknown_ns: 0,
            mixed_ns: 0,
            ledger_ns: 0,
            decision: Decision::Incomplete,
            swap_used_bytes: (None, None),
        };
        if let Some(decision) = report.reconcile() {
            report.decision = decision;
        } else if report.failure.is_none() {
            report.failure = Some("buffer ledger does not reconcile");
        }
        report
    }

    fn reconcile(&mut self) -> Option<Decision> {
        self.records.sort_unstable_by_key(|record| record.ordinal);
        let mut valid = self.records.len() == self.measured.buffers && self.measured.ns != 0;
        for (index, record) in self.records.iter().enumerate() {
            if record.ordinal != index || record.dispatches == 0 || record.members.is_empty() {
                valid = false;
            }
            let Some(ns) = record.timing.ns() else {
                valid = false;
                continue;
            };
            let mut possible = [false; 3];
            let mut unknown = record.members.is_empty();
            let mut ambiguous_join = false;
            for signature in &record.members {
                for (dest, src) in possible.iter_mut().zip(signature.possible_candidates()) {
                    *dest |= src;
                }
                unknown |= matches!(signature.role(), Role::Unknown);
                ambiguous_join |= matches!(signature.role(), Role::AmbiguousHeadTailJoin);
            }
            let mixed = record.members.len() > 1;
            if mixed {
                self.mixed_ns = self.mixed_ns.checked_add(ns)?;
            }
            if unknown && !mixed {
                self.unknown_ns = self.unknown_ns.checked_add(ns)?;
            }
            for (candidate, could_credit) in possible.into_iter().enumerate() {
                if could_credit {
                    let dest = if mixed || unknown || ambiguous_join {
                        &mut self.possible_extra
                    } else {
                        &mut self.credited
                    };
                    dest[candidate] = dest[candidate].checked_add(ns)?;
                }
            }
            let first = record.members.first();
            let bucket = if mixed {
                "mixed_region".into()
            } else {
                first.map_or_else(|| "other".into(), Signature::bucket)
            };
            let phase = first
                .and_then(|member| member.tag.as_ref())
                .map(|tag| tag.phase);
            let phase = if unknown {
                "unknown".into()
            } else if record
                .members
                .iter()
                .any(|m| m.tag.as_ref().map(|tag| tag.phase) != phase)
            {
                "mixed".into()
            } else {
                phase.map_or("unknown", phase_name).into()
            };
            self.buckets.entry(bucket).or_default().add(record)?;
            self.phases.entry(phase).or_default().add(record)?;
        }
        let mut dispatches = 0usize;
        for bucket in self.buckets.values() {
            self.ledger_ns = self.ledger_ns.checked_add(bucket.ns)?;
            dispatches = dispatches.checked_add(bucket.dispatches)?;
        }
        let remainder = self.measured.ns.abs_diff(self.ledger_ns);
        let bound = self.measured.buffers as u64;
        valid &= dispatches == self.measured.dispatches && remainder <= bound;
        if !valid {
            return None;
        }
        if self.failure.is_some() {
            return Some(Decision::Incomplete);
        }
        // Eligibility and rank use the integer reporting precision. If the counters differ,
        // allow the full per-buffer rounding budget in the pessimistic direction.
        let uncertainty = if remainder == 0 { 0 } else { bound };
        let qualifies =
            |ns| u128::from(ns) * MIN_STEP_SHARE_DENOMINATOR >= u128::from(self.measured.ns);
        let low = self.credited.map(|ns| ns.saturating_sub(uncertainty));
        let mut high = self.credited;
        for (upper, extra) in high.iter_mut().zip(self.possible_extra) {
            *upper = upper.saturating_add(extra).saturating_add(uncertainty);
        }
        if !high.into_iter().any(qualifies) {
            return Some(Decision::NoWinner);
        }
        let complete = self.mixed_ns == 0
            && self.unknown_ns == 0
            && self.possible_extra == [0; 3]
            && remainder == 0;
        for (i, score) in low.into_iter().enumerate() {
            if qualifies(score)
                && high.iter().enumerate().all(|(j, &upper)| {
                    i == j || score > upper || (complete && score == upper && i < j)
                })
            {
                return Some(Decision::Winner(i));
            }
        }
        self.failure = Some("ambiguity can change eligibility or rank");
        Some(Decision::Incomplete)
    }

    pub fn diagnostic(&self) -> Option<&'static str> {
        match self.decision {
            Decision::Incomplete => Some(INCOMPLETE),
            Decision::NoWinner => Some(NO_WINNER),
            Decision::Winner(_) => None,
        }
    }
}

pub(crate) fn phase_name(phase: Phase) -> &'static str {
    match phase {
        Phase::Forward => "forward",
        Phase::Replay => "replay",
        Phase::Backward => "backward",
        Phase::Optimizer => "optimizer",
    }
}

#[cfg(test)]
mod tests;
