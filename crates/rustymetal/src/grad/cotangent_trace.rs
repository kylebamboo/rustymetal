//! Tracks ownership of cotangents at the reverse-mode accumulation boundary.

use super::Id;
use crate::Array;
use crate::array::train_trace::{self, Head, HeadOp, Phase, Role, Scope};
use std::collections::HashMap;

/// Use the VJP rule's producer even if the rule returns an existing cotangent or view.
pub(super) fn eligible_tail(step: u64, source: &Array) -> Option<Head> {
    let tag = source.0.train_trace.as_deref()?;
    match tag.role {
        Role::Head(head, HeadOp::Tail)
            if tag.step == step && tag.phase == Phase::Replay && head.exact =>
        {
            Some(head)
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum Ownership {
    Tail(Head),
    Ambiguous,
}

/// Absent entries have no candidate tail contributions. Once a join is ambiguous,
/// further additions to that cotangent cannot restore exclusive ownership.
#[derive(Default)]
pub(super) struct JoinOwners(HashMap<Id, Ownership>);

impl JoinOwners {
    pub(super) fn record(&mut self, id: Id, joining: bool, source: Option<Head>) -> Option<Scope> {
        if !joining {
            if let Some(head) = source {
                self.0.insert(id, Ownership::Tail(head));
            }
            return None;
        }
        let (ownership, role) = match (self.0.get(&id), source) {
            (None, None) => return None,
            (Some(Ownership::Tail(prev)), Some(head)) if *prev == head => {
                (Ownership::Tail(head), Role::Head(head, HeadOp::Tail))
            }
            _ => (Ownership::Ambiguous, Role::AmbiguousHeadTailJoin),
        };
        self.0.insert(id, ownership);
        Some(train_trace::role(role))
    }
}

#[cfg(test)]
#[test]
fn stage0_cotangent_join_provenance_keeps_ambiguity() {
    let _serial = crate::alloc::fault::GPU_COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _step = Scope::step(1);
    let _backward = train_trace::phase(Phase::Backward);
    let head = Head {
        tied: true,
        rows: (0, 8),
        hidden: 16,
        vocab: 32,
        exact: true,
        fast: true,
    };
    let other_chunk = Head {
        rows: (8, 16),
        ..head
    };
    let operand = Array::scalar(1.0, crate::Device::Cpu).unwrap();
    let id = operand.ptr_id();
    for (first, second, role) in [
        (None, None, Role::Other),
        (Some(head), Some(head), Role::Head(head, HeadOp::Tail)),
        (None, Some(head), Role::AmbiguousHeadTailJoin),
        (Some(head), None, Role::AmbiguousHeadTailJoin),
        (Some(head), Some(other_chunk), Role::AmbiguousHeadTailJoin),
    ] {
        let mut owners = JoinOwners::default();
        assert!(owners.record(id, false, first).is_none());
        {
            let _join = owners.record(id, true, second);
            assert_eq!(train_trace::current().unwrap().role, role);
        }
        let _join = owners.record(id, true, Some(head));
        let expected = if role == Role::Other {
            Role::AmbiguousHeadTailJoin
        } else {
            role
        };
        assert_eq!(train_trace::current().unwrap().role, expected);
    }
}
