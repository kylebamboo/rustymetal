//! Registration is acquired before any encoding and survives submission until the Metal
//! wait finishes. The lock covers changes to the registry and the window's counter snapshots,
//! never encoding, commit, or a device wait.

use super::{Buffer, Report, Signature, Timing, Totals};
use crate::array::train_trace::{self, Role, Scope};
use crate::array::{Array, Prim};
use crate::eval::{COMMAND_BUFFERS, DISPATCHES, GPU_NANOS};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Mutex, MutexGuard, PoisonError};

struct Lifecycle {
    next_step: u64,
    outstanding: usize,
    active: Option<Active>,
}

struct Active {
    step: u64,
    start: Totals,
    next_ordinal: usize,
    records: Vec<Buffer>,
    failure: Option<&'static str>,
}

static LIFECYCLE: Mutex<Lifecycle> = Mutex::new(Lifecycle {
    next_step: 0,
    outstanding: 0,
    active: None,
});

fn lock() -> MutexGuard<'static, Lifecycle> {
    LIFECYCLE.lock().unwrap_or_else(PoisonError::into_inner)
}

fn counters() -> Totals {
    Totals {
        ns: GPU_NANOS.load(Relaxed),
        buffers: COMMAND_BUFFERS.load(Relaxed),
        dispatches: DISPATCHES.load(Relaxed),
    }
}

pub(crate) struct Window {
    step: u64,
    scope: Option<Scope>,
    swap_before: Option<u64>,
}

impl Window {
    pub(crate) fn enter(arm: impl FnOnce()) -> Result<Self, &'static str> {
        let swap_before = kernels::metal::host::swap_usage().map(|swap| swap.used_bytes);
        let mut state = lock();
        if state.active.is_some() || state.outstanding != 0 {
            return Err("eval work already open or in flight");
        }
        state.next_step = state
            .next_step
            .checked_add(1)
            .ok_or("trace window identity exhausted")?;
        let step = state.next_step;
        state.active = Some(Active {
            step,
            start: counters(),
            next_ordinal: 0,
            records: Vec::new(),
            failure: None,
        });
        arm();
        Ok(Self {
            step,
            scope: Some(Scope::step(step)),
            swap_before,
        })
    }

    pub(crate) fn finish(mut self, restore: impl FnOnce()) -> Report {
        let (active, end, outstanding) = {
            let mut state = lock();
            let end = counters();
            restore();
            (state.active.take(), end, state.outstanding)
        };
        self.scope.take();
        let Some(active) = active else {
            return Self::refused("trace window missing");
        };
        let mut failure = active.failure;
        if outstanding != 0 {
            failure.get_or_insert("eval work still open or in flight");
        }
        let delta = counters_since(active.start, end);
        if delta.is_none() {
            failure.get_or_insert("eval counters overflowed");
        }
        let mut report = Report::new(active.records, delta.unwrap_or_default(), failure);
        report.swap_used_bytes = (
            self.swap_before,
            kernels::metal::host::swap_usage().map(|swap| swap.used_bytes),
        );
        report
    }

    pub(crate) fn cancel(mut self, restore: impl FnOnce()) {
        let mut state = lock();
        restore();
        state.active.take();
        self.scope.take();
    }

    pub(crate) fn refused(reason: &'static str) -> Report {
        Report::new(Vec::new(), Totals::default(), Some(reason))
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        if self.scope.is_some() {
            // Outstanding registrations outlive a failed window until their own retirement.
            let mut state = lock();
            if state.active.as_ref().is_some_and(|a| a.step == self.step) {
                state.active.take();
            }
        }
    }
}

fn counters_since(start: Totals, end: Totals) -> Option<Totals> {
    Some(Totals {
        ns: end.ns.checked_sub(start.ns)?,
        buffers: end.buffers.checked_sub(start.buffers)?,
        dispatches: end.dispatches.checked_sub(start.dispatches)?,
    })
}

/// One registration moves from the encoder to the in-flight buffer without a gap.
pub(in crate::eval) struct Registration {
    owner: Option<u64>,
    ordinal: Option<usize>,
    members: Vec<Signature>,
    registered: bool,
}

impl Registration {
    pub(in crate::eval) fn open() -> Self {
        let mut state = lock();
        state.outstanding += 1;
        let owner = train_trace::owner();
        state.observe(owner);
        Self {
            owner,
            ordinal: None,
            members: Vec::new(),
            registered: true,
        }
    }

    pub(in crate::eval) fn record<'a>(
        &mut self,
        members: impl IntoIterator<Item = (&'a Array, Prim)>,
    ) {
        let Some(owner) = self.owner else { return };
        for (node, prim) in members {
            if matches!(prim, Prim::View | Prim::MlaDyadicReady) {
                continue;
            }
            let tag = node.0.train_trace.as_ref().filter(|tag| tag.step == owner);
            let decoder_quantized = tag.is_some_and(|tag| matches!(tag.role, Role::Decoder(_)))
                && matches!(
                    prim,
                    Prim::QMatmul { .. }
                        | Prim::QMatmulT { .. }
                        | Prim::GgufMatmul(_)
                        | Prim::GgufMatmulT(_)
                );
            let signature = Signature {
                tag: tag.cloned(),
                decoder_quantized,
            };
            if !self.members.contains(&signature) {
                self.members.push(signature);
            }
        }
    }

    pub(in crate::eval) fn submit(&mut self) {
        if let Some(active) = lock().observe(self.owner) {
            self.ordinal = Some(active.next_ordinal);
            active.next_ordinal += 1;
        }
    }

    pub(in crate::eval) fn retire(mut self, dispatches: usize, timing: Timing) {
        let mut state = lock();
        let active = state.observe(self.owner);
        if let (Some(ordinal), Some(active)) = (self.ordinal, active) {
            if timing.ns().is_none() {
                active
                    .failure
                    .get_or_insert("owned buffer retired without a successful GPU time");
            }
            active.records.push(Buffer {
                ordinal,
                dispatches,
                timing,
                members: std::mem::take(&mut self.members),
            });
        }
        state.outstanding -= 1;
        self.registered = false;
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        if self.registered {
            let mut state = lock();
            state.observe(self.owner);
            state.outstanding -= 1;
        }
    }
}

impl Lifecycle {
    fn observe(&mut self, owner: Option<u64>) -> Option<&mut Active> {
        let active = self.active.as_mut()?;
        if owner != Some(active.step) {
            active
                .failure
                .get_or_insert("foreign eval overlapped the trace window");
            return None;
        }
        Some(active)
    }
}
