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

#[cfg(all(test, target_os = "macos"))]
thread_local! {
    static DROPPED_ON_THREAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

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
        let step = state.enter(counters)?;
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
        let owner = train_trace::owner();
        lock().open(owner);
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
        self.ordinal = lock().submit(self.owner);
    }

    pub(in crate::eval) fn retire(mut self, dispatches: usize, timing: Timing) {
        let record = self.ordinal.map(|ordinal| Buffer {
            ordinal,
            dispatches,
            timing,
            members: std::mem::take(&mut self.members),
        });
        lock().retire(self.owner, record);
        self.registered = false;
        #[cfg(all(test, target_os = "macos"))]
        if matches!(timing, Timing::Dropped) {
            DROPPED_ON_THREAD.with(|count| count.set(count.get() + 1));
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(in crate::eval) fn dropped_on_thread() -> usize {
        DROPPED_ON_THREAD.with(std::cell::Cell::get)
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        if self.registered {
            lock().retire(self.owner, None);
        }
    }
}

impl Lifecycle {
    fn enter(&mut self, snapshot: impl FnOnce() -> Totals) -> Result<u64, &'static str> {
        if self.active.is_some() || self.outstanding != 0 {
            return Err("eval work already open or in flight");
        }
        let step = self
            .next_step
            .checked_add(1)
            .ok_or("trace window identity exhausted")?;
        self.next_step = step;
        self.active = Some(Active {
            step,
            start: snapshot(),
            next_ordinal: 0,
            records: Vec::new(),
            failure: None,
        });
        Ok(step)
    }

    fn open(&mut self, owner: Option<u64>) {
        self.outstanding += 1;
        self.observe(owner);
    }

    fn submit(&mut self, owner: Option<u64>) -> Option<usize> {
        let active = self.observe(owner)?;
        let ordinal = active.next_ordinal;
        active.next_ordinal += 1;
        Some(ordinal)
    }

    fn retire(&mut self, owner: Option<u64>, record: Option<Buffer>) {
        if let (Some(active), Some(record)) = (self.observe(owner), record) {
            if record.timing.ns().is_none() {
                active
                    .failure
                    .get_or_insert("owned buffer retired without a successful GPU time");
            }
            active.records.push(record);
        }
        self.outstanding -= 1;
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage0_lifecycle_refuses_outstanding_work_and_recovers() {
        let mut state = Lifecycle {
            next_step: 0,
            outstanding: 0,
            active: None,
        };
        state.open(None);
        assert_eq!(state.submit(None), None);
        assert_eq!(
            state.enter(|| panic!("refusal must not sample counters")),
            Err("eval work already open or in flight")
        );
        assert!(state.active.is_none());
        state.retire(None, None);
        assert_eq!(state.enter(Totals::default), Ok(1));
        assert_eq!(
            state.enter(|| panic!("refusal must not sample counters")),
            Err("eval work already open or in flight")
        );
    }

    #[test]
    fn stage0_lifecycle_records_wait_failure_and_foreign_overlap() {
        let mut state = Lifecycle {
            next_step: 0,
            outstanding: 0,
            active: None,
        };
        let owner = Some(state.enter(Totals::default).unwrap());
        state.open(owner);
        let ordinal = state.submit(owner).unwrap();
        state.retire(
            owner,
            Some(Buffer {
                ordinal,
                dispatches: 1,
                timing: Timing::WaitFailed,
                members: Vec::new(),
            }),
        );
        let active = state.active.take().unwrap();
        assert_eq!(
            active.failure,
            Some("owned buffer retired without a successful GPU time")
        );
        assert!(matches!(
            active.records.as_slice(),
            [Buffer {
                ordinal: 0,
                timing: Timing::WaitFailed,
                ..
            }]
        ));

        assert_eq!(state.enter(Totals::default), Ok(2));
        state.open(None);
        assert_eq!(state.submit(None), None);
        state.retire(None, None);
        let active = state.active.take().unwrap();
        assert_eq!(
            active.failure,
            Some("foreign eval overlapped the trace window")
        );
        assert!(active.records.is_empty());
        assert_eq!(state.enter(Totals::default), Ok(3));
        assert_eq!(state.active.as_ref().unwrap().failure, None);
    }
}
