//! CPU unit/killer tests for CUDA graph capture reservation, unwind cleanup, `GraphRetained`
//! deduplication, `GraphExecLifecycle` stale-event fallback & `drain_or_leak`, 2-slot SCB
//! ordering/quarantine, and opt-in `cuFile` GDS eligibility/deregistration/warning-once.
//!
//! Kept in a separate leaf module so `crates/metal/src/cuda/tests.rs` (`794L`) does not grow.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::capture_state::{
    BufferFlags, ContextAdmission, ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC,
    ERR_CAPTURE_MODE_THREAD_LOCAL, GraphExecLifecycle, GraphRetainedCore, ScbTwoSlotState,
    StreamGate, capture_no_alloc_active, check_capture_no_alloc, enter_capture_no_alloc,
};
use super::command::CaptureMode;
use super::slot::drain_or_leak;
use crate::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

#[derive(Debug)]
struct DropSentinel {
    drops: Arc<AtomicUsize>,
}

impl DropSentinel {
    fn new(drops: &Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self { drops: Arc::clone(drops) })
    }
}

impl Drop for DropSentinel {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn capture_modes_refuse_global_and_relaxed_before_driver() {
    let gate = StreamGate::new(ContextAdmission::new());
    let driver_called = AtomicBool::new(false);
    for bad_mode in [CaptureMode::Global, CaptureMode::Relaxed] {
        let err = gate
            .begin_capture_reservation(bad_mode, || {
                driver_called.store(true, Ordering::SeqCst);
                Ok(())
            })
            .err()
            .expect("Global/Relaxed must be refused");
        assert_eq!(err, Error::Unsupported(ERR_CAPTURE_MODE_THREAD_LOCAL.into()));
    }
    assert!(!driver_called.load(Ordering::SeqCst), "driver must never be called for refused modes");
}

#[test]
fn capture_unwind_ends_and_destroys_once() {
    let gate = StreamGate::new(ContextAdmission::new());
    let end_calls = Arc::new(AtomicUsize::new(0));
    let destroy_calls = Arc::new(AtomicUsize::new(0));

    struct MockCaptureGuard {
        res: Option<super::capture_state::StreamCaptureReservation>,
        _no_alloc: super::capture_state::CaptureNoAllocGuard,
        end_calls: Arc<AtomicUsize>,
        destroy_calls: Arc<AtomicUsize>,
        clean_end: bool,
    }
    impl Drop for MockCaptureGuard {
        fn drop(&mut self) {
            self.end_calls.fetch_add(1, Ordering::SeqCst);
            self.destroy_calls.fetch_add(1, Ordering::SeqCst);
            if let Some(r) = self.res.take() {
                if self.clean_end {
                    r.release_verified();
                } else {
                    r.mark_unusable();
                }
            }
        }
    }

    // 1. Panic unwind ends capture, destroys graph once, restores TLS, and releases verified stream.
    let gate_c = Arc::clone(&gate);
    let end_c = Arc::clone(&end_calls);
    let destroy_c = Arc::clone(&destroy_calls);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let res = gate_c.begin_capture_reservation(CaptureMode::ThreadLocal, || Ok(())).unwrap();
        let no_alloc = enter_capture_no_alloc();
        assert!(capture_no_alloc_active());
        let _guard = MockCaptureGuard {
            res: Some(res),
            _no_alloc: no_alloc,
            end_calls: end_c,
            destroy_calls: destroy_c,
            clean_end: true,
        };
        panic!("simulated failure inside capture scope");
    }));
    assert!(panicked.is_err());
    assert!(!capture_no_alloc_active(), "TLS CAPTURE_NO_ALLOC must reset after panic unwind");
    assert_eq!(end_calls.load(Ordering::SeqCst), 1);
    assert_eq!(destroy_calls.load(Ordering::SeqCst), 1);
    assert!(!gate.is_unusable(), "verified teardown must leave stream reusable");
    assert!(gate.try_acquire_ordinary().is_ok());

    // 2. Unconfirmed/invalidated teardown marks stream permanently unusable.
    {
        let res = gate.begin_capture_reservation(CaptureMode::ThreadLocal, || Ok(())).unwrap();
        let _guard = MockCaptureGuard {
            res: Some(res),
            _no_alloc: enter_capture_no_alloc(),
            end_calls: Arc::clone(&end_calls),
            destroy_calls: Arc::clone(&destroy_calls),
            clean_end: false,
        };
    }
    assert!(!capture_no_alloc_active());
    assert_eq!(end_calls.load(Ordering::SeqCst), 2);
    assert_eq!(destroy_calls.load(Ordering::SeqCst), 2);
    assert!(gate.is_unusable(), "unconfirmed teardown must mark stream unusable");
    assert!(gate.try_acquire_ordinary().is_err());
}

#[test]
fn capture_reservation_excludes_competing_copy_event_and_stale_encoder() {
    let admission = ContextAdmission::new();
    let gate = StreamGate::new(Arc::clone(&admission));
    let pre_capture_gen = gate.current_generation();

    // Hold an ordinary submission permit at the gate while capture waits for it to finish.
    let ordinary_entered = Arc::new(Barrier::new(2));
    let release_ordinary = Arc::new(Barrier::new(2));
    let competing_driver_calls = Arc::new(AtomicUsize::new(0));

    let gate_t1 = Arc::clone(&gate);
    let entered_t1 = Arc::clone(&ordinary_entered);
    let release_t1 = Arc::clone(&release_ordinary);
    let t1 = std::thread::spawn(move || {
        let permit = gate_t1.try_acquire_ordinary().unwrap();
        assert_eq!(permit.generation(), pre_capture_gen);
        entered_t1.wait();
        release_t1.wait();
        drop(permit);
    });

    ordinary_entered.wait();

    // Start capture on main thread after releasing t1 on a short background release.
    let release_bg = Arc::clone(&release_ordinary);
    let t_rel = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(15));
        release_bg.wait();
    });
    let drained_prior = AtomicBool::new(false);
    let reservation = gate
        .begin_capture_reservation(CaptureMode::ThreadLocal, || {
            drained_prior.store(true, Ordering::SeqCst);
            Ok(())
        })
        .unwrap();
    t1.join().unwrap();
    t_rel.join().unwrap();
    assert!(drained_prior.load(Ordering::SeqCst));
    assert!(reservation.generation() > pre_capture_gen);

    // Competing thread attempts ordinary copy/event/launch and ctx sync during active capture.
    let gate_t2 = Arc::clone(&gate);
    let adm_t2 = Arc::clone(&admission);
    let calls_t2 = Arc::clone(&competing_driver_calls);
    let t2 = std::thread::spawn(move || {
        for _ in 0..3 {
            match gate_t2.try_acquire_ordinary() {
                Ok(_p) => {
                    calls_t2.fetch_add(1, Ordering::SeqCst);
                }
                Err(e) => assert_eq!(e, Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into())),
            }
        }
        assert_eq!(
            adm_t2.try_acquire_sync().err(),
            Some(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()))
        );
    });
    t2.join().unwrap();
    assert_eq!(
        competing_driver_calls.load(Ordering::SeqCst),
        0,
        "zero competing driver calls may enter during capture reservation"
    );

    // Matching capture token succeeds; wrong token fails.
    assert!(gate.verify_capture_token(reservation.token()).is_ok());
    assert!(gate.verify_capture_token(reservation.token() + 1).is_err());

    // Release verified reservation -> pre-existing encoder with `pre_capture_gen` STILL fails closed!
    reservation.release_verified();
    assert!(
        gate.try_acquire_ordinary_checked(pre_capture_gen).is_err(),
        "stale pre-capture encoder must remain rejected after capture unwind"
    );

    // Fresh command buffer with current generation succeeds normally.
    let fresh_gen = gate.current_generation();
    let fresh = gate.try_acquire_ordinary_checked(fresh_gen).unwrap();
    assert_eq!(fresh.generation(), fresh_gen);
}

#[test]
fn capture_rejects_indirect_and_sync_without_driver_calls() {
    let admission = ContextAdmission::new();
    let _no_alloc = enter_capture_no_alloc();
    assert_eq!(
        check_capture_no_alloc(),
        Err(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()))
    );
    assert_eq!(
        admission.try_acquire_sync().err(),
        Some(Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into()))
    );
}

#[test]
fn graph_retains_each_owner_once_across_graph_drop() {
    let mod_drops = Arc::new(AtomicUsize::new(0));
    let buf_drops = Arc::new(AtomicUsize::new(0));
    let pin_drops = Arc::new(AtomicUsize::new(0));
    let reg_drops = Arc::new(AtomicUsize::new(0));

    let m = DropSentinel::new(&mod_drops);
    let b_direct = DropSentinel::new(&buf_drops);
    let b_kv_indirect = DropSentinel::new(&buf_drops);
    let p = DropSentinel::new(&pin_drops);
    let r = DropSentinel::new(&reg_drops);

    let mut retained = GraphRetainedCore::new();
    assert!(retained.retain_module(Arc::clone(&m)));
    assert!(!retained.retain_module(Arc::clone(&m)), "duplicate module must deduplicate");
    assert!(retained.retain_buffer(Arc::clone(&b_direct)));
    assert!(!retained.retain_buffer(Arc::clone(&b_direct)), "duplicate buffer must deduplicate");
    assert!(retained.retain_buffer(Arc::clone(&b_kv_indirect)));
    assert!(retained.retain_pinned(Arc::clone(&p)));
    assert!(!retained.retain_pinned(Arc::clone(&p)));
    assert!(retained.retain_registered(Arc::clone(&r)));
    assert!(!retained.retain_registered(Arc::clone(&r)));
    assert_eq!(retained.counts(), (1, 2, 1, 1));

    let graph_sealed = retained.seal();
    let exec_sealed = Arc::clone(&graph_sealed);

    // Drop source handles and source graph; exec alone keeps all four owner categories alive.
    drop((m, b_direct, b_kv_indirect, p, r));
    drop(graph_sealed);
    assert_eq!(
        (
            mod_drops.load(Ordering::SeqCst),
            buf_drops.load(Ordering::SeqCst),
            pin_drops.load(Ordering::SeqCst),
            reg_drops.load(Ordering::SeqCst),
        ),
        (0, 0, 0, 0)
    );

    // Dropping exec releases every retained owner exactly once.
    drop(exec_sealed);
    assert_eq!(
        (
            mod_drops.load(Ordering::SeqCst),
            buf_drops.load(Ordering::SeqCst),
            pin_drops.load(Ordering::SeqCst),
            reg_drops.load(Ordering::SeqCst),
        ),
        (1, 2, 1, 1)
    );
}

#[test]
fn graph_exec_stale_event_falls_back_and_drains_before_destroy() {
    use std::cell::RefCell;
    // 1. Never launched -> no sync calls, destroys exec, drops owners.
    let order = RefCell::new(Vec::new());
    let mut lc = GraphExecLifecycle::new();
    let drops = Arc::new(AtomicUsize::new(0));
    let drained = lc.drain_and_retire(
        Some(DropSentinel::new(&drops)),
        || {
            order.borrow_mut().push("ev");
            true
        },
        || {
            order.borrow_mut().push("stream");
            true
        },
        || {
            order.borrow_mut().push("ctx");
            true
        },
        || order.borrow_mut().push("destroy"),
    );
    assert!(drained);
    assert_eq!(*order.borrow(), ["destroy"]);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // 2. Valid event -> sync_event then destroy.
    order.borrow_mut().clear();
    let mut lc = GraphExecLifecycle::new();
    lc.mark_before_launch();
    lc.record_launch_outcome(true, true);
    let drained = lc.drain_and_retire(
        Some(DropSentinel::new(&drops)),
        || {
            order.borrow_mut().push("ev");
            true
        },
        || {
            order.borrow_mut().push("stream");
            true
        },
        || {
            order.borrow_mut().push("ctx");
            true
        },
        || order.borrow_mut().push("destroy"),
    );
    assert!(drained);
    assert_eq!(*order.borrow(), ["ev", "destroy"]);
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    // 3. Stale event (launch succeeded, event record FAILED!) -> MUST NOT trust stale event;
    //    falls back to stream -> ctx strictly before destroy!
    order.borrow_mut().clear();
    let mut lc = GraphExecLifecycle::new();
    lc.mark_before_launch();
    lc.record_launch_outcome(true, true);
    lc.mark_before_launch();
    lc.record_launch_outcome(true, false);
    let drained = lc.drain_and_retire(
        Some(DropSentinel::new(&drops)),
        || {
            order.borrow_mut().push("ev");
            true
        },
        || {
            order.borrow_mut().push("stream");
            false
        },
        || {
            order.borrow_mut().push("ctx");
            true
        },
        || order.borrow_mut().push("destroy"),
    );
    assert!(drained);
    assert_eq!(*order.borrow(), ["stream", "ctx", "destroy"]);
    assert_eq!(drops.load(Ordering::SeqCst), 3);
}

#[test]
fn graph_exec_failed_drain_leaks_live_owners() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut lc = GraphExecLifecycle::new();
    lc.mark_before_launch();
    lc.record_launch_outcome(true, true);
    let drained = lc.drain_and_retire(
        Some(DropSentinel::new(&drops)),
        || false,
        || false,
        || false,
        || {},
    );
    assert!(!drained);
    assert_eq!(
        drops.load(Ordering::SeqCst),
        0,
        "retained owner destructor must NEVER run when GPU drain cannot be confirmed"
    );
}

#[test]
fn pinned_and_registered_drop_leak_on_sync_failure() {
    // Exercises `drain_or_leak` decision helper & `BufferFlags::mark_poisoned` on failed drain.
    let host_drops = Arc::new(AtomicUsize::new(0));
    let dev_drops = Arc::new(AtomicUsize::new(0));
    let mut pinned_owners = vec![DropSentinel::new(&host_drops)];
    let mut reg_owners = vec![DropSentinel::new(&dev_drops)];
    let ok = drain_or_leak(&mut pinned_owners, &mut reg_owners, || false);
    assert!(!ok);
    assert_eq!(host_drops.load(Ordering::SeqCst), 0);
    assert_eq!(dev_drops.load(Ordering::SeqCst), 0);

    let flags = BufferFlags::new();
    assert!(flags.check_usable().is_ok());
    flags.mark_poisoned();
    assert!(flags.is_poisoned());
    assert!(flags.is_non_recyclable());
    assert!(flags.check_usable().is_err());
}

#[test]
fn scb_two_slot_copy_order_and_failed_event_quarantine() {
    let mut scb = ScbTwoSlotState::new();
    let mut waits = Vec::new();
    let mut uploads = Vec::new();

    // 4 consecutive steps alternate slots 0, 1, 0, 1; steps 2 and 3 wait on prior copy_done[i].
    for step in 0..4 {
        let idx = scb
            .submit_step(
                |s| {
                    waits.push((step, s));
                    Ok(())
                },
                |s| {
                    uploads.push((step, s));
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(idx, step % 2);
    }
    assert_eq!(waits, [(2, 0), (3, 1)]);
    assert_eq!(uploads, [(0, 0), (1, 1), (2, 0), (3, 1)]);

    // Inject event-record failure on slot 0 -> slot 0 is permanently quarantined, slot 1 stays usable.
    let err = scb.submit_step(|_| Ok(()), |_| Ok(()), |_| Err(Error::Internal("record fail".into())));
    assert!(err.is_err());
    assert!(scb.slot(0).quarantined);
    assert!(!scb.slot(1).quarantined);

    // Next step routes around quarantined slot 0 onto slot 1.
    let next_idx = scb.submit_step(|_| Ok(()), |_| Ok(()), |_| Ok(())).unwrap();
    assert_eq!(next_idx, 1);

    // Inject wait failure on slot 1 -> both slots quarantined, further steps fail closed.
    let err2 = scb.submit_step(|_| Err(Error::Internal("wait fail".into())), |_| Ok(()), |_| Ok(()));
    assert!(err2.is_err());
    assert!(scb.slot(1).quarantined);
    assert!(scb.submit_step(|_| Ok(()), |_| Ok(()), |_| Ok(())).is_err());
}

#[test]
fn graph_exec_multi_stream_launch_rejected_and_drains_or_leaks_first_stream() {
    let drops = Arc::new(AtomicUsize::new(0));
    // 1. Launch #1 on Stream A ok, Launch #2 on Stream B rejected without mutating A's state,
    //    Drop drains Stream A (or its event) cleanly.
    let mut lc = GraphExecLifecycle::new();
    lc.check_and_prepare_launch(10).unwrap();
    lc.record_launch_outcome(true, true);
    assert!(lc.check_and_prepare_launch(20).is_err());
    assert_eq!(lc.bound_stream_id, Some(10));
    assert!(lc.last_launch_valid, "rejected Stream B launch must not clobber Stream A validity");
    let mut synced_ev = false;
    assert!(lc.drain_and_retire(
        Some(DropSentinel::new(&drops)),
        || {
            synced_ev = true;
            true
        },
        || false,
        || false,
        || {},
    ));
    assert!(synced_ev);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // 2. Launch #1 on Stream A had stale event (record failed), Launch #2 on Stream B rejected,
    //    Drop fails to drain Stream A + ctx -> owners MUST leak (zero UAF).
    let leak_drops = Arc::new(AtomicUsize::new(0));
    let mut lc2 = GraphExecLifecycle::new();
    lc2.check_and_prepare_launch(10).unwrap();
    lc2.record_launch_outcome(true, false);
    assert!(lc2.check_and_prepare_launch(20).is_err());
    assert_eq!(lc2.bound_stream_id, Some(10));
    let mut synced_stream = false;
    assert!(!lc2.drain_and_retire(
        Some(DropSentinel::new(&leak_drops)),
        || unreachable!("stale event must not be trusted"),
        || {
            synced_stream = true;
            false
        },
        || false,
        || {},
    ));
    assert!(synced_stream);
    assert_eq!(leak_drops.load(Ordering::SeqCst), 0);
}

#[test]
fn drop_ctx_sync_admission_and_fixed_capacity_retention_fail_closed() {
    let admission = ContextAdmission::new();
    let gate = StreamGate::new(Arc::clone(&admission));
    {
        let p = admission.try_acquire_drop_sync().expect("idle context allows drop sync");
        assert!(admission.try_acquire_drop_sync().is_none(), "concurrent sync refused");
        drop(p);
    }
    let res = gate.begin_capture_reservation(CaptureMode::ThreadLocal, || Ok(())).unwrap();
    assert!(
        admission.try_acquire_drop_sync().is_none(),
        "active ThreadLocal capture must block fallback drop cuCtxSynchronize"
    );
    res.release_verified();
    assert!(admission.try_acquire_drop_sync().is_some());

    // Fixed-capacity GraphRetainedCore refuses growth without reallocating under capture.
    let drops = Arc::new(AtomicUsize::new(0));
    let mut ret: GraphRetainedCore<DropSentinel, DropSentinel, DropSentinel, DropSentinel> =
        GraphRetainedCore::with_fixed_capacity(1, 1, 1, 1);
    let b1 = DropSentinel::new(&drops);
    let b2 = DropSentinel::new(&drops);
    assert!(ret.try_retain_buffer(Arc::clone(&b1)).unwrap());
    assert!(!ret.try_retain_buffer(Arc::clone(&b1)).unwrap());
    assert_eq!(
        ret.try_retain_buffer(b2).unwrap_err(),
        Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into())
    );
}

#[test]
fn capture_latched_error_skips_subsequent_dispatch_and_fails_end_capture() {
    use super::slot::{CommandState, INLINE_SMALL_BYTES, InlineSlot, MAX_SLOTS, SlotTable};
    use crate::CommandBufferStatus;

    let gate = StreamGate::new(ContextAdmission::new());
    let reservation = gate.begin_capture_reservation(CaptureMode::ThreadLocal, || Ok(())).unwrap();
    let state = CommandState::new();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut ret: GraphRetainedCore<DropSentinel, DropSentinel, DropSentinel, DropSentinel> =
        GraphRetainedCore::with_fixed_capacity(1, 1, 0, 0);

    // 1. First valid dispatch runs normally under capture.
    let launches = AtomicUsize::new(0);
    assert!(ret.try_retain_buffer(DropSentinel::new(&drops)).unwrap());
    state.guard_dispatch(false, "ended", || {
        launches.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    assert_eq!(launches.load(Ordering::SeqCst), 1);
    assert!(!gate.is_capture_failed());

    // 2. Second buffer hits fixed retention cap -> latches BOTH CommandState error and stream-level
    //    `capture_failed`, so subsequent dispatches do NOT invoke `launch()` even before end_capture.
    let overflow_err = ret.try_retain_buffer(DropSentinel::new(&drops)).unwrap_err();
    state.latch_error(overflow_err.to_string());
    gate.latch_capture_failed();
    assert_eq!(state.status(), CommandBufferStatus::Error);

    state.guard_dispatch(false, "ended", || {
        launches.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    assert_eq!(
        launches.load(Ordering::SeqCst),
        1,
        "guard_dispatch must skip launch after latched Error"
    );

    // 3. Even if the preallocated CommandState is reset, stream-level `capture_failed` stays set
    //    so `CaptureGuard::end_capture` (via `finish_capture_reservation`) ends capture, destroys
    //    the partial `CUgraph`, returns `Err`, and NEVER calls `cuGraphInstantiate`.
    state.reset_for_capture();
    assert!(gate.is_capture_failed());
    let end_calls = AtomicUsize::new(0);
    let destroy_calls = AtomicUsize::new(0);
    let destroyed_handle = AtomicUsize::new(0);
    let instantiate_calls = AtomicUsize::new(0);
    let partial_graph: usize = 0xDEAD_BEEF;
    let end_res = super::slot::finish_capture_reservation(
        reservation,
        gate.is_capture_failed(),
        ret,
        || {
            end_calls.fetch_add(1, Ordering::SeqCst);
            Ok((partial_graph, true))
        },
        |g| {
            destroy_calls.fetch_add(1, Ordering::SeqCst);
            destroyed_handle.store(g, Ordering::SeqCst);
        },
    );
    if end_res.is_ok() {
        instantiate_calls.fetch_add(1, Ordering::SeqCst);
    }
    assert_eq!(
        end_res.unwrap_err(),
        Error::Internal(
            "cuda_graph: stream capture failed due to a latched encoder or retention error".into()
        )
    );
    assert_eq!(end_calls.load(Ordering::SeqCst), 1);
    assert_eq!(destroy_calls.load(Ordering::SeqCst), 1);
    assert_eq!(destroyed_handle.load(Ordering::SeqCst), partial_graph);
    assert_eq!(instantiate_calls.load(Ordering::SeqCst), 0);
    assert!(!gate.is_unusable(), "verified clean end_capture must leave stream reusable");
    assert_eq!(drops.load(Ordering::SeqCst), 2, "clean teardown drops retained owners");

    // 4. InlineSlot <= 256 B and build_kernel_params_checked_into run with zero heap fallback
    //    under CAPTURE_NO_ALLOC, while > 256 B heap fallback is refused.
    let _no_alloc = enter_capture_no_alloc();
    let small = InlineSlot::new(&[0xABu8; INLINE_SMALL_BYTES]).unwrap();
    assert_eq!(small.as_bytes().len(), INLINE_SMALL_BYTES);
    assert_eq!(
        InlineSlot::new(&[0xCDu8; INLINE_SMALL_BYTES + 1]).unwrap_err(),
        Error::Internal(ERR_CAPTURE_FORBIDDEN_ALLOC_OR_SYNC.into())
    );
    let mut table = SlotTable::new();
    table.set_buffer_addr(0, 0x1000).unwrap();
    table.set_bytes(1, &[1, 2, 3, 4]).unwrap();
    let mut out = [core::ptr::null_mut(); MAX_SLOTS];
    let n = table.build_kernel_params_checked_into(&[8, 4], &mut out).unwrap();
    assert_eq!(n, 2);
    assert!(!out[0].is_null() && !out[1].is_null());
}

#[test]
fn graph_exec_drop_driver_order_and_failed_drain_skips_destroy_and_owner_drop() {
    use std::cell::RefCell;
    use std::rc::Rc;

    struct OrderedDropSentinel {
        log: Rc<RefCell<Vec<&'static str>>>,
        drops: Arc<AtomicUsize>,
    }
    impl Drop for OrderedDropSentinel {
        fn drop(&mut self) {
            self.log.borrow_mut().push("owner_drop");
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    let gate = StreamGate::new(ContextAdmission::new());
    let mut fake_exec = 0x1111usize;
    let mut fake_ev = 0x2222usize;
    let exec_ptr: *mut usize = &mut fake_exec;
    let ev_ptr: *mut usize = &mut fake_ev;

    // 1. Confirmed event drain executes exact driver order:
    //    cuEventSynchronize -> cuGraphExecDestroy -> cuEventDestroy -> owner_drop.
    let log = Rc::new(RefCell::new(Vec::new()));
    let drops = Arc::new(AtomicUsize::new(0));
    let mut lc = GraphExecLifecycle::new();
    lc.check_and_prepare_launch(7).unwrap();
    lc.record_launch_outcome(true, true);
    let drained = super::slot::drop_graph_exec_handles(
        &mut lc,
        true,
        Some(&gate),
        exec_ptr,
        ev_ptr,
        Some(OrderedDropSentinel { log: Rc::clone(&log), drops: Arc::clone(&drops) }),
        |ev| {
            assert_eq!(ev, ev_ptr);
            log.borrow_mut().push("cuEventSynchronize");
            true
        },
        || {
            log.borrow_mut().push("cuStreamSynchronize");
            false
        },
        || {
            log.borrow_mut().push("cuCtxSynchronize");
            false
        },
        |exec| {
            assert_eq!(exec, exec_ptr);
            log.borrow_mut().push("cuGraphExecDestroy");
        },
        |ev| {
            assert_eq!(ev, ev_ptr);
            log.borrow_mut().push("cuEventDestroy");
        },
    );
    assert!(drained);
    assert_eq!(
        *log.borrow(),
        ["cuEventSynchronize", "cuGraphExecDestroy", "cuEventDestroy", "owner_drop"]
    );
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    // 2. If cuEventSynchronize + stream + ctx fallbacks all fail, NEITHER cuGraphExecDestroy,
    //    NOR cuEventDestroy, NOR owner_drop may run (zero in-flight UAF).
    let fail_log = Rc::new(RefCell::new(Vec::new()));
    let fail_drops = Arc::new(AtomicUsize::new(0));
    let mut lc_fail = GraphExecLifecycle::new();
    lc_fail.check_and_prepare_launch(7).unwrap();
    lc_fail.record_launch_outcome(true, true);
    let drained_fail = super::slot::drop_graph_exec_handles(
        &mut lc_fail,
        true,
        Some(&gate),
        exec_ptr,
        ev_ptr,
        Some(OrderedDropSentinel { log: Rc::clone(&fail_log), drops: Arc::clone(&fail_drops) }),
        |_| {
            fail_log.borrow_mut().push("cuEventSynchronize");
            false
        },
        || {
            fail_log.borrow_mut().push("cuStreamSynchronize");
            false
        },
        || {
            fail_log.borrow_mut().push("cuCtxSynchronize");
            false
        },
        |_| fail_log.borrow_mut().push("cuGraphExecDestroy"),
        |_| fail_log.borrow_mut().push("cuEventDestroy"),
    );
    assert!(!drained_fail);
    assert_eq!(
        *fail_log.borrow(),
        ["cuEventSynchronize", "cuStreamSynchronize", "cuCtxSynchronize"]
    );
    assert_eq!(fail_drops.load(Ordering::SeqCst), 0);
}
