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
use super::gds::{
    CUfileDescr_t, CUfileError_t, GDS_ALIGN_BYTES, GdsAttemptOutcome, GdsController, GdsOps,
    format_gds_disabled_warning, is_gds_request_eligible,
};
use super::slot::drain_or_leak;
use crate::Error;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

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

struct MockGdsOps {
    log: Vec<&'static str>,
    driver_loads: usize,
    fail_driver: Option<&'static str>,
    fail_buf_reg: Option<&'static str>,
    fail_read: Option<&'static str>,
    short_read_bytes: Option<usize>,
    fail_dereg_buf: bool,
    fail_dereg_handle: bool,
}

impl MockGdsOps {
    fn new() -> Self {
        Self {
            log: Vec::new(),
            driver_loads: 0,
            fail_driver: None,
            fail_buf_reg: None,
            fail_read: None,
            short_read_bytes: None,
            fail_dereg_buf: false,
            fail_dereg_handle: false,
        }
    }
}

impl GdsOps<DropSentinel, DropSentinel, usize> for MockGdsOps {
    fn ensure_driver(&mut self) -> core::result::Result<(), String> {
        self.driver_loads += 1;
        self.log.push("open_driver");
        match self.fail_driver {
            Some(e) => Err(e.to_string()),
            None => Ok(()),
        }
    }
    fn register_handle(&mut self, _file: &Arc<DropSentinel>) -> core::result::Result<usize, String> {
        self.log.push("reg_handle");
        Ok(7)
    }
    fn deregister_handle(&mut self, _handle: usize) -> bool {
        self.log.push("dereg_handle");
        !self.fail_dereg_handle
    }
    fn register_buf(
        &mut self,
        _buf: &Arc<DropSentinel>,
        _dst_addr: u64,
        _dst_capacity: usize,
    ) -> core::result::Result<(), String> {
        self.log.push("reg_buf");
        match self.fail_buf_reg {
            Some(e) => Err(e.to_string()),
            None => Ok(()),
        }
    }
    fn deregister_buf(&mut self, _buf: &Arc<DropSentinel>, _dst_addr: u64) -> bool {
        self.log.push("dereg_buf");
        !self.fail_dereg_buf
    }
    fn read(
        &mut self,
        _handle: &usize,
        _dst_addr: u64,
        byte_len: usize,
        _file_offset: u64,
        _dst_offset: usize,
    ) -> core::result::Result<usize, String> {
        self.log.push("read");
        if let Some(e) = self.fail_read {
            return Err(e.to_string());
        }
        Ok(self.short_read_bytes.unwrap_or(byte_len))
    }
}

#[test]
fn gds_ineligible_or_disabled_never_loads_library() {
    assert_eq!(size_of::<CUfileError_t>(), 8);
    assert_eq!(size_of::<CUfileDescr_t>(), 3 * size_of::<*mut core::ffi::c_void>());
    assert!(is_gds_request_eligible(true, true, true, 4096, 4096, 0x10000, 0, 8192));
    // Ineligible cases: !allow_gds, !verbatim, !single_plane, empty, unaligned offset/len/addr/dst_off, OOB.
    assert!(!is_gds_request_eligible(false, true, true, 4096, 4096, 0x10000, 0, 8192));
    assert!(!is_gds_request_eligible(true, false, true, 4096, 4096, 0x10000, 0, 8192));
    assert!(!is_gds_request_eligible(true, true, false, 4096, 4096, 0x10000, 0, 8192));
    assert!(!is_gds_request_eligible(true, true, true, 4096, 0, 0x10000, 0, 8192));
    assert!(!is_gds_request_eligible(true, true, true, 128, 4096, 0x10000, 0, 8192));
    assert!(!is_gds_request_eligible(true, true, true, 4096, 4097, 0x10000, 0, 8192));
    assert!(!is_gds_request_eligible(true, true, true, 4096, 4096, 0x10004, 0, 8192));
    assert!(!is_gds_request_eligible(true, true, true, 4096, 4096, 0x10000, 512, 8192));
    assert!(!is_gds_request_eligible(true, true, true, 4096, 8192, 0x10000, 4096, 8192));

    let ctrl = GdsController::new();
    let mut ops = MockGdsOps::new();
    let drops = Arc::new(AtomicUsize::new(0));
    let out = ctrl.try_read_with_ops(
        false,
        true,
        true,
        DropSentinel::new(&drops),
        DropSentinel::new(&drops),
        0,
        GDS_ALIGN_BYTES,
        0x10000,
        0,
        GDS_ALIGN_BYTES,
        &mut ops,
    );
    assert_eq!(out, GdsAttemptOutcome::IneligibleOrDisabled);
    assert_eq!(ops.driver_loads, 0, "ineligible request must NEVER open libcufile.so.0");
}

#[test]
fn gds_error_deregisters_disables_and_replays_range_once() {
    // 1. Short read deregisters buf before handle, emits exact pinned warning ONCE, disables GDS.
    let ctrl = GdsController::new();
    let f_drops = Arc::new(AtomicUsize::new(0));
    let b_drops = Arc::new(AtomicUsize::new(0));
    let mut ops = MockGdsOps::new();
    ops.short_read_bytes = Some(2048);

    let out = ctrl.try_read_with_ops(
        true,
        true,
        true,
        DropSentinel::new(&f_drops),
        DropSentinel::new(&b_drops),
        4096,
        4096,
        0x20000,
        0,
        8192,
        &mut ops,
    );
    assert_eq!(
        out,
        GdsAttemptOutcome::FailedFallback {
            warning_emitted: Some(format_gds_disabled_warning(
                "short cuFileRead: got 2048 of 4096 bytes"
            ))
        }
    );
    assert_eq!(
        ops.log,
        ["open_driver", "reg_handle", "reg_buf", "read", "dereg_buf", "dereg_handle"]
    );
    assert_eq!(f_drops.load(Ordering::SeqCst), 1);
    assert_eq!(b_drops.load(Ordering::SeqCst), 1);
    assert!(ctrl.is_disabled());

    // Subsequent eligible request sees disabled latch without loading driver or re-warning.
    let out2 = ctrl.try_read_with_ops(
        true,
        true,
        true,
        DropSentinel::new(&f_drops),
        DropSentinel::new(&b_drops),
        4096,
        4096,
        0x20000,
        0,
        8192,
        &mut ops,
    );
    assert_eq!(out2, GdsAttemptOutcome::IneligibleOrDisabled);
    assert_eq!(ops.driver_loads, 1);

    // 2. Partial init (register_buf fails) deregisters handle cleanly.
    let ctrl2 = GdsController::new();
    let mut ops2 = MockGdsOps::new();
    ops2.fail_buf_reg = Some("CU_FILE_CUDA_MEMORY_TYPE_INVALID");
    let out3 = ctrl2.try_read_with_ops(
        true,
        true,
        true,
        DropSentinel::new(&f_drops),
        DropSentinel::new(&b_drops),
        0,
        4096,
        0x20000,
        0,
        4096,
        &mut ops2,
    );
    assert_eq!(
        out3,
        GdsAttemptOutcome::FailedFallback {
            warning_emitted: Some(
                "weight_transport: warning: cuFile GDS disabled (CU_FILE_CUDA_MEMORY_TYPE_INVALID); falling back to StagedPinnedRing"
                    .into()
            )
        }
    );
    assert_eq!(ops2.log, ["open_driver", "reg_handle", "reg_buf", "dereg_handle"]);

    // 3. Failed buffer deregistration quarantines buffer owner (never freed while registered!).
    let ctrl3 = GdsController::new();
    let leak_drops = Arc::new(AtomicUsize::new(0));
    let mut ops3 = MockGdsOps::new();
    ops3.fail_read = Some("EIO");
    ops3.fail_dereg_buf = true;
    let _ = ctrl3.try_read_with_ops(
        true,
        true,
        true,
        DropSentinel::new(&f_drops),
        DropSentinel::new(&leak_drops),
        0,
        4096,
        0x20000,
        0,
        4096,
        &mut ops3,
    );
    assert_eq!(
        leak_drops.load(Ordering::SeqCst),
        0,
        "buffer owner must be quarantined when cuFileBufDeregister fails"
    );
}
