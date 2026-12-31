//! CPU unit/killer tests for opt-in `cuFile` GDS ABI layout, eligibility gating, warning-once
//! disable latch, deregistration order, and quarantine-on-deregister-failure.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::gds::{
    CUfileDescr_t, CUfileError_t, GDS_ALIGN_BYTES, GdsAttemptOutcome, GdsController, GdsOps,
    format_gds_disabled_warning, is_gds_request_eligible,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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

struct MockGdsOps {
    log: Vec<&'static str>,
    driver_loads: usize,
    fail_driver: Option<&'static str>,
    fail_buf_reg: Option<&'static str>,
    fail_read: Option<&'static str>,
    short_read_bytes: Option<usize>,
    fail_dereg_buf: bool,
    fail_dereg_handle: bool,
    quarantined_bufs: usize,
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
            quarantined_bufs: 0,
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
    fn on_buf_quarantine(&mut self, _buf: &Arc<DropSentinel>) {
        self.quarantined_bufs += 1;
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
    assert_eq!(ops3.quarantined_bufs, 1);

    // 4. Failed buffer deregistration even AFTER a successful read disables GDS + quarantines buf.
    let ctrl4 = GdsController::new();
    let leak4 = Arc::new(AtomicUsize::new(0));
    let mut ops4 = MockGdsOps::new();
    ops4.fail_dereg_buf = true;
    let out4 = ctrl4.try_read_with_ops(
        true,
        true,
        true,
        DropSentinel::new(&f_drops),
        DropSentinel::new(&leak4),
        0,
        4096,
        0x20000,
        0,
        4096,
        &mut ops4,
    );
    assert_eq!(out4, GdsAttemptOutcome::Completed { bytes: 4096 });
    assert!(ctrl4.is_disabled(), "failed deregister after ok read must permanently disable GDS");
    assert_eq!(ops4.quarantined_bufs, 1, "failed deregister must mark backing non_recyclable");
    assert_eq!(leak4.load(Ordering::SeqCst), 0, "still-registered backing must be leaked");
}
