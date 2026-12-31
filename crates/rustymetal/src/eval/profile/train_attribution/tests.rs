use super::*;
#[cfg(target_os = "macos")]
use crate::alloc;
#[cfg(target_os = "macos")]
use crate::array::train_trace;
use crate::array::train_trace::Head;
#[cfg(target_os = "macos")]
use crate::lora::telemetry::KernelTraceGuard;
#[cfg(target_os = "macos")]
use crate::{Array, Device};

fn sig(phase: Phase, role: Role) -> Signature {
    Signature {
        tag: Some(Arc::new(Tag {
            step: 1,
            phase,
            role,
        })),
        decoder_quantized: false,
    }
}

fn exact() -> Signature {
    sig(Phase::Replay, Role::Head(head(), HeadOp::Tail))
}

fn fast() -> Signature {
    sig(Phase::Replay, Role::Head(head(), HeadOp::Projection))
}

fn head() -> Head {
    Head {
        tied: true,
        rows: (0, 128),
        hidden: 256,
        vocab: 4097,
        exact: true,
        fast: true,
    }
}

fn optimizer() -> Signature {
    sig(Phase::Optimizer, Role::Other)
}

fn buffer(ordinal: usize, ns: u64, dispatches: usize, members: Vec<Signature>) -> Buffer {
    Buffer {
        ordinal,
        dispatches,
        timing: Timing::Measured(ns),
        members,
    }
}

#[test]
fn stage0_reconciles_exact_buckets() {
    let mut rows = vec![
        buffer(0, 20, 2, vec![exact()]),
        buffer(1, 16, 1, vec![fast()]),
        buffer(2, 64, 4, vec![optimizer()]),
    ];
    let measured = Totals {
        ns: 100,
        buffers: 3,
        dispatches: 7,
    };
    let report = Report::new(rows.clone(), measured, None);
    assert_eq!(report.credited, [20, 16, 0]);
    assert_eq!(report.ledger_ns, 100);
    assert_eq!(report.buckets["other"].ns, 64);
    assert_eq!(report.phases["optimizer"].dispatches, 4);
    assert_eq!(report.decision, Decision::Winner(0));

    rows[2].timing = Timing::Measured(65);
    assert_eq!(
        Report::new(rows.clone(), Totals { ns: 101, ..measured }, None).diagnostic(),
        Some(NO_WINNER)
    );

    rows[0].timing = Timing::Measured(19);
    rows[2].timing = Timing::Measured(65);
    assert_eq!(
        Report::new(rows.clone(), measured, None).diagnostic(),
        Some(NO_WINNER)
    );

    rows[0].members = vec![sig(
        Phase::Replay,
        Role::Head(
            Head {
                exact: false,
                ..head()
            },
            HeadOp::Tail,
        ),
    )];
    rows[0].timing = Timing::Measured(23);
    rows[1].timing = Timing::Measured(21);
    rows[2].timing = Timing::Measured(56);
    let report = Report::new(rows.clone(), measured, None);
    assert_eq!(report.credited, [0, 21, 0]);
    assert_eq!(report.decision, Decision::Winner(1));

    // At the 1 ns/buffer bound, a stable winner still qualifies. One more ns refuses.
    rows[1].timing = Timing::Measured(30);
    rows[2].timing = Timing::Measured(47);
    assert_eq!(
        Report::new(
            rows.clone(),
            Totals {
                ns: 103,
                ..measured
            },
            None
        )
        .decision,
        Decision::Winner(1)
    );
    assert_eq!(
        Report::new(
            rows.clone(),
            Totals {
                ns: 104,
                ..measured
            },
            None
        )
        .diagnostic(),
        Some(INCOMPLETE)
    );
    assert_eq!(
        Report::new(rows.clone(), Totals { ns: 0, ..measured }, None).diagnostic(),
        Some(INCOMPLETE)
    );
    assert_eq!(
        Report::new(
            rows.clone(),
            Totals {
                dispatches: 8,
                ..measured
            },
            None
        )
        .diagnostic(),
        Some(INCOMPLETE)
    );
    rows[1].ordinal = 0;
    assert_eq!(
        Report::new(rows.clone(), measured, None).diagnostic(),
        Some(INCOMPLETE)
    );
    rows.pop();
    assert_eq!(
        Report::new(rows, measured, None).diagnostic(),
        Some(INCOMPLETE)
    );
}

#[test]
fn stage0_ambiguous_tail_joins_only_extend_exact_upper_bound() {
    let rows = vec![
        buffer(0, 19, 1, vec![exact()]),
        buffer(1, 1, 1, vec![sig(Phase::Backward, Role::AmbiguousHeadTailJoin)]),
        buffer(2, 80, 1, vec![sig(Phase::Backward, Role::Head(head(), HeadOp::Post))]),
    ];
    let report = Report::new(rows, Totals { ns: 100, buffers: 3, dispatches: 3 }, None);
    assert_eq!(report.credited, [19, 0, 0]);
    assert_eq!(report.possible_extra, [1, 0, 0]);
    assert_eq!(report.diagnostic(), Some(INCOMPLETE));
}

#[test]
fn stage0_only_credits_supported_attention_backward() {
    use crate::array::train_trace::Attention;
    let swa = Attention {
        layer: 4,
        mask: crate::AttnMask::Causal {
            offset: 1023,
            window: 1024,
        },
        dim: 256,
        q_heads: 4,
        kv_heads: 2,
        batch: 1,
        dtype: crate::Dtype::BF16,
        resident: true,
        eligible: true,
        scale_bits: 1.0f32.to_bits(),
        query: (256, 257),
        keys: (256, 1280),
    };
    let global = Attention {
        layer: 5,
        mask: crate::AttnMask::Causal {
            offset: 1023,
            window: 0,
        },
        dim: 512,
        eligible: false,
        ..swa
    };
    let rows = vec![
        buffer(
            0,
            10,
            1,
            vec![sig(Phase::Replay, Role::AttentionScores(swa))],
        ),
        buffer(
            1,
            5,
            1,
            vec![sig(Phase::Backward, Role::AttentionValue(swa))],
        ),
        buffer(2, 5, 1, vec![sig(Phase::Backward, Role::AttentionGqa(swa))]),
        buffer(
            3,
            5,
            1,
            vec![sig(Phase::Replay, Role::AttentionForward(swa))],
        ),
        buffer(4, 5, 1, vec![sig(Phase::Replay, Role::AttentionValue(swa))]),
        buffer(
            5,
            60,
            1,
            vec![sig(Phase::Backward, Role::AttentionScores(global))],
        ),
        buffer(6, 10, 1, vec![optimizer()]),
    ];
    let report = Report::new(
        rows,
        Totals {
            ns: 100,
            dispatches: 7,
            buffers: 7,
        },
        None,
    );
    assert_eq!(report.credited, [0, 0, 20]);
    assert_eq!(report.buckets["attn_vjp(4,swa,256,1)"].ns, 25);
    assert_eq!(report.buckets["attn_vjp(5,global,512,1)"].ns, 60);
    assert_eq!(report.decision, Decision::Winner(2));
}

#[test]
fn stage0_counts_mixed_region_once() {
    let measured = Totals {
        ns: 100,
        buffers: 4,
        dispatches: 7,
    };
    let mut rows = vec![
        buffer(0, 30, 1, vec![exact()]),
        buffer(1, 23, 1, vec![fast()]),
        buffer(2, 5, 4, vec![exact(), fast()]),
        buffer(3, 42, 1, vec![optimizer()]),
    ];
    let report = Report::new(rows.clone(), measured, None);
    assert_eq!(report.decision, Decision::Winner(0));
    assert_eq!(
        report.buckets["mixed_region"],
        Totals {
            ns: 5,
            buffers: 1,
            dispatches: 4
        }
    );
    assert_eq!(report.credited, [30, 23, 0]);
    assert_eq!(report.possible_extra, [5, 5, 0]);

    rows[1].timing = Timing::Measured(25);
    rows[3].timing = Timing::Measured(40);
    assert_eq!(
        Report::new(rows.clone(), measured, None).diagnostic(),
        Some(INCOMPLETE)
    );

    rows[0].timing = Timing::Measured(15);
    rows[1].timing = Timing::Measured(10);
    rows[3].timing = Timing::Measured(70);
    assert_eq!(
        Report::new(rows.clone(), measured, None).diagnostic(),
        Some(INCOMPLETE)
    );
    rows[2].members = vec![Signature {
        tag: None,
        decoder_quantized: false,
    }];
    let report = Report::new(rows.clone(), measured, None);
    assert_eq!(report.diagnostic(), Some(INCOMPLETE));
    assert_eq!(report.unknown_ns, 5);
    rows[0].timing = Timing::Measured(25);
    rows[1].timing = Timing::Measured(25);
    rows[3].timing = Timing::Measured(45);
    rows[2].members = vec![optimizer()];
    assert_eq!(
        Report::new(rows, measured, None).decision,
        Decision::Winner(0)
    );
}

#[cfg(target_os = "macos")]
#[test]
fn stage0_refuses_foreign_eval_and_restores_trace() {
    let _serial = alloc::fault::GPU_COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let eval = || {
        let x = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Gpu).unwrap();
        x.try_exp().unwrap().eval().unwrap();
    };
    let trace = KernelTraceGuard::enter_attributed(1);
    assert!(alloc::kernel_trace_active());
    std::thread::spawn(eval).join().unwrap();
    let report = trace.finish().stage0_attribution.unwrap();
    assert_eq!(
        report.failure,
        Some("foreign eval overlapped the trace window")
    );
    assert_eq!(report.diagnostic(), Some(INCOMPLETE));

    let trace = KernelTraceGuard::enter_attributed(2);
    let mut registration = window::Registration::open();
    registration.submit();
    registration.retire(1, Timing::WaitFailed);
    let report = trace.finish().stage0_attribution.unwrap();
    assert_eq!(
        report.failure,
        Some("owned buffer retired without a successful GPU time")
    );

    let trace = KernelTraceGuard::enter_attributed(3);
    assert!(train_trace::owner().is_some());
    drop(trace);
    assert!(train_trace::owner().is_none());
    assert!(!alloc::kernel_trace_active());
    assert!(!alloc::kernel_profile_active());
    assert!(alloc::kernel_trace().is_empty());
    assert!(alloc::kernel_profile().is_empty());

    let trace = KernelTraceGuard::enter_attributed(4);
    eval();
    let report = trace.finish().stage0_attribution.unwrap();
    assert_eq!(report.failure, None);
    assert!(report.measured.ns > 0 && report.measured.dispatches > 0);
    assert_eq!(report.diagnostic(), Some(NO_WINNER));
}

#[cfg(target_os = "macos")]
#[test]
fn stage0_provenance_leaves_primitive_and_fusion_plan_keys_identical() {
    use crate::eval::{order, plan};
    let get_key = || {
        let x = Array::from_slice(&[0.5f32; 64], &[8, 8], Device::Gpu).unwrap();
        let y = {
            let _projection = train_trace::role(Role::Head(head(), HeadOp::Projection));
            x.try_matmul(&x).unwrap()
        };
        let z = {
            let _post = train_trace::role(Role::Head(head(), HeadOp::Post));
            y.try_exp().unwrap()
        };
        let (nodes, pos) = order::ordered(&[&z]);
        plan::liveness(&nodes, &pos, &[z.ptr_id()].into_iter().collect()).key
    };
    let stock = get_key();
    let _trace = train_trace::Scope::step(42);
    assert_eq!(stock, get_key());
}
