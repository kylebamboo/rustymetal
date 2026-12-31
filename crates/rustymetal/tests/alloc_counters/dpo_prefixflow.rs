//! One synchronized Exact DPO update per arm. Memory telemetry is sampled in a separate
//! matched pass to keep synchronous host/Metal counters outside the timed comparison.

#[path = "../support/dpo_prefixflow_fixture.rs"]
mod fixture;

use crate::TELEMETRY_LOCK;
use rustymetal::dpo::{
    DpoConfig, DpoPrefixFlowEvent, DpoPrefixFlowMode, DpoStepStats, DpoTrainer, PreferenceBatch,
    ref_pair_nll_sums,
};
use rustymetal::extent::checkpoint_replay_count_for_test;
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::preflight::PeakMemTracer;
use rustymetal::{Array, Device, Error, Result, alloc};
use std::time::{Duration, Instant};

const BELOW_THRESHOLD: &str = "prefixflow: measured benefit below threshold";
const DIAGNOSTIC_READY: &str = "prefixflow: measured benefit meets threshold";

#[derive(Debug)]
struct PhaseMemory {
    phase: &'static str,
    live: isize,
    peak_over_start: isize,
    metal: u64,
    metal_peak: u64,
    host_wired: u64,
    host_compressed: u64,
    host_reclaimable: u64,
    task_footprint: u64,
}

impl PhaseMemory {
    fn read(phase: &'static str, start: isize, tracer: &PeakMemTracer) -> Result<Self> {
        let sample = tracer.read_now();
        let (Some(metal), Some(metal_peak), Some(vm), Some(task)) = (
            sample.metal_alloc_bytes,
            sample.peak_metal_alloc_bytes,
            sample.vm,
            kernels::metal::host::self_vm_footprint(),
        ) else {
            return Err(Error::Internal(
                "prefixflow: incomplete memory sample".into(),
            ));
        };
        let peak_over_start = alloc::peak_bytes() - start;
        let live = alloc::live_bytes();
        if peak_over_start < 0
            || live <= 0
            || metal == 0
            || metal_peak < metal
            || vm.page_size == 0
            || task.phys_footprint == 0
        {
            return Err(Error::Internal("prefixflow: invalid memory sample".into()));
        }
        Ok(Self {
            phase,
            live,
            peak_over_start,
            metal,
            metal_peak,
            host_wired: vm.wired_bytes,
            host_compressed: vm.compressor_bytes,
            host_reclaimable: vm.available_bytes(),
            task_footprint: task.phys_footprint,
        })
    }

    fn print(&self) {
        println!(
            "  {} live={} peak_delta={} metal={} metal_peak={} host_wired={} host_compressed={} host_reclaimable={} task_footprint={}",
            self.phase,
            self.live,
            self.peak_over_start,
            self.metal,
            self.metal_peak,
            self.host_wired,
            self.host_compressed,
            self.host_reclaimable,
            self.task_footprint
        );
    }
}

#[derive(Debug, PartialEq, Eq)]
struct StepBits {
    stats: [u32; 8],
    counts: [usize; 2],
    steps: u32,
    params_and_moments: Vec<Vec<u32>>,
}

fn step_bits(model: &LlamaModel, trainer: &DpoTrainer, stats: DpoStepStats) -> Result<StepBits> {
    let adapter = model
        .adapter
        .as_ref()
        .ok_or_else(|| Error::Internal("prefixflow fixture: missing adapter".into()))?;
    let params = adapter.params();
    let installed = model.layers.iter().map(|layer| &layer.input_norm.weight);
    let params_and_moments = params
        .iter()
        .chain(installed)
        .chain(trainer.optimizer().state())
        .map(Array::to_bits)
        .collect::<Result<_>>()?;
    Ok(StepBits {
        stats: [
            stats.loss,
            stats.grad_norm,
            stats.chosen_reward,
            stats.rejected_reward,
            stats.margin,
            stats.reward_acc,
            stats.max_lora_frob,
            stats.max_lora_rms_frob,
        ]
        .map(f32::to_bits),
        counts: [stats.pairs, stats.clamped_lora_modules],
        steps: trainer.optimizer().steps(),
        params_and_moments,
    })
}

fn qualifies(
    live_peak: u64,
    live_time: Duration,
    candidate_peak: u64,
    candidate_time: Duration,
) -> bool {
    let (peak, candidate) = (u128::from(live_peak), u128::from(candidate_peak));
    let (wall, candidate_wall) = (live_time.as_nanos(), candidate_time.as_nanos());
    (candidate * 100 <= peak * 85 && candidate_wall <= wall)
        || (candidate_wall * 100 <= wall * 90 && candidate <= peak)
}

fn assert_payback_boundaries() {
    let live = Duration::from_nanos(100);
    let time = Duration::from_nanos;
    assert!(qualifies(100, live, 85, time(100)));
    assert!(!qualifies(100, live, 86, time(100)));
    assert!(!qualifies(100, live, 85, time(101)));
    assert!(qualifies(100, live, 100, time(90)));
    assert!(!qualifies(100, live, 100, time(91)));
    assert!(!qualifies(100, live, 101, time(90)));
}

struct Arm {
    nll_bits: [u32; 2],
    warm: StepBits,
    step: StepBits,
    live_start: isize,
    peak_delta: u64,
    wall: Duration,
    backward_peak: bool,
    dispatches: [usize; 3],
    samples: Vec<PhaseMemory>,
}

#[derive(Debug)]
struct Boundary {
    phase: DpoPrefixFlowEvent,
    dispatches: usize,
    live_peak: isize,
    replays: u64,
}

fn find_event(
    events: &[Boundary],
    matches: impl Fn(DpoPrefixFlowEvent) -> bool,
) -> Result<&Boundary> {
    events
        .iter()
        .find(|e| matches(e.phase))
        .ok_or_else(|| Error::Internal("prefixflow: missing step boundary".into()))
}

fn run_arm(
    dev: Device,
    batch: &PreferenceBatch,
    warm_batch: &PreferenceBatch,
    schedule: &TrainingCheckpointSchedule,
    expected_bits: Option<[u32; 2]>,
    diagnostics: bool,
) -> Result<Arm> {
    let (mut model, family) = fixture::model(dev, 0.0, &["input_layernorm"])?;
    model.apply_checkpoint_schedule(schedule.clone())?;
    let mut trainer = DpoTrainer::new(&model, DpoConfig::dpo(0.37), 1e-3, 0.01)?;
    let warm_stats = trainer.step_batch(&mut model, warm_batch)?;
    let warm = step_bits(&model, &trainer, warm_stats)?;
    // Both arms use the same detached reference mode, with materialized scores before timing.
    let (rw, rl) = ref_pair_nll_sums(&mut model, batch)?;
    let mut trainer = trainer.with_ref_cache(rw, rl)?;
    alloc::clear_cache();
    let live_start = alloc::live_bytes();
    alloc::reset_peak();
    let tracer = diagnostics.then(PeakMemTracer::start);
    let mut samples = Vec::new();
    if let Some(tracer) = &tracer {
        samples.push(PhaseMemory::read("start", live_start, tracer)?);
    }
    let mode = expected_bits.map_or(DpoPrefixFlowMode::Stock, |expected_bits| {
        DpoPrefixFlowMode::Candidate {
            model_type: Some(&family),
            expected_bits,
        }
    });
    let mut events = Vec::with_capacity(7);
    let mut memory_error = None;
    let replay_start = checkpoint_replay_count_for_test();
    let start = Instant::now();
    let stats =
        trainer.step_batch_prefixflow_probe(&mut model, batch, Some(&[0]), mode, &mut |phase| {
            events.push(Boundary {
                phase,
                dispatches: alloc::dispatches(),
                live_peak: alloc::peak_bytes(),
                replays: checkpoint_replay_count_for_test(),
            });
            let Some(tracer) = &tracer else { return };
            let label = match phase {
                DpoPrefixFlowEvent::PolicyForwardStart => return,
                DpoPrefixFlowEvent::PolicyForwardDone { .. } => "policy_forward",
                DpoPrefixFlowEvent::PrefixReleased { .. } => "prefix_released",
                DpoPrefixFlowEvent::BackwardStart => "backward_start",
                DpoPrefixFlowEvent::ChosenBackwardDone => "chosen_backward",
                DpoPrefixFlowEvent::BackwardDone => "backward_done",
                DpoPrefixFlowEvent::UpdateDone => "update_done",
            };
            match PhaseMemory::read(label, live_start, tracer) {
                Ok(sample) => samples.push(sample),
                Err(e) => memory_error = Some(e),
            }
        })?;
    // DPO evaluates both VJPs and commits evaluated parameters and moments before returning.
    let wall = start.elapsed();
    let peak = alloc::peak_bytes();
    if let Some(err) = memory_error {
        return Err(err);
    }
    let peak_delta = u64::try_from(peak - live_start)
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| Error::Internal("prefixflow: invalid incremental allocator peak".into()))?;
    assert!(!wall.is_zero());
    let forward_start = find_event(&events, |e| e == DpoPrefixFlowEvent::PolicyForwardStart)?;
    let forward = find_event(&events, |e| {
        matches!(e, DpoPrefixFlowEvent::PolicyForwardDone { .. })
    })?;
    let DpoPrefixFlowEvent::PolicyForwardDone {
        nll_bits,
        prefix_captures,
        prefix_layers,
        suffix_layers,
    } = forward.phase
    else {
        return Err(Error::Internal("prefixflow: missing policy readout".into()));
    };
    if let Some(expected) = expected_bits {
        assert_eq!(nll_bits, expected);
        // Assert on the measured arm itself so silent fallback cannot earn a timing pass.
        assert_eq!(prefix_captures, 1);
        assert_eq!(prefix_layers, fixture::LAYERS);
        assert_eq!(suffix_layers, [fixture::LAYERS; 2]);
        let release = find_event(&events, |e| {
            matches!(e, DpoPrefixFlowEvent::PrefixReleased { all_released: true })
        })?;
        assert_eq!(release.dispatches, forward.dispatches);
    } else {
        assert_eq!(prefix_captures, 0);
        assert_eq!(prefix_layers, 0);
        assert_eq!(suffix_layers, [0; 2]);
    }
    let backward_start = find_event(&events, |e| e == DpoPrefixFlowEvent::BackwardStart)?;
    let chosen_done = find_event(&events, |e| e == DpoPrefixFlowEvent::ChosenBackwardDone)?;
    let backward_done = find_event(&events, |e| e == DpoPrefixFlowEvent::BackwardDone)?;
    let replays = schedule.mask_selected_count().unwrap_or(fixture::LAYERS) as u64;
    assert_eq!(forward.replays, replay_start);
    assert_eq!(chosen_done.replays - backward_start.replays, replays);
    assert_eq!(backward_done.replays - chosen_done.replays, replays);
    let dispatches = [
        forward.dispatches - forward_start.dispatches,
        chosen_done.dispatches - backward_start.dispatches,
        backward_done.dispatches - chosen_done.dispatches,
    ];
    let backward_peak = backward_done.live_peak == peak && peak > backward_start.live_peak;
    assert_eq!(model.training_checkpoint_schedule(), *schedule);
    let step = step_bits(&model, &trainer, stats)?;
    Ok(Arm {
        nll_bits,
        warm,
        step,
        live_start,
        peak_delta,
        wall,
        backward_peak,
        dispatches,
        samples,
    })
}

fn paired_arms(
    dev: Device,
    batch: &PreferenceBatch,
    warm: &PreferenceBatch,
    schedule: &TrainingCheckpointSchedule,
    diagnostics: bool,
) -> Result<(Arm, Arm)> {
    let live = run_arm(dev, batch, warm, schedule, None, diagnostics)?;
    let candidate = run_arm(dev, batch, warm, schedule, Some(live.nll_bits), diagnostics)?;
    assert_eq!(live.warm, candidate.warm);
    assert_eq!(live.step, candidate.step);
    assert_eq!(live.live_start, candidate.live_start);
    assert_eq!(live.dispatches[1..], candidate.dispatches[1..]);
    if dev == Device::Cpu {
        assert_eq!(live.dispatches, [0; 3]);
        assert_eq!(candidate.dispatches, [0; 3]);
    } else {
        assert!(live.dispatches.into_iter().all(|n| n > 0));
        assert!(candidate.dispatches.into_iter().all(|n| n > 0));
    }
    Ok((live, candidate))
}

#[test]
fn dpo_prefixflow_one_step_ablation() -> Result<()> {
    let _serial = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_payback_boundaries();
    let (p, chosen, rejected) = (3072, 4096, 3840);
    let batch = fixture::batch(p, chosen, rejected)?;
    let warm = fixture::batch(64, 80, 72)?;
    let (model, family) = fixture::model(Device::Gpu, 0.0, &[])?;
    let mask = model.deterministic_checkpoint_mask(2)?;
    drop(model);
    let device = kernels::metal::Device::system_default()?;
    let version = std::process::Command::new("sw_vers")
        .arg("-buildVersion")
        .output()
        .map_err(|e| Error::Internal(e.to_string()))?;
    let git = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .map_err(|e| Error::Internal(e.to_string()))?;
    assert!(version.status.success() && git.status.success());
    let chip = device.name();
    let os_build = String::from_utf8_lossy(&version.stdout);
    let os_build = os_build.trim();
    println!(
        "prefixflow device={:?} os_build={} head={} model={family}/bf16-gqa adapter=lora-r2 seed=4815 refs=detached-cached pool_cap={} B=1 P={p} T_chosen={chosen} T_rejected={rejected}",
        chip,
        os_build,
        String::from_utf8_lossy(&git.stdout).trim(),
        alloc::max_cached_bytes()
    );

    for schedule in [
        TrainingCheckpointSchedule::Interval(1),
        TrainingCheckpointSchedule::Mask(mask),
    ] {
        let small = fixture::batch(255, 262, 259)?;
        paired_arms(Device::Cpu, &small, &warm, &schedule, false)?;
        let (live, candidate) = paired_arms(Device::Gpu, &small, &warm, &schedule, false)?;
        // Exact default Metal routes for this BF16 GQA fixture on the measured target chip.
        // Other chips still check the replays and the stock/candidate backward counts above.
        if chip == "Apple M3 Ultra" && os_build == "26C62" {
            let (chosen_vjp, rejected_vjp_add) = if schedule.checkpoint_mask().is_some() {
                (637, 662)
            } else {
                (681, 701)
            };
            assert_eq!(live.dispatches, [228, chosen_vjp, rejected_vjp_add]);
            assert_eq!(candidate.dispatches, [345, chosen_vjp, rejected_vjp_add]);
        }
        println!(
            "prefixflow {schedule:?} 255/262/259 dispatches (forward/chosen VJP/rejected VJP+add) live={:?} candidate={:?}",
            live.dispatches, candidate.dispatches
        );

        // The two diagnostics also warm the exact target-shape kernels before timed collection.
        let (diagnostic_live, diagnostic_candidate) =
            paired_arms(Device::Gpu, &batch, &warm, &schedule, true)?;
        let (live, candidate) = paired_arms(Device::Gpu, &batch, &warm, &schedule, false)?;
        assert_eq!(diagnostic_live.step, live.step);
        assert_eq!(diagnostic_candidate.step, candidate.step);
        for (name, measured, diagnostic) in [
            ("live", &live, &diagnostic_live),
            ("candidate", &candidate, &diagnostic_candidate),
        ] {
            println!(
                "prefixflow {schedule:?} {name} wall_ns={} live={} peak_delta={} backward_peak={} dispatches={:?}",
                measured.wall.as_nanos(),
                measured.live_start,
                measured.peak_delta,
                measured.backward_peak,
                measured.dispatches
            );
            for sample in &diagnostic.samples {
                sample.print();
            }
        }
        let report = if qualifies(
            live.peak_delta,
            live.wall,
            candidate.peak_delta,
            candidate.wall,
        ) {
            DIAGNOSTIC_READY
        } else {
            BELOW_THRESHOLD
        };
        println!("prefixflow {schedule:?} {report}");
    }
    Ok(())
}
