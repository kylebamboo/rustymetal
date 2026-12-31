use super::*;
use crate::array::{
    Prim, State,
    train_trace::{self, HeadOp, Role},
};
use crate::dpo::{DpoConfig, RefPolicyMode, policy_pair_nll_sums, ref_pair_nll_sums};
use crate::lora::{LOSS_CHUNK_ROWS_FORCE, trainable};
use crate::nn::TrainingCheckpointSchedule;
use crate::{Device, ExecMode, MatmulImpl};
use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::Ordering;

#[path = "../../../../tests/support/dpo_prefixflow_fixture.rs"]
mod fixture;
#[path = "../../../../tests/support/gemma4_safetensors.rs"]
mod gemma4_fixture;

const P: usize = 255;
const TEST_PATH: &str = "dpo::trainer::prefixflow::tests::";
const CHILD_CASE: &str = "RUSTYMETAL_PREFIXFLOW_UNIT_CHILD";

struct HeadChunkGuard(usize);

impl HeadChunkGuard {
    fn force(rows: usize) -> Self {
        let old = LOSS_CHUNK_ROWS_FORCE.load(Ordering::Relaxed);
        LOSS_CHUNK_ROWS_FORCE.store(rows, Ordering::Relaxed);
        Self(old)
    }
}

impl Drop for HeadChunkGuard {
    fn drop(&mut self) {
        LOSS_CHUNK_ROWS_FORCE.store(self.0, Ordering::Relaxed);
    }
}

fn in_child(test: &str, run: impl FnOnce() -> Result<()>) -> Result<()> {
    if std::env::var(CHILD_CASE).as_deref() == Ok(test) {
        return run();
    }
    let out = std::process::Command::new(
        std::env::current_exe().map_err(|e| Error::Internal(e.to_string()))?,
    )
    .args(["--exact", &format!("{TEST_PATH}{test}"), "--nocapture"])
    .env(CHILD_CASE, test)
    .output()
    .map_err(|e| Error::Internal(e.to_string()))?;
    assert!(
        out.status.success(),
        "child stdout:\n{}\nchild stderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stdout).contains("1 passed"));
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct Snapshot {
    masters: Vec<Vec<u32>>,
    leaves: Vec<Vec<u32>>,
    state: Vec<Vec<u32>>,
    steps: (u32, u32),
}

fn snapshot(model: &LlamaModel, trainer: &DpoTrainer) -> Result<Snapshot> {
    let t = trainable(model)?;
    Ok(Snapshot {
        masters: t
            .masters
            .iter()
            .map(Array::to_bits)
            .collect::<Result<_>>()?,
        leaves: t.leaves.iter().map(Array::to_bits).collect::<Result<_>>()?,
        state: trainer
            .optimizer()
            .state()
            .into_iter()
            .map(Array::to_bits)
            .collect::<Result<_>>()?,
        steps: (trainer.optimizer().steps(), trainer.dropout_step),
    })
}

fn stats_bits(stats: DpoStepStats) -> [u32; 8] {
    [
        stats.loss,
        stats.grad_norm,
        stats.chosen_reward,
        stats.rejected_reward,
        stats.margin,
        stats.reward_acc,
        stats.max_lora_frob,
        stats.max_lora_rms_frob,
    ]
    .map(f32::to_bits)
}

fn assert_forward_geometry(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    chunk: usize,
) -> Result<()> {
    let (p, [chosen, rejected]) =
        admitted_tokens(batch).ok_or_else(|| Error::Internal("fixture not admitted".into()))?;
    let (cos, sin, _, _) = model.generic_attention_geometry(0, p, chosen.len() as u64)?;
    let captured = model.capture_prefix(&chosen[..p], chosen.len())?;
    for (side, seq) in [(chosen, &batch.chosen), (rejected, &batch.rejected)] {
        let (full_cos, full_sin, _, _) =
            model.generic_attention_geometry(0, side.len(), side.len() as u64)?;
        assert_eq!(cos.to_bits()?, full_cos.try_slice(0, 0, p)?.to_bits()?);
        assert_eq!(sin.to_bits()?, full_sin.try_slice(0, 0, p)?.to_bits()?);
        if side.len() > p {
            let (suffix_cos, suffix_sin, _, _) =
                model.generic_attention_geometry(p as u32, side.len() - p, side.len() as u64)?;
            assert_eq!(
                suffix_cos.to_bits()?,
                full_cos.try_slice(0, p, side.len())?.to_bits()?
            );
            assert_eq!(
                suffix_sin.to_bits()?,
                full_sin.try_slice(0, p, side.len())?.to_bits()?
            );
        }
        let (rows, ids) = batch_targets(model, seq, p - 1)?;
        assert_eq!(rows, (0..(side.len() + 1 - p) as u32).collect::<Vec<_>>());
        let suffix = model.forward_prefixflow_suffix(&captured, &side[p..])?;
        let _scope = train_trace::Scope::step(1);
        let scores = target_nlls(model, &gather_target_rows(&suffix, &rows)?, &ids)?;
        let mut visited = HashSet::new();
        let mut chunks = BTreeSet::new();
        let mut attention = 0;
        let mut stack = vec![scores];
        while let Some(node) = stack.pop() {
            if !visited.insert(node.ptr_id()) {
                continue;
            }
            if let State::Pending { prim, inputs } = &*node.0.state() {
                if let Some(tag) = &node.0.train_trace
                    && let Role::Head(head, HeadOp::Projection) = tag.role
                    && matches!(prim, Prim::Matmul)
                {
                    chunks.insert(head.rows);
                }
                if let Prim::Attention { mask, .. } = prim {
                    attention += 1;
                    assert_eq!(
                        *mask,
                        crate::AttnMask::Causal {
                            offset: p as u32,
                            window: model.swa_window()?
                        }
                    );
                    assert_eq!(inputs[1].shape(), [1, 2, side.len(), 8]);
                    assert_eq!(inputs[2].shape(), inputs[1].shape());
                }
                stack.extend(inputs.iter().cloned());
            }
        }
        let expected_chunks = (0..rows.len())
            .step_by(chunk)
            .map(|lo| (lo, (lo + chunk).min(rows.len())))
            .collect();
        assert_eq!(chunks, expected_chunks);
        assert_eq!(attention, if side.len() == p { 0 } else { fixture::LAYERS });
        let live = model.hidden_states(side)?.try_slice(0, p - 1, side.len())?;
        assert_eq!(
            live.to_bits()?,
            suffix.to_bits()?,
            "predictor row bits at width {}",
            side.len()
        );
    }
    let life = captured.lifetime()?;
    assert!(!life.released());
    drop(captured);
    assert!(life.released());
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct Step {
    nll_bits: [u32; 2],
    grads: Vec<Vec<u32>>,
    stats: [u32; 8],
    state: Snapshot,
}

fn verify_step(
    dev: Device,
    batch: &PreferenceBatch,
    schedule: &TrainingCheckpointSchedule,
    expected: Option<[u32; 2]>,
) -> Result<Step> {
    let (mut model, family) = fixture::model(dev, 0.0, &["input_layernorm"])?;
    model.apply_checkpoint_schedule(schedule.clone())?;
    let mut trainer = DpoTrainer::new(&model, DpoConfig::dpo(0.37), 1e-3, 0.01)?;
    // Exercise the attached init-reference guard for the cached selective route.
    let indexed = if schedule.checkpoint_mask().is_some() {
        let (w, l) = policy_pair_nll_sums(&mut model, batch, RefPolicyMode::AttachedInitAdapter)?;
        trainer = trainer.with_ref_cache(w, l)?;
        true
    } else {
        false
    };
    let mode = expected.map_or(DpoPrefixFlowMode::Stock, |expected_bits| {
        DpoPrefixFlowMode::Candidate {
            model_type: Some(&family),
            expected_bits,
        }
    });
    let mut events = Vec::new();
    let mut observe = |e| events.push((e, crate::checkpoint::checkpoint_replay_count_for_test()));
    let mut probe = PrefixFlowProbe::new(mode, &mut observe);
    let stats =
        trainer.step_batch_inner(&mut model, batch, indexed.then_some(&[0]), Some(&mut probe))?;
    let grads = probe.grads;
    assert_eq!(model.training_checkpoint_schedule(), *schedule);
    assert!(grads.iter().flatten().any(|&bits| bits != 0));
    assert_eq!(events[0].0, DpoPrefixFlowEvent::PolicyForwardStart);
    let DpoPrefixFlowEvent::PolicyForwardDone {
        nll_bits,
        prefix_captures,
        prefix_layers,
        suffix_layers,
    } = events[1].0
    else {
        panic!("missing policy forward: {events:?}");
    };
    let captured = expected.is_some();
    assert_eq!(prefix_captures, usize::from(captured));
    let layers = if captured { fixture::LAYERS } else { 0 };
    assert_eq!(prefix_layers, layers);
    assert_eq!(
        suffix_layers,
        [batch.chosen.width(), batch.rejected.width()].map(|w| if w == P { 0 } else { layers })
    );
    let backward = usize::from(captured) + 2;
    if captured {
        assert_eq!(
            events[2],
            (
                DpoPrefixFlowEvent::PrefixReleased { all_released: true },
                events[0].1
            )
        );
    }
    assert_eq!(
        events[backward],
        (DpoPrefixFlowEvent::BackwardStart, events[0].1)
    );
    let replays = schedule.mask_selected_count().unwrap_or(fixture::LAYERS) as u64;
    assert_eq!(
        events[backward + 1],
        (
            DpoPrefixFlowEvent::ChosenBackwardDone,
            events[0].1 + replays
        )
    );
    assert_eq!(
        events[backward + 2],
        (DpoPrefixFlowEvent::BackwardDone, events[0].1 + 2 * replays)
    );
    assert_eq!(
        events[backward + 3],
        (DpoPrefixFlowEvent::UpdateDone, events[0].1 + 2 * replays)
    );
    Ok(Step {
        nll_bits,
        grads,
        stats: stats_bits(stats),
        state: snapshot(&model, &trainer)?,
    })
}

#[test]
fn dpo_prefixflow_exact_schedule() -> Result<()> {
    in_child("dpo_prefixflow_exact_schedule", check_schedule)
}

fn check_schedule() -> Result<()> {
    let _chunk = HeadChunkGuard::force(3);
    let schedules = [
        TrainingCheckpointSchedule::Interval(1),
        TrainingCheckpointSchedule::Mask(vec![true, true, false]),
    ];
    for rejected_width in [259, P] {
        let batch = fixture::batch(P, 262, rejected_width)?;
        for schedule in &schedules {
            let live = verify_step(Device::Cpu, &batch, schedule, None)?;
            assert_eq!(
                verify_step(Device::Cpu, &batch, schedule, Some(live.nll_bits))?,
                live
            );
            #[cfg(target_os = "macos")]
            {
                assert_eq!(verify_step(Device::Gpu, &batch, schedule, None)?, live);
                assert_eq!(
                    verify_step(Device::Gpu, &batch, schedule, Some(live.nll_bits))?,
                    live
                );
            }
        }
        let (mut model, _) = fixture::model(Device::Cpu, 0.0, &[])?;
        assert_forward_geometry(&model, &batch, 3)?;
        model.config.sliding_window = Some(17);
        assert_forward_geometry(&model, &batch, 3)?;
    }
    // For finite values the operands may be commuted without changing bits. Check the
    // structure too, including the cast boundary after the two VJPs have produced their leaves.
    let code = include_str!("../sequential.rs");
    let (combine, widen) = code
        .split_once("let grads = widen_saved_grads")
        .ok_or_else(|| Error::Internal("missing widening".into()))?;
    assert!(combine.contains("let grads = grads_l\n            .iter()\n            .zip(&grads_w)\n            .map(|(l, w)| l.try_binary(w, BinaryOp::Add))"));
    assert!(widen.contains("Ok((loss_sum, grads, rw, rl))"));
    let add = reference::ops::add;
    let [a, b, c, d] = [16_777_216.0, 1.0, -16_777_216.0, 0.0];
    assert_eq!(add(add(c, d), add(a, b)).to_bits(), 0.0_f32.to_bits());
    assert_eq!(add(add(c, a), add(d, b)).to_bits(), 1.0_f32.to_bits());
    Ok(())
}

fn assert_fallback(
    build: impl Fn() -> Result<LlamaModel>,
    batch: &PreferenceBatch,
    model_type: Option<&str>,
    schedule: TrainingCheckpointSchedule,
) -> Result<()> {
    let mut observed = Vec::new();
    let run = |mut model: LlamaModel, mode, observe: &mut dyn FnMut(DpoPrefixFlowEvent)| {
        model.apply_checkpoint_schedule(schedule.clone())?;
        let mut trainer = DpoTrainer::new(&model, DpoConfig::default(), 1e-3, 0.0)?;
        let stats = match mode {
            Some(mode) => {
                trainer.step_batch_prefixflow_probe(&mut model, batch, None, mode, observe)?
            }
            None => trainer.step_batch(&mut model, batch)?,
        };
        Ok::<_, Error>((stats_bits(stats), snapshot(&model, &trainer)?))
    };
    let stock = run(build()?, None, &mut |_| {})?;
    let candidate = run(
        build()?,
        Some(DpoPrefixFlowMode::Candidate {
            model_type,
            expected_bits: [0, 0],
        }),
        &mut |event| observed.push(event),
    )?;
    assert_eq!(candidate, stock);
    assert!(!observed.iter().any(|e| matches!(
        e,
        DpoPrefixFlowEvent::PrefixReleased { .. }
            | DpoPrefixFlowEvent::PolicyForwardDone {
                prefix_captures: 1..,
                ..
            }
    )));
    Ok(())
}

#[test]
fn dpo_prefixflow_exact_schedule_silent_fallback() -> Result<()> {
    in_child(
        "dpo_prefixflow_exact_schedule_silent_fallback",
        check_schedule_silent_fallback,
    )
}

fn check_schedule_silent_fallback() -> Result<()> {
    let interval = TrainingCheckpointSchedule::Interval(1);
    let batch = fixture::batch(P, 262, 259)?;
    let model = || fixture::model(Device::Cpu, 0.0, &[]).map(|(m, _)| m);
    let dropout = || fixture::model(Device::Cpu, 0.15, &[]).map(|(m, _)| m);
    let head = || fixture::model(Device::Cpu, 0.0, &["lm_head"]).map(|(m, _)| m);
    let dynamic = |device| {
        let (mut m, _) = fixture::model(device, 0.0, &[])?;
        m.config.rope_scaling = crate::rope::Scaling::Dynamic {
            factor: 2.0,
            max_position_embeddings: 128.0,
        };
        Ok(m)
    };
    let flash = || {
        let mut m = model()?;
        m.attn_impl = crate::AttnImpl::Flash;
        Ok(m)
    };
    let media = || -> Result<LlamaModel> {
        let mut m = model()?;
        m.media = Some(std::sync::Arc::new(crate::vision::media::MediaStore::new(
            999, 0,
        )));
        Ok(m)
    };
    for build in [
        &dropout as &dyn Fn() -> Result<LlamaModel>,
        &head,
        &|| dynamic(Device::Cpu),
        &flash,
    ] {
        assert_fallback(build, &batch, Some("qwen3"), interval.clone())?;
    }
    #[cfg(target_os = "macos")]
    {
        let gpu_dropout = || fixture::model(Device::Gpu, 0.15, &[]).map(|(m, _)| m);
        assert_fallback(gpu_dropout, &batch, Some("qwen3"), interval.clone())?;
        assert_fallback(
            || dynamic(Device::Gpu),
            &batch,
            Some("qwen3"),
            interval.clone(),
        )?;
    }
    for family in [None, Some("mistral"), Some("gemma4"), Some("Qwen3")] {
        assert_fallback(model, &batch, family, interval.clone())?;
    }
    assert_fallback(
        model,
        &batch,
        Some("qwen3"),
        TrainingCheckpointSchedule::Mask(vec![false; fixture::LAYERS]),
    )?;

    let gemma_dir = crate::tmp_path::TmpPath::dir("dpo_prefixflow", "gemma4");
    gemma4_fixture::write_checkpoint(&gemma_dir);
    let gemma = || {
        let mut m = LlamaModel::load(&gemma_dir, Device::Cpu)?;
        let ad = crate::lora::LoraAdapter::new(&m, crate::lora::LoraConfig::default())?;
        ad.install_into(&mut m)?;
        Ok(m)
    };
    let short = fixture::batch(5, 8, 7)?;
    assert_fallback(gemma, &short, Some("gemma4"), interval.clone())?;
    // The structural guard must reject Gemma 4 even if a caller supplies a wrong witness.
    assert!(!gemma()?.prefixflow_eligible(Some("qwen3"), [8, 7]));

    let adapter = model()?
        .adapter
        .ok_or_else(|| Error::Internal("fixture: missing adapter".into()))?;
    {
        let _override = crate::lora::override_adapter(Some(std::sync::Arc::new(adapter)));
        assert_fallback(model, &short, Some("qwen3"), interval.clone())?;
    }
    let one = fixture::pair(5, 8, 7)?;
    let multi = PreferenceBatch::new(vec![one.clone(), one.clone()], 0)?;
    assert_fallback(model, &multi, Some("qwen3"), interval.clone())?;
    let zero = PreferenceBatch::single(crate::dpo::PreferencePair {
        prompt_len: 0,
        ..one.clone()
    })?;
    assert_fallback(model, &zero, Some("qwen3"), interval.clone())?;
    let mut invalid = one;
    invalid.rejected_tokens[0] = (invalid.rejected_tokens[0] + 1) % fixture::VOCAB as u32;
    let mismatched = PreferenceBatch::single(invalid)?;
    assert_fallback(model, &mismatched, Some("qwen3"), interval.clone())?;

    let mut out_of_range = batch.clone();
    out_of_range.singleton_prompt_len = Some(263);
    assert_fallback(model, &out_of_range, Some("qwen3"), interval.clone())?;
    let mut wrong_counts = batch.clone();
    wrong_counts.singleton_prompt_len = Some(P - 1);
    assert_fallback(model, &wrong_counts, Some("qwen3"), interval)?;

    let mut fast = model()?;
    let mut trainer = DpoTrainer::new(&fast, DpoConfig::default(), 1e-3, 0.0)?;
    fast.exec_mode = ExecMode::Fast;
    assert!(!fast.prefixflow_eligible(Some("qwen3"), [262, 259]));
    let mode = DpoPrefixFlowMode::Candidate {
        model_type: Some("qwen3"),
        expected_bits: [0, 0],
    };
    let expected = "LoRA training requires ExecMode::Exact and MatmulImpl::Exact (T2)";
    assert!(
        matches!(trainer.step_batch(&mut fast, &batch), Err(Error::Unsupported(s)) if s == expected)
    );
    assert!(
        matches!(trainer.step_batch_prefixflow_probe(&mut fast, &batch, None, mode, &mut |_| panic!("ineligible; no phase should run")),
        Err(Error::Unsupported(s)) if s == expected)
    );
    let mut media = media()?;
    media.apply_checkpoint_schedule(TrainingCheckpointSchedule::Interval(1))?;
    assert!(!media.prefixflow_eligible(Some("qwen3"), [262, 259]));
    let expected = "activation checkpoint replay is not supported on this architecture";
    assert!(
        matches!(trainer.step_batch(&mut media, &batch), Err(Error::Unsupported(s)) if s == expected)
    );
    assert!(
        matches!(trainer.step_batch_prefixflow_probe(&mut media, &batch, None, mode, &mut |_| {}),
        Err(Error::Unsupported(s)) if s == expected)
    );
    fast.exec_mode = ExecMode::Exact;
    fast.matmul_impl = MatmulImpl::SplitK;
    assert!(!fast.prefixflow_eligible(Some("qwen3"), [262, 259]));
    Ok(())
}

#[test]
fn dpo_prefixflow_exact_schedule_rollback() -> Result<()> {
    in_child(
        "dpo_prefixflow_exact_schedule_rollback",
        check_schedule_rollback,
    )
}

fn check_schedule_rollback() -> Result<()> {
    let batch = fixture::batch(P, 262, 259)?;
    let schedule = TrainingCheckpointSchedule::Mask(vec![true, true, false]);
    let expected = verify_step(Device::Cpu, &batch, &schedule, None)?.nll_bits;
    let (mut model, family) = fixture::model(Device::Cpu, 0.0, &["input_layernorm"])?;
    model.apply_checkpoint_schedule(schedule.clone())?;
    let mut trainer = DpoTrainer::new(&model, DpoConfig::dpo(0.37), 1e-3, 0.01)?;
    let before = snapshot(&model, &trainer)?;
    for side in 0..2 {
        let mut bits = expected;
        bits[side] ^= 1;
        let mut events = Vec::new();
        let result = trainer.step_batch_prefixflow_probe(
            &mut model,
            &batch,
            None,
            DpoPrefixFlowMode::Candidate {
                model_type: Some(&family),
                expected_bits: bits,
            },
            &mut |event| events.push(event),
        );
        assert!(
            matches!(result, Err(Error::Internal(s)) if s == "prefixflow: Exact DPO parity check failed")
        );
        assert!(matches!(
            events.as_slice(),
            [
                DpoPrefixFlowEvent::PolicyForwardStart,
                DpoPrefixFlowEvent::PolicyForwardDone {
                    prefix_captures: 1,
                    ..
                },
                DpoPrefixFlowEvent::PrefixReleased { all_released: true },
            ]
        ));
        assert_eq!(snapshot(&model, &trainer)?, before);
        assert_eq!(model.training_checkpoint_schedule(), schedule);
        assert!(matches!(
            model.active_adapter(),
            crate::lora::ActiveAdapter::Model(_)
        ));
    }

    let (rw, rl) = ref_pair_nll_sums(&mut model, &batch)?;
    let mut trainer = trainer.with_ref_cache(rw, rl)?;
    let expected = format!("target token id {0} >= vocabulary size {0}", fixture::VOCAB);

    let mut combined = fixture::pair(P, 262, 259)?;
    let bad_prompt = fixture::VOCAB as u32 + 1;
    combined.chosen_tokens[0] = bad_prompt;
    combined.rejected_tokens[0] = bad_prompt;
    let last = combined.chosen_tokens.len() - 1;
    combined.chosen_tokens[last] = fixture::VOCAB as u32;
    let combined = PreferenceBatch::single(combined)?;
    assert!(
        matches!(trainer.step_batch_indexed(&mut model, &combined, &[0]),
        Err(Error::InvalidArgument(s)) if s == expected)
    );
    let mut events = Vec::new();
    let result = trainer.step_batch_prefixflow_probe(
        &mut model,
        &combined,
        Some(&[0]),
        DpoPrefixFlowMode::Candidate {
            model_type: Some(&family),
            expected_bits: [0, 0],
        },
        &mut |event| events.push(event),
    );
    assert!(
        matches!(&result, Err(Error::InvalidArgument(s)) if s == &expected),
        "expected {expected}, got {result:?}"
    );
    assert_eq!(events, [DpoPrefixFlowEvent::PolicyForwardStart]);
    assert_eq!(snapshot(&model, &trainer)?, before);
    assert_eq!(model.training_checkpoint_schedule(), schedule);

    let mut invalid = fixture::pair(P, 262, 259)?;
    let last = invalid.rejected_tokens.len() - 1;
    invalid.rejected_tokens[last] = fixture::VOCAB as u32;
    let invalid = PreferenceBatch::single(invalid)?;
    assert!(
        matches!(trainer.step_batch_indexed(&mut model, &invalid, &[0]),
        Err(Error::InvalidArgument(s)) if s == expected)
    );
    let mut events = Vec::new();
    let result = trainer.step_batch_prefixflow_probe(
        &mut model,
        &invalid,
        Some(&[0]),
        DpoPrefixFlowMode::Candidate {
            model_type: Some(&family),
            expected_bits: [0, 0],
        },
        &mut |event| events.push(event),
    );
    assert!(matches!(result, Err(Error::InvalidArgument(s)) if s == expected));
    assert_eq!(
        events,
        [
            DpoPrefixFlowEvent::PolicyForwardStart,
            DpoPrefixFlowEvent::PrefixReleased { all_released: true },
        ]
    );
    assert_eq!(snapshot(&model, &trainer)?, before);
    assert_eq!(model.training_checkpoint_schedule(), schedule);
    Ok(())
}
