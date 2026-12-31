//! `TELEMETRY_LOCK`-isolated in-process Slice T2 parity, counter invariance, observer I/O error
//! propagation, multi-step streaming trace, mid-write cleanup, and RAII guard tests.

use crate::TELEMETRY_LOCK;
use crate::tmp_path::TmpPath;
use reference::rng::Rng;
use rustymetal::dpo::{
    DpoAccumulationEvent, DpoConfig, DpoStepStats, DpoTrainer, PreferenceBatch, PreferencePair,
    RefPolicyMode, compute_ref_nlls_with_mode,
};
use rustymetal::lora::telemetry::{
    DpoMicroBatchFields, KernelTraceFile, KernelTraceGuard, KernelTraceHeader, MicroBatchSpec,
    OptStepEvent, StepTelemetryBuffer, TelemetryJsonlWriter, TrainingTelemetrySession,
};
use rustymetal::lora::{AccumulationEvent, Batch, LoraAdapter, LoraConfig, LoraTrainer, StepStats};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, Error, alloc, json};
use std::collections::HashMap;
use std::io::{self, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};

pub(super) fn tiny_model(dev: Device, seed: u64) -> LlamaModel {
    let (v, d, h, hkv, hd, f, l) = (32usize, 32usize, 2usize, 2usize, 16usize, 64usize, 1usize);
    let cfg_s = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{l},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":false}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
    let mut r = Rng::new(seed);
    let mut map = HashMap::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        map.insert(name.to_string(), Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight", &[v, d], 0.5, 0.0);
    for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        add(&format!("model.layers.0.self_attn.{n}.weight"), &[d, d], 0.25, 0.0);
    }
    add("model.layers.0.self_attn.q_norm.weight", &[hd], 0.1, 1.0);
    add("model.layers.0.self_attn.k_norm.weight", &[hd], 0.1, 1.0);
    add("model.layers.0.mlp.gate_proj.weight", &[f, d], 0.25, 0.0);
    add("model.layers.0.mlp.up_proj.weight", &[f, d], 0.25, 0.0);
    add("model.layers.0.mlp.down_proj.weight", &[d, f], 0.25, 0.0);
    add("model.layers.0.input_layernorm.weight", &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight", &[d], 0.1, 1.0);
    add("model.norm.weight", &[d], 0.1, 1.0);
    add("lm_head.weight", &[v, d], 0.25, 0.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap()
}

fn lora_cfg() -> LoraConfig {
    LoraConfig { r: 2, alpha: 4.0, seed: 11, ..LoraConfig::default() }
}

type StateSnap = (Vec<Vec<u32>>, Vec<Vec<u32>>, Vec<Vec<u32>>);

fn snap_lora(m: &LlamaModel, tr: &LoraTrainer) -> StateSnap {
    let params = m.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect();
    let (ms, vs) = tr.adamw().unwrap().moments();
    (params, ms.iter().map(|a| a.to_bits().unwrap()).collect(), vs.iter().map(|a| a.to_bits().unwrap()).collect())
}

fn snap_dpo(m: &LlamaModel, tr: &DpoTrainer) -> StateSnap {
    let params = m.adapter.as_ref().unwrap().params().iter().map(|a| a.to_bits().unwrap()).collect();
    let (ms, vs) = tr.adamw().unwrap().moments();
    (params, ms.iter().map(|a| a.to_bits().unwrap()).collect(), vs.iter().map(|a| a.to_bits().unwrap()).collect())
}

fn assert_lora_stats_bits(a: &StepStats, b: &StepStats, label: &str) {
    assert_eq!(a.loss.to_bits(), b.loss.to_bits(), "{label}: loss");
    assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits(), "{label}: grad_norm");
    assert_eq!(a.targets, b.targets, "{label}: targets");
}

fn assert_dpo_stats_bits(a: &DpoStepStats, b: &DpoStepStats, label: &str) {
    assert_eq!(a.loss.to_bits(), b.loss.to_bits(), "{label}: loss");
    assert_eq!(a.grad_norm.to_bits(), b.grad_norm.to_bits(), "{label}: grad_norm");
    assert_eq!(a.chosen_reward.to_bits(), b.chosen_reward.to_bits(), "{label}: chosen_reward");
    assert_eq!(a.rejected_reward.to_bits(), b.rejected_reward.to_bits(), "{label}: rejected_reward");
    assert_eq!(a.margin.to_bits(), b.margin.to_bits(), "{label}: margin");
    assert_eq!(a.reward_acc.to_bits(), b.reward_acc.to_bits(), "{label}: reward_acc");
    assert_eq!(a.pairs, b.pairs, "{label}: pairs");
}

fn sample_batches() -> Vec<Batch> {
    vec![
        Batch::single(&[1, 2, 3, 4, 5, 6], &[false, false, true, true, true, true]).unwrap(),
        Batch::single(&[2, 3, 4, 5, 6, 7, 8], &[false, false, true, true, true, true, true]).unwrap(),
    ]
}

fn sample_pairs() -> Vec<PreferencePair> {
    vec![
        PreferencePair::new(2, vec![1, 2, 3, 4, 5], vec![1, 2, 6, 7, 8]).unwrap(),
        PreferencePair::new(2, vec![2, 3, 4, 5, 6, 7], vec![2, 3, 8, 9, 10]).unwrap(),
    ]
}

#[test]
fn lora_telemetry_and_trace_zero_ulp_and_zero_dispatch_delta() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let batches = sample_batches();

    for accum in [1usize, 2usize] {
        // 1. Baseline OFF
        let mut m_off = tiny_model(Device::Gpu, 77);
        LoraAdapter::new(&m_off, lora_cfg()).unwrap().install_into(&mut m_off).unwrap();
        let mut tr_off = LoraTrainer::new(&m_off, 2e-3, 0.0).unwrap();
        let (d0, cb0) = (alloc::dispatches(), alloc::command_buffers());
        let st_off = if accum == 1 {
            tr_off.step_batch(&mut m_off, &batches[0]).unwrap()
        } else {
            tr_off.step_accum(&mut m_off, &batches).unwrap()
        };
        let (disp_off, cb_off) = (alloc::dispatches() - d0, alloc::command_buffers() - cb0);
        let snap_off = snap_lora(&m_off, &tr_off);

        // 2. Telemetry observer ON (no trace): must have 0-ULP and 0-delta dispatches/CBs
        let mut m_on = tiny_model(Device::Gpu, 77);
        LoraAdapter::new(&m_on, lora_cfg()).unwrap().install_into(&mut m_on).unwrap();
        let mut tr_on = LoraTrainer::new(&m_on, 2e-3, 0.0).unwrap();
        let specs: Vec<MicroBatchSpec> = batches[..accum]
            .iter()
            .enumerate()
            .map(|(i, b)| MicroBatchSpec { example_idx: i as u64, seq_width: b.width() as u64, supervised_tokens: b.targets() as u64 })
            .collect();
        let mut buf = StepTelemetryBuffer::new(1, specs);
        let (d1, cb1) = (alloc::dispatches(), alloc::command_buffers());
        let st_on = if accum == 1 {
            alloc::reset_step_peak();
            let s = tr_on.step_batch(&mut m_on, &batches[0]).unwrap();
            buf.push_fused_micro_batch(None);
            s
        } else {
            tr_on
                .step_accum_with_observer(&mut m_on, &batches, |ev| match ev {
                    AccumulationEvent::MicroBatchStart(i) => buf.on_micro_batch_start(i),
                    AccumulationEvent::MicroBatchEnd(i) => buf.on_micro_batch_end(i, None),
                    AccumulationEvent::OptimizerStart | AccumulationEvent::OptimizerEnd => {}
                })
                .unwrap()
        };
        let (disp_on, cb_on) = (alloc::dispatches() - d1, alloc::command_buffers() - cb1);
        assert_lora_stats_bits(&st_off, &st_on, &format!("lora accum={accum} telemetry"));
        assert_eq!(snap_off, snap_lora(&m_on, &tr_on), "lora accum={accum} state parity");
        assert_eq!(disp_off, disp_on, "lora accum={accum} dispatch count changed with telemetry");
        assert_eq!(cb_off, cb_on, "lora accum={accum} command buffer count changed with telemetry");
        assert_eq!(buf.events().len(), accum);
        if accum == 1 {
            assert!(buf.events()[0].elapsed_ms.is_none());
        } else {
            assert!(buf.events().iter().all(|e| e.elapsed_ms.is_some() && e.dispatches.unwrap() > 0));
        }

        // 3. KernelTraceGuard ON: must preserve 0-ULP bits and restore global flags
        let mut m_tr = tiny_model(Device::Gpu, 77);
        LoraAdapter::new(&m_tr, lora_cfg()).unwrap().install_into(&mut m_tr).unwrap();
        let mut tr_tr = LoraTrainer::new(&m_tr, 2e-3, 0.0).unwrap();
        let guard = KernelTraceGuard::enter(1);
        assert!(alloc::kernel_profile_active() && alloc::kernel_trace_active());
        let st_tr = if accum == 1 {
            tr_tr.step_batch(&mut m_tr, &batches[0]).unwrap()
        } else {
            tr_tr.step_accum(&mut m_tr, &batches).unwrap()
        };
        let trace = guard.finish();
        assert!(!alloc::kernel_profile_active() && !alloc::kernel_trace_active());
        assert!(!trace.kernel_profile.is_empty() && !trace.kernel_trace.is_empty());
        assert_lora_stats_bits(&st_off, &st_tr, &format!("lora accum={accum} traced"));
        assert_eq!(snap_off, snap_lora(&m_tr, &tr_tr), "lora accum={accum} traced state parity");
    }
}

#[test]
fn dpo_all_four_paths_zero_ulp_zero_dispatch_delta_and_traced_parity() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pairs = sample_pairs();
    let pbs: Vec<PreferenceBatch> = pairs.iter().cloned().map(|p| PreferenceBatch::single(p).unwrap()).collect();
    let items: Vec<(PreferenceBatch, Vec<usize>)> = pbs.iter().cloned().enumerate().map(|(i, b)| (b, vec![i])).collect();

    for indexed in [false, true] {
        for accum in [1usize, 2usize] {
            let label = format!("dpo indexed={indexed} accum={accum}");
            let setup = || {
                let mut m = tiny_model(Device::Gpu, 88);
                LoraAdapter::new(&m, lora_cfg()).unwrap().install_into(&mut m).unwrap();
                let mut tr = DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap();
                if indexed {
                    let (rw, rl) = compute_ref_nlls_with_mode(&mut m, &pairs, 0, RefPolicyMode::BaseDetached).unwrap();
                    tr = tr.with_ref_cache(rw, rl).unwrap();
                }
                (m, tr)
            };

            // Baseline OFF
            let (mut m_off, mut tr_off) = setup();
            let (d0, cb0) = (alloc::dispatches(), alloc::command_buffers());
            let st_off = match (indexed, accum) {
                (false, 1) => tr_off.step_batch(&mut m_off, &pbs[0]).unwrap(),
                (false, _) => tr_off.step_accum(&mut m_off, &pbs).unwrap(),
                (true, 1) => tr_off.step_batch_indexed(&mut m_off, &items[0].0, &items[0].1).unwrap(),
                (true, _) => tr_off.step_accum_indexed(&mut m_off, &items).unwrap(),
            };
            let (disp_off, cb_off) = (alloc::dispatches() - d0, alloc::command_buffers() - cb0);
            let snap_off = snap_dpo(&m_off, &tr_off);

            // Observer ON
            let (mut m_on, mut tr_on) = setup();
            let specs: Vec<MicroBatchSpec> = pbs[..accum]
                .iter()
                .enumerate()
                .map(|(i, b)| MicroBatchSpec {
                    example_idx: i as u64,
                    seq_width: b.seq_width() as u64,
                    supervised_tokens: b.supervised_tokens() as u64,
                })
                .collect();
            let mut buf = StepTelemetryBuffer::new(1, specs);
            let (d1, cb1) = (alloc::dispatches(), alloc::command_buffers());
            let st_on = match (indexed, accum) {
                (false, 1) => {
                    alloc::reset_step_peak();
                    let s = tr_on.step_batch(&mut m_on, &pbs[0]).unwrap();
                    buf.push_fused_micro_batch(Some(DpoMicroBatchFields {
                        chosen_logp_delta: f64::from(s.chosen_reward),
                        rejected_logp_delta: f64::from(s.rejected_reward),
                        margin: f64::from(s.margin),
                    }));
                    s
                }
                (false, _) => tr_on
                    .step_accum_with_observer(&mut m_on, &pbs, |ev| match ev {
                        DpoAccumulationEvent::MicroBatchStart(i) => buf.on_micro_batch_start(i),
                        DpoAccumulationEvent::MicroBatchEnd(i, m) => buf.on_micro_batch_end(
                            i,
                            Some(DpoMicroBatchFields {
                                chosen_logp_delta: f64::from(m.chosen_logp_delta),
                                rejected_logp_delta: f64::from(m.rejected_logp_delta),
                                margin: f64::from(m.margin),
                            }),
                        ),
                        DpoAccumulationEvent::OptimizerStart | DpoAccumulationEvent::OptimizerEnd => {}
                    })
                    .unwrap(),
                (true, 1) => {
                    alloc::reset_step_peak();
                    let s = tr_on.step_batch_indexed(&mut m_on, &items[0].0, &items[0].1).unwrap();
                    buf.push_fused_micro_batch(Some(DpoMicroBatchFields {
                        chosen_logp_delta: f64::from(s.chosen_reward),
                        rejected_logp_delta: f64::from(s.rejected_reward),
                        margin: f64::from(s.margin),
                    }));
                    s
                }
                (true, _) => tr_on
                    .step_accum_indexed_with_observer(&mut m_on, &items, |ev| match ev {
                        DpoAccumulationEvent::MicroBatchStart(i) => buf.on_micro_batch_start(i),
                        DpoAccumulationEvent::MicroBatchEnd(i, m) => buf.on_micro_batch_end(
                            i,
                            Some(DpoMicroBatchFields {
                                chosen_logp_delta: f64::from(m.chosen_logp_delta),
                                rejected_logp_delta: f64::from(m.rejected_logp_delta),
                                margin: f64::from(m.margin),
                            }),
                        ),
                        DpoAccumulationEvent::OptimizerStart | DpoAccumulationEvent::OptimizerEnd => {}
                    })
                    .unwrap(),
            };
            let (disp_on, cb_on) = (alloc::dispatches() - d1, alloc::command_buffers() - cb1);
            assert_dpo_stats_bits(&st_off, &st_on, &label);
            assert_eq!(snap_off, snap_dpo(&m_on, &tr_on), "{label}: state parity");
            assert_eq!(disp_off, disp_on, "{label}: dispatch count delta");
            assert_eq!(cb_off, cb_on, "{label}: CB count delta");
            assert_eq!(buf.events().len(), accum);
            assert!(buf.events().iter().all(|e| e.dpo.is_some()));

            // Traced ON
            let (mut m_tr, mut tr_tr) = setup();
            let guard = KernelTraceGuard::enter(1);
            let st_tr = match (indexed, accum) {
                (false, 1) => tr_tr.step_batch(&mut m_tr, &pbs[0]).unwrap(),
                (false, _) => tr_tr.step_accum(&mut m_tr, &pbs).unwrap(),
                (true, 1) => tr_tr.step_batch_indexed(&mut m_tr, &items[0].0, &items[0].1).unwrap(),
                (true, _) => tr_tr.step_accum_indexed(&mut m_tr, &items).unwrap(),
            };
            let trace = guard.finish();
            assert!(!alloc::kernel_profile_active() && !alloc::kernel_trace_active());
            assert!(!trace.kernel_profile.is_empty() && !trace.kernel_trace.is_empty());
            assert_dpo_stats_bits(&st_off, &st_tr, &format!("{label} traced"));
            assert_eq!(snap_off, snap_dpo(&m_tr, &tr_tr), "{label} traced state parity");
        }
    }
}

struct FailingWriter {
    fail_on_write: bool,
    written: Vec<u8>,
}

impl Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.fail_on_write {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected jsonl failure"));
        }
        self.written.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.fail_on_write {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected flush failure"));
        }
        Ok(())
    }
}

struct FailAfterBytes<W: Write> {
    inner: W,
    remaining: usize,
}

impl<W: Write> Write for FailAfterBytes<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.remaining == 0 {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected mid-write trace failure"));
        }
        let n = buf.len().min(self.remaining);
        let written = self.inner.write(&buf[..n])?;
        self.remaining = self.remaining.saturating_sub(written);
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[test]
fn observer_io_error_streaming_multistep_trace_and_forced_error_cleanup() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let batches = sample_batches();

    // 1. Observer I/O error propagation during accum > 1 with KernelTraceGuard armed
    let mut m = tiny_model(Device::Gpu, 91);
    LoraAdapter::new(&m, lora_cfg()).unwrap().install_into(&mut m).unwrap();
    let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let jw = TelemetryJsonlWriter::from_writer(FailingWriter { fail_on_write: true, written: Vec::new() });
    let mut session: TrainingTelemetrySession<FailingWriter, std::fs::File> =
        TrainingTelemetrySession::from_writers(Some(jw), None, None, None).unwrap();
    let specs: Vec<MicroBatchSpec> = batches
        .iter()
        .enumerate()
        .map(|(i, b)| MicroBatchSpec { example_idx: i as u64, seq_width: b.width() as u64, supervised_tokens: b.targets() as u64 })
        .collect();
    let mut buf = StepTelemetryBuffer::new(1, specs);
    let guard = KernelTraceGuard::enter(1);
    let st = tr
        .step_accum_with_observer(&mut m, &batches, |ev| match ev {
            AccumulationEvent::MicroBatchStart(i) => buf.on_micro_batch_start(i),
            AccumulationEvent::MicroBatchEnd(i) => buf.on_micro_batch_end(i, None),
            AccumulationEvent::OptimizerStart | AccumulationEvent::OptimizerEnd => {}
        })
        .unwrap();
    let step_trace = guard.finish();
    let opt_ev = OptStepEvent {
        vfdpo: None,
        opt_step: 1,
        loss: f64::from(st.loss),
        lr: 1e-3,
        grad_norm: f64::from(st.grad_norm),
        step_elapsed_ms: 1.0,
        step_gpu_ms: 0.5,
        supervised_tokens: st.targets as u64,
        metal_run_peak_bytes: u64::try_from(alloc::peak_bytes()).unwrap_or(0),
        kernel_trace_active: true,
    };
    let err = session.record_step(Some(step_trace), buf.events(), &opt_ev).unwrap_err();
    assert!(matches!(err, Error::Io(_)), "expected Error::Io, got {err:?}");
    assert!(!alloc::kernel_profile_active() && !alloc::kernel_trace_active());
    assert!(alloc::kernel_profile().is_empty() && alloc::kernel_trace().is_empty());

    // 2. Multi-step streaming GPU trace (steps 1..=3) -> valid RFC 8259 JSON
    let dir = TmpPath::dir("train-s2-stream-trace", "dir");
    let trace_ok = dir.join("multi_step.json");
    let hdr = KernelTraceHeader { trainer: "lora-train".into(), git_sha: "test".into(), model: "tiny".into() };
    let mut tf = KernelTraceFile::create_new("lora-train", &trace_ok, &hdr).unwrap();
    for step in 1..=3usize {
        let g = KernelTraceGuard::enter(step);
        let _ = tr.step_batch(&mut m, &batches[0]).unwrap();
        let st_trace = g.finish();
        tf.write_step(&st_trace).unwrap();
    }
    tf.finish().unwrap();
    let parsed = json::parse(&std::fs::read_to_string(&trace_ok).unwrap()).unwrap();
    let steps = parsed.get("steps").and_then(json::Json::as_array).unwrap();
    assert_eq!(steps.len(), 3);
    for (idx, s) in steps.iter().enumerate() {
        assert_eq!(s.get("opt_step").and_then(json::Json::as_u64), Some((idx + 1) as u64));
        assert!(!s.get("kernel_profile").and_then(json::Json::as_array).unwrap().is_empty());
        assert!(!s.get("kernel_trace").and_then(json::Json::as_array).unwrap().is_empty());
    }

    // 3. Mid-write trace failure cleans up partial file on Drop
    let trace_fail = dir.join("mid_fail.json");
    let first_step_guard = KernelTraceGuard::enter(1);
    let _ = tr.step_batch(&mut m, &batches[0]).unwrap();
    let step1 = first_step_guard.finish();
    let step1_bytes = step1.to_json_value().to_json().len();
    {
        let mut f = KernelTraceFile::create_new_with_sink("lora-train", &trace_fail, &hdr, |file| {
            FailAfterBytes { inner: file, remaining: step1_bytes + 160 }
        })
        .unwrap();
        f.write_step(&step1).unwrap();
        let err = f.write_step(&step1).unwrap_err();
        assert!(matches!(err, Error::Io(_)), "expected Error::Io on step 2, got {err:?}");
    }
    assert!(!trace_fail.exists(), "partial trace file must be unlinked on Drop");
    assert!(!alloc::kernel_profile_active() && !alloc::kernel_trace_active());

    // 4. Forced NaN error + panic unwind restore flags, and DPO observer skips trailing End on error
    let pairs = sample_pairs();
    let pbs: Vec<PreferenceBatch> = pairs.iter().cloned().map(|p| PreferenceBatch::single(p).unwrap()).collect();
    let mut m_nan = tiny_model(Device::Gpu, 92);
    LoraAdapter::new(&m_nan, lora_cfg()).unwrap().install_into(&mut m_nan).unwrap();
    let mut dpo_tr = DpoTrainer::new(&m_nan, DpoConfig::simpo(2.0, 0.5), 1e-3, 0.0).unwrap();
    let n_norm = m_nan.norm.weight.size();
    m_nan.norm.weight = Array::from_slice(&vec![f32::NAN; n_norm], &[n_norm], Device::Gpu).unwrap();
    let mut opt_ends = 0usize;
    let res = {
        let _g = KernelTraceGuard::enter(1);
        dpo_tr.step_accum_with_observer(&mut m_nan, &pbs, |ev| {
            if matches!(ev, DpoAccumulationEvent::OptimizerEnd) {
                opt_ends += 1;
            }
        })
    };
    assert!(res.is_err());
    assert_eq!(opt_ends, 0, "OptimizerEnd must not fire on failed apply");
    assert!(!alloc::kernel_profile_active() && !alloc::kernel_trace_active());
    assert!(alloc::kernel_profile().is_empty() && alloc::kernel_trace().is_empty());

    let unwind = catch_unwind(AssertUnwindSafe(|| {
        let _g = KernelTraceGuard::enter(1);
        let x = Array::from_slice(&[1.0f32, 2.0], &[2], Device::Gpu).unwrap();
        (&x + &x).eval().unwrap();
        panic!("forced unwind");
    }));
    assert!(unwind.is_err());
    assert!(!alloc::kernel_profile_active() && !alloc::kernel_trace_active());
    assert!(alloc::kernel_profile().is_empty() && alloc::kernel_trace().is_empty());
}
