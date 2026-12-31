#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! 0-ULP LoRA `--resume` / `--init-adapter` contract tests (T1–T5, `docs/FP_CONTRACT_LORA_RESUME.md`):
//! - T1: `1x6 == 3x2` (`DIR == --out`, GPU & CPU, `checkpoint_every in {0, 1}`) across LoRA, DoRA,
//!   IA3, `modules_to_save`, `rslora`, `--peft-experts`, and non-restarting sequential cursor wrap.
//! - T2: `inkling2_loop` (`num_passes = 3`) `1/3` `lr_mults` bit assertion + split == contiguous.
//! - T3: `save -> load -> save` identical `optimizer_state.safetensors` bytes + zero-leak + peak owned.
//! - T4: quantised base (MLX 4-bit + GGUF Q8_0) split == contiguous (including DoRA).
//! - T5: 7 non-equivalent mutants + security/tamper/fail-closed matrix for every pinned string.

#[path = "../support/tmp_path.rs"]
mod tmp_path;
pub use tmp_path::TmpPath;

use reference::rng::Rng;
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, TrainerCheckpointMeta, dataset_sha256, in_memory_model_sha256,
};
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, StepStats};
use rustymetal::nn::{Config, LlamaModel, SacDecoderFamily, Weights};
use rustymetal::optim::LrSchedule;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, json, quantize, safetensors};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

mod ema;
mod ema_security;
mod ema_toctou;
mod ema_yield_cli;
mod inkling2_and_quant;
mod nb_lora;
mod parity;
mod periodic;
mod periodic_boundaries;
mod periodic_forks;
mod riemannion;
mod sac;
mod sac_profile;
mod sac_split_gguf;
mod security_and_mutants;
mod telemetry_trace;
mod train_plan;
mod wsp_patch;
mod wsp_provenance;
mod yield_and_loop_guards;

/// Process-global allocator counters (`live_bytes`, `owned_bytes`, `mapped_view_bytes`,
/// `peak_owned_bytes`) are shared across threads: serialize tests in this binary so T3 leak
/// and peak assertions are 100% deterministic under parallel `cargo test`.
static ALLOC_LOCK: Mutex<()> = Mutex::new(());

pub fn alloc_guard() -> MutexGuard<'static, ()> {
    ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

pub const V: usize = 64;
pub const L: usize = 2;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModelKind {
    DenseBf16,
    UntiedBf16,
    MoeBf16,
    Mlx4,
    GgufQ8,
}

fn synth_dense_tensors(untied: bool, seed: u64) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let (d, h, hkv, hd, f) = (64usize, 4usize, 2usize, 32usize, 128usize);
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, d], 0.8, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, kk) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, kk], 0.5 / (kk as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.2, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.2, 1.0);
        add(format!("{p}.mlp.gate_proj.weight"), vec![f, d], 0.5 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.up_proj.weight"), vec![f, d], 0.5 / (d as f32).sqrt(), 0.0);
        add(format!("{p}.mlp.down_proj.weight"), vec![d, f], 0.5 / (f as f32).sqrt(), 0.0);
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.2, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.2, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.2, 1.0);
    if untied {
        add("lm_head.weight".into(), vec![V, d], 0.5 / (d as f32).sqrt(), 0.0);
    }
    t
}

fn synth_moe_tensors(seed: u64) -> Vec<(String, Vec<f32>, Vec<usize>)> {
    let (d, h, hkv, hd, im, ne) = (64usize, 4usize, 2usize, 16usize, 64usize, 4usize);
    let mut r = Rng::new(seed);
    let mut t = vec![];
    let mut add = |name: String, shape: Vec<usize>, scale: f32, center: f32| {
        let n = shape.iter().product();
        t.push((name, (0..n).map(|_| center + r.uniform(-scale, scale)).collect(), shape));
    };
    add("model.embed_tokens.weight".into(), vec![V, d], 0.8, 0.0);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        for (n, o, kk) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), vec![o, kk], 0.5 / (kk as f32).sqrt(), 0.0);
        }
        add(format!("{p}.self_attn.q_norm.weight"), vec![hd], 0.2, 1.0);
        add(format!("{p}.self_attn.k_norm.weight"), vec![hd], 0.2, 1.0);
        add(format!("{p}.mlp.gate.weight"), vec![ne, d], 0.5 / (d as f32).sqrt(), 0.0);
        for e in 0..ne {
            add(format!("{p}.mlp.experts.{e}.gate_proj.weight"), vec![im, d], 0.5 / (d as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.experts.{e}.up_proj.weight"), vec![im, d], 0.5 / (d as f32).sqrt(), 0.0);
            add(format!("{p}.mlp.experts.{e}.down_proj.weight"), vec![d, im], 0.5 / (im as f32).sqrt(), 0.0);
        }
        add(format!("{p}.input_layernorm.weight"), vec![d], 0.2, 1.0);
        add(format!("{p}.post_attention_layernorm.weight"), vec![d], 0.2, 1.0);
    }
    add("model.norm.weight".into(), vec![d], 0.2, 1.0);
    t
}

fn q8_0_weight(vals: &[f32], rows: usize, k: usize, dev: Device) -> GgufWeight {
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let amax = reference::check::max_finite_f32(blk.iter().map(|&v| v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in blk {
            out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    GgufWeight::from_blocks(&out, GgufFormat::Q8_0, &[rows, k], dev).unwrap()
}

pub fn build_model(kind: ModelKind, dev: Device, seed: u64) -> LlamaModel {
    match kind {
        ModelKind::DenseBf16 | ModelKind::UntiedBf16 => {
            let untied = kind == ModelKind::UntiedBf16;
            let cfg_s = format!(
                r#"{{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":{L},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":{}}}"#,
                !untied
            );
            let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
            let map: HashMap<String, Array> = synth_dense_tensors(untied, seed)
                .into_iter()
                .map(|(n, v, sh)| (n, Array::from_slice(&v, &sh, dev).unwrap().astype(Dtype::BF16)))
                .collect();
            LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
                .unwrap()
                .with_sac_family(SacDecoderFamily::Qwen3)
        }
        ModelKind::MoeBf16 => {
            let cfg_s = format!(
                r#"{{"model_type":"qwen3_moe","hidden_size":64,"num_hidden_layers":{L},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"moe_intermediate_size":64,"intermediate_size":64,"num_experts":4,"num_experts_per_tok":2,"decoder_sparse_step":1,"norm_topk_prob":true,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
            );
            let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
            let map: HashMap<String, Array> = synth_moe_tensors(seed)
                .into_iter()
                .map(|(n, v, sh)| (n, Array::from_slice(&v, &sh, dev).unwrap().astype(Dtype::BF16)))
                .collect();
            LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
                .unwrap()
                .with_sac_family(SacDecoderFamily::Other)
        }
        ModelKind::Mlx4 => {
            let cfg_s = format!(
                r#"{{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":{L},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true,"quantization":{{"group_size":32,"bits":4,"mode":"affine"}}}}"#
            );
            let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
            let mut map = HashMap::new();
            for (n, v, sh) in synth_dense_tensors(false, seed) {
                if sh.len() == 2 {
                    let a = Array::from_slice(&v, &sh, dev).unwrap().astype(Dtype::BF16);
                    let (wq, sc, bi) = quantize(&a, 32, 4).unwrap();
                    let base = n.strip_suffix(".weight").unwrap().to_string();
                    map.insert(n, wq);
                    map.insert(format!("{base}.scales"), sc);
                    map.insert(format!("{base}.biases"), bi);
                } else {
                    map.insert(n, Array::from_slice(&v, &sh, dev).unwrap().astype(Dtype::BF16));
                }
            }
            LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
                .unwrap()
                .with_sac_family(SacDecoderFamily::Qwen3)
        }
        ModelKind::GgufQ8 => {
            let cfg_s = format!(
                r#"{{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":{L},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
            );
            let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
            let (mut arrays, mut gguf) = (HashMap::new(), HashMap::new());
            for (n, v, sh) in synth_dense_tensors(false, seed) {
                if sh.len() == 2 {
                    gguf.insert(n, q8_0_weight(&v, sh[0], sh[1], dev));
                } else {
                    arrays.insert(n, Array::from_slice(&v, &sh, dev).unwrap());
                }
            }
            LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, gguf), dev)
                .unwrap()
                .with_sac_family(SacDecoderFamily::Qwen3)
        }
    }
}

pub fn make_examples(n: usize) -> Vec<(Vec<u32>, Vec<bool>)> {
    (0..n)
        .map(|i| {
            let len = 6 + (i % 3);
            let toks: Vec<u32> = (0..len).map(|j| ((i * 11 + j * 5 + 1) % V) as u32).collect();
            let mask: Vec<bool> = (0..len).map(|j| j >= 2).collect();
            (toks, mask)
        })
        .collect()
}

pub struct RunResult {
    pub stats: Vec<StepStats>,
    pub param_bits: Vec<Vec<u32>>,
    pub m_bits: Vec<Vec<u32>>,
    pub v_bits: Vec<Vec<u32>>,
    pub t: u32,
}

#[allow(clippy::too_many_arguments)]
pub fn run_steps(
    model: &mut LlamaModel,
    trainer: &mut LoraTrainer,
    sched: LrSchedule,
    examples: &[(Vec<u32>, Vec<bool>)],
    batch: usize,
    accum: usize,
    pad: u32,
    start_step: usize,
    end_step: usize,
    next: &mut usize,
) -> Vec<StepStats> {
    let mut stats = Vec::with_capacity(end_step.saturating_sub(start_step));
    for s in start_step..end_step {
        let mut mbs = Vec::with_capacity(accum);
        for _ in 0..accum {
            let seqs: Vec<(Vec<u32>, Vec<bool>)> = (0..batch).map(|i| examples[(*next + i) % examples.len()].clone()).collect();
            *next += batch;
            mbs.push(Batch::new(seqs, pad).unwrap());
        }
        trainer.set_lr(sched.lr_at(s));
        let st = if accum == 1 {
            trainer.step_batch(model, &mbs[0]).unwrap()
        } else {
            trainer.step_accum(model, &mbs).unwrap()
        };
        stats.push(st);
    }
    stats
}

pub fn capture_result(model: &LlamaModel, trainer: &LoraTrainer, stats: Vec<StepStats>) -> RunResult {
    let ad = model.adapter.as_ref().unwrap();
    let param_bits = ad.params().iter().map(|a| a.to_bits().unwrap()).collect();
    let (ms, vs) = trainer.adamw().unwrap().moments();
    let m_bits = ms.iter().map(|a| a.to_bits().unwrap()).collect();
    let v_bits = vs.iter().map(|a| a.to_bits().unwrap()).collect();
    RunResult { stats, param_bits, m_bits, v_bits, t: trainer.adamw().unwrap().steps() }
}

pub fn assert_zero_ulp(label: &str, a: &RunResult, b: &RunResult) {
    assert_eq!(a.t, b.t, "{label}: step count mismatch");
    assert_eq!(a.stats.len(), b.stats.len(), "{label}: stats len mismatch");
    for (s, (sa, sb)) in a.stats.iter().zip(&b.stats).enumerate() {
        assert_eq!(sa.loss.to_bits(), sb.loss.to_bits(), "{label}: step {s} loss mismatch ({} vs {})", sa.loss, sb.loss);
        assert_eq!(
            sa.grad_norm.to_bits(),
            sb.grad_norm.to_bits(),
            "{label}: step {s} grad_norm mismatch ({} vs {})",
            sa.grad_norm,
            sb.grad_norm
        );
        assert_eq!(sa.targets, sb.targets, "{label}: step {s} targets mismatch");
    }
    assert_eq!(a.param_bits, b.param_bits, "{label}: final adapter params differ (not 0-ULP)");
    assert_eq!(a.m_bits, b.m_bits, "{label}: AdamW m buffers differ (not 0-ULP)");
    assert_eq!(a.v_bits, b.v_bits, "{label}: AdamW v buffers differ (not 0-ULP)");
}

#[allow(clippy::too_many_arguments)]
pub fn run_split_vs_contiguous<F>(
    label: &str,
    kind: ModelKind,
    dev: Device,
    checkpoint_every: usize,
    peft_experts: bool,
    loraplus: f32,
    weight_decay: f32,
    sched: LrSchedule,
    examples: &[(Vec<u32>, Vec<bool>)],
    batch: usize,
    accum: usize,
    slices: &[usize],
    attach_adapter: F,
) -> (RunResult, RunResult)
where
    F: Fn(&mut LlamaModel),
{
    let pad = 0u32;
    let delim = ChatDelimiters::raw();
    let ds_sha = dataset_sha256(examples, true, false, pad, delim);

    // 1. Contiguous run
    let mut m_cont = build_model(kind, dev, 101);
    m_cont.checkpoint_every = checkpoint_every;
    attach_adapter(&mut m_cont);
    let mut tr_cont = LoraTrainer::new(&m_cont, sched.max_lr, weight_decay)
        .unwrap()
        .with_loraplus(&m_cont, loraplus)
        .unwrap();
    let mut next_cont = 0usize;
    let cont_stats = run_steps(&mut m_cont, &mut tr_cont, sched, examples, batch, accum, pad, 0, sched.total_steps, &mut next_cont);
    let cont = capture_result(&m_cont, &tr_cont, cont_stats);

    // 2. Split run (`--resume DIR == --out DIR`)
    let tmp = TmpPath::dir("lora-resume-split", label);
    let ckpt_dir = tmp.join("adapter");
    let mut split_stats = Vec::new();
    let mut start = 0usize;
    let mut final_split = None;
    for (si, &end) in slices.iter().enumerate() {
        let mut m = build_model(kind, dev, 101);
        m.checkpoint_every = checkpoint_every;
        let (bm_sha, tok_sha) = in_memory_model_sha256(&m).unwrap();
        let (mut tr, mut next) = if si == 0 {
            attach_adapter(&mut m);
            let tr = LoraTrainer::new(&m, sched.max_lr, weight_decay)
                .unwrap()
                .with_loraplus(&m, loraplus)
                .unwrap();
            (tr, 0usize)
        } else {
            let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
            expect.batch = Some(batch);
            expect.accum = Some(accum);
            expect.total_steps = Some(sched.total_steps);
            expect.lr_schedule_kind = Some(sched.kind);
            expect.max_lr = Some(sched.max_lr);
            expect.min_lr = Some(sched.min_lr);
            expect.warmup_steps = Some(sched.warmup_steps);
            expect.loraplus_lr_ratio = Some(loraplus);
            expect.weight_decay = Some(weight_decay);
            let loaded = LoraTrainer::from_checkpoint(&ckpt_dir, &mut m, &expect).unwrap();
            assert_eq!(loaded.completed_steps, start, "{label}: slice {si} completed_steps");
            assert_eq!(loaded.next_example_idx, start * batch * accum, "{label}: slice {si} cursor");
            assert_eq!(loaded.epoch, (start * batch * accum) / examples.len(), "{label}: slice {si} epoch");
            (loaded.trainer, loaded.next_example_idx)
        };
        let st = run_steps(&mut m, &mut tr, sched, examples, batch, accum, pad, start, end, &mut next);
        split_stats.extend(st);
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm_sha,
            tokenizer_sha256: tok_sha,
            dataset_sha256: ds_sha.clone(),
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts,
            batch,
            accum,
            next_example_idx: next,
            dataset_len: examples.len(),
            schedule: sched,
            train_plan: None,
        };
        tr.save_checkpoint(&ckpt_dir, &m, &meta).unwrap();
        if si + 1 == slices.len() {
            final_split = Some(capture_result(&m, &tr, split_stats.clone()));
            // Verify modules_to_save originals stay pristine on detach
            let _ = LoraAdapter::detach_from(&mut m).unwrap();
        }
        start = end;
    }
    let split = final_split.unwrap();
    assert_zero_ulp(label, &cont, &split);
    (cont, split)
}

/// Write a tiny BF16 HF safetensors model directory + tokenizer.json for disk-based tests.
pub fn write_disk_model(dir: &Path, seed: u64) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":64,"num_hidden_layers":{L},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":1000000.0}}"#
    );
    std::fs::write(dir.join("config.json"), cfg_json).unwrap();
    let mut vocab = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string()];
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".chars().enumerate() {
        vocab.push(format!("\"{ch}\":{}", idx + 2));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
    let owned: Vec<(String, Array)> = synth_dense_tensors(true, seed)
        .into_iter()
        .map(|(n, v, sh)| (n, Array::from_slice(&v, &sh, Device::Cpu).unwrap().astype(Dtype::BF16)))
        .collect();
    let refs: Vec<(&str, &Array)> = owned.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

pub fn base_lora_cfg(seed: u64, dropout: f64) -> LoraConfig {
    LoraConfig { r: 4, alpha: 8.0, dropout, seed, ..LoraConfig::default() }
}
