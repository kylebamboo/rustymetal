#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice-1 verification suite for `gemma4-ple-kvshare` (`gemma-4-E4B-it` & `gemma-4-E2B-it`).

use crate::TELEMETRY_LOCK as SERIAL;
use crate::tmp_path::TmpPath;
use rustymetal::gemma4::{Gemma4Config, Gemma4Ple, resolve_gemma4_layer_topology};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::imatrix::{CollectOptions, ImatrixCollector};
use rustymetal::kvcache::{KvCacheConfig, KvUse};
use rustymetal::lora::{Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, Module, base_arrays, completion_mask};
use rustymetal::nn::LlamaModel;
use rustymetal::ple::{PleTable, ple_mmap_fallback_warning};
use rustymetal::preflight::{self, Facts, Level, Need};
use rustymetal::serve::{PersistConfig, ServeConfig, ServeProfile, SpecConfig, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::WeightEditSession;
use rustymetal::{Array, AttnImpl, BinaryOp, Device, Dtype, Error, EvalOptions, alloc, eval_with};
use std::net::TcpListener;
use std::path::Path;
use std::process::Command;

fn prng_vals(n: usize, seed: u64, scale: f32, center: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n).map(|i| {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        center + (((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32) * scale
    }).collect()
}

fn encode_ple_ggml_bytes(vals: &[f32], ty: GgmlType, seed: u64) -> Vec<u8> {
    let f16b = |v: f32| (reference::dtype::Dtype::F16.store(v) as u16).to_le_bytes();
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => vals.iter().flat_map(|&v| f16b(v)).collect(),
        GgmlType::BF16 => vals.iter().flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes()).collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            for blk in vals.as_chunks::<32>().0 {
                let d = reference::check::max_finite_f32(blk.iter().map(|&v| v.abs())) / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f16b(d));
                for &v in blk { out.push(((v * id).round().clamp(-127.0, 127.0) as i8) as u8); }
            }
            out
        }
        GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K => {
            let (nb, bsz, d16, m16) = (vals.len() / 256, ty.type_size(), f16b(0.015_625), f16b(0.007_812_5));
            let mut out = vec![0u8; nb * bsz];
            for b in 0..nb {
                let sl = &mut out[b * bsz..(b + 1) * bsz];
                for (j, byte) in sl.iter_mut().enumerate() { *byte = ((seed.wrapping_add((b * 313 + j * 37) as u64)) & 0x7F) as u8; }
                if ty == GgmlType::Q6_K { sl[208..210].copy_from_slice(&d16); } else { sl[0..2].copy_from_slice(&d16); sl[2..4].copy_from_slice(&m16); }
            }
            out
        }
        other => vec![0u8; (vals.len() / other.block_size()) * other.type_size()],
    }
}

#[derive(Clone)]
struct PleCfg {
    nl: usize, sh: usize, d: usize, im: usize, dw: bool, ffn: Option<Vec<i32>>, h: usize, hds: usize,
    hdg: usize, swa: Vec<bool>, hkv: Vec<u32>, dp: usize, pty: GgmlType, v: usize, sv: Vec<bool>,
    gv: Vec<bool>, xple: bool, miss: Option<String>,
}

impl Default for PleCfg {
    fn default() -> Self {
        Self {
            nl: 4, sh: 2, d: 256, im: 256, dw: true, ffn: None, h: 4, hds: 64, hdg: 64,
            swa: vec![true, false, true, false], hkv: vec![2, 2, 0, 0], dp: 64, pty: GgmlType::BF16,
            v: 32, sv: vec![true, true, false, false], gv: vec![true, true, false, false], xple: false, miss: None,
        }
    }
}

fn write_ple_kvshare_gguf(path: &Path, c: &PleCfg) {
    let fs = c.nl.saturating_sub(c.sh);
    let ffn_val = match &c.ffn {
        Some(ov) => Value::Array(ArrayValue::I32(ov.clone())),
        None if c.dw && c.sh > 0 => Value::Array(ArrayValue::I32((0..c.nl).map(|i| if i >= fs { (2 * c.im) as i32 } else { c.im as i32 }).collect())),
        None => Value::U32(c.im as u32),
    };
    let toks: Vec<String> = (0..c.v).map(|i| match i { 0 => "<pad>".into(), 1 => "<eos>".into(), 2 => "<bos>".into(), 3 => "<unk>".into(), _ => format!("w{i}") }).collect();
    let types: Vec<i32> = (0..c.v).map(|i| if i <= 3 { 3 } else { 1 }).collect();
    let g = |k: &str, v: Value| (format!("gemma4.{k}"), v);
    let t = |k: &str, v: Value| (format!("tokenizer.ggml.{k}"), v);
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        g("block_count", Value::U32(c.nl as u32)), g("context_length", Value::U32(256)),
        g("embedding_length", Value::U32(c.d as u32)), g("feed_forward_length", ffn_val),
        g("attention.head_count", Value::U32(c.h as u32)), g("attention.head_count_kv", Value::Array(ArrayValue::U32(c.hkv.clone()))),
        g("attention.key_length", Value::U32(c.hdg as u32)), g("attention.value_length", Value::U32(c.hdg as u32)),
        g("attention.key_length_swa", Value::U32(c.hds as u32)), g("attention.value_length_swa", Value::U32(c.hds as u32)),
        g("rope.freq_base", Value::F32(1_000_000.0)), g("rope.freq_base_swa", Value::F32(10_000.0)),
        g("attention.layer_norm_rms_epsilon", Value::F32(1e-6)), g("attention.sliding_window", Value::U32(3)),
        g("attention.sliding_window_pattern", Value::Array(ArrayValue::Bool(c.swa.clone()))),
        g("attention.shared_kv_layers", Value::U32(c.sh as u32)), g("embedding_length_per_layer_input", Value::U32(c.dp as u32)),
        g("final_logit_softcapping", Value::F32(30.0)), g("vocab_size", Value::U32(c.v as u32)),
        t("model", Value::String("gemma4".into())), t("tokens", Value::Array(ArrayValue::String(toks))),
        t("token_type", Value::Array(ArrayValue::I32(types))), t("merges", Value::Array(ArrayValue::String(vec![]))),
        t("bos_token_id", Value::U32(2)), t("eos_token_id", Value::U32(1)), t("add_bos_token", Value::Bool(true)),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 4100u64;
    let mut add = |name: &str, ty: GgmlType, dims: Vec<usize>, scale: f32, center: f32| {
        if c.miss.as_deref() == Some(name) { return; }
        seed += 1;
        entries.push((TensorSpec { name: name.into(), ty, dims: dims.clone() }, encode_ple_ggml_bytes(&prng_vals(dims.iter().product(), seed, scale, center), ty, seed)));
    };
    add("token_embd.weight", GgmlType::BF16, vec![c.d, c.v], 0.15, 0.0);
    add("output_norm.weight", GgmlType::F32, vec![c.d], 0.1, 1.0);
    if c.dp > 0 {
        let tot = c.nl * c.dp;
        add("per_layer_token_embd.weight", c.pty, vec![tot, c.v], 0.15, 0.0);
        add("per_layer_model_proj.weight", c.pty, vec![c.d, tot], 0.12, 0.0);
        add("per_layer_proj_norm.weight", GgmlType::F32, vec![c.dp], 0.1, 1.0);
    } else if c.xple {
        add("per_layer_proj_norm.weight", GgmlType::F32, vec![16], 0.1, 1.0);
    }
    for i in 0..c.nl {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (swa, hd) = (c.swa[i], if c.swa[i] { c.hds } else { c.hdg });
        let fi = if c.dw && c.sh > 0 && i >= fs { 2 * c.im } else { c.im };
        for nm in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            add(&p(&format!("{nm}.weight")), GgmlType::F32, vec![c.d], 0.1, 1.0);
        }
        add(&p("attn_q.weight"), GgmlType::BF16, vec![c.d, c.h * hd], 0.12, 0.0);
        if i < fs {
            let hk = c.hkv[i] as usize;
            add(&p("attn_k.weight"), GgmlType::BF16, vec![c.d, hk * hd], 0.12, 0.0);
            if if swa { c.sv[i] } else { c.gv[i] } { add(&p("attn_v.weight"), GgmlType::BF16, vec![c.d, hk * hd], 0.12, 0.0); }
            add(&p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        }
        add(&p("attn_output.weight"), GgmlType::BF16, vec![c.h * hd, c.d], 0.12, 0.0);
        add(&p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        for (nm, sh) in [("ffn_gate", [c.d, fi]), ("ffn_up", [c.d, fi]), ("ffn_down", [fi, c.d])] {
            add(&p(&format!("{nm}.weight")), GgmlType::BF16, sh.to_vec(), 0.12, 0.0);
        }
        add(&p("layer_output_scale.weight"), GgmlType::F32, vec![1], 0.05, 0.9);
        if c.dp > 0 {
            add(&p("inp_gate.weight"), c.pty, vec![c.d, c.dp], 0.12, 0.0);
            add(&p("proj.weight"), c.pty, vec![c.dp, c.d], 0.12, 0.0);
            add(&p("post_norm.weight"), GgmlType::F32, vec![c.d], 0.1, 1.0);
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();
}

fn write_e2b_safetensors_dir(dir: &Path, d_ple: usize, include_skips: bool, ple_dt: Dtype) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd_swa, hd_glo, f_base, v, nl, shared) = (32usize, 4, 2, 8, 16, 32, 32, 4, 2);
    let cfg = format!(
        r#"{{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":{nl},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd_swa},"global_head_dim":{hd_glo},"num_global_key_value_heads":null,"attention_k_eq_v":false,"intermediate_size":{f_base},"enable_moe_block":false,"vocab_size":{v},"hidden_size_per_layer_input":{d_ple},"vocab_size_per_layer_input":{v},"num_kv_shared_layers":{shared},"use_double_wide_mlp":true,"rms_norm_eps":1e-06,"sliding_window":3,"tie_word_embeddings":true,"hidden_activation":"gelu_pytorch_tanh","final_logit_softcapping":30.0,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"]}}}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let p = "model.language_model.";
    let mut seed = 5500u64;
    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut push = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        seed += 1;
        let vals = prng_vals(shape.iter().product(), seed, scale, center);
        let a = match dt {
            Dtype::U32 => Array::from_indices(&vec![7u32; shape.iter().product()], shape, Device::Cpu).unwrap(),
            Dtype::F32 => Array::from_slice(&vals, shape, Device::Cpu).unwrap(),
            other => Array::from_slice(&vals, shape, Device::Cpu).unwrap().try_astype(other).unwrap(),
        };
        ts.push((name, a));
    };
    let bf = Dtype::BF16;
    push(format!("{p}embed_tokens.weight"), &[v, d], 0.15, 0.0, bf);
    if d_ple > 0 {
        let tot = nl * d_ple;
        push(format!("{p}embed_tokens_per_layer.weight"), &[v, tot], 0.15, 0.0, ple_dt);
        push(format!("{p}per_layer_model_projection.weight"), &[tot, d], 0.12, 0.0, bf);
        push(format!("{p}per_layer_projection_norm.weight"), &[d_ple], 0.1, 1.0, bf);
    }
    if include_skips {
        for k in ["model.audio_tower.conv.weight", "embed_audio.weight", "model.vision_tower.patch.weight", "embed_vision.weight", "multi_modal_projector.linear.weight"] {
            push(k.into(), &[32, 32], 0.1, 0.0, bf);
        }
    }
    for i in 0..nl {
        let l = format!("{p}layers.{i}");
        let (hd, fi) = (if i % 2 == 0 { hd_swa } else { hd_glo }, if i < 2 { f_base } else { 2 * f_base });
        push(format!("{l}.self_attn.q_proj.weight"), &[h * hd, d], 0.12, 0.0, bf);
        if i < 2 || include_skips {
            for nm in ["k_proj", "v_proj"] { push(format!("{l}.self_attn.{nm}.weight"), &[hkv * hd, d], 0.12, 0.0, bf); }
            push(format!("{l}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0, bf);
        }
        push(format!("{l}.self_attn.o_proj.weight"), &[d, h * hd], 0.12, 0.0, bf);
        push(format!("{l}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0, bf);
        for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            push(format!("{l}.{nm}.weight"), &[d], 0.1, 1.0, bf);
        }
        for (nm, sh) in [("gate_proj", [fi, d]), ("up_proj", [fi, d]), ("down_proj", [d, fi])] {
            push(format!("{l}.mlp.{nm}.weight"), &sh, 0.12, 0.0, bf);
        }
        push(format!("{l}.layer_scalar"), &[1], 0.0, 0.9, Dtype::F32);
        if d_ple > 0 {
            for (nm, sh, c0) in [("per_layer_input_gate", &[d_ple, d][..], 0.0), ("per_layer_projection", &[d, d_ple], 0.0), ("post_per_layer_input_norm", &[d], 1.0)] {
                push(format!("{l}.{nm}.weight"), sh, 0.1, c0, bf);
            }
        }
    }
    push(format!("{p}norm.weight"), &[d], 0.1, 1.0, bf);
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustymetal::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

const CHECKPOINT_REFUSAL: &str = "gemma4: activation checkpointing (--grad-checkpoint / --checkpoint-every) is not yet supported on PLE or KV-sharing Gemma 4 variants (pass --checkpoint-every 0 to train uncheckpointed)";

#[test]
fn gemma4_ple_checkpoint_guard_rejects_traced_training_with_shared_kv() {
    let tmp = TmpPath::dir("rustymetal_g4_ple", "checkpoint");
    for d_ple in [0, 8] {
        let dir = tmp.join(format!("ple-{d_ple}"));
        write_e2b_safetensors_dir(&dir, d_ple, false, Dtype::BF16);
        let mut model = LlamaModel::load(&dir, Device::Cpu).unwrap();
        model.adapter = Some(LoraAdapter::new(&model, LoraConfig::all_linear()).unwrap());
        let tokens = [2, 7, 11];
        let batch = rustymetal::lora::Batch::single(&tokens, &completion_mask(1, tokens.len())).unwrap();
        let mut trainer = LoraTrainer::new(&model, 0.0, 0.0).unwrap();
        let uncheckpointed = model.hidden_states(&tokens).unwrap().to_bits().unwrap();

        model.checkpoint_every = 1;
        let err = trainer.accumulate(&model, &batch).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref msg) if msg == CHECKPOINT_REFUSAL), "{err:?}");
        assert_eq!(trainer.pending(), (0, 0));
        let untraced = model.hidden_states(&tokens).unwrap().to_bits().unwrap();
        assert_eq!(untraced, uncheckpointed);

        model.checkpoint_every = 0;
        trainer.accumulate(&model, &batch).unwrap();
        let (_, loss, targets) = trainer.accumulated().unwrap();
        assert!(loss.to_vec().unwrap()[0].is_finite());
        assert_eq!(targets, 2);
    }
}

#[test]
fn gemma4_checkpoint_guard_handles_ple_without_kv_sharing_and_preserves_pending_gradients() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("rustymetal_g4_ple", "checkpoint-boundaries");
    let tokens = [2, 7, 11];
    let batch = rustymetal::lora::Batch::single(&tokens, &completion_mask(1, tokens.len())).unwrap();
    let accumulated_bits = |trainer: &LoraTrainer| {
        let (grads, loss, targets) = trainer.accumulated().unwrap();
        let grads: Vec<_> = grads.iter().map(|g| g.to_bits().unwrap()).collect();
        (grads, loss.to_bits().unwrap(), targets)
    };

    for dp in [0, 8] {
        let path = tmp.join(format!("ple-{dp}.gguf"));
        let config = PleCfg {
            d: 32, im: 32, sh: 0, dp, hds: 8, hdg: 16, hkv: vec![2; 4],
            sv: vec![true; 4], gv: vec![true; 4], ..PleCfg::default()
        };
        write_ple_kvshare_gguf(&path, &config);
        let mut model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
        let g4 = &model.gemma4.as_ref().unwrap().config;
        assert_eq!(g4.num_kv_shared_layers, 0);
        assert_eq!(g4.hidden_size_per_layer_input, dp);
        model.adapter = Some(LoraAdapter::new(&model, LoraConfig::all_linear()).unwrap());

        let mut trainer = LoraTrainer::new(&model, 0.0, 0.0).unwrap();
        trainer.accumulate(&model, &batch).unwrap();
        let baseline = accumulated_bits(&trainer);
        assert_eq!(trainer.pending(), (1, 2));
        assert_eq!(baseline.2, 2);
        assert!(baseline.0.iter().flatten().any(|&bits| bits & 0x7fff_ffff != 0));
        let hidden = model.hidden_states(&tokens).unwrap().to_bits().unwrap();

        // Cross a chunk boundary even though the final chunk has only one layer.
        model.checkpoint_every = model.config.num_layers - 1;
        assert_eq!(model.hidden_states(&tokens).unwrap().to_bits().unwrap(), hidden);
        if dp == 0 {
            let mut checkpointed = LoraTrainer::new(&model, 0.0, 0.0).unwrap();
            checkpointed.accumulate(&model, &batch).unwrap();
            assert_eq!(checkpointed.pending(), (1, 2));
            assert_eq!(accumulated_bits(&checkpointed), baseline);
        } else {
            let err = trainer.accumulate(&model, &batch).unwrap_err();
            assert!(matches!(err, Error::Unsupported(ref msg) if msg == CHECKPOINT_REFUSAL), "{err:?}");
            assert_eq!(trainer.pending(), (1, 2));
            assert_eq!(accumulated_bits(&trainer), baseline);

            model.checkpoint_every = 0;
            trainer.accumulate(&model, &batch).unwrap();
            assert_eq!(trainer.pending(), (2, 4));
            assert_eq!(accumulated_bits(&trainer), (baseline.0, baseline.1, 4));
        }
    }
}

#[test]
fn gemma4_ple_checkpoint_guard_reaches_lora_and_dpo_clis() {
    let tmp = TmpPath::dir("rustymetal_g4_ple", "checkpoint-cli");
    let dir = tmp.join("model");
    write_e2b_safetensors_dir(&dir, 8, false, Dtype::BF16);
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"model":{"type":"BPE","vocab":{"!":0,"+":1,"?":2},"merges":[]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"},"added_tokens":[]}"#,
    ).unwrap();
    for (subcommand, row) in [
        ("lora-train", r#"{"prompt":"!","response":"+"}"#),
        ("dpo-train", r#"{"prompt":"!","chosen":"+","rejected":"?"}"#),
    ] {
        let data = tmp.join(format!("{subcommand}.jsonl"));
        std::fs::write(&data, row).unwrap();
        let adapter = tmp.join(subcommand);
        let run = |overrides: &[&str]| {
            Command::new(env!("CARGO_BIN_EXE_rustymetal"))
                .args([subcommand, "--cpu", "--raw", "--low-mem", "--skip-preflight", "--steps", "1"])
                .args(overrides)
                .arg("--data").arg(&data)
                .arg("--out").arg(&adapter)
                .arg(&dir).output().unwrap()
        };
        let refused = run(&[]);
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert_eq!(refused.status.code(), Some(1), "{subcommand}: {stderr}");
        assert!(stderr.contains(CHECKPOINT_REFUSAL), "{subcommand}: {stderr}");
        let uncheckpointed = run(&["--checkpoint-every", "0"]);
        assert!(uncheckpointed.status.success(), "{subcommand}: {}", String::from_utf8_lossy(&uncheckpointed.stderr));
        assert!(adapter.join("adapter_config.json").is_file(), "{subcommand}");
    }
}

#[test]
fn gemma4_ple_stage_ab_zero_ulp_matrix() {
    let _lk = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("rustymetal_g4_ple", "matrix");
    for ty in [GgmlType::F32, GgmlType::F16, GgmlType::BF16, GgmlType::Q8_0, GgmlType::Q6_K, GgmlType::Q5_K, GgmlType::Q4_K] {
        let p = tmp.join(format!("g4_ple_{}.gguf", ty.name()));
        write_ple_kvshare_gguf(&p, &PleCfg { dp: 256, pty: ty, ..Default::default() });
        for f32_res in [false, true] {
            let opts = GgufLoadOptions { f32_residual: f32_res, ..Default::default() };
            let mg = Gguf::open(&p, Device::Gpu).unwrap().load_model_with(opts).unwrap();
            let mc = Gguf::open(&p, Device::Cpu).unwrap().load_model_with(opts).unwrap();
            for (b, toks) in [(1usize, &[4u32][..]), (1, &[2, 7, 11, 19, 25][..]), (2, &[3, 8, 12, 5, 14, 21][..])] {
                let yg = mg.logits_from_hidden(&mg.hidden_states_batch(toks, b).unwrap()).unwrap().to_bits().unwrap();
                let yc = mc.logits_from_hidden(&mc.hidden_states_batch(toks, b).unwrap()).unwrap().to_bits().unwrap();
                assert_eq!(yg, yc, "type={} f32_res={f32_res} B={b} T={} GPU != CPU", ty.name(), toks.len() / b);
            }
        }
    }

    let (v_ple, nl, d_ple) = (8usize, 2usize, 16usize);
    let cols = nl * d_ple;
    let ple_file = tmp.join("ple_oob.bin");
    let raw_f32: Vec<f32> = (0..v_ple * cols).map(|i| 1.5 + i as f32 * 0.25).collect();
    std::fs::write(&ple_file, encode_ple_ggml_bytes(&raw_f32, GgmlType::BF16, 1)).unwrap();
    let mapped_tbl = PleTable::from_mapped_file(&ple_file, 0, v_ple, cols, GgmlType::BF16, None).unwrap();
    let dense_tbl = PleTable::from_f32(raw_f32, v_ple, cols).unwrap();
    let oob = [u32::MAX, v_ple as u32, (v_ple + 1) as u32, rustymetal::vision::media::token_ids(0, 1)[0]];
    for tbl in [&mapped_tbl, &dense_tbl] {
        for dt in [Dtype::BF16, Dtype::F32] {
            let (g, c) = (tbl.gather_tokens(&oob, 2, nl, d_ple, Some(16.0), dt, Device::Gpu).unwrap(), tbl.gather_tokens(&oob, 2, nl, d_ple, Some(16.0), dt, Device::Cpu).unwrap());
            assert_eq!((g.shape(), g.to_bits().unwrap()), (&[2, 2, nl, d_ple][..], c.to_bits().unwrap()));
            assert!(g.to_bits().unwrap().iter().all(|&b| b == 0));
        }
    }

    let specials = [0.0_f32, -0.0, f32::from_bits(1), f32::from_bits(0x8000_007f), 12.5, -7.25, f32::INFINITY, f32::NAN];
    let run_tail = |dev: Device| -> Vec<f32> {
        let mut src = Vec::with_capacity(16);
        for &v in &specials { src.extend([v, v * 0.5]); }
        let z = Array::from_slice(&src, &[8, 2], dev).unwrap().try_astype(Dtype::BF16).unwrap().try_transpose(&[1, 0]).unwrap();
        let p = Array::from_slice(&prng_vals(16, 77, 1.5, 0.2), &[8, 2], dev).unwrap().try_astype(Dtype::BF16).unwrap().try_transpose(&[1, 0]).unwrap();
        let (w, ls) = (Array::from_slice(&prng_vals(8, 88, 0.2, 1.0), &[8], dev).unwrap(), Array::from_slice(&[0.875_f32], &[1], dev).unwrap());
        let normed = p.try_astype(Dtype::F32).unwrap().try_rms_norm(&w, 1e-6).unwrap().try_astype(Dtype::BF16).unwrap();
        z.try_binary(&normed, BinaryOp::Add).unwrap().try_astype(Dtype::F32).unwrap().try_binary(&ls, BinaryOp::Mul).unwrap().try_astype(Dtype::BF16).unwrap().to_vec().unwrap()
    };
    for (a, b) in run_tail(Device::Gpu).into_iter().zip(run_tail(Device::Cpu)) {
        if a.is_nan() || b.is_nan() { assert!(a.is_nan() && b.is_nan()); } else { assert_eq!(a.to_bits(), b.to_bits()); }
    }
}

#[test]
fn gemma4_ple_kvshare_safety() {
    let _lk = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("rustymetal_g4_ple", "safety");
    let path = tmp.join("g4_e4b_like.gguf");
    write_ple_kvshare_gguf(&path, &PleCfg {
        nl: 6, sh: 2, swa: vec![true, true, true, false, true, false],
        hkv: vec![2, 2, 2, 2, 0, 0], sv: vec![true; 6], gv: vec![true; 6], ..Default::default()
    });
    let toks = [2u32, 6, 11, 15, 19, 23, 27];
    let fb = |a: Array| a.try_astype(Dtype::F32).unwrap().to_bits().unwrap();
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let (mut mg, mut mc) = (Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap(), Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap());
        mg.attn_impl = attn;
        mc.attn_impl = attn;
        assert_eq!(mg.cache_layers(), 4);
        let unc_g = fb(mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap());
        let unc_c = fb(mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap());
        assert_eq!(unc_g, unc_c, "{attn:?}: uncached GPU != CPU");

        let (mut ca_g, mut ca_c) = (mg.new_cache(), mc.new_cache());
        assert_eq!(ca_g.num_layers(), 4);
        let (one_g, one_c) = (fb(mg.forward(&toks, &mut ca_g, false).unwrap()), fb(mc.forward(&toks, &mut ca_c, false).unwrap()));
        assert_eq!((ca_g.len(), &one_g), (toks.len(), &one_c));
        if attn == AttnImpl::Exact { assert_eq!(one_g, unc_g); }

        let chunk_cfg = KvCacheConfig { prefill_chunk: Some(2), ..Default::default() };
        let (mut ch_g, mut ch_c) = (mg.new_cache_with(chunk_cfg).unwrap(), mc.new_cache_with(chunk_cfg).unwrap());
        let (cg, cc) = (fb(mg.forward(&toks[..5], &mut ch_g, false).unwrap()), fb(mc.forward(&toks[..5], &mut ch_c, false).unwrap()));
        assert_eq!((ch_g.len(), cg), (5, cc));
        ch_g.truncate_stateless(4).unwrap();
        ch_c.truncate_stateless(4).unwrap();
        assert_eq!(ch_g.len(), 4);
        assert!(ch_g.shrink_to_fit().unwrap() > 0);
        for &tk in &toks[4..] {
            assert_eq!(fb(mg.forward(&[tk], &mut ch_g, true).unwrap()), fb(mc.forward(&[tk], &mut ch_c, true).unwrap()));
        }
        assert_eq!(ch_g.len(), toks.len());
    }
}

fn assert_fmt(err: Option<Error>, want: &str) {
    match err {
        Some(Error::Format(m)) => assert_eq!(m, want),
        other => panic!("expected Format({want:?}), got {other:?}"),
    }
}

fn assert_unsup(err: Option<Error>, want: &str) {
    match err {
        Some(Error::Unsupported(m)) => assert_eq!(m, want),
        other => panic!("expected Unsupported({want:?}), got {other:?}"),
    }
}

#[test]
fn gemma4_topology_and_lora_isolation() {
    let _lk = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("rustymetal_g4_ple", "topo_lora");
    let bt = Gemma4Config {
        sliding_window: 4, is_swa: vec![true, false, true, false], head_dim_global: 16, head_dim_swa: 8,
        num_kv_heads_per_layer: vec![2, 1, 2, 1], rope_freq_base_global: 1_000_000.0, rope_freq_base_swa: 10_000.0,
        final_logit_softcapping: 30.0, num_experts: 0, num_experts_per_tok: 0, expert_intermediate_size: 0,
        hidden_size_per_layer_input: 8, vocab_size_per_layer_input: 32, num_kv_shared_layers: 2, use_double_wide_mlp: true,
    };
    let topo_err = |c: Gemma4Config, fi: usize| resolve_gemma4_layer_topology(&c, 4, fi, &[]).err();
    assert_fmt(topo_err(Gemma4Config { num_kv_shared_layers: 4, ..bt.clone() }, 32), "Gemma 4 topology: num_kv_shared_layers (4) must be < num_hidden_layers (4)");
    assert_fmt(topo_err(Gemma4Config { is_swa: vec![true, true, true, false], num_kv_heads_per_layer: vec![2; 4], ..bt.clone() }, 32), "Gemma 4 topology: shared layer 3 (global) has no non-shared donor in 0..2");
    assert_fmt(topo_err(Gemma4Config { num_kv_heads_per_layer: vec![2, 1, 4, 1], ..bt.clone() }, 32), "Gemma 4 topology: shared layer 2 num_key_value_heads (4) != donor layer 0 (2)");
    assert_fmt(topo_err(Gemma4Config { is_swa: vec![true; 4], num_kv_heads_per_layer: vec![2, 4, 2, 2], ..bt.clone() }, 32), "Gemma 4 donor layers of kind sliding disagree on attention head_count_kv (layer 0 has 2, layer 1 has 4)");
    assert_fmt(topo_err(Gemma4Config { vocab_size_per_layer_input: 0, ..bt.clone() }, 32), "Gemma 4 PLE: vocab_size_per_layer_input must be > 0 and num_layers * hidden_size_per_layer_input must not overflow");
    assert_fmt(topo_err(Gemma4Config { num_kv_shared_layers: 0, ..bt.clone() }, 32), "Gemma 4 use_double_wide_mlp = true requires num_kv_shared_layers > 0 and dense FFN");
    assert_fmt(topo_err(bt, usize::MAX), &format!("Gemma 4 double-wide intermediate_size {} * 2 overflows", usize::MAX));

    // R5, R6, R8a/b/c, R9, R16, R17 on GGUF
    let ge = |tag: &str, cfg: PleCfg| -> Option<Error> {
        let p = tmp.join(format!("{tag}.gguf"));
        write_ple_kvshare_gguf(&p, &cfg);
        Gguf::open(&p, Device::Cpu).unwrap().load_model().err()
    };
    let d0 = PleCfg::default();
    assert_fmt(ge("r5", PleCfg { dp: 0, xple: true, ..d0.clone() }), "Gemma 4 PLE tensor \"per_layer_proj_norm.weight\" present without hidden_size_per_layer_input > 0");
    assert_fmt(ge("r6", PleCfg { miss: Some("blk.1.proj.weight".into()), ..d0.clone() }), "Gemma 4 hidden_size_per_layer_input = 64 but tensor \"blk.1.proj.weight\" is missing");
    assert_fmt(ge("r8a", PleCfg { ffn: Some(vec![256, 256]), ..d0.clone() }), "GGUF metadata: gemma4.feed_forward_length has 2 entries, need 4");
    assert_fmt(ge("r8b", PleCfg { ffn: Some(vec![256, 0, 512, 512]), ..d0.clone() }), "GGUF metadata: gemma4.feed_forward_length entry 1 must be > 0");
    assert_unsup(ge("r8c", PleCfg { ffn: Some(vec![256, 256, 384, 512]), ..d0.clone() }), "Gemma 4 gemma4.feed_forward_length per-layer widths are not supported (expected uniform scalar or 2*256 on layers >= 2)");
    assert_unsup(ge("r9", PleCfg { dp: 256, pty: GgmlType::Q2_K, ..d0.clone() }), "per_layer_token_embd.weight: Gemma 4 PLE weights must be F32, F16, BF16, Q8_0, Q6_K, Q5_K or Q4_K, got Q2_K");
    assert_fmt(ge("r16", PleCfg { sv: vec![false, true, false, false], ..d0.clone() }), "Gemma 4 GGUF: SWA donor layer 0 is missing required blk.0.attn_v.weight");
    assert_fmt(ge("r17", PleCfg { swa: vec![false; 4], gv: vec![true, false, false, false], ..d0 }), "Gemma 4 GGUF: inconsistent blk.1.attn_v.weight across global donor layers");

    let (st_r9, st_r18, e2b_dir) = (tmp.join("st_r9"), tmp.join("st_r18"), tmp.join("e2b_st"));
    write_e2b_safetensors_dir(&st_r9, 8, false, Dtype::U32);
    assert_unsup(LlamaModel::load(&st_r9, Device::Cpu).err(), "model.language_model.embed_tokens_per_layer.weight: Gemma 4 PLE table must be BF16, F16 or F32, got U32");
    write_e2b_safetensors_dir(&st_r18, 8, false, Dtype::BF16);
    let bad_cfg = std::fs::read_to_string(st_r18.join("config.json")).unwrap().replace("\"num_global_key_value_heads\":null", "\"num_global_key_value_heads\":\"bad\"");
    std::fs::write(st_r18.join("config.json"), bad_cfg).unwrap();
    assert_fmt(LlamaModel::load(&st_r18, Device::Cpu).err(), "config.json: num_global_key_value_heads must be a non-negative integer or null");

    let w1_bin = tmp.join("w1.bin");
    std::fs::write(&w1_bin, vec![0u8; 64]).unwrap();
    let (w1_tbl, w1_msg) = PleTable::open_forced_mmap_fallback(&w1_bin, 0, 2, 16, GgmlType::BF16, None).unwrap();
    assert_eq!(w1_msg, ple_mmap_fallback_warning(&w1_bin, 64));
    assert_eq!(w1_msg, format!("warning: {}: PLE table mmap unavailable; reading 64 bytes into host memory", w1_bin.display()));
    assert!(!w1_tbl.is_mapped() && w1_tbl.host_owned_bytes() == 64);

    write_e2b_safetensors_dir(&e2b_dir, 8, true, Dtype::BF16);
    let ((mb, pm), (mb2, pnm)) = (preflight::estimate_weight_split(&e2b_dir, true).unwrap(), preflight::estimate_weight_split(&e2b_dir, false).unwrap());
    assert_eq!((mb, pm, pnm, preflight::estimate_weight_bytes_with(&e2b_dir, true).unwrap(), preflight::estimate_weight_bytes_with(&e2b_dir, false).unwrap()), (mb2, 0, 32 * 4 * 8 * 2, mb, mb + pnm));
    let facts = Facts { gpu: "t".into(), recommended_working_set: 1 << 30, physical_memory: Some(2 << 30), wired_limit_mb: Some(1024), wired_limit_bytes: Some(1 << 30), reclaimable_bytes: Some(2 << 30), ..Default::default() };
    let need = Need { base_weight_bytes: 512 << 20, ..Default::default() };
    assert_eq!((preflight::assess_with_host_only(&need, 600 << 20, &facts).level, preflight::assess_with_host_only(&need, 2 << 30, &facts).level), (Level::Pass, Level::Refuse));

    let (mg, mc) = (LlamaModel::load(&e2b_dir, Device::Gpu).unwrap(), LlamaModel::load(&e2b_dir, Device::Cpu).unwrap());
    let (mut mg, mut mc) = (mg, mc);
    assert_eq!(mg.gemma4.as_ref().unwrap().config.num_kv_heads_per_layer, vec![2; 4]);
    assert!((0..4).map(|i| mg.gemma4.as_ref().unwrap().layers[i].has_v_proj).eq([true, true, false, false]));
    let (mut c0, mut c1) = (mg.new_cache(), mg.new_cache());
    assert_unsup(mg.forward_batch_decode(&[1, 2], &mut [&mut c0, &mut c1]).err(), "Gemma 4 PLE / KV-sharing model does not support batched decode (B > 1) in this build: use B = 1");
    let p_tok = tmp.join("t.gguf");
    write_ple_kvshare_gguf(&p_tok, &PleCfg::default());
    let tok = Tokenizer::from_gguf(&Gguf::open(&p_tok, Device::Cpu).unwrap()).unwrap();
    let sc = ServeConfig {
        host: "127.0.0.1".into(), port: 0, slots: 2, ctx_size: 64, prefill_chunk: 32, profile: ServeProfile::Batch,
        coop_prefill_chunk: None, default_max_tokens: 8, alias: "g".into(), api_key: None, reasoning_split: false,
        kv_config: KvCacheConfig::default(), mtp_draft_k: None, mtp_draft_p_min: 0.0, mtp_min_accept: 0.12,
        jinja: false, chat_template: None, chat_template_kwargs: None, metrics: false, spec: SpecConfig::default(),
        persist: PersistConfig::default(), lora: vec![], lora_init_without_apply: false, max_queue_depth: 4, request_read_timeout: None,
        rewind_slots: None, rewind_budget_mib: None,
        ..ServeConfig::default()
    };
    assert_unsup(serve_with_listener(TcpListener::bind("127.0.0.1:0").unwrap(), &mg, &tok, sc, None).err(), "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build: batched shared-KV decode is not supported yet");
    let r15 = |tool: &str| format!("Gemma 4 PLE / shared-KV models are not yet supported by {tool} (deferred to Slice 2)");
    let mut sess_g = WeightEditSession::new(&mg).unwrap();
    assert_unsup(
        sess_g.seed_protected_ffn_direction(0, &[1.0; 32]).err(),
        "wsp: residual-direction projection and MGS basis on Gemma 4 PLE models require Stage B Jacobian pullback (use DampPleRows, ScaleColumns, ScaleAttentionHead, or AddLowRank)",
    );
    let aw_g = mg.attention_weights_at(&[2, 5], &[0, 3], &[0, 1], 1).unwrap();
    let aw_c = mc.attention_weights_at(&[2, 5], &[0, 3], &[0, 1], 1).unwrap();
    for (g, c) in aw_g.iter().zip(&aw_c) {
        assert_eq!(g.as_ref().unwrap().weights.to_bits().unwrap(), c.as_ref().unwrap().weights.to_bits().unwrap());
    }
    let mp_g = mg.mlp_activations_at(&[2, 5], &[0, 3], None, 1).unwrap();
    let mp_c = mc.mlp_activations_at(&[2, 5], &[0, 3], None, 1).unwrap();
    for (g, c) in mp_g.iter().zip(&mp_c) {
        let (rustymetal::steer::MlpActivationKind::Dense { act: ag }, rustymetal::steer::MlpActivationKind::Dense { act: ac }) = (&g.kind, &c.kind) else {
            panic!("expected dense Gemma 4 E2B MLP tap");
        };
        assert_eq!(ag.to_bits().unwrap(), ac.to_bits().unwrap());
    }
    assert_unsup(ImatrixCollector::new(&mg, &CollectOptions::default()).err(), &r15("imatrix"));

    for bad_t in ["per_layer_projection", "per_layer_input_gate", "per_layer_model_projection", "blk.0.proj"] {
        assert_unsup(LoraAdapter::new(&mg, LoraConfig { target_modules: LoraConfig::parse_targets(bad_t).unwrap(), ..Default::default() }).err(), &format!("target module {bad_t:?}: Gemma 4 per-layer embedding (PLE) projections do not support LoRA adapters"));
    }
    let dora = LoraConfig { r: 4, alpha: 8.0, seed: 33, use_dora: true, ..LoraConfig::all_linear() };
    let (ad_g, ad_c) = (LoraAdapter::new(&mg, dora.clone()).unwrap(), LoraAdapter::new(&mc, dora).unwrap());
    for l in 2..4 {
        assert!(ad_g.get(l, Module::K).is_none() && ad_g.get(l, Module::V).is_none());
        assert_eq!((ad_g.get(l, Module::Gate).unwrap().b.shape(), ad_g.get(l, Module::Down).unwrap().a.shape()), (&[64, 4][..], &[4, 64][..]));
    }
    let fb0: Vec<Vec<u32>> = base_arrays(&mg).iter().map(|a| a.to_bits().unwrap()).collect();
    assert_eq!(fb0.len(), 66);
    mg.adapter = Some(ad_g);
    mc.adapter = Some(ad_c);
    let toks = [2u32, 5, 9, 13, 17, 21];
    let mask = completion_mask(2, toks.len());
    let sg = LoraTrainer::new(&mg, 2e-3, 0.0).unwrap().step(&mut mg, &toks, &mask).unwrap();
    let sc = LoraTrainer::new(&mc, 2e-3, 0.0).unwrap().step(&mut mc, &toks, &mask).unwrap();
    assert_eq!(sg.loss.to_bits(), sc.loss.to_bits());
    assert_eq!(fb0, base_arrays(&mg).iter().map(|a| a.to_bits().unwrap()).collect::<Vec<_>>());

    let (ad_mg, ad_mc) = (mg.adapter.take().unwrap(), mc.adapter.take().unwrap());
    assert_unsup(ad_mg.merge_into(&mut mg, Some(Dtype::F16)).err(), "LoRA merge_into with target_dtype conversion is not supported on Gemma 4 PLE models (pass target_dtype = None)");
    ad_mg.merge_into(&mut mg, None).unwrap();
    ad_mc.merge_into(&mut mc, None).unwrap();
    let (ig, ic) = (LoraAdapter::new_ia3(&mg, Ia3Config::default()).unwrap(), LoraAdapter::new_ia3(&mc, Ia3Config::default()).unwrap());
    assert!(ig.get(2, Module::K).is_none() && ig.get(2, Module::V).is_none() && ig.params().len() == 8 && ig.params()[6].shape() == [1, 64]);
    mg.adapter = Some(ig);
    mc.adapter = Some(ic);
    assert_eq!(mg.logits_from_hidden(&mg.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap(), mc.logits_from_hidden(&mc.hidden_states(&toks).unwrap()).unwrap().to_bits().unwrap());
}

#[test]
fn gemma4_fusion_kv_savings_and_cli_refusals() {
    let _lk = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    {
        rustymetal::clear_kernel_cache().unwrap();
        let (b, t, l, dp, d) = (1usize, 2usize, 4usize, 64usize, 256usize);
        let (s_p, s_ctx, s_comb) = Gemma4Ple::scales(dp, d);
        let mk = |n, sh: &[usize], sd| Array::from_slice(&prng_vals(n, sd, 2.0, 0.0), sh, Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
        let proj_raw = mk(b * t * l * dp, &[b * t, l * dp], 11);
        let tbl = PleTable::from_f32(prng_vals(8 * l * dp, 12, 0.5, 0.0), 8, l * dp).unwrap();
        let (w_a, sc_a, sb_a) = (Array::from_slice(&prng_vals(dp, 13, 0.2, 1.0), &[dp], Device::Gpu).unwrap(), Array::scalar(s_ctx, Device::Gpu).unwrap(), Array::scalar(s_comb, Device::Gpu).unwrap());
        rustymetal::eval(&[&proj_raw, &w_a, &sc_a, &sb_a]).unwrap();
        let build_a = || {
            let ta = tbl.gather_tokens(&[2, 5], b, l, dp, Some(s_p), Dtype::BF16, Device::Gpu).unwrap();
            let pr = proj_raw.try_reshape(&[b, t, l, dp]).unwrap();
            let ps = pr.try_astype(Dtype::F32).unwrap().try_binary(&sc_a, BinaryOp::Mul).unwrap().try_astype(Dtype::BF16).unwrap();
            let cx = ps.try_astype(Dtype::F32).unwrap().try_rms_norm(&w_a, 1e-6).unwrap().try_astype(Dtype::BF16).unwrap();
            cx.try_astype(Dtype::F32).unwrap().try_binary(&ta.try_astype(Dtype::F32).unwrap(), BinaryOp::Add).unwrap().try_binary(&sb_a, BinaryOp::Mul).unwrap().try_astype(Dtype::BF16).unwrap()
        };
        let (af, au, d0) = (build_a(), build_a(), alloc::dispatches());
        eval_with(&[&af], EvalOptions { fuse: true }).unwrap();
        assert_eq!(alloc::dispatches() - d0, 1);
        eval_with(&[&au], EvalOptions { fuse: false }).unwrap();
        assert_eq!(af.to_bits().unwrap(), au.to_bits().unwrap());

        let (z, pbr) = (mk(b * t * d, &[b, t, d], 21), mk(b * t * d, &[b * t, d], 22));
        let (wb, ls) = (Array::from_slice(&prng_vals(d, 23, 0.2, 1.0), &[d], Device::Gpu).unwrap(), Array::from_slice(&[0.91_f32], &[1], Device::Gpu).unwrap());
        rustymetal::eval(&[&z, &pbr, &wb, &ls]).unwrap();
        let build_b = || {
            let n = pbr.try_reshape(&[b, t, d]).unwrap().try_astype(Dtype::F32).unwrap().try_rms_norm(&wb, 1e-6).unwrap().try_astype(Dtype::BF16).unwrap();
            z.try_binary(&n, BinaryOp::Add).unwrap().try_astype(Dtype::F32).unwrap().try_binary(&ls, BinaryOp::Mul).unwrap().try_astype(Dtype::BF16).unwrap()
        };
        let (bf, bu, d1) = (build_b(), build_b(), alloc::dispatches());
        eval_with(&[&bf], EvalOptions { fuse: true }).unwrap();
        assert_eq!(alloc::dispatches() - d1, 1);
        eval_with(&[&bu], EvalOptions { fuse: false }).unwrap();
        assert_eq!((bf.to_bits().unwrap(), rustymetal::fusion_last_error().unwrap()), (bu.to_bits().unwrap(), None));
    }

    let tmp = TmpPath::dir("rustymetal_g4_ple", "kv_cli");
    for (name, layers, shared, want_pct) in [("e4b", 42usize, 18usize, 42.857_f64), ("e2b", 35, 20, 57.142_f64)] {
        let mut is_swa: Vec<bool> = (0..layers).map(|i| (i + 1) % 6 != 0).collect();
        is_swa[layers - 1] = false;
        let mk_path = |sh: usize| {
            let p = tmp.join(format!("{name}_sh{sh}.gguf"));
            write_ple_kvshare_gguf(&p, &PleCfg {
                nl: layers, sh, d: 32, im: 32, dw: false, h: 4, hds: 16, hdg: 32,
                swa: is_swa.clone(), hkv: vec![2; layers], dp: 0, sv: vec![true; layers], gv: vec![true; layers], ..Default::default()
            });
            p
        };
        let m_full = Gguf::open(mk_path(0), Device::Cpu).unwrap().load_model().unwrap();
        let m_sh = Gguf::open(mk_path(shared), Device::Cpu).unwrap().load_model().unwrap();
        let b_full = m_full.kv_estimate(128, 2048, &KvCacheConfig::default(), KvUse::PromptThenDecode).bytes_per_token;
        let b_sh = m_sh.kv_estimate(128, 2048, &KvCacheConfig::default(), KvUse::PromptThenDecode).bytes_per_token;
        assert!((100.0 * (1.0 - (b_sh as f64 / b_full as f64)) - want_pct).abs() < 1.5);
    }

    let (ok_gguf, bad_r1, st_ok) = (tmp.join("ok.gguf"), tmp.join("r1.gguf"), tmp.join("st"));
    write_ple_kvshare_gguf(&ok_gguf, &PleCfg::default());
    write_ple_kvshare_gguf(&bad_r1, &PleCfg { sh: 4, ..Default::default() });
    write_e2b_safetensors_dir(&st_ok, 8, false, Dtype::BF16);
    std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer_gpt2.json"), st_ok.join("tokenizer.json")).unwrap();
    let (calib, prompts, ad_out, im_out) = (tmp.join("c.txt"), tmp.join("p.txt"), tmp.join("ad"), tmp.join("im.gguf"));
    std::fs::write(&calib, "w4 w5 w6 w7 w8 w9\n").unwrap();
    std::fs::write(&prompts, "!\n").unwrap();
    let ck1 = |args: &[&str], needle: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.code() == Some(1) && err.contains(needle), "{args:?}: {:?} {err}", out.status.code());
    };
    let (ok_s, r1_s, st_s, c_s, p_s, ad_s, im_s) = (ok_gguf.to_str().unwrap(), bad_r1.to_str().unwrap(), st_ok.to_str().unwrap(), calib.to_str().unwrap(), prompts.to_str().unwrap(), ad_out.to_str().unwrap(), im_out.to_str().unwrap());
    ck1(&["generate", r1_s, "hi"], "Gemma 4 topology: num_kv_shared_layers (4) must be < num_hidden_layers (4)");
    ck1(&["serve", "-m", ok_s, "--port", "0", "--slots", "2"], "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build");
    ck1(&["lora-train", "--targets", "per_layer_projection", "--data", c_s, "--out", ad_s, ok_s], "Gemma 4 per-layer embedding (PLE) projections do not support LoRA adapters");
    let ad_probe = Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(["wsp", "auto-deloop", "--model", st_s, "--prompts", p_s, "--budget", "10"]).output().unwrap();
    assert!(!String::from_utf8_lossy(&ad_probe.stderr).contains("deferred to Slice 2"), "wsp must no longer refuse Gemma 4 PLE / shared-KV");
    ck1(&["imatrix", "-c", "1", "-f", c_s, "-o", im_s, st_s], "Gemma 4 PLE / shared-KV models are not yet supported by imatrix (deferred to Slice 2)");
}
