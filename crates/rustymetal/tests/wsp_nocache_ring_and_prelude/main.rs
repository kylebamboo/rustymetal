//! Integration tests for Slice 2 (`wsp-nocache-ring-and-cache-prelude`):
//! - 2-shard zero-`mmap` `F_NOCACHE` `StreamRing`: `HOSTMEM_MAPPED_LIVE == 0`,
//!   `alloc::live_bytes()` delta `== 0` post-`Drop`, zero `POOL` pollution, `F8_E8M0` header support,
//!   anti-UAF `Arc::into_inner` recycle refusal, injected `EOF`, and injected worker panic.
//! - `W0Identity::from_safetensors_dir_header_only` parity vs `from_safetensors_dir` + `Glm5`.
//! - `wsp-prelude-v1` `ExecMode::Exact` `0-ULP` GPU == CPU parity (dense Llama + MXFP8 `glm_loop`
//!   + multi-stream `x0_streams`), provenance validation, and `rustymetal wsp cache-prelude` CLI.

#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;
mod arch_spec_parity;
mod discover_streaming;
mod lowrank_mount_and_bundle_boundaries;
mod round1_fixes;
mod serve_lowrank_edit_glm5;
mod tune_loop;
mod tune_loop_fixes;

use kernels::metal::HOSTMEM_MAPPED_LIVE;
use rustymetal::alloc;
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::{Facts, Need};
use rustymetal::safetensors::encode_raw_safetensors;
use rustymetal::wsp::{
    CachePreludeOpts, PRELUDE_EXEC_MODE, PRELUDE_FORMAT_VERSION, PreludeBundle, PreludeMetadata,
    PreludeModelSpec, ShardCatalog, StreamRing, StreamRingConfig, W0Identity,
    check_slot_buffer_limit, check_stream_preflight, load_prelude, run_model_prelude_exact,
    run_streaming_prelude_dir, save_prelude_atomic,
};
use rustymetal::{Array, Device, Dtype, Error};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

/// Process-global telemetry lock serializing `HOSTMEM_MAPPED_LIVE` and `alloc::live_bytes` checks.
pub(crate) static TELEMETRY_LOCK: Mutex<()> = Mutex::new(());

pub(crate) fn bf16_bytes(seed: usize, count: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let v = ((((seed * 131 + i * 17) % 19) as f32) - 9.0) * scale;
        out.extend_from_slice(&reference::fp::f32_to_bf16(v).to_le_bytes());
    }
    out
}

pub(crate) fn bf16_ones(count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    let one = reference::fp::f32_to_bf16(1.0).to_le_bytes();
    for _ in 0..count {
        out.extend_from_slice(&one);
    }
    out
}

pub(crate) fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn write_minimal_tokenizer(dir: &Path) {
    let tok = r#"{
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [],
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
  "post_processor": null,
  "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
  "model": {
    "type": "BPE",
    "vocab": {
      "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7,
      "i": 8, "j": 9, "k": 10, "l": 11, "m": 12, "n": 13, "o": 14, "p": 15
    },
    "merges": []
  }
}"#;
    std::fs::write(dir.join("tokenizer.json"), tok).unwrap();
}

/// Write a 2-shard 4-layer dense BF16 Llama-style checkpoint directory.
pub(crate) fn write_synthetic_dense_dir(dir: &Path) {
    let (vocab, h, inter, n_layers, heads, kv_heads, hd) = (16usize, 8, 16, 4, 2, 2, 4);
    let cfg = format!(
        r#"{{
  "model_type": "llama",
  "vocab_size": {vocab},
  "hidden_size": {h},
  "intermediate_size": {inter},
  "num_hidden_layers": {n_layers},
  "num_attention_heads": {heads},
  "num_key_value_heads": {kv_heads},
  "head_dim": {hd},
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_minimal_tokenizer(dir);

    let mut s1_store: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut s2_store: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut wmap = Vec::new();

    let push = |store: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                wmap: &mut Vec<String>,
                shard: &str,
                name: String,
                dtype: &str,
                shape: Vec<usize>,
                data: Vec<u8>| {
        wmap.push(format!("\"{name}\": \"{shard}\""));
        store.push((name, dtype.to_string(), shape, data));
    };

    push(
        &mut s1_store,
        &mut wmap,
        "model-00001-of-00002.safetensors",
        "model.embed_tokens.weight".into(),
        "BF16",
        vec![vocab, h],
        bf16_bytes(1, vocab * h, 0.05),
    );
    push(
        &mut s2_store,
        &mut wmap,
        "model-00002-of-00002.safetensors",
        "model.norm.weight".into(),
        "BF16",
        vec![h],
        bf16_ones(h),
    );

    for l in 0..n_layers {
        let (store, shard) = if l < 2 {
            (&mut s1_store, "model-00001-of-00002.safetensors")
        } else {
            (&mut s2_store, "model-00002-of-00002.safetensors")
        };
        let p = format!("model.layers.{l}");
        push(store, &mut wmap, shard, format!("{p}.input_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(store, &mut wmap, shard, format!("{p}.post_attention_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(store, &mut wmap, shard, format!("{p}.self_attn.q_proj.weight"), "BF16", vec![heads * hd, h], bf16_bytes(10 + l, heads * hd * h, 0.04));
        push(store, &mut wmap, shard, format!("{p}.self_attn.k_proj.weight"), "BF16", vec![kv_heads * hd, h], bf16_bytes(20 + l, kv_heads * hd * h, 0.04));
        push(store, &mut wmap, shard, format!("{p}.self_attn.v_proj.weight"), "BF16", vec![kv_heads * hd, h], bf16_bytes(30 + l, kv_heads * hd * h, 0.04));
        push(store, &mut wmap, shard, format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, heads * hd], bf16_bytes(40 + l, h * heads * hd, 0.04));
        push(store, &mut wmap, shard, format!("{p}.mlp.gate_proj.weight"), "BF16", vec![inter, h], bf16_bytes(50 + l, inter * h, 0.04));
        push(store, &mut wmap, shard, format!("{p}.mlp.up_proj.weight"), "BF16", vec![inter, h], bf16_bytes(60 + l, inter * h, 0.04));
        push(store, &mut wmap, shard, format!("{p}.mlp.down_proj.weight"), "BF16", vec![h, inter], bf16_bytes(70 + l, h * inter, 0.04));
    }

    for (fname, store) in [
        ("model-00001-of-00002.safetensors", &s1_store),
        ("model-00002-of-00002.safetensors", &s2_store),
    ] {
        let refs: Vec<(&str, &str, &[usize], &[u8])> = store
            .iter()
            .map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        let raw = encode_raw_safetensors(&refs, &[]).unwrap();
        std::fs::write(dir.join(fname), raw).unwrap();
    }
    let idx = format!("{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}", wmap.join(", "));
    std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
}

/// Write a 2-shard 3-layer synthetic `glm_loop` HF checkpoint with `F8_E4M3` + `F8_E8M0` MXFP8
/// routed experts on layer 1 (proving `F8_E8M0` header parsing + zero-`mmap` MXFP8 streaming).
pub(crate) fn write_synthetic_glm_loop_mxfp8_dir(dir: &Path) {
    let (vocab, h, inter, moe_inter, n_layers, heads) = (16usize, 32, 32, 32, 3, 2);
    let (q_lora, kv_lora, d_nope, d_r, d_v) = (16usize, 16, 8, 8, 8);
    let (idx_heads, idx_hd, idx_rope, n_exp, top_k) = (2usize, 16, 8, 2, 1);
    let cfg = format!(
        r#"{{
  "model_type": "glm_loop",
  "vocab_size": {vocab},
  "hidden_size": {h},
  "intermediate_size": {inter},
  "moe_intermediate_size": {moe_inter},
  "num_hidden_layers": {n_layers},
  "num_attention_heads": {heads},
  "q_lora_rank": {q_lora},
  "kv_lora_rank": {kv_lora},
  "qk_nope_head_dim": {d_nope},
  "qk_rope_head_dim": {d_r},
  "v_head_dim": {d_v},
  "first_k_dense_replace": 1,
  "n_routed_experts": {n_exp},
  "num_experts_per_tok": {top_k},
  "n_shared_experts": 1,
  "n_group": 1,
  "topk_group": 1,
  "routed_scaling_factor": 1.0,
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "index_n_heads": {idx_heads},
  "index_head_dim": {idx_hd},
  "index_rope_dim": {idx_rope},
  "index_topk": 4,
  "index_kpool": 1,
  "indexer_types": ["full", "shared", "full"],
  "hc_mult": 1,
  "loop_start": 2,
  "loop_end": 3,
  "loop_cycles": 2,
  "loop_swa_window": 128
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_minimal_tokenizer(dir);

    let mut s1_store: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut s2_store: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut wmap = Vec::new();
    let push = |store: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                wmap: &mut Vec<String>,
                shard: &str,
                name: String,
                dtype: &str,
                shape: Vec<usize>,
                data: Vec<u8>| {
        wmap.push(format!("\"{name}\": \"{shard}\""));
        store.push((name, dtype.to_string(), shape, data));
    };

    push(
        &mut s1_store,
        &mut wmap,
        "model-00001-of-00002.safetensors",
        "model.embed_tokens.weight".into(),
        "BF16",
        vec![vocab, h],
        bf16_bytes(3, vocab * h, 0.05),
    );
    push(
        &mut s2_store,
        &mut wmap,
        "model-00002-of-00002.safetensors",
        "model.norm.weight".into(),
        "BF16",
        vec![h],
        bf16_ones(h),
    );

    for l in 0..2usize {
        let (store, shard) = if l == 0 {
            (&mut s1_store, "model-00001-of-00002.safetensors")
        } else {
            (&mut s2_store, "model-00002-of-00002.safetensors")
        };
        let p = format!("model.layers.{l}");
        push(store, &mut wmap, shard, format!("{p}.input_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(store, &mut wmap, shard, format!("{p}.post_attention_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(store, &mut wmap, shard, format!("{p}.self_attn.q_a_proj.weight"), "BF16", vec![q_lora, h], bf16_bytes(10 + l, q_lora * h, 0.03));
        push(store, &mut wmap, shard, format!("{p}.self_attn.q_a_layernorm.weight"), "BF16", vec![q_lora], bf16_ones(q_lora));
        push(store, &mut wmap, shard, format!("{p}.self_attn.q_b_proj.weight"), "BF16", vec![heads * (d_nope + d_r), q_lora], bf16_bytes(20 + l, heads * (d_nope + d_r) * q_lora, 0.03));
        push(store, &mut wmap, shard, format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16", vec![kv_lora + d_r, h], bf16_bytes(30 + l, (kv_lora + d_r) * h, 0.03));
        push(store, &mut wmap, shard, format!("{p}.self_attn.kv_a_layernorm.weight"), "BF16", vec![kv_lora], bf16_ones(kv_lora));
        push(store, &mut wmap, shard, format!("{p}.self_attn.kv_b_proj.weight"), "BF16", vec![heads * (d_nope + d_v), kv_lora], bf16_bytes(40 + l, heads * (d_nope + d_v) * kv_lora, 0.03));
        push(store, &mut wmap, shard, format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, heads * d_v], bf16_bytes(50 + l, h * heads * d_v, 0.03));
        if l == 0 {
            push(store, &mut wmap, shard, format!("{p}.self_attn.indexer.wq_b.weight"), "BF16", vec![idx_heads * idx_hd, q_lora], bf16_bytes(55, idx_heads * idx_hd * q_lora, 0.03));
            push(store, &mut wmap, shard, format!("{p}.self_attn.indexer.wk.weight"), "BF16", vec![idx_hd, h], bf16_bytes(56, idx_hd * h, 0.03));
            push(store, &mut wmap, shard, format!("{p}.self_attn.indexer.k_norm.weight"), "BF16", vec![idx_hd], bf16_ones(idx_hd));
            push(store, &mut wmap, shard, format!("{p}.self_attn.indexer.k_norm.bias"), "BF16", vec![idx_hd], vec![0u8; idx_hd * 2]);
            push(store, &mut wmap, shard, format!("{p}.self_attn.indexer.weights_proj.weight"), "BF16", vec![idx_heads, h], bf16_bytes(57, idx_heads * h, 0.03));
            push(store, &mut wmap, shard, format!("{p}.mlp.gate_proj.weight"), "BF16", vec![inter, h], bf16_bytes(60, inter * h, 0.03));
            push(store, &mut wmap, shard, format!("{p}.mlp.up_proj.weight"), "BF16", vec![inter, h], bf16_bytes(61, inter * h, 0.03));
            push(store, &mut wmap, shard, format!("{p}.mlp.down_proj.weight"), "BF16", vec![h, inter], bf16_bytes(62, h * inter, 0.03));
        } else {
            push(store, &mut wmap, shard, format!("{p}.mlp.gate.weight"), "BF16", vec![n_exp, h], bf16_bytes(70, n_exp * h, 0.04));
            push(store, &mut wmap, shard, format!("{p}.mlp.gate.e_score_correction_bias"), "F32", vec![n_exp], f32_bytes(&[0.1, -0.1]));
            push(store, &mut wmap, shard, format!("{p}.mlp.shared_experts.gate_proj.weight"), "BF16", vec![moe_inter, h], bf16_bytes(71, moe_inter * h, 0.03));
            push(store, &mut wmap, shard, format!("{p}.mlp.shared_experts.up_proj.weight"), "BF16", vec![moe_inter, h], bf16_bytes(72, moe_inter * h, 0.03));
            push(store, &mut wmap, shard, format!("{p}.mlp.shared_experts.down_proj.weight"), "BF16", vec![h, moe_inter], bf16_bytes(73, h * moe_inter, 0.03));
            for e in 0..n_exp {
                for (proj, rows, cols, seed) in [
                    ("gate_proj", moe_inter, h, 80 + e),
                    ("up_proj", moe_inter, h, 90 + e),
                    ("down_proj", h, moe_inter, 100 + e),
                ] {
                    // Valid F8_E4M3 bytes (non-NaN) + F8_E8M0 scales (exponent 123 = 2^-4).
                    let qbytes: Vec<u8> = (0..(rows * cols))
                        .map(|i| (((seed * 19 + i * 7) % 100) as u8) | if i % 3 == 0 { 0x80 } else { 0x00 })
                        .collect();
                    let sbytes = vec![123u8; rows * (cols / 32)];
                    push(store, &mut wmap, shard, format!("{p}.mlp.experts.{e}.{proj}.weight"), "F8_E4M3", vec![rows, cols], qbytes);
                    push(store, &mut wmap, shard, format!("{p}.mlp.experts.{e}.{proj}.weight_scale_inv"), "F8_E8M0", vec![rows, cols / 32], sbytes);
                }
            }
        }
    }

    for (fname, store) in [
        ("model-00001-of-00002.safetensors", &s1_store),
        ("model-00002-of-00002.safetensors", &s2_store),
    ] {
        let refs: Vec<(&str, &str, &[usize], &[u8])> = store
            .iter()
            .map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        let raw = encode_raw_safetensors(&refs, &[]).unwrap();
        std::fs::write(dir.join(fname), raw).unwrap();
    }
    let idx = format!("{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}", wmap.join(", "));
    std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
}

#[test]
fn stream_ring_zero_mmap_zero_leak_recycle_guard_and_eof_and_panic() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();
    let dir = tmp_path::TmpPath::dir("wsp-stream-ring", "safety");
    write_synthetic_glm_loop_mxfp8_dir(&dir);

    let mapped_before = HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst);
    let live_before = alloc::live_bytes();
    let cached_before = alloc::cached_bytes();

    // 1. Open catalog with F8_E8M0 + F8_E4M3 + BF16 across 2 shards (zero mmap).
    let catalog = Arc::new(ShardCatalog::open_dir(&dir).unwrap());
    assert_eq!(catalog.shard_count(), 2);
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), mapped_before);
    assert_eq!(alloc::mapped_bytes(), 0);

    let p0 = catalog
        .plan_layer(0, &["model.layers.0.mlp.gate_proj.weight".into()])
        .unwrap();
    let p1 = catalog
        .plan_layer(
            1,
            &[
                "model.layers.1.mlp.experts.0.gate_proj.weight".into(),
                "model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv".into(),
            ],
        )
        .unwrap();
    let slot_bytes = p0.total_bytes.max(p1.total_bytes);

    // 2. max_buffer_length refusal emits exact pinned string.
    let mut oob_cfg = StreamRingConfig::new(Device::Gpu, slot_bytes);
    oob_cfg.max_buffer_limit = Some(slot_bytes.saturating_sub(1));
    let oob_err = StreamRing::open(Arc::clone(&catalog), oob_cfg).err().unwrap();
    assert_eq!(
        oob_err.to_string(),
        format!(
            "invalid argument: wsp: ring slot size {slot_bytes} exceeds device max_buffer_length ({})",
            slot_bytes.saturating_sub(1)
        )
    );

    // 3. Wired-limit preflight refusal emits sudo sysctl iogpu.wired_limit_mb=86016.
    let mut wired_cfg = StreamRingConfig::new(Device::Gpu, slot_bytes);
    wired_cfg.extra_resident_bytes = 76u64 << 30;
    wired_cfg.preflight_facts = Some(Facts {
        gpu: "Apple M3 Ultra".into(),
        recommended_working_set: 64u64 << 30,
        physical_memory: Some(96u64 << 30),
        wired_limit_mb: Some(0),
        wired_limit_bytes: None,
        reclaimable_bytes: Some(80u64 << 30),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    });
    let wired_err = StreamRing::open(Arc::clone(&catalog), wired_cfg).err().unwrap();
    assert!(
        wired_err.to_string().contains("sudo sysctl iogpu.wired_limit_mb=86016"),
        "expected wired_limit_mb=86016 guidance, got: {wired_err}"
    );
    assert_eq!(alloc::live_bytes(), live_before, "failed open must leak 0 bytes");

    // 4. Live 2-slot double buffering, anti-UAF Arc::into_inner refusal, and clean recycling.
    {
        let mut ring = StreamRing::open(Arc::clone(&catalog), StreamRingConfig::new(Device::Gpu, slot_bytes)).unwrap();
        let page = kernels::metal::PAGE_SIZE;
        let expected_ring_live = (2 * slot_bytes.max(1).div_ceil(page) * page) as isize;
        assert_eq!(alloc::live_bytes() - live_before, expected_ring_live);
        assert_eq!(alloc::cached_bytes(), cached_before, "ring slots must bypass POOL");

        ring.submit(p0.clone()).unwrap();
        ring.submit(p1.clone()).unwrap();

        let lease0 = ring.acquire().unwrap();
        assert_eq!(lease0.layer_idx(), 0);
        let w = lease0.array("model.layers.0.mlp.gate_proj.weight").unwrap();
        assert_eq!(lease0.storage_strong_count(), 2);
        // Keeping `w` alive MUST prevent recycling (`Arc::into_inner` fails closed).
        let live_view = w.clone();
        let err = ring.recycle(lease0).unwrap_err();
        assert!(
            matches!(err, Error::Internal(ref m) if m.contains("cannot recycle ring slot")),
            "expected recycle refusal with live Array view, got {err:?}"
        );
        drop(w);
        drop(live_view);

        // Lease 1 has F8_E4M3 + F8_E8M0 raw bytes and recycles cleanly once views drop.
        let lease1 = ring.acquire().unwrap();
        assert_eq!(lease1.layer_idx(), 1);
        let scale_raw = lease1.raw_bytes("model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv").unwrap();
        assert!(scale_raw.iter().all(|&b| b == 123));
        ring.recycle(lease1).unwrap();
    }
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), mapped_before);
    assert_eq!(alloc::live_bytes(), live_before, "StreamRing Drop must return live_bytes delta to 0");
    assert_eq!(alloc::cached_bytes(), cached_before, "Unpooled ring slots must never enter POOL");

    // 5. Injected worker panic returns typed Err without hanging and leaks 0 bytes.
    {
        let mut ring = StreamRing::open(Arc::clone(&catalog), StreamRingConfig::new(Device::Cpu, slot_bytes)).unwrap();
        ring.inject_worker_panic_on_layer(1);
        ring.submit(p0.clone()).unwrap();
        ring.submit(p1.clone()).unwrap();
        let l0 = ring.acquire().unwrap();
        ring.recycle(l0).unwrap();
        let panic_err = ring.acquire().err().unwrap();
        assert!(
            matches!(panic_err, Error::Internal(ref m) if m.contains("worker panicked")),
            "expected typed worker panic error, got {panic_err:?}"
        );
    }
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), mapped_before);
    assert_eq!(alloc::live_bytes(), live_before, "panicked StreamRing must leak 0 bytes");

    // 6. Injected EOF (truncating shard 2 after catalog open) emits exact verbatim Error::Io.
    {
        let mut ring = StreamRing::open(Arc::clone(&catalog), StreamRingConfig::new(Device::Cpu, slot_bytes)).unwrap();
        let shard2 = dir.join("model-00002-of-00002.safetensors");
        let t_off = p1.tensors[0].file_offset;
        let t_len = p1.tensors[0].byte_len;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&shard2)
            .unwrap()
            .set_len(t_off + 4)
            .unwrap();
        ring.submit(p1.clone()).unwrap();
        let eof_err = ring.acquire().err().unwrap();
        assert_eq!(
            eof_err.to_string(),
            format!(
                "I/O error: wsp: stream shard {}: truncated read at offset {t_off} (expected {t_len} bytes)",
                shard2.display()
            )
        );
    }
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), mapped_before);
    assert_eq!(alloc::live_bytes(), live_before, "EOF StreamRing must leak 0 bytes");

    let _ = check_slot_buffer_limit(10, 10);
    let _ = check_stream_preflight(
        &Need::default(),
        &Facts { cpu: true, ..Facts::default() },
        false,
    );
}

#[test]
fn streaming_prelude_dense_and_glm_loop_mxfp8_exact_0ulp_and_cli() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    // --- A. Dense 2-shard Llama model: header-only W0 == loaded W0, GPU == CPU == LlamaModel 0-ULP ---
    let dense_dir = tmp_path::TmpPath::dir("wsp-prelude-dense", "ckpt");
    write_synthetic_dense_dir(&dense_dir);
    let prompts_path = dense_dir.join("cal.jsonl");
    std::fs::write(&prompts_path, "{\"prompt\":\"abcd\"}\n{\"prompt\":\"efgh\"}\n").unwrap();

    let out_gpu = dense_dir.join("x0_gpu.safetensors");
    let out_cpu = dense_dir.join("x0_cpu.safetensors");

    let mapped_before = HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst);
    let rep_gpu = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: dense_dir.to_path_buf(),
        prompts_path: prompts_path.clone(),
        out_path: out_gpu.clone(),
        slot: Some(3),
        batch_size: 2,
        seq_len: 4,
        device: Device::Gpu,
        skip_preflight: false,
    })
    .unwrap();
    assert_eq!(
        HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst),
        mapped_before,
        "streaming cache-prelude must never mmap shards"
    );
    assert_eq!(rep_gpu.streamed_layers, 3);

    let rep_cpu = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: dense_dir.to_path_buf(),
        prompts_path: prompts_path.clone(),
        out_path: out_cpu.clone(),
        slot: Some(3),
        batch_size: 2,
        seq_len: 4,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    assert_eq!(rep_gpu.meta, rep_cpu.meta);

    let spec = PreludeModelSpec::from_safetensors_dir_header_only(&dense_dir).unwrap();
    let b_gpu = load_prelude(&out_gpu, &spec, Device::Gpu).unwrap();
    let b_cpu = load_prelude(&out_cpu, &spec, Device::Cpu).unwrap();
    assert_eq!(b_gpu.x0.shape(), &[2, 4, 8]);
    assert_eq!(b_gpu.x0.dtype(), Dtype::BF16);
    assert_eq!(b_gpu.x0.to_bits().unwrap(), b_cpu.x0.to_bits().unwrap(), "dense prelude GPU == CPU 0-ULP");
    assert_eq!(b_gpu.token_ids.to_bits().unwrap(), b_cpu.token_ids.to_bits().unwrap());
    assert_eq!(b_gpu.seq_lens.to_bits().unwrap(), vec![4, 4]);

    // Compare W0Identity header-only vs loaded LlamaModel AND compare x0 0-ULP vs LlamaModel!
    let loaded = LlamaModel::load(&dense_dir, Device::Gpu).unwrap();
    let w0_hdr = W0Identity::from_safetensors_dir_header_only(&dense_dir).unwrap();
    let w0_loaded = W0Identity::from_safetensors_dir(&dense_dir, &loaded).unwrap();
    assert_eq!(w0_hdr, w0_loaded, "header-only W0Identity must match loaded model W0Identity");

    let tok_vec = b_gpu.token_ids.to_bits().unwrap();
    let (model_x0, model_streams) = run_model_prelude_exact(&loaded, &tok_vec, 2, 3).unwrap();
    assert!(model_streams.is_none());
    assert_eq!(
        b_gpu.x0.to_bits().unwrap(),
        model_x0.to_bits().unwrap(),
        "streamed prelude x0 must match LlamaModel ExecMode::Exact 0-ULP"
    );
    drop((loaded, model_x0, b_gpu, b_cpu));

    // --- B. Synthetic glm_loop MXFP8 (F8_E4M3 + F8_E8M0): zero-mmap GPU == CPU 0-ULP ---
    let glm_dir = tmp_path::TmpPath::dir("wsp-prelude-glmloop", "ckpt");
    write_synthetic_glm_loop_mxfp8_dir(&glm_dir);
    let glm_prompts = glm_dir.join("cal.jsonl");
    std::fs::write(&glm_prompts, "{\"prompt\":\"abcd\"}\n{\"prompt\":\"efgh\"}\n").unwrap();
    let glm_gpu_out = glm_dir.join("x0_glm_gpu.safetensors");
    let glm_cpu_out = glm_dir.join("x0_glm_cpu.safetensors");

    let mapped_glm = HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst);
    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: glm_dir.to_path_buf(),
        prompts_path: glm_prompts.clone(),
        out_path: glm_gpu_out.clone(),
        slot: Some(2),
        batch_size: 2,
        seq_len: 4,
        device: Device::Gpu,
        skip_preflight: false,
    })
    .unwrap();
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), mapped_glm);

    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: glm_dir.to_path_buf(),
        prompts_path: glm_prompts.clone(),
        out_path: glm_cpu_out.clone(),
        slot: Some(2),
        batch_size: 2,
        seq_len: 4,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();

    let glm_spec = PreludeModelSpec::from_safetensors_dir_header_only(&glm_dir).unwrap();
    assert_eq!(glm_spec.loop_swa_window, 128);
    let g_gpu = load_prelude(&glm_gpu_out, &glm_spec, Device::Gpu).unwrap();
    let g_cpu = load_prelude(&glm_cpu_out, &glm_spec, Device::Cpu).unwrap();
    assert_eq!(g_gpu.x0.shape(), &[2, 4, 32]);
    assert_eq!(g_gpu.x0.dtype(), Dtype::BF16);
    assert_eq!(
        g_gpu.x0.to_bits().unwrap(),
        g_cpu.x0.to_bits().unwrap(),
        "glm_loop MXFP8 streaming prelude GPU == CPU 0-ULP"
    );

    // --- C. Optional 4-D x0_streams round-trip validation (`hc_mult = 4`, raw BF16 bit pinning) ---
    let stream_path = glm_dir.join("x0_streams.safetensors");
    let special_bf16: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x7fc5, 0xffd3, 0x3f80];
    let xs_pattern: Vec<u16> = (0..(2 * 4 * 4 * 8)).map(|i| special_bf16[i % special_bf16.len()]).collect();
    let x0_arr = Array::from_bits16(&[0x3f80u16; 2 * 4 * 8], &[2, 4, 8], Dtype::BF16, Device::Cpu).unwrap();
    let xs_arr = Array::from_bits16(&xs_pattern, &[2, 4, 4, 8], Dtype::BF16, Device::Cpu).unwrap();
    let ids_arr = Array::from_indices(&[1u32; 8], &[2, 4], Device::Cpu).unwrap();
    let lens_arr = Array::from_indices(&[4u32, 3], &[2], Device::Cpu).unwrap();
    let hc4_spec = PreludeModelSpec {
        w0_sha256: "a".repeat(64),
        model_arch: "glm5next".into(),
        num_layers: 12,
        hidden_size: 8,
        loop_swa_window: 0,
        hc_mult: 4,
    };
    let hc4_bundle = PreludeBundle {
        meta: PreludeMetadata {
            format: PRELUDE_FORMAT_VERSION.into(),
            w0_sha256: hc4_spec.w0_sha256.clone(),
            prompts_sha256: "b".repeat(64),
            tokenizer_sha256: "c".repeat(64),
            model_arch: hc4_spec.model_arch.clone(),
            slot: 4,
            num_layers: 12,
            hidden_size: 8,
            batch_size: 2,
            seq_len: 4,
            loop_swa_window: 0,
            exec_mode: PRELUDE_EXEC_MODE.into(),
            hc_mult: 4,
        },
        x0: x0_arr,
        token_ids: ids_arr,
        seq_lens: lens_arr,
        x0_streams: Some(xs_arr),
    };
    save_prelude_atomic(&stream_path, &hc4_bundle, &[]).unwrap();
    let reloaded = load_prelude(&stream_path, &hc4_spec, Device::Cpu).unwrap();
    let reloaded_xs = reloaded.x0_streams.as_ref().unwrap();
    assert_eq!(reloaded_xs.shape(), &[2, 4, 4, 8]);
    let want_u32: Vec<u32> = xs_pattern.iter().map(|&b| u32::from(b)).collect();
    assert_eq!(
        reloaded_xs.to_bits().unwrap(),
        want_u32,
        "x0_streams must preserve signed zero, subnormals, and payload NaN bits 0-ULP"
    );

    // --- D. CLI binary `rustymetal wsp cache-prelude` (incl. JSON escaping on path with spaces) ---
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let help = Command::new(bin).args(["wsp", "cache-prelude", "--help"]).output().unwrap();
    assert!(help.status.success(), "help stderr: {}", String::from_utf8_lossy(&help.stderr));

    let bad = Command::new(bin).args(["wsp", "cache-prelude", "--slot", "0"]).output().unwrap();
    assert_eq!(bad.status.code(), Some(2), "invalid --slot 0 must exit 2");

    let cli_out = dense_dir.join("x0 cli \"quoted\".safetensors");
    let run = Command::new(bin)
        .args([
            "wsp",
            "cache-prelude",
            "--model",
            dense_dir.to_str().unwrap(),
            "--prompts",
            prompts_path.to_str().unwrap(),
            "--out",
            cli_out.to_str().unwrap(),
            "--slot",
            "3",
            "--batch-size",
            "2",
            "--seq-len",
            "4",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let parsed_stdout = rustymetal::json::parse_bytes(&run.stdout).unwrap();
    assert_eq!(
        parsed_stdout.get("out").and_then(rustymetal::json::Json::as_str),
        Some(cli_out.to_str().unwrap()),
        "CLI JSON stdout must properly escape special characters in --out path"
    );
    let cli_loaded = load_prelude(&cli_out, &spec, Device::Cpu).unwrap();
    let ref_loaded = load_prelude(&out_cpu, &spec, Device::Cpu).unwrap();
    assert_eq!(cli_loaded.x0.to_bits().unwrap(), ref_loaded.x0.to_bits().unwrap());

    // Refuses overwriting active input file (exit 1).
    let clobber = Command::new(bin)
        .args([
            "wsp",
            "cache-prelude",
            "--model",
            dense_dir.to_str().unwrap(),
            "--prompts",
            prompts_path.to_str().unwrap(),
            "--out",
            prompts_path.to_str().unwrap(),
            "--slot",
            "3",
        ])
        .output()
        .unwrap();
    assert_eq!(clobber.status.code(), Some(1), "active input overwrite must fail with exit 1");
}
