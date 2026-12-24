//! Round 1 Fix Packet regressions for `wsp-nocache-ring-and-cache-prelude`:
//! - Fix #1: per-expert MXFP8 bounds/shape/dtype validation, DAZ `e=0/1`, `0xFF` & nonfinite refusals
//! - Fix #2: `glm_loop` `slot == loop_start` loaded parity, `slot > loop_start` & `hc_mult > 1` refusals
//! - Fix #3: uniform SWA `S > W` `0-ULP` parity vs ordinary `LlamaModel::hidden_states_batch` & arch allowlist
//! - Fix #4: DSA sparse `S > index_topk` producer/consumer `0-ULP` parity & missing-producer refusal
//! - Fix #5: `StreamRing::submit` bad `shard_idx` & understated `total_bytes` OOB refusal without poisoning

use super::{
    TELEMETRY_LOCK, bf16_bytes, bf16_ones, f32_bytes, tmp_path, write_minimal_tokenizer,
    write_synthetic_dense_dir, write_synthetic_glm_loop_mxfp8_dir,
};
use rustymetal::alloc;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::{TensorInfo, encode_raw_safetensors};
use rustymetal::wsp::{
    CachePreludeOpts, LayerLoadPlan, PRELUDE_EXEC_MODE, PRELUDE_FORMAT_VERSION, PlannedSlotTensor,
    PreludeBundle, PreludeMetadata, PreludeModelSpec, ShardCatalog, StreamRing, StreamRingConfig,
    load_prelude, run_model_prelude_exact, run_streaming_prelude_dir, save_prelude_atomic,
};
use rustymetal::{Array, Device, Dtype, Error};
use std::path::Path;
use std::sync::Arc;

#[test]
fn stream_ring_submit_rejects_bad_shard_idx_and_oob_without_poisoning() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tmp_path::TmpPath::dir("wsp-ring-fix5", "validate");
    write_synthetic_glm_loop_mxfp8_dir(&dir);
    let catalog = Arc::new(ShardCatalog::open_dir(&dir).unwrap());
    let good = catalog
        .plan_layer(0, &["model.layers.0.mlp.gate_proj.weight".into()])
        .unwrap();
    let slot_bytes = good.total_bytes;

    let mut ring = StreamRing::open(Arc::clone(&catalog), StreamRingConfig::new(Device::Cpu, slot_bytes)).unwrap();

    // 1. Out-of-range shard_idx fails in submit() before reaching worker thread.
    let bad_shard = LayerLoadPlan {
        layer_idx: 0,
        tensors: vec![PlannedSlotTensor {
            name: "bad.shard".into(),
            shard_idx: 99,
            file_offset: 0,
            dst_offset: 0,
            byte_len: 16,
            info: TensorInfo { name: "bad.shard".into(), dtype: "BF16".into(), shape: vec![8], begin: 0, end: 16 },
        }],
        total_bytes: 16,
    };
    let e1 = ring.submit(bad_shard).unwrap_err();
    assert!(matches!(e1, Error::InvalidArgument(ref m) if m.contains("shard_idx 99 out of range")));

    // 2. Understated total_bytes with dst_offset + byte_len > slot_bytes fails in submit().
    let bad_range = LayerLoadPlan {
        layer_idx: 0,
        tensors: vec![PlannedSlotTensor {
            name: "bad.range".into(),
            shard_idx: 0,
            file_offset: 0,
            dst_offset: slot_bytes,
            byte_len: 64,
            info: TensorInfo { name: "bad.range".into(), dtype: "BF16".into(), shape: vec![32], begin: 0, end: 64 },
        }],
        total_bytes: 0,
    };
    let e2 = ring.submit(bad_range).unwrap_err();
    assert!(matches!(e2, Error::InvalidArgument(ref m) if m.contains("exceeds ring slot capacity")));

    // 3. Ring remains healthy and serves a subsequent valid layer cleanly.
    ring.submit(good).unwrap();
    let lease = ring.acquire().unwrap();
    assert_eq!(lease.layer_idx(), 0);
    ring.recycle(lease).unwrap();
}

/// Customizable 2-shard 3-layer `glm_loop` MXFP8 HF checkpoint for Fixes #1/#2/#4.
pub(super) struct GlmFixtureOpts {
    index_topk: usize,
    hc_mult: usize,
    loop_start: usize,
    omit_l0_indexer: bool,
    idx_heads: usize,
    e1_scale_byte: u8,
    e1_q_override: Option<u8>,
    e1_bad_shape: bool,
    e1_bad_dtype: bool,
    n_routed_experts_override: Option<usize>,
    router_rows_override: Option<usize>,
    float_experts: bool,
    omit_e1_gate: bool,
}

impl Default for GlmFixtureOpts {
    fn default() -> Self {
        Self {
            index_topk: 4,
            hc_mult: 1,
            loop_start: 2,
            omit_l0_indexer: false,
            idx_heads: 2,
            e1_scale_byte: 123,
            e1_q_override: None,
            e1_bad_shape: false,
            e1_bad_dtype: false,
            n_routed_experts_override: None,
            router_rows_override: None,
            float_experts: false,
            omit_e1_gate: false,
        }
    }
}

pub(super) fn write_custom_glm_loop_dir(dir: &Path, o: &GlmFixtureOpts) {
    let (vocab, h, inter, moe_inter, n_layers, heads) = (16usize, 32, 32, 32, 3, 2);
    let (q_lora, kv_lora, d_nope, d_r, d_v) = (16usize, 16, 8, 8, 8);
    let (idx_hd, idx_rope, n_exp, top_k) = (16usize, 8, 2, 1);
    let cfg_n_exp = o.n_routed_experts_override.unwrap_or(n_exp);
    let router_rows = o.router_rows_override.unwrap_or(n_exp);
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
  "n_routed_experts": {cfg_n_exp},
  "num_experts_per_tok": {top_k},
  "n_shared_experts": 1,
  "n_group": 1,
  "topk_group": 1,
  "routed_scaling_factor": 1.0,
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "index_n_heads": {},
  "index_head_dim": {idx_hd},
  "index_rope_dim": {idx_rope},
  "index_topk": {},
  "index_kpool": 1,
  "indexer_types": ["full", "shared", "full"],
  "hc_mult": {},
  "loop_start": {},
  "loop_end": 3,
  "loop_cycles": 2,
  "loop_swa_window": 128
}}"#,
        o.idx_heads, o.index_topk, o.hc_mult, o.loop_start
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_minimal_tokenizer(dir);

    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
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

    push(&mut s1, &mut wmap, "s1.safetensors", "model.embed_tokens.weight".into(), "BF16", vec![vocab, h], bf16_bytes(3, vocab * h, 0.05));
    push(&mut s2, &mut wmap, "s2.safetensors", "model.norm.weight".into(), "BF16", vec![h], bf16_ones(h));
    push(&mut s2, &mut wmap, "s2.safetensors", "lm_head.weight".into(), "BF16", vec![vocab, h], bf16_bytes(4, vocab * h, 0.05));
    for c in 0..2usize {
        push(&mut s2, &mut wmap, "s2.safetensors", format!("model.loop_region_gate_1_{c}.weight"), "BF16", vec![1, h], bf16_bytes(5 + c, h, 0.02));
        push(&mut s2, &mut wmap, "s2.safetensors", format!("model.loop_region_gate_1_{c}.bias"), "BF16", vec![1], vec![0u8; 2]);
    }

    for l in 0..n_layers {
        let (st, sh) = if l == 0 { (&mut s1, "s1.safetensors") } else { (&mut s2, "s2.safetensors") };
        let p = format!("model.layers.{l}");
        push(st, &mut wmap, sh, format!("{p}.input_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(st, &mut wmap, sh, format!("{p}.post_attention_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(st, &mut wmap, sh, format!("{p}.self_attn.q_a_proj.weight"), "BF16", vec![q_lora, h], bf16_bytes(10 + l, q_lora * h, 0.03));
        push(st, &mut wmap, sh, format!("{p}.self_attn.q_a_layernorm.weight"), "BF16", vec![q_lora], bf16_ones(q_lora));
        push(st, &mut wmap, sh, format!("{p}.self_attn.q_b_proj.weight"), "BF16", vec![heads * (d_nope + d_r), q_lora], bf16_bytes(20 + l, heads * (d_nope + d_r) * q_lora, 0.03));
        push(st, &mut wmap, sh, format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16", vec![kv_lora + d_r, h], bf16_bytes(30 + l, (kv_lora + d_r) * h, 0.03));
        push(st, &mut wmap, sh, format!("{p}.self_attn.kv_a_layernorm.weight"), "BF16", vec![kv_lora], bf16_ones(kv_lora));
        push(st, &mut wmap, sh, format!("{p}.self_attn.kv_b_proj.weight"), "BF16", vec![heads * (d_nope + d_v), kv_lora], bf16_bytes(40 + l, heads * (d_nope + d_v) * kv_lora, 0.03));
        push(st, &mut wmap, sh, format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, heads * d_v], bf16_bytes(50 + l, h * heads * d_v, 0.03));
        if (l == 0 || l == 2) && !(l == 0 && o.omit_l0_indexer) {
            let ih = o.idx_heads.max(1);
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.wq_b.weight"), "BF16", vec![ih * idx_hd, q_lora], bf16_bytes(55 + l, ih * idx_hd * q_lora, 0.03));
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.wk.weight"), "BF16", vec![idx_hd, h], bf16_bytes(56 + l, idx_hd * h, 0.03));
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.k_norm.weight"), "BF16", vec![idx_hd], bf16_ones(idx_hd));
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.k_norm.bias"), "BF16", vec![idx_hd], vec![0u8; idx_hd * 2]);
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.weights_proj.weight"), "BF16", vec![ih, h], bf16_bytes(57 + l, ih * h, 0.03));
        }
        if l == 0 {
            push(st, &mut wmap, sh, format!("{p}.mlp.gate_proj.weight"), "BF16", vec![inter, h], bf16_bytes(60, inter * h, 0.03));
            push(st, &mut wmap, sh, format!("{p}.mlp.up_proj.weight"), "BF16", vec![inter, h], bf16_bytes(61, inter * h, 0.03));
            push(st, &mut wmap, sh, format!("{p}.mlp.down_proj.weight"), "BF16", vec![h, inter], bf16_bytes(62, h * inter, 0.03));
        } else {
            push(st, &mut wmap, sh, format!("{p}.mlp.gate.weight"), "BF16", vec![router_rows, h], bf16_bytes(70 + l, router_rows * h, 0.04));
            let bias_vals: Vec<f32> = (0..router_rows).map(|r| if r % 2 == 0 { 0.1 } else { -0.1 }).collect();
            push(st, &mut wmap, sh, format!("{p}.mlp.gate.e_score_correction_bias"), "F32", vec![router_rows], f32_bytes(&bias_vals));
            push(st, &mut wmap, sh, format!("{p}.mlp.shared_experts.gate_proj.weight"), "BF16", vec![moe_inter, h], bf16_bytes(71 + l, moe_inter * h, 0.03));
            push(st, &mut wmap, sh, format!("{p}.mlp.shared_experts.up_proj.weight"), "BF16", vec![moe_inter, h], bf16_bytes(72 + l, moe_inter * h, 0.03));
            push(st, &mut wmap, sh, format!("{p}.mlp.shared_experts.down_proj.weight"), "BF16", vec![h, moe_inter], bf16_bytes(73 + l, h * moe_inter, 0.03));
            for e in 0..n_exp {
                for (proj, rows, cols, seed) in [
                    ("gate_proj", moe_inter, h, 80 + l * 4 + e),
                    ("up_proj", moe_inter, h, 90 + l * 4 + e),
                    ("down_proj", h, moe_inter, 100 + l * 4 + e),
                ] {
                    if l == 1 && e == 1 && proj == "gate_proj" && o.omit_e1_gate {
                        continue;
                    }
                    if o.float_experts {
                        push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight"), "BF16", vec![rows, cols], bf16_bytes(seed, rows * cols, 0.03));
                        continue;
                    }
                    if l == 1 && e == 1 && proj == "gate_proj" && o.e1_bad_dtype {
                        push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight"), "BF16", vec![rows, cols], bf16_bytes(seed, rows * cols, 0.03));
                        push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight_scale_inv"), "F8_E8M0", vec![rows, cols / 32], vec![123u8; rows * (cols / 32)]);
                        continue;
                    }
                    let eff_rows = if l == 1 && e == 1 && proj == "gate_proj" && o.e1_bad_shape { rows / 2 } else { rows };
                    let mut qbytes: Vec<u8> = (0..(eff_rows * cols))
                        .map(|i| (((seed * 19 + i * 7) % 100) as u8) | if i % 3 == 0 { 0x80 } else { 0x00 })
                        .collect();
                    if l == 1 && e == 1 && proj == "gate_proj" && let Some(q_ov) = o.e1_q_override {
                        qbytes[0] = q_ov;
                    }
                    let sb = if l == 1 && e == 1 && proj == "gate_proj" { o.e1_scale_byte } else { 123u8 };
                    let mut sbytes = vec![sb; eff_rows * (cols / 32)];
                    // Exercise valid e=0 and e=1 DAZ-safe UE8M0 exponents on layer 1 expert 0.
                    if l == 1 && e == 0 && proj == "gate_proj" && sbytes.len() >= 2 {
                        sbytes[0] = 0;
                        sbytes[1] = 1;
                    }
                    push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight"), "F8_E4M3", vec![eff_rows, cols], qbytes);
                    push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight_scale_inv"), "F8_E8M0", vec![eff_rows, cols / 32], sbytes);
                }
            }
        }
    }

    for (fname, store) in [("s1.safetensors", &s1), ("s2.safetensors", &s2)] {
        let refs: Vec<(&str, &str, &[usize], &[u8])> = store
            .iter()
            .map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(dir.join(fname), encode_raw_safetensors(&refs, &[]).unwrap()).unwrap();
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}", wmap.join(", ")),
    )
    .unwrap();
}

#[test]
fn glm_loop_mxfp8_daz_refusals_preloop_boundary_and_sparse_dsa_parity() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    // 1. Sparse producer/consumer S=6 > index_topk=2 with e=0/1 DAZ scales:
    //    streamed GPU == streamed CPU == hf_to_gguf+Gguf loaded Glm5 LlamaModel 0-ULP!
    let sparse_dir = tmp_path::TmpPath::dir("wsp-glm-fix", "sparse-daz");
    write_custom_glm_loop_dir(&sparse_dir, &GlmFixtureOpts { index_topk: 2, ..GlmFixtureOpts::default() });
    let prompts = sparse_dir.join("cal.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"abcdef\"}\n{\"prompt\":\"ghijkl\"}\n").unwrap();
    let out_gpu = sparse_dir.join("x0_gpu.safetensors");
    let out_cpu = sparse_dir.join("x0_cpu.safetensors");

    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: sparse_dir.to_path_buf(), prompts_path: prompts.clone(), out_path: out_gpu.clone(),
        slot: Some(2), batch_size: 2, seq_len: 6, device: Device::Gpu, skip_preflight: false,
    }).unwrap();
    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: sparse_dir.to_path_buf(), prompts_path: prompts.clone(), out_path: out_cpu.clone(),
        slot: Some(2), batch_size: 2, seq_len: 6, device: Device::Cpu, skip_preflight: false,
    }).unwrap();
    let spec = PreludeModelSpec::from_safetensors_dir_header_only(&sparse_dir).unwrap();
    let g = load_prelude(&out_gpu, &spec, Device::Gpu).unwrap();
    let c = load_prelude(&out_cpu, &spec, Device::Cpu).unwrap();
    assert_eq!(g.x0.shape(), &[2, 6, 32]);
    assert_eq!(g.x0.to_bits().unwrap(), c.x0.to_bits().unwrap(), "sparse S=6>topk=2 + e=0/1 DAZ GPU == CPU 0-ULP");

    let gguf_src = tmp_path::TmpPath::dir("wsp-glm-fix", "gguf-src");
    for fname in ["config.json", "model.safetensors.index.json", "s1.safetensors", "s2.safetensors"] {
        std::fs::copy(sparse_dir.join(fname), gguf_src.join(fname)).unwrap();
    }
    let gguf_path = gguf_src.join("ref.gguf");
    convert_hf_dir(&gguf_src, &gguf_path, &ConvertOptions::new(GgmlType::BF16)).unwrap();
    let loaded_glm = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
    let toks = g.token_ids.to_bits().unwrap();
    let (ref_x0, _) = run_model_prelude_exact(&loaded_glm, &toks, 2, 2).unwrap();
    assert_eq!(
        g.x0.to_bits().unwrap(),
        ref_x0.to_bits().unwrap(),
        "slot == loop_start streamed prelude must match loaded Glm5 model 0-ULP"
    );

    // 2. Fix #2: slot > loop_start refused with Error::Unsupported before streaming.
    let gt_err = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: sparse_dir.to_path_buf(), prompts_path: prompts.clone(), out_path: sparse_dir.join("gt.safetensors"),
        slot: Some(3), batch_size: 2, seq_len: 6, device: Device::Cpu, skip_preflight: false,
    }).unwrap_err();
    assert!(matches!(gt_err, Error::Unsupported(ref m) if m.contains("exceeds pre-loop boundary loop_start 2")));

    // 3. Fix #2: hc_mult > 1 refused in streamed glm_loop AND in save_prelude_atomic without x0_streams.
    let hc_dir = tmp_path::TmpPath::dir("wsp-glm-fix", "hc4");
    write_custom_glm_loop_dir(&hc_dir, &GlmFixtureOpts { hc_mult: 4, ..GlmFixtureOpts::default() });
    let hc_prompts = hc_dir.join("cal.jsonl");
    std::fs::write(&hc_prompts, "{\"prompt\":\"abcd\"}\n").unwrap();
    let hc_err = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: hc_dir.to_path_buf(), prompts_path: hc_prompts, out_path: hc_dir.join("x0.safetensors"),
        slot: Some(2), batch_size: 1, seq_len: 4, device: Device::Cpu, skip_preflight: false,
    }).unwrap_err();
    assert!(matches!(hc_err, Error::Unsupported(ref m) if m.contains("hc_mult=4 > 1")));

    let bad_bundle = PreludeBundle {
        meta: PreludeMetadata {
            format: PRELUDE_FORMAT_VERSION.into(), w0_sha256: "a".repeat(64),
            prompts_sha256: "b".repeat(64), tokenizer_sha256: "c".repeat(64),
            model_arch: "glm5next".into(), slot: 2, num_layers: 4, hidden_size: 8,
            batch_size: 1, seq_len: 2, loop_swa_window: 0, exec_mode: PRELUDE_EXEC_MODE.into(), hc_mult: 4,
        },
        x0: Array::from_bits16(&[0u16; 16], &[1, 2, 8], Dtype::BF16, Device::Cpu).unwrap(),
        token_ids: Array::from_indices(&[0u32; 2], &[1, 2], Device::Cpu).unwrap(),
        seq_lens: Array::from_indices(&[2u32], &[1], Device::Cpu).unwrap(),
        x0_streams: None,
    };
    let save_err = save_prelude_atomic(&hc_dir.join("missing_streams.safetensors"), &bad_bundle, &[]).unwrap_err();
    assert!(matches!(save_err, Error::InvalidArgument(ref m) if m.contains("requires x0_streams")));

    // 4. Fix #1: MXFP8 refusals (0xFF scale, nonfinite FP8 NaN, mismatched shape, mismatched dtype).
    for (tag, opts, expect_substr) in [
        ("ff-scale", GlmFixtureOpts { e1_scale_byte: 0xff, ..GlmFixtureOpts::default() }, "UE8M0 NaN scale 0xff"),
        ("nan-fp8", GlmFixtureOpts { e1_q_override: Some(0x7f), ..GlmFixtureOpts::default() }, "non-finite MXFP8 element"),
        ("bad-shape", GlmFixtureOpts { e1_bad_shape: true, ..GlmFixtureOpts::default() }, "mismatches expected"),
        ("bad-dtype", GlmFixtureOpts { e1_bad_dtype: true, ..GlmFixtureOpts::default() }, "mismatches expected"),
    ] {
        let d = tmp_path::TmpPath::dir("wsp-mxfp8-refuse", tag);
        write_custom_glm_loop_dir(&d, &opts);
        let pr = d.join("cal.jsonl");
        std::fs::write(&pr, "{\"prompt\":\"abcd\"}\n").unwrap();
        let err = run_streaming_prelude_dir(&CachePreludeOpts {
            model_dir: d.to_path_buf(), prompts_path: pr, out_path: d.join("x0.safetensors"),
            slot: Some(2), batch_size: 1, seq_len: 4, device: Device::Cpu, skip_preflight: false,
        }).unwrap_err();
        assert!(err.to_string().contains(expect_substr), "{tag}: expected {expect_substr:?}, got {err}");
    }

    // 5. Fix #4: Missing DSA producer refused (both omitted weights and index_n_heads == 0).
    for (tag, opts) in [
        ("omit-weights", GlmFixtureOpts { omit_l0_indexer: true, ..GlmFixtureOpts::default() }),
        ("zero-heads", GlmFixtureOpts { idx_heads: 0, ..GlmFixtureOpts::default() }),
    ] {
        let d = tmp_path::TmpPath::dir("wsp-dsa-refuse", tag);
        write_custom_glm_loop_dir(&d, &opts);
        let pr = d.join("cal.jsonl");
        std::fs::write(&pr, "{\"prompt\":\"abcd\"}\n").unwrap();
        let err = run_streaming_prelude_dir(&CachePreludeOpts {
            model_dir: d.to_path_buf(), prompts_path: pr, out_path: d.join("x0.safetensors"),
            slot: Some(2), batch_size: 1, seq_len: 4, device: Device::Cpu, skip_preflight: false,
        }).unwrap_err();
        assert!(err.to_string().contains("declared \"full\" indexer_type"), "{tag}: got {err}");
    }
}

#[test]
fn dense_prelude_uniform_swa_matches_llama_model_exact_0ulp_and_refuses_unsupported_arch() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    // 1. Uniform SWA (mistral, sliding_window=2, seq_len=5 > W=2, 2 layers, slot=2):
    //    Token 0 has a huge distinct embedding so pos 4 differs strictly between W=2 and full causal.
    let swa_dir = tmp_path::TmpPath::dir("wsp-dense-swa", "mistral");
    let full_dir = tmp_path::TmpPath::dir("wsp-dense-swa", "full");
    let (vocab, h, inter, n_layers, heads, kv_heads, hd) = (16usize, 8, 16, 2, 2, 2, 4);
    let mk_cfg = |sw_line: &str| {
        format!(
            r#"{{
  "model_type": "mistral",
  "vocab_size": {vocab}, "hidden_size": {h}, "intermediate_size": {inter},
  "num_hidden_layers": {n_layers}, "num_attention_heads": {heads},
  "num_key_value_heads": {kv_heads}, "head_dim": {hd},
  "max_position_embeddings": 64, {sw_line}
  "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": true
}}"#
        )
    };
    let mut emb = bf16_bytes(1, vocab * h, 0.05);
    let spike = reference::fp::f32_to_bf16(20.0).to_le_bytes();
    for j in 0..h {
        emb[j * 2] = spike[0];
        emb[j * 2 + 1] = spike[1];
    }
    let mut tensors: Vec<(String, String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), "BF16".into(), vec![vocab, h], emb),
        ("model.norm.weight".into(), "BF16".into(), vec![h], bf16_ones(h)),
    ];
    for l in 0..n_layers {
        let p = format!("model.layers.{l}");
        tensors.push((format!("{p}.input_layernorm.weight"), "BF16".into(), vec![h], bf16_ones(h)));
        tensors.push((format!("{p}.post_attention_layernorm.weight"), "BF16".into(), vec![h], bf16_ones(h)));
        tensors.push((format!("{p}.self_attn.q_proj.weight"), "BF16".into(), vec![heads * hd, h], bf16_bytes(10 + l, heads * hd * h, 0.08)));
        tensors.push((format!("{p}.self_attn.k_proj.weight"), "BF16".into(), vec![kv_heads * hd, h], bf16_bytes(20 + l, kv_heads * hd * h, 0.08)));
        tensors.push((format!("{p}.self_attn.v_proj.weight"), "BF16".into(), vec![kv_heads * hd, h], bf16_bytes(30 + l, kv_heads * hd * h, 0.08)));
        tensors.push((format!("{p}.self_attn.o_proj.weight"), "BF16".into(), vec![h, heads * hd], bf16_bytes(40 + l, h * heads * hd, 0.08)));
        tensors.push((format!("{p}.mlp.gate_proj.weight"), "BF16".into(), vec![inter, h], bf16_bytes(50 + l, inter * h, 0.05)));
        tensors.push((format!("{p}.mlp.up_proj.weight"), "BF16".into(), vec![inter, h], bf16_bytes(60 + l, inter * h, 0.05)));
        tensors.push((format!("{p}.mlp.down_proj.weight"), "BF16".into(), vec![h, inter], bf16_bytes(70 + l, h * inter, 0.05)));
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> = tensors
        .iter()
        .map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    let shard_raw = encode_raw_safetensors(&refs, &[]).unwrap();
    for (d, sw_line) in [(&swa_dir, "\"sliding_window\": 2,"), (&full_dir, "")] {
        std::fs::write(d.join("config.json"), mk_cfg(sw_line)).unwrap();
        write_minimal_tokenizer(d);
        std::fs::write(d.join("model.safetensors"), &shard_raw).unwrap();
    }

    let prompts = swa_dir.join("cal.jsonl");
    std::fs::write(&prompts, "{\"prompt\":\"abcde\"}\n{\"prompt\":\"afghi\"}\n").unwrap();
    let swa_out_gpu = swa_dir.join("x0_swa_gpu.safetensors");
    let swa_out_cpu = swa_dir.join("x0_swa_cpu.safetensors");
    let full_out = full_dir.join("x0_full.safetensors");

    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: swa_dir.to_path_buf(), prompts_path: prompts.clone(), out_path: swa_out_gpu.clone(),
        slot: Some(2), batch_size: 2, seq_len: 5, device: Device::Gpu, skip_preflight: false,
    }).unwrap();
    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: swa_dir.to_path_buf(), prompts_path: prompts.clone(), out_path: swa_out_cpu.clone(),
        slot: Some(2), batch_size: 2, seq_len: 5, device: Device::Cpu, skip_preflight: false,
    }).unwrap();
    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: full_dir.to_path_buf(), prompts_path: prompts.clone(), out_path: full_out.clone(),
        slot: Some(2), batch_size: 2, seq_len: 5, device: Device::Gpu, skip_preflight: false,
    }).unwrap();

    let swa_spec = PreludeModelSpec::from_safetensors_dir_header_only(&swa_dir).unwrap();
    let full_spec = PreludeModelSpec::from_safetensors_dir_header_only(&full_dir).unwrap();
    let swa_gpu = load_prelude(&swa_out_gpu, &swa_spec, Device::Gpu).unwrap();
    let swa_cpu = load_prelude(&swa_out_cpu, &swa_spec, Device::Cpu).unwrap();
    let full_gpu = load_prelude(&full_out, &full_spec, Device::Gpu).unwrap();
    assert_eq!(swa_gpu.x0.to_bits().unwrap(), swa_cpu.x0.to_bits().unwrap(), "SWA streamed GPU == CPU 0-ULP");

    // Compare directly against ordinary LlamaModel::hidden_states_batch (ExecMode::Exact)!
    let loaded_swa = LlamaModel::load(&swa_dir, Device::Gpu).unwrap();
    let tok_vec = swa_gpu.token_ids.to_bits().unwrap();
    let ordinary_h = loaded_swa.hidden_states_batch(&tok_vec, 2).unwrap().try_astype(Dtype::BF16).unwrap();
    assert_eq!(
        swa_gpu.x0.to_bits().unwrap(),
        ordinary_h.to_bits().unwrap(),
        "uniform-SWA streamed prelude must match ordinary LlamaModel::hidden_states_batch 0-ULP"
    );
    assert_ne!(
        swa_gpu.x0.to_bits().unwrap(),
        full_gpu.x0.to_bits().unwrap(),
        "excluded pos-0 spike must separate SWA W=2 from full-causal attention"
    );

    // Non-identity attn_temp_scale (floor_scale=2 < seq_len=5): run_model_prelude_exact matches
    // ordinary LlamaModel::hidden_states_batch 0-ULP on GPU and CPU and diverges from scale=None.
    let mut loaded_temp_gpu = loaded_swa;
    loaded_temp_gpu.config.attn_temp_scale = Some((0.5, 2));
    let mut loaded_temp_cpu = LlamaModel::load(&swa_dir, Device::Cpu).unwrap();
    loaded_temp_cpu.config.attn_temp_scale = Some((0.5, 2));
    let (pre_temp_gpu, _) = run_model_prelude_exact(&loaded_temp_gpu, &tok_vec, 2, 2).unwrap();
    let (pre_temp_cpu, _) = run_model_prelude_exact(&loaded_temp_cpu, &tok_vec, 2, 2).unwrap();
    let ord_temp_gpu = loaded_temp_gpu.hidden_states_batch(&tok_vec, 2).unwrap().try_astype(Dtype::BF16).unwrap();
    let ord_temp_cpu = loaded_temp_cpu.hidden_states_batch(&tok_vec, 2).unwrap().try_astype(Dtype::BF16).unwrap();
    assert_eq!(
        pre_temp_gpu.to_bits().unwrap(),
        ord_temp_gpu.to_bits().unwrap(),
        "non-identity attn_temp_scale GPU prelude must match ordinary LlamaModel 0-ULP"
    );
    assert_eq!(
        pre_temp_cpu.to_bits().unwrap(),
        ord_temp_cpu.to_bits().unwrap(),
        "non-identity attn_temp_scale CPU prelude must match ordinary LlamaModel 0-ULP"
    );
    assert_eq!(
        pre_temp_gpu.to_bits().unwrap(),
        pre_temp_cpu.to_bits().unwrap(),
        "non-identity attn_temp_scale prelude GPU == CPU 0-ULP"
    );
    assert_ne!(
        pre_temp_gpu.to_bits().unwrap(),
        swa_gpu.x0.to_bits().unwrap(),
        "non-identity attn_temp_scale must alter hidden states relative to scale=None"
    );

    // 2. Unsupported dense architecture (`gemma2`) refused with Error::Unsupported.
    let bad_arch = tmp_path::TmpPath::dir("wsp-dense-bad-arch", "gemma2");
    write_synthetic_dense_dir(&bad_arch);
    let cfg_txt = std::fs::read_to_string(bad_arch.join("config.json")).unwrap().replace("\"llama\"", "\"gemma2\"");
    std::fs::write(bad_arch.join("config.json"), cfg_txt).unwrap();
    let bad_prompts = bad_arch.join("cal.jsonl");
    std::fs::write(&bad_prompts, "{\"prompt\":\"abcd\"}\n").unwrap();
    let err = run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: bad_arch.to_path_buf(), prompts_path: bad_prompts, out_path: bad_arch.join("x0.safetensors"),
        slot: Some(2), batch_size: 1, seq_len: 4, device: Device::Cpu, skip_preflight: false,
    }).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("unsupported dense architecture \"gemma2\"")));
}

#[test]
fn glm_loop_malformed_expert_count_refused_before_allocation() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    // Huge n_routed_experts (1 << 53 with 32x32 fits usize total_elems), router-vs-catalog
    // mismatch (both MXFP8 and float BF16 stacks), and missing expert slot must all fail closed
    // with Error::Format before allocating expert buffers (zero capacity panic).
    let cases = [
        (
            "huge-mxfp8",
            GlmFixtureOpts { n_routed_experts_override: Some(1usize << 53), ..GlmFixtureOpts::default() },
            "mismatches n_routed_experts=",
        ),
        (
            "catalog-short-mxfp8",
            GlmFixtureOpts {
                n_routed_experts_override: Some(4),
                router_rows_override: Some(4),
                ..GlmFixtureOpts::default()
            },
            "checkpoint tensors < n_routed_experts=4",
        ),
        (
            "huge-float",
            GlmFixtureOpts {
                n_routed_experts_override: Some(1usize << 53),
                float_experts: true,
                ..GlmFixtureOpts::default()
            },
            "mismatches n_routed_experts=",
        ),
        (
            "catalog-short-float",
            GlmFixtureOpts {
                n_routed_experts_override: Some(4),
                router_rows_override: Some(4),
                float_experts: true,
                ..GlmFixtureOpts::default()
            },
            "checkpoint tensors < n_routed_experts=4",
        ),
        (
            "missing-e1-slot",
            GlmFixtureOpts { omit_e1_gate: true, ..GlmFixtureOpts::default() },
            "checkpoint tensors < n_routed_experts=2",
        ),
    ];

    for (tag, opts, expect_substr) in cases {
        let d = tmp_path::TmpPath::dir("wsp-glm-bad-exp-count", tag);
        write_custom_glm_loop_dir(&d, &opts);
        let pr = d.join("cal.jsonl");
        std::fs::write(&pr, "{\"prompt\":\"abcd\"}\n").unwrap();
        let err = run_streaming_prelude_dir(&CachePreludeOpts {
            model_dir: d.to_path_buf(), prompts_path: pr, out_path: d.join("x0.safetensors"),
            slot: Some(2), batch_size: 1, seq_len: 4, device: Device::Cpu, skip_preflight: false,
        }).unwrap_err();
        assert!(
            matches!(err, Error::Format(ref m) if m.contains(expect_substr)),
            "{tag}: expected Error::Format containing {expect_substr:?}, got {err:?}"
        );
    }
}
