//! Suite 4: `GlmLoop` loader, `hf_to_gguf` streaming converter (MXFP8 unstacked experts,
//! `model.visual.*` skip, all 6 gate aliases, MTP, `glm_moe_dsa` routing), and every pinned
//! fail-closed refusal (incl. existing `wsp/mutate`, `steer/tap`, and `lora/active` gates).

use crate::{build_synth_glm_loop_model, rand_f32};
use reference::rng::Rng;
use rustymetal::gguf::{Arch, ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::glm5::{Glm5LoopConfig, loop_core::LOOP_GATE_PREFIXES};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::kvcache::{KvCache, KvCacheConfig};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::wsp::WeightEditSession;
use rustymetal::{Array, Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub(crate) fn tmp_dir(tag: &str) -> Result<std::path::PathBuf> {
    let p = std::env::temp_dir().join(format!("rmx-glm54-loop-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).map_err(|e| Error::Io(e.to_string()))?;
    Ok(p)
}

pub(crate) fn write_raw_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], Vec<u8>)]) -> Result<()> {
    let mut header = String::from("{");
    let mut offset = 0usize;
    let mut body = Vec::new();
    for (idx, (name, dt, shape, bytes)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let end = offset + bytes.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            sh.join(",")
        ));
        body.extend_from_slice(bytes);
        offset = end;
    }
    header.push('}');
    // Pad header so data section starts on an 8-byte boundary.
    while (8 + header.len()) % 8 != 0 {
        header.push(' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + header.len() + body.len());
    file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header.as_bytes());
    file_bytes.extend_from_slice(&body);
    std::fs::write(path, file_bytes).map_err(|e| Error::Io(e.to_string()))
}

fn bf16_bytes(rng: &mut Rng, n: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 2);
    for v in rand_f32(rng, n, scale, bias) {
        out.extend_from_slice(&reference::fp::f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn f32_bytes(rng: &mut Rng, n: usize, scale: f32, bias: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(n * 4);
    for v in rand_f32(rng, n, scale, bias) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Build a minimal valid synthetic HF `GlmLoopForConditionalGeneration` directory with:
/// - `3` backbone layers (`0`: dense Prelude, `1..2`: MoE LoopCore `cycles=2`, `2`: MoE Coda) + `1` MTP (`layers.3`)
/// - Unstacked MXFP8 experts (`F8_E4M3` + `U8` `weight_scale_inv`, `in_f = 32, out_f = 32`)
/// - `"full"` / `"shared"` `indexer_types`
/// - `model.visual.patch_embed.weight` (must be skipped cleanly)
/// - Configurable gate tensor alias (`gate_prefix`, `use_damp_name`)
fn build_synth_hf_glm_loop_dir(
    dir: &Path,
    gate_prefix: &str,
    use_damp_name: bool,
    extra_gate_override: Option<(&str, Vec<usize>, Vec<u8>)>,
    omit_bias_cycle: Option<usize>,
) -> Result<()> {
    let (vocab, d, q_rank, h, d_nope, d_r, d_c, d_v, inter, moe_inter, n_exp) =
        (32usize, 32, 16, 2, 8, 8, 16, 8, 32, 32, 2);
    let (idx_h, idx_d, idx_rd) = (2usize, 16usize, 8usize);
    let cfg_json = format!(
        r#"{{
  "architectures": ["GlmLoopForConditionalGeneration"],
  "model_type": "glm_loop",
  "text_config": {{
    "model_type": "glm_loop_text",
    "hidden_size": {d},
    "num_hidden_layers": 3,
    "num_nextn_predict_layers": 1,
    "num_attention_heads": {h},
    "vocab_size": {vocab},
    "intermediate_size": {inter},
    "moe_intermediate_size": {moe_inter},
    "n_routed_experts": {n_exp},
    "num_experts_per_tok": 1,
    "n_shared_experts": 1,
    "n_group": 1,
    "topk_group": 1,
    "routed_scaling_factor": 1.0,
    "norm_topk_prob": true,
    "first_k_dense_replace": 1,
    "rms_norm_eps": 1e-5,
    "max_position_embeddings": 4096,
    "q_lora_rank": {q_rank},
    "kv_lora_rank": {d_c},
    "qk_nope_head_dim": {d_nope},
    "qk_rope_head_dim": {d_r},
    "v_head_dim": {d_v},
    "rope_theta": 8000000.0,
    "index_n_heads": {idx_h},
    "index_head_dim": {idx_d},
    "index_rope_dim": {idx_rd},
    "index_topk": 16,
    "index_kpool": 1,
    "index_k_norm_eps": 1e-6,
    "indexer_types": ["full", "full", "shared"],
    "loop_start": 1,
    "loop_end": 2,
    "loop_cycles": 2,
    "loop_swa_window": 8,
    "loop_gate_norm_cast_bf16": true
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg_json).map_err(|e| Error::Io(e.to_string()))?;

    let mut rng = Rng::new(5404);
    let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_bf16 = |tensors: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
                    rng: &mut Rng,
                    name: String,
                    sh: Vec<usize>,
                    scale: f32,
                    bias: f32| {
        let n: usize = sh.iter().product();
        tensors.push((name, "BF16", sh, bf16_bytes(rng, n, scale, bias)));
    };

    // Vision tower dummy tensor (must be skipped cleanly in text-only Slice 2).
    add_bf16(&mut tensors, &mut rng, "model.visual.patch_embed.weight".into(), vec![8, 8], 0.1, 0.0);

    let lm = "model.language_model.";
    add_bf16(&mut tensors, &mut rng, format!("{lm}embed_tokens.weight"), vec![vocab, d], 0.15, 0.0);
    add_bf16(&mut tensors, &mut rng, format!("{lm}norm.weight"), vec![d], 0.05, 1.0);
    add_bf16(&mut tensors, &mut rng, "lm_head.weight".into(), vec![vocab, d], 0.15, 0.0);

    // Loop gates using requested alias.
    if let Some((name, sh, bytes)) = extra_gate_override {
        tensors.push((name.to_string(), "BF16", sh, bytes));
    } else {
        for c in 0..2usize {
            let base = if use_damp_name {
                format!("{gate_prefix}loop_damp_gates.{c}")
            } else {
                format!("{gate_prefix}loop_region_gate_1_{c}")
            };
            add_bf16(&mut tensors, &mut rng, format!("{base}.weight"), vec![1, d], 0.15, 0.0);
            if omit_bias_cycle != Some(c) {
                add_bf16(&mut tensors, &mut rng, format!("{base}.bias"), vec![1], 0.1, 0.05);
            }
        }
    }

    // Layers 0..3 (backbone) + Layer 3 (MTP NextN).
    for i in 0..4usize {
        let p = format!("{lm}layers.{i}");
        add_bf16(&mut tensors, &mut rng, format!("{p}.input_layernorm.weight"), vec![d], 0.05, 1.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.post_attention_layernorm.weight"), vec![d], 0.05, 1.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.q_a_proj.weight"), vec![q_rank, d], 0.12, 0.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.q_a_layernorm.weight"), vec![q_rank], 0.05, 1.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.q_b_proj.weight"), vec![h * (d_nope + d_r), q_rank], 0.12, 0.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), vec![d_c + d_r, d], 0.12, 0.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.kv_a_layernorm.weight"), vec![d_c], 0.05, 1.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.kv_b_proj.weight"), vec![h * (d_nope + d_v), d_c], 0.12, 0.0);
        add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.o_proj.weight"), vec![d, h * d_v], 0.12, 0.0);

        // Layer 2 is "shared" (no indexer tensors); layers 0, 1, and MTP layer 3 have full indexer.
        if i != 2 {
            add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.indexer.wq_b.weight"), vec![idx_h * idx_d, q_rank], 0.12, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.indexer.wk.weight"), vec![idx_d, d], 0.12, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.indexer.k_norm.weight"), vec![idx_d], 0.05, 1.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.indexer.k_norm.bias"), vec![idx_d], 0.05, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.self_attn.indexer.weights_proj.weight"), vec![idx_h, d], 0.12, 0.0);
        }

        if i == 0 {
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.gate_proj.weight"), vec![inter, d], 0.12, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.up_proj.weight"), vec![inter, d], 0.12, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.down_proj.weight"), vec![d, inter], 0.12, 0.0);
        } else {
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.gate.weight"), vec![n_exp, d], 0.12, 0.0);
            tensors.push((format!("{p}.mlp.gate.e_score_correction_bias"), "F32", vec![n_exp], f32_bytes(&mut rng, n_exp, 0.05, 0.0)));
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.shared_experts.gate_proj.weight"), vec![moe_inter, d], 0.12, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.shared_experts.up_proj.weight"), vec![moe_inter, d], 0.12, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.mlp.shared_experts.down_proj.weight"), vec![d, moe_inter], 0.12, 0.0);
            // Unstacked MXFP8 experts (`F8_E4M3` + `U8` UE8M0 block-32 scale).
            for e in 0..n_exp {
                for (proj, rows, cols) in [
                    ("gate_proj", moe_inter, d),
                    ("up_proj", moe_inter, d),
                    ("down_proj", d, moe_inter),
                ] {
                    // Valid finite E4M3 codes (avoid 0x7f / 0xff NaNs) and UE8M0 scales around 2^-3..2^0.
                    let w_bytes: Vec<u8> = (0..rows * cols)
                        .map(|k| ((k * 13 + e * 7 + i * 3) % 48) as u8)
                        .collect();
                    let s_bytes: Vec<u8> = (0..rows * (cols / 32))
                        .map(|k| (124 + ((k + e) % 3)) as u8)
                        .collect();
                    tensors.push((format!("{p}.mlp.experts.{e}.{proj}.weight"), "F8_E4M3", vec![rows, cols], w_bytes));
                    tensors.push((format!("{p}.mlp.experts.{e}.{proj}.weight_scale_inv"), "U8", vec![rows, cols / 32], s_bytes));
                }
            }
        }
        if i == 3 {
            add_bf16(&mut tensors, &mut rng, format!("{p}.enorm.weight"), vec![d], 0.05, 1.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.hnorm.weight"), vec![d], 0.05, 1.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.eh_proj.weight"), vec![d, 2 * d], 0.1, 0.0);
            add_bf16(&mut tensors, &mut rng, format!("{p}.shared_head.norm.weight"), vec![d], 0.05, 1.0);
        }
    }

    let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.clone()))
        .collect();
    write_raw_safetensors(&dir.join("model.safetensors"), &refs)
}

#[test]
fn glm54_loop_hf_to_gguf_roundtrip_all_6_aliases_and_mtp() -> Result<()> {
    // 1. Test ALL 6 loop gate aliases through `hf_to_gguf` -> `Gguf::open` -> `load_model` -> GPU == CPU 0-ULP.
    let mut canonical_gpu_bits: Option<Vec<u32>> = None;
    for (idx, pre) in LOOP_GATE_PREFIXES.iter().enumerate() {
        for use_damp in [false, true] {
            let dir = tmp_dir(&format!("alias-{idx}-{}", u8::from(use_damp)))?;
            let gguf_path = dir.join("out.gguf");
            build_synth_hf_glm_loop_dir(&dir, pre, use_damp, None, None)?;
            let plan = convert_hf_dir(&dir, &gguf_path, &ConvertOptions::new(GgmlType::BF16))?;
            assert!(
                plan.iter().any(|t| t.name == "loop_region_gate_1_0.weight"),
                "alias ({pre:?}, damp={use_damp}) must emit canonical loop_region_gate_1_0.weight"
            );
            assert!(
                plan.iter().all(|t| !t.hf_name.starts_with("model.visual.")),
                "model.visual.* must be skipped"
            );

            let cpu_m = Gguf::open(&gguf_path, Device::Cpu)?.load_model()?;
            let gpu_m = Gguf::open(&gguf_path, Device::Gpu)?.load_model()?;
            assert_eq!(cpu_m.cache_layers(), 4, "3 phys layers with 1-layer loop x2 -> 4 logical slots");
            assert!(cpu_m.mtp_head().is_some(), "layers.3 MTP block must load");
            let mut c_cpu = cpu_m.new_cache();
            let mut c_gpu = gpu_m.new_cache();
            let y_cpu = cpu_m.forward(&[1, 5, 9, 2, 7, 3, 11, 4, 8, 6], &mut c_cpu, false)?.to_bits()?;
            let y_gpu = gpu_m.forward(&[1, 5, 9, 2, 7, 3, 11, 4, 8, 6], &mut c_gpu, false)?.to_bits()?;
            assert_eq!(y_cpu, y_gpu, "alias ({pre:?}, damp={use_damp}) GPU == CPU 0-ULP");
            if let Some(ref want) = canonical_gpu_bits {
                assert_eq!(&y_gpu, want, "all 6 gate aliases must produce 0-ULP identical model logits");
            } else {
                canonical_gpu_bits = Some(y_gpu);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    // 2. Also verify direct GGUF loading of a non-canonical alias (`model.language_model.loop_damp_gates.{0,1}`).
    let dir = tmp_dir("direct-gguf-alias")?;
    let gguf_path = dir.join("alias.gguf");
    write_minimal_glm_loop_gguf(
        &gguf_path,
        "glm_loop",
        &[("glm_loop.attention.sliding_window", Value::U32(8))],
        "model.language_model.loop_damp_gates.",
        false,
        None,
    )?;
    let m = Gguf::open(&gguf_path, Device::Cpu)?.load_model()?;
    assert_eq!(m.cache_layers(), 3);
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

/// Write a tiny 2-layer `glm_loop` (or `glm_moe_dsa`) GGUF to exercise loader routing and refusals.
pub(crate) fn write_minimal_glm_loop_gguf(
    path: &Path,
    arch: &str,
    extra_md: &[(&str, Value)],
    gate_prefix: &str,
    gate_is_region_style: bool,
    bad_gate_shape: Option<Vec<usize>>,
) -> Result<()> {
    let (vocab, d, h, d_nope, d_r, d_c, d_v, ff) = (16usize, 16, 2, 4, 4, 8, 4, 16);
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(2)),
        (format!("{arch}.embedding_length"), Value::U32(d as u32)),
        (format!("{arch}.feed_forward_length"), Value::U32(ff as u32)),
        (format!("{arch}.attention.head_count"), Value::U32(h as u32)),
        (format!("{arch}.attention.head_count_kv"), Value::U32(1)),
        (format!("{arch}.attention.key_length"), Value::U32((d_c + d_r) as u32)),
        (format!("{arch}.attention.value_length"), Value::U32(d_c as u32)),
        (format!("{arch}.attention.kv_lora_rank"), Value::U32(d_c as u32)),
        (format!("{arch}.attention.key_length_mla"), Value::U32((d_nope + d_r) as u32)),
        (format!("{arch}.attention.value_length_mla"), Value::U32(d_v as u32)),
        (format!("{arch}.rope.dimension_count"), Value::U32(d_r as u32)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (format!("{arch}.vocab_size"), Value::U32(vocab as u32)),
        (format!("{arch}.context_length"), Value::U32(256)),
    ];
    if arch == "glm_loop" {
        md.push((format!("{arch}.loop_start"), Value::U32(0)));
        md.push((format!("{arch}.loop_end"), Value::U32(1)));
        md.push((format!("{arch}.loop_cycles"), Value::U32(2)));
    }
    for (k, v) in extra_md {
        md.retain(|(ek, _)| ek != *k);
        md.push(((*k).to_string(), v.clone()));
    }
    let mut tensors: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    tensors.insert("token_embd.weight".into(), vec![d, vocab]);
    tensors.insert("output_norm.weight".into(), vec![d]);
    tensors.insert("output.weight".into(), vec![d, vocab]);
    for i in 0..2usize {
        let p = format!("blk.{i}");
        tensors.insert(format!("{p}.attn_norm.weight"), vec![d]);
        tensors.insert(format!("{p}.ffn_norm.weight"), vec![d]);
        tensors.insert(format!("{p}.attn_q.weight"), vec![d, h * (d_nope + d_r)]);
        tensors.insert(format!("{p}.attn_kv_a_mqa.weight"), vec![d, d_c + d_r]);
        tensors.insert(format!("{p}.attn_kv_a_norm.weight"), vec![d_c]);
        tensors.insert(format!("{p}.attn_kv_b.weight"), vec![d_c, h * (d_nope + d_v)]);
        tensors.insert(format!("{p}.attn_output.weight"), vec![h * d_v, d]);
        tensors.insert(format!("{p}.ffn_gate.weight"), vec![d, ff]);
        tensors.insert(format!("{p}.ffn_up.weight"), vec![d, ff]);
        tensors.insert(format!("{p}.ffn_down.weight"), vec![ff, d]);
    }
    if arch == "glm_loop" {
        for c in 0..2usize {
            let base = if gate_is_region_style {
                format!("{gate_prefix}loop_region_gate_1_{c}")
            } else {
                format!("{gate_prefix}{c}")
            };
            let w_dims = if c == 0 {
                bad_gate_shape.clone().unwrap_or_else(|| vec![d, 1])
            } else {
                vec![d, 1]
            };
            tensors.insert(format!("{base}.weight"), w_dims);
            tensors.insert(format!("{base}.bias"), vec![1]);
        }
    }
    let specs: Vec<TensorSpec> = tensors
        .iter()
        .map(|(name, dims)| TensorSpec { name: name.clone(), ty: GgmlType::F32, dims: dims.clone() })
        .collect();
    let f = std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?;
    let mut w = GgufWriter::new(std::io::BufWriter::new(f), &md, specs)?;
    for dims in tensors.values() {
        let n: usize = dims.iter().product();
        w.write_tensor(&vec![0u8; n * 4])?;
    }
    w.finish()?;
    Ok(())
}

#[test]
fn glm54_loop_pinned_refusals_glm_moe_dsa_routing_and_existing_gates() -> Result<()> {
    // 1. All 5 `Glm5LoopConfig` validation error strings verbatim.
    let base = Glm5LoopConfig {
        loop_start: 1,
        loop_end: 3,
        loop_cycles: 2,
        loop_swa_window: 128,
        loop_gate_norm_cast_bf16: true,
    };
    let expect_err = |r: Result<()>| match r {
        Ok(()) => panic!("expected validation error"),
        Err(e) => e.to_string(),
    };
    assert_eq!(
        expect_err(Glm5LoopConfig { loop_cycles: 1, ..base.clone() }.validate(5, 1, None)),
        "invalid argument: Glm5LoopConfig: loop_cycles must be >= 2, got 1"
    );
    assert_eq!(
        expect_err(Glm5LoopConfig { loop_start: 4, loop_end: 2, ..base.clone() }.validate(5, 1, None)),
        "invalid argument: Glm5LoopConfig: invalid loop range [4, 2) for 5 layers"
    );
    assert_eq!(
        expect_err(Glm5LoopConfig { loop_swa_window: 0, ..base.clone() }.validate(5, 1, None)),
        "invalid argument: Glm5LoopConfig: loop_swa_window must be >= 1"
    );
    assert_eq!(
        expect_err(base.validate(5, 4, None)),
        "invalid argument: Glm5LoopConfig: looped execution requires hc_mult == 1, got 4"
    );
    assert_eq!(
        expect_err(base.validate(5, 1, Some(1))),
        "invalid argument: Glm5LoopConfig: expected 2 loop_region_gate weights, found 1"
    );

    // 2. Load/runtime gate refusals: missing bias for cycle 1 & vector `[16, 16]` gate shape.
    let dir_miss = tmp_dir("miss-bias")?;
    build_synth_hf_glm_loop_dir(&dir_miss, "", false, None, Some(1))?;
    let err_miss = match convert_hf_dir(&dir_miss, &dir_miss.join("o.gguf"), &ConvertOptions::new(GgmlType::BF16)) {
        Ok(_) => panic!("expected missing bias error"),
        Err(e) => e,
    };
    assert_eq!(err_miss.to_string(), "malformed input: GlmLoop: missing gate weight or bias for cycle 1");
    let _ = std::fs::remove_dir_all(&dir_miss);

    let dir_sh = tmp_dir("bad-gate-shape")?;
    let gg_sh = dir_sh.join("bad_shape.gguf");
    write_minimal_glm_loop_gguf(&gg_sh, "glm_loop", &[], "", true, Some(vec![16, 16]))?;
    let err_sh = match Gguf::open(&gg_sh, Device::Cpu)?.load_model() {
        Ok(_) => panic!("expected invalid gate shape error"),
        Err(e) => e,
    };
    assert_eq!(
        err_sh.to_string(),
        "invalid argument: GlmLoop: gate loop_region_gate_1_0.weight shape [16, 16], expected [1, 16]"
    );
    let _ = std::fs::remove_dir_all(&dir_sh);

    // 2b. Pass 2 missing Pass 1 KV snapshot pinned refusal.
    let err_p1 = match rustymetal::glm5::loop_core::require_pass1_snapshot(None, None, 54, 0) {
        Ok(_) => panic!("expected missing pass1 snapshot error"),
        Err(e) => e,
    };
    assert_eq!(
        err_p1.to_string(),
        "invalid argument: GlmLoop: Pass 2 slot 54 missing Pass 1 KV snapshot for 0"
    );

    // 3. Preserved Slice 1 error strings:
    //    (a) `"shared"` before `"full"` producer
    let dir_shr = tmp_dir("shared-before-full")?;
    let gg_shr = dir_shr.join("shr.gguf");
    write_minimal_glm_loop_gguf(
        &gg_shr,
        "glm_loop",
        &[(
            "glm_loop.attention.indexer_types",
            Value::Array(ArrayValue::String(vec!["shared".into(), "full".into()])),
        )],
        "",
        true,
        None,
    )?;
    let err_shr = match Gguf::open(&gg_shr, Device::Cpu)?.model_config() {
        Ok(_) => panic!("expected shared before full error"),
        Err(e) => e,
    };
    assert_eq!(
        err_shr.to_string(),
        "invalid argument: glm_loop.attention.indexer_types[0]: \"shared\" layer before any \"full\" producer"
    );
    let _ = std::fs::remove_dir_all(&dir_shr);

    //    (b) `DSA shared layer executed before its share_group producer populated indices`
    let mut bad_share_m = build_synth_glm_loop_model(Device::Cpu, Dtype::F32, 8, 8, true)?;
    if let Some(g5) = bad_share_m.glm5.as_mut()
        && let rustymetal::glm5::model::Glm5Mixer::Dsa(ref mut d) = g5.layers[0].mixer
    {
        d.indexer = None;
        d.share_group = Some(99);
    }
    let mut c_bs = bad_share_m.new_cache();
    let err_bs = match bad_share_m.forward(&[1, 2], &mut c_bs, true) {
        Ok(_) => panic!("expected missing producer error"),
        Err(e) => e,
    };
    assert_eq!(
        err_bs.to_string(),
        "invalid argument: DSA shared layer executed before its share_group producer populated indices"
    );

    //    (c) `mla_append: sliding-window and quantized MLA latent caches are not yet supported`
    let swa_cache = KvCache::new_mla_cache(4, KvCacheConfig { window: Some(8), ..KvCacheConfig::default() });
    let z = Array::from_slice(&[0.0f32; 12], &[1, 1, 1, 12], Device::Cpu)?;
    let err_mla = match swa_cache.mla_append(0, &z) {
        Ok(_) => panic!("expected SWA mla_append refusal"),
        Err(e) => e,
    };
    assert_eq!(
        err_mla.to_string(),
        "unsupported: mla_append: sliding-window and quantized MLA latent caches are not yet supported"
    );

    // 4. `glm_moe_dsa` routing: `Arch::check_supported` stays `DeepSeek2`, while `model_config()`
    //    routes to `Glm5Next` iff DSA indexer metadata/tensors exist.
    assert_eq!(Arch::check_supported("glm_moe_dsa")?, Arch::DeepSeek2);
    let dir_dsa = tmp_dir("glm-moe-dsa")?;
    let gg_plain = dir_dsa.join("plain.gguf");
    let gg_idx = dir_dsa.join("with_idx.gguf");
    write_minimal_glm_loop_gguf(
        &gg_plain,
        "glm_moe_dsa",
        &[
            ("glm_moe_dsa.expert_count", Value::U32(4)),
            ("glm_moe_dsa.expert_used_count", Value::U32(2)),
            ("glm_moe_dsa.expert_feed_forward_length", Value::U32(8)),
            ("glm_moe_dsa.leading_dense_block_count", Value::U32(2)),
        ],
        "",
        true,
        None,
    )?;
    write_minimal_glm_loop_gguf(
        &gg_idx,
        "glm_moe_dsa",
        &[("glm_moe_dsa.attention.index_head_count", Value::U32(2))],
        "",
        true,
        None,
    )?;
    assert_eq!(Gguf::open(&gg_plain, Device::Cpu)?.model_config()?.arch, Arch::DeepSeek2);
    let mc_idx = Gguf::open(&gg_idx, Device::Cpu)?.model_config()?;
    assert_eq!(mc_idx.arch, Arch::Glm5Next);
    assert!(mc_idx.glm5.is_some());
    let _ = std::fs::remove_dir_all(&dir_dsa);

    // 5. `wsp/mutate.rs` and `steer/tap.rs` still fail closed on `GlmLoop`, while `M5 lora`
    //    supports inference overlays on hooked GLM-5 projections and fails closed on unhooked ones.
    let mut loop_m = build_synth_glm_loop_model(Device::Cpu, Dtype::F32, 8, 8, true)?;
    assert!(matches!(WeightEditSession::new(&loop_m), Err(Error::Unsupported(_))));
    assert!(matches!(loop_m.hidden_states_at(&[1], &[0]), Err(Error::Unsupported(_))));
    assert!(matches!(loop_m.steerable_layers(), Err(Error::Unsupported(_))));
    assert_eq!(loop_m.adapter_unsupported_arch(), None);
    let unhooked_err = LoraAdapter::new(&loop_m, LoraConfig { r: 2, alpha: 2.0, ..LoraConfig::default() })
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(
        unhooked_err.contains("LoRA module model.layers.0.self_attn.q_proj is not yet supported on GLM-5 models"),
        "{unhooked_err:?}"
    );
    let mut c_base = loop_m.new_cache();
    let base_logits = loop_m.forward(&[1], &mut c_base, true)?.to_vec()?;
    let o_ad = LoraAdapter::new(
        &loop_m,
        LoraConfig {
            r: 2,
            alpha: 2.0,
            target_modules: rustymetal::lora::Targets::Modules(vec!["o_proj".into()]),
            ..LoraConfig::default()
        },
    )?;
    loop_m.adapter = Some(o_ad);
    let mut c_ad = loop_m.new_cache();
    let ad_logits = loop_m.forward(&[1], &mut c_ad, true)?.to_vec()?;
    assert_eq!(
        base_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        ad_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fresh B=0 LoRA adapter must be 0-ULP identical to base on GlmLoop"
    );

    Ok(())
}
