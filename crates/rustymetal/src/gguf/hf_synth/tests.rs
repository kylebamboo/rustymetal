//! Unit and roundtrip killer tests for reverse GGUF -> HF/MLX metadata synthesis,
//! whole-row RoPE + lockstep NVFP4 `.scale` un-permutation, 3D MoE stack/split planning,
//! sidecar exclusivity, attention-temperature guards, and atomic no-follow publication.

use super::*;
use crate::gguf::{ArrayValue, GgmlType, Gguf, Header, TensorInfo, Value, parse_header_from_file};
use crate::gguf_write::{GgufWriter, SLAB_BUDGET_BYTES, TensorSpec};
use crate::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use crate::json;
use crate::nn::{Config, LlamaModel};
use crate::safetensors::{RawTensorSpec, ShardedSafetensorsWriter, ShardedWriteOptions};
use crate::tmp_path::TmpPath;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::hf_synth::write_hf_tokenizer_files;
use crate::Device;
use std::collections::HashMap;
use std::path::Path;

const CHKTXT: &str = "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u{200d}🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български ''''''```````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL";

fn ok<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> T {
    r.unwrap_or_else(|e| panic!("unexpected error: {e}"))
}

fn byte_level_char_table() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let printable = (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let cp = if printable {
            b
        } else {
            extra += 1;
            255 + extra
        };
        map[b as usize] = char::from_u32(cp).unwrap_or('\0');
    }
    map
}

fn make_bpe_vocab_metadata(
    pre: &str,
    add_bos: Option<bool>,
    chat_template: Option<&str>,
) -> (Vec<(String, Value)>, usize) {
    let bc = byte_level_char_table();
    let mut tokens: Vec<String> = bc.iter().map(|c| c.to_string()).collect();
    let mut types = vec![1i32; 256];
    // Merged tokens and special tokens.
    let g_h = format!("{}h", bc[b' ' as usize]);
    tokens.push("he".into()); // 256
    types.push(1);
    tokens.push(g_h.clone()); // 257
    types.push(1);
    tokens.push("<|begin_of_text|>".into()); // 258
    types.push(3);
    tokens.push("<|end_of_text|>".into()); // 259
    types.push(3);
    tokens.push("<|eot_id|>".into()); // 260
    types.push(3);
    let merges = vec!["h e".to_string(), format!("{} h", bc[b' ' as usize])];

    let mut md = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String(pre.into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens.clone()))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(merges))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(258)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(259)),
        ("tokenizer.ggml.eot_token_id".into(), Value::U32(260)),
    ];
    if let Some(b) = add_bos {
        md.push(("tokenizer.ggml.add_bos_token".into(), Value::Bool(b)));
    }
    if let Some(ct) = chat_template {
        md.push(("tokenizer.chat_template".into(), Value::String(ct.into())));
    }
    (md, tokens.len())
}

fn det_bf16_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let q = ((s >> 48) as i32 % 19 - 9) as f32 * 0.03125;
        let bits = (q.to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn det_f32_norm_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    let mut s = seed.wrapping_add(0x1234_5678_9abc_def0);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = 0.85_f32 + ((s >> 56) as f32) * (0.3 / 256.0);
        // BF16-exact value (exact representation of an HF BF16 checkpoint widened to F32 by hf_to_gguf).
        let bf16_exact = f32::from_bits(v.to_bits() & 0xffff_0000);
        out.extend_from_slice(&bf16_exact.to_le_bytes());
    }
    out
}

fn det_f32_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 4);
    let mut s = seed.wrapping_add(0x243f_6a88_85a3_08d3);
    for _ in 0..count {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = ((s >> 48) as i32 % 17 - 8) as f32 * 0.0625;
        let bf16_exact = f32::from_bits(v.to_bits() & 0xffff_0000);
        out.extend_from_slice(&bf16_exact.to_le_bytes());
    }
    out
}

fn write_gguf_file(path: &Path, md: &[(String, Value)], tensors: &[(&str, GgmlType, Vec<usize>, Vec<u8>)]) {
    let specs: Vec<TensorSpec> = tensors
        .iter()
        .map(|(n, ty, dims, _)| TensorSpec { name: (*n).to_string(), ty: *ty, dims: dims.clone() })
        .collect();
    let mut buf = Vec::new();
    let mut gw = ok(GgufWriter::new(&mut buf, md, specs));
    for (_, _, _, data) in tensors {
        ok(gw.write_tensor(data));
    }
    ok(gw.finish());
    ok(std::fs::write(path, &buf));
}

fn f32_bytes_to_bf16_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() / 2);
    for &chunk in raw.as_chunks::<4>().0 {
        let bits = u32::from_le_bytes(chunk);
        out.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
    }
    out
}

/// Export a GGUF file into a synthesized HF directory using header-only metadata/tokenizer synth
/// plus `plan_gguf_to_hf_tensors` + `unpermute_raw_rows_checked`.
fn synth_gguf_to_hf_dir(gguf_path: &Path, hf_dir: &Path, layout: MoeExportLayout) {
    // Strictly header-only (zero mmap, zero GPU).
    let header = ok(parse_header_from_file(gguf_path));
    ok(write_hf_metadata_dir(hf_dir, &header, &HfSynthOptions::default()));
    ok(write_hf_tokenizer_files(hf_dir, &header, false));
    let plan = ok(plan_gguf_to_hf_tensors(&header, layout));

    let file_bytes = ok(std::fs::read(gguf_path));
    let by_name: HashMap<&str, &TensorInfo> = header.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let raw_specs: Vec<RawTensorSpec> = plan
        .iter()
        .map(|p| RawTensorSpec {
            name: p.hf_name.clone(),
            dtype: "BF16".to_string(),
            shape: p.hf_shape.clone(),
        })
        .collect();
    let mut writer = ok(ShardedSafetensorsWriter::create(
        hf_dir,
        raw_specs,
        ShardedWriteOptions { overwrite: true, ..Default::default() },
    ));
    for p in &plan {
        let ti = by_name.get(p.gguf_name.as_str()).unwrap_or_else(|| panic!("missing {}", p.gguf_name));
        let base = header.data_start + ti.offset;
        let t_bytes = &file_bytes[base..base + ti.nbytes];
        let start_b = p.src_row_offset * p.row_bytes;
        let total_b: usize = p.slabs.iter().map(|s| s.byte_len).sum();
        let slice = &t_bytes[start_b..start_b + total_b];
        let raw_out: Vec<u8> = match p.transform {
            HfTensorTransform::RopeUnpermute { heads, head_dim } => {
                ok(unpermute_raw_rows_checked(&p.gguf_name, slice, p.row_bytes, heads, head_dim))
            }
            HfTensorTransform::Copy | HfTensorTransform::Reshape1DtoRow => slice.to_vec(),
        };
        let out_bytes = if p.ty == GgmlType::F32 {
            f32_bytes_to_bf16_bytes(&raw_out)
        } else {
            raw_out
        };
        ok(writer.write_tensor(&p.hf_name, &out_bytes));
    }
    ok(writer.finish());
}

fn cpu_logits(model: &LlamaModel, tokens: &[u32]) -> Vec<f32> {
    let mut cache = model.new_cache();
    let out = ok(model.forward(tokens, &mut cache, false));
    ok(out.to_vec())
}

fn assert_bit_exact_logits(label: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{label}: logits length mismatch");
    let mut max_abs = 0.0_f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (x - y).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: logit[{i}] bit mismatch {x} ({:#010x}) vs {y} ({:#010x})",
            x.to_bits(),
            y.to_bits()
        );
    }
    assert_eq!(max_abs, 0.0, "{label}: max_abs_err must be 0.0");
}

fn build_dense_gguf(path: &Path, arch_tag: &str, pre: &str, qk_norm: bool, add_bos: Option<bool>, chat_tmpl: Option<&str>) {
    let (tok_md, vocab) = make_bpe_vocab_metadata(pre, add_bos, chat_tmpl);
    let (d, h, hkv, hd, inter) = (16usize, 4usize, 2usize, 4usize, 32usize);
    let k = |s: &str| format!("{arch_tag}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch_tag.into())),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("block_count"), Value::U32(1)),
        (k("feed_forward_length"), Value::U32(inter as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("general.file_type".into(), Value::U32(32)),
    ];
    md.extend(tok_md);

    let mut tensors = vec![
        ("token_embd.weight", GgmlType::BF16, vec![d, vocab], det_bf16_bytes(vocab * d, 1)),
        ("blk.0.attn_norm.weight", GgmlType::F32, vec![d], det_f32_norm_bytes(d, 2)),
        ("blk.0.attn_q.weight", GgmlType::BF16, vec![d, h * hd], det_bf16_bytes(h * hd * d, 3)),
        ("blk.0.attn_k.weight", GgmlType::BF16, vec![d, hkv * hd], det_bf16_bytes(hkv * hd * d, 4)),
        ("blk.0.attn_v.weight", GgmlType::BF16, vec![d, hkv * hd], det_bf16_bytes(hkv * hd * d, 5)),
        ("blk.0.attn_output.weight", GgmlType::BF16, vec![h * hd, d], det_bf16_bytes(d * h * hd, 6)),
        ("blk.0.ffn_norm.weight", GgmlType::F32, vec![d], det_f32_norm_bytes(d, 7)),
        ("blk.0.ffn_gate.weight", GgmlType::BF16, vec![d, inter], det_bf16_bytes(inter * d, 8)),
        ("blk.0.ffn_up.weight", GgmlType::BF16, vec![d, inter], det_bf16_bytes(inter * d, 9)),
        ("blk.0.ffn_down.weight", GgmlType::BF16, vec![inter, d], det_bf16_bytes(d * inter, 10)),
        ("output_norm.weight", GgmlType::F32, vec![d], det_f32_norm_bytes(d, 11)),
        ("output.weight", GgmlType::BF16, vec![d, vocab], det_bf16_bytes(vocab * d, 12)),
    ];
    if qk_norm {
        tensors.push(("blk.0.attn_q_norm.weight", GgmlType::F32, vec![hd], det_f32_norm_bytes(hd, 13)));
        tensors.push(("blk.0.attn_k_norm.weight", GgmlType::F32, vec![hd], det_f32_norm_bytes(hd, 14)));
    }
    write_gguf_file(path, &md, &tensors);
}

fn build_qwen3_moe_gguf(path: &Path) {
    let arch_tag = "qwen3moe";
    let (tok_md, vocab) = make_bpe_vocab_metadata("qwen2", Some(false), None);
    let (d, h, hkv, hd, e, top_k, moe_inter) = (16usize, 4usize, 2usize, 4usize, 4usize, 2usize, 16usize);
    let k = |s: &str| format!("{arch_tag}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch_tag.into())),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("block_count"), Value::U32(1)),
        (k("feed_forward_length"), Value::U32(moe_inter as u32)),
        (k("expert_count"), Value::U32(e as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(moe_inter as u32)),
        (k("expert_weights_norm"), Value::Bool(true)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("general.file_type".into(), Value::U32(32)),
    ];
    md.extend(tok_md);

    let tensors = vec![
        ("token_embd.weight", GgmlType::BF16, vec![d, vocab], det_bf16_bytes(vocab * d, 101)),
        ("blk.0.attn_norm.weight", GgmlType::F32, vec![d], det_f32_norm_bytes(d, 102)),
        ("blk.0.attn_q.weight", GgmlType::BF16, vec![d, h * hd], det_bf16_bytes(h * hd * d, 103)),
        ("blk.0.attn_k.weight", GgmlType::BF16, vec![d, hkv * hd], det_bf16_bytes(hkv * hd * d, 104)),
        ("blk.0.attn_v.weight", GgmlType::BF16, vec![d, hkv * hd], det_bf16_bytes(hkv * hd * d, 105)),
        ("blk.0.attn_output.weight", GgmlType::BF16, vec![h * hd, d], det_bf16_bytes(d * h * hd, 106)),
        ("blk.0.attn_q_norm.weight", GgmlType::F32, vec![hd], det_f32_norm_bytes(hd, 107)),
        ("blk.0.attn_k_norm.weight", GgmlType::F32, vec![hd], det_f32_norm_bytes(hd, 108)),
        ("blk.0.ffn_norm.weight", GgmlType::F32, vec![d], det_f32_norm_bytes(d, 109)),
        ("blk.0.ffn_gate_inp.weight", GgmlType::F32, vec![d, e], det_f32_bytes(e * d, 110)),
        ("blk.0.ffn_gate_exps.weight", GgmlType::BF16, vec![d, moe_inter, e], det_bf16_bytes(e * moe_inter * d, 111)),
        ("blk.0.ffn_up_exps.weight", GgmlType::BF16, vec![d, moe_inter, e], det_bf16_bytes(e * moe_inter * d, 112)),
        ("blk.0.ffn_down_exps.weight", GgmlType::BF16, vec![moe_inter, d, e], det_bf16_bytes(e * d * moe_inter, 113)),
        ("output_norm.weight", GgmlType::F32, vec![d], det_f32_norm_bytes(d, 114)),
        ("output.weight", GgmlType::BF16, vec![d, vocab], det_bf16_bytes(vocab * d, 115)),
    ];
    write_gguf_file(path, &md, &tensors);
}

fn verify_full_roundtrip(label: &str, gguf_path: &Path, layout: MoeExportLayout, pre_override: &str, expect_bos: bool) {
    let hf_dir = TmpPath::dir("rmx_synth_hf", label);
    synth_gguf_to_hf_dir(gguf_path, &hf_dir, layout);

    // Verify Config::from_json parses synthesized config.json cleanly.
    let cfg_bytes = ok(std::fs::read(hf_dir.join("config.json")));
    let _cfg = ok(Config::from_json(&ok(json::parse_bytes(&cfg_bytes))));

    let g_orig = ok(Gguf::open(gguf_path, Device::Cpu));
    let tok_orig = ok(Tokenizer::from_gguf(&g_orig));
    let tok_hf = ok(Tokenizer::from_file(hf_dir.join("tokenizer.json")));

    // 100% identical token IDs on CHKTXT (with and without special tokens).
    let ids_orig_sp = ok(tok_orig.encode(CHKTXT, true));
    let ids_hf_sp = ok(tok_hf.encode(CHKTXT, true));
    assert_eq!(ids_orig_sp, ids_hf_sp, "{label}: CHKTXT +special token IDs diverged");
    assert_eq!(ok(tok_orig.encode(CHKTXT, false)), ok(tok_hf.encode(CHKTXT, false)), "{label}: CHKTXT raw IDs diverged");
    if expect_bos {
        assert_eq!(ids_hf_sp.first().copied(), Some(258), "{label}: expected TemplateProcessing BOS 258");
    }

    // 0-ULP CPU logits parity: GGUF vs synthesized HF directory.
    let prompt = [258u32, 65, 66, 256, 257];
    let m_orig = ok(g_orig.load_model());
    let m_hf = ok(LlamaModel::load(&*hf_dir, Device::Cpu));
    let l_orig = cpu_logits(&m_orig, &prompt);
    let l_hf = cpu_logits(&m_hf, &prompt);
    assert_bit_exact_logits(&format!("{label}-gguf-vs-hf"), &l_orig, &l_hf);

    // Re-convert synthesized HF directory back to GGUF via hf_to_gguf and check 0-ULP logits + CHKTXT.
    let rt_gguf = TmpPath::new("rmx_synth_rt", "gguf");
    let mut copts = ConvertOptions::new(GgmlType::BF16);
    copts.pre_tokenizer = Some(pre_override.to_string());
    ok(convert_hf_dir(&hf_dir, &rt_gguf, &copts));

    let g_rt = ok(Gguf::open(&*rt_gguf, Device::Cpu));
    let tok_rt = ok(Tokenizer::from_gguf(&g_rt));
    assert_eq!(ok(tok_rt.encode(CHKTXT, true)), ids_orig_sp, "{label}: re-converted GGUF CHKTXT diverged");
    let m_rt = ok(g_rt.load_model());
    let l_rt = cpu_logits(&m_rt, &prompt);
    assert_bit_exact_logits(&format!("{label}-gguf-vs-rt-gguf"), &l_orig, &l_rt);
}

fn verify_nvfp4_lockstep_oracle() {
    // Explicit limitation: live `gguf/model.rs:395-397` refuses loading reordered per-row vector
    // `.scale` tensors until `convert-s6`. Verify per-row NVFP4 `.scale` lockstep un-permutation
    // directly against the `reference::gguf` dequantization oracle (`0-ULP` bit-exact).
    let (heads, kv_heads, hd, k_dim) = (4usize, 2usize, 4usize, 64usize);
    let rows = heads * hd;
    let row_bytes = GgmlType::NVFP4.type_size(); // 36 bytes for K = 64
    let mut raw = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let base = r * row_bytes;
        // Distinct valid UE4M3 scales (0x18..0x58) and nibbles per row.
        raw[base] = 0x20 + (r as u8) * 2;
        raw[base + 1] = 0x24 + (r as u8) * 2;
        raw[base + 2] = 0x28 + (r as u8) * 2;
        raw[base + 3] = 0x2c + (r as u8) * 2;
        for b in 0..32 {
            raw[base + 4 + b] = ((r as u8).wrapping_mul(13).wrapping_add(b as u8)) ^ 0x5a;
        }
    }
    let scales: Vec<f32> = (0..rows).map(|r| 0.25 + (r as f32) * 0.125).collect();

    let (unp_raw, unp_scales) = ok(unpermute_raw_rows_and_scale(
        "blk.0.attn_q.weight",
        &raw,
        row_bytes,
        "blk.0.attn_q.scale",
        GgmlType::F32,
        &scales,
        heads,
        hd,
    ));

    // Oracle A: dequant original rows with original scales, then unpermute dequantized f32 rows.
    let mut orig_planes = ok(reference::gguf::repack(reference::gguf::GgufFormat::NVFP4, &raw, rows, k_dim));
    ok(reference::gguf::apply_nvfp4_scales(&mut orig_planes.meta, rows, k_dim, &scales));

    // Oracle B: dequant unpermuted rows with lockstep unpermuted scales.
    let mut unp_planes = ok(reference::gguf::repack(reference::gguf::GgufFormat::NVFP4, &unp_raw, rows, k_dim));
    ok(reference::gguf::apply_nvfp4_scales(&mut unp_planes.meta, rows, k_dim, &unp_scales));

    let half = hd / 2;
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let src = h * hd + 2 * i + j;
                let dst = h * hd + j * half + i;
                for kk in 0..k_dim {
                    let a = reference::gguf::dequant_f32(reference::gguf::GgufFormat::NVFP4, &orig_planes, k_dim, src, kk);
                    let b = reference::gguf::dequant_f32(reference::gguf::GgufFormat::NVFP4, &unp_planes, k_dim, dst, kk);
                    assert_eq!(a.to_bits(), b.to_bits(), "NVFP4 lockstep 0-ULP mismatch at row {src}->{dst} col {kk}");
                }
            }
        }
    }

    // Scalar `.scale` invariance & strict arch gating (`Llama | Nanbeige` only; `None` on `Qwen3`).
    let scalar_out = ok(unpermute_f32_scale("blk.0.attn_k.scale", GgmlType::F32, &[1.75_f32], kv_heads, hd));
    assert_eq!(scalar_out, vec![1.75_f32]);
    assert_eq!(rope_unpermute_heads(Arch::Llama, "blk.0.attn_q.weight", heads, kv_heads), Some(heads));
    assert_eq!(rope_unpermute_heads(Arch::Llama, "blk.0.attn_k.bias", heads, kv_heads), Some(kv_heads));
    assert_eq!(rope_unpermute_heads(Arch::Nanbeige, "blk.0.attn_q.weight", heads, kv_heads), Some(heads));
    assert_eq!(rope_unpermute_heads(Arch::Qwen3, "blk.0.attn_q.weight", heads, kv_heads), None);
    assert_eq!(rope_unpermute_heads(Arch::Qwen3Moe, "blk.0.attn_k.weight", heads, kv_heads), None);
    assert_eq!(rope_unpermute_heads(Arch::Gemma4, "blk.0.attn_q.weight", heads, kv_heads), None);
    assert_eq!(rope_unpermute_heads(Arch::DeepSeek2, "blk.0.attn_q.weight", heads, kv_heads), None);
}

pub(super) fn run_roundtrip_killer() {
    assert_eq!(MOE_EXPERT_SLAB_BUDGET_BYTES, SLAB_BUDGET_BYTES);

    // 1. Tiny Llama (llama3 + BOS via TemplateProcessing + GGUF-permuted Q/K + chat_template).
    let p_llama = TmpPath::new("rmx_synth_src_a", "gguf");
    build_dense_gguf(&p_llama, "llama", "llama3", false, None, Some("{{ bos_token }}{{ messages[0].content }}"));
    verify_full_roundtrip("dense_a", &p_llama, MoeExportLayout::StackedSwitchMlp, "llama-bpe", true);

    // 2. Tiny Llama per-row NVFP4 `.scale` lockstep un-permutation oracle (`0-ULP`).
    verify_nvfp4_lockstep_oracle();

    // 3. Tiny Qwen3 (`qwen2`, `attn_q_norm`/`attn_k_norm`, no BOS).
    let p_q3 = TmpPath::new("rmx_synth_src_b", "gguf");
    build_dense_gguf(&p_q3, "qwen3", "qwen2", true, Some(false), None);
    verify_full_roundtrip("dense_b", &p_q3, MoeExportLayout::StackedSwitchMlp, "qwen2", false);

    // 4. Tiny Qwen3Moe (`E=4, top_k=2, qwen2`), BOTH `StackedSwitchMlp` AND `SplitPerExpert`.
    let p_moe = TmpPath::new("rmx_synth_src_c", "gguf");
    build_qwen3_moe_gguf(&p_moe);
    verify_full_roundtrip("moe_stack", &p_moe, MoeExportLayout::StackedSwitchMlp, "qwen2", false);
    verify_full_roundtrip("moe_split", &p_moe, MoeExportLayout::SplitPerExpert, "qwen2", false);

    // 5. SplitPerExpert NVFP4 `.scale` slicing (`len == 1 | E | E*out`), `ffn_gate_inp_shexp`
    //    `[D] -> [1, D]` reshape, Mixtral `block_sparse_moe.experts.{e}.{w1,w3,w2}`, and `<= 64 MiB` slabs.
    assert_eq!(
        ok(slice_nvfp4_expert_scale("exps.scale", GgmlType::F32, &[2.0], 4, 8, 2)),
        Nvfp4ScaleSlice::Broadcast(2.0)
    );
    assert_eq!(
        ok(slice_nvfp4_expert_scale("exps.scale", GgmlType::F32, &[1.0, 2.0, 3.0, 4.0], 4, 8, 2)),
        Nvfp4ScaleSlice::PerExpert(3.0)
    );
    let per_row: Vec<f32> = (1..=32).map(|x| x as f32).collect();
    assert_eq!(
        ok(slice_nvfp4_expert_scale("exps.scale", GgmlType::F32, &per_row, 4, 8, 2)),
        Nvfp4ScaleSlice::PerRow(&per_row[16..24])
    );

    let slabs = ok(plan_moe_expert_slabs("big_exps", 1024, 1024 * 1024, 1));
    assert!(slabs.len() >= 16);
    assert!(slabs.iter().all(|s| s.byte_len <= MOE_EXPERT_SLAB_BUDGET_BYTES));
    assert_eq!(slabs.iter().map(|s| s.row_count).sum::<usize>(), 1024);

    // Mixtral split naming + shared expert gate reshape.
    let mix_header = Header {
        version: 3,
        alignment: 32,
        data_start: 0,
        metadata: vec![
            ("general.architecture".into(), Value::String("llama".into())),
            ("llama.embedding_length".into(), Value::U32(16)),
            ("llama.block_count".into(), Value::U32(1)),
            ("llama.feed_forward_length".into(), Value::U32(32)),
            ("llama.expert_count".into(), Value::U32(2)),
            ("llama.expert_used_count".into(), Value::U32(1)),
            ("llama.attention.head_count".into(), Value::U32(4)),
            ("llama.attention.head_count_kv".into(), Value::U32(2)),
            ("llama.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ],
        tensors: vec![
            TensorInfo { name: "blk.0.ffn_gate_inp.weight".into(), ty: GgmlType::F32, dims: vec![16, 2], offset: 0, nbytes: 128 },
            TensorInfo { name: "blk.0.ffn_gate_exps.weight".into(), ty: GgmlType::BF16, dims: vec![16, 32, 2], offset: 128, nbytes: 2048 },
            TensorInfo { name: "blk.0.ffn_up_exps.weight".into(), ty: GgmlType::BF16, dims: vec![16, 32, 2], offset: 2176, nbytes: 2048 },
            TensorInfo { name: "blk.0.ffn_down_exps.weight".into(), ty: GgmlType::BF16, dims: vec![32, 16, 2], offset: 4224, nbytes: 2048 },
            TensorInfo { name: "blk.0.ffn_gate_inp_shexp.weight".into(), ty: GgmlType::F32, dims: vec![16], offset: 6272, nbytes: 64 },
        ],
    };
    let split_plan = ok(plan_gguf_to_hf_tensors(&mix_header, MoeExportLayout::SplitPerExpert));
    let names: Vec<&str> = split_plan.iter().map(|p| p.hf_name.as_str()).collect();
    assert!(names.contains(&"model.layers.0.block_sparse_moe.gate.weight"));
    assert!(names.contains(&"model.layers.0.block_sparse_moe.experts.0.w1.weight"));
    assert!(names.contains(&"model.layers.0.block_sparse_moe.experts.1.w3.weight"));
    assert!(names.contains(&"model.layers.0.block_sparse_moe.experts.1.w2.weight"));
    let sh_gate = split_plan.iter().find(|p| p.gguf_name == "blk.0.ffn_gate_inp_shexp.weight").unwrap_or_else(|| panic!("missing shexp"));
    assert_eq!(sh_gate.hf_shape, vec![1, 16]);
    assert_eq!(sh_gate.transform, HfTensorTransform::Reshape1DtoRow);
}

fn minimal_header(arch_tag: &str, extra_md: Vec<(&str, Value)>, extra_tensors: Vec<TensorInfo>) -> Header {
    let k = |s: &str| format!("{arch_tag}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch_tag.into())),
        (k("embedding_length"), Value::U32(16)),
        (k("block_count"), Value::U32(1)),
        (k("feed_forward_length"), Value::U32(32)),
        (k("attention.head_count"), Value::U32(4)),
        (k("attention.head_count_kv"), Value::U32(2)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("vocab_size"), Value::U32(64)),
        (k("context_length"), Value::U32(4096)),
    ];
    for (key, val) in extra_md {
        md.push((key.to_string(), val));
    }
    Header { version: 3, alignment: 32, data_start: 0, metadata: md, tensors: extra_tensors }
}

pub(super) fn run_refuses_arch() {
    for bad in ["qwen35", "qwen4exp", "phi3", "gpt-oss", "nemotron_h", "nemochonk", "deepseek41", "unknown_arch"] {
        let h = minimal_header(bad, vec![], vec![]);
        let err = synthesize_hf_config(&h, &HfSynthOptions::default()).err().unwrap_or_else(|| panic!("expected refusal for {bad}"));
        assert_eq!(
            err,
            Error::Unsupported(format!("gguf hf-synth: unsupported architecture {bad:?} for HF/MLX metadata synthesis"))
        );
    }
    // GLM-5 DSA indexer upgrades `glm_moe_dsa` -> refused `glm5next`.
    let h_glm5 = minimal_header("glm_moe_dsa", vec![("glm_moe_dsa.attention.index_head_count", Value::U32(4))], vec![]);
    let err = synthesize_hf_config(&h_glm5, &HfSynthOptions::default()).err().unwrap_or_else(|| panic!("expected refusal"));
    assert_eq!(
        err,
        Error::Unsupported(format!("gguf hf-synth: unsupported architecture {:?} for HF/MLX metadata synthesis", "glm5next"))
    );
}

pub(super) fn run_refuses_rope_shape() {
    // Odd head_dim.
    let err = unpermute_raw_rows_checked("blk.0.attn_q.weight", &[0u8; 24], 4, 2, 3)
        .err()
        .unwrap_or_else(|| panic!("expected refusal"));
    assert_eq!(err, Error::Format("gguf hf-synth: cannot un-permute \"blk.0.attn_q.weight\" (6 rows vs 2x3)".into()));

    // Mismatched rows vs heads*head_dim.
    let err2 = unpermute_raw_rows_checked("blk.0.attn_k.weight", &[0u8; 40], 4, 2, 4)
        .err()
        .unwrap_or_else(|| panic!("expected refusal"));
    assert_eq!(err2, Error::Format("gguf hf-synth: cannot un-permute \"blk.0.attn_k.weight\" (10 rows vs 2x4)".into()));
}

pub(super) fn run_refuses_bad_scale() {
    let err_len = validate_nvfp4_scales("blk.0.attn_q.scale", GgmlType::F32, &[1.0, 2.0, 3.0], 4, 16)
        .err()
        .unwrap_or_else(|| panic!("expected refusal"));
    assert_eq!(
        err_len,
        Error::Format("gguf hf-synth: invalid NVFP4 scale \"blk.0.attn_q.scale\" (len=3, expected 1, 4, or 16)".into())
    );

    let err_ty = validate_nvfp4_scales("blk.0.attn_q.scale", GgmlType::F16, &[1.0], 4, 16)
        .err()
        .unwrap_or_else(|| panic!("expected refusal"));
    assert_eq!(
        err_ty,
        Error::Format("gguf hf-synth: invalid NVFP4 scale \"blk.0.attn_q.scale\" (len=1, expected 1, 4, or 16)".into())
    );

    for bad_v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0_f32, -0.0_f32, -1.5_f32] {
        let err = validate_nvfp4_scales("blk.0.attn_q.scale", GgmlType::F32, &[bad_v], 4, 16)
            .err()
            .unwrap_or_else(|| panic!("expected refusal for {bad_v}"));
        let Error::Format(msg) = err else { panic!("expected Format") };
        assert!(
            msg.starts_with("gguf hf-synth: invalid NVFP4 scale \"blk.0.attn_q.scale\" (len=1, expected 1, 4, or 16)"),
            "unexpected message: {msg}"
        );
    }
}

pub(super) fn run_refuses_rope_freqs() {
    for tensor_name in ["rope_freqs.weight", "rope_factors_long.weight", "blk.0.rope_freqs.weight"] {
        let h = minimal_header(
            "llama",
            vec![],
            vec![TensorInfo { name: tensor_name.into(), ty: GgmlType::F32, dims: vec![2], offset: 0, nbytes: 8 }],
        );
        let err = synthesize_hf_config(&h, &HfSynthOptions::default()).err().unwrap_or_else(|| panic!("expected refusal"));
        assert_eq!(err, Error::Unsupported("gguf hf-synth: unsupported non-parametric rope_freqs.weight table".into()));
    }
}

#[test]
fn attention_temperature_scaling_guard_and_zero_override() {
    // 1. Explicit nonzero on mistral3 -> refused before any file write.
    let d1 = TmpPath::dir("rmx_synth_ts", "explicit");
    let h1 = minimal_header(
        "mistral3",
        vec![
            ("mistral3.attention.temperature_scale", Value::F32(0.1)),
            ("mistral3.attention.temperature_length", Value::U32(4096)),
        ],
        vec![],
    );
    let err1 = write_hf_metadata_dir(&d1, &h1, &HfSynthOptions::default())
        .err()
        .unwrap_or_else(|| panic!("expected refusal"));
    assert!(matches!(err1, Error::Unsupported(ref m) if m.contains("attention temperature scaling")));
    assert!(!d1.join("config.json").exists(), "refusal must happen before any write");

    // 2. Implicit Mistral4 YaRN (absent temperature_scale) -> refused before any file write.
    let d2 = TmpPath::dir("rmx_synth_ts", "implicit_m4");
    let m4_base = vec![
        ("mistral4.attention.kv_lora_rank", Value::U32(8)),
        ("mistral4.rope.dimension_count", Value::U32(2)),
        ("mistral4.attention.key_length_mla", Value::U32(4)),
        ("mistral4.expert_count", Value::U32(2)),
        ("mistral4.expert_used_count", Value::U32(1)),
        ("mistral4.expert_feed_forward_length", Value::U32(16)),
        ("mistral4.rope.scaling.type", Value::String("yarn".into())),
        ("mistral4.rope.scaling.factor", Value::F32(4.0)),
    ];
    let h2 = minimal_header("mistral4", m4_base.clone(), vec![]);
    let err2 = write_hf_metadata_dir(&d2, &h2, &HfSynthOptions::default())
        .err()
        .unwrap_or_else(|| panic!("expected refusal"));
    assert!(matches!(err2, Error::Unsupported(ref m) if m.contains("attention temperature scaling") && m.contains("8192")));
    assert!(!d2.join("config.json").exists());

    // 3. Explicit zero override on Mistral4 YaRN -> ACCEPTED!
    let mut m4_zero = m4_base;
    m4_zero.push(("mistral4.attention.temperature_scale", Value::F32(0.0)));
    let h3 = minimal_header("mistral4", m4_zero, vec![]);
    let d3 = TmpPath::dir("rmx_synth_ts", "zero_override");
    let meta = ok(write_hf_metadata_dir(&d3, &h3, &HfSynthOptions::default()));
    let j = ok(json::parse(&meta.config_json));
    assert_eq!(
        j.get("rope_scaling").and_then(|r| r.get("original_max_position_embeddings")).and_then(json::Json::as_u64),
        Some(8192)
    );
    assert!(d3.join("config.json").exists());
}

#[test]
fn sidecar_exclusivity_refuses_stale_hf_quant_config_on_overwrite() {
    let dir = TmpPath::dir("rmx_synth_sidecar", "modelopt_to_others");
    let h = minimal_header("llama", vec![], vec![]);
    let opt_mo = HfSynthOptions {
        quant: TargetQuantMeta::ModelOptNvfp4 { exclude_modules: vec!["lm_head".into()] },
        torch_dtype: Some(TargetDtype::Bf16),
        overwrite: false,
    };
    ok(write_hf_metadata_dir(&dir, &h, &opt_mo));
    let orig_cfg = ok(std::fs::read(dir.join("config.json")));
    let orig_gen = ok(std::fs::read(dir.join("generation_config.json")));
    let orig_qc = ok(std::fs::read(dir.join("hf_quant_config.json")));

    for next_q in [
        TargetQuantMeta::Dense,
        TargetQuantMeta::MlxAffine { group_size: 64, bits: 4, unquantized_modules: vec![] },
        TargetQuantMeta::CudaHf {
            quant_method: CudaQuantMethod::CompressedTensors,
            group_size: 128,
            bits: 4,
            symmetric: true,
            ignore: vec!["lm_head".into()],
        },
    ] {
        let err = write_hf_metadata_dir(
            &dir,
            &h,
            &HfSynthOptions { quant: next_q, torch_dtype: None, overwrite: true },
        )
        .err()
        .unwrap_or_else(|| panic!("expected sidecar refusal"));
        assert!(matches!(err, Error::InvalidArgument(ref m) if m.contains("incompatible existing sidecar")));
        // All existing files remain byte-for-byte intact.
        assert_eq!(ok(std::fs::read(dir.join("config.json"))), orig_cfg);
        assert_eq!(ok(std::fs::read(dir.join("generation_config.json"))), orig_gen);
        assert_eq!(ok(std::fs::read(dir.join("hf_quant_config.json"))), orig_qc);
    }
}

#[test]
fn target_quant_exclusivity_generation_config_yarn_and_swa() {
    // Active SWA on dense llama -> MistralForCausalLM + model_type "mistral" + sliding_window,
    // plus YaRN rope_scaling and general.sampling.* in generation_config.json.
    let h = minimal_header(
        "llama",
        vec![
            ("llama.attention.sliding_window", Value::U32(512)),
            ("llama.rope.scaling.type", Value::String("yarn".into())),
            ("llama.rope.scaling.factor", Value::F32(2.0)),
            ("llama.rope.scaling.original_context_length", Value::U32(2048)),
            ("tokenizer.ggml.bos_token_id", Value::U32(1)),
            ("tokenizer.ggml.eos_token_id", Value::U32(2)),
            ("tokenizer.ggml.eot_token_id", Value::U32(3)),
            ("general.sampling.temp", Value::F32(0.7)),
            ("general.sampling.top_k", Value::I32(40)),
            ("general.sampling.penalty_repeat", Value::F32(1.1)),
        ],
        vec![],
    );
    let m_mlx = ok(synthesize_hf_metadata(
        &h,
        &HfSynthOptions {
            quant: TargetQuantMeta::MlxAffine { group_size: 64, bits: 4, unquantized_modules: vec![] },
            torch_dtype: Some(TargetDtype::F16),
            overwrite: false,
        },
    ));
    let j_mlx = ok(json::parse(&m_mlx.config_json));
    assert_eq!(j_mlx.get("model_type").and_then(json::Json::as_str), Some("mistral"));
    assert_eq!(j_mlx.get("sliding_window").and_then(json::Json::as_u64), Some(512));
    assert!(j_mlx.get("quantization").is_some());
    assert!(j_mlx.get("quantization_config").is_none());
    assert!(m_mlx.hf_quant_config_json.is_none());
    assert_eq!(j_mlx.get("quantization").and_then(|q| q.get("lm_head")).and_then(json::Json::as_bool), Some(false));
    let parsed_cfg = ok(Config::from_json(&j_mlx));
    assert_eq!(parsed_cfg.sliding_window, Some(512));
    assert!(matches!(parsed_cfg.rope_scaling, crate::rope::Scaling::Yarn { factor, .. } if (factor - 2.0).abs() < 1e-6));

    let j_gen = ok(json::parse(&m_mlx.generation_config_json));
    assert_eq!(j_gen.get("eos_token_id").and_then(json::Json::as_array).map(|a| a.len()), Some(2));
    assert_eq!(j_gen.get("top_k").and_then(json::Json::as_u64), Some(40));
    assert!(j_gen.get("temperature").is_some());
    assert!(j_gen.get("repetition_penalty").is_some());

    // CudaHf exclusivity: quantization_config only, no quantization, no hf_quant_config.
    let m_cuda = ok(synthesize_hf_metadata(
        &h,
        &HfSynthOptions {
            quant: TargetQuantMeta::CudaHf {
                quant_method: CudaQuantMethod::Awq,
                group_size: 128,
                bits: 4,
                symmetric: false,
                ignore: vec!["lm_head".into()],
            },
            torch_dtype: None,
            overwrite: false,
        },
    ));
    let j_cuda = ok(json::parse(&m_cuda.config_json));
    assert!(j_cuda.get("quantization").is_none());
    assert_eq!(
        j_cuda.get("quantization_config").and_then(|q| q.get("quant_method")).and_then(json::Json::as_str),
        Some("awq")
    );
    assert!(m_cuda.hf_quant_config_json.is_none());
}
