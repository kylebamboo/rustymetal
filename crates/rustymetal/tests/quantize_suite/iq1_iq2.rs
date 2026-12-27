//! Integration tests for `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ2_M`, `IQ1_S`, and `IQ1_M` GGUF export
//! (`docs/FP_CONTRACT_GGUF_QUANT_IQ2.md`, `docs/FP_CONTRACT_GGUF_QUANT_IQ1.md`): upfront `--imatrix`
//! gate, per-tensor missing-weight refusal, tensor-mixing rules (dense GQA/MHA + 8-expert MoE),
//! non-256 fallbacks, `GPU == CPU` 0-ULP forward round-trips, and whole-file byte-identical parity
//! against `llama-quantize`.

#![allow(clippy::unwrap_used)]

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_quantize::{
    PlanOverrides, QuantImatrix, QuantType, QuantizeOptions, plan_overridden, plan_with, quantize,
    quantize_gguf,
};
use rustymetal::gguf_write::{GgufWriter, PleExportMode, TensorSpec};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::{Device, Error};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = ((self.0 >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
    fn vec(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(lo, hi)).collect()
    }
}

fn tmp(name: &str) -> TmpPath {
    TmpPath::new("rustymetal-iq2", name)
}

#[allow(clippy::too_many_arguments)]
fn write_synthetic_qwen3(path: &Path, n_layer: u32, n_head: u32, n_head_kv: u32, d: usize, ff: usize, tied: bool) {
    let vocab = 64usize;
    let head_dim = d / (n_head as usize);
    let d_kv = (n_head_kv as usize) * head_dim;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        ("general.name".into(), Value::String("synth-qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(n_layer)),
        ("qwen3.context_length".into(), Value::U32(256)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(ff as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(n_head)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(n_head_kv)),
        ("qwen3.attention.key_length".into(), Value::U32(head_dim as u32)),
        ("qwen3.attention.value_length".into(), Value::U32(head_dim as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ];
    let mut specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, vocab] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] },
    ];
    if !tied {
        specs.push(TensorSpec { name: "output.weight".into(), ty: GgmlType::F32, dims: vec![d, vocab] });
    }
    for l in 0..n_layer {
        specs.push(TensorSpec { name: format!("blk.{l}.attn_norm.weight"), ty: GgmlType::F32, dims: vec![d] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_q.weight"), ty: GgmlType::F32, dims: vec![d, d] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_k.weight"), ty: GgmlType::F32, dims: vec![d, d_kv] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_v.weight"), ty: GgmlType::F32, dims: vec![d, d_kv] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_q_norm.weight"), ty: GgmlType::F32, dims: vec![head_dim] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_k_norm.weight"), ty: GgmlType::F32, dims: vec![head_dim] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_output.weight"), ty: GgmlType::F32, dims: vec![d, d] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_norm.weight"), ty: GgmlType::F32, dims: vec![d] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_gate.weight"), ty: GgmlType::F32, dims: vec![d, ff] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_up.weight"), ty: GgmlType::F32, dims: vec![d, ff] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_down.weight"), ty: GgmlType::F32, dims: vec![ff, d] });
    }
    let mut rng = Rng::new(43);
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for s in &specs {
        let n: usize = s.dims.iter().product();
        let vals = if s.dims.len() == 1 { rng.vec(n, 0.8, 1.2) } else { rng.vec(n, -0.35, 0.35) };
        let bytes: Vec<u8> = vals.into_iter().flat_map(f32::to_le_bytes).collect();
        w.write_tensor(&bytes).unwrap();
    }
    w.finish().unwrap();
}

fn synthetic_imatrix_for(g: &Gguf, path: &Path, include_embd: bool) -> QuantImatrix {
    let mut entries = BTreeMap::new();
    let mut rng = Rng::new(79);
    for t in g.tensors() {
        if (include_embd || t.name != "token_embd.weight") && t.dims.len() >= 2 && !t.name.contains("_norm") {
            let k = t.dims[0] * t.dims.get(2).copied().unwrap_or(1);
            let in_sum2: Vec<f32> = rng.vec(k, 0.05, 4.0).into_iter().map(|v| v * 10.0).collect();
            let n_mat = t.dims.get(2).copied().unwrap_or(1);
            entries.insert(t.name.clone(), ImatrixEntry { in_sum2, counts: vec![10; n_mat], in_sum: None });
        }
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, chunk_count: 10, chunk_size: 32, datasets: vec!["calib.txt".into()] };
    std::fs::write(path, im.to_gguf_bytes().unwrap()).unwrap();
    QuantImatrix::open(path).unwrap()
}

fn write_moe8(path: &Path) {
    let vocab = 64usize;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3moe".into())),
        ("qwen3moe.block_count".into(), Value::U32(2)),
        ("qwen3moe.context_length".into(), Value::U32(256)),
        ("qwen3moe.embedding_length".into(), Value::U32(256)),
        ("qwen3moe.feed_forward_length".into(), Value::U32(256)),
        ("qwen3moe.attention.head_count".into(), Value::U32(4)),
        ("qwen3moe.attention.head_count_kv".into(), Value::U32(4)),
        ("qwen3moe.expert_count".into(), Value::U32(8)),
        ("qwen3moe.expert_used_count".into(), Value::U32(2)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
    ];
    let specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![256, vocab] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.ffn_down_exps.weight".into(), ty: GgmlType::F32, dims: vec![256, 16, 8] },
    ];
    let mut rng = Rng::new(97);
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for s in &specs {
        let n: usize = s.dims.iter().product();
        w.write_tensor(&rng.vec(n, -0.3, 0.3).into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
    }
    w.finish().unwrap();
}

fn write_moe8_shared_16(path: &Path) {
    let vocab = 64usize;
    let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".into(), Value::String("qwen2moe".into())),
        ("general.name".into(), Value::String("synth-qwen2moe8".into())),
        ("qwen2moe.block_count".into(), Value::U32(16)),
        ("qwen2moe.context_length".into(), Value::U32(256)),
        ("qwen2moe.embedding_length".into(), Value::U32(256)),
        ("qwen2moe.feed_forward_length".into(), Value::U32(256)),
        ("qwen2moe.attention.head_count".into(), Value::U32(4)),
        ("qwen2moe.attention.head_count_kv".into(), Value::U32(4)),
        ("qwen2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen2moe.expert_count".into(), Value::U32(8)),
        ("qwen2moe.expert_used_count".into(), Value::U32(2)),
        ("qwen2moe.expert_feed_forward_length".into(), Value::U32(256)),
        ("qwen2moe.expert_shared_feed_forward_length".into(), Value::U32(256)),
        ("general.file_type".into(), Value::U32(0)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ];
    let mut specs = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![256, vocab] },
        TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![256] },
        TensorSpec { name: "output.weight".into(), ty: GgmlType::F32, dims: vec![256, vocab] },
    ];
    for l in 0..16 {
        specs.push(TensorSpec { name: format!("blk.{l}.attn_q.weight"), ty: GgmlType::F32, dims: vec![256, 16] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_k.weight"), ty: GgmlType::F32, dims: vec![256, 16] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_v.weight"), ty: GgmlType::F32, dims: vec![256, 16] });
        specs.push(TensorSpec { name: format!("blk.{l}.attn_output.weight"), ty: GgmlType::F32, dims: vec![256, 16] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_down_exps.weight"), ty: GgmlType::F32, dims: vec![256, 8, 8] });
        specs.push(TensorSpec { name: format!("blk.{l}.ffn_down_shexp.weight"), ty: GgmlType::F32, dims: vec![256, 16] });
    }
    let mut rng = Rng::new(131);
    let mut f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(&mut f, &md, specs.clone()).unwrap();
    for s in &specs {
        let n: usize = s.dims.iter().product();
        let vals = if s.dims.len() == 1 { rng.vec(n, 0.8, 1.2) } else { rng.vec(n, -0.3, 0.3) };
        w.write_tensor(&vals.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn iq2_moe8_shared_expert_raw_ffn_down_counter() {
    let src = tmp("iq2-moe8-shared-16.gguf");
    write_moe8_shared_16(&src);
    let g = Gguf::open(&src, Device::Cpu).unwrap();
    let idx = |name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();
    for (qt, base, embd, ffn_hi) in [
        (QuantType::IQ2XXS, GgmlType::IQ2_XXS, GgmlType::Q2_K, GgmlType::Q2_K),
        (QuantType::IQ2XS, GgmlType::IQ2_XS, GgmlType::Q2_K, GgmlType::Q2_K),
        (QuantType::IQ2S, GgmlType::IQ2_XS, GgmlType::IQ3_S, GgmlType::IQ3_S),
        (QuantType::IQ2M, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
    ] {
        let p = plan_overridden(&g, qt, true, &PlanOverrides::default()).unwrap();
        assert_eq!(p[idx("output.weight")], GgmlType::Q5_K, "{qt:?} output");
        assert_eq!(p[idx("token_embd.weight")], embd, "{qt:?} embd");
        // n_expert == 8: AttnK/AttnV -> Q4_K, AttnOut -> Q5_K, AttnQ -> base.
        assert_eq!(p[idx("blk.0.attn_q.weight")], base, "{qt:?} attn_q");
        assert_eq!(p[idx("blk.0.attn_k.weight")], GgmlType::Q4_K, "{qt:?} attn_k");
        assert_eq!(p[idx("blk.0.attn_v.weight")], GgmlType::Q4_K, "{qt:?} attn_v");
        assert_eq!(p[idx("blk.0.attn_output.weight")], GgmlType::Q5_K, "{qt:?} attn_output");
        // Raw counter i_ffn_down < n_layer / 8 (= 2): only layer 0 (i_ffn_down = 0, 1) promotes;
        // layer 1 (i_ffn_down = 2, 3) and later stay at base (not promoted via layer_of).
        assert_eq!(p[idx("blk.0.ffn_down_exps.weight")], ffn_hi, "{qt:?} blk.0 exps");
        assert_eq!(p[idx("blk.0.ffn_down_shexp.weight")], ffn_hi, "{qt:?} blk.0 shexp");
        for l in 1..16 {
            assert_eq!(p[idx(&format!("blk.{l}.ffn_down_exps.weight"))], base, "{qt:?} blk.{l} exps");
            assert_eq!(p[idx(&format!("blk.{l}.ffn_down_shexp.weight"))], base, "{qt:?} blk.{l} shexp");
        }
    }
}

#[test]
fn iq2_plan_gates_fallbacks_overrides_and_moe8() {
    for (s, qt, ftype) in [
        ("iq2_xxs", QuantType::IQ2XXS, 19u32),
        ("iq2_xxs_pure", QuantType::IQ2XXSPure, 19),
        ("iq2_xs", QuantType::IQ2XS, 20),
        ("iq2_xs_pure", QuantType::IQ2XSPure, 20),
        ("iq2_s", QuantType::IQ2S, 28),
        ("iq2_s_pure", QuantType::IQ2SPure, 28),
        ("iq2_m", QuantType::IQ2M, 29),
        ("iq2_m_pure", QuantType::IQ2MPure, 29),
    ] {
        assert_eq!(QuantType::parse(s), Some(qt));
        assert_eq!(qt.file_type(), ftype);
    }

    let idx = |g: &Gguf, name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();
    let src_gqa = tmp("iq2-qwen3-gqa4.gguf");
    write_synthetic_qwen3(&src_gqa, 16, 8, 2, 256, 512, false); // n_gqa = 4, untied
    let g = Gguf::open(&src_gqa, Device::Cpu).unwrap();

    // Upfront --imatrix gate across all 8 IQ2 QuantTypes (including --ple-only).
    for (qt, label) in [
        (QuantType::IQ2XXS, "IQ2_XXS"),
        (QuantType::IQ2XXSPure, "IQ2_XXS"),
        (QuantType::IQ2XS, "IQ2_XS"),
        (QuantType::IQ2XSPure, "IQ2_XS"),
        (QuantType::IQ2S, "IQ2_S"),
        (QuantType::IQ2SPure, "IQ2_S"),
        (QuantType::IQ2M, "IQ2_M"),
        (QuantType::IQ2MPure, "IQ2_M"),
    ] {
        let want = format!("{label} requires an importance matrix (--imatrix), matching the reference quantiser");
        let msg = format!("{}", plan_with(&g, qt, false).unwrap_err());
        assert!(msg.contains(&want), "{qt:?}: {msg}");
        let ple_out = tmp(&format!("iq2-ple-only-{qt:?}.gguf"));
        let err = quantize(&g, &ple_out, qt, &QuantizeOptions { imatrix: None, ple_export: PleExportMode::PleOnly, ..Default::default() }).unwrap_err();
        assert!(matches!(&err, Error::InvalidArgument(s) if s == &want), "{qt:?} --ple-only: {err:?}");
    }

    // Mixing rules (untied, n_gqa = 4):
    for (qt, base, embd, out_attn, ffn0) in [
        (QuantType::IQ2XXS, GgmlType::IQ2_XXS, GgmlType::Q2_K, GgmlType::IQ2_XXS, GgmlType::Q2_K),
        (QuantType::IQ2XS, GgmlType::IQ2_XS, GgmlType::Q2_K, GgmlType::IQ2_XS, GgmlType::Q2_K),
        (QuantType::IQ2S, GgmlType::IQ2_XS, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
        (QuantType::IQ2M, GgmlType::IQ2_S, GgmlType::IQ3_S, GgmlType::IQ3_S, GgmlType::IQ3_S),
    ] {
        let p = plan_with(&g, qt, true).unwrap();
        assert_eq!(p[idx(&g, "output.weight")], GgmlType::Q5_K, "{qt:?} output");
        assert_eq!(p[idx(&g, "token_embd.weight")], embd, "{qt:?} embd");
        assert_eq!(p[idx(&g, "blk.0.attn_q.weight")], base, "{qt:?} attn_q");
        assert_eq!(p[idx(&g, "blk.0.attn_k.weight")], base, "{qt:?} attn_k");
        assert_eq!(p[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K, "{qt:?} attn_v gqa4");
        assert_eq!(p[idx(&g, "blk.0.attn_output.weight")], out_attn, "{qt:?} attn_output");
        assert_eq!(p[idx(&g, "blk.1.ffn_down.weight")], ffn0, "{qt:?} ffn_down[1]");
        assert_eq!(p[idx(&g, "blk.2.ffn_down.weight")], base, "{qt:?} ffn_down[2]");
    }
    // Pure defaults: IQ2SPure uses IQ2_XS, IQ2MPure uses IQ2_S.
    assert_eq!(plan_with(&g, QuantType::IQ2SPure, true).unwrap()[idx(&g, "blk.0.attn_q.weight")], GgmlType::IQ2_XS);
    assert_eq!(plan_with(&g, QuantType::IQ2MPure, true).unwrap()[idx(&g, "blk.0.attn_q.weight")], GgmlType::IQ2_S);

    // Non-GQA (n_gqa = 1): AttnV -> Q2_K (XXS/XS) or IQ3_S (S/M).
    let src_mha = tmp("iq2-qwen3-mha.gguf");
    write_synthetic_qwen3(&src_mha, 8, 8, 8, 256, 256, false);
    let gm = Gguf::open(&src_mha, Device::Cpu).unwrap();
    assert_eq!(plan_with(&gm, QuantType::IQ2XXS, true).unwrap()[idx(&gm, "blk.0.attn_v.weight")], GgmlType::Q2_K);
    assert_eq!(plan_with(&gm, QuantType::IQ2XS, true).unwrap()[idx(&gm, "blk.0.attn_v.weight")], GgmlType::Q2_K);
    assert_eq!(plan_with(&gm, QuantType::IQ2S, true).unwrap()[idx(&gm, "blk.0.attn_v.weight")], GgmlType::IQ3_S);
    assert_eq!(plan_with(&gm, QuantType::IQ2M, true).unwrap()[idx(&gm, "blk.0.attn_v.weight")], GgmlType::IQ3_S);

    // Non-256 fallback (K = 288 -> IQ4_NL; tied token_embd -> Q5_K) and K % 32 != 0 -> F16.
    let src288 = tmp("iq2-qwen3-288.gguf");
    write_synthetic_qwen3(&src288, 16, 8, 2, 256, 288, true);
    let g288 = Gguf::open(&src288, Device::Cpu).unwrap();
    for (qt, embd_ty) in [
        (QuantType::IQ2XXS, GgmlType::Q5_K),
        (QuantType::IQ2XXSPure, GgmlType::IQ2_XXS),
        (QuantType::IQ2XS, GgmlType::Q5_K),
        (QuantType::IQ2XSPure, GgmlType::IQ2_XS),
        (QuantType::IQ2S, GgmlType::Q5_K),
        (QuantType::IQ2SPure, GgmlType::IQ2_XS),
        (QuantType::IQ2M, GgmlType::Q5_K),
        (QuantType::IQ2MPure, GgmlType::IQ2_S),
    ] {
        let p = plan_with(&g288, qt, true).unwrap();
        assert_eq!(p[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::IQ4_NL, "{qt:?}");
        assert_eq!(p[idx(&g288, "token_embd.weight")], embd_ty, "{qt:?}");
    }

    let src40 = tmp("iq2-k40.gguf");
    let md40 = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(1)),
        ("qwen3.context_length".into(), Value::U32(256)),
        ("qwen3.embedding_length".into(), Value::U32(40)),
        ("qwen3.attention.head_count".into(), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let spec40 = vec![
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![40, 2] },
        TensorSpec { name: "output.weight".into(), ty: GgmlType::F32, dims: vec![288, 2] },
    ];
    {
        let mut f = std::fs::File::create(&src40).unwrap();
        let mut w = GgufWriter::new(&mut f, &md40, spec40).unwrap();
        w.write_tensor(&vec![0u8; 40 * 2 * 4]).unwrap();
        w.write_tensor(&vec![0u8; 288 * 2 * 4]).unwrap();
        w.finish().unwrap();
    }
    let g40 = Gguf::open(&src40, Device::Cpu).unwrap();
    let im40 = synthetic_imatrix_for(&g40, &tmp("iq2-k40.imatrix.gguf"), true);
    for qt in [QuantType::IQ2XXSPure, QuantType::IQ2XSPure, QuantType::IQ2SPure, QuantType::IQ2MPure] {
        assert_eq!(plan_with(&g40, qt, true).unwrap()[0], GgmlType::F16, "{qt:?}");
    }
    for (ty, label) in [(GgmlType::IQ2_XXS, "IQ2_XXS"), (GgmlType::IQ2_XS, "IQ2_XS"), (GgmlType::IQ2_S, "IQ2_S")] {
        let out_err = tmp(&format!("iq2-ov-err-{label}.gguf"));
        let opts = QuantizeOptions {
            imatrix: Some(im40.clone()),
            overrides: PlanOverrides { output_tensor_type: Some(ty), ..Default::default() },
            ..Default::default()
        };
        let msg = format!("{}", quantize_gguf(&src40, &out_err, QuantType::IQ2MPure, &opts).unwrap_err());
        assert!(msg.contains(&format!("GGUF tensor \"output.weight\": row length 288 is not a multiple of the {label} block size 256")), "{msg}");
    }

    // n_expert == 8: IQ2_* maps AttnK/AttnV -> Q4_K (NOT Q8_0), AttnOut -> Q5_K;
    // IQ3XXS maps AttnQ -> IQ2_S, AttnK/AttnV -> Q8_0, AttnOut -> Q5_K.
    let src_moe = tmp("iq2-moe8.gguf");
    write_moe8(&src_moe);
    let g_moe = Gguf::open(&src_moe, Device::Cpu).unwrap();
    let im_moe = synthetic_imatrix_for(&g_moe, &tmp("iq2-moe8.imatrix.gguf"), false);
    assert_eq!(
        plan_overridden(&g_moe, QuantType::IQ3XXS, true, &PlanOverrides::default()).unwrap(),
        vec![GgmlType::Q5_K, GgmlType::IQ2_S, GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::Q5_K, GgmlType::IQ3_XXS]
    );
    for (qt, base) in [
        (QuantType::IQ2XXS, GgmlType::IQ2_XXS),
        (QuantType::IQ2XS, GgmlType::IQ2_XS),
        (QuantType::IQ2S, GgmlType::IQ2_XS),
        (QuantType::IQ2M, GgmlType::IQ2_S),
    ] {
        let p = plan_overridden(&g_moe, qt, true, &PlanOverrides::default()).unwrap();
        assert_eq!(p, vec![GgmlType::Q5_K, base, GgmlType::Q4_K, GgmlType::Q4_K, GgmlType::Q5_K, base], "{qt:?}");
        let (o1, o3) = (tmp(&format!("moe-{qt:?}-t1.gguf")), tmp(&format!("moe-{qt:?}-t3.gguf")));
        quantize_gguf(&src_moe, &o1, qt, &QuantizeOptions { threads: 1, imatrix: Some(im_moe.clone()), ..Default::default() }).unwrap();
        quantize_gguf(&src_moe, &o3, qt, &QuantizeOptions { threads: 3, imatrix: Some(im_moe.clone()), ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o3).unwrap(), "{qt:?} MoE thread invariance");
    }
}

#[test]
fn iq2_end_to_end_gpu_cpu_roundtrip_and_missing_tensor_weights() {
    let tiny = tmp("iq2-qwen3-tiny.gguf");
    write_synthetic_qwen3(&tiny, 2, 8, 2, 256, 512, true);
    let gt = Gguf::open(&tiny, Device::Cpu).unwrap();
    let im_no_embd = synthetic_imatrix_for(&gt, &tmp("iq2-tiny-no-embd.imatrix.gguf"), false);
    let im_full = synthetic_imatrix_for(&gt, &tmp("iq2-tiny-full.imatrix.gguf"), true);

    // Pure IQ2_XXS / IQ2_XS / IQ2_S fail closed when token_embd.weight lacks per-tensor weights.
    for (qt, name) in [
        (QuantType::IQ2XXSPure, "iq2_xxs"),
        (QuantType::IQ2XSPure, "iq2_xs"),
        (QuantType::IQ2SPure, "iq2_xs"),
    ] {
        let out_err = tmp(&format!("tiny-missing-{qt:?}.gguf"));
        let msg = format!(
            "{}",
            quantize_gguf(&tiny, &out_err, qt, &QuantizeOptions { threads: 2, imatrix: Some(im_no_embd.clone()), ..Default::default() }).unwrap_err()
        );
        assert!(msg.contains(&format!("{name}: importance weights are required")), "{qt:?}: {msg}");
    }

    // All 8 IQ2 QuantTypes: thread invariance (1 vs 3) + 0-ULP GPU == CPU forward!
    for (tag, qt, im) in [
        ("iq2_xxs", QuantType::IQ2XXS, &im_no_embd),
        ("iq2_xs", QuantType::IQ2XS, &im_no_embd),
        ("iq2_s", QuantType::IQ2S, &im_no_embd),
        ("iq2_m", QuantType::IQ2M, &im_no_embd),
        ("iq2_xxs_pure", QuantType::IQ2XXSPure, &im_full),
        ("iq2_xs_pure", QuantType::IQ2XSPure, &im_full),
        ("iq2_s_pure", QuantType::IQ2SPure, &im_full),
        ("iq2_m_pure", QuantType::IQ2MPure, &im_no_embd),
    ] {
        let (out1, out3) = (tmp(&format!("tiny-{tag}-1.gguf")), tmp(&format!("tiny-{tag}-3.gguf")));
        let rep = quantize_gguf(&tiny, &out1, qt, &QuantizeOptions { threads: 1, imatrix: Some(im.clone()), ..Default::default() }).unwrap();
        quantize_gguf(&tiny, &out3, qt, &QuantizeOptions { threads: 3, imatrix: Some(im.clone()), ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&out1).unwrap(), std::fs::read(&out3).unwrap(), "{tag}: thread mismatch");
        assert!(rep.iter().any(|r| r.name == "blk.0.attn_q.weight" && r.imatrix), "{tag}: imatrix unused");
        let mg = Gguf::open(&out1, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&out1, Device::Cpu).unwrap().load_model().unwrap();
        let (mut cg, mut cc) = (mg.new_cache(), mc.new_cache());
        let lg = mg.forward(&[3, 7, 11], &mut cg, false).unwrap();
        let lc = mc.forward(&[3, 7, 11], &mut cc, false).unwrap();
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "GPU != CPU on {tag}");
    }
}

#[test]
#[ignore = "needs RUSTYMETAL_REF_QUANTIZE (the reference quantiser binary)"]
fn iq2_byte_identical_to_llama_quantize() {
    let bin = PathBuf::from(std::env::var("RUSTYMETAL_REF_QUANTIZE").unwrap());
    let src = tmp("iq2-llama-cmp-src.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src, Device::Cpu).unwrap();
    let im_path_no_embd = tmp("iq2-calib-no-embd.imatrix.gguf");
    let im_path_full = tmp("iq2-calib-full.imatrix.gguf");
    let qim_no_embd = synthetic_imatrix_for(&g, &im_path_no_embd, false);
    let qim_full = synthetic_imatrix_for(&g, &im_path_full, true);

    for (ref_ty, pure, qt, use_full) in [
        ("IQ2_XXS", false, QuantType::IQ2XXS, false),
        ("IQ2_XS", false, QuantType::IQ2XS, false),
        ("IQ2_S", false, QuantType::IQ2S, false),
        ("IQ2_M", false, QuantType::IQ2M, false),
        ("IQ2_XXS", true, QuantType::IQ2XXSPure, true),
        ("IQ2_XS", true, QuantType::IQ2XSPure, true),
        ("IQ2_S", true, QuantType::IQ2SPure, true),
        ("IQ2_M", true, QuantType::IQ2MPure, false),
    ] {
        let tag = if pure { format!("{ref_ty}-pure") } else { ref_ty.to_string() };
        let ours_p = tmp(&format!("ours-{tag}.gguf"));
        let theirs_p = tmp(&format!("theirs-{tag}.gguf"));
        let (qim, im_path) = if use_full { (&qim_full, &im_path_full) } else { (&qim_no_embd, &im_path_no_embd) };
        let opts = QuantizeOptions { threads: 4, imatrix: Some(qim.clone()), ..Default::default() };
        quantize_gguf(&src, &ours_p, qt, &opts).unwrap();
        let mut cmd = Command::new(&bin);
        if pure {
            cmd.arg("--pure");
        }
        cmd.arg("--imatrix").arg(im_path);
        let st = cmd.arg(&src).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
        assert!(st.status.success(), "llama-quantize {tag} failed: {}", String::from_utf8_lossy(&st.stderr));
        assert_eq!(std::fs::read(&ours_p).unwrap(), std::fs::read(&theirs_p).unwrap(), "whole-file mismatch on {tag}");
    }

    // Also verify non-GQA (n_gqa = 1) and 16-layer 8-expert shared-expert MoE whole-file parity.
    let src_mha = tmp("iq2-llama-cmp-mha.gguf");
    write_synthetic_qwen3(&src_mha, 8, 8, 8, 256, 256, false);
    let gm = Gguf::open(&src_mha, Device::Cpu).unwrap();
    let im_mha_p = tmp("iq2-mha.imatrix.gguf");
    let qim_mha = synthetic_imatrix_for(&gm, &im_mha_p, false);
    for (ref_ty, qt) in [("IQ2_XXS", QuantType::IQ2XXS), ("IQ2_S", QuantType::IQ2S), ("IQ2_M", QuantType::IQ2M)] {
        let (ours_p, theirs_p) = (tmp(&format!("ours-mha-{ref_ty}.gguf")), tmp(&format!("theirs-mha-{ref_ty}.gguf")));
        quantize_gguf(&src_mha, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: Some(qim_mha.clone()), ..Default::default() }).unwrap();
        let st = Command::new(&bin).arg("--imatrix").arg(&im_mha_p).arg(&src_mha).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
        assert!(st.status.success(), "llama-quantize mha {ref_ty} failed: {}", String::from_utf8_lossy(&st.stderr));
        assert_eq!(std::fs::read(&ours_p).unwrap(), std::fs::read(&theirs_p).unwrap(), "mha mismatch on {ref_ty}");
    }

    let src_moe = tmp("iq2-llama-cmp-moe8-shared16.gguf");
    write_moe8_shared_16(&src_moe);
    let g_moe = Gguf::open(&src_moe, Device::Cpu).unwrap();
    let im_moe_p = tmp("iq2-moe8-shared16.imatrix.gguf");
    let qim_moe = synthetic_imatrix_for(&g_moe, &im_moe_p, false);
    for (ref_ty, qt) in [
        ("IQ2_XXS", QuantType::IQ2XXS),
        ("IQ2_XS", QuantType::IQ2XS),
        ("IQ2_S", QuantType::IQ2S),
        ("IQ2_M", QuantType::IQ2M),
    ] {
        let (ours_p, theirs_p) = (tmp(&format!("ours-moe8-{ref_ty}.gguf")), tmp(&format!("theirs-moe8-{ref_ty}.gguf")));
        quantize_gguf(&src_moe, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: Some(qim_moe.clone()), ..Default::default() }).unwrap();
        let st = Command::new(&bin).arg("--imatrix").arg(&im_moe_p).arg(&src_moe).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
        assert!(st.status.success(), "llama-quantize moe8 {ref_ty} failed: {}", String::from_utf8_lossy(&st.stderr));
        assert_eq!(std::fs::read(&ours_p).unwrap(), std::fs::read(&theirs_p).unwrap(), "moe8 shared16 mismatch on {ref_ty}");
    }
}

#[test]
fn iq1_plan_gates_fallbacks_overrides_and_moe8_shared_16() {
    for (s, qt, ftype) in [
        ("iq1_s", QuantType::IQ1S, 24u32),
        ("iq1_s_pure", QuantType::IQ1SPure, 24),
        ("iq1_m", QuantType::IQ1M, 31),
        ("iq1_m_pure", QuantType::IQ1MPure, 31),
    ] {
        assert_eq!(QuantType::parse(s), Some(qt));
        assert_eq!(qt.file_type(), ftype);
    }

    let idx = |g: &Gguf, name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();
    let src_gqa = tmp("iq1-qwen3-gqa4.gguf");
    write_synthetic_qwen3(&src_gqa, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src_gqa, Device::Cpu).unwrap();

    for (qt, label) in [
        (QuantType::IQ1S, "IQ1_S"),
        (QuantType::IQ1SPure, "IQ1_S"),
        (QuantType::IQ1M, "IQ1_M"),
        (QuantType::IQ1MPure, "IQ1_M"),
    ] {
        let want = format!("{label} requires an importance matrix (--imatrix), matching the reference quantiser");
        let msg = format!("{}", plan_with(&g, qt, false).unwrap_err());
        assert!(msg.contains(&want), "{qt:?}: {msg}");
        let ple_out = tmp(&format!("iq1-ple-only-{qt:?}.gguf"));
        let err = quantize(&g, &ple_out, qt, &QuantizeOptions { imatrix: None, ple_export: PleExportMode::PleOnly, ..Default::default() }).unwrap_err();
        assert!(matches!(&err, Error::InvalidArgument(s) if s == &want), "{qt:?} --ple-only: {err:?}");
    }

    for (qt, base) in [(QuantType::IQ1S, GgmlType::IQ1_S), (QuantType::IQ1M, GgmlType::IQ1_M)] {
        let p = plan_with(&g, qt, true).unwrap();
        assert_eq!(p[idx(&g, "output.weight")], GgmlType::Q5_K, "{qt:?} output");
        assert_eq!(p[idx(&g, "token_embd.weight")], GgmlType::Q2_K, "{qt:?} embd");
        assert_eq!(p[idx(&g, "blk.0.attn_q.weight")], base, "{qt:?} attn_q");
        assert_eq!(p[idx(&g, "blk.0.attn_k.weight")], base, "{qt:?} attn_k");
        assert_eq!(p[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K, "{qt:?} attn_v gqa4");
        assert_eq!(p[idx(&g, "blk.0.attn_output.weight")], GgmlType::IQ2_XXS, "{qt:?} attn_output");
        assert_eq!(p[idx(&g, "blk.1.ffn_down.weight")], GgmlType::Q2_K, "{qt:?} ffn_down[1]");
        assert_eq!(p[idx(&g, "blk.2.ffn_down.weight")], base, "{qt:?} ffn_down[2]");
    }
    assert_eq!(plan_with(&g, QuantType::IQ1SPure, true).unwrap()[idx(&g, "blk.0.attn_q.weight")], GgmlType::IQ1_S);
    assert_eq!(plan_with(&g, QuantType::IQ1MPure, true).unwrap()[idx(&g, "blk.0.attn_q.weight")], GgmlType::IQ1_M);

    let src_mha = tmp("iq1-qwen3-mha.gguf");
    write_synthetic_qwen3(&src_mha, 8, 8, 8, 256, 256, false);
    let gm = Gguf::open(&src_mha, Device::Cpu).unwrap();
    for qt in [QuantType::IQ1S, QuantType::IQ1M] {
        let p = plan_with(&gm, qt, true).unwrap();
        assert_eq!(p[idx(&gm, "blk.0.attn_v.weight")], GgmlType::Q2_K, "{qt:?} mha attn_v");
        assert_eq!(p[idx(&gm, "blk.0.attn_output.weight")], GgmlType::IQ2_XXS, "{qt:?} mha attn_output");
    }

    let src288 = tmp("iq1-qwen3-288.gguf");
    write_synthetic_qwen3(&src288, 16, 8, 2, 256, 288, true);
    let g288 = Gguf::open(&src288, Device::Cpu).unwrap();
    for (qt, embd_ty) in [
        (QuantType::IQ1S, GgmlType::Q5_K),
        (QuantType::IQ1SPure, GgmlType::IQ1_S),
        (QuantType::IQ1M, GgmlType::Q5_K),
        (QuantType::IQ1MPure, GgmlType::IQ1_M),
    ] {
        let p = plan_with(&g288, qt, true).unwrap();
        assert_eq!(p[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::IQ4_NL, "{qt:?}");
        assert_eq!(p[idx(&g288, "token_embd.weight")], embd_ty, "{qt:?}");
    }

    let src40 = tmp("iq1-k40.gguf");
    let md40 = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(1)),
        ("qwen3.context_length".into(), Value::U32(256)),
        ("qwen3.embedding_length".into(), Value::U32(40)),
        ("qwen3.attention.head_count".into(), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let spec40 = vec![
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![40, 2] },
        TensorSpec { name: "output.weight".into(), ty: GgmlType::F32, dims: vec![288, 2] },
    ];
    {
        let mut f = std::fs::File::create(&src40).unwrap();
        let mut w = GgufWriter::new(&mut f, &md40, spec40).unwrap();
        w.write_tensor(&vec![0u8; 40 * 2 * 4]).unwrap();
        w.write_tensor(&vec![0u8; 288 * 2 * 4]).unwrap();
        w.finish().unwrap();
    }
    let g40 = Gguf::open(&src40, Device::Cpu).unwrap();
    let im40 = synthetic_imatrix_for(&g40, &tmp("iq1-k40.imatrix.gguf"), true);
    for qt in [QuantType::IQ1SPure, QuantType::IQ1MPure] {
        assert_eq!(plan_with(&g40, qt, true).unwrap()[0], GgmlType::F16, "{qt:?}");
    }
    for (ty, label) in [(GgmlType::IQ1_S, "IQ1_S"), (GgmlType::IQ1_M, "IQ1_M")] {
        let out_err = tmp(&format!("iq1-ov-err-{label}.gguf"));
        let opts = QuantizeOptions {
            imatrix: Some(im40.clone()),
            overrides: PlanOverrides { output_tensor_type: Some(ty), ..Default::default() },
            ..Default::default()
        };
        let msg = format!("{}", quantize_gguf(&src40, &out_err, QuantType::IQ1MPure, &opts).unwrap_err());
        assert!(msg.contains(&format!("GGUF tensor \"output.weight\": row length 288 is not a multiple of the {label} block size 256")), "{msg}");
    }

    // 16-layer 8-expert shared-expert MoE: raw i_ffn_down < n_layer / 8 (= 2) + Q4_K AttnK/V + Q5_K AttnOut.
    let src_moe = tmp("iq1-moe8-shared-16.gguf");
    write_moe8_shared_16(&src_moe);
    let g_moe = Gguf::open(&src_moe, Device::Cpu).unwrap();
    let im_moe = synthetic_imatrix_for(&g_moe, &tmp("iq1-moe8-shared-16.imatrix.gguf"), false);
    for (qt, base) in [(QuantType::IQ1S, GgmlType::IQ1_S), (QuantType::IQ1M, GgmlType::IQ1_M)] {
        let p = plan_overridden(&g_moe, qt, true, &PlanOverrides::default()).unwrap();
        assert_eq!(p[idx(&g_moe, "output.weight")], GgmlType::Q5_K, "{qt:?} output");
        assert_eq!(p[idx(&g_moe, "token_embd.weight")], GgmlType::Q2_K, "{qt:?} embd");
        assert_eq!(p[idx(&g_moe, "blk.0.attn_q.weight")], base, "{qt:?} attn_q");
        assert_eq!(p[idx(&g_moe, "blk.0.attn_k.weight")], GgmlType::Q4_K, "{qt:?} attn_k");
        assert_eq!(p[idx(&g_moe, "blk.0.attn_v.weight")], GgmlType::Q4_K, "{qt:?} attn_v");
        assert_eq!(p[idx(&g_moe, "blk.0.attn_output.weight")], GgmlType::Q5_K, "{qt:?} attn_output");
        assert_eq!(p[idx(&g_moe, "blk.0.ffn_down_exps.weight")], GgmlType::Q2_K, "{qt:?} blk.0 exps");
        assert_eq!(p[idx(&g_moe, "blk.0.ffn_down_shexp.weight")], GgmlType::Q2_K, "{qt:?} blk.0 shexp");
        for l in 1..16 {
            assert_eq!(p[idx(&g_moe, &format!("blk.{l}.ffn_down_exps.weight"))], base, "{qt:?} blk.{l} exps");
            assert_eq!(p[idx(&g_moe, &format!("blk.{l}.ffn_down_shexp.weight"))], base, "{qt:?} blk.{l} shexp");
        }
        let (o1, o3) = (tmp(&format!("iq1-moe-{qt:?}-t1.gguf")), tmp(&format!("iq1-moe-{qt:?}-t3.gguf")));
        quantize_gguf(&src_moe, &o1, qt, &QuantizeOptions { threads: 1, imatrix: Some(im_moe.clone()), ..Default::default() }).unwrap();
        quantize_gguf(&src_moe, &o3, qt, &QuantizeOptions { threads: 3, imatrix: Some(im_moe.clone()), ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o3).unwrap(), "{qt:?} MoE thread invariance");
    }
}

#[test]
fn iq1_end_to_end_gpu_cpu_roundtrip_and_missing_tensor_weights() {
    let tiny = tmp("iq1-qwen3-tiny.gguf");
    write_synthetic_qwen3(&tiny, 2, 8, 2, 256, 512, true);
    let gt = Gguf::open(&tiny, Device::Cpu).unwrap();
    let im_no_embd = synthetic_imatrix_for(&gt, &tmp("iq1-tiny-no-embd.imatrix.gguf"), false);
    let im_full = synthetic_imatrix_for(&gt, &tmp("iq1-tiny-full.imatrix.gguf"), true);

    // IQ1_S pure fails closed before writing when token_embd.weight lacks per-tensor weights;
    // existing output stays untouched and no new file is created.
    let out_keep = tmp("iq1-tiny-missing-keep.gguf");
    std::fs::write(&out_keep, b"untouched").unwrap();
    let msg = format!(
        "{}",
        quantize_gguf(&tiny, &out_keep, QuantType::IQ1SPure, &QuantizeOptions { threads: 2, imatrix: Some(im_no_embd.clone()), ..Default::default() }).unwrap_err()
    );
    assert!(msg.contains("tensor \"token_embd.weight\": iq1_s: importance weights are required"), "{msg}");
    assert_eq!(std::fs::read(&out_keep).unwrap(), b"untouched");

    // All 4 IQ1 QuantTypes (note: iq1_m_pure succeeds without token_embd weights): thread invariance + 0-ULP GPU == CPU!
    for (tag, qt, im) in [
        ("iq1_s", QuantType::IQ1S, &im_no_embd),
        ("iq1_m", QuantType::IQ1M, &im_no_embd),
        ("iq1_s_pure", QuantType::IQ1SPure, &im_full),
        ("iq1_m_pure", QuantType::IQ1MPure, &im_no_embd),
    ] {
        let (out1, out3) = (tmp(&format!("iq1-tiny-{tag}-1.gguf")), tmp(&format!("iq1-tiny-{tag}-3.gguf")));
        let rep = quantize_gguf(&tiny, &out1, qt, &QuantizeOptions { threads: 1, imatrix: Some(im.clone()), ..Default::default() }).unwrap();
        quantize_gguf(&tiny, &out3, qt, &QuantizeOptions { threads: 3, imatrix: Some(im.clone()), ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&out1).unwrap(), std::fs::read(&out3).unwrap(), "{tag}: thread mismatch");
        assert!(rep.iter().any(|r| r.name == "blk.0.attn_q.weight" && r.imatrix), "{tag}: imatrix unused");
        let mg = Gguf::open(&out1, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&out1, Device::Cpu).unwrap().load_model().unwrap();
        let (mut cg, mut cc) = (mg.new_cache(), mc.new_cache());
        let lg = mg.forward(&[3, 7, 11], &mut cg, false).unwrap();
        let lc = mc.forward(&[3, 7, 11], &mut cc, false).unwrap();
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "GPU != CPU on {tag}");
    }
}

#[test]
#[ignore = "needs RUSTYMETAL_REF_QUANTIZE (the reference quantiser binary)"]
fn iq1_byte_identical_to_llama_quantize() {
    let bin = PathBuf::from(std::env::var("RUSTYMETAL_REF_QUANTIZE").unwrap());
    let src = tmp("iq1-llama-cmp-src.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src, Device::Cpu).unwrap();
    let im_no_embd_p = tmp("iq1-calib-no-embd.imatrix.gguf");
    let im_full_p = tmp("iq1-calib-full.imatrix.gguf");
    let qim_no_embd = synthetic_imatrix_for(&g, &im_no_embd_p, false);
    let qim_full = synthetic_imatrix_for(&g, &im_full_p, true);

    for (ref_ty, pure, qt, use_full) in [
        ("IQ1_S", false, QuantType::IQ1S, false),
        ("IQ1_M", false, QuantType::IQ1M, false),
        ("IQ1_S", true, QuantType::IQ1SPure, true),
        ("IQ1_M", true, QuantType::IQ1MPure, false),
    ] {
        let tag = if pure { format!("{ref_ty}-pure") } else { ref_ty.to_string() };
        let (ours_p, theirs_p) = (tmp(&format!("ours-{tag}.gguf")), tmp(&format!("theirs-{tag}.gguf")));
        let (qim, im_path) = if use_full { (&qim_full, &im_full_p) } else { (&qim_no_embd, &im_no_embd_p) };
        quantize_gguf(&src, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: Some(qim.clone()), ..Default::default() }).unwrap();
        let mut cmd = Command::new(&bin);
        if pure {
            cmd.arg("--pure");
        }
        let st = cmd.arg("--imatrix").arg(im_path).arg(&src).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
        assert!(st.status.success(), "llama-quantize {tag} failed: {}", String::from_utf8_lossy(&st.stderr));
        assert_eq!(std::fs::read(&ours_p).unwrap(), std::fs::read(&theirs_p).unwrap(), "whole-file mismatch on {tag}");
    }

    let src_mha = tmp("iq1-llama-cmp-mha.gguf");
    write_synthetic_qwen3(&src_mha, 8, 8, 8, 256, 256, false);
    let gm = Gguf::open(&src_mha, Device::Cpu).unwrap();
    let im_mha_p = tmp("iq1-mha.imatrix.gguf");
    let qim_mha = synthetic_imatrix_for(&gm, &im_mha_p, false);
    for (ref_ty, qt) in [("IQ1_S", QuantType::IQ1S), ("IQ1_M", QuantType::IQ1M)] {
        let (ours_p, theirs_p) = (tmp(&format!("ours-mha-{ref_ty}.gguf")), tmp(&format!("theirs-mha-{ref_ty}.gguf")));
        quantize_gguf(&src_mha, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: Some(qim_mha.clone()), ..Default::default() }).unwrap();
        let st = Command::new(&bin).arg("--imatrix").arg(&im_mha_p).arg(&src_mha).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
        assert!(st.status.success(), "llama-quantize mha {ref_ty} failed: {}", String::from_utf8_lossy(&st.stderr));
        assert_eq!(std::fs::read(&ours_p).unwrap(), std::fs::read(&theirs_p).unwrap(), "mha mismatch on {ref_ty}");
    }

    let src_moe = tmp("iq1-llama-cmp-moe8-shared16.gguf");
    write_moe8_shared_16(&src_moe);
    let g_moe = Gguf::open(&src_moe, Device::Cpu).unwrap();
    let im_moe_p = tmp("iq1-moe8-shared16.imatrix.gguf");
    let qim_moe = synthetic_imatrix_for(&g_moe, &im_moe_p, false);
    for (ref_ty, qt) in [("IQ1_S", QuantType::IQ1S), ("IQ1_M", QuantType::IQ1M)] {
        let (ours_p, theirs_p) = (tmp(&format!("ours-moe8-{ref_ty}.gguf")), tmp(&format!("theirs-moe8-{ref_ty}.gguf")));
        quantize_gguf(&src_moe, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: Some(qim_moe.clone()), ..Default::default() }).unwrap();
        let st = Command::new(&bin).arg("--imatrix").arg(&im_moe_p).arg(&src_moe).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
        assert!(st.status.success(), "llama-quantize moe8 {ref_ty} failed: {}", String::from_utf8_lossy(&st.stderr));
        assert_eq!(std::fs::read(&ours_p).unwrap(), std::fs::read(&theirs_p).unwrap(), "moe8 shared16 mismatch on {ref_ty}");
    }
}
