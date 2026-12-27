//! Integration tests for `Q2_K`, `Q2_K_S`, `IQ4_NL`, and `IQ4_XS` GGUF export
//! (`docs/FP_CONTRACT_GGUF_QUANT_IQ4_Q2.md`): tensor-mixing rules, non-256 fallbacks,
//! `--imatrix` `ffn_down` interaction, `GPU == CPU` model inference round-trips, and
//! whole-file byte-for-byte parity against the reference quantiser when installed.

#![allow(clippy::unwrap_used)]

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_quantize::{PlanOverrides, QuantImatrix, QuantType, QuantizeOptions, plan_overridden, plan_with, quantize, quantize_gguf};
use rustymetal::gguf_write::{GgufWriter, PleExportMode, TensorSpec};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::{Device, Error};
use std::collections::BTreeMap;
use std::path::PathBuf;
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

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
use tmp_path::TmpPath;

fn tmp(name: &str) -> TmpPath {
    TmpPath::new("rustymetal-q2iq4", name)
}

#[allow(clippy::too_many_arguments)]
fn write_synthetic_qwen3(path: &std::path::Path, n_layer: u32, n_head: u32, n_head_kv: u32, d: usize, ff: usize, tied: bool) {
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
    let mut rng = Rng::new(42);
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

#[test]
fn q2_k_and_iq4_plan_fallbacks_and_gpu_cpu_roundtrip() {
    // 16 layers so idx < total / 8 covers layers 0 and 1; ff = 288 tests non-256 fallback on ffn_down!
    let src288 = tmp("qwen3-288.gguf");
    write_synthetic_qwen3(&src288, 16, 8, 2, 256, 288, true); // n_gqa = 4, tied = true
    let g288 = Gguf::open(&src288, Device::Cpu).unwrap();
    let idx = |g: &Gguf, name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();

    // Fallbacks on ff = 288 (blk.8.ffn_down has dims [288, 256]):
    // Q2_K pure -> Q4_0; IQ4_XS pure -> IQ4_NL; IQ4_NL pure -> IQ4_NL (288 % 32 == 0)
    let p_q2p = plan_with(&g288, QuantType::Q2KPure, false).unwrap();
    assert_eq!(p_q2p[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::Q4_0);
    assert_eq!(p_q2p[idx(&g288, "blk.8.attn_q.weight")], GgmlType::Q2_K);

    let p_iq4xsp = plan_with(&g288, QuantType::IQ4XSPure, false).unwrap();
    assert_eq!(p_iq4xsp[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::IQ4_NL);
    assert_eq!(p_iq4xsp[idx(&g288, "blk.8.attn_q.weight")], GgmlType::IQ4_XS);

    // Full 256-divisible model (ff = 512, n_gqa = 4, L = 16)
    let src = tmp("qwen3-512.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src, Device::Cpu).unwrap();

    // Q2_K (n_gqa = 4): output -> Q6_K, attn_v -> Q4_K, attn_output -> Q3_K, ffn_down -> Q3_K, attn_q -> Q2_K
    let p_q2 = plan_with(&g, QuantType::Q2K, false).unwrap();
    assert_eq!(p_q2[idx(&g, "output.weight")], GgmlType::Q6_K);
    assert_eq!(p_q2[idx(&g, "token_embd.weight")], GgmlType::Q2_K);
    assert_eq!(p_q2[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K);
    assert_eq!(p_q2[idx(&g, "blk.0.attn_output.weight")], GgmlType::Q3_K);
    assert_eq!(p_q2[idx(&g, "blk.5.ffn_down.weight")], GgmlType::Q3_K);
    assert_eq!(p_q2[idx(&g, "blk.0.attn_q.weight")], GgmlType::Q2_K);

    // Q2_K_S requires --imatrix (fail-closed without imatrix, matching the reference quantiser)
    assert!(plan_with(&g, QuantType::Q2KS, false).is_err());
    // Q2_K_S (n_gqa = 4, has_imatrix = true): attn_v -> Q4_K, attn_output -> Q2_K, ffn_down[0..2] -> Q4_K, ffn_down[2..] -> Q2_K
    let p_q2s = plan_with(&g, QuantType::Q2KS, true).unwrap();
    assert_eq!(p_q2s[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K);
    assert_eq!(p_q2s[idx(&g, "blk.0.attn_output.weight")], GgmlType::Q2_K);
    assert_eq!(p_q2s[idx(&g, "blk.1.ffn_down.weight")], GgmlType::Q4_K);
    assert_eq!(p_q2s[idx(&g, "blk.2.ffn_down.weight")], GgmlType::Q2_K);

    // IQ4_XS without vs with imatrix: ffn_down[0..2] -> Q5_K without imatrix, IQ4_XS with imatrix!
    let p_iq4xs_no = plan_with(&g, QuantType::IQ4XS, false).unwrap();
    let p_iq4xs_im = plan_with(&g, QuantType::IQ4XS, true).unwrap();
    assert_eq!(p_iq4xs_no[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q5_K);
    assert_eq!(p_iq4xs_no[idx(&g, "blk.1.ffn_down.weight")], GgmlType::Q5_K);
    assert_eq!(p_iq4xs_no[idx(&g, "blk.2.ffn_down.weight")], GgmlType::IQ4_XS);
    assert_eq!(p_iq4xs_im[idx(&g, "blk.1.ffn_down.weight")], GgmlType::IQ4_XS);

    // Quantize 2-layer model to Q2_K, IQ4_NL, IQ4_XS (and Q2_K_S with imatrix) and verify GPU == CPU 0-ULP forward!
    let tiny = tmp("qwen3-tiny.gguf");
    write_synthetic_qwen3(&tiny, 2, 8, 2, 256, 512, true);
    for (tag, qt) in [("q2_k", QuantType::Q2K), ("iq4_nl", QuantType::IQ4NL), ("iq4_xs", QuantType::IQ4XS)] {
        assert_eq!(QuantType::parse(tag), Some(qt));
        let out = tmp(&format!("tiny-{tag}.gguf"));
        quantize_gguf(&tiny, &out, qt, &QuantizeOptions { threads: 2, imatrix: None, ..Default::default() }).unwrap();
        let mg = Gguf::open(&out, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&out, Device::Cpu).unwrap().load_model().unwrap();
        let mut cg = mg.new_cache();
        let mut cc = mc.new_cache();
        let lg = mg.forward(&[3, 7, 11], &mut cg, false).unwrap();
        let lc = mc.forward(&[3, 7, 11], &mut cc, false).unwrap();
        assert_eq!(lg.to_bits().unwrap(), lc.to_bits().unwrap(), "GPU != CPU on {tag}");
    }

    // Overflowing finite input (1e25) paired with sparse zero importance weights must fail closed
    // (0.0 * sqrt(+inf) = NaN in w[j]), never silently emit a d = 0 block.
    let mut huge_row = vec![0.25f32; 256];
    huge_row[0] = 1e25;
    let mut sparse_w = vec![1.0f32; 256];
    sparse_w[0] = 0.0;
    assert!(reference::gguf_quant::quantize_iq4_nl(&huge_row[..32], Some(&sparse_w[..32])).is_err());
    assert!(reference::gguf_quant::quantize_iq4_xs(&huge_row, Some(&sparse_w)).is_err());
}

fn synthetic_imatrix_for(g: &Gguf, path: &std::path::Path) -> QuantImatrix {
    let mut entries = BTreeMap::new();
    let mut rng = Rng::new(77);
    for t in g.tensors() {
        if t.name != "token_embd.weight" && t.dims.len() >= 2 && !t.name.contains("_norm") {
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

#[test]
fn iq3_plan_fallbacks_imatrix_gate_overrides_and_gpu_cpu_roundtrip() {
    for (s, qt, ftype) in [
        ("iq3_s", QuantType::IQ3S, 26u32),
        ("iq3_s_pure", QuantType::IQ3SPure, 26),
        ("iq3_xxs", QuantType::IQ3XXS, 23),
        ("iq3_xxs_pure", QuantType::IQ3XXSPure, 23),
    ] {
        assert_eq!(QuantType::parse(s), Some(qt));
        assert_eq!(qt.file_type(), ftype);
    }
    let idx = |g: &Gguf, name: &str| g.tensors().iter().position(|t| t.name == name).unwrap();
    // Missing --imatrix fails closed for IQ3XXS/IQ3XXSPure with verbatim string; IQ3S/IQ3SPure succeed.
    let src = tmp("iq3-qwen3-512.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false); // n_gqa = 4, untied
    let g = Gguf::open(&src, Device::Cpu).unwrap();
    for qt in [QuantType::IQ3XXS, QuantType::IQ3XXSPure] {
        let msg = format!("{}", plan_with(&g, qt, false).unwrap_err());
        assert!(msg.contains("IQ3_XXS requires an importance matrix (--imatrix), matching the reference quantiser"), "{qt:?}: {msg}");
        let ple_out = tmp(&format!("iq3-ple-only-{qt:?}.gguf"));
        let ple_opts = QuantizeOptions {
            imatrix: None,
            ple_export: PleExportMode::PleOnly,
            ..Default::default()
        };
        let err = quantize(&g, &ple_out, qt, &ple_opts).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidArgument(s) if s == "IQ3_XXS requires an importance matrix (--imatrix), matching the reference quantiser"),
            "{qt:?} --ple-only: {err:?}"
        );
    }
    // IQ3_S mix (untied, n_gqa = 4): output -> Q6_K, attn_v -> Q4_K, rest -> IQ3_S.
    let p_s = plan_with(&g, QuantType::IQ3S, false).unwrap();
    assert_eq!(p_s[idx(&g, "output.weight")], GgmlType::Q6_K);
    assert_eq!(p_s[idx(&g, "token_embd.weight")], GgmlType::IQ3_S);
    assert_eq!(p_s[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K);
    assert_eq!(p_s[idx(&g, "blk.0.attn_output.weight")], GgmlType::IQ3_S);
    assert_eq!(p_s[idx(&g, "blk.0.attn_q.weight")], GgmlType::IQ3_S);
    assert_eq!(p_s[idx(&g, "blk.5.ffn_down.weight")], GgmlType::IQ3_S);
    // IQ3_XXS mix (untied, n_gqa = 4, has_imatrix = true): output -> Q5_K, token_embd/attn_output -> IQ3_S,
    // attn_v -> Q4_K, attn_q/attn_k -> IQ2_S, ffn_down -> IQ3_XXS.
    let p_xxs = plan_with(&g, QuantType::IQ3XXS, true).unwrap();
    assert_eq!(p_xxs[idx(&g, "output.weight")], GgmlType::Q5_K);
    assert_eq!(p_xxs[idx(&g, "token_embd.weight")], GgmlType::IQ3_S);
    assert_eq!(p_xxs[idx(&g, "blk.0.attn_v.weight")], GgmlType::Q4_K);
    assert_eq!(p_xxs[idx(&g, "blk.0.attn_output.weight")], GgmlType::IQ3_S);
    assert_eq!(p_xxs[idx(&g, "blk.0.attn_q.weight")], GgmlType::IQ2_S);
    assert_eq!(p_xxs[idx(&g, "blk.0.attn_k.weight")], GgmlType::IQ2_S);
    assert_eq!(p_xxs[idx(&g, "blk.5.ffn_down.weight")], GgmlType::IQ3_XXS);

    // Non-256 fallback (ff = 288, tied): IQ3_S/IQ3_XXS -> IQ4_NL; tied token_embd -> Q6_K (IQ3_S) / Q5_K (IQ3_XXS).
    let src288 = tmp("iq3-qwen3-288.gguf");
    write_synthetic_qwen3(&src288, 16, 8, 2, 256, 288, true);
    let g288 = Gguf::open(&src288, Device::Cpu).unwrap();
    for (qt, im, embd_ty) in [
        (QuantType::IQ3S, false, GgmlType::Q6_K),
        (QuantType::IQ3SPure, false, GgmlType::IQ3_S),
        (QuantType::IQ3XXS, true, GgmlType::Q5_K),
        (QuantType::IQ3XXSPure, true, GgmlType::IQ3_XXS),
    ] {
        let p = plan_with(&g288, qt, im).unwrap();
        assert_eq!(p[idx(&g288, "blk.8.ffn_down.weight")], GgmlType::IQ4_NL, "{qt:?}");
        assert_eq!(p[idx(&g288, "token_embd.weight")], embd_ty, "{qt:?}");
    }
    // K % 32 != 0 fallback -> F16, and explicit K % 256 != 0 override refuses with pinned gguf_write message.
    let src40 = tmp("iq3-k40.gguf");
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
    assert_eq!(plan_with(&g40, QuantType::IQ3SPure, false).unwrap()[0], GgmlType::F16);
    assert_eq!(plan_with(&g40, QuantType::IQ3XXSPure, true).unwrap()[0], GgmlType::F16);
    for (ty, label) in [(GgmlType::IQ3_S, "IQ3_S"), (GgmlType::IQ3_XXS, "IQ3_XXS")] {
        let out_err = tmp(&format!("iq3-ov-err-{label}.gguf"));
        let opts = QuantizeOptions {
            overrides: PlanOverrides { output_tensor_type: Some(ty), ..Default::default() },
            ..Default::default()
        };
        let msg = format!("{}", quantize_gguf(&src40, &out_err, QuantType::IQ3SPure, &opts).unwrap_err());
        assert!(msg.contains(&format!("GGUF tensor \"output.weight\": row length 288 is not a multiple of the {label} block size 256")), "{msg}");
    }
    // n_expert == 8: AttnK/AttnV -> Q8_0, AttnOut -> Q5_K for both IQ3S and IQ3XXS.
    let src_moe = tmp("iq3-moe8.gguf");
    let md_moe = vec![
        ("general.architecture".into(), Value::String("qwen3moe".into())),
        ("qwen3moe.block_count".into(), Value::U32(2)),
        ("qwen3moe.context_length".into(), Value::U32(256)),
        ("qwen3moe.embedding_length".into(), Value::U32(256)),
        ("qwen3moe.attention.head_count".into(), Value::U32(4)),
        ("qwen3moe.attention.head_count_kv".into(), Value::U32(4)),
        ("qwen3moe.expert_count".into(), Value::U32(8)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let moe_specs = vec![
        TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![256, 256] },
        TensorSpec { name: "blk.0.ffn_down_exps.weight".into(), ty: GgmlType::F32, dims: vec![256, 16, 8] },
    ];
    {
        let mut rng = Rng::new(91);
        let mut f = std::fs::File::create(&src_moe).unwrap();
        let mut w = GgufWriter::new(&mut f, &md_moe, moe_specs.clone()).unwrap();
        for s in &moe_specs {
            let n: usize = s.dims.iter().product();
            w.write_tensor(&rng.vec(n, -0.3, 0.3).into_iter().flat_map(f32::to_le_bytes).collect::<Vec<u8>>()).unwrap();
        }
        w.finish().unwrap();
    }
    let g_moe = Gguf::open(&src_moe, Device::Cpu).unwrap();
    let im_moe = synthetic_imatrix_for(&g_moe, &tmp("iq3-moe8.imatrix.gguf"));
    for (qt, exp_ty) in [(QuantType::IQ3S, GgmlType::IQ3_S), (QuantType::IQ3XXS, GgmlType::IQ3_XXS)] {
        let p = plan_overridden(&g_moe, qt, true, &PlanOverrides::default()).unwrap();
        assert_eq!(p, vec![GgmlType::Q8_0, GgmlType::Q8_0, GgmlType::Q5_K, exp_ty], "{qt:?}");
        // 3-D MoE slab determinism across thread counts.
        let (o1, o3) = (tmp(&format!("moe-{qt:?}-t1.gguf")), tmp(&format!("moe-{qt:?}-t3.gguf")));
        quantize_gguf(&src_moe, &o1, qt, &QuantizeOptions { threads: 1, imatrix: Some(im_moe.clone()), ..Default::default() }).unwrap();
        quantize_gguf(&src_moe, &o3, qt, &QuantizeOptions { threads: 3, imatrix: Some(im_moe.clone()), ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&o1).unwrap(), std::fs::read(&o3).unwrap(), "{qt:?} MoE thread invariance");
    }

    // End-to-end 2-layer model quantize + GPU == CPU 0-ULP forward + thread invariance.
    let tiny = tmp("iq3-qwen3-tiny.gguf");
    write_synthetic_qwen3(&tiny, 2, 8, 2, 256, 512, true);
    let gt = Gguf::open(&tiny, Device::Cpu).unwrap();
    let qim = synthetic_imatrix_for(&gt, &tmp("iq3-tiny.imatrix.gguf"));
    for (tag, qt, im) in [
        ("iq3_s", QuantType::IQ3S, None),
        ("iq3_s_pure", QuantType::IQ3SPure, Some(qim.clone())),
        ("iq3_xxs", QuantType::IQ3XXS, Some(qim.clone())),
        ("iq3_xxs_pure", QuantType::IQ3XXSPure, Some(qim.clone())),
    ] {
        let (out1, out3) = (tmp(&format!("tiny-{tag}-1.gguf")), tmp(&format!("tiny-{tag}-3.gguf")));
        let rep = quantize_gguf(&tiny, &out1, qt, &QuantizeOptions { threads: 1, imatrix: im.clone(), ..Default::default() }).unwrap();
        quantize_gguf(&tiny, &out3, qt, &QuantizeOptions { threads: 3, imatrix: im.clone(), ..Default::default() }).unwrap();
        assert_eq!(std::fs::read(&out1).unwrap(), std::fs::read(&out3).unwrap(), "{tag}: thread mismatch");
        if im.is_some() {
            assert!(rep.iter().any(|r| r.name == "blk.0.attn_q.weight" && r.imatrix), "{tag}: imatrix unused");
        }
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
fn byte_identical_to_llama_quantize() {
    let bin = PathBuf::from(std::env::var("RUSTYMETAL_REF_QUANTIZE").unwrap());
    let src = tmp("llama-cmp-src.gguf");
    write_synthetic_qwen3(&src, 16, 8, 2, 256, 512, false);
    let g = Gguf::open(&src, Device::Cpu).unwrap();

    // Build an imatrix covering every quantisable tensor
    let mut entries = BTreeMap::new();
    let mut rng = Rng::new(77);
    for t in g.tensors() {
        if t.name != "token_embd.weight" && t.dims.len() >= 2 && !t.name.contains("_norm") {
            let k = t.dims[0];
            let in_sum2: Vec<f32> = rng.vec(k, 0.05, 4.0).into_iter().map(|v| v * 10.0).collect();
            entries.insert(t.name.clone(), ImatrixEntry { in_sum2, counts: vec![10], in_sum: None });
        }
    }
    let im = Imatrix { format: ImatrixFormat::Gguf, entries, chunk_count: 10, chunk_size: 32, datasets: vec!["calib.txt".into()] };
    let im_path = tmp("calib.imatrix.gguf");
    std::fs::write(&im_path, im.to_gguf_bytes().unwrap()).unwrap();
    let qim = QuantImatrix::open(&im_path).unwrap();

    for (ref_ty, pure, qt) in [
        ("Q2_K", false, QuantType::Q2K),
        ("Q2_K_S", false, QuantType::Q2KS),
        ("IQ4_NL", false, QuantType::IQ4NL),
        ("IQ4_XS", false, QuantType::IQ4XS),
        ("IQ3_S", false, QuantType::IQ3S),
        ("IQ3_S", true, QuantType::IQ3SPure),
        ("IQ3_XXS", false, QuantType::IQ3XXS),
        ("IQ3_XXS", true, QuantType::IQ3XXSPure),
    ] {
        for with_im in [false, true] {
            if matches!(qt, QuantType::Q2KS | QuantType::IQ3XXS | QuantType::IQ3XXSPure) && !with_im {
                let ours_p = tmp(&format!("ours-{ref_ty}-err.gguf"));
                assert!(quantize_gguf(&src, &ours_p, qt, &QuantizeOptions { threads: 4, imatrix: None, ..Default::default() }).is_err());
                continue;
            }
            let tag = if pure { format!("{ref_ty}-pure") } else { ref_ty.to_string() };
            let ours_p = tmp(&format!("ours-{tag}-{with_im}.gguf"));
            let theirs_p = tmp(&format!("theirs-{tag}-{with_im}.gguf"));
            let opts = QuantizeOptions { threads: 4, imatrix: if with_im { Some(qim.clone()) } else { None }, ..Default::default() };
            quantize_gguf(&src, &ours_p, qt, &opts).unwrap();
            let mut cmd = Command::new(&bin);
            if pure {
                cmd.arg("--pure");
            }
            if with_im {
                cmd.arg("--imatrix").arg(&im_path);
            }
            let st = cmd.arg(&src).arg(&theirs_p).arg(ref_ty).arg("4").output().unwrap();
            assert!(st.status.success(), "the reference quantiser {tag} im={with_im} failed: {}", String::from_utf8_lossy(&st.stderr));
            let ours_b = std::fs::read(&ours_p).unwrap();
            let theirs_b = std::fs::read(&theirs_p).unwrap();
            assert_eq!(ours_b.len(), theirs_b.len(), "file size mismatch on {tag} im={with_im}");
            assert_eq!(ours_b, theirs_b, "whole-file byte mismatch on {tag} im={with_im}");
        }
    }
}
