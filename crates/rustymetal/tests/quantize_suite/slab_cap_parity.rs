//! Independent `0-ULP` byte-oracle parity tests for block-chunked whole-row `sigma2` encoding,
//! Llama Q/K head-aligned streaming, cross-expert 3-D MoE streaming, and multi-slab conversion
//! transforms (`SsmOut`, `SsmStacked`, `KvB`, `glm_loop` dense + MXFP8) with zero `mmap`.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use reference::gguf::GgufFormat;
use rustymetal::gguf::{GgmlType, TensorInfo, Value, parse_header_from_file};
use rustymetal::gguf_quantize::{
    HfSource, QuantImatrix, QuantSource, QuantType, QuantizeOptions, encode, quantize,
};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::json::{self, Json};
use rustymetal::safetensors::{
    RawTensorSpec, ShardedSafetensorsWriter, ShardedWriteOptions, encode_raw_safetensors,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Wraps an [`HfSource`] to clamp `slab_rows` during `quantize()`, forcing multi-slab execution
/// through real `Q4_K` and `NVFP4` quantization callbacks and recording slab counts per tensor.
struct MaxSlabSource<'a> {
    inner: &'a HfSource,
    max_slab_rows: usize,
    slab_counts: RefCell<BTreeMap<String, usize>>,
}

impl<'a> MaxSlabSource<'a> {
    fn new(inner: &'a HfSource, max_slab_rows: usize) -> Self {
        Self { inner, max_slab_rows, slab_counts: RefCell::new(BTreeMap::new()) }
    }
    fn count(&self, name: &str) -> usize {
        self.slab_counts.borrow().get(name).copied().unwrap_or(0)
    }
}

impl QuantSource for MaxSlabSource<'_> {
    fn metadata(&self) -> &[(String, Value)] { self.inner.metadata() }
    fn tensors(&self) -> &[TensorInfo] { self.inner.tensors() }
    fn tensor_bytes(&self, i: usize) -> rustymetal::Result<Vec<u8>> { self.inner.tensor_bytes(i) }
    fn min_slab_rows(&self, i: usize) -> usize { self.inner.min_slab_rows(i) }
    fn visit_tensor_slabs(
        &self,
        i: usize,
        slab_rows: usize,
        visit: &mut dyn FnMut(&[u8]) -> rustymetal::Result<()>,
    ) -> rustymetal::Result<()> {
        let name = self.inner.tensors()[i].name.clone();
        let cap = self.max_slab_rows.max(self.inner.min_slab_rows(i));
        let eff = slab_rows.min(cap);
        self.inner.visit_tensor_slabs(i, eff, &mut |slab| {
            *self.slab_counts.borrow_mut().entry(name.clone()).or_insert(0) += 1;
            visit(slab)
        })
    }
    fn input_files(&self) -> Vec<PathBuf> { self.inner.input_files() }
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read_gguf_tensor_raw(path: &Path, name: &str) -> Vec<u8> {
    let hdr = parse_header_from_file(path).unwrap();
    let t = hdr.tensors.iter().find(|t| t.name == name).unwrap();
    let f = std::fs::File::open(path).unwrap();
    let mut out = vec![0u8; t.nbytes];
    metal::sys::fs::read_exact_at(&f, &mut out, (hdr.data_start + t.offset) as u64).unwrap();
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&reference::fp::f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn bf16_roundtrip(vals: &[f32]) -> Vec<f32> {
    vals.iter()
        .map(|&v| reference::fp::bf16_to_f32(reference::fp::f32_to_bf16(v)))
        .collect()
}

fn synth_vals(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2654435761).wrapping_add(seed);
            let u = ((x >> 8) as f32) * (1.0 / 16_777_216.0) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

/// Independent mathematical Llama Q/K row permutation (`[heads, 2, hd/2, cols] -> [heads, hd/2, 2, cols]`).
fn oracle_permute_rows(vals: &[f32], rows: usize, cols: usize, heads: usize) -> Vec<f32> {
    let hd = rows / heads;
    let half = hd / 2;
    let mut out = vec![0.0f32; rows * cols];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let dst = h * hd + 2 * i + j;
                let src = h * hd + j * half + i;
                out[dst * cols..(dst + 1) * cols].copy_from_slice(&vals[src * cols..(src + 1) * cols]);
            }
        }
    }
    out
}

fn write_qwen_tok(dir: &Path) {
    let mut t = json::parse_bytes(&std::fs::read(fixtures().join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let Json::Object(o) = &mut t
        && let Some((_, Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(Json::as_str) != Some("é"));
    }
    std::fs::write(dir.join("tokenizer.json"), t.to_json()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"add_bos_token":false,"bos_token":null,"eos_token":"<|im_end|>","clean_up_tokenization_spaces":false}"#,
    )
    .unwrap();
}

#[test]
fn slab_cap_parity() {
    let m0 = rustymetal::weight_file_mappings_created();

    // 1. Round 3/3 checklist #1: Whole-row sigma2 parity for weighted Q4_0, Q4_1, Q5_0, Q5_1
    //    at k = 8192 with asymmetric magnitudes across halves + nonuniform weights!
    let k = 8192usize;
    let mut asym_row = Vec::with_capacity(k);
    asym_row.extend(synth_vals(4096, 101, 0.01)); // small first half
    asym_row.extend(synth_vals(4096, 202, 10.0)); // 1000x larger second half
    let weights: Vec<f32> = (0..k).map(|i| 0.25 + ((i * 37) % 100) as f32 * 0.05).collect();

    for (ty, fmt) in [
        (GgmlType::Q4_0, GgufFormat::Q4_0),
        (GgmlType::Q4_1, GgufFormat::Q4_1),
        (GgmlType::Q5_0, GgufFormat::Q5_0),
        (GgmlType::Q5_1, GgufFormat::Q5_1),
    ] {
        let oracle = reference::gguf_quant::quantize(fmt, &asym_row, Some(&weights)).unwrap();
        // Verify naive 4096-element split WOULD diverge (falsification of split-sigma2 bug).
        let mut naive_split = reference::gguf_quant::quantize(fmt, &asym_row[..4096], Some(&weights[..4096])).unwrap();
        naive_split.extend(reference::gguf_quant::quantize(fmt, &asym_row[4096..], Some(&weights[4096..])).unwrap());
        assert_ne!(naive_split, oracle, "{fmt:?}: asymmetric row must distinguish whole-row sigma2 from split");

        // Direct quantize_row_into + encode(threads=1 & 4) must be 0-ULP identical to whole-row oracle.
        let mut direct = vec![0u8; oracle.len()];
        reference::gguf_quant::quantize_row_into(fmt, &asym_row, Some(&weights), &mut direct).unwrap();
        assert_eq!(direct, oracle, "{fmt:?}: quantize_row_into diverged from whole-row oracle");
        for threads in [1usize, 4] {
            let got = encode(ty, &asym_row, k, threads, Some(&weights)).unwrap();
            assert_eq!(got, oracle, "{fmt:?}: encode(threads={threads}) diverged from whole-row oracle");
        }
    }

    // 2. Wide-row (k = 8192 > 4096) unweighted + weighted parity across K/IQ formats.
    for (ty, fmt) in [
        (GgmlType::Q4_K, GgufFormat::Q4K),
        (GgmlType::Q5_K, GgufFormat::Q5K),
        (GgmlType::Q6_K, GgufFormat::Q6K),
        (GgmlType::Q3_K, GgufFormat::Q3K),
        (GgmlType::Q2_K, GgufFormat::Q2K),
        (GgmlType::IQ4_XS, GgufFormat::IQ4XS),
    ] {
        let two_rows: Vec<f32> = asym_row.iter().copied().chain(synth_vals(k, 303, 1.5)).collect();
        for w in [None, Some(weights.as_slice())] {
            let mut oracle = reference::gguf_quant::quantize(fmt, &two_rows[..k], w).unwrap();
            oracle.extend(reference::gguf_quant::quantize(fmt, &two_rows[k..], w).unwrap());
            for threads in [1usize, 4] {
                let got = encode(ty, &two_rows, k, threads, w).unwrap();
                assert_eq!(got, oracle, "{fmt:?} weighted={} threads={threads}", w.is_some());
            }
        }
    }

    // 3. Independent pre-change byte oracle: Multi-head Llama Q/K (Q4_K unweighted + weighted, NVFP4, forced multi-slab).
    let work = TmpPath::dir("rmx_slab_parity", "all");
    let llama_dir = work.join("llama");
    std::fs::create_dir_all(&llama_dir).unwrap();
    let (hidden, heads, kv_heads, hd, ff, vocab) = (256usize, 4usize, 2usize, 64usize, 256usize, 704usize);
    std::fs::write(
        llama_dir.join("config.json"),
        format!(
            r#"{{"architectures":["LlamaForCausalLM"],"model_type":"llama","vocab_size":{vocab},"hidden_size":{hidden},"intermediate_size":{ff},"num_hidden_layers":1,"num_attention_heads":{heads},"num_key_value_heads":{kv_heads},"head_dim":{hd},"max_position_embeddings":128,"rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    std::fs::copy(fixtures().join("tokenizer_llama3.json"), llama_dir.join("tokenizer.json")).unwrap();
    std::fs::write(
        llama_dir.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<|begin_of_text|>","eos_token":"<|eot_id|>","clean_up_tokenization_spaces":true}"#,
    )
    .unwrap();
    let q_vals = synth_vals(heads * hd * hidden, 11, 0.8);
    let k_vals = synth_vals(kv_heads * hd * hidden, 22, 0.7);
    let llama_tensors = vec![
        ("model.embed_tokens.weight", vec![vocab, hidden], synth_vals(vocab * hidden, 1, 0.5)),
        ("model.norm.weight", vec![hidden], synth_vals(hidden, 2, 0.5)),
        ("model.layers.0.input_layernorm.weight", vec![hidden], synth_vals(hidden, 3, 0.5)),
        ("model.layers.0.post_attention_layernorm.weight", vec![hidden], synth_vals(hidden, 4, 0.5)),
        ("model.layers.0.self_attn.q_proj.weight", vec![heads * hd, hidden], q_vals.clone()),
        ("model.layers.0.self_attn.k_proj.weight", vec![kv_heads * hd, hidden], k_vals.clone()),
        ("model.layers.0.self_attn.v_proj.weight", vec![kv_heads * hd, hidden], synth_vals(kv_heads * hd * hidden, 5, 0.5)),
        ("model.layers.0.self_attn.o_proj.weight", vec![hidden, heads * hd], synth_vals(hidden * heads * hd, 6, 0.5)),
        ("model.layers.0.mlp.gate_proj.weight", vec![ff, hidden], synth_vals(ff * hidden, 7, 0.5)),
        ("model.layers.0.mlp.up_proj.weight", vec![ff, hidden], synth_vals(ff * hidden, 8, 0.5)),
        ("model.layers.0.mlp.down_proj.weight", vec![hidden, ff], synth_vals(hidden * ff, 9, 0.5)),
    ];
    let llama_specs: Vec<RawTensorSpec> = llama_tensors
        .iter()
        .map(|(n, sh, _)| RawTensorSpec { name: (*n).into(), dtype: "BF16".into(), shape: sh.clone() })
        .collect();
    let mut lw = ShardedSafetensorsWriter::create(&llama_dir, llama_specs, ShardedWriteOptions::default()).unwrap();
    for (n, _, v) in &llama_tensors {
        lw.write_tensor(n, &bf16_bytes(v)).unwrap();
    }
    lw.finish().unwrap();

    let llama_opts = ConvertOptions {
        pre_tokenizer: Some("llama-bpe".into()),
        ..ConvertOptions::new(GgmlType::BF16)
    };
    let src = HfSource::open(&llama_dir, &llama_opts).unwrap();
    // Forced multi-slab via visit_tensor_slabs (1 head per slab) for BOTH Q (heads) AND K (kv_heads).
    let q_perm_f32 = oracle_permute_rows(&bf16_roundtrip(&q_vals), heads * hd, hidden, heads);
    let k_perm_f32 = oracle_permute_rows(&bf16_roundtrip(&k_vals), kv_heads * hd, hidden, kv_heads);
    for (tname, want_heads, perm_f32) in [
        ("blk.0.attn_q.weight", heads, &q_perm_f32),
        ("blk.0.attn_k.weight", kv_heads, &k_perm_f32),
    ] {
        let tidx = src.tensors().iter().position(|t| t.name == tname).unwrap();
        let mut streamed = Vec::new();
        let mut slab_count = 0usize;
        src.visit_tensor_slabs(tidx, hd, &mut |slab| {
            slab_count += 1;
            streamed.extend_from_slice(slab);
            Ok(())
        })
        .unwrap();
        assert_eq!(slab_count, want_heads, "{tname}: must emit 1 head per slab when slab_rows == hd");
        assert_eq!(streamed, bf16_bytes(perm_f32), "{tname}: streamed permute mismatch");
    }

    // Force multiple head-aligned slabs THROUGH real Q4_K (unweighted + weighted) AND NVFP4
    // quantization callbacks for BOTH Q and K!
    let q_im_w: Vec<f32> = (0..hidden).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect();
    let k_im_w: Vec<f32> = (0..hidden).map(|i| 0.4 + ((i * 7) % 11) as f32 * 0.15).collect();
    let mut im_entries = BTreeMap::new();
    im_entries.insert(
        "blk.0.attn_q.weight".to_string(),
        ImatrixEntry { in_sum2: q_im_w.clone(), counts: vec![1], in_sum: None },
    );
    im_entries.insert(
        "blk.0.attn_k.weight".to_string(),
        ImatrixEntry { in_sum2: k_im_w.clone(), counts: vec![1], in_sum: None },
    );
    let im = QuantImatrix {
        file_name: "llama.imatrix".into(),
        imatrix: Imatrix {
            format: ImatrixFormat::Gguf,
            entries: im_entries,
            datasets: vec![],
            chunk_count: 1,
            chunk_size: 0,
        },
    };
    for (weighted, im_opt) in [(false, None), (true, Some(im))] {
        let mut oracle_q_q4k = Vec::new();
        for row in q_perm_f32.chunks(hidden) {
            oracle_q_q4k.extend(reference::gguf_quant::quantize(GgufFormat::Q4K, row, weighted.then_some(q_im_w.as_slice())).unwrap());
        }
        let mut oracle_k_q4k = Vec::new();
        for row in k_perm_f32.chunks(hidden) {
            oracle_k_q4k.extend(reference::gguf_quant::quantize(GgufFormat::Q4K, row, weighted.then_some(k_im_w.as_slice())).unwrap());
        }
        for threads in [1usize, 4] {
            let capped = MaxSlabSource::new(&src, hd);
            let out_p = work.join(format!("llama_q4k_{weighted}_{threads}.gguf"));
            quantize(
                &capped,
                &out_p,
                QuantType::Q4K,
                &QuantizeOptions { threads, imatrix: im_opt.clone(), ..Default::default() },
            )
            .unwrap();
            assert_eq!(capped.count("blk.0.attn_q.weight"), heads);
            assert_eq!(capped.count("blk.0.attn_k.weight"), kv_heads);
            assert_eq!(read_gguf_tensor_raw(&out_p, "blk.0.attn_q.weight"), oracle_q_q4k);
            assert_eq!(read_gguf_tensor_raw(&out_p, "blk.0.attn_k.weight"), oracle_k_q4k);
        }
    }
    let capped_nv = MaxSlabSource::new(&src, hd);
    let out_nv = work.join("llama_nvfp4.gguf");
    quantize(&capped_nv, &out_nv, QuantType::NVFP4, &QuantizeOptions { threads: 4, ..Default::default() }).unwrap();
    assert_eq!(capped_nv.count("blk.0.attn_q.weight"), 2 * heads, "NVFP4 two-pass must emit 2*heads slabs for Q");
    assert_eq!(capped_nv.count("blk.0.attn_k.weight"), 2 * kv_heads, "NVFP4 two-pass must emit 2*kv_heads slabs for K");
    for (base, nrows, perm_f32) in [
        ("blk.0.attn_q", heads * hd, &q_perm_f32),
        ("blk.0.attn_k", kv_heads * hd, &k_perm_f32),
    ] {
        let mut amax = 0.0f32;
        for &v in perm_f32 {
            assert!(v.is_finite());
            amax = amax.max(v.abs());
        }
        let scale = reference::gguf_quant::nvfp4_slice_scale(amax);
        let mut oracle_nv = vec![0u8; nrows * (hidden / 64) * 36];
        for (row, dst) in perm_f32.chunks(hidden).zip(oracle_nv.chunks_mut((hidden / 64) * 36)) {
            reference::gguf_quant::encode_nvfp4_scaled(row, scale, dst).unwrap();
        }
        assert_eq!(read_gguf_tensor_raw(&out_nv, &format!("{base}.scale")), scale.to_le_bytes());
        assert_eq!(read_gguf_tensor_raw(&out_nv, &format!("{base}.weight")), oracle_nv);
    }

    // 4. Cross-expert 3-D MoE (ExpertStack2D + ExpertSlice3D) Q4_K weighted + NVFP4 parity.
    verify_moe_and_hybrid_transforms(&work);

    // 5. Mistral4 KvB (value = true & false) + glm_loop Direct + UnstackedExperts (dense + MXFP8).
    verify_kvb_and_glm_loop_parity(&work);

    assert_eq!(
        rustymetal::weight_file_mappings_created(),
        m0,
        "all parity checks must run with zero mmap mappings"
    );
}

fn verify_moe_and_hybrid_transforms(work: &Path) {
    // Qwen3.5 hybrid MoE exercises SsmOut, SsmStacked (qkv_gate = true & false), and ExpertSlice3D!
    let dir = work.join("qwen35_moe");
    std::fs::create_dir_all(&dir).unwrap();
    write_qwen_tok(&dir);
    let (h, inter, moe_i, n_exp, hk, dk, hv, dv, conv, vocab) = (256usize, 256, 64, 2, 2, 32, 4, 32, 4, 704);
    let qk = 2 * hk * dk;
    let v_dim = hv * dv;
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3_5MoeForCausalLM"],"model_type":"qwen3_5_moe","vocab_size":{vocab},"hidden_size":{h},"intermediate_size":{inter},"moe_intermediate_size":{moe_i},"shared_expert_intermediate_size":{moe_i},"num_experts":{n_exp},"num_experts_per_tok":1,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"layer_types":["linear_attention"],"linear_num_key_heads":{hk},"linear_key_head_dim":{dk},"linear_num_value_heads":{hv},"linear_value_head_dim":{dv},"linear_conv_kernel_dim":{conv},"partial_rotary_factor":0.25}}"#
        ),
    )
    .unwrap();
    let qkv_vals = synth_vals((qk + v_dim) * h, 41, 0.5);
    let z_vals = synth_vals(v_dim * h, 42, 0.5);
    let b_vals = synth_vals(hv * h, 43, 0.5);
    let a_vals = synth_vals(hv * h, 44, 0.5);
    let ssm_out_vals = synth_vals(h * v_dim, 45, 0.5);
    // Distinct per-expert magnitudes (0.35 vs 2.75) so NVFP4 companion scales differ sharply.
    let mut exp_gu_vals = synth_vals(2 * moe_i * h, 46, 0.35);
    exp_gu_vals.extend(synth_vals(2 * moe_i * h, 146, 2.75));
    let exp_dn_vals = synth_vals(n_exp * h * moe_i, 47, 0.6);
    let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight", vec![vocab, h], synth_vals(vocab * h, 50, 0.4)),
        ("model.norm.weight", vec![h], synth_vals(h, 51, 0.4)),
        ("model.layers.0.input_layernorm.weight", vec![h], synth_vals(h, 52, 0.4)),
        ("model.layers.0.post_attention_layernorm.weight", vec![h], synth_vals(h, 53, 0.4)),
        ("model.layers.0.linear_attn.in_proj_qkv.weight", vec![qk + v_dim, h], qkv_vals.clone()),
        ("model.layers.0.linear_attn.in_proj_z.weight", vec![v_dim, h], z_vals.clone()),
        ("model.layers.0.linear_attn.in_proj_b.weight", vec![hv, h], b_vals.clone()),
        ("model.layers.0.linear_attn.in_proj_a.weight", vec![hv, h], a_vals.clone()),
        ("model.layers.0.linear_attn.conv1d.weight", vec![qk + v_dim, 1, conv], synth_vals((qk + v_dim) * conv, 54, 0.4)),
        ("model.layers.0.linear_attn.dt_bias", vec![hv], synth_vals(hv, 55, 0.4)),
        ("model.layers.0.linear_attn.A_log", vec![hv], synth_vals(hv, 56, 0.4)),
        ("model.layers.0.linear_attn.norm.weight", vec![dv], synth_vals(dv, 57, 0.4)),
        ("model.layers.0.linear_attn.out_proj.weight", vec![h, v_dim], ssm_out_vals.clone()),
        ("model.layers.0.mlp.gate.weight", vec![n_exp, h], synth_vals(n_exp * h, 58, 0.4)),
        ("model.layers.0.mlp.experts.gate_up_proj", vec![n_exp, 2 * moe_i, h], exp_gu_vals.clone()),
        ("model.layers.0.mlp.experts.down_proj", vec![n_exp, h, moe_i], exp_dn_vals.clone()),
        ("model.layers.0.mlp.shared_expert_gate.weight", vec![1, h], synth_vals(h, 59, 0.4)),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", vec![moe_i, h], synth_vals(moe_i * h, 60, 0.4)),
        ("model.layers.0.mlp.shared_expert.up_proj.weight", vec![moe_i, h], synth_vals(moe_i * h, 61, 0.4)),
        ("model.layers.0.mlp.shared_expert.down_proj.weight", vec![h, moe_i], synth_vals(h * moe_i, 62, 0.4)),
    ];
    let specs: Vec<RawTensorSpec> = tensors
        .iter()
        .map(|(n, sh, _)| RawTensorSpec { name: (*n).into(), dtype: "BF16".into(), shape: sh.clone() })
        .collect();
    let mut w = ShardedSafetensorsWriter::create(&dir, specs, ShardedWriteOptions::default()).unwrap();
    for (n, _, v) in &tensors {
        w.write_tensor(n, &bf16_bytes(v)).unwrap();
    }
    w.finish().unwrap();

    let q35_opts = ConvertOptions {
        pre_tokenizer: Some("qwen35".into()),
        ..ConvertOptions::new(GgmlType::BF16)
    };
    let src = HfSource::open(&dir, &q35_opts).unwrap();
    // Forced multi-slab (slab_rows = 3) for SsmOut, SsmStacked (both), and ExpertSlice3D vs whole-tensor oracle!
    let tiled_of = |head: usize| -> usize {
        let r = hv / hk;
        (head % r) * hk + head / r
    };
    let check_stream_vs_oracle = |name: &str, oracle_f32: &[f32]| {
        let idx = src.tensors().iter().position(|t| t.name == name).unwrap();
        let mut got = Vec::new();
        let mut slabs = 0usize;
        src.visit_tensor_slabs(idx, 3, &mut |s| {
            slabs += 1;
            got.extend_from_slice(s);
            Ok(())
        })
        .unwrap();
        assert!(slabs > 1, "{name}: expected multiple slabs");
        assert_eq!(got, bf16_bytes(oracle_f32), "{name}: multi-slab mismatch");
    };
    // SsmOut column tiling oracle.
    let ssm_out_bf = bf16_roundtrip(&ssm_out_vals);
    let mut oracle_ssm_out = vec![0.0f32; h * v_dim];
    for r in 0..h {
        for head in 0..hv {
            let dh = tiled_of(head);
            oracle_ssm_out[r * v_dim + dh * dv..r * v_dim + (dh + 1) * dv]
                .copy_from_slice(&ssm_out_bf[r * v_dim + head * dv..r * v_dim + (head + 1) * dv]);
        }
    }
    check_stream_vs_oracle("blk.0.ssm_out.weight", &oracle_ssm_out);
    // SsmStacked (qkv_gate = true) oracle.
    let qkv_bf = bf16_roundtrip(&qkv_vals);
    let z_bf = bf16_roundtrip(&z_vals);
    let mut oracle_in = qkv_bf.clone();
    for head in 0..hv {
        let dh = tiled_of(head);
        for d in 0..dv {
            let sr = qk + head * dv + d;
            let dr = qk + dh * dv + d;
            oracle_in[dr * h..(dr + 1) * h].copy_from_slice(&qkv_bf[sr * h..(sr + 1) * h]);
        }
    }
    let mut z_tiled = z_bf.clone();
    for head in 0..hv {
        let dh = tiled_of(head);
        for d in 0..dv {
            let sr = head * dv + d;
            let dr = dh * dv + d;
            z_tiled[dr * h..(dr + 1) * h].copy_from_slice(&z_bf[sr * h..(sr + 1) * h]);
        }
    }
    oracle_in.extend_from_slice(&z_tiled);
    check_stream_vs_oracle("blk.0.attn_qkv_gate.weight", &oracle_in);
    // SsmStacked (qkv_gate = false: b + a) oracle.
    let b_bf = bf16_roundtrip(&b_vals);
    let a_bf = bf16_roundtrip(&a_vals);
    let mut oracle_ba = vec![0.0f32; 2 * hv * h];
    for head in 0..hv {
        let dh = tiled_of(head);
        oracle_ba[dh * h..(dh + 1) * h].copy_from_slice(&b_bf[head * h..(head + 1) * h]);
        oracle_ba[(hv + dh) * h..(hv + dh + 1) * h].copy_from_slice(&a_bf[head * h..(head + 1) * h]);
    }
    check_stream_vs_oracle("blk.0.ssm_beta_alpha.weight", &oracle_ba);

    // Per-expert imatrix-weighted Q4_K + NVFP4 on 3-D experts vs independent byte oracle.
    let exp_w: Vec<f32> = (0..n_exp * h).map(|i| 0.3 + ((i * 19) % 50) as f32 * 0.05).collect();
    let mut im_map = BTreeMap::new();
    im_map.insert(
        "blk.0.ffn_gate_exps.weight".to_string(),
        ImatrixEntry { in_sum2: exp_w.clone(), counts: vec![1; n_exp], in_sum: None },
    );
    let im = QuantImatrix {
        file_name: "moe.imatrix".into(),
        imatrix: Imatrix {
            format: ImatrixFormat::Gguf,
            entries: im_map,
            datasets: vec![],
            chunk_count: 1,
            chunk_size: 0,
        },
    };
    // Split inside every 64-row expert (19 rows/slab -> 4 slabs per expert) during real Q4_K + NVFP4 quantize!
    let capped_moe_q4k = MaxSlabSource::new(&src, 19);
    let out_q4k = work.join("moe_q4k.gguf");
    quantize(&capped_moe_q4k, &out_q4k, QuantType::Q4K, &QuantizeOptions { threads: 4, imatrix: Some(im), ..Default::default() }).unwrap();
    assert_eq!(capped_moe_q4k.count("blk.0.ffn_gate_exps.weight"), n_exp * moe_i.div_ceil(19));
    let gu_bf = bf16_roundtrip(&exp_gu_vals);
    let mut oracle_gate_q4k = Vec::new();
    for e in 0..n_exp {
        let base = e * 2 * moe_i * h;
        for r in 0..moe_i {
            let row = &gu_bf[base + r * h..base + (r + 1) * h];
            oracle_gate_q4k.extend(
                reference::gguf_quant::quantize(GgufFormat::Q4K, row, Some(&exp_w[e * h..(e + 1) * h])).unwrap(),
            );
        }
    }
    assert_eq!(read_gguf_tensor_raw(&out_q4k, "blk.0.ffn_gate_exps.weight"), oracle_gate_q4k);

    let capped_moe_nv = MaxSlabSource::new(&src, 19);
    let out_nv = work.join("moe_nvfp4.gguf");
    quantize(&capped_moe_nv, &out_nv, QuantType::NVFP4, &QuantizeOptions { threads: 4, ..Default::default() }).unwrap();
    assert_eq!(
        capped_moe_nv.count("blk.0.ffn_gate_exps.weight"),
        2 * n_exp * moe_i.div_ceil(19),
        "NVFP4 two-pass must split inside every expert"
    );
    let mut want_scale_vals = Vec::new();
    let mut want_scales = Vec::new();
    let mut want_nv = Vec::new();
    for e in 0..n_exp {
        let base = e * 2 * moe_i * h;
        let slice = &gu_bf[base..base + moe_i * h];
        let mut amax = 0.0f32;
        for &v in slice {
            assert!(v.is_finite());
            amax = amax.max(v.abs());
        }
        let sc = reference::gguf_quant::nvfp4_slice_scale(amax);
        want_scale_vals.push(sc);
        want_scales.extend_from_slice(&sc.to_le_bytes());
        let mut enc = vec![0u8; moe_i * (h / 64) * 36];
        for (row, dst) in slice.chunks(h).zip(enc.chunks_mut((h / 64) * 36)) {
            reference::gguf_quant::encode_nvfp4_scaled(row, sc, dst).unwrap();
        }
        want_nv.extend_from_slice(&enc);
    }
    assert_ne!(want_scale_vals[0], want_scale_vals[1], "experts must have distinct NVFP4 scales");
    assert_eq!(read_gguf_tensor_raw(&out_nv, "blk.0.ffn_gate_exps.scale"), want_scales);
    assert_eq!(read_gguf_tensor_raw(&out_nv, "blk.0.ffn_gate_exps.weight"), want_nv);
}

fn verify_kvb_and_glm_loop_parity(work: &Path) {
    // 1. Mistral4 KvB (value = false transpose & value = true slice) multi-slab parity.
    let m4 = work.join("mistral4");
    std::fs::create_dir_all(&m4).unwrap();
    write_qwen_tok(&m4);
    let (h, inter, moe_i, heads, nope, rope, v, c, n_exp, vocab) = (32usize, 32, 16, 2, 8, 8, 8, 16, 2, 704);
    std::fs::write(
        m4.join("config.json"),
        format!(
            r#"{{"model_type":"mistral4","vocab_size":{vocab},"hidden_size":{h},"intermediate_size":{inter},"moe_intermediate_size":{moe_i},"num_hidden_layers":1,"num_attention_heads":{heads},"qk_nope_head_dim":{nope},"qk_rope_head_dim":{rope},"v_head_dim":{v},"kv_lora_rank":{c},"n_routed_experts":{n_exp},"num_experts_per_tok":1,"max_position_embeddings":128,"rms_norm_eps":1e-5,"rope_parameters":{{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32}}}}"#
        ),
    )
    .unwrap();
    let kvb_vals = synth_vals(heads * (nope + v) * c, 71, 0.7);
    let m4_tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight", vec![vocab, h], synth_vals(vocab * h, 72, 0.4)),
        ("model.norm.weight", vec![h], synth_vals(h, 73, 0.4)),
        ("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", vec![c + rope, h], synth_vals((c + rope) * h, 74, 0.4)),
        ("model.layers.0.self_attn.kv_b_proj.weight", vec![heads * (nope + v), c], kvb_vals.clone()),
    ];
    let m4_specs: Vec<RawTensorSpec> = m4_tensors
        .iter()
        .map(|(n, sh, _)| RawTensorSpec { name: (*n).into(), dtype: "BF16".into(), shape: sh.clone() })
        .collect();
    let mut mw = ShardedSafetensorsWriter::create(&m4, m4_specs, ShardedWriteOptions::default()).unwrap();
    for (n, _, vals) in &m4_tensors {
        mw.write_tensor(n, &bf16_bytes(vals)).unwrap();
    }
    mw.finish().unwrap();

    let m4_opts = ConvertOptions {
        pre_tokenizer: Some("qwen2".into()),
        ..ConvertOptions::new(GgmlType::BF16)
    };
    let src = HfSource::open(&m4, &m4_opts).unwrap();
    let kvb_bf = bf16_roundtrip(&kvb_vals);
    let per = nope + v;
    let mut oracle_k = Vec::new();
    let mut oracle_v = Vec::new();
    for hd_i in 0..heads {
        let base = hd_i * per * c;
        for j in 0..c {
            oracle_k.extend((0..nope).map(|r| kvb_bf[base + r * c + j]));
        }
        oracle_v.extend_from_slice(&kvb_bf[base + nope * c..base + per * c]);
    }
    for (name, oracle) in [("blk.0.attn_k_b.weight", &oracle_k), ("blk.0.attn_v_b.weight", &oracle_v)] {
        let idx = src.tensors().iter().position(|t| t.name == name).unwrap();
        let mut got = Vec::new();
        src.visit_tensor_slabs(idx, 3, &mut |s| {
            got.extend_from_slice(s);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, bf16_bytes(oracle), "Mistral4 {name} multi-slab mismatch");
    }

    // 2. glm_loop Direct + UnstackedExperts (MXFP8) streaming conversion parity.
    let glm = work.join("glm_loop");
    std::fs::create_dir_all(&glm).unwrap();
    let (vh, hh, ii, mi, nl, nh) = (16usize, 32, 32, 32, 2, 2);
    std::fs::write(
        glm.join("config.json"),
        format!(
            r#"{{"model_type":"glm_loop","vocab_size":{vh},"hidden_size":{hh},"intermediate_size":{ii},"moe_intermediate_size":{mi},"num_hidden_layers":{nl},"num_attention_heads":{nh},"q_lora_rank":16,"kv_lora_rank":16,"qk_nope_head_dim":8,"qk_rope_head_dim":8,"v_head_dim":8,"first_k_dense_replace":1,"n_routed_experts":2,"num_experts_per_tok":1,"n_shared_experts":1,"n_group":1,"topk_group":1,"routed_scaling_factor":1.0,"norm_topk_prob":true,"rms_norm_eps":1e-5,"rope_theta":10000.0,"index_n_heads":2,"index_head_dim":16,"index_rope_dim":8,"index_topk":4,"index_kpool":1,"indexer_types":["full","full"],"hc_mult":1,"loop_start":0,"loop_end":2,"loop_cycles":2,"loop_swa_window":128}}"#
        ),
    )
    .unwrap();
    let bf_zero = |n: usize| vec![0u8; n * 2];
    let q_bytes: Vec<u8> = (0..mi * hh).map(|i| ((i * 7 + 3) % 120) as u8).collect();
    let s_bytes: Vec<u8> = (0..mi * (hh / 32)).map(|i| 125u8 + (i % 4) as u8).collect();
    let raw_list: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), "BF16", vec![vh, hh], bf_zero(vh * hh)),
        ("model.norm.weight".into(), "BF16", vec![hh], bf_zero(hh)),
        ("lm_head.weight".into(), "BF16", vec![vh, hh], bf_zero(vh * hh)),
        ("model.loop_region_gate_1_0.weight".into(), "BF16", vec![1, hh], bf_zero(hh)),
        ("model.loop_region_gate_1_0.bias".into(), "BF16", vec![1], bf_zero(1)),
        ("model.loop_region_gate_1_1.weight".into(), "BF16", vec![1, hh], bf_zero(hh)),
        ("model.loop_region_gate_1_1.bias".into(), "BF16", vec![1], bf_zero(1)),
        ("model.layers.0.input_layernorm.weight".into(), "BF16", vec![hh], bf_zero(hh)),
        ("model.layers.0.post_attention_layernorm.weight".into(), "BF16", vec![hh], bf_zero(hh)),
        ("model.layers.0.self_attn.q_a_proj.weight".into(), "BF16", vec![16, hh], bf_zero(16 * hh)),
        ("model.layers.0.self_attn.q_a_layernorm.weight".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.0.self_attn.q_b_proj.weight".into(), "BF16", vec![nh * 16, 16], bf_zero(nh * 16 * 16)),
        ("model.layers.0.self_attn.kv_a_proj_with_mqa.weight".into(), "BF16", vec![24, hh], bf_zero(24 * hh)),
        ("model.layers.0.self_attn.kv_a_layernorm.weight".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.0.self_attn.kv_b_proj.weight".into(), "BF16", vec![nh * 16, 16], bf_zero(nh * 16 * 16)),
        ("model.layers.0.self_attn.o_proj.weight".into(), "BF16", vec![hh, nh * 8], bf_zero(hh * nh * 8)),
        ("model.layers.0.self_attn.indexer.wq_b.weight".into(), "BF16", vec![32, 16], bf_zero(32 * 16)),
        ("model.layers.0.self_attn.indexer.wk.weight".into(), "BF16", vec![16, hh], bf_zero(16 * hh)),
        ("model.layers.0.self_attn.indexer.k_norm.weight".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.0.self_attn.indexer.k_norm.bias".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.0.self_attn.indexer.weights_proj.weight".into(), "BF16", vec![2, hh], bf_zero(2 * hh)),
        ("model.layers.0.mlp.gate_proj.weight".into(), "BF16", vec![ii, hh], bf_zero(ii * hh)),
        ("model.layers.0.mlp.up_proj.weight".into(), "BF16", vec![ii, hh], bf_zero(ii * hh)),
        ("model.layers.0.mlp.down_proj.weight".into(), "BF16", vec![hh, ii], bf_zero(hh * ii)),
        ("model.layers.1.input_layernorm.weight".into(), "BF16", vec![hh], bf_zero(hh)),
        ("model.layers.1.post_attention_layernorm.weight".into(), "BF16", vec![hh], bf_zero(hh)),
        ("model.layers.1.self_attn.q_a_proj.weight".into(), "BF16", vec![16, hh], bf_zero(16 * hh)),
        ("model.layers.1.self_attn.q_a_layernorm.weight".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.1.self_attn.q_b_proj.weight".into(), "BF16", vec![nh * 16, 16], bf_zero(nh * 16 * 16)),
        ("model.layers.1.self_attn.kv_a_proj_with_mqa.weight".into(), "BF16", vec![24, hh], bf_zero(24 * hh)),
        ("model.layers.1.self_attn.kv_a_layernorm.weight".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.1.self_attn.kv_b_proj.weight".into(), "BF16", vec![nh * 16, 16], bf_zero(nh * 16 * 16)),
        ("model.layers.1.self_attn.o_proj.weight".into(), "BF16", vec![hh, nh * 8], bf_zero(hh * nh * 8)),
        ("model.layers.1.self_attn.indexer.wq_b.weight".into(), "BF16", vec![32, 16], bf_zero(32 * 16)),
        ("model.layers.1.self_attn.indexer.wk.weight".into(), "BF16", vec![16, hh], bf_zero(16 * hh)),
        ("model.layers.1.self_attn.indexer.k_norm.weight".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.1.self_attn.indexer.k_norm.bias".into(), "BF16", vec![16], bf_zero(16)),
        ("model.layers.1.self_attn.indexer.weights_proj.weight".into(), "BF16", vec![2, hh], bf_zero(2 * hh)),
        ("model.layers.1.mlp.gate.weight".into(), "BF16", vec![2, hh], bf_zero(2 * hh)),
        ("model.layers.1.mlp.gate.e_score_correction_bias".into(), "F32", vec![2], vec![0u8; 8]),
        ("model.layers.1.mlp.shared_experts.gate_proj.weight".into(), "BF16", vec![mi, hh], bf_zero(mi * hh)),
        ("model.layers.1.mlp.shared_experts.up_proj.weight".into(), "BF16", vec![mi, hh], bf_zero(mi * hh)),
        ("model.layers.1.mlp.shared_experts.down_proj.weight".into(), "BF16", vec![hh, mi], bf_zero(hh * mi)),
        ("model.layers.1.mlp.experts.0.gate_proj.weight".into(), "F8_E4M3", vec![mi, hh], q_bytes.clone()),
        ("model.layers.1.mlp.experts.0.gate_proj.weight_scale_inv".into(), "U8", vec![mi, hh / 32], s_bytes.clone()),
        ("model.layers.1.mlp.experts.1.gate_proj.weight".into(), "F8_E4M3", vec![mi, hh], q_bytes.clone()),
        ("model.layers.1.mlp.experts.1.gate_proj.weight_scale_inv".into(), "U8", vec![mi, hh / 32], s_bytes.clone()),
        ("model.layers.1.mlp.experts.0.up_proj.weight".into(), "BF16", vec![mi, hh], bf_zero(mi * hh)),
        ("model.layers.1.mlp.experts.1.up_proj.weight".into(), "BF16", vec![mi, hh], bf_zero(mi * hh)),
        ("model.layers.1.mlp.experts.0.down_proj.weight".into(), "BF16", vec![hh, mi], bf_zero(hh * mi)),
        ("model.layers.1.mlp.experts.1.down_proj.weight".into(), "BF16", vec![hh, mi], bf_zero(hh * mi)),
    ];
    let refs: Vec<(&str, &str, &[usize], &[u8])> = raw_list
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice()))
        .collect();
    let st_bytes = encode_raw_safetensors(&refs, &[]).unwrap();
    std::fs::write(glm.join("model.safetensors"), st_bytes).unwrap();
    let out_glm = work.join("glm_out.gguf");
    convert_hf_dir(&glm, &out_glm, &ConvertOptions::new(GgmlType::F32)).unwrap();
    let got_exps = read_gguf_tensor_raw(&out_glm, "blk.1.ffn_gate_exps.weight");
    let mut oracle_exps = Vec::with_capacity(2 * mi * hh * 4);
    for _ in 0..2 {
        for r in 0..mi {
            let eb = s_bytes[r];
            for j in 0..hh {
                let qf = reference::fp::f8_e4m3_to_f32(q_bytes[r * hh + j]);
                let v = reference::ops::mul(qf, f32::from_bits(u32::from(eb) << 23));
                oracle_exps.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    assert_eq!(got_exps, oracle_exps, "glm_loop MXFP8 expert streaming parity mismatch");
}
