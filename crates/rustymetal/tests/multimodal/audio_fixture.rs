//! Synthetic audio and vision projectors, decoder, and HTTP helpers shared with the served Exact test.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, dead_code)] // The unit and integration suites use different subsets.

use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;

pub(crate) fn det_vec(n: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..n).map(|k| (((k as f32) * 0.173 + seed).sin()) * scale).collect()
}

pub(crate) fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

pub(crate) fn pack_f32(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub(crate) fn pack_f16(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&x| reference::fp::f32_to_f16(x).to_le_bytes()).collect()
}

pub(crate) fn pack_bf16(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn pack_q8_0(vals: &[f32]) -> Vec<u8> {
    assert!(vals.len().is_multiple_of(32));
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for blk in vals.as_chunks::<32>().0 {
        let mut amax = 0.0f32;
        for &v in blk { amax = amax.max(v.abs()); }
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        let f16_bits = reference::fp::f32_to_f16(scale);
        let eff_scale = reference::fp::f16_to_f32(f16_bits);
        out.extend_from_slice(&f16_bits.to_le_bytes());
        for &v in blk {
            let q = if eff_scale > 0.0 { (v / eff_scale).round().clamp(-127.0, 127.0) as i8 } else { 0i8 };
            out.push(q as u8);
        }
    }
    out
}

pub(crate) fn b64_bytes(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        for s in [18, 12, 6, 0] { out.push(LUT[((n >> s) & 63) as usize] as char); }
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub(crate) struct AudioFixtureOpts {
    pub(crate) n_embd: usize,
    pub(crate) n_head: usize,
    pub(crate) n_ff: usize,
    pub(crate) proj_dim: usize,
    pub(crate) n_window: usize,
    pub(crate) stack_factor: usize,
    pub(crate) conv_ty: GgmlType,
    pub(crate) lin_ty: GgmlType,
    pub(crate) with_pos_embd: bool,
    pub(crate) with_k_bias: bool,
    pub(crate) mlp_proj: bool,
    pub(crate) use_gelu_erf: bool,
}

pub(crate) fn write_audio_gguf(path: &Path, o: &AudioFixtureOpts, extra_md: Vec<(String, Value)>) {
    write_audio_gguf_pos_rows(path, o, 1500, extra_md);
}

pub(crate) fn write_audio_gguf_pos_rows(path: &Path, o: &AudioFixtureOpts, pos_rows: usize, extra_md: Vec<(String, Value)>) {
    let pack = |ty: GgmlType, vals: &[f32]| -> Vec<u8> {
        match ty {
            GgmlType::F32 => pack_f32(vals),
            GgmlType::F16 => pack_f16(vals),
            GgmlType::BF16 => pack_bf16(vals),
            GgmlType::Q8_0 => pack_q8_0(vals),
            _ => unreachable!("unsupported test type"),
        }
    };
    let (e, ff, pdim) = (o.n_embd, o.n_ff, o.proj_dim);
    let mut ts: Vec<(String, GgmlType, Vec<usize>, Vec<u8>)> = vec![
        // ggml dims are innermost-first: [3, C_in, C_out] -> TensorInfo::shape() == [C_out, C_in, 3]
        ("a.conv1d.0.weight".into(), o.conv_ty, vec![3, 128, e], pack(o.conv_ty, &det_vec(e * 128 * 3, 0.1, 0.08))),
        ("a.conv1d.0.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 0.2, 0.05))),
        ("a.conv1d.1.weight".into(), o.conv_ty, vec![3, e, e], pack(o.conv_ty, &det_vec(e * e * 3, 0.3, 0.08))),
        ("a.conv1d.1.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 0.4, 0.05))),
    ];
    if o.with_pos_embd {
        ts.push(("a.position_embd.weight".into(), GgmlType::F32, vec![e, pos_rows], pack_f32(&det_vec(pos_rows * e, 0.5, 0.1))));
    }
    ts.extend([
        ("a.blk.0.ln1.weight".into(), GgmlType::F32, vec![e], pack_f32(&vec![1.0; e])),
        ("a.blk.0.ln1.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 0.6, 0.02))),
        ("a.blk.0.attn_q.weight".into(), o.lin_ty, vec![e, e], pack(o.lin_ty, &det_vec(e * e, 0.7, 0.1))),
        ("a.blk.0.attn_q.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 0.8, 0.02))),
        ("a.blk.0.attn_k.weight".into(), o.lin_ty, vec![e, e], pack(o.lin_ty, &det_vec(e * e, 0.9, 0.1))),
    ]);
    if o.with_k_bias {
        ts.push(("a.blk.0.attn_k.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 0.95, 0.02))));
    }
    ts.extend([
        ("a.blk.0.attn_v.weight".into(), o.lin_ty, vec![e, e], pack(o.lin_ty, &det_vec(e * e, 1.0, 0.1))),
        ("a.blk.0.attn_v.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 1.1, 0.02))),
        ("a.blk.0.attn_out.weight".into(), o.lin_ty, vec![e, e], pack(o.lin_ty, &det_vec(e * e, 1.2, 0.1))),
        ("a.blk.0.attn_out.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 1.3, 0.02))),
        ("a.blk.0.ln2.weight".into(), GgmlType::F32, vec![e], pack_f32(&vec![1.0; e])),
        ("a.blk.0.ln2.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 1.4, 0.02))),
        ("a.blk.0.ffn_up.weight".into(), o.lin_ty, vec![e, ff], pack(o.lin_ty, &det_vec(e * ff, 1.5, 0.1))),
        ("a.blk.0.ffn_up.bias".into(), GgmlType::F32, vec![ff], pack_f32(&det_vec(ff, 1.6, 0.02))),
        ("a.blk.0.ffn_down.weight".into(), o.lin_ty, vec![ff, e], pack(o.lin_ty, &det_vec(ff * e, 1.7, 0.1))),
        ("a.blk.0.ffn_down.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 1.8, 0.02))),
        ("a.post_ln.weight".into(), GgmlType::F32, vec![e], pack_f32(&vec![1.0; e])),
        ("a.post_ln.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 1.9, 0.02))),
    ]);
    if o.mlp_proj {
        ts.extend([
            ("mm.a.mlp.0.weight".into(), o.lin_ty, vec![e, e], pack(o.lin_ty, &det_vec(e * e, 2.0, 0.1))),
            ("mm.a.mlp.0.bias".into(), GgmlType::F32, vec![e], pack_f32(&det_vec(e, 2.1, 0.02))),
            ("mm.a.mlp.2.weight".into(), o.lin_ty, vec![e, pdim], pack(o.lin_ty, &det_vec(e * pdim, 2.2, 0.1))),
            ("mm.a.mlp.2.bias".into(), GgmlType::F32, vec![pdim], pack_f32(&det_vec(pdim, 2.3, 0.02))),
        ]);
    } else {
        ts.extend([
            ("mm.a.0.weight".into(), o.lin_ty, vec![e, pdim], pack(o.lin_ty, &det_vec(e * pdim, 2.0, 0.1))),
            ("mm.a.0.bias".into(), GgmlType::F32, vec![pdim], pack_f32(&det_vec(pdim, 2.1, 0.02))),
        ]);
    }

    let mut md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("general.basename".into(), Value::String("jina-embeddings-v5.1-omni-small-retrieval-audio".into())),
        ("clip.has_audio_encoder".into(), Value::Bool(true)),
        ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
        ("clip.audio.embedding_length".into(), Value::U32(e as u32)),
        ("clip.audio.attention.head_count".into(), Value::U32(o.n_head as u32)),
        ("clip.audio.feed_forward_length".into(), Value::U32(ff as u32)),
        ("clip.audio.block_count".into(), Value::U32(1)),
        ("clip.audio.projection_dim".into(), Value::U32(pdim as u32)),
        ("clip.audio.num_mel_bins".into(), Value::U32(128)),
        ("clip.audio.n_window".into(), Value::U32(o.n_window as u32)),
        ("clip.audio.stack_factor".into(), Value::U32(o.stack_factor as u32)),
        ("clip.audio.attention.layer_norm_epsilon".into(), Value::F32(1e-5)),
    ];
    if o.use_gelu_erf {
        md.push(("clip.use_gelu_erf".into(), Value::Bool(true)));
    } else {
        md.push(("clip.use_gelu".into(), Value::Bool(true)));
    }
    for (k, v) in extra_md {
        if let Some(pos) = md.iter().position(|(ek, _)| ek == &k) {
            md[pos].1 = v;
        } else {
            md.push((k, v));
        }
    }
    let specs: Vec<TensorSpec> = ts.iter().map(|(n, ty, d, _)| TensorSpec { name: n.clone(), ty: *ty, dims: d.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, _, _, bytes) in &ts {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

pub(super) fn tiny_causal_weight_map(dev: Device) -> HashMap<String, Array> {
    let (v, d, inter) = (32usize, 16usize, 32usize);
    let mut map = HashMap::new();
    let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
    map.insert("model.embed_tokens.weight".into(), arr(det_vec(v * d, 0.1, 0.3), &[v, d]));
    map.insert("model.norm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    for (k, s) in [("q", 0.2), ("k", 0.3), ("v", 0.4), ("o", 0.5)] {
        map.insert(format!("model.layers.0.self_attn.{k}_proj.weight"), arr(det_vec(d * d, s, 0.2), &[d, d]));
    }
    map.insert("model.layers.0.mlp.gate_proj.weight".into(), arr(det_vec(inter * d, 0.6, 0.2), &[inter, d]));
    map.insert("model.layers.0.mlp.up_proj.weight".into(), arr(det_vec(inter * d, 0.7, 0.2), &[inter, d]));
    map.insert("model.layers.0.mlp.down_proj.weight".into(), arr(det_vec(d * inter, 0.8, 0.2), &[d, inter]));
    map
}

pub(crate) fn build_tiny_causal(dev: Device, max_pos: Option<usize>) -> LlamaModel {
    let cfg = Config {
        hidden_size: 16, num_layers: 1, num_heads: 2, num_kv_heads: 2, head_dim: 8,
        intermediate_size: 32, vocab_size: 32, rms_norm_eps: 1e-6, rope_theta: 1_000_000.0,
        rope_scaling: rustymetal::rope::Scaling::None, tie_word_embeddings: Some(true),
        quantization: None, moe: None, hybrid: None, language_model_prefix: false,
        layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(tiny_causal_weight_map(dev)), dev).unwrap();
    m.max_position_embeddings = max_pos;
    m
}

pub(crate) fn write_tiny_vis_gguf(path: &Path, proj_dim: usize) {
    let (e, heads, ff, p, side) = (16usize, 2usize, 32usize, 4usize, 2usize);
    let ts: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("v.patch_embd.weight", vec![p, p, 3, e], det_vec(p * p * 3 * e, 0.1, 0.15)),
        ("v.patch_embd.bias", vec![e], det_vec(e, 0.2, 0.1)),
        ("v.position_embd.weight", vec![e, side * side], det_vec(e * side * side, 0.3, 0.2)),
        ("v.blk.0.ln1.weight", vec![e], vec![1.0; e]),
        ("v.blk.0.ln1.bias", vec![e], det_vec(e, 0.4, 0.05)),
        ("v.blk.0.attn_qkv.weight", vec![e, 3 * e], det_vec(e * 3 * e, 0.5, 0.15)),
        ("v.blk.0.attn_qkv.bias", vec![3 * e], det_vec(3 * e, 0.6, 0.05)),
        ("v.blk.0.attn_out.weight", vec![e, e], det_vec(e * e, 0.7, 0.15)),
        ("v.blk.0.attn_out.bias", vec![e], det_vec(e, 0.8, 0.05)),
        ("v.blk.0.ln2.weight", vec![e], vec![1.0; e]),
        ("v.blk.0.ln2.bias", vec![e], det_vec(e, 0.9, 0.05)),
        ("v.blk.0.ffn_up.weight", vec![e, ff], det_vec(e * ff, 1.0, 0.15)),
        ("v.blk.0.ffn_up.bias", vec![ff], det_vec(ff, 1.1, 0.05)),
        ("v.blk.0.ffn_down.weight", vec![ff, e], det_vec(ff * e, 1.2, 0.15)),
        ("v.blk.0.ffn_down.bias", vec![e], det_vec(e, 1.3, 0.05)),
        ("v.post_ln.weight", vec![e], vec![1.0; e]),
        ("v.post_ln.bias", vec![e], det_vec(e, 1.4, 0.05)),
        ("mm.0.weight", vec![4 * e, 4 * e], det_vec(4 * e * 4 * e, 1.5, 0.15)),
        ("mm.0.bias", vec![4 * e], det_vec(4 * e, 1.6, 0.05)),
        ("mm.2.weight", vec![4 * e, proj_dim], det_vec(4 * e * proj_dim, 1.7, 0.15)),
        ("mm.2.bias", vec![proj_dim], det_vec(proj_dim, 1.8, 0.05)),
    ];
    let md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.vision.projector_type".into(), Value::String("qwen3vl_merger".into())),
        ("clip.vision.patch_size".into(), Value::U32(p as u32)),
        ("clip.vision.embedding_length".into(), Value::U32(e as u32)),
        ("clip.vision.feed_forward_length".into(), Value::U32(ff as u32)),
        ("clip.vision.block_count".into(), Value::U32(1)),
        ("clip.vision.attention.head_count".into(), Value::U32(heads as u32)),
        ("clip.vision.projection_dim".into(), Value::U32(proj_dim as u32)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-6)),
        ("clip.vision.image_mean".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.image_std".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.spatial_merge_size".into(), Value::U32(2)),
        ("clip.vision.image_min_pixels".into(), Value::U32(4 * 64)),
        ("clip.vision.image_max_pixels".into(), Value::U32(16 * 64)),
        ("clip.use_gelu_erf".into(), Value::Bool(true)),
    ];
    let specs: Vec<TensorSpec> = ts.iter().map(|(n, d, _)| TensorSpec { name: (*n).into(), ty: GgmlType::F32, dims: d.clone() }).collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, _, vals) in &ts { w.write_tensor(&pack_f32(vals)).unwrap(); }
    w.finish().unwrap();
}

pub(crate) fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let status = resp.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|c| c.parse::<u16>().ok()).unwrap_or(0);
    (status, resp.split_once("\r\n\r\n").map_or("", |(_, b)| b).to_string())
}

const CHAT_OMNI_TOK_JSON: &str = r###"{
  "version": "1.0",
  "added_tokens": [
    { "id": 10, "content": "<|vision_start|>", "special": true },
    { "id": 11, "content": "<|image_pad|>", "special": true },
    { "id": 12, "content": "<|vision_end|>", "special": true },
    { "id": 13, "content": "<|audio_bos|>", "special": true },
    { "id": 14, "content": "<|AUDIO|>", "special": true },
    { "id": 15, "content": "<|audio_eos|>", "special": true },
    { "id": 30, "content": "<|im_start|>", "special": true },
    { "id": 31, "content": "<|im_end|>", "special": true }
  ],
  "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
  "pre_tokenizer": { "type": "BertPreTokenizer" },
  "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
      "hello": 4, "audio": 5, "world": 6, "user": 7, "assistant": 8, "system": 9,
      "<|vision_start|>": 10, "<|image_pad|>": 11, "<|vision_end|>": 12,
      "<|audio_bos|>": 13, "<|AUDIO|>": 14, "<|audio_eos|>": 15,
      "listen": 16, "describe": 17, "more": 18, "next": 19, "yes": 20, "no": 21,
      "alpha": 22, "beta": 23, "gamma": 24, "delta": 25, "one": 26, "two": 27, "three": 28, "four": 29,
      "<|im_start|>": 30, "<|im_end|>": 31
    }
  }
}"###;

pub(crate) fn build_chat_omni_tokenizer() -> Tokenizer {
    Tokenizer::from_json(&rustymetal::json::parse(CHAT_OMNI_TOK_JSON).unwrap()).unwrap()
}

pub(super) fn encode_24bit_bmp(w: u32, h: u32) -> Vec<u8> {
    let row_bytes = (w * 3) as usize;
    let pad = (4 - (row_bytes % 4)) % 4;
    let file_size = 54 + (row_bytes + pad) * h as usize;
    let mut b = Vec::with_capacity(file_size);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&(file_size as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0u8; 24]);
    for y in 0..h {
        for x in 0..w {
            b.extend_from_slice(&[((x * 17) & 255) as u8, ((y * 23) & 255) as u8, 120]);
        }
        b.resize(b.len() + pad, 0);
    }
    b
}

/// Valid RIFF/WAVE header whose IEEE F32 samples are `sample` (e.g. `f32::NAN`):
/// `plan_wav` succeeds with 0 PCM allocation; `decode_wav_mono_16k` rejects sample 0 as non-finite.
pub(super) fn encode_f32_wav_16k(n_samples: usize, sample: f32) -> Vec<u8> {
    let data_bytes = n_samples * 4;
    let riff_size = 36u32.saturating_add(data_bytes as u32);
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float 32-bit
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&16_000u32.to_le_bytes());
    out.extend_from_slice(&(16_000u32 * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for _ in 0..n_samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

pub(super) fn default_audio_opts() -> AudioFixtureOpts {
    AudioFixtureOpts {
        n_embd: 16,
        n_head: 2,
        n_ff: 32,
        proj_dim: 16,
        n_window: 100,
        stack_factor: 2,
        conv_ty: GgmlType::F32,
        lin_ty: GgmlType::F32,
        with_pos_embd: false,
        with_k_bias: false,
        mlp_proj: true,
        use_gelu_erf: true,
    }
}
