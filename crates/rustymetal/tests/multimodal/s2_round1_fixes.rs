#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Round 1 fix regressions for `mmproj-multimodal-s2`:
//! - Request-wide `MAX_VIDEO_FRAMES` (32) & combined media-frame caps across multi-part / batched /
//!   mixed requests, plus encoder HTTP `413` pre-decode refusal on `/v1/embeddings` & `/api/embed`.
//! - Host admission alignment: Gemma 4 refuses `Qwen3Vl` attach; `Qwen4` refuses multimodal
//!   `/v1/embeddings` strictly before ViT encode.
//! - Independent legacy-graph `D=72` two-kernel `Qwen4` `Exact` `0-ULP` oracle, `D=64`/`D=128`
//!   `t1_flash_attn` dispatch verification, and `D=72` `Fast` vs T2 `flash::encode_gpu` bit parity.
//! - Multi-frame `video_frames` materialization with distinct frame grids (`0-ULP` per slice 0..N)
//!   and multi-frame HTTP `/v1/embeddings` `0-ULP` parity on both causal and EuroBERT hosts.

use crate::tmp_path::TmpPath;
use crate::{KernelProfileGuard, PROFILE_LOCK};
use rustymetal::bert::{BertArch, BertConfig, BertModel, GeluKind, Pooling};
use rustymetal::embed::{
    EmbedOptions, EmbedPooling, MediaSpan, check_causal_embed_inputs_supported, concat_frame_embeds,
    embed_inputs_embeds, expand_vision_placeholders,
};
use rustymetal::encoder::EncoderModel;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::image::RgbImage;
use rustymetal::json::parse;
use rustymetal::mmproj::Modality;
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::embed_parse::{
    materialize_span_arrays, parse_embed_inputs, parse_embed_inputs_with_check,
};
use rustymetal::serve::engine::VisionFront;
use rustymetal::serve::{
    EncoderLimits, ServeConfig, serve_encoder_with_limits_and_vision, serve_encoder_with_vision,
    serve_with_listener,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision::VisionModel;
use rustymetal::vision::media::MediaStore;
use rustymetal::{Array, AttnMask, BinaryOp, Device, Dtype, ExecMode, MatmulImpl};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

use crate::gemma4_safetensors;
use crate::qwen4_vision::tiny_qwen4;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn det_vec(n: usize, seed: f32, scale: f32) -> Vec<f32> {
    (0..n).map(|k| (((k as f32) * 0.137 + seed).sin()) * scale).collect()
}

fn b64_bytes(bytes: &[u8]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        for s in [18, 12, 6, 0] {
            out.push(LUT[((n >> s) & 63) as usize] as char);
        }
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

fn encode_24bit_bmp(w: u32, h: u32, seed: u8) -> Vec<u8> {
    let stride = (w * 3).div_ceil(4) * 4;
    let pix_bytes = stride * h;
    let file_size = 54 + pix_bytes;
    let mut out = vec![0u8; file_size as usize];
    out[0..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&file_size.to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(w as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(h as i32).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    for y in 0..h {
        let row_off = 54 + ((h - 1 - y) * stride) as usize;
        for x in 0..w {
            let p = row_off + (x * 3) as usize;
            out[p] = ((x * 13 + y * 7 + seed as u32 * 41) & 255) as u8;
            out[p + 1] = ((x * 5 + y * 19 + seed as u32 * 23) & 255) as u8;
            out[p + 2] = ((x * 29 + y * 3 + seed as u32 * 53) & 255) as u8;
        }
    }
    out
}

pub(super) fn truncated_bmp_header(w: i32, h: i32) -> Vec<u8> {
    let mut hdr = vec![0u8; 54];
    hdr[0..2].copy_from_slice(b"BM");
    hdr[2..6].copy_from_slice(&(54u32 + (w as u32) * (h as u32) * 3).to_le_bytes());
    hdr[10..14].copy_from_slice(&54u32.to_le_bytes());
    hdr[14..18].copy_from_slice(&40u32.to_le_bytes());
    hdr[18..22].copy_from_slice(&w.to_le_bytes());
    hdr[22..26].copy_from_slice(&h.to_le_bytes());
    hdr[26..28].copy_from_slice(&1u16.to_le_bytes());
    hdr[28..30].copy_from_slice(&24u16.to_le_bytes());
    hdr
}

fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, b) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, b.to_string())
}

pub(super) fn parse_first_openai_embedding(body: &str) -> Vec<f32> {
    let j = parse(body).unwrap();
    j.get("data").unwrap().as_array().unwrap()[0]
        .get("embedding").unwrap().as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

pub(super) fn build_vision_tokenizer() -> Tokenizer {
    let j = r###"{"version":"1.0","added_tokens":[{"id":10,"content":"<|vision_start|>","special":true},{"id":11,"content":"<|image_pad|>","special":true},{"id":12,"content":"<|vision_end|>","special":true}],"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[PAD]":0,"[CLS]":1,"[SEP]":2,"[UNK]":3,"hello":4,"world":5,"<|vision_start|>":10,"<|image_pad|>":11,"<|vision_end|>":12}}}"###;
    Tokenizer::from_json(&parse(j).unwrap()).unwrap()
}

pub(super) fn write_qwen_vit_gguf(
    path: &Path,
    (e, heads, ff, patch, side, proj): (usize, usize, usize, usize, usize, usize),
    two_kernel: bool,
    seed: f32,
) -> HashMap<String, Vec<f32>> {
    let mut raw = HashMap::new();
    let mut ts: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |name: &str, dims: &[usize], vals: Vec<f32>| {
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        raw.insert(name.to_string(), vals);
        ts.push((name.to_string(), dims.to_vec(), bytes));
    };
    let s = |off: f32, n: usize, sc: f32| det_vec(n, seed + off, sc);
    push("v.patch_embd.weight", &[patch, patch, 3, e], s(0.1, patch * patch * 3 * e, 0.2));
    if two_kernel {
        push("v.patch_embd.weight.1", &[patch, patch, 3, e], s(0.2, patch * patch * 3 * e, 0.2));
    }
    push("v.patch_embd.bias", &[e], s(0.3, e, 0.1));
    push("v.position_embd.weight", &[e, side * side], s(0.4, e * side * side, 0.3));
    push("v.blk.0.ln1.weight", &[e], vec![1.0; e]);
    push("v.blk.0.ln1.bias", &[e], s(0.5, e, 0.05));
    push("v.blk.0.attn_qkv.weight", &[e, 3 * e], s(0.6, e * 3 * e, 0.15));
    push("v.blk.0.attn_qkv.bias", &[3 * e], s(0.7, 3 * e, 0.05));
    push("v.blk.0.attn_out.weight", &[e, e], s(0.8, e * e, 0.15));
    push("v.blk.0.attn_out.bias", &[e], s(0.9, e, 0.05));
    push("v.blk.0.ln2.weight", &[e], vec![1.0; e]);
    push("v.blk.0.ln2.bias", &[e], s(1.0, e, 0.05));
    push("v.blk.0.ffn_up.weight", &[e, ff], s(1.1, e * ff, 0.15));
    push("v.blk.0.ffn_up.bias", &[ff], s(1.2, ff, 0.05));
    push("v.blk.0.ffn_down.weight", &[ff, e], s(1.3, ff * e, 0.15));
    push("v.blk.0.ffn_down.bias", &[e], s(1.4, e, 0.05));
    push("v.post_ln.weight", &[e], vec![1.0; e]);
    push("v.post_ln.bias", &[e], s(1.5, e, 0.05));
    push("mm.0.weight", &[4 * e, 4 * e], s(1.6, 16 * e * e, 0.1));
    push("mm.0.bias", &[4 * e], s(1.7, 4 * e, 0.05));
    push("mm.2.weight", &[4 * e, proj], s(1.8, 4 * e * proj, 0.1));
    push("mm.2.bias", &[proj], s(1.9, proj, 0.05));

    let md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.projector_type".into(), Value::String("qwen3vl_merger".into())),
        ("clip.vision.patch_size".into(), Value::U32(patch as u32)),
        ("clip.vision.embedding_length".into(), Value::U32(e as u32)),
        ("clip.vision.attention.head_count".into(), Value::U32(heads as u32)),
        ("clip.vision.feed_forward_length".into(), Value::U32(ff as u32)),
        ("clip.vision.block_count".into(), Value::U32(1)),
        ("clip.vision.projection_dim".into(), Value::U32(proj as u32)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-6)),
        ("clip.vision.spatial_merge_size".into(), Value::U32(2)),
        ("clip.vision.image_min_pixels".into(), Value::U32((4 * patch * patch) as u32)),
        ("clip.vision.image_mean".into(), Value::Array(rustymetal::gguf::ArrayValue::F32(vec![0.5, 0.5, 0.5]))),
        ("clip.vision.image_std".into(), Value::Array(rustymetal::gguf::ArrayValue::F32(vec![0.5, 0.5, 0.5]))),
    ];
    let specs: Vec<TensorSpec> = ts.iter().map(|(n, dims, _)| TensorSpec {
        name: n.clone(), dims: dims.clone(), ty: GgmlType::F32,
    }).collect();
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, _, data) in &ts { w.write_tensor(data).unwrap(); }
    w.finish().unwrap();
    raw
}

fn build_tiny_causal(dev: Device, max_pos: Option<usize>) -> LlamaModel {
    let (v, d, h, hkv, hd, inter) = (64usize, 16usize, 2usize, 2usize, 8usize, 32usize);
    let mut map = HashMap::new();
    let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
    map.insert("model.embed_tokens.weight".into(), arr(det_vec(v * d, 0.1, 0.3), &[v, d]));
    map.insert("model.norm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("model.layers.0.self_attn.q_proj.weight".into(), arr(det_vec(d * d, 0.2, 0.2), &[d, d]));
    map.insert("model.layers.0.self_attn.k_proj.weight".into(), arr(det_vec(d * d, 0.3, 0.2), &[d, d]));
    map.insert("model.layers.0.self_attn.v_proj.weight".into(), arr(det_vec(d * d, 0.4, 0.2), &[d, d]));
    map.insert("model.layers.0.self_attn.o_proj.weight".into(), arr(det_vec(d * d, 0.5, 0.2), &[d, d]));
    map.insert("model.layers.0.mlp.gate_proj.weight".into(), arr(det_vec(inter * d, 0.6, 0.2), &[inter, d]));
    map.insert("model.layers.0.mlp.up_proj.weight".into(), arr(det_vec(inter * d, 0.7, 0.2), &[inter, d]));
    map.insert("model.layers.0.mlp.down_proj.weight".into(), arr(det_vec(d * inter, 0.8, 0.2), &[d, inter]));
    let cfg = Config {
        hidden_size: d, num_layers: 1, num_heads: h, num_kv_heads: hkv, head_dim: hd,
        intermediate_size: inter, vocab_size: v, rms_norm_eps: 1e-6, rope_theta: 1_000_000.0,
        rope_scaling: rustymetal::rope::Scaling::None, tie_word_embeddings: Some(true),
        quantization: None, moe: None, hybrid: None, language_model_prefix: false,
        layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap();
    m.max_position_embeddings = max_pos;
    m
}

fn build_tiny_eurobert(dev: Device, max_pos: usize) -> BertModel {
    let (v, d, h, hkv, hd, inter) = (64usize, 16usize, 2usize, 2usize, 8usize, 32usize);
    let mut map = HashMap::new();
    let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
    map.insert("embed_tokens.weight".into(), arr(det_vec(v * d, 1.1, 0.3), &[v, d]));
    map.insert("norm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.self_attn.q_proj.weight".into(), arr(det_vec(d * d, 1.2, 0.2), &[d, d]));
    map.insert("layers.0.self_attn.k_proj.weight".into(), arr(det_vec(d * d, 1.3, 0.2), &[d, d]));
    map.insert("layers.0.self_attn.v_proj.weight".into(), arr(det_vec(d * d, 1.4, 0.2), &[d, d]));
    map.insert("layers.0.self_attn.o_proj.weight".into(), arr(det_vec(d * d, 1.5, 0.2), &[d, d]));
    map.insert("layers.0.mlp.gate_proj.weight".into(), arr(det_vec(inter * d, 1.6, 0.2), &[inter, d]));
    map.insert("layers.0.mlp.up_proj.weight".into(), arr(det_vec(inter * d, 1.7, 0.2), &[inter, d]));
    map.insert("layers.0.mlp.down_proj.weight".into(), arr(det_vec(d * inter, 1.8, 0.2), &[d, inter]));
    let cfg = BertConfig {
        arch: BertArch::EuroBert, hidden_size: d, num_layers: 1, num_heads: h,
        num_kv_heads: hkv, head_dim: hd, intermediate_size: inter, vocab_size: v,
        max_position_embeddings: max_pos, type_vocab_size: 0, pad_token_id: 0, pos_id_offset: 0,
        layer_norm_eps: 1e-6, pre_norm: true, gelu: GeluKind::Erf, rotary_dim: hd,
        rope_theta: 250_000.0, local_rope_theta: None, global_attn_every_n_layers: 0,
        local_attention: 0, rope_scaling: rustymetal::rope::Scaling::None, rope_interleaved: false,
        default_pooling: Pooling::Last, normalize_by_default: true, quantization: None,
        num_labels: None,
    };
    BertModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap()
}

/// Independent pre-Slice-2 Qwen4 ViT `Array` graph (1 layer, `Array::try_attention` +
/// `gemma4::gelu_tanh_f32` directly, or `Array::try_flash_attention` (`Prim::FlashAttention` ->
/// T2 `flash::encode_gpu` directly) when `use_t2_flash`).
fn independent_qwen4_graph(
    raw: &HashMap<String, Vec<f32>>,
    (e, heads, ff, patch, proj): (usize, usize, usize, usize, usize),
    img: &RgbImage,
    dev: Device,
    use_t2_flash: bool,
) -> Vec<f32> {
    let (w, h) = (img.width as usize, img.height as usize);
    let (gw, gh) = (w / patch, h / patch);
    let n = gw * gh;
    let d = e / heads;
    let mm = if use_t2_flash { MatmulImpl::Fast } else { MatmulImpl::Exact };
    let mut planar = vec![0f32; 3 * w * h];
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) * 3;
            for c in 0..3 {
                planar[c * w * h + y * w + x] = (img.pixels[p + c] as f32 / 255.0 - 0.5) / 0.5;
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    for ty in 0..gh / 2 {
        for tx in 0..gw / 2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    order.push((2 * ty + dy, 2 * tx + dx));
                }
            }
        }
    }
    let k = 3 * patch * patch;
    let mut rows = vec![0f32; n * k];
    for (seq, &(py, px)) in order.iter().enumerate() {
        for ch in 0..3 {
            for ky in 0..patch {
                let src = ch * w * h + (py * patch + ky) * w + px * patch;
                rows[seq * k + ch * patch * patch + ky * patch..seq * k + ch * patch * patch + ky * patch + patch]
                    .copy_from_slice(&planar[src..src + patch]);
            }
        }
    }
    let arr = |name: &str, shape: &[usize]| Array::from_slice(&raw[name], shape, dev).unwrap();
    let xp = Array::from_slice(&rows, &[n, k], dev).unwrap();
    let p0 = arr("v.patch_embd.weight", &[e, k]);
    let p1 = arr("v.patch_embd.weight.1", &[e, k]);
    let pb = arr("v.patch_embd.bias", &[e]);
    let mut x = mm.matmul(&xp, &p0.try_t().unwrap()).unwrap()
        .try_binary(&mm.matmul(&xp, &p1.try_t().unwrap()).unwrap(), BinaryOp::Add).unwrap()
        .try_binary(&pb, BinaryOp::Add).unwrap();
    // Exact 4x4 grid (no resize needed when gw == gh == 4)
    let pos_tbl = &raw["v.position_embd.weight"];
    let mut pos_blocks = vec![0f32; n * e];
    for (seq, &(py, px)) in order.iter().enumerate() {
        let src = (py * gw + px) * e;
        pos_blocks[seq * e..(seq + 1) * e].copy_from_slice(&pos_tbl[src..src + e]);
    }
    x = x.try_binary(&Array::from_slice(&pos_blocks, &[n, e], dev).unwrap(), BinaryOp::Add).unwrap();

    let half = d / 2;
    let quarter = half / 2;
    let inv = reference::rope::default_inv_freq(half, 10_000.0);
    let inv2: Vec<f64> = inv.iter().chain(inv.iter()).copied().collect();
    let mut posv = Vec::with_capacity(n * half);
    for &(py, px) in &order {
        posv.extend(std::iter::repeat_n(py as u32, quarter));
        posv.extend(std::iter::repeat_n(px as u32, half - quarter));
    }
    let (cos, sin) = rustymetal::rope::position_tables(&posv, &inv2, dev).unwrap();
    let scale = 1.0 / (d as f32).sqrt();
    let lin = |inp: &Array, w_name: &str, b_name: &str, out_f: usize, in_f: usize| -> Array {
        let wt = arr(w_name, &[out_f, in_f]);
        let bt = arr(b_name, &[out_f]);
        mm.matmul(inp, &wt.try_t().unwrap()).unwrap().try_binary(&bt, BinaryOp::Add).unwrap()
    };

    let hn = x.try_layer_norm(&arr("v.blk.0.ln1.weight", &[e]), &arr("v.blk.0.ln1.bias", &[e]), 1e-6).unwrap();
    let qkv = lin(&hn, "v.blk.0.attn_qkv.weight", "v.blk.0.attn_qkv.bias", 3 * e, e);
    let part = |i: usize| qkv.try_slice(-1, i * e, (i + 1) * e).unwrap().try_reshape(&[1, n, heads, d]).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap();
    let q = part(0).try_rope(&cos, &sin, false).unwrap();
    let kk = part(1).try_rope(&cos, &sin, false).unwrap();
    let v = part(2);
    let a = if use_t2_flash {
        Array::try_flash_attention(&q, &kk, &v, scale, AttnMask::None).unwrap()
    } else {
        Array::try_attention(&q, &kk, &v, scale, AttnMask::None).unwrap()
    };
    let a = a.try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[n, e]).unwrap();
    x = x.try_binary(&lin(&a, "v.blk.0.attn_out.weight", "v.blk.0.attn_out.bias", e, e), BinaryOp::Add).unwrap();
    let hn2 = x.try_layer_norm(&arr("v.blk.0.ln2.weight", &[e]), &arr("v.blk.0.ln2.bias", &[e]), 1e-6).unwrap();
    let up = lin(&hn2, "v.blk.0.ffn_up.weight", "v.blk.0.ffn_up.bias", ff, e);
    let act = rustymetal::gemma4::gelu_tanh_f32(&up).unwrap();
    x = x.try_binary(&lin(&act, "v.blk.0.ffn_down.weight", "v.blk.0.ffn_down.bias", e, ff), BinaryOp::Add).unwrap();

    let x = x.try_layer_norm(&arr("v.post_ln.weight", &[e]), &arr("v.post_ln.bias", &[e]), 1e-6).unwrap();
    let merged = x.try_reshape(&[n / 4, 4 * e]).unwrap();
    let y = lin(&merged, "mm.0.weight", "mm.0.bias", 4 * e, 4 * e);
    let y = rustymetal::gemma4::gelu_tanh_f32(&y).unwrap();
    let y = lin(&y, "mm.2.weight", "mm.2.bias", proj, 4 * e);
    y.try_astype(Dtype::F32).unwrap().to_vec().unwrap()
}

#[test]
fn request_wide_video_frame_and_combined_media_caps_plus_encoder_predecode_413() {
    let tok = build_vision_tokenizer();
    let dir = TmpPath::dir("s2_r1", "caps_413");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    write_qwen_vit_gguf(&vis_path, (16, 2, 32, 4, 4, 16), false, 0.5);
    let vm = VisionModel::load(&vis_path, Device::Cpu).unwrap();
    let store = Arc::new(MediaStore::with_encoder(11, 1 << 20, vm).with_marker_ids(Some(10), Some(12)));
    let front = VisionFront { store: Arc::clone(&store), marker: "<|vision_start|><|image_pad|><|vision_end|>".into(), pad_id: 11 };

    let bad_uri = format!("data:image/bmp;base64,{}", b64_bytes(&truncated_bmp_header(32, 32)));
    let ok_uri = format!("data:image/bmp;base64,{}", b64_bytes(&encode_24bit_bmp(8, 8, 1)));

    // 1. Multi-part video_frames inside one item: 17 + 16 = 33 refused pre-decode; 16 + 16 = 32 allowed.
    let v17 = vec![format!("\"{bad_uri}\""); 17].join(",");
    let v16_bad = vec![format!("\"{bad_uri}\""); 16].join(",");
    let req_mp33 = parse(&format!(
        r#"{{"input":[{{"type":"video_frames","video_frames":[{v17}]}},{{"type":"video_frames","video_frames":[{v16_bad}]}}]}}"#
    )).unwrap();
    let (_, _, msg) = parse_embed_inputs(req_mp33.get("input"), &tok, 1024, true, Some(&front)).err().unwrap();
    assert_eq!(msg, "video input has 33 frames (at most 32)");

    let v16_ok = vec![format!("\"{ok_uri}\""); 16].join(",");
    let req_mp32 = parse(&format!(
        r#"{{"input":[{{"type":"video_frames","video_frames":[{v16_ok}]}},{{"type":"video_frames","video_frames":[{v16_ok}]}}]}}"#
    )).unwrap();
    let parsed32 = parse_embed_inputs(req_mp32.get("input"), &tok, 1024, true, Some(&front)).unwrap();
    assert_eq!(parsed32.len(), 1);
    assert_eq!(parsed32[0].spans.len(), 2);
    assert_eq!(parsed32[0].spans[0].frames.len() + parsed32[0].spans[1].frames.len(), 32);

    // 2. Multi-item batch video_frames: 17 + 16 = 33 across batch items refused pre-decode.
    let req_batch33 = parse(&format!(
        r#"{{"input":[{{"video_frames":[{v17}]}},{{"video_frames":[{v16_bad}]}}]}}"#
    )).unwrap();
    let (_, _, msg) = parse_embed_inputs(req_batch33.get("input"), &tok, 1024, true, Some(&front)).err().unwrap();
    assert_eq!(msg, "video input has 33 frames (at most 32)");

    // 3. Mixed standalone images (10) + video_frames (23) = 33 > 32 refused pre-decode.
    let imgs10 = vec![format!(r#"{{"image_url":"{bad_uri}"}}"#); 10].join(",");
    let v23 = vec![format!("\"{bad_uri}\""); 23].join(",");
    let req_mixed33 = parse(&format!(
        r#"{{"input":[{imgs10},{{"video_frames":[{v23}]}}]}}"#
    )).unwrap();
    let (_, _, msg) = parse_embed_inputs(req_mixed33.get("input"), &tok, 1024, true, Some(&front)).err().unwrap();
    assert_eq!(msg, "33 media frames in one request (at most 32)");

    // 4. parse_embed_inputs_with_check fires 413 strictly between Phase 2 (plan) & Phase 3 (prepare).
    let trunc_req = parse(&format!(r#"{{"input":{{"image_url":"{bad_uri}"}}}}"#)).unwrap();
    let (code, kind, msg) = parse_embed_inputs_with_check(
        trunc_req.get("input"),
        &tok,
        64,
        true,
        Some(&front),
        |lens| {
            let total: usize = lens.iter().sum();
            if total > 8 { Err((413, "request_too_large", format!("{total} tokens exceed the limit of 8 per request"))) } else { Ok(()) }
        },
    ).err().unwrap();
    assert_eq!((code, kind), (413, "request_too_large"), "{msg}");

    // 5. Live encoder server /v1/embeddings & /api/embed return 413 BEFORE image::decode on truncated BMP.
    let eb = build_tiny_eurobert(Device::Cpu, 64);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd = Arc::clone(&shutdown);
    let cfg = ServeConfig {
        alias: "enc-predecode-413".into(),
        default_pooling: Some(Pooling::Last),
        ..ServeConfig::default()
    };
    let limits = EncoderLimits { max_total_tokens: 8, ..EncoderLimits::for_config(&cfg) };
    let handle = std::thread::spawn(move || {
        serve_encoder_with_limits_and_vision(EncoderModel::Bert(eb), build_vision_tokenizer(), cfg, Some(store), listener, sd, limits).unwrap();
    });
    assert_eq!(http_req(addr, "GET", "/health", "").0, 200);
    for endpoint in ["/v1/embeddings", "/api/embed"] {
        let (code, body) = http_req(addr, "POST", endpoint, &format!(r#"{{"input":{{"image_url":"{bad_uri}"}}}}"#));
        assert_eq!(code, 413, "{endpoint}: expected 413 pre-decode, got {code}: {body}");
        assert!(body.contains("request_too_large"), "{endpoint}: {body}");
    }
    shutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
}

#[test]
fn host_admission_refuses_gemma4_qwen3vl_attach_and_qwen4_embed_before_vit() {
    let dir = TmpPath::dir("s2_r1", "host_admission");
    std::fs::create_dir_all(&dir).unwrap();
    let tok = build_vision_tokenizer();

    // 1. Gemma 4 refuses Qwen3Vl attach (Gemma 4 uses Gemma4V).
    let g4_dir = dir.join("gemma4");
    gemma4_safetensors::write_single(&g4_dir, &gemma4_safetensors::config_json(), &gemma4_safetensors::tensors());
    let mut g4 = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    let vis_g4 = dir.join("vis_g4.gguf");
    write_qwen_vit_gguf(&vis_g4, (16, 2, 32, 4, 4, gemma4_safetensors::D), false, 0.2);
    let err = rustymetal::vision::attach(&mut g4, &tok, &vis_g4, ExecMode::Exact, (None, None)).err().unwrap().to_string();
    assert!(err.contains("a Qwen3Vl projector does not belong to this model architecture"), "{err}");
    let err = check_causal_embed_inputs_supported(&g4).unwrap_err().to_string();
    assert_eq!(err, "unsupported: hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1");

    // 2. Qwen4 fails closed BEFORE ViT encode in causal /v1/embeddings (MediaStore::with_config
    //    has NO encoder, so hitting ViT would have failed with NO_PROJECTOR instead!).
    let q4_path = dir.join("qwen4.gguf");
    let md = vec![("qwen4exp.rope.dimension_sections".into(), Value::Array(rustymetal::gguf::ArrayValue::U32(vec![3, 3, 2, 0])))];
    tiny_qwen4::write(&q4_path, &md).unwrap();
    let mut q4 = rustymetal::gguf::Gguf::open(&q4_path, Device::Cpu).unwrap().load_model().unwrap();
    assert!(q4.qwen4.is_some());
    let vis_q4 = dir.join("vis_q4.gguf");
    write_qwen_vit_gguf(&vis_q4, (16, 2, 32, 4, 4, q4.config.hidden_size), false, 0.3);
    let vm_cfg = VisionModel::load(&vis_q4, Device::Cpu).unwrap().config;
    q4.media = Some(Arc::new(MediaStore::with_config(11, 1 << 20, vm_cfg).with_marker_ids(Some(10), Some(12))));

    let bmp_uri = format!("data:image/bmp;base64,{}", b64_bytes(&encode_24bit_bmp(8, 8, 1)));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        host: "127.0.0.1".into(), port: 0, slots: 0, ctx_size: 64,
        alias: "q4-pre-vit".into(), embeddings_only: true, default_pooling: Some(Pooling::Last),
        ..ServeConfig::default()
    };
    let handle = std::thread::spawn(move || { let _ = serve_with_listener(listener, &q4, &tok, cfg, Some(tx)).unwrap(); });
    let sh = rx.recv().unwrap();
    let (code, body) = http_req(sh.local_addr(), "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","image_url":"{bmp_uri}"}}}}"#));
    assert_eq!(code, 400, "{body}");
    assert!(
        body.contains("hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1"),
        "expected host refusal before ViT encode, got: {body}"
    );
    sh.shutdown();
    handle.join().unwrap();
}

#[test]
fn legacy_qwen4_d72_exact_0ulp_oracle_and_fast_flash_d64_d128_d72_dispatch() {
    let dir = TmpPath::dir("s2_r1", "oracle_flash");
    std::fs::create_dir_all(&dir).unwrap();
    let img = RgbImage {
        width: 16,
        height: 16,
        pixels: (0..16 * 16 * 3).map(|i| ((i * 37 + 13) % 251) as u8).collect(),
    };

    // (a) Independent legacy-graph D=72 two-kernel Qwen4 Exact 0-ULP oracle (CPU & GPU).
    let d72_path = dir.join("qwen4_d72.gguf");
    let raw72 = write_qwen_vit_gguf(&d72_path, (144, 2, 288, 4, 4, 32), true, 0.7);
    let mut vm_cpu = VisionModel::load(&d72_path, Device::Cpu).unwrap();
    let mut vm_gpu = VisionModel::load(&d72_path, Device::Gpu).unwrap();
    vm_cpu.set_exec_mode(ExecMode::Exact);
    vm_gpu.set_exec_mode(ExecMode::Exact);
    let exact_cpu = vm_cpu.encode(&img).unwrap().embeds.to_vec().unwrap();
    let exact_gpu = vm_gpu.encode(&img).unwrap().embeds.to_vec().unwrap();
    let oracle_cpu = independent_qwen4_graph(&raw72, (144, 2, 288, 4, 32), &img, Device::Cpu, false);
    let oracle_gpu = independent_qwen4_graph(&raw72, (144, 2, 288, 4, 32), &img, Device::Gpu, false);
    assert_eq!(bits(&exact_cpu), bits(&oracle_cpu), "D=72 Exact CPU must match legacy Qwen4 oracle 0-ULP");
    assert_eq!(bits(&exact_gpu), bits(&oracle_gpu), "D=72 Exact GPU must match legacy Qwen4 oracle 0-ULP");
    assert_eq!(bits(&exact_cpu), bits(&exact_gpu), "D=72 Exact GPU == CPU must be 0-ULP");

    // (b) D=72 Fast at 16 patches dispatches T1 prefill and stays within < 1e-2 of Exact.
    let _lock = PROFILE_LOCK.lock().unwrap();
    vm_gpu.set_exec_mode(ExecMode::Fast);
    let guard72 = KernelProfileGuard::on();
    let fast72_gpu = vm_gpu.encode(&img).unwrap().embeds.to_vec().unwrap();
    let prof72 = guard72.drain();
    drop(guard72);
    let t1_72: usize = prof72.iter().filter(|(k, _, _)| k == "t1_flash_attn").map(|(_, c, _)| *c).sum();
    let t2_72: usize = prof72.iter().filter(|(k, _, _)| k == "t1_flash_attn_t2_fallback").map(|(_, c, _)| *c).sum();
    assert!(t1_72 >= 1, "D=72 Fast must report t1_flash_attn >= 1, got {prof72:?}");
    assert_eq!(t2_72, 0, "D=72 Fast must report zero t1_flash_attn_t2_fallback dispatches, got {prof72:?}");
    let diff72 = reference::check::max_abs_diff(&fast72_gpu, &exact_gpu);
    assert!(diff72 < 1e-2, "D=72 Fast vs Exact max_abs={diff72}");

    // (c) D=64 & D=128 Fast on GPU dispatch real `t1_flash_attn >= 1` with `t1_flash_attn_t2_fallback == 0`
    //     (P=16 >= 16 patches) and stay < 1e-2 of Exact.
    for (name, e, ff) in [("d64", 64usize, 128usize), ("d128", 128usize, 256usize)] {
        let p = dir.join(format!("{name}.gguf"));
        write_qwen_vit_gguf(&p, (e, 1, ff, 4, 4, 32), false, 1.3);
        let mut vm = VisionModel::load(&p, Device::Gpu).unwrap();
        vm.set_exec_mode(ExecMode::Exact);
        let ex = vm.encode(&img).unwrap().embeds.to_vec().unwrap();
        vm.set_exec_mode(ExecMode::Fast);
        let guard = KernelProfileGuard::on();
        let fa = vm.encode(&img).unwrap().embeds.to_vec().unwrap();
        let prof = guard.drain();
        let t1_hits: usize = prof.iter().filter(|(k, _, _)| k == "t1_flash_attn").map(|(_, c, _)| *c).sum();
        let t2_hits: usize = prof.iter().filter(|(k, _, _)| k == "t1_flash_attn_t2_fallback").map(|(_, c, _)| *c).sum();
        assert!(t1_hits >= 1, "{name}: expected t1_flash_attn >= 1 in Fast mode, got {prof:?}");
        assert_eq!(t2_hits, 0, "{name}: unexpected t1_flash_attn_t2_fallback in Fast mode, got {prof:?}");
        let diff = reference::check::max_abs_diff(&fa, &ex);
        assert!(diff < 1e-2, "{name}: Fast vs Exact max_abs={diff}");
    }

    // (d) D=48 uses T2 flash fallback and matches the independent flash graph at 0 ULP.
    let d48_path = dir.join("qwen4_d48.gguf");
    let raw48 = write_qwen_vit_gguf(&d48_path, (96, 2, 192, 4, 4, 32), true, 0.7);
    let mut vm48 = VisionModel::load(&d48_path, Device::Gpu).unwrap();
    vm48.set_exec_mode(ExecMode::Fast);
    let guard48 = KernelProfileGuard::on();
    let fast48 = vm48.encode(&img).unwrap().embeds.to_vec().unwrap();
    let prof48 = guard48.drain();
    drop(guard48);
    let t1_48: usize = prof48.iter().filter(|(k, _, _)| k == "t1_flash_attn").map(|(_, c, _)| *c).sum();
    let t2_48: usize = prof48.iter().filter(|(k, _, _)| k == "t1_flash_attn_t2_fallback").map(|(_, c, _)| *c).sum();
    assert_eq!(t1_48, 0, "D=48 Fast must report zero t1_flash_attn dispatches, got {prof48:?}");
    assert!(t2_48 >= 1, "D=48 Fast must report t1_flash_attn_t2_fallback >= 1, got {prof48:?}");
    let flash48 = independent_qwen4_graph(&raw48, (96, 2, 192, 4, 32), &img, Device::Gpu, true);
    assert_eq!(bits(&fast48), bits(&flash48), "D=48 Fast GPU must match independent Array::try_flash_attention 0-ULP");
}

#[test]
fn video_distinct_frame_grids_materialization_and_multiframe_http_0ulp_both_hosts() {
    let dir = TmpPath::dir("s2_r1", "video_distinct");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    write_qwen_vit_gguf(&vis_path, (16, 2, 32, 4, 4, 16), false, 0.9);
    let tok = build_vision_tokenizer();

    // 3 frames with distinct dimensions & token grids:
    // 16x16 -> 4 tokens, 24x16 -> 6 tokens, 16x24 -> 6 tokens (total = 16 tokens).
    let bmps = [encode_24bit_bmp(16, 16, 1), encode_24bit_bmp(24, 16, 2), encode_24bit_bmp(16, 24, 3)];
    let uris: Vec<String> = bmps.iter().map(|b| format!("data:image/bmp;base64,{}", b64_bytes(b))).collect();
    let vid_json = format!(r#"{{"input":{{"text":"hello ","video_frames":["{}","{}","{}"]}}}}"#, uris[0], uris[1], uris[2]);

    // 1. Verify materialize_span_arrays on BOTH CPU and GPU matches EVERY single-frame slice 0-ULP.
    let mut mat_cpu = None;
    let mut mat_gpu = None;
    for dev in [Device::Cpu, Device::Gpu] {
        let mut vm = VisionModel::load(&vis_path, dev).unwrap();
        vm.set_exec_mode(ExecMode::Exact);
        let store = Arc::new(MediaStore::with_encoder(11, 1 << 20, vm).with_marker_ids(Some(10), Some(12)));
        let front = VisionFront { store: Arc::clone(&store), marker: "<|vision_start|><|image_pad|><|vision_end|>".into(), pad_id: 11 };

        let parsed = parse(&vid_json).unwrap();
        let mut items = parse_embed_inputs(parsed.get("input"), &tok, 64, true, Some(&front)).unwrap();
        assert_eq!(items.len(), 1);
        let mats = materialize_span_arrays(&store, &mut items[0].spans).unwrap();
        assert_eq!(mats.len(), 1);
        let (_, start, end, ref combined) = mats[0];
        assert_eq!(combined.shape(), &[16, 16], "{dev:?}: expected [4+6+6, 16]");
        assert_eq!(end - start - 1, 16);

        // Encode independent single-image references on a separate cold MediaStore (never reusing cached video handles).
        let mut cold_vm = VisionModel::load(&vis_path, dev).unwrap();
        cold_vm.set_exec_mode(ExecMode::Exact);
        let cold_store = MediaStore::with_encoder(11, 1 << 20, cold_vm).with_marker_ids(Some(10), Some(12));
        let mut single_rows = Vec::new();
        let mut row_off = 0usize;
        for (fi, (bmp, want_n)) in bmps.iter().zip([4usize, 6, 6]).enumerate() {
            let mut p = cold_store.prepare(bmp).unwrap().0;
            cold_store.ensure(&mut p).unwrap();
            let s_arr = &p.entry.as_ref().unwrap().embeds;
            assert_eq!(s_arr.shape(), &[want_n, 16], "{dev:?} frame {fi}");
            let slice_v = combined.try_slice(0, row_off, row_off + want_n).unwrap().to_vec().unwrap();
            let single_v = s_arr.to_vec().unwrap();
            assert_eq!(bits(&slice_v), bits(&single_v), "{dev:?}: video frame {fi} slice != single image 0-ULP");
            row_off += want_n;
            single_rows.push(s_arr.clone());
        }
        let refs: Vec<&Array> = single_rows.iter().collect();
        let ref_concat = concat_frame_embeds(&refs).unwrap();
        assert_eq!(bits(&combined.to_vec().unwrap()), bits(&ref_concat.to_vec().unwrap()));
        if dev == Device::Cpu { mat_cpu = Some((items[0].tokens.clone(), start, end, ref_concat)); }
        else { mat_gpu = Some(combined.to_vec().unwrap()); }
    }
    let (toks_vid, start_v, end_v, ref_concat_cpu) = mat_cpu.unwrap();
    assert_eq!(bits(&ref_concat_cpu.to_vec().unwrap()), bits(&mat_gpu.unwrap()), "distinct-grid video GPU == CPU must be 0-ULP");

    // 2. Multi-frame HTTP /v1/embeddings 0-ULP parity on Causal host (ExecMode::Exact).
    let mut c_cpu = build_tiny_causal(Device::Cpu, Some(64));
    c_cpu.exec_mode = ExecMode::Exact;
    let _ = rustymetal::vision::attach(&mut c_cpu, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let opts = EmbedOptions { pooling: EmbedPooling::Last, dimensions: None, normalize: true };
    let direct_causal = embed_inputs_embeds(
        &c_cpu,
        &toks_vid,
        &[MediaSpan { modality: Modality::Vision, start: start_v, end: end_v, embeds: &ref_concat_cpu }],
        opts,
    ).unwrap();
    let (raw_c, _) = expand_vision_placeholders(&tok.encode("hello <|vision_start|><|image_pad|><|vision_end|>", true).unwrap(), (Some(10), 11, Some(12)), &[16], 64).unwrap();
    assert_eq!(raw_c, toks_vid);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        host: "127.0.0.1".into(), port: 0, slots: 0, ctx_size: 64,
        alias: "s2-r1-causal-vid".into(), embeddings_only: true, default_pooling: Some(Pooling::Last),
        ..ServeConfig::default()
    };
    let tok_c = build_vision_tokenizer();
    let handle = std::thread::spawn(move || { let _ = serve_with_listener(listener, &c_cpu, &tok_c, cfg, Some(tx)).unwrap(); });
    let sh = rx.recv().unwrap();
    let (code, body) = http_req(sh.local_addr(), "POST", "/v1/embeddings", &vid_json);
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&direct_causal), "causal HTTP multi-frame video != direct embed_inputs_embeds 0-ULP");
    sh.shutdown();
    handle.join().unwrap();

    // 3. Multi-frame HTTP /v1/embeddings 0-ULP parity on Bidirectional EuroBERT host (ExecMode::Exact).
    let mut eb_cpu = build_tiny_eurobert(Device::Cpu, 64);
    eb_cpu.exec_mode = ExecMode::Exact;
    let direct_enc = eb_cpu.embed_inputs_embeds(
        &toks_vid,
        &[MediaSpan { modality: Modality::Vision, start: start_v, end: end_v, embeds: &ref_concat_cpu }],
        Some(Pooling::Last),
        None,
        true,
    ).unwrap().to_vec().unwrap();
    let enc_store = rustymetal::vision::load_store_for_encoder(&vis_path, Device::Cpu, ExecMode::Exact, (None, None), 16, &tok).unwrap();
    let elistener = TcpListener::bind("127.0.0.1:0").unwrap();
    let eaddr = elistener.local_addr().unwrap();
    let eshutdown = Arc::new(AtomicBool::new(false));
    let esd = Arc::clone(&eshutdown);
    let ecfg = ServeConfig { alias: "s2-r1-enc-vid".into(), default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let ehandle = std::thread::spawn(move || {
        serve_encoder_with_vision(EncoderModel::Bert(eb_cpu), build_vision_tokenizer(), ecfg, Some(enc_store), elistener, esd).unwrap();
    });
    assert_eq!(http_req(eaddr, "GET", "/health", "").0, 200);
    let (code, body) = http_req(eaddr, "POST", "/v1/embeddings", &vid_json);
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&direct_enc), "encoder HTTP multi-frame video != direct EuroBERT 0-ULP");
    eshutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(eaddr);
    ehandle.join().unwrap();
}
