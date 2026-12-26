#![allow(dead_code)] // Shared with alloc_counters, which needs only the forward fixture.

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::image::RgbImage;
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision;
use rustymetal::{Device, ExecMode, Result};
use std::io::BufWriter;
use std::path::Path;

pub const D: usize = 32;
pub const P: usize = 4;
pub const S: usize = 16;
pub const HEADS: usize = 4;
pub const FF: usize = 32;
pub const VISION_TOKENS: [&str; 6] = ["<|image_start|>", "<|patch|>", "<|image_end|>", "<|tile_x_separator|>", "<|tile_y_separator|>", "<|image|>"];

pub type Tensor<'a> = (&'a str, &'a [usize]);

pub const VIT_TENSORS: &[Tensor<'_>] = &[
    ("v.patch_embd.weight", &[D, 3, P, P]),
    ("v.class_embd", &[D]),
    ("v.position_embd.weight", &[17, D]),
    ("v.pre_ln.weight", &[D]),
    ("v.post_ln.weight", &[D]),
    ("v.post_ln.bias", &[D]),
    ("v.blk.0.ln1.weight", &[D]),
    ("v.blk.0.ln1.bias", &[D]),
    ("v.blk.0.attn_q.weight", &[D, D]),
    ("v.blk.0.attn_q.bias", &[D]),
    ("v.blk.0.attn_k.weight", &[D, D]),
    ("v.blk.0.attn_v.weight", &[D, D]),
    ("v.blk.0.attn_out.weight", &[D, D]),
    ("v.blk.0.attn_out.bias", &[D]),
    ("v.blk.0.ln2.weight", &[D]),
    ("v.blk.0.ffn_up.weight", &[FF, D]),
    ("v.blk.0.ffn_up.bias", &[FF]),
    ("v.blk.0.ffn_down.weight", &[D, FF]),
    ("mm.model.mlp.1.weight", &[FF, 4 * D]),
    ("mm.model.mlp.2.weight", &[FF, FF]),
    ("mm.model.fc.weight", &[D, FF]),
];

pub fn vals(name: &str, n: usize) -> Vec<f32> {
    let mut state = name.bytes().fold(0u32, |v, b| v.wrapping_mul(31).wrapping_add(u32::from(b)));
    let norm = name.contains("ln") && name.ends_with(".weight") || name.contains("norm.weight");
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let val = ((state >> 24) as f32 - 128.0) / 512.0;
            if norm { 1.0 + val } else { val }
        })
        .collect()
}

pub fn image(w: usize, h: usize) -> RgbImage {
    RgbImage { width: w as u32, height: h as u32, pixels: (0..w * h * 3).map(|i| (i * 7 + (i / 13) * 47) as u8).collect() }
}

pub fn bmp(img: &RgbImage) -> Vec<u8> {
    let w = img.width as usize;
    let row = (w * 3).next_multiple_of(4);
    let len = 54 + row * img.height as usize;
    let mut out = vec![0; len];
    out[..2].copy_from_slice(b"BM");
    for (off, v) in [(2, len as u32), (10, 54), (14, 40), (18, img.width), (22, img.height)] {
        out[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    out[26] = 1;
    out[28] = 24;
    for (dst, src) in out[54..].chunks_exact_mut(row).zip(img.pixels.chunks_exact(w * 3).rev()) {
        for (pixel, rgb) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src.as_chunks::<3>().0) {
            pixel.copy_from_slice(&[rgb[2], rgb[1], rgb[0]]);
        }
    }
    out
}

fn write(path: &Path, md: Vec<(String, Value)>, tensors: &[Tensor<'_>], ty: GgmlType) -> Result<()> {
    let mut data = Vec::new();
    let mut specs = Vec::new();
    for &(name, dims) in tensors {
        // Q8_0 applies to block-aligned linear weights. Lookup tables stay floating point.
        let can_quantize = dims.len() == 2 && dims[1].is_multiple_of(32) && name != "v.position_embd.weight";
        let ty = match ty {
            GgmlType::Q8_0 if !can_quantize => GgmlType::F32,
            GgmlType::BF16 if dims.len() == 1 => GgmlType::F32,
            _ => ty,
        };
        let values = vals(name, dims.iter().product());
        data.push(rustymetal::gguf_quantize::encode(ty, &values, *dims.last().unwrap(), 1, None)?);
        specs.push(TensorSpec { name: name.into(), ty, dims: dims.iter().rev().copied().collect() });
    }
    let mut writer = GgufWriter::new(BufWriter::new(std::fs::File::create(path).unwrap()), &md, specs)?;
    for bytes in &data {
        writer.write_tensor(bytes)?;
    }
    writer.finish()?;
    Ok(())
}

pub fn projector(path: &Path, ty: GgmlType, overrides: &[(&str, Value)], tensors: &[Tensor<'_>]) -> Result<()> {
    let mut md = vec![
        ("general.architecture", Value::String("clip".into())),
        ("clip.has_vision_encoder", Value::Bool(true)),
        ("clip.vision.projector_type", Value::String("llama4".into())),
        ("clip.vision.patch_size", Value::U32(P as u32)),
        ("clip.vision.image_size", Value::U32(S as u32)),
        ("clip.vision.embedding_length", Value::U32(D as u32)),
        ("clip.vision.attention.head_count", Value::U32(HEADS as u32)),
        ("clip.vision.feed_forward_length", Value::U32(FF as u32)),
        ("clip.vision.block_count", Value::U32(1)),
        ("clip.vision.projection_dim", Value::U32(D as u32)),
        ("clip.vision.image_mean", Value::Array(ArrayValue::F32(vec![0.5; 3]))),
        ("clip.vision.image_std", Value::Array(ArrayValue::F32(vec![0.5; 3]))),
    ];
    md.retain(|(k, _)| !overrides.iter().any(|(other, _)| k == other));
    md.extend_from_slice(overrides);
    write(path, md.into_iter().map(|(k, v)| (k.into(), v)).collect(), tensors, ty)
}

pub fn host(path: &Path, missing: Option<&str>) -> Result<()> {
    // Byte fallbacks allow both chat encoders to tokenize escaped literal controls.
    let plain: Vec<_> = (33..=126).chain(161..=172).chain(174..=255).chain(256..324).map(|c| char::from_u32(c).unwrap().to_string()).collect();
    let mut tokens: Vec<_> = ["<|begin_of_text|>", "<|header_start|>", "<|header_end|>", "<|eot|>"]
        .into_iter()
        .chain(VISION_TOKENS)
        .filter(|t| Some(*t) != missing)
        .map(str::to_owned)
        .collect();
    let n_controls = tokens.len();
    tokens.extend(plain);
    let vocab = tokens.len();
    let u = |n: usize| Value::U32(n as u32);
    let mut types = vec![4; n_controls]; // user-defined, recognized even with parse_special=false
    types.resize(vocab, 1);
    let md = [
        ("general.architecture", Value::String("llama4".into())),
        ("llama4.block_count", u(1)),
        ("llama4.embedding_length", u(D)),
        ("llama4.feed_forward_length", u(FF)),
        ("llama4.attention.head_count", u(HEADS)),
        ("llama4.attention.head_count_kv", u(HEADS)),
        ("llama4.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("llama4.attention.sliding_window", u(0)),
        ("llama4.rope.dimension_count", u(D / HEADS)),
        ("llama4.expert_count", u(2)),
        ("llama4.expert_used_count", u(1)),
        ("llama4.expert_feed_forward_length", u(FF)),
        ("tokenizer.ggml.model", Value::String("gpt2".into())),
        ("tokenizer.ggml.pre", Value::String("llama4".into())),
        ("tokenizer.ggml.tokens", Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type", Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges", Value::Array(ArrayValue::String(vec![]))),
    ];
    let tensors: &[Tensor<'_>] = &[
        ("token_embd.weight", &[vocab, D]),
        ("output_norm.weight", &[D]),
        ("output.weight", &[vocab, D]),
        ("blk.0.attn_norm.weight", &[D]),
        ("blk.0.ffn_norm.weight", &[D]),
        ("blk.0.attn_q.weight", &[D, D]),
        ("blk.0.attn_k.weight", &[D, D]),
        ("blk.0.attn_v.weight", &[D, D]),
        ("blk.0.attn_output.weight", &[D, D]),
        ("blk.0.ffn_gate_inp.weight", &[2, D]),
        ("blk.0.ffn_gate_exps.weight", &[2, FF, D]),
        ("blk.0.ffn_up_exps.weight", &[2, FF, D]),
        ("blk.0.ffn_down_exps.weight", &[2, D, FF]),
    ];
    write(path, md.into_iter().map(|(k, v)| (k.to_owned(), v)).collect(), tensors, GgmlType::F32)
}

pub fn load(host: &Path, device: Device) -> Result<(LlamaModel, Tokenizer)> {
    let g = Gguf::open(host, device)?;
    let mut model = g.load_model()?;
    model.exec_mode = ExecMode::Exact;
    Ok((model, Tokenizer::from_gguf_header(g.header())?))
}

pub fn attached(host: &Path, mm: &Path, device: Device) -> Result<LlamaModel> {
    let (mut model, tok) = load(host, device)?;
    vision::attach(&mut model, &tok, mm, ExecMode::Exact, (None, None))?;
    Ok(model)
}
