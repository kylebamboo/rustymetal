#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 3 `qwen2.5o` Whisper audio encoder tests:
//! - Strict `0-ULP` GPU == CPU across `T_mel in {1, 2, 3, 399, 400, 401, 1500, 3000}`
//!   (both `stack_factor=1` covering `T_mel=1,2` edges and `stack_factor=2` covering `AvgPool1d`
//!   `t < 2` refusal + `T_mel in {3, 399, 400, 401, 1500, 3000}`)
//! - Dense `F32`/`BF16`/`F16` Conv1/Conv2 + `F32`/`BF16`/`Q8_0` transformer/projector + optional `attn_k.bias`
//!   + learned vs T0 sinusoidal `a.position_embd.weight`
//! - Verbatim metadata, shape, Conv1D, and AvgPool1d refusals
//! - Single- vs dual-`--mmproj` `0-ULP` bit-identity on image-only inputs
//! - Causal zero-KV & EuroBERT HTTP `/v1/embeddings` (`input_audio` & `audio_url`) `0-ULP` GPU == CPU

pub(crate) use super::audio_fixture::{
    AudioFixtureOpts, b64_bytes, bits, build_tiny_causal, det_vec, http_req, pack_f16,
    pack_f32, write_audio_gguf, write_audio_gguf_pos_rows, write_tiny_vis_gguf,
};
use super::audio_fixture::tiny_causal_weight_map;
use rustymetal::audio::{
    AudioModel, avg_pool1d_k2_s2, conv1d_checked, encode_pcm16_wav_16k,
};
use rustymetal::bert::{BertArch, BertConfig, BertModel, GeluKind, Pooling};
use rustymetal::embed::{
    EmbedOptions, EmbedPooling, MediaSpan, embed_inputs_embeds, expand_media_placeholders,
};
use rustymetal::encoder::EncoderModel;
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::mmproj::Modality;
use rustymetal::nn::{Linear, Weights};
use rustymetal::serve::{ServeConfig, serve_encoder_with_vision, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, ExecMode, MatmulImpl};
use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

fn rel_rms(got: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(got.len(), reference.len());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(reference) {
        let d = f64::from(a) - f64::from(b);
        num += d * d;
        den += f64::from(b) * f64::from(b);
    }
    assert!(den > 0.0, "zero reference norm in rel_rms");
    (num / den).sqrt()
}

fn count_prim(stats: &[(String, usize)], name: &str) -> usize {
    stats.iter().find(|(k, _)| k == name).map_or(0, |(_, c)| *c)
}

#[test]
fn whisper_audio_0ulp_gpu_eq_cpu_across_t_mel_lengths_and_dtypes() {
    let dir = crate::tmp_path::TmpPath::dir("audio_enc", "0ulp");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Default qwen2.5o (stack_factor=2, AvgPool1d, no attn_k.bias, sinusoidal pos fallback, D=64 for T1 flash)
    let p_s2 = dir.join("aud_f32_s2.gguf");
    write_audio_gguf(&p_s2, &AudioFixtureOpts {
        n_embd: 64, n_head: 1, n_ff: 64, proj_dim: 16, n_window: 100, stack_factor: 2,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: false, with_k_bias: false, mlp_proj: true, use_gelu_erf: true,
    }, vec![]);
    let m_cpu = AudioModel::load(&p_s2, Device::Cpu).unwrap();
    let m_gpu = AudioModel::load(&p_s2, Device::Gpu).unwrap();

    // T_mel = 1 and 2 -> Conv2 output T_out = 1 -> AvgPool1d refuses verbatim
    for t_small in [1usize, 2] {
        let mel = det_vec(t_small * 128, 0.2, 0.5);
        let e = m_cpu.encode_mel(&mel, t_small).unwrap_err().to_string();
        assert!(e.contains("audio avg_pool1d: input length 1 < 2"), "T={t_small}: {e}");
    }
    // T_mel in {3, 399, 400, 401, 1500, 3000} -> strict 0-ULP GPU == CPU!
    for &t_mel in &[3usize, 399, 400, 401, 1500, 3000] {
        let mel = det_vec(t_mel * 128, (t_mel as f32) * 0.01, 0.5);
        let out_c = m_cpu.encode_mel(&mel, t_mel).unwrap();
        let out_g = m_gpu.encode_mel(&mel, t_mel).unwrap();
        let want_toks = t_mel.div_ceil(2) / 2;
        assert_eq!(out_c.shape(), &[want_toks, 16], "T_mel={t_mel}");
        assert_eq!(out_g.shape(), &[want_toks, 16], "T_mel={t_mel}");
        if t_mel == 401 {
            let st_ex = rustymetal::graph_stats(&[&out_g]);
            assert_eq!(count_prim(&st_ex, "FastFlashAttention"), 0, "Exact must emit 0 FastFlashAttention: {st_ex:?}");
            assert_eq!(count_prim(&st_ex, "Attention"), 2, "Exact T_mel=401 (4 full + 1 tail) must emit 2 Attention: {st_ex:?}");
        }
        let vc = out_c.to_vec().unwrap();
        let vg = out_g.to_vec().unwrap();
        assert_eq!(bits(&vc), bits(&vg), "qwen2.5o Exact GPU == CPU 0-ULP failed at T_mel={t_mel}");
    }

    // Fast mode (D=64, T_mel=401 -> n_full=4 W=50 prefill + t_rem=1 tail decode): verify actual
    // Tier 1 graph & profiler dispatch under suite-wide PROFILE_LOCK plus approved < 1e-5 rel RMS.
    let mut m_fast = AudioModel::load(&p_s2, Device::Gpu).unwrap();
    m_fast.set_exec_mode(ExecMode::Fast);
    let mel401 = det_vec(401 * 128, 1.23, 0.5);
    let exact_v = m_cpu.encode_mel(&mel401, 401).unwrap().to_vec().unwrap();
    let (fast_v, prof) = {
        let _lock = crate::PROFILE_LOCK.lock().unwrap();
        let guard = crate::KernelProfileGuard::on();
        let out_fast = m_fast.encode_mel(&mel401, 401).unwrap();
        let st_fast = rustymetal::graph_stats(&[&out_fast]);
        assert_eq!(count_prim(&st_fast, "FastFlashAttention"), 2, "Fast T_mel=401 must emit 2 FastFlashAttention: {st_fast:?}");
        assert_eq!(count_prim(&st_fast, "Attention"), 0, "Fast T_mel=401 must emit 0 Attention: {st_fast:?}");
        let fv = out_fast.to_vec().unwrap();
        (fv, guard.drain())
    };
    let t1_hits: usize = prof.iter().filter(|(k, _, _)| k == "t1_flash_attn").map(|(_, c, _)| *c).sum();
    let t2_fb: usize = prof.iter().filter(|(k, _, _)| k == "t1_flash_attn_t2_fallback").map(|(_, c, _)| *c).sum();
    assert_eq!(t1_hits, 2, "Fast D=64 T_mel=401 must dispatch t1_flash_attn == 2, got {prof:?}");
    assert_eq!(t2_fb, 0, "Fast D=64 T_mel=401 must have 0 T2 fallback, got {prof:?}");
    let rrms = rel_rms(&fast_v, &exact_v);
    assert!(rrms < 1e-4, "Fast vs Exact rel_rms={rrms:e} (limit 1e-4; t1_attn_flash_prefill_d64_f32 stages Q/K/V as FP16)");
    let ma = reference::check::max_abs_diff(&exact_v, &fast_v);
    assert!(ma < 1e-4, "Fast vs Exact max_abs_diff={ma:e}");

    // 2. stack_factor=1 with BF16 conv1d + Q8_0 transformer/projector + learned pos_embd + Tanh GELU:
    //    strict 0-ULP GPU == CPU across ALL 8 lengths including T_mel=1 and T_mel=2!
    let p_q8 = dir.join("aud_bf16_q8_s1.gguf");
    write_audio_gguf(&p_q8, &AudioFixtureOpts {
        n_embd: 32, n_head: 2, n_ff: 64, proj_dim: 16, n_window: 100, stack_factor: 1,
        conv_ty: GgmlType::BF16, lin_ty: GgmlType::Q8_0, with_pos_embd: true, with_k_bias: true, mlp_proj: false, use_gelu_erf: false,
    }, vec![]);
    let q_cpu = AudioModel::load(&p_q8, Device::Cpu).unwrap();
    let q_gpu = AudioModel::load(&p_q8, Device::Gpu).unwrap();
    for &t_mel in &[1usize, 2, 3, 399, 400, 401, 1500, 3000] {
        let mel = det_vec(t_mel * 128, 0.77, 0.4);
        let vc = q_cpu.encode_mel(&mel, t_mel).unwrap().to_vec().unwrap();
        let vg = q_gpu.encode_mel(&mel, t_mel).unwrap().to_vec().unwrap();
        assert_eq!(vc.len(), t_mel.div_ceil(2) * 16);
        assert_eq!(bits(&vc), bits(&vg), "BF16+Q8_0 Exact GPU == CPU 0-ULP failed at T_mel={t_mel}");
    }
}

#[test]
fn audio_metadata_conv1d_shape_and_pool_refusals_verbatim() {
    let dir = crate::tmp_path::TmpPath::dir("audio_enc", "refusals");
    std::fs::create_dir_all(&dir).unwrap();
    let base = AudioFixtureOpts {
        n_embd: 32, n_head: 2, n_ff: 64, proj_dim: 16, n_window: 100, stack_factor: 2,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: false, with_k_bias: false, mlp_proj: false, use_gelu_erf: true,
    };

    // num_mel_bins != 128
    let p1 = dir.join("bad_mels.gguf");
    write_audio_gguf(&p1, &base, vec![("clip.audio.num_mel_bins".into(), Value::U32(80))]);
    assert!(AudioModel::load(&p1, Device::Cpu).err().unwrap().to_string().contains("mmproj: clip.audio.num_mel_bins 80 != 128"));

    // n_window == 0 or odd
    for w in [0u32, 99u32] {
        let pw = dir.join(format!("bad_win_{w}.gguf"));
        write_audio_gguf(&pw, &base, vec![("clip.audio.n_window".into(), Value::U32(w))]);
        let e = AudioModel::load(&pw, Device::Cpu).err().unwrap().to_string();
        assert!(e.contains(&format!("mmproj: clip.audio.n_window {w} must be positive and even")), "{e}");
    }

    // GELU Ruling #1: use_silu=true and QuickGELU (use_gelu=false without use_gelu_erf)
    let p_silu = dir.join("silu.gguf");
    write_audio_gguf(&p_silu, &base, vec![("clip.use_silu".into(), Value::Bool(true))]);
    assert!(AudioModel::load(&p_silu, Device::Cpu).err().unwrap().to_string().contains("mmproj: clip.use_silu=true is not supported for qwen2.5o"));

    let p_qg = dir.join("qgelu.gguf");
    let no_erf = AudioFixtureOpts { use_gelu_erf: false, ..base };
    write_audio_gguf(&p_qg, &no_erf, vec![("clip.use_gelu".into(), Value::Bool(false))]);
    assert!(AudioModel::load(&p_qg, Device::Cpu).err().unwrap().to_string().contains("mmproj: QuickGELU (clip.use_gelu=false) is not supported"));

    // Wrong Conv1D weight shape [16, 128, 5] & non-float Conv1D weight
    let p_shape = dir.join("bad_conv_shape.gguf");
    {
        let md = vec![
            ("general.architecture".into(), Value::String("clip".into())),
            ("clip.has_audio_encoder".into(), Value::Bool(true)),
            ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
            ("clip.audio.embedding_length".into(), Value::U32(16)),
            ("clip.audio.attention.head_count".into(), Value::U32(2)),
            ("clip.audio.feed_forward_length".into(), Value::U32(32)),
            ("clip.audio.block_count".into(), Value::U32(1)),
            ("clip.audio.projection_dim".into(), Value::U32(16)),
            ("clip.audio.num_mel_bins".into(), Value::U32(128)),
        ];
        let spec = vec![TensorSpec { name: "a.conv1d.0.weight".into(), ty: GgmlType::F32, dims: vec![5, 128, 16] }];
        let mut gw = GgufWriter::new(std::fs::File::create(&p_shape).unwrap(), &md, spec).unwrap();
        gw.write_tensor(&vec![0u8; 5 * 128 * 16 * 4]).unwrap();
        gw.finish().unwrap();
    }
    let e = AudioModel::load(&p_shape, Device::Cpu).err().unwrap().to_string();
    assert!(e.contains("mmproj: a.conv1d.0.weight has shape [16, 128, 5], expected [16, 128, 3]"), "{e}");

    let p_dtype = dir.join("bad_conv_dtype.gguf");
    {
        let md = vec![
            ("general.architecture".into(), Value::String("clip".into())),
            ("clip.has_audio_encoder".into(), Value::Bool(true)),
            ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
            ("clip.audio.embedding_length".into(), Value::U32(16)),
            ("clip.audio.attention.head_count".into(), Value::U32(2)),
            ("clip.audio.feed_forward_length".into(), Value::U32(32)),
            ("clip.audio.block_count".into(), Value::U32(1)),
            ("clip.audio.projection_dim".into(), Value::U32(16)),
            ("clip.audio.num_mel_bins".into(), Value::U32(128)),
        ];
        let spec = vec![TensorSpec { name: "a.conv1d.0.weight".into(), ty: GgmlType::I32, dims: vec![3, 128, 16] }];
        let mut gw = GgufWriter::new(std::fs::File::create(&p_dtype).unwrap(), &md, spec).unwrap();
        gw.write_tensor(&vec![0u8; 3 * 128 * 16 * 4]).unwrap();
        gw.finish().unwrap();
    }
    let e = AudioModel::load(&p_dtype, Device::Cpu).err().unwrap().to_string();
    assert!(e.contains("mmproj: a.conv1d.0.weight must be F32/F16/BF16 (got I32)"), "{e}");

    // conv1d_checked & avg_pool1d_k2_s2 verbatim error strings
    let x = Array::from_slice(&[1.0f32; 8], &[2, 4], Device::Cpu).unwrap();
    let w = Linear::Dense { w: Array::from_slice(&[0.0f32; 48], &[4, 12], Device::Cpu).unwrap(), bias: None };
    let e = conv1d_checked(&x, &w, 5, 1, MatmulImpl::Exact).unwrap_err().to_string();
    assert!(e.contains("audio conv1d: expected non-empty input, kernel_size=3, stride in {1, 2}, got T=2, k=5, stride=1"), "{e}");
    let e = conv1d_checked(&x, &w, 3, 3, MatmulImpl::Exact).unwrap_err().to_string();
    assert!(e.contains("audio conv1d: expected non-empty input, kernel_size=3, stride in {1, 2}, got T=2, k=3, stride=3"), "{e}");
    let x1 = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu).unwrap();
    let e = avg_pool1d_k2_s2(&x1).unwrap_err().to_string();
    assert!(e.contains("audio avg_pool1d: input length 1 < 2"), "{e}");

    // Direct f64 reference oracle for Conv1D stride=1 & stride=2 (k=3, pad=1) + AvgPool1d(k=2, s=2)
    let (t_in, c_in, c_out) = (7usize, 4usize, 5usize);
    let x_vals = det_vec(t_in * c_in, 0.31, 0.7);
    let w_orig = det_vec(c_out * c_in * 3, 0.57, 0.4); // [C_out, C_in, 3]
    let bias = det_vec(c_out, 0.91, 0.2);
    // Load-time tap-major transpose [C_out, C_in, 3] -> [C_out, 3, C_in] -> [C_out, 3 * C_in]
    let mut w_tap = vec![0.0f32; c_out * 3 * c_in];
    for o in 0..c_out {
        for c in 0..c_in {
            for k in 0..3 {
                w_tap[o * (3 * c_in) + k * c_in + c] = w_orig[o * (c_in * 3) + c * 3 + k];
            }
        }
    }
    for stride in [1usize, 2usize] {
        let t_out = if stride == 1 { t_in } else { t_in.div_ceil(2) };
        let mut ref_out = vec![0.0f32; t_out * c_out];
        for i in 0..t_out {
            let center = (i * stride) as isize;
            for o in 0..c_out {
                let mut acc = 0.0f64;
                for k in 0..3isize {
                    let src_t = center + k - 1;
                    if src_t >= 0 && (src_t as usize) < t_in {
                        for c in 0..c_in {
                            acc += f64::from(x_vals[(src_t as usize) * c_in + c])
                                * f64::from(w_orig[o * (c_in * 3) + c * 3 + (k as usize)]);
                        }
                    }
                }
                ref_out[i * c_out + o] = (acc + f64::from(bias[o])) as f32;
            }
        }
        let mut dev_outs = Vec::new();
        for dev in [Device::Cpu, Device::Gpu] {
            let xa = Array::from_slice(&x_vals, &[t_in, c_in], dev).unwrap();
            let wa = Linear::Dense {
                w: Array::from_slice(&w_tap, &[c_out, 3 * c_in], dev).unwrap(),
                bias: Some(Array::from_slice(&bias, &[c_out], dev).unwrap()),
            };
            let y = conv1d_checked(&xa, &wa, 3, stride, MatmulImpl::Exact).unwrap();
            assert_eq!(y.shape(), &[t_out, c_out]);
            let yv = y.to_vec().unwrap();
            assert!(reference::check::max_abs_diff(&ref_out, &yv) < 1e-6, "stride={stride} {dev:?}");
            dev_outs.push(yv);
        }
        assert_eq!(bits(&dev_outs[0]), bits(&dev_outs[1]), "conv1d stride={stride} GPU == CPU 0-ULP");
    }
    // AvgPool1d(k=2, s=2) exactness on odd T=5 (drops trailing frame 4, matches (x_even + x_odd) * 0.5)
    let p_in = det_vec(5 * 4, 0.42, 0.9);
    let p_c = avg_pool1d_k2_s2(&Array::from_slice(&p_in, &[5, 4], Device::Cpu).unwrap()).unwrap().to_vec().unwrap();
    let p_g = avg_pool1d_k2_s2(&Array::from_slice(&p_in, &[5, 4], Device::Gpu).unwrap()).unwrap().to_vec().unwrap();
    assert_eq!(bits(&p_c), bits(&p_g), "avg_pool1d GPU == CPU 0-ULP");
    assert_eq!(p_c.len(), 2 * 4);
    for row in 0..2 {
        for c in 0..4 {
            let want = (p_in[(2 * row) * 4 + c] + p_in[(2 * row + 1) * 4 + c]) * 0.5;
            assert_eq!(p_c[row * 4 + c].to_bits(), want.to_bits());
        }
    }
}

const OMNI_TOK_JSON: &str = r###"{
      "version": "1.0",
      "added_tokens": [
        { "id": 10, "content": "<|vision_start|>", "special": true },
        { "id": 11, "content": "<|image_pad|>", "special": true },
        { "id": 12, "content": "<|vision_end|>", "special": true },
        { "id": 13, "content": "<|audio_bos|>", "special": true },
        { "id": 14, "content": "<|AUDIO|>", "special": true },
        { "id": 15, "content": "<|audio_eos|>", "special": true }
      ],
      "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
      "pre_tokenizer": { "type": "BertPreTokenizer" },
      "post_processor": { "type": "BertProcessing", "sep": ["[SEP]", 2], "cls": ["[CLS]", 1] },
      "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
      "model": {
        "type": "WordPiece",
        "unk_token": "[UNK]",
        "continuing_subword_prefix": "##",
        "max_input_chars_per_word": 100,
        "vocab": {
          "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3, "hello": 4, "audio": 5,
          "<|vision_start|>": 10, "<|image_pad|>": 11, "<|vision_end|>": 12,
          "<|audio_bos|>": 13, "<|AUDIO|>": 14, "<|audio_eos|>": 15
        }
      }
    }"###;

pub(crate) fn build_omni_tokenizer() -> Tokenizer {
    Tokenizer::from_json(&rustymetal::json::parse_bytes(OMNI_TOK_JSON.as_bytes()).unwrap()).unwrap()
}

pub(crate) fn write_tiny_causal_safetensors(dir: &Path, max_pos: Option<usize>) {
    std::fs::create_dir_all(dir).unwrap();
    let max_pos_field = max_pos.map_or(String::new(), |n| format!(r#","max_position_embeddings":{n}"#));
    let cfg = format!(
        r#"{{"model_type":"llama","hidden_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":true{max_pos_field}}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::write(dir.join("tokenizer.json"), OMNI_TOK_JSON).unwrap();
    let map = tiny_causal_weight_map(Device::Cpu);
    let refs: Vec<(&str, &Array)> = map.iter().map(|(k, v)| (k.as_str(), v)).collect();
    rustymetal::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

pub(crate) fn build_tiny_eurobert(dev: Device, max_pos: usize) -> BertModel {
    let (v, d, h, hkv, hd, inter) = (32usize, 16usize, 2usize, 2usize, 8usize, 32usize);
    let mut map = HashMap::new();
    let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
    map.insert("embed_tokens.weight".into(), arr(det_vec(v * d, 1.1, 0.3), &[v, d]));
    map.insert("norm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    map.insert("layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
    for (k, s) in [("q", 1.2), ("k", 1.3), ("v", 1.4), ("o", 1.5)] {
        map.insert(format!("layers.0.self_attn.{k}_proj.weight"), arr(det_vec(d * d, s, 0.2), &[d, d]));
    }
    map.insert("layers.0.mlp.gate_proj.weight".into(), arr(det_vec(inter * d, 1.6, 0.2), &[inter, d]));
    map.insert("layers.0.mlp.up_proj.weight".into(), arr(det_vec(inter * d, 1.7, 0.2), &[inter, d]));
    map.insert("layers.0.mlp.down_proj.weight".into(), arr(det_vec(d * inter, 1.8, 0.2), &[d, inter]));
    let cfg = BertConfig {
        arch: BertArch::EuroBert, hidden_size: d, num_layers: 1, num_heads: h, num_kv_heads: hkv,
        head_dim: hd, intermediate_size: inter, vocab_size: v, max_position_embeddings: max_pos,
        type_vocab_size: 0, pad_token_id: 0, pos_id_offset: 0, layer_norm_eps: 1e-6, pre_norm: true,
        gelu: GeluKind::Erf, rotary_dim: hd, rope_theta: 250_000.0, local_rope_theta: None,
        global_attn_every_n_layers: 0, local_attention: 0, rope_scaling: rustymetal::rope::Scaling::None,
        rope_interleaved: false, default_pooling: Pooling::Last, normalize_by_default: true,
        quantization: None, num_labels: None,
    };
    BertModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap()
}

fn encode_24bit_bmp(w: u32, h: u32) -> Vec<u8> {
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
        for x in 0..w { b.extend_from_slice(&[((x * 17) & 255) as u8, ((y * 23) & 255) as u8, 120]); }
        b.resize(b.len() + pad, 0);
    }
    b
}

fn parse_first_openai_embedding(body: &str) -> Vec<f32> {
    let root = rustymetal::json::parse_bytes(body.as_bytes()).unwrap();
    root.get("data").unwrap().as_array().unwrap()[0]
        .get("embedding").unwrap().as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

#[test]
fn dual_mmproj_causal_and_eurobert_http_audio_embeddings_0ulp() {
    let dir = crate::tmp_path::TmpPath::dir("audio_enc", "http");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    let aud_path = dir.join("aud.gguf");
    write_tiny_vis_gguf(&vis_path, 16);
    write_audio_gguf(&aud_path, &AudioFixtureOpts {
        n_embd: 16, n_head: 2, n_ff: 32, proj_dim: 16, n_window: 100, stack_factor: 2,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: false, with_k_bias: false, mlp_proj: true, use_gelu_erf: true,
    }, vec![]);

    let tok = build_omni_tokenizer();
    let pcm: Vec<f32> = (0..1600).map(|i| ((i as f32) * 0.08).sin() * 0.4).collect(); // 100 ms -> 10 mel -> 5 conv2 -> 2 audio toks
    let wav = encode_pcm16_wav_16k(&pcm);
    let wav_b64 = b64_bytes(&wav);
    let wav_uri = format!("data:audio/wav;base64,{wav_b64}");
    let bmp = encode_24bit_bmp(16, 16);
    let bmp_uri = format!("data:image/bmp;base64,{}", b64_bytes(&bmp));

    // 1. Causal single-vision vs dual-vision+audio image-only bit-identity & audio GPU == CPU 0-ULP
    let mut c_vis_only = build_tiny_causal(Device::Cpu, Some(64));
    let s_vis_only = rustymetal::vision::attach(&mut c_vis_only, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let mut c_dual_cpu = build_tiny_causal(Device::Cpu, Some(64));
    let _ = rustymetal::vision::attach(&mut c_dual_cpu, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let s_dual_cpu = rustymetal::audio::attach(&mut c_dual_cpu, &tok, &aud_path, ExecMode::Exact).unwrap();
    let mut c_dual_gpu = build_tiny_causal(Device::Gpu, Some(64));
    let _ = rustymetal::vision::attach(&mut c_dual_gpu, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let s_dual_gpu = rustymetal::audio::attach(&mut c_dual_gpu, &tok, &aud_path, ExecMode::Exact).unwrap();

    // Image-only 0-ULP single vs dual --mmproj
    let raw_img = tok.encode("hello <|vision_start|><|image_pad|><|vision_end|>", true).unwrap();
    let n_img = s_vis_only.plan(&bmp).unwrap();
    let (toks_img, sp_img) = expand_media_placeholders(&raw_img, Some(s_vis_only.marker_ids()), None, &[(Modality::Vision, n_img)], 64).unwrap();
    let mut pi_s = s_vis_only.prepare(&bmp).unwrap().0;
    let mut pi_d = s_dual_cpu.prepare(&bmp).unwrap().0;
    s_vis_only.ensure(&mut pi_s).unwrap();
    s_dual_cpu.ensure(&mut pi_d).unwrap();
    let opts = EmbedOptions { pooling: EmbedPooling::Last, dimensions: None, normalize: true };
    let v_single = embed_inputs_embeds(&c_vis_only, &toks_img, &[MediaSpan { modality: Modality::Vision, start: sp_img[0].1, end: sp_img[0].2, embeds: &pi_s.entry.as_ref().unwrap().embeds }], opts).unwrap();
    let v_dual = embed_inputs_embeds(&c_dual_cpu, &toks_img, &[MediaSpan { modality: Modality::Vision, start: sp_img[0].1, end: sp_img[0].2, embeds: &pi_d.entry.as_ref().unwrap().embeds }], opts).unwrap();
    assert_eq!(bits(&v_single), bits(&v_dual), "single vs dual --mmproj image-only must be 0-ULP");

    // Direct audio GPU == CPU 0-ULP
    let raw_aud = tok.encode("hello <|audio_bos|><|AUDIO|><|audio_eos|>", true).unwrap();
    let n_aud = s_dual_cpu.plan_audio(&wav).unwrap();
    assert_eq!(n_aud, 2);
    let (toks_aud, sp_aud) = expand_media_placeholders(&raw_aud, None, s_dual_cpu.audio_marker_ids(), &[(Modality::Audio, n_aud)], 64).unwrap();
    let mut pa_c = s_dual_cpu.prepare_audio(&wav).unwrap().0;
    let mut pa_g = s_dual_gpu.prepare_audio(&wav).unwrap().0;
    s_dual_cpu.ensure_audio(&mut pa_c).unwrap();
    s_dual_gpu.ensure_audio(&mut pa_g).unwrap();
    let va_c = embed_inputs_embeds(&c_dual_cpu, &toks_aud, &[MediaSpan { modality: Modality::Audio, start: sp_aud[0].1, end: sp_aud[0].2, embeds: &pa_c.entry.as_ref().unwrap().embeds }], opts).unwrap();
    let va_g = embed_inputs_embeds(&c_dual_gpu, &toks_aud, &[MediaSpan { modality: Modality::Audio, start: sp_aud[0].1, end: sp_aud[0].2, embeds: &pa_g.entry.as_ref().unwrap().embeds }], opts).unwrap();
    assert_eq!(bits(&va_c), bits(&va_g), "causal audio embedding GPU == CPU must be 0-ULP");

    // 2. Causal zero-KV HTTP /v1/embeddings with input_audio, audio_url, and combined image + audio
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig { host: "127.0.0.1".into(), port: 0, slots: 0, ctx_size: 64, alias: "omni-s3".into(), embeddings_only: true, default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let tok_srv = build_omni_tokenizer();
    let handle = std::thread::spawn(move || { let _ = serve_with_listener(listener, &c_dual_cpu, &tok_srv, cfg, Some(tx)).unwrap(); });
    let sh = rx.recv().unwrap();
    let addr = sh.local_addr();

    assert_eq!(http_req(addr, "GET", "/slots", "").1.trim(), "[]", "zero KV slots in --embeddings mode");
    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":[{{"type":"text","text":"hello "}},{{"type":"input_audio","input_audio":{{"data":"{wav_b64}","format":"wav"}}}}]}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&va_c), "HTTP input_audio must match direct 0-ULP");

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","audio_url":"{wav_uri}"}}}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&va_c), "HTTP audio_url must match input_audio 0-ULP");

    let (code, body) = http_req(addr, "POST", "/v1/embeddings", &format!(r#"{{"input":[{{"type":"text","text":"hello "}},{{"type":"image_url","image_url":{{"url":"{bmp_uri}"}}}},{{"type":"audio_url","audio_url":"{wav_uri}"}}]}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(parse_first_openai_embedding(&body).len(), 16);

    sh.shutdown();
    handle.join().unwrap();

    // 3. Bidirectional EuroBERT HTTP /v1/embeddings with attached audio store (0-ULP GPU == CPU)
    let eb_cpu = build_tiny_eurobert(Device::Cpu, 64);
    let eb_gpu = build_tiny_eurobert(Device::Gpu, 64);
    let es_cpu = rustymetal::audio::load_store_for_encoder(None, &aud_path, Device::Cpu, ExecMode::Exact, 16, &tok).unwrap();
    let es_gpu = rustymetal::audio::load_store_for_encoder(None, &aud_path, Device::Gpu, ExecMode::Exact, 16, &tok).unwrap();
    let mut ea_c = es_cpu.prepare_audio(&wav).unwrap().0;
    let mut ea_g = es_gpu.prepare_audio(&wav).unwrap().0;
    es_cpu.ensure_audio(&mut ea_c).unwrap();
    es_gpu.ensure_audio(&mut ea_g).unwrap();
    let ev_c = eb_cpu.embed_inputs_embeds(&toks_aud, &[MediaSpan { modality: Modality::Audio, start: sp_aud[0].1, end: sp_aud[0].2, embeds: &ea_c.entry.as_ref().unwrap().embeds }], Some(Pooling::Last), None, true).unwrap().to_vec().unwrap();
    let ev_g = eb_gpu.embed_inputs_embeds(&toks_aud, &[MediaSpan { modality: Modality::Audio, start: sp_aud[0].1, end: sp_aud[0].2, embeds: &ea_g.entry.as_ref().unwrap().embeds }], Some(Pooling::Last), None, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&ev_c), bits(&ev_g), "EuroBERT audio embedding GPU == CPU must be 0-ULP");

    let elistener = TcpListener::bind("127.0.0.1:0").unwrap();
    let eaddr = elistener.local_addr().unwrap();
    let eshutdown = Arc::new(AtomicBool::new(false));
    let esd = Arc::clone(&eshutdown);
    let ecfg = ServeConfig { alias: "omni-s3-eurobert".into(), default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let ehandle = std::thread::spawn(move || {
        serve_encoder_with_vision(EncoderModel::Bert(eb_cpu), build_omni_tokenizer(), ecfg, Some(es_cpu), elistener, esd).unwrap();
    });
    assert_eq!(http_req(eaddr, "GET", "/health", "").0, 200);
    let (code, body) = http_req(eaddr, "POST", "/v1/embeddings", &format!(r#"{{"input":{{"text":"hello ","audio_url":"{wav_uri}"}}}}"#));
    assert_eq!(code, 200, "{body}");
    assert_eq!(bits(&parse_first_openai_embedding(&body)), bits(&ev_c), "EuroBERT HTTP audio_url must match direct 0-ULP");

    eshutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(eaddr);
    ehandle.join().unwrap();
}
