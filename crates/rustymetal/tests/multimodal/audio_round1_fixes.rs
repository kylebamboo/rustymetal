#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Round 1 fix regressions for `mmproj-multimodal-s3`:
//! - `audio::attach` causal host-architecture admission (`Gemma 4` / `Qwen4` refused strictly before
//!   `AudioModel::load`) + `vision::attach` guard against overwriting an existing audio `MediaStore`
//! - Read-only `AudioModel::config()` getter + shared `<= 1500` token cap & `position_embd` row
//!   bound validation on `AudioModel::encode_mel` and `AudioModel::plan_wav` before Conv1 allocation
//! - Production Conv1 + Conv2 stem (`AudioModel::load` raw GGUF `[C_out, C_in, 3]` in `F32`, `F16`,
//!   `BF16`) `0-ULP` parity against ordered single-chain `reference::ops::fma` + separate bias add
//!   oracle on asymmetric taps, odd/even lengths, and the `2^-24` split-tap cancellation vector,
//!   plus full `F16` tower `0-ULP` GPU == CPU across all 8 `T_mel` lengths
//! - Host T0 `sinusoidal_pos_table` exact golden bits

use crate::audio_encoder::{
    AudioFixtureOpts, bits, build_omni_tokenizer, build_tiny_causal, det_vec, pack_f16, pack_f32,
    write_audio_gguf, write_audio_gguf_pos_rows, write_tiny_vis_gguf,
};
use crate::gemma4_safetensors;
use crate::qwen4_vision::tiny_qwen4;
use crate::tmp_path::TmpPath;
use rustymetal::audio::whisper::sinusoidal_pos_table;
use rustymetal::audio::{AudioModel, encode_pcm16_wav_16k};
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::LlamaModel;
use rustymetal::{Device, ExecMode};
use std::path::Path;

fn pack_bf16_rne(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&x| reference::fp::f32_to_bf16(x).to_le_bytes())
        .collect()
}

fn quant_roundtrip(v: f32, ty: GgmlType) -> f32 {
    match ty {
        GgmlType::F32 => v,
        GgmlType::F16 => reference::fp::f16_to_f32(reference::fp::f32_to_f16(v)),
        GgmlType::BF16 => reference::fp::bf16_to_f32(reference::fp::f32_to_bf16(v)),
        _ => unreachable!(),
    }
}

/// Independent ordered single-chain `reference::ops::fma` + separate `reference::ops::add` bias
/// oracle over raw GGUF `[C_out, C_in, 3]` weights (`w_raw[o * c_in * 3 + c * 3 + tap]`).
#[allow(clippy::too_many_arguments)]
fn conv1d_ordered_fma_oracle(
    x: &[f32],
    t_in: usize,
    c_in: usize,
    w_raw: &[f32],
    bias: &[f32],
    c_out: usize,
    stride: usize,
    w_ty: GgmlType,
) -> Vec<f32> {
    let t_out = if stride == 1 { t_in } else { t_in.div_ceil(2) };
    let mut out = vec![0.0f32; t_out * c_out];
    for i in 0..t_out {
        let center = (i * stride) as isize;
        for o in 0..c_out {
            let mut acc = 0.0f32;
            for tap in 0..3isize {
                let src_t = center + tap - 1;
                for c in 0..c_in {
                    let xv = if src_t >= 0 && (src_t as usize) < t_in {
                        quant_roundtrip(x[(src_t as usize) * c_in + c], w_ty)
                    } else {
                        0.0f32
                    };
                    let wv = quant_roundtrip(w_raw[o * (c_in * 3) + c * 3 + (tap as usize)], w_ty);
                    acc = reference::ops::fma(xv, wv, acc);
                }
            }
            out[i * c_out + o] = reference::ops::add(acc, bias[o]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_custom_stem_gguf(
    path: &Path,
    e: usize,
    conv_ty: GgmlType,
    w1_raw: &[f32],
    b1: &[f32],
    w2_raw: &[f32],
    b2: &[f32],
) {
    let pack = |vals: &[f32]| -> Vec<u8> {
        match conv_ty {
            GgmlType::F32 => pack_f32(vals),
            GgmlType::F16 => pack_f16(vals),
            GgmlType::BF16 => pack_bf16_rne(vals),
            _ => unreachable!(),
        }
    };
    let ff = e;
    let pdim = e;
    let ts: Vec<(String, GgmlType, Vec<usize>, Vec<u8>)> = vec![
        // ggml dims are innermost-first: [3, C_in, C_out] -> TensorInfo::shape() == [C_out, C_in, 3]
        ("a.conv1d.0.weight".into(), conv_ty, vec![3, 128, e], pack(w1_raw)),
        ("a.conv1d.0.bias".into(), GgmlType::F32, vec![e], pack_f32(b1)),
        ("a.conv1d.1.weight".into(), conv_ty, vec![3, e, e], pack(w2_raw)),
        ("a.conv1d.1.bias".into(), GgmlType::F32, vec![e], pack_f32(b2)),
        ("a.blk.0.ln1.weight".into(), GgmlType::F32, vec![e], pack_f32(&vec![1.0; e])),
        ("a.blk.0.ln1.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("a.blk.0.attn_q.weight".into(), GgmlType::F32, vec![e, e], pack_f32(&vec![0.0; e * e])),
        ("a.blk.0.attn_q.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("a.blk.0.attn_k.weight".into(), GgmlType::F32, vec![e, e], pack_f32(&vec![0.0; e * e])),
        ("a.blk.0.attn_v.weight".into(), GgmlType::F32, vec![e, e], pack_f32(&vec![0.0; e * e])),
        ("a.blk.0.attn_v.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("a.blk.0.attn_out.weight".into(), GgmlType::F32, vec![e, e], pack_f32(&vec![0.0; e * e])),
        ("a.blk.0.attn_out.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("a.blk.0.ln2.weight".into(), GgmlType::F32, vec![e], pack_f32(&vec![1.0; e])),
        ("a.blk.0.ln2.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("a.blk.0.ffn_up.weight".into(), GgmlType::F32, vec![e, ff], pack_f32(&vec![0.0; e * ff])),
        ("a.blk.0.ffn_up.bias".into(), GgmlType::F32, vec![ff], pack_f32(&vec![0.0; ff])),
        ("a.blk.0.ffn_down.weight".into(), GgmlType::F32, vec![ff, e], pack_f32(&vec![0.0; ff * e])),
        ("a.blk.0.ffn_down.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("a.post_ln.weight".into(), GgmlType::F32, vec![e], pack_f32(&vec![1.0; e])),
        ("a.post_ln.bias".into(), GgmlType::F32, vec![e], pack_f32(&vec![0.0; e])),
        ("mm.a.0.weight".into(), GgmlType::F32, vec![e, pdim], pack_f32(&vec![0.0; e * pdim])),
        ("mm.a.0.bias".into(), GgmlType::F32, vec![pdim], pack_f32(&vec![0.0; pdim])),
    ];
    let md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_audio_encoder".into(), Value::Bool(true)),
        ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
        ("clip.audio.embedding_length".into(), Value::U32(e as u32)),
        ("clip.audio.attention.head_count".into(), Value::U32(1)),
        ("clip.audio.feed_forward_length".into(), Value::U32(ff as u32)),
        ("clip.audio.block_count".into(), Value::U32(1)),
        ("clip.audio.projection_dim".into(), Value::U32(pdim as u32)),
        ("clip.audio.num_mel_bins".into(), Value::U32(128)),
        ("clip.audio.n_window".into(), Value::U32(100)),
        ("clip.audio.stack_factor".into(), Value::U32(1)),
        ("clip.audio.attention.layer_norm_epsilon".into(), Value::F32(1e-5)),
        ("clip.use_gelu".into(), Value::Bool(true)),
    ];
    let specs: Vec<TensorSpec> = ts
        .iter()
        .map(|(n, ty, d, _)| TensorSpec { name: n.clone(), ty: *ty, dims: d.clone() })
        .collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, _, _, bytes) in &ts {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn audio_attach_refuses_gemma4_and_qwen4_and_vision_attach_guards_existing_audio_store() {
    let dir = TmpPath::dir("audio_r1", "attach_host");
    std::fs::create_dir_all(&dir).unwrap();
    let tok = build_omni_tokenizer();
    let missing_path = dir.join("does_not_exist.gguf");
    let want_msg = "--mmproj: a qwen2.5o audio projector does not belong to this model architecture";

    // 1. Gemma 4 refused strictly BEFORE AudioModel::load (even with a non-existent path).
    let g4_dir = dir.join("gemma4");
    gemma4_safetensors::write_single(&g4_dir, &gemma4_safetensors::config_json(), &gemma4_safetensors::tensors());
    let mut g4 = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    assert!(g4.gemma4.is_some());
    let e = rustymetal::audio::attach(&mut g4, &tok, &missing_path, ExecMode::Exact).err().unwrap().to_string();
    assert!(e.contains(want_msg), "Gemma 4 refusal: {e}");
    assert!(g4.media.is_none());

    // 2. Qwen4 refused strictly BEFORE AudioModel::load (even with a real audio GGUF matching hidden_size).
    let q4_path = dir.join("qwen4.gguf");
    let md = vec![("qwen4exp.rope.dimension_sections".into(), Value::Array(rustymetal::gguf::ArrayValue::U32(vec![3, 3, 2, 0])))];
    tiny_qwen4::write(&q4_path, &md).unwrap();
    let mut q4 = rustymetal::gguf::Gguf::open(&q4_path, Device::Cpu).unwrap().load_model().unwrap();
    assert!(q4.qwen4.is_some());
    let aud_q4 = dir.join("aud_q4.gguf");
    write_audio_gguf(&aud_q4, &AudioFixtureOpts {
        n_embd: 16, n_head: 2, n_ff: 32, proj_dim: q4.config.hidden_size, n_window: 100, stack_factor: 2,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: false, with_k_bias: false, mlp_proj: false, use_gelu_erf: true,
    }, vec![]);
    let e = rustymetal::audio::attach(&mut q4, &tok, &missing_path, ExecMode::Exact).err().unwrap().to_string();
    assert!(e.contains(want_msg), "Qwen4 pre-load refusal: {e}");
    let e = rustymetal::audio::attach(&mut q4, &tok, &aud_q4, ExecMode::Exact).err().unwrap().to_string();
    assert!(e.contains(want_msg), "Qwen4 real-gguf refusal: {e}");
    assert!(q4.media.is_none());

    // 3. vision::attach guards against silently clobbering an existing audio MediaStore.
    let aud_16 = dir.join("aud_16.gguf");
    let vis_16 = dir.join("vis_16.gguf");
    write_audio_gguf(&aud_16, &AudioFixtureOpts {
        n_embd: 16, n_head: 2, n_ff: 32, proj_dim: 16, n_window: 100, stack_factor: 2,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: false, with_k_bias: false, mlp_proj: false, use_gelu_erf: true,
    }, vec![]);
    write_tiny_vis_gguf(&vis_16, 16);
    let mut causal = build_tiny_causal(Device::Cpu, Some(64));
    let _ = rustymetal::audio::attach(&mut causal, &tok, &aud_16, ExecMode::Exact).unwrap();
    let e = rustymetal::vision::attach(&mut causal, &tok, &vis_16, ExecMode::Exact, (None, None)).err().unwrap().to_string();
    assert!(e.contains("attach vision projector before audio projector"), "{e}");
    assert!(causal.media.as_ref().is_some_and(|s| s.has_audio()));
}

#[test]
fn audio_encode_mel_enforces_1500_token_cap_and_pos_embd_bound_before_conv1() {
    let dir = TmpPath::dir("audio_r1", "cap_and_pos");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Long learned position table (1,501 rows) + stack_factor=1: encode_mel(3,001 frames)
    //    must still fail closed verbatim with "> 1500" cap BEFORE Conv1 allocation.
    let p_long = dir.join("aud_pos1501_s1.gguf");
    write_audio_gguf_pos_rows(&p_long, &AudioFixtureOpts {
        n_embd: 16, n_head: 2, n_ff: 32, proj_dim: 16, n_window: 100, stack_factor: 1,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: true, with_k_bias: false, mlp_proj: false, use_gelu_erf: true,
    }, 1501, vec![]);
    let m_long = AudioModel::load(&p_long, Device::Cpu).unwrap();
    assert_eq!(m_long.config().n_window, 100);
    assert_eq!(m_long.config().stack_factor, 1);
    let mel3001 = vec![0.0f32; 3001 * 128];
    let e = m_long.encode_mel(&mel3001, 3001).unwrap_err().to_string();
    assert!(e.contains("audio clip produces 1501 tokens (at most 1500)"), "{e}");

    // 2. Short learned position table (100 rows): both plan_wav and encode_mel enforce the
    //    shared position-table row bound before Conv1 allocation.
    let p_short = dir.join("aud_pos100_s1.gguf");
    write_audio_gguf_pos_rows(&p_short, &AudioFixtureOpts {
        n_embd: 16, n_head: 2, n_ff: 32, proj_dim: 16, n_window: 100, stack_factor: 1,
        conv_ty: GgmlType::F32, lin_ty: GgmlType::F32, with_pos_embd: true, with_k_bias: false, mlp_proj: false, use_gelu_erf: true,
    }, 100, vec![]);
    let m_short = AudioModel::load(&p_short, Device::Cpu).unwrap();
    let wav_ok = encode_pcm16_wav_16k(&vec![0.0f32; 200 * 160]); // 200 mel -> 100 conv2 rows
    assert_eq!(m_short.plan_wav(&wav_ok).unwrap(), 100);
    let wav_over = encode_pcm16_wav_16k(&vec![0.0f32; 202 * 160]); // 202 mel -> 101 conv2 rows > 100
    let e_plan = m_short.plan_wav(&wav_over).unwrap_err().to_string();
    assert!(e_plan.contains("audio sequence length 101 exceeds position table length 100"), "{e_plan}");
    let mel202 = vec![0.0f32; 202 * 128];
    let e_enc = m_short.encode_mel(&mel202, 202).unwrap_err().to_string();
    assert!(e_enc.contains("audio sequence length 101 exceeds position table length 100"), "{e_enc}");
}

#[test]
fn audio_production_stem_conv1_conv2_0ulp_ordered_fma_f32_f16_bf16_and_f16_tower() {
    let dir = TmpPath::dir("audio_r1", "stem_oracle");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Production stem (raw GGUF [C_out, C_in, 3] -> load_conv1d_linear -> host Conv1 + device Conv2)
    //    across F32, F16, and BF16 on asymmetric taps and odd (T=7) & even (T=6) lengths,
    //    verified 0-ULP on BOTH CPU and GPU against ordered single-chain reference::ops::fma + bias.
    let e = 8usize;
    for (tag, conv_ty) in [("f32", GgmlType::F32), ("f16", GgmlType::F16), ("bf16", GgmlType::BF16)] {
        let mut w1 = det_vec(e * 128 * 3, 0.21, 0.15);
        let mut b1 = det_vec(e, 0.33, 0.05);
        let mut w2 = det_vec(e * e * 3, 0.47, 0.15);
        let mut b2 = det_vec(e, 0.59, 0.05);

        // Enforce strongly asymmetric taps (tap 0, 1, 2 distinct) and, on F32, embed the exact
        // 2^-24 split-tap cancellation vector on output channel 0 of BOTH Conv1 and Conv2!
        for o in 0..e {
            for c in 0..128 {
                w1[o * 128 * 3 + c * 3] *= 1.3;
                w1[o * 128 * 3 + c * 3 + 1] *= -0.7;
                w1[o * 128 * 3 + c * 3 + 2] *= 0.4;
            }
            for c in 0..e {
                w2[o * e * 3 + c * 3] *= -1.1;
                w2[o * e * 3 + c * 3 + 1] *= 0.6;
                w2[o * e * 3 + c * 3 + 2] *= 1.5;
            }
        }
        let eps_2m24 = f32::from_bits(0x3380_0000); // 2^-24
        if conv_ty == GgmlType::F32 {
            // Conv1 channel 0: tap0=[1, 0], tap1=[2^-24, -1], tap2=[0, 0] on mel bins 0..2 -> +0.0
            // under ordered single FMA chain vs 2^-24 under split-tap summation.
            w1[..128 * 3].fill(0.0);
            w1[0] = 1.0;        // (o=0, c=0, tap=0)
            w1[1] = eps_2m24;   // (o=0, c=0, tap=1)
            w1[3 + 1] = -1.0;   // (o=0, c=1, tap=1)
            b1[0] = 0.0;
            // Conv1 channels 1 & 2 produce exact 16.0 (gelu_tanh_f32(16.0) == 16.0) at every frame,
            // feeding the exact same 2^-24 split-tap cancellation into Conv2 channel 0!
            for o in [1usize, 2usize] {
                w1[o * 128 * 3..(o + 1) * 128 * 3].fill(0.0);
                b1[o] = 16.0;
            }
            w2[..e * 3].fill(0.0);
            w2[3] = 1.0 / 16.0;             // (o=0, c=1, tap=0)
            w2[3 + 1] = eps_2m24 / 16.0;    // (o=0, c=1, tap=1)
            w2[2 * 3 + 1] = -1.0 / 16.0;    // (o=0, c=2, tap=1)
            b2[0] = 0.0;
        }

        let p = dir.join(format!("stem_{tag}.gguf"));
        write_custom_stem_gguf(&p, e, conv_ty, &w1, &b1, &w2, &b2);
        let m_cpu = AudioModel::load(&p, Device::Cpu).unwrap();
        let m_gpu = AudioModel::load(&p, Device::Gpu).unwrap();

        for t_in in [6usize, 7usize] {
            let mut mel = det_vec(t_in * 128, (t_in as f32) * 0.19, 0.5);
            if conv_ty == GgmlType::F32 {
                for t in 0..t_in {
                    mel[t * 128] = 1.0;
                    mel[t * 128 + 1] = 1.0;
                }
            }
            let c1_ref = conv1d_ordered_fma_oracle(&mel, t_in, 128, &w1, &b1, e, 1, conv_ty);
            let c1_act_ref: Vec<f32> = c1_ref.iter().map(|&v| reference::gemma4::gelu_tanh_f32(v)).collect();
            let c2_ref = conv1d_ordered_fma_oracle(&c1_act_ref, t_in, e, &w2, &b2, e, 2, conv_ty);

            if conv_ty == GgmlType::F32 {
                // Interior frame proves single FMA chain (+0.0) and kills split-tap sum (2^-24).
                assert_eq!(c1_ref[e].to_bits(), 0.0f32.to_bits(), "Conv1 oracle must hit +0.0 cancellation");
                assert_eq!(c2_ref[e].to_bits(), 0.0f32.to_bits(), "Conv2 oracle must hit +0.0 cancellation");
            }

            for (dev_name, m) in [("Cpu", &m_cpu), ("Gpu", &m_gpu)] {
                let (c1, c2) = m.forward_conv_stem(&mel, t_in).unwrap();
                let c1_v = c1.to_vec().unwrap();
                let c2_v = c2.to_vec().unwrap();
                assert_eq!(bits(&c1_v), bits(&c1_ref), "Conv1 {tag} {dev_name} T={t_in} must match ordered FMA oracle 0-ULP");
                assert_eq!(bits(&c2_v), bits(&c2_ref), "Conv2 {tag} {dev_name} T={t_in} must match ordered FMA oracle 0-ULP");
            }
        }
    }

    // 2. Full F16 tower (F16 Conv1/Conv2 + F16 transformer & projector, stack_factor=1)
    //    strict 0-ULP GPU == CPU across ALL 8 lengths T_mel in {1, 2, 3, 399, 400, 401, 1500, 3000}.
    let p_f16 = dir.join("aud_f16_s1.gguf");
    write_audio_gguf(&p_f16, &AudioFixtureOpts {
        n_embd: 32, n_head: 2, n_ff: 64, proj_dim: 16, n_window: 100, stack_factor: 1,
        conv_ty: GgmlType::F16, lin_ty: GgmlType::F16, with_pos_embd: false, with_k_bias: false, mlp_proj: true, use_gelu_erf: true,
    }, vec![]);
    let f_cpu = AudioModel::load(&p_f16, Device::Cpu).unwrap();
    let f_gpu = AudioModel::load(&p_f16, Device::Gpu).unwrap();
    for &t_mel in &[1usize, 2, 3, 399, 400, 401, 1500, 3000] {
        let mel = det_vec(t_mel * 128, 0.63, 0.35);
        let vc = f_cpu.encode_mel(&mel, t_mel).unwrap().to_vec().unwrap();
        let vg = f_gpu.encode_mel(&mel, t_mel).unwrap().to_vec().unwrap();
        assert_eq!(vc.len(), t_mel.div_ceil(2) * 16);
        assert_eq!(bits(&vc), bits(&vg), "F16 tower Exact GPU == CPU 0-ULP failed at T_mel={t_mel}");
    }
}

#[test]
fn audio_sinusoidal_pos_table_golden_bits() {
    let tab_c = sinusoidal_pos_table(16, 8, Device::Cpu).unwrap().to_vec().unwrap();
    let tab_g = sinusoidal_pos_table(16, 8, Device::Gpu).unwrap().to_vec().unwrap();
    assert_eq!(bits(&tab_c), bits(&tab_g), "sinusoidal_pos_table GPU == CPU must be 0-ULP");

    // Independent T0 golden check for n_embd=8 (half=4, denom=3.0, inv_scales = 10000^(-i/3)):
    // row[0..4] = sin(p * inv_scales[i]), row[4..8] = cos(p * inv_scales[i]).
    let log_inc = reference::rope::ln_f64(10_000.0) / 3.0;
    for p in [0usize, 1, 7] {
        let row = &tab_c[p * 8..(p + 1) * 8];
        for i in 0..4 {
            let inv = reference::rope::exp_f64(-log_inc * (i as f64));
            let (s, c) = reference::rope::sin_cos_f64((p as f64) * inv);
            assert_eq!(row[i].to_bits(), reference::fp::flush(s as f32).to_bits(), "sin p={p} i={i}");
            assert_eq!(row[4 + i].to_bits(), reference::fp::flush(c as f32).to_bits(), "cos p={p} i={i}");
        }
    }
    // Pin literal hex bit patterns at pos=0 (sin=0, cos=1) and pos=1 (i=0 -> sin(1), cos(1);
    // i=3 -> sin(1e-4), cos(1e-4)) to lock frequency order, sin/cos packing, and T0 rounding.
    assert_eq!(bits(&tab_c[0..8]), vec![
        0x0000_0000, 0x0000_0000, 0x0000_0000, 0x0000_0000,
        0x3f80_0000, 0x3f80_0000, 0x3f80_0000, 0x3f80_0000,
    ]);
    assert_eq!(tab_c[8].to_bits(), 0x3f57_6aa4);      // sin(1.0)
    assert_eq!(tab_c[8 + 4].to_bits(), 0x3f0a_5140);  // cos(1.0)
    assert_eq!(tab_c[8 + 3].to_bits(), 0x38d1_b717);  // sin(1e-4)
    assert_eq!(tab_c[8 + 7].to_bits(), 0x3f80_0000);  // cos(1e-4) rounds to 1.0f32
}
