//! Integration tests for `wsp-encoders` (`EncoderEditSession` on `GemmaEncoderModel` and
//! `T5EncoderModel`, fail-closed `BERT` refusal, 4-norm pullback, uniform-scale guard, T5 `F16`
//! narrow-back CoW GGUF export, `0-ULP` GPU == CPU & LIFO rollback, and zero-leak verification).

use crate::host::{Tensors, temp_dir};
use rustymetal::alloc;
use rustymetal::encoder::EncoderModel;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::Linear;
use rustymetal::wsp::{
    ColumnTarget, EditOp, EncoderEditSession, check_encoder_wsp_supported,
    detach_mapped_float_encoder_targets, probe_encoder_layer_exact, save_patched_encoder_gguf_cow,
};
use rustymetal::{Device, Dtype, Error};
use std::path::Path;

fn write_gguf_typed(
    path: &Path,
    md: Vec<(&str, Value)>,
    t: &Tensors,
    names: &[(String, String)],
    ty: GgmlType,
) {
    let md: Vec<(String, Value)> = md.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let specs = names
        .iter()
        .map(|(g, hf)| {
            let shape = &t.0.iter().find(|(n, ..)| n == hf).unwrap_or_else(|| panic!("{hf}")).2;
            TensorSpec { name: g.clone(), ty, dims: shape.iter().rev().copied().collect() }
        })
        .collect();
    let f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, hf) in names {
        let vals = t.get(hf);
        let bytes: Vec<u8> = match ty {
            GgmlType::F32 => vals.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => vals
                .iter()
                .flat_map(|&x| reference::fp::f32_to_f16(x).to_le_bytes())
                .collect(),
            other => panic!("unsupported test gguf ty {other:?}"),
        };
        w.write_tensor(&bytes).unwrap();
    }
    w.finish().unwrap();
}

pub(super) fn write_bert_dir(dir: &Path, model_type: &str) {
    let (v, d, h, ff) = (16, 16, 4, 24);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "{model_type}", "hidden_size": {d}, "num_hidden_layers": 1,
                "num_attention_heads": {h}, "intermediate_size": {ff}, "vocab_size": {v},
                "max_position_embeddings": 64, "type_vocab_size": 2, "layer_norm_eps": 1e-12,
                "hidden_act": "gelu", "pad_token_id": 0}}"#
        ),
    )
    .unwrap();
    let mut t = Tensors::default();
    t.push("embeddings.word_embeddings.weight", &[v, d], 1, 0.5);
    t.push("embeddings.position_embeddings.weight", &[64, d], 2, 0.1);
    t.push("embeddings.token_type_embeddings.weight", &[2, d], 3, 0.1);
    t.push("embeddings.LayerNorm.weight", &[d], 4, 1.0);
    t.push("embeddings.LayerNorm.bias", &[d], 5, 0.05);
    let lp = "encoder.layer.0";
    for (i, (n, s)) in [
        ("attention.self.query", vec![d, d]),
        ("attention.self.key", vec![d, d]),
        ("attention.self.value", vec![d, d]),
        ("attention.output.dense", vec![d, d]),
        ("attention.output.LayerNorm", vec![d]),
        ("intermediate.dense", vec![ff, d]),
        ("output.dense", vec![d, ff]),
        ("output.LayerNorm", vec![d]),
    ]
    .into_iter()
    .enumerate()
    {
        let sc = if s.len() == 1 { 1.0 } else { 0.3 };
        t.push(&format!("{lp}.{n}.weight"), &s, 10 + i as u64 * 2, sc);
        t.push(&format!("{lp}.{n}.bias"), &[s[0]], 11 + i as u64 * 2, 0.05);
    }
    t.save(dir);
}

#[test]
fn bert_refused_fail_closed_across_all_wsp_encoder_entry_points() {
    for (mt, expected_arch) in [("bert", "bert"), ("roberta", "roberta")] {
        let dir = temp_dir(&format!("wsp-enc-refuse-{mt}"));
        write_bert_dir(&dir, mt);
        let mut m = EncoderModel::load(&dir, Device::Cpu).unwrap();
        let toks = if mt == "roberta" { &[2u32, 4, 6, 8][..] } else { &[1u32, 3, 5, 7][..] };
        let before = m.forward(toks).unwrap().to_bits().unwrap();
        let want = format!(
            "unsupported: wsp-encoder: post-LayerNorm encoder ({expected_arch}) is refused (residual stream is not linear)"
        );

        assert_eq!(check_encoder_wsp_supported(&m).unwrap_err().to_string(), want);
        assert_eq!(EncoderEditSession::new(&m).err().unwrap().to_string(), want);
        assert_eq!(detach_mapped_float_encoder_targets(&mut m).unwrap_err().to_string(), want);
        assert_eq!(probe_encoder_layer_exact(&m, toks, 0).err().unwrap().to_string(), want);

        let after = m.forward(toks).unwrap().to_bits().unwrap();
        assert_eq!(before, after, "refused BERT calls must leave model untouched 0-ULP");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

pub(super) fn write_gemma_encoder_fixture(dir: &Path, num_layers: usize, num_heads: usize) -> std::path::PathBuf {
    let (v, d, hkv, hd, inter) = (16usize, 16, num_heads, 16 / num_heads, 24);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type": "gemma3_text", "use_bidirectional_attention": true, "hidden_size": {d},
                "num_hidden_layers": {num_layers}, "num_attention_heads": {num_heads}, "num_key_value_heads": {hkv},
                "head_dim": {hd}, "intermediate_size": {inter}, "vocab_size": {v},
                "max_position_embeddings": 64, "sliding_window": 16, "sliding_window_pattern": 2,
                "rms_norm_eps": 1e-6}}"#
        ),
    )
    .unwrap();
    let mut t_st = Tensors::default();
    let mut t_gg = Tensors::default();
    let mut names = Vec::new();

    let emb = t_st.push("embed_tokens.weight", &[v, d], 1, 0.4);
    t_gg.put("embed_tokens.weight", &[v, d], emb);
    names.push(("token_embd.weight".into(), "embed_tokens.weight".into()));

    let norm_raw: Vec<f32> = (0..d).map(|i| if i % 2 == 0 { 0.1 } else { 0.3 }).collect();
    let norm_gg: Vec<f32> = norm_raw.iter().map(|&x| x + 1.0).collect();
    t_st.put("norm.weight", &[d], norm_raw);
    t_gg.put("norm.weight", &[d], norm_gg);
    names.push(("output_norm.weight".into(), "norm.weight".into()));

    for l in 0..num_layers {
        let lp = format!("layers.{l}");
        // Strongly non-uniform post-norms (e.g. 0.25 vs 3.5 after +1.0 shift) so 4-norm pullback is decisive.
        let post_attn_st: Vec<f32> = (0..d).map(|i| if i % 2 == 0 { -0.75 } else { 2.5 }).collect();
        let post_ffw_st: Vec<f32> = (0..d).map(|i| if i % 2 == 0 { 2.8 } else { -0.7 }).collect();
        let unit_st = vec![0.0f32; d];
        let unit_hd_st = vec![0.0f32; hd];
        for (gg_part, hf_part, st_vals) in [
            ("attn_norm", "input_layernorm", unit_st.clone()),
            ("attn_q_norm", "self_attn.q_norm", unit_hd_st.clone()),
            ("attn_k_norm", "self_attn.k_norm", unit_hd_st.clone()),
            ("post_attention_norm", "post_attention_layernorm", post_attn_st),
            ("ffn_norm", "pre_feedforward_layernorm", unit_st),
            ("post_ffw_norm", "post_feedforward_layernorm", post_ffw_st),
        ] {
            let len = st_vals.len();
            let gg_vals: Vec<f32> = st_vals.iter().map(|&x| x + 1.0).collect();
            let hf_name = format!("{lp}.{hf_part}.weight");
            t_st.put(&hf_name, &[len], st_vals);
            t_gg.put(&hf_name, &[len], gg_vals);
            names.push((format!("blk.{l}.{gg_part}.weight"), hf_name));
        }
        for (idx, (gg_part, hf_part, shape)) in [
            ("attn_q", "self_attn.q_proj", vec![num_heads * hd, d]),
            ("attn_k", "self_attn.k_proj", vec![hkv * hd, d]),
            ("attn_v", "self_attn.v_proj", vec![hkv * hd, d]),
            ("attn_output", "self_attn.o_proj", vec![d, num_heads * hd]),
            ("ffn_gate", "mlp.gate_proj", vec![inter, d]),
            ("ffn_up", "mlp.up_proj", vec![inter, d]),
            ("ffn_down", "mlp.down_proj", vec![d, inter]),
        ]
        .into_iter()
        .enumerate()
        {
            let hf_name = format!("{lp}.{hf_part}.weight");
            let vals = t_st.push(&hf_name, &shape, 30 + (l * 10 + idx) as u64, 0.35);
            t_gg.put(&hf_name, &shape, vals);
            names.push((format!("blk.{l}.{gg_part}.weight"), hf_name));
        }
    }
    t_st.save(dir);
    let u = |x: usize| Value::U32(x as u32);
    let gpath = dir.join("gemma_embed.gguf");
    write_gguf_typed(
        &gpath,
        vec![
            ("general.architecture", Value::String("gemma-embedding".into())),
            ("gemma-embedding.embedding_length", u(d)),
            ("gemma-embedding.block_count", u(num_layers)),
            ("gemma-embedding.attention.head_count", u(num_heads)),
            ("gemma-embedding.attention.head_count_kv", u(hkv)),
            ("gemma-embedding.attention.key_length", u(hd)),
            ("gemma-embedding.feed_forward_length", u(inter)),
            ("gemma-embedding.context_length", u(64)),
            ("gemma-embedding.attention.sliding_window", u(16)),
            ("gemma-embedding.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("gemma-embedding.pooling_type", u(1)),
        ],
        &t_gg,
        &names,
        GgmlType::F32,
    );
    gpath
}

#[test]
fn gemma_encoder_detach_exclusivity_fingerprint_pullback_guard_low_rank_rollback_and_gguf_0ulp() {
    let dir = temp_dir("wsp-enc-gemma");
    let gpath = write_gemma_encoder_fixture(&dir, 2, 2);
    let toks = [1u32, 3, 5, 7, 9];

    // 1. Mapped-storage refusal before detach on both SafeTensors and GGUF.
    let mut st_gpu = EncoderModel::load(&dir, Device::Gpu).unwrap();
    let mut st_cpu = EncoderModel::load(&dir, Device::Cpu).unwrap();
    let mut sess_mapped = EncoderEditSession::new(&st_gpu).unwrap();
    let mapped_err = sess_mapped
        .apply(
            &mut st_gpu,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap_err();
    assert_eq!(
        mapped_err.to_string(),
        "unsupported: WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_encoder_targets before EncoderEditSession::new)"
    );

    assert_eq!(detach_mapped_float_encoder_targets(&mut st_gpu).unwrap(), 4);
    assert_eq!(detach_mapped_float_encoder_targets(&mut st_cpu).unwrap(), 4);
    // Old session created pre-detach must fail fingerprint check post-detach.
    assert!(matches!(
        sess_mapped.apply(
            &mut st_gpu,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        ),
        Err(Error::InvalidArgument(ref m)) if m.contains("fingerprint mismatch")
    ));

    let mut sess_gpu = EncoderEditSession::new(&st_gpu).unwrap();
    let mut sess_cpu = EncoderEditSession::new(&st_cpu).unwrap();

    // 2. External clone exclusivity refusal & cross-model fingerprint refusal on apply + rollback.
    let ext_clone = match &st_gpu {
        EncoderModel::Gemma(g) => match &g.layers[0].down {
            Linear::Dense { w, .. } => w.clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    let ext_err = sess_gpu
        .apply(
            &mut st_gpu,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        )
        .unwrap_err();
    assert!(matches!(ext_err, Error::Unsupported(ref m) if m.contains("shared externally")));
    drop(ext_clone);

    let mut other = EncoderModel::load(&dir, Device::Cpu).unwrap();
    detach_mapped_float_encoder_targets(&mut other).unwrap();
    assert!(matches!(
        sess_gpu.apply(
            &mut other,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
        ),
        Err(Error::InvalidArgument(ref m)) if m.contains("fingerprint mismatch")
    ));
    assert!(matches!(
        sess_gpu.rollback(&mut other),
        Err(Error::InvalidArgument(ref m)) if m.contains("fingerprint mismatch")
    ));

    // 3. Exact baseline probe & forward 0-ULP GPU == CPU.
    let base_fwd_gpu = st_gpu.forward(&toks).unwrap().to_bits().unwrap();
    let base_fwd_cpu = st_cpu.forward(&toks).unwrap().to_bits().unwrap();
    assert_eq!(base_fwd_gpu, base_fwd_cpu, "Gemma baseline forward GPU == CPU 0-ULP");
    let p0_gpu = probe_encoder_layer_exact(&st_gpu, &toks, 0).unwrap();
    let p0_cpu = probe_encoder_layer_exact(&st_cpu, &toks, 0).unwrap();
    assert_eq!(p0_gpu.attn_o_in.to_bits().unwrap(), p0_cpu.attn_o_in.to_bits().unwrap());
    assert_eq!(p0_gpu.ffn_down_in.to_bits().unwrap(), p0_cpu.ffn_down_in.to_bits().unwrap());
    assert_eq!(p0_gpu.residual_after_attn.to_bits().unwrap(), p0_cpu.residual_after_attn.to_bits().unwrap());
    assert_eq!(p0_gpu.residual_after_ffn.to_bits().unwrap(), p0_cpu.residual_after_ffn.to_bits().unwrap());

    // 4. Gemma 4-norm sandwich refuses BOTH ProjectColumns and AddRank1 fail-closed on AttnOut and
    //    DenseMlp before any weight read/write, leaving model weights 0-ULP unchanged.
    let d = 16usize;
    let raw_dir: Vec<f32> = (0..d).map(|i| if i % 3 == 0 { 1.0 } else { -0.5 }).collect();
    let dir_norm = raw_dir.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
    let d_res: Vec<f32> = raw_dir.iter().map(|&x| x / dir_norm).collect();
    let want_proj = "unsupported: wsp-encoder: residual-direction projection on Gemma 4-norm sandwich encoders requires input-dependent RMSNorm Jacobian pullback (use ScaleColumns, ScaleAttentionHead, or AddLowRank)";
    let want_r1 = "unsupported: wsp-encoder: AddRank1 on Gemma 4-norm sandwich encoders is refused (use precomputed AddLowRank instead)";
    for target in [ColumnTarget::AttnOut, ColumnTarget::DenseMlp] {
        let proj_op = EditOp::ProjectColumns {
            layer: 0,
            target,
            cols: vec![0, 1],
            dir_f32: d_res.clone(),
            alpha: 1.0,
            norm_preserving: false,
        };
        let r1_op = EditOp::AddRank1 {
            layer: 0,
            target,
            cols: vec![0, 1],
            u_f32: d_res.clone(),
            v_f32: vec![0.25, -0.25],
            alpha: 0.5,
        };
        assert_eq!(sess_gpu.apply(&mut st_gpu, &proj_op).unwrap_err().to_string(), want_proj);
        assert_eq!(sess_gpu.apply(&mut st_gpu, &r1_op).unwrap_err().to_string(), want_r1);
    }
    assert_eq!(sess_gpu.edit_count(), 0);
    assert_eq!(st_gpu.forward(&toks).unwrap().to_bits().unwrap(), base_fwd_gpu, "refused Gemma ops must leave weights 0-ULP untouched");
    sess_gpu.snapshot();
    sess_cpu.snapshot();

    // 5. Uniform-scale guard on post-normed Gemma encoder (all columns refused; subset allowed).
    let uni_err = sess_gpu
        .apply(
            &mut st_gpu,
            &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: (0..24).collect(), scale: 2.0 },
        )
        .unwrap_err();
    assert!(matches!(uni_err, Error::InvalidArgument(ref m) if m.contains("cancels in RMSNorm")));

    // 1-head Gemma model must also refuse ScaleAttentionHead on head 0 with positive non-unit scale.
    let dir_1h = temp_dir("wsp-enc-gemma-1h");
    write_gemma_encoder_fixture(&dir_1h, 1, 1);
    let mut m_1h = EncoderModel::load(&dir_1h, Device::Cpu).unwrap();
    detach_mapped_float_encoder_targets(&mut m_1h).unwrap();
    let mut s_1h = EncoderEditSession::new(&m_1h).unwrap();
    let head_uni_err = s_1h
        .apply(&mut m_1h, &EditOp::ScaleAttentionHead { layer: 0, head: 0, scale: 1.5 })
        .unwrap_err();
    assert!(matches!(head_uni_err, Error::InvalidArgument(ref m) if m.contains("cancels in RMSNorm")));
    let _ = std::fs::remove_dir_all(&dir_1h);

    // 6. Nested snapshot + commit + AddLowRank (sparse + full-width) + ScaleAttentionHead + LIFO 0-ULP rollback.
    sess_gpu.snapshot();
    sess_cpu.snapshot();
    let sparse_lr = EditOp::AddLowRank {
        layer: 1,
        target: ColumnTarget::AttnOut,
        cols: Some(vec![0, 3, 7]),
        rank: 2,
        u_f64: (0..d * 2).map(|i| ((i % 7) as f64 - 3.0) * 0.05).collect(),
        v_f64: vec![0.1, -0.2, 0.3, 0.15, -0.05, 0.25],
    };
    let dense_lr = EditOp::AddLowRank {
        layer: 1,
        target: ColumnTarget::DenseMlp,
        cols: None,
        rank: 2,
        u_f64: (0..d * 2).map(|i| ((i % 5) as f64 - 2.0) * 0.02).collect(),
        v_f64: (0..24 * 2).map(|i| ((i % 9) as f64 - 4.0) * 0.01).collect(),
    };
    let head_op = EditOp::ScaleAttentionHead { layer: 0, head: 1, scale: 0.5 };
    for op in [&sparse_lr, &dense_lr, &head_op] {
        sess_gpu.apply(&mut st_gpu, op).unwrap();
        sess_cpu.apply(&mut st_cpu, op).unwrap();
    }
    assert!(sess_gpu.commit());
    assert!(sess_cpu.commit());
    assert_eq!(sess_gpu.open_snapshots(), 1);
    let edited_gpu = st_gpu.forward(&toks).unwrap().to_bits().unwrap();
    let edited_cpu = st_cpu.forward(&toks).unwrap().to_bits().unwrap();
    assert_eq!(edited_gpu, edited_cpu, "Gemma edited forward GPU == CPU 0-ULP");
    assert_ne!(edited_gpu, base_fwd_gpu);

    // SafeTensors-loaded Gemma model must refuse GGUF CoW export (missing GGUF provenance) pre-stage.
    let bad_st_out = dir.join("gemma_st_wrong_base.gguf");
    let st_err = save_patched_encoder_gguf_cow(&gpath, &bad_st_out, &st_gpu, &sess_gpu).unwrap_err();
    assert!(matches!(st_err, Error::InvalidArgument(ref m) if m.contains("missing GGUF provenance")));
    assert!(!bad_st_out.exists(), "missing provenance refusal must never create output GGUF");

    assert!(sess_gpu.rollback(&mut st_gpu).unwrap());
    assert!(sess_cpu.rollback(&mut st_cpu).unwrap());
    assert_eq!(sess_gpu.edit_count(), 0);
    assert_eq!(st_gpu.forward(&toks).unwrap().to_bits().unwrap(), base_fwd_gpu, "Gemma GPU LIFO rollback 0-ULP");
    assert_eq!(st_cpu.forward(&toks).unwrap().to_bits().unwrap(), base_fwd_cpu, "Gemma CPU LIFO rollback 0-ULP");

    // 7. CoW GGUF export & 0-ULP reload parity on Gemma GGUF.
    let mut gg_gpu = EncoderModel::load(&gpath, Device::Gpu).unwrap();
    detach_mapped_float_encoder_targets(&mut gg_gpu).unwrap();
    let mut gg_sess = EncoderEditSession::new(&gg_gpu).unwrap();
    gg_sess.apply(&mut gg_gpu, &head_op).unwrap();
    gg_sess.apply(&mut gg_gpu, &sparse_lr).unwrap();
    let live_bits = gg_gpu.forward(&toks).unwrap().to_bits().unwrap();
    // In-place overwrite refused.
    assert!(matches!(
        save_patched_encoder_gguf_cow(&gpath, &gpath, &gg_gpu, &gg_sess),
        Err(Error::InvalidArgument(ref m)) if m.contains("refusing in-place overwrite")
    ));
    let out_gguf = dir.join("gemma_patched.gguf");
    let summary = save_patched_encoder_gguf_cow(&gpath, &out_gguf, &gg_gpu, &gg_sess).unwrap();
    assert_eq!(summary.tensors_patched, 2);
    let reloaded_gpu = EncoderModel::load(&out_gguf, Device::Gpu).unwrap();
    let reloaded_cpu = EncoderModel::load(&out_gguf, Device::Cpu).unwrap();
    assert_eq!(reloaded_gpu.forward(&toks).unwrap().to_bits().unwrap(), live_bits, "Gemma GGUF reload GPU == live 0-ULP");
    assert_eq!(reloaded_cpu.forward(&toks).unwrap().to_bits().unwrap(), live_bits, "Gemma GGUF reload CPU == live 0-ULP");
    let _ = std::fs::remove_dir_all(&dir);
}

pub(super) fn write_t5_gguf_fixture_typed(dir: &Path, gated: bool, ty: GgmlType) -> std::path::PathBuf {
    let (v, d, h, dkv, ff, nb, num_layers) = (16usize, 16, 4, 4, 24, 8, 2);
    let mut t = Tensors::default();
    let mut names = Vec::new();
    let mut add = |g: &str, hf: &str, s: &[usize], seed: u64, sc: f32| {
        t.push(hf, s, seed, sc);
        names.push((g.to_string(), hf.to_string()));
    };
    add("token_embd.weight", "encoder.embed_tokens.weight", &[v, d], 1, 0.4);
    add("enc.blk.0.attn_rel_b.weight", "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", &[nb, h], 2, 0.5);
    add("enc.output_norm.weight", "encoder.final_layer_norm.weight", &[d], 3, 1.0);
    for l in 0..num_layers {
        let lp = format!("encoder.block.{l}.layer");
        let b = (l * 12) as u64;
        add(&format!("enc.blk.{l}.attn_norm.weight"), &format!("{lp}.0.layer_norm.weight"), &[d], 4 + b, 1.0);
        add(&format!("enc.blk.{l}.attn_q.weight"), &format!("{lp}.0.SelfAttention.q.weight"), &[h * dkv, d], 5 + b, 0.3);
        add(&format!("enc.blk.{l}.attn_k.weight"), &format!("{lp}.0.SelfAttention.k.weight"), &[h * dkv, d], 6 + b, 0.3);
        add(&format!("enc.blk.{l}.attn_v.weight"), &format!("{lp}.0.SelfAttention.v.weight"), &[h * dkv, d], 7 + b, 0.3);
        add(&format!("enc.blk.{l}.attn_o.weight"), &format!("{lp}.0.SelfAttention.o.weight"), &[d, h * dkv], 8 + b, 0.3);
        add(&format!("enc.blk.{l}.ffn_norm.weight"), &format!("{lp}.1.layer_norm.weight"), &[d], 9 + b, 1.0);
        if gated {
            add(&format!("enc.blk.{l}.ffn_gate.weight"), &format!("{lp}.1.DenseReluDense.wi_0.weight"), &[ff, d], 10 + b, 0.3);
            add(&format!("enc.blk.{l}.ffn_up.weight"), &format!("{lp}.1.DenseReluDense.wi_1.weight"), &[ff, d], 11 + b, 0.3);
        } else {
            add(&format!("enc.blk.{l}.ffn_up.weight"), &format!("{lp}.1.DenseReluDense.wi.weight"), &[ff, d], 10 + b, 0.3);
        }
        add(&format!("enc.blk.{l}.ffn_down.weight"), &format!("{lp}.1.DenseReluDense.wo.weight"), &[d, ff], 12 + b, 0.3);
    }
    let u = |x: usize| Value::U32(x as u32);
    let ty_tag = if ty == GgmlType::F32 { "f32" } else { "f16" };
    let gpath = dir.join(format!("t5_{}_{ty_tag}.gguf", if gated { "geglu" } else { "relu" }));
    write_gguf_typed(
        &gpath,
        vec![
            ("general.architecture", Value::String("t5encoder".into())),
            ("t5encoder.embedding_length", u(d)),
            ("t5encoder.block_count", u(num_layers)),
            ("t5encoder.attention.head_count", u(h)),
            ("t5encoder.attention.key_length", u(dkv)),
            ("t5encoder.feed_forward_length", u(ff)),
            ("t5encoder.context_length", u(64)),
            ("t5encoder.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("t5encoder.attention.relative_buckets_count", u(nb)),
        ],
        &t,
        &names,
        ty,
    );
    gpath
}

fn write_t5_f16_gguf_fixture(dir: &Path, gated: bool) -> std::path::PathBuf {
    write_t5_gguf_fixture_typed(dir, gated, GgmlType::F16)
}

#[test]
fn t5_encoder_f16_narrow_back_gguf_export_overflow_refusal_lifo_rollback_and_zero_leak() {
    let dir = temp_dir("wsp-enc-t5-f16");
    let toks = [1u32, 3, 5, 7, 9];

    for gated in [false, true] {
        let gpath = write_t5_f16_gguf_fixture(&dir, gated);
        let mut t5_gpu = EncoderModel::load(&gpath, Device::Gpu).unwrap();
        let mut t5_cpu = EncoderModel::load(&gpath, Device::Cpu).unwrap();

        // 1. Verify promoted F16 -> F32 recorded o_src_dtype/wo_src_dtype == Some(F16) and
        //    refuses un-detached edit before detach_mapped_float_encoder_targets.
        if let EncoderModel::T5(ref t) = t5_gpu {
            assert_eq!(t.layers[0].o_src_dtype, Some(Dtype::F16));
            assert_eq!(t.layers[0].wo_src_dtype, Some(Dtype::F16));
        }
        let mut s_pre = EncoderEditSession::new(&t5_gpu).unwrap();
        let pre_err = s_pre
            .apply(
                &mut t5_gpu,
                &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 0.5 },
            )
            .unwrap_err();
        assert_eq!(
            pre_err.to_string(),
            "unsupported: WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_encoder_targets before EncoderEditSession::new)"
        );

        assert_eq!(detach_mapped_float_encoder_targets(&mut t5_gpu).unwrap(), 4);
        assert_eq!(detach_mapped_float_encoder_targets(&mut t5_cpu).unwrap(), 4);

        let base_gpu = t5_gpu.forward(&toks).unwrap().to_bits().unwrap();
        let base_cpu = t5_cpu.forward(&toks).unwrap().to_bits().unwrap();
        assert_eq!(base_gpu, base_cpu, "T5 F16 baseline GPU == CPU 0-ULP (gated={gated})");
        let p_gpu = probe_encoder_layer_exact(&t5_gpu, &toks, 1).unwrap();
        let p_cpu = probe_encoder_layer_exact(&t5_cpu, &toks, 1).unwrap();
        assert_eq!(p_gpu.attn_o_in.to_bits().unwrap(), p_cpu.attn_o_in.to_bits().unwrap());
        assert_eq!(p_gpu.ffn_down_in.to_bits().unwrap(), p_cpu.ffn_down_in.to_bits().unwrap());
        assert_eq!(p_gpu.residual_after_ffn.to_bits().unwrap(), p_cpu.residual_after_ffn.to_bits().unwrap());

        // 2. Apply exact-F16 edits (scale = 0.5 on AttnOut + DenseMlp) so F32->F16 narrow-back
        //    is lossless and reloaded F16 GGUF matches live model 0-ULP!
        let mut sess_gpu = EncoderEditSession::new(&t5_gpu).unwrap();
        let mut sess_cpu = EncoderEditSession::new(&t5_cpu).unwrap();
        sess_gpu.snapshot();
        sess_cpu.snapshot();

        let op_o = EditOp::ScaleAttentionHead { layer: 0, head: 1, scale: 0.5 };
        let op_wo = EditOp::ScaleColumns {
            layer: 1,
            target: ColumnTarget::DenseMlp,
            cols: vec![0, 2, 5, 11],
            scale: 0.5,
        };
        for op in [&op_o, &op_wo] {
            sess_gpu.apply(&mut t5_gpu, op).unwrap();
            sess_cpu.apply(&mut t5_cpu, op).unwrap();
        }
        let edited_gpu = t5_gpu.forward(&toks).unwrap().to_bits().unwrap();
        let edited_cpu = t5_cpu.forward(&toks).unwrap().to_bits().unwrap();
        assert_eq!(edited_gpu, edited_cpu, "T5 edited GPU == CPU 0-ULP (gated={gated})");
        assert_ne!(edited_gpu, base_gpu);

        // 3. Same-family wrong-base GGUF provenance refusals pre-stage (no output file created).
        let f32_same_shape = write_t5_gguf_fixture_typed(&dir, gated, GgmlType::F32);
        let wrong_ty_out = dir.join(format!("t5_wrong_ty_{gated}.gguf"));
        let wrong_ty_err = save_patched_encoder_gguf_cow(&f32_same_shape, &wrong_ty_out, &t5_gpu, &sess_gpu).unwrap_err();
        assert!(matches!(wrong_ty_err, Error::InvalidArgument(ref m) if m.contains("provenance does not match")));
        assert!(!wrong_ty_out.exists(), "wrong-dtype base refusal must never create output GGUF");
        if gated {
            let relu_f16 = dir.join("t5_relu_f16.gguf");
            let wrong_var_out = dir.join("t5_wrong_variant.gguf");
            let wrong_var_err = save_patched_encoder_gguf_cow(&relu_f16, &wrong_var_out, &t5_gpu, &sess_gpu).unwrap_err();
            assert!(matches!(wrong_var_err, Error::InvalidArgument(ref m) if m.contains("provenance does not match")));
            assert!(!wrong_var_out.exists(), "wrong-variant base refusal must never create output GGUF");
        }

        // 4. CoW GGUF export preserves on-disk GgmlType::F16 and reloads 0-ULP GPU == CPU == live.
        let out_f16 = dir.join(if gated { "t5_geglu_patched.gguf" } else { "t5_relu_patched.gguf" });
        let summary = save_patched_encoder_gguf_cow(&gpath, &out_f16, &t5_gpu, &sess_gpu).unwrap();
        assert_eq!(summary.tensors_patched, 2);
        let hdr = Gguf::open_header_only(&out_f16, Device::Cpu).unwrap();
        assert_eq!(hdr.info("enc.blk.0.attn_o.weight").unwrap().ty, GgmlType::F16);
        assert_eq!(hdr.info("enc.blk.1.ffn_down.weight").unwrap().ty, GgmlType::F16);
        drop(hdr);
        let rel_gpu = EncoderModel::load(&out_f16, Device::Gpu).unwrap();
        let rel_cpu = EncoderModel::load(&out_f16, Device::Cpu).unwrap();
        assert_eq!(rel_gpu.forward(&toks).unwrap().to_bits().unwrap(), edited_gpu, "T5 F16 reload GPU == live 0-ULP");
        assert_eq!(rel_cpu.forward(&toks).unwrap().to_bits().unwrap(), edited_gpu, "T5 F16 reload CPU == live 0-ULP");

        // 4. F16 narrow-back overflow guard refuses >65504 without creating out file.
        sess_gpu.snapshot();
        sess_gpu
            .apply(
                &mut t5_gpu,
                &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![0], scale: 1.0e6 },
            )
            .unwrap();
        let ovf_out = dir.join(format!("t5_ovf_{gated}.gguf"));
        let ovf_err = save_patched_encoder_gguf_cow(&gpath, &ovf_out, &t5_gpu, &sess_gpu).unwrap_err();
        assert!(matches!(ovf_err, Error::Format(ref m) if m.contains("overflows F16 range")));
        assert!(!ovf_out.exists(), "overflow refusal must never publish output GGUF");
        assert!(sess_gpu.rollback(&mut t5_gpu).unwrap());
        assert_eq!(t5_gpu.forward(&toks).unwrap().to_bits().unwrap(), edited_gpu, "post-overflow rollback 0-ULP");

        // 5. Additional ProjectColumns + AddLowRank on T5, then outer LIFO rollback to 0-ULP baseline.
        let proj = EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::DenseMlp,
            cols: vec![0, 1, 2],
            dir_f32: vec![1.0; 16],
            alpha: 0.75,
            norm_preserving: true,
        };
        let lr = EditOp::AddLowRank {
            layer: 1,
            target: ColumnTarget::AttnOut,
            cols: Some(vec![0, 4, 8]),
            rank: 2,
            u_f64: (0..32).map(|i| ((i % 5) as f64 - 2.0) * 0.03).collect(),
            v_f64: vec![0.1, -0.1, 0.2, 0.05, -0.15, 0.25],
        };
        for op in [&proj, &lr] {
            sess_gpu.apply(&mut t5_gpu, op).unwrap();
            sess_cpu.apply(&mut t5_cpu, op).unwrap();
        }
        assert_eq!(
            t5_gpu.forward(&toks).unwrap().to_bits().unwrap(),
            t5_cpu.forward(&toks).unwrap().to_bits().unwrap(),
            "T5 ProjectColumns+AddLowRank GPU == CPU 0-ULP"
        );
        assert!(sess_gpu.rollback(&mut t5_gpu).unwrap());
        assert!(sess_cpu.rollback(&mut t5_cpu).unwrap());
        assert_eq!(t5_gpu.forward(&toks).unwrap().to_bits().unwrap(), base_gpu, "T5 GPU outer rollback 0-ULP");
        assert_eq!(t5_cpu.forward(&toks).unwrap().to_bits().unwrap(), base_cpu, "T5 CPU outer rollback 0-ULP");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encoder_wsp_session_zero_leak_post_drop_isolated_process() {
    if std::env::var_os("RXWSP_ENCODER_LEAK_CHILD").is_none() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .env("RXWSP_ENCODER_LEAK_CHILD", "1")
            .args([
                "--exact",
                "wsp_encoders::encoder_wsp_session_zero_leak_post_drop_isolated_process",
                "--test-threads=1",
                "--nocapture",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "isolated zero-leak child failed: stdout={}\nstderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    } else {
        let dir = temp_dir("wsp-enc-zero-leak");
        let toks = [1u32, 3, 5, 7, 9];
        let t5_path = write_t5_f16_gguf_fixture(&dir, false);
        let gemma_path = write_gemma_encoder_fixture(&dir, 1, 2);

        alloc::clear_cache();
        let global_base = alloc::live_bytes();

        for (label, path) in [("t5-f16", &t5_path), ("gemma", &gemma_path)] {
            let mut m = EncoderModel::load(path, Device::Gpu).unwrap();
            detach_mapped_float_encoder_targets(&mut m).unwrap();
            let _ = m.forward(&toks).unwrap().to_bits().unwrap();
            alloc::clear_cache();
            let model_base = alloc::live_bytes();
            {
                let mut sess = EncoderEditSession::new(&m).unwrap();
                sess.snapshot();
                sess.apply(
                    &mut m,
                    &EditOp::AddLowRank {
                        layer: 0,
                        target: ColumnTarget::DenseMlp,
                        cols: None,
                        rank: 2,
                        u_f64: vec![0.01; 32],
                        v_f64: vec![0.01; 48],
                    },
                )
                .unwrap();
                let _ = probe_encoder_layer_exact(&m, &toks, 0).unwrap();
                assert!(sess.rollback(&mut m).unwrap());
            }
            alloc::clear_cache();
            assert_eq!(
                alloc::live_bytes(),
                model_base,
                "{label}: EncoderEditSession + probe must return live_bytes() to model baseline post-Drop"
            );
            drop(m);
            alloc::clear_cache();
            assert_eq!(
                alloc::live_bytes(),
                global_base,
                "{label}: dropping edited encoder model must return live_bytes() to global baseline"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn t5_f16_narrow_back_rne_ties_signed_zero_and_exact_overflow_boundary() {
    let dir = temp_dir("wsp-enc-t5-f16-rne");
    let (v, d, h, dkv, ff, nb) = (16usize, 16, 4, 4, 24, 8);
    let mut t = Tensors::default();
    let mut names = Vec::new();
    let mut add = |g: &str, hf: &str, s: &[usize], seed: u64, sc: f32| {
        t.push(hf, s, seed, sc);
        names.push((g.to_string(), hf.to_string()));
    };
    add("token_embd.weight", "encoder.embed_tokens.weight", &[v, d], 1, 0.4);
    add("enc.blk.0.attn_rel_b.weight", "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", &[nb, h], 2, 0.5);
    add("enc.output_norm.weight", "encoder.final_layer_norm.weight", &[d], 3, 1.0);
    add("enc.blk.0.attn_norm.weight", "encoder.block.0.layer.0.layer_norm.weight", &[d], 4, 1.0);
    add("enc.blk.0.attn_q.weight", "encoder.block.0.layer.0.SelfAttention.q.weight", &[h * dkv, d], 5, 0.3);
    add("enc.blk.0.attn_k.weight", "encoder.block.0.layer.0.SelfAttention.k.weight", &[h * dkv, d], 6, 0.3);
    add("enc.blk.0.attn_v.weight", "encoder.block.0.layer.0.SelfAttention.v.weight", &[h * dkv, d], 7, 0.3);
    add("enc.blk.0.ffn_norm.weight", "encoder.block.0.layer.1.layer_norm.weight", &[d], 9, 1.0);
    add("enc.blk.0.ffn_up.weight", "encoder.block.0.layer.1.DenseReluDense.wi.weight", &[ff, d], 10, 0.3);
    add("enc.blk.0.ffn_down.weight", "encoder.block.0.layer.1.DenseReluDense.wo.weight", &[d, ff], 12, 0.3);
    // Initialize attn_o with +1.0 in columns 0 and 1 so deltas and -0.0 scaling are exact.
    t.put("encoder.block.0.layer.0.SelfAttention.o.weight", &[d, h * dkv], vec![1.0f32; d * h * dkv]);
    names.push(("enc.blk.0.attn_o.weight".into(), "encoder.block.0.layer.0.SelfAttention.o.weight".into()));
    let u = |x: usize| Value::U32(x as u32);
    let gpath = dir.join("t5_rne_base.gguf");
    write_gguf_typed(
        &gpath,
        vec![
            ("general.architecture", Value::String("t5encoder".into())),
            ("t5encoder.embedding_length", u(d)),
            ("t5encoder.block_count", u(1)),
            ("t5encoder.attention.head_count", u(h)),
            ("t5encoder.attention.key_length", u(dkv)),
            ("t5encoder.feed_forward_length", u(ff)),
            ("t5encoder.context_length", u(64)),
            ("t5encoder.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("t5encoder.attention.relative_buckets_count", u(nb)),
        ],
        &t,
        &names,
        GgmlType::F16,
    );

    let mut m = EncoderModel::load(&gpath, Device::Cpu).unwrap();
    detach_mapped_float_encoder_targets(&mut m).unwrap();
    let mut sess = EncoderEditSession::new(&m).unwrap();
    let mut u_col0 = vec![0.0f64; d];
    u_col0[0] = 2.0_f64.powi(-11); // 1.0 + 2^-11 -> even mantissa tie -> 0x3c00
    u_col0[1] = 3.0 * 2.0_f64.powi(-11); // 1.0 + 3*2^-11 -> odd mantissa tie -> 0x3c02
    u_col0[2] = 65518.0; // 1.0 + 65518.0 = 65519.0 -> exact finite RNE max 0x7bff (65504.0)
    sess.apply(&mut m, &EditOp::AddLowRank {
        layer: 0, target: ColumnTarget::AttnOut, cols: Some(vec![0]), rank: 1, u_f64: u_col0, v_f64: vec![1.0],
    }).unwrap();
    // Scale +1.0 in column 1 by -0.0 to produce signed zero -0.0 -> 0x8000.
    sess.apply(&mut m, &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::AttnOut, cols: vec![1], scale: -0.0 }).unwrap();

    let out_ok = dir.join("t5_rne_ok.gguf");
    save_patched_encoder_gguf_cow(&gpath, &out_ok, &m, &sess).unwrap();
    let hdr = Gguf::open_header_only(&out_ok, Device::Cpu).unwrap();
    let info = hdr.info("enc.blk.0.attn_o.weight").unwrap();
    assert_eq!(info.ty, GgmlType::F16);
    let raw = std::fs::read(&out_ok).unwrap();
    let start = hdr.header().data_start + info.offset;
    let read_u16 = |row: usize, col: usize| u16::from_le_bytes([raw[start + (row * d + col) * 2], raw[start + (row * d + col) * 2 + 1]]);
    assert_eq!(read_u16(0, 0), 0x3c00, "even mantissa tie 1.0 + 2^-11 must round to 0x3c00");
    assert_eq!(read_u16(1, 0), 0x3c02, "odd mantissa tie 1.0 + 3*2^-11 must round to 0x3c02");
    assert_eq!(read_u16(2, 0), 0x7bff, "65519.0 must round to max finite F16 0x7bff");
    assert_eq!(read_u16(0, 1), 0x8000, "-0.0 must preserve sign bit 0x8000");

    // Step (2, 0) from 65519.0 to 65520.0 (exact RNE overflow boundary -> +inf 0x7c00) and verify refusal.
    let mut u_step = vec![0.0f64; d];
    u_step[2] = 1.0;
    sess.apply(&mut m, &EditOp::AddLowRank {
        layer: 0, target: ColumnTarget::AttnOut, cols: Some(vec![0]), rank: 1, u_f64: u_step, v_f64: vec![1.0],
    }).unwrap();
    let out_ovf = dir.join("t5_rne_ovf_65520.gguf");
    let err = save_patched_encoder_gguf_cow(&gpath, &out_ovf, &m, &sess).unwrap_err();
    assert!(matches!(err, Error::Format(ref msg) if msg.contains("overflows F16 range")));
    assert!(!out_ovf.exists(), "65520.0 overflow refusal must never publish output GGUF");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encoder_gguf_export_single_fd_resists_post_validation_atomic_rename() {
    use rustymetal::wsp::encoder::encoder_export::save_patched_encoder_gguf_cow_with_hook;
    let dir = temp_dir("wsp-enc-single-fd-toctou");
    let toks = [1u32, 3, 5, 7, 9];
    let file_a = write_t5_f16_gguf_fixture(&dir, true); // GeGLU checkpoint A (loaded)
    let file_b = write_t5_f16_gguf_fixture(&dir, false); // ReLU checkpoint B (atomic swap target)
    let mut m = EncoderModel::load(&file_a, Device::Cpu).unwrap();
    detach_mapped_float_encoder_targets(&mut m).unwrap();
    let mut sess = EncoderEditSession::new(&m).unwrap();
    sess.apply(&mut m, &EditOp::ScaleAttentionHead { layer: 0, head: 1, scale: 0.5 }).unwrap();
    let expected_bits = m.forward(&toks).unwrap().to_bits().unwrap();
    let orig_a = std::fs::read(&file_a).unwrap();

    for force_fallback in [false, true] {
        let swap_path = dir.join(format!("swap_{force_fallback}.gguf"));
        let repl_path = dir.join(format!("repl_{force_fallback}.gguf"));
        let out_path = dir.join(format!("out_{force_fallback}.gguf"));
        std::fs::copy(&file_a, &swap_path).unwrap();
        std::fs::copy(&file_b, &repl_path).unwrap();
        let mut swapped = false;
        let summary = save_patched_encoder_gguf_cow_with_hook(
            &swap_path, &out_path, &m, &sess, force_fallback,
            Some(&mut || { std::fs::rename(&repl_path, &swap_path).unwrap(); swapped = true; Ok(()) }),
        ).unwrap();
        assert!(swapped);
        assert_eq!(summary.tensors_patched, 1);
        if force_fallback { assert!(!summary.used_cow); }
        // Exported bytes must match validated inode A (0-ULP reload & identical length), never file B.
        let out_bytes = std::fs::read(&out_path).unwrap();
        assert_eq!(out_bytes.len(), orig_a.len());
        let rel = EncoderModel::load(&out_path, Device::Cpu).unwrap();
        assert_eq!(rel.forward(&toks).unwrap().to_bits().unwrap(), expected_bits, "fallback={force_fallback} 0-ULP");
        // Subsequent open of swap_path now sees file B and refuses before staging.
        let out_after = dir.join(format!("after_{force_fallback}.gguf"));
        let err = save_patched_encoder_gguf_cow(&swap_path, &out_after, &m, &sess).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(ref msg) if msg.contains("provenance does not match")));
        assert!(!out_after.exists());
    }
    // Split-header overflow boundary: split.no = u64::MAX refuses pre-staging without arithmetic overflow.
    for (tag, md, is_fmt, want) in [
        ("count1_max", vec![("split.count".into(), Value::U32(1)), ("split.no".into(), Value::U64(u64::MAX))], true, ">= split.count 1"),
        ("no_count_max", vec![("split.no".into(), Value::U64(u64::MAX))], false, "multi-shard split GGUF (split.no"),
    ] {
        let (bad_split, out_split) = (dir.join(format!("split_{tag}.gguf")), dir.join(format!("out_split_{tag}.gguf")));
        GgufWriter::new(std::fs::File::create(&bad_split).unwrap(), &md, Vec::new()).unwrap().finish().unwrap();
        let err = save_patched_encoder_gguf_cow(&bad_split, &out_split, &m, &sess).unwrap_err();
        assert!((is_fmt && matches!(err, Error::Format(ref s) if s.contains(want))) || (!is_fmt && matches!(err, Error::Unsupported(ref s) if s.contains(want))), "{tag}: {err}");
        assert!(!out_split.exists(), "{tag}: split refusal must never publish output GGUF");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
