//! Gemma 4 Dense/Parallel-MoE WSP probes, `pre_mlp_states_at`, early-exit & fail-closed validation,
//! plus `#[ignore]` real `Qwen3.5-0.8B` smoke test (`docs/FP_CONTRACT_WSP.md`).

use super::moe_synth::TmpPath;
use super::{assert_mlp_tap_bits_eq, bits, write_dense_qwen3, GPU_DISPATCH_GATE};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{LlamaModel, Mixer};
use rustymetal::steer::MlpActivationKind;
use rustymetal::vision::ImageEmbedding;
use rustymetal::vision::media::MediaStore;
use rustymetal::{Array, Device, Dtype, Error, ExecMode};
use std::path::Path;
use std::sync::Arc;

fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

fn encode_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        _ => unreachable!(),
    }
}

struct G4Spec {
    weight_bf16: bool,
    has_moe: bool,
    hd_swa: usize,
    hd_glo: usize,
    has_down_exps_scale: bool,
    has_layer_output_scale: bool,
}

/// Write a 3-layer synthetic Gemma 4 GGUF: L0/L1 SWA (`sliding_window=3`, `has_v_proj=true`,
/// `head_dim=hd_swa`, `hkv=2`), L2 global (`head_dim=hd_glo`, `hkv=1`, `k_eq_v` without `attn_v`).
fn write_gemma4(path: &Path, sp: &G4Spec) {
    let arch = "gemma4";
    let (d, im, h, swa_w, n_layers, vocab) = (32usize, 64usize, 2usize, 3usize, 3usize, 64usize);
    let is_swa = vec![true, true, false];
    let hkv_per_layer = vec![2u32, 2, 1];
    let (n_exp, top_k, eff) = (4usize, 2usize, 32usize);
    let k = |s: &str| format!("{arch}.{s}");
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];

    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-g4-wsp".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv_per_layer.clone()))),
        (k("attention.key_length"), Value::U32(sp.hd_glo as u32)),
        (k("attention.value_length"), Value::U32(sp.hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(sp.hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(sp.hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(sp.hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(sp.hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    if sp.has_moe {
        md.extend([
            (k("expert_count"), Value::U32(n_exp as u32)),
            (k("expert_used_count"), Value::U32(top_k as u32)),
            (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ]);
    }
    let w_ty = if sp.weight_bf16 { GgmlType::BF16 } else { GgmlType::F32 };
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 777u64;
    fn push(entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, vals: Vec<f32>) {
        let bytes = encode_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    }
    let mut add = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") || name.ends_with("norm_1.weight") || name.ends_with("norm_2.weight") {
            synth_vals(n_el, seed, 0.25).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        push(entries, name, ty, dims, vals);
    };
    add(&mut entries, "token_embd.weight".into(), w_ty, vec![d, vocab], 0.35);
    add(&mut entries, "output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    let rf: Vec<f32> = (0..sp.hd_glo / 2)
        .map(|j| if j < sp.hd_glo / 8 { 1.0 } else { f32::INFINITY })
        .collect();
    push(&mut entries, "rope_freqs.weight".into(), GgmlType::F32, vec![sp.hd_glo / 2], rf);

    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { sp.hd_swa } else { sp.hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(&mut entries, p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("attn_q.weight"), w_ty, vec![d, h * hd], 0.3);
        add(&mut entries, p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.3);
        if swa {
            add(&mut entries, p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.3);
        }
        add(&mut entries, p("attn_output.weight"), w_ty, vec![h * hd, d], 0.3);
        add(&mut entries, p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(&mut entries, p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(&mut entries, p("ffn_gate.weight"), w_ty, vec![d, im], 0.3);
        add(&mut entries, p("ffn_up.weight"), w_ty, vec![d, im], 0.3);
        add(&mut entries, p("ffn_down.weight"), w_ty, vec![im, d], 0.3);
        add(&mut entries, p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
        if sp.has_layer_output_scale {
            push(&mut entries, p("layer_output_scale.weight"), GgmlType::F32, vec![1], vec![0.85 + 0.05 * i as f32]);
        }
        if sp.has_moe {
            add(&mut entries, p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.5);
            push(&mut entries, p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], synth_vals(d, 1200 + i as u64, 0.3).into_iter().map(|v| 1.1 + v).collect());
            add(&mut entries, p("ffn_gate_up_exps.weight"), w_ty, vec![d, 2 * eff, n_exp], 0.25);
            add(&mut entries, p("ffn_down_exps.weight"), w_ty, vec![eff, d, n_exp], 0.25);
            if sp.has_down_exps_scale {
                push(&mut entries, p("ffn_down_exps.scale"), GgmlType::F32, vec![n_exp], vec![0.9, 1.1, 0.8, 1.2]);
            }
            add(&mut entries, p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
            add(&mut entries, p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 1.0);
            add(&mut entries, p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn gemma4_dense_and_parallel_moe_probes_and_pre_mlp_zero_ulp() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _gate = GPU_DISPATCH_GATE.read().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-probes", "gemma4");
    let toks = [3u32, 11, 24, 37, 5, 19];
    let qpos = [0usize, 2, 5];

    let specs = [
        ("moe_bf16_256_512_scales", G4Spec { weight_bf16: true, has_moe: true, hd_swa: 256, hd_glo: 512, has_down_exps_scale: true, has_layer_output_scale: true }),
        ("moe_f32_noscales", G4Spec { weight_bf16: false, has_moe: true, hd_swa: 8, hd_glo: 16, has_down_exps_scale: false, has_layer_output_scale: false }),
        ("dense_bf16", G4Spec { weight_bf16: true, has_moe: false, hd_swa: 256, hd_glo: 512, has_down_exps_scale: false, has_layer_output_scale: true }),
    ];

    for (tag, sp) in &specs {
        let p = tmp.join(format!("{tag}.gguf"));
        write_gemma4(&p, sp);
        let mg = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
        let mc = Gguf::open(&p, Device::Cpu).unwrap().load_model().unwrap();
        let mut mg_fast = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
        mg_fast.exec_mode = ExecMode::Fast;

        // 1. attention_weights_at across SWA (L0, L1) and global k_eq_v (L2)
        let ag1 = mg.attention_weights_at(&toks, &[0, 1, 2], &qpos, 1).unwrap();
        let ag3 = mg.attention_weights_at(&toks, &[0, 1, 2], &qpos, 3).unwrap();
        let ac = mc.attention_weights_at(&toks, &[0, 1, 2], &qpos, 1).unwrap();
        let af = mg_fast.attention_weights_at(&toks, &[0, 1, 2], &qpos, 1).unwrap();
        for l in 0..3 {
            let (tg1, tg3, tc, tf) = (ag1[l].as_ref().unwrap(), ag3[l].as_ref().unwrap(), ac[l].as_ref().unwrap(), af[l].as_ref().unwrap());
            let want_hd = if l < 2 { sp.hd_swa } else { sp.hd_glo };
            let want_hkv = if l < 2 { 2 } else { 1 };
            assert_eq!((tg1.layer, tg1.head_dim, tg1.num_kv_heads), (l, want_hd, want_hkv), "{tag} L{l} meta");
            assert_eq!(bits(&tg1.weights), bits(&tc.weights), "{tag} L{l} attn GPU!=CPU");
            assert_eq!(bits(&tg1.weights), bits(&tg3.weights), "{tag} L{l} attn chunk 1!=3");
            assert_eq!(bits(&tg1.weights), bits(&tf.weights), "{tag} L{l} attn Fast!=Exact");
        }

        // 2. mlp_activations_at
        let mmg1 = mg.mlp_activations_at(&toks, &[0, 1, 2], None, 1).unwrap();
        let mmg3 = mg.mlp_activations_at(&toks, &[0, 1, 2], None, 3).unwrap();
        let mmc = mc.mlp_activations_at(&toks, &[0, 1, 2], None, 1).unwrap();
        let mmf = mg_fast.mlp_activations_at(&toks, &[0, 1, 2], None, 1).unwrap();
        let mm_pos = mg.mlp_activations_at(&toks, &[0, 2], Some(&[1, 4]), 1).unwrap();
        for l in 0..3 {
            assert_mlp_tap_bits_eq(&mmg1[l], &mmc[l], &format!("{tag} L{l} mlp GPU==CPU"));
            assert_mlp_tap_bits_eq(&mmg1[l], &mmg3[l], &format!("{tag} L{l} mlp chunk 1==3"));
            assert_mlp_tap_bits_eq(&mmg1[l], &mmf[l], &format!("{tag} L{l} mlp Fast==Exact"));
            if sp.has_moe {
                assert!(matches!(mmg1[l].kind, MlpActivationKind::Gemma4Parallel { .. }), "{tag} L{l} expected Gemma4Parallel");
            } else {
                assert!(matches!(mmg1[l].kind, MlpActivationKind::Dense { .. }), "{tag} L{l} expected Dense");
            }
        }
        assert_eq!(mm_pos.len(), 2);

        // 3. Unblocked pre_mlp_states_at on Gemma 4: GPU==CPU 0-ULP, Fast==Exact 0-ULP, captures h_mlp = post_attn_norm(u)
        let pg = mg.pre_mlp_states_at(&toks, &[0, 1, 2]).unwrap();
        let pc = mc.pre_mlp_states_at(&toks, &[0, 1, 2]).unwrap();
        let pf = mg_fast.pre_mlp_states_at(&toks, &[0, 1, 2]).unwrap();
        for l in 0..3 {
            assert_eq!(pg[l].shape(), &[toks.len(), 32]);
            assert_eq!(bits(&pg[l]), bits(&pc[l]), "{tag} L{l} pre_mlp GPU!=CPU");
            assert_eq!(bits(&pg[l]), bits(&pf[l]), "{tag} L{l} pre_mlp Fast!=Exact");
        }
        // Verify Gemma4Parallel router read `u` (NOT `h_mlp`) and `Gemma4MoeBranch::route_tokens(u)` matches 0-ULP!
        if sp.has_moe {
            let g4 = mg.gemma4.as_ref().unwrap();
            let moe0 = g4.layers[0].moe.as_ref().unwrap();
            let MlpActivationKind::Gemma4Parallel { idx: idx_tap, weights: w_tap, .. } = &mmg1[0].kind else { panic!("g4") };
            // Compute L0 post-attention residual `u` directly on CPU/GPU and verify route_tokens(u) == tap
            let c = &mg.config;
            let (cos, sin) = rustymetal::rope::scaled_tables(0, toks.len(), sp.hd_swa, 10_000.0, &c.rope_scaling, toks.len() as u64, Device::Gpu).unwrap();
            let emb = mg.embed.forward(&toks, Device::Gpu).unwrap().try_reshape(&[1, toks.len(), 32]).unwrap();
            let dt = emb.dtype();
            let sqrt_d = reference::ops::sqrt(32.0);
            let x0 = emb.try_astype(Dtype::F32).unwrap().try_binary(&Array::scalar(sqrt_d, Device::Gpu).unwrap(), rustymetal::BinaryOp::Mul).unwrap().try_astype(dt).unwrap();
            let h_in = mg.layers[0].input_norm.forward(&x0).unwrap();
            let Mixer::Attention(a0) = &mg.layers[0].mixer else { panic!("attn") };
            let qkv = a0.qkv.forward(&h_in).unwrap();
            let q = a0.q_norm.as_ref().unwrap().forward(&qkv[0].try_reshape(&[1, toks.len(), 2, sp.hd_swa]).unwrap()).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap().try_rope(&cos, &sin, false).unwrap();
            let k = a0.k_norm.as_ref().unwrap().forward(&qkv[1].try_reshape(&[1, toks.len(), 2, sp.hd_swa]).unwrap()).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap().try_rope(&cos, &sin, false).unwrap();
            let unit_v = Array::scalar(1.0, Device::Gpu).unwrap().try_astype(dt).unwrap().try_broadcast_to(&[sp.hd_swa]).unwrap();
            let v = qkv[2].try_reshape(&[1, toks.len(), 2, sp.hd_swa]).unwrap().try_rms_norm(&unit_v, c.rms_norm_eps).unwrap().try_transpose(&[0, 2, 1, 3]).unwrap();
            let o = rustymetal::AttnImpl::Exact.attend(&q, &k, &v, 1.0, rustymetal::AttnMask::Causal { offset: 0, window: 3 }).unwrap();
            let yo = a0.o.forward(&o.try_transpose(&[0, 2, 1, 3]).unwrap().try_reshape(&[1, toks.len(), 2 * sp.hd_swa]).unwrap()).unwrap();
            let u0 = x0.try_binary(&g4.layers[0].post_attn_norm.forward(&yo).unwrap(), rustymetal::BinaryOp::Add).unwrap();
            let h_mlp0 = mg.layers[0].post_attn_norm.forward(&u0).unwrap().try_reshape(&[toks.len(), 32]).unwrap();
            assert_eq!(bits(&pg[0]), bits(&h_mlp0), "{tag}: pre_mlp_states_at must equal h_mlp = post_attn_norm(u)");
            assert_ne!(bits(&pg[0]), bits(&u0.try_reshape(&[toks.len(), 32]).unwrap()), "{tag}: h_mlp must differ from u");
            let (r_idx, r_w) = moe0.route_tokens(&u0, c.rms_norm_eps, g4.config.num_experts_per_tok).unwrap();
            assert_eq!(bits(&r_idx), bits(idx_tap), "{tag}: route_tokens(u) idx != Gemma4Parallel tap");
            assert_eq!(bits(&r_w), bits(w_tap), "{tag}: route_tokens(u) weights != Gemma4Parallel tap");
            let (_, bad_w) = moe0.route_tokens(&h_mlp0, c.rms_norm_eps, g4.config.num_experts_per_tok).unwrap();
            assert_ne!(bits(&bad_w), bits(w_tap), "{tag}: routing on h_mlp must NOT equal routing on u");
        }
    }

    // 4. Gemma 4 with non-empty image_spans must fail closed with Error::Unsupported
    let p = tmp.join("moe_f32_noscales.gguf");
    let mut mg_img = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    mg_img.media = Some(Arc::new(MediaStore::new(4, 1 << 20)));
    let embeds = Array::from_slice(&vec![0.1f32; 2 * 32], &[2, 32], Device::Gpu).unwrap();
    let img_ids = mg_img.media.as_ref().unwrap().get_or_encode([9u8; 32], || Ok(ImageEmbedding { embeds, nx: 2, ny: 1 })).unwrap().token_ids();
    let img_toks = [&[3u32, 7][..], &img_ids, &[11u32]].concat();
    assert!(matches!(mg_img.attention_weights_at(&img_toks, &[0], &[0], 1), Err(Error::Unsupported(_))));
    assert!(matches!(mg_img.mlp_activations_at(&img_toks, &[0], None, 1), Err(Error::Unsupported(_))));
}

#[test]
fn early_exit_ordering_cap_and_fail_closed_validation() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-probes", "edges");
    write_dense_qwen3(&dir, Dtype::F32, 4, None, 606);
    let m = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let toks = [2u32, 5, 8, 13, 21, 34];

    // 1. Empty layers -> Ok(vec![])
    assert!(m.attention_weights_at(&toks, &[], &[0], 1).unwrap().is_empty());
    assert!(m.mlp_activations_at(&toks, &[], None, 1).unwrap().is_empty());

    // 2. Duplicate & unsorted layers preserve exact request order & bits
    let a_dup = m.attention_weights_at(&toks, &[2, 0, 2], &[1, 4], 1).unwrap();
    let a_l2 = m.attention_weights_at(&toks, &[2], &[1, 4], 1).unwrap();
    assert_eq!(a_dup.len(), 3);
    assert_eq!(a_dup[0].as_ref().unwrap().layer, 2);
    assert_eq!(a_dup[1].as_ref().unwrap().layer, 0);
    assert_eq!(a_dup[2].as_ref().unwrap().layer, 2);
    assert_eq!(bits(&a_dup[0].as_ref().unwrap().weights), bits(&a_l2[0].as_ref().unwrap().weights));
    assert_eq!(bits(&a_dup[2].as_ref().unwrap().weights), bits(&a_l2[0].as_ref().unwrap().weights));

    let m_dup = m.mlp_activations_at(&toks, &[3, 1, 3], Some(&[0, 5]), 2).unwrap();
    assert_eq!((m_dup[0].layer, m_dup[1].layer, m_dup[2].layer), (3, 1, 3));
    assert_mlp_tap_bits_eq(&m_dup[0], &m_dup[2], "dup mlp layer 3");

    // 3. Early-exit proof: stop_at = 0 runs strictly fewer GPU dispatches than stop_at = 3.
    // `alloc::dispatches()` is process-global, so take the write guard for the whole measurement
    // window: sibling tests hold the read guard and therefore cannot dispatch while we measure.
    {
        let _gate = GPU_DISPATCH_GATE.write().unwrap_or_else(|e| e.into_inner());
        let _ = m.attention_weights_at(&toks, &[0], &[0, 2], 4).unwrap(); // warm pipelines
        let d0 = rustymetal::alloc::dispatches();
        let a0 = m.attention_weights_at(&toks, &[0], &[0, 2], 4).unwrap();
        let disp_l0 = rustymetal::alloc::dispatches() - d0;
        let d1 = rustymetal::alloc::dispatches();
        let a03 = m.attention_weights_at(&toks, &[0, 3], &[0, 2], 4).unwrap();
        let disp_l3 = rustymetal::alloc::dispatches() - d1;
        assert!(disp_l0 < disp_l3, "attn early exit did not skip later layers ({disp_l0} vs {disp_l3})");
        assert_eq!(bits(&a0[0].as_ref().unwrap().weights), bits(&a03[0].as_ref().unwrap().weights));

        let d2 = rustymetal::alloc::dispatches();
        let m0 = m.mlp_activations_at(&toks, &[0], None, 4).unwrap();
        let mdisp_l0 = rustymetal::alloc::dispatches() - d2;
        let d3 = rustymetal::alloc::dispatches();
        let m03 = m.mlp_activations_at(&toks, &[0, 3], None, 4).unwrap();
        let mdisp_l3 = rustymetal::alloc::dispatches() - d3;
        assert!(mdisp_l0 < mdisp_l3, "mlp early exit did not skip later layers ({mdisp_l0} vs {mdisp_l3})");
        assert_mlp_tap_bits_eq(&m0[0], &m03[0], "mlp early exit L0 bits");
    }

    // 4. Fail-closed Error::InvalidArgument checks
    assert!(matches!(m.attention_weights_at(&[], &[0], &[0], 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.attention_weights_at(&toks, &[0], &[0], 0), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.attention_weights_at(&toks, &[4], &[0], 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.attention_weights_at(&toks, &[0], &[], 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.attention_weights_at(&toks, &[0], &[3, 1], 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.attention_weights_at(&toks, &[0], &[2, 2], 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.attention_weights_at(&toks, &[0], &[6], 1), Err(Error::InvalidArgument(_))));

    assert!(matches!(m.mlp_activations_at(&[], &[0], None, 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.mlp_activations_at(&toks, &[0], None, 0), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.mlp_activations_at(&toks, &[4], None, 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.mlp_activations_at(&toks, &[0], Some(&[]), 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.mlp_activations_at(&toks, &[0], Some(&[4, 2]), 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.mlp_activations_at(&toks, &[0], Some(&[1, 1]), 1), Err(Error::InvalidArgument(_))));
    assert!(matches!(m.mlp_activations_at(&toks, &[0], Some(&[6]), 1), Err(Error::InvalidArgument(_))));

    // 5. 512 MiB per-layer cap check fails up front without running forward (F32, H=4: 4 * Q * T_k * 4 > 512 MiB -> Q = T_k = 6000 -> 576 MiB)
    let big_toks = vec![1u32; 6000];
    let big_q: Vec<usize> = (0..6000).collect();
    match m.attention_weights_at(&big_toks, &[0], &big_q, 1) {
        Err(Error::InvalidArgument(msg)) => assert!(msg.contains("512 MiB"), "unexpected cap msg: {msg}"),
        Err(other) => panic!("expected InvalidArgument for 512 MiB cap, got {other:?}"),
        Ok(_) => panic!("expected 512 MiB cap refusal"),
    }

    // 6. Fail-closed Error::Unsupported on llama4, gpt_oss, muse (constructed via synthetic configs / extra stubs)
    let mut m_l4 = LlamaModel::load(&dir, Device::Cpu).unwrap();
    m_l4.llama4 = Some(Box::new(rustymetal::llama4::Llama4Extra {
        config: rustymetal::llama4::Llama4Config {
            no_rope_layer_step: 4,
            attn_chunk_size: 8192,
            use_qk_norm: false,
            attn_temp_floor_scale: 8192,
            attn_temp_scale: 0.1,
        },
        rope_freqs: None,
    }));
    assert!(matches!(m_l4.attention_weights_at(&toks, &[0], &[0], 1), Err(Error::Unsupported(_))));
    assert!(matches!(m_l4.mlp_activations_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));

    let mut m_go = LlamaModel::load(&dir, Device::Cpu).unwrap();
    m_go.gpt_oss = Some(Box::new(rustymetal::gpt_oss::GptOssExtra {
        config: rustymetal::gpt_oss::GptOssConfig {
            sliding_window: 128,
            is_swa: vec![],
            num_experts: 4,
            num_experts_per_tok: 2,
            expert_intermediate_size: 32,
        },
        layers: vec![],
    }));
    assert!(matches!(m_go.attention_weights_at(&toks, &[0], &[0], 1), Err(Error::Unsupported(_))));
    assert!(matches!(m_go.mlp_activations_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));
    assert!(matches!(m_go.pre_mlp_states_at(&toks, &[0]), Err(Error::Unsupported(_))));

    let mut m_mu = LlamaModel::load(&dir, Device::Cpu).unwrap();
    m_mu.muse = Some(Box::new(rustymetal::muse::MuseExtra {
        config: rustymetal::muse::MuseConfig {
            sliding_window: 0,
            is_swa: vec![],
            rope_freq_base_swa: 10000.0,
            post_norm_eps: 1e-8,
            logit_scale: None,
            final_logit_softcapping: 0.0,
        },
        layers: vec![],
    }));
    assert!(matches!(m_mu.attention_weights_at(&toks, &[0], &[0], 1), Err(Error::Unsupported(_))));
    assert!(matches!(m_mu.mlp_activations_at(&toks, &[0], None, 1), Err(Error::Unsupported(_))));
    assert!(matches!(m_mu.pre_mlp_states_at(&toks, &[0]), Err(Error::Unsupported(_))));
}

#[test]
#[ignore = "real checkpoint smoke test on ~/models/Qwen3.5-0.8B"]
fn real_qwen35_0_8b_wsp_probes_gpu_eq_cpu() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let home = std::env::var("HOME").unwrap();
    let dir = Path::new(&home).join("models/Qwen3.5-0.8B");
    let mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
    let toks = [1u32, 42, 100, 200, 300, 400];
    let qpos = [2usize, 5];

    let attn_layers = [0usize, 3, 7, 11, 15, 19, 23];
    let ag = mg.attention_weights_at(&toks, &attn_layers, &qpos, 4).unwrap();
    let ac = mc.attention_weights_at(&toks, &attn_layers, &qpos, 4).unwrap();
    assert!(ag[0].is_none() && ac[0].is_none(), "layer 0 is Mixer::Linear");
    for idx in 1..attn_layers.len() {
        assert_eq!(
            bits(&ag[idx].as_ref().unwrap().weights),
            bits(&ac[idx].as_ref().unwrap().weights),
            "Qwen3.5-0.8B layer {} attn GPU!=CPU",
            attn_layers[idx]
        );
    }

    let all_layers: Vec<usize> = (0..mg.layers.len()).collect();
    let mg_m = mg.mlp_activations_at(&toks, &all_layers, Some(&[3, 5]), 4).unwrap();
    let mc_m = mc.mlp_activations_at(&toks, &all_layers, Some(&[3, 5]), 4).unwrap();
    for l in 0..all_layers.len() {
        assert_mlp_tap_bits_eq(&mg_m[l], &mc_m[l], &format!("Qwen3.5-0.8B L{l} mlp GPU==CPU"));
    }
}
