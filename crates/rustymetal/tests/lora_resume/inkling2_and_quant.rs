//! T2 (`inkling2_loop` `num_passes = 3` `1/3` `lr_mults` bit assertion + split == contiguous with
//! `dropout > 0`) and T4 (quantised MLX 4-bit & GGUF Q8_0 base split == contiguous incl. DoRA).

use crate::{
    ModelKind, TmpPath, alloc_guard, assert_zero_ulp, base_lora_cfg, capture_result, make_examples,
    run_split_vs_contiguous, run_steps,
};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::model_and_tokenizer_sha256;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::checkpoint::{ResumeExpectations, TrainerCheckpointMeta, dataset_sha256};
use rustymetal::lora::{LoraAdapter, LoraConfig, LoraTrainer, Targets};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::Device;
use std::path::Path;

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

fn encode_tensor(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            for blk in vals.as_chunks::<32>().0 {
                let amax = reference::check::max_finite_f32(blk.iter().map(|&v| v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
                out.extend_from_slice(&d_f16.to_le_bytes());
                for &v in blk {
                    out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
            out
        }
        other => panic!("unsupported test ggml type {other:?}"),
    }
}

pub(crate) fn write_synth_inkling2_loop_gguf(path: &Path) {
    let arch = "inkling2_loop";
    let (d, h, hkv, hd) = (32usize, 4usize, 2usize, 8usize);
    let (d_rel, rel_ext, swa_w) = (4usize, 8usize, 4usize);
    let (n_layers, res_blk, k_conv) = (6usize, 2usize, 4usize);
    let (n_exp, top_k, im) = (4usize, 2usize, 32usize);
    let (v_pad, v_unpad) = (64usize, 50usize);
    let is_swa = vec![true, false, true, false, true, false];

    let tok_strs: Vec<String> = (0..v_unpad)
        .map(|i| match i {
            45 => "<|message_system|>".into(),
            46 => "<|message_user|>".into(),
            47 => "<|message_model|>".into(),
            48 => "<|content_text|>".into(),
            49 => "<|content_model_end_sampling|>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..v_unpad).map(|i| if i >= 45 { 3 } else { 1 }).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-inkling2".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32; n_layers]))),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32; n_layers]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.key_length_swa"), Value::U32(hd as u32)),
        (k("attention.value_length_swa"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), Value::U32(0)),
        (k("vocab_size"), Value::U32(v_pad as u32)),
        (k("vocab_size_unpadded"), Value::U32(v_unpad as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(8.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(res_blk as u32)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(49)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
        (k("loop.start"), Value::U32(2)),
        (k("loop.end"), Value::U32(4)),
        (k("loop.count"), Value::U32(3)),
        (k("loop.gate_rank"), Value::U32(4)),
    ];

    let w_ty = GgmlType::Q8_0;
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 100u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") {
            synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes = encode_tensor(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };

    add("token_embd.weight".into(), w_ty, vec![d, v_pad], 0.5);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_res_query.weight".into(), GgmlType::F32, vec![d], 0.6);
    add("output.weight".into(), w_ty, vec![d, v_pad], 0.4);

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(p("attn_q.weight"), w_ty, vec![d, h * hd], 0.4);
        add(p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.4);
        add(p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.4);
        add(p("attn_output.weight"), GgmlType::F32, vec![h * hd, d], 0.4);
        add(p("attn_gate.weight"), w_ty, vec![d, h * hd], 0.5);
        add(p("attn_rel.weight"), w_ty, vec![d, h * d_rel], 0.5);
        add(p("attn_sink_proj.weight"), w_ty, vec![d, h], 0.7);
        add(p("attn_q_clip.weight"), GgmlType::F32, vec![hd, h], 1.2);
        add(p("attn_rel_clip.weight"), GgmlType::F32, vec![d_rel, h], 1.2);
        add(p("attn_rel_bias.weight"), GgmlType::F32, vec![d_rel, ext], 0.9);
        add(p("attn_k_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35);
        add(p("attn_v_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35);
        add(p("attn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35);
        add(p("ffn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35);
        if swa {
            add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        } else {
            add(p("attn_q_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_k_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_v_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_k_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5);
            add(p("attn_v_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5);
        }
        if i > 0 {
            let dims = if swa { vec![d] } else { vec![d, 3] };
            add(p("attn_res_query.weight"), GgmlType::F32, dims, 0.6);
        }
        add(p("ffn_res_query.weight"), GgmlType::F32, vec![d], 0.6);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.8);
        add(p("exp_probs_b.bias"), GgmlType::F32, vec![n_exp], 0.15);
        add(p("ffn_gate_up_exps.weight"), w_ty, vec![d, 2 * im, n_exp], 0.45);
        add(p("ffn_down_exps.weight"), w_ty, vec![im, d, n_exp], 0.45);
    }

    for ip in 2..4 {
        let p = |s: &str| format!("blk.{ip}.{s}");
        add(p("loop_msg_query.weight"), GgmlType::F32, vec![d, 4], 0.7);
        for nm in ["q", "k", "v", "ffn"] {
            add(p(&format!("loop_{nm}_ctrl_down.weight")), GgmlType::F32, vec![2 * d, 4], 0.5);
            add(p(&format!("loop_{nm}_ctrl_gain.weight")), GgmlType::F32, vec![4, d], 0.8);
            add(p(&format!("loop_{nm}_ctrl_forget.weight")), GgmlType::F32, vec![4, d], 0.5);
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
fn t2_inkling2_loop_lr_scaling_bits_and_split_equals_contiguous() {
    let _g = alloc_guard();
    let tmp = TmpPath::dir("lora-resume-t2", "inkling2");
    let gguf_path = tmp.join("inkling2_loop.gguf");
    write_synth_inkling2_loop_gguf(&gguf_path);
    let (bm_sha, tok_sha) = model_and_tokenizer_sha256(&gguf_path).unwrap();

    let examples: Vec<(Vec<u32>, Vec<bool>)> = (0..3)
        .map(|i| {
            let toks: Vec<u32> = (0..6).map(|j| ((i * 7 + j * 3 + 1) % 45) as u32).collect();
            let mask: Vec<bool> = (0..6).map(|j| j >= 2).collect();
            (toks, mask)
        })
        .collect();
    let ds_sha = dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw());
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 1, 4).unwrap();
    let loraplus = 4.0f32;
    let pass_scale = reference::ops::div(1.0, 3.0);

    for dev in [Device::Cpu, Device::Gpu] {
        for ckpt_every in [0usize, 1] {
            let load_ink = || {
                let mut m = Gguf::open(&gguf_path, dev).unwrap().load_model().unwrap();
                m.checkpoint_every = ckpt_every;
                m
            };

            // Verify exact 1/3 core-layer lr_mults bits on layers 2..4
            let mut m_cont = load_ink();
            let cfg = LoraConfig {
                r: 2,
                alpha: 4.0,
                dropout: 0.1,
                seed: 42,
                target_modules: Targets::Modules(vec!["q_proj".into(), "o_proj".into()]),
                ..LoraConfig::default()
            };
            LoraAdapter::new(&m_cont, cfg.clone()).unwrap().install_into(&mut m_cont).unwrap();
            let ad = m_cont.adapter.as_ref().unwrap();
            let names = ad.param_names();
            let mults = ad.param_lr_mults_for_model(&m_cont, loraplus).unwrap();
            for (name, &mult) in names.iter().zip(&mults) {
                let is_b = name.ends_with(".lora_B.weight");
                let base = if is_b { loraplus } else { 1.0f32 };
                let in_core = name.contains(".layers.2.") || name.contains(".layers.3.");
                let want = if in_core { reference::ops::mul(base, pass_scale) } else { base };
                assert_eq!(mult.to_bits(), want.to_bits(), "{name}: lr_mult bit mismatch");
            }

            let mut tr_cont = LoraTrainer::new(&m_cont, sched.max_lr, 0.01)
                .unwrap()
                .with_loraplus(&m_cont, loraplus)
                .unwrap();
            let mut next_cont = 0usize;
            let cont_stats = run_steps(&mut m_cont, &mut tr_cont, sched, &examples, 1, 2, 0, 0, 4, &mut next_cont);
            let cont = capture_result(&m_cont, &tr_cont, cont_stats);

            // Split 2x2 with DIR == --out
            let ckpt_dir = tmp.join(format!("ad_{dev:?}_ce{ckpt_every}"));
            let mut m1 = load_ink();
            LoraAdapter::new(&m1, cfg).unwrap().install_into(&mut m1).unwrap();
            let mut tr1 = LoraTrainer::new(&m1, sched.max_lr, 0.01)
                .unwrap()
                .with_loraplus(&m1, loraplus)
                .unwrap();
            let mut next1 = 0usize;
            let mut split_stats = run_steps(&mut m1, &mut tr1, sched, &examples, 1, 2, 0, 0, 2, &mut next1);
            let meta1 = TrainerCheckpointMeta {
                base_model_sha256: bm_sha.clone(),
                tokenizer_sha256: tok_sha.clone(),
                dataset_sha256: ds_sha.clone(),
                uses_external_data: false,
                raw_mode: true,
                no_append_eos: false,
                peft_experts: false,
                batch: 1,
                accum: 2,
                next_example_idx: next1,
                dataset_len: examples.len(),
                schedule: sched,
                train_plan: None,
            };
            tr1.save_checkpoint(&ckpt_dir, &m1, &meta1).unwrap();

            let mut m2 = load_ink();
            let mut expect = ResumeExpectations::new(bm_sha.clone(), tok_sha.clone(), ds_sha.clone(), examples.len());
            expect.loraplus_lr_ratio = Some(loraplus);
            let mut loaded = LoraTrainer::from_checkpoint(&ckpt_dir, &mut m2, &expect).unwrap();
            let mut next2 = loaded.next_example_idx;
            split_stats.extend(run_steps(&mut m2, &mut loaded.trainer, loaded.schedule, &examples, 1, 2, 0, 2, 4, &mut next2));
            let split = capture_result(&m2, &loaded.trainer, split_stats);
            assert_zero_ulp(&format!("inkling2_loop_{dev:?}_ce{ckpt_every}"), &cont, &split);
        }
    }
}

#[test]
fn t4_quantised_bases_mlx4_and_gguf_q8_split_equals_contiguous() {
    let _g = alloc_guard();
    let examples = make_examples(3);
    let sched = LrSchedule::new(LrScheduleKind::Cosine, 2e-3, 2e-4, 1, 4).unwrap();

    for dev in [Device::Cpu, Device::Gpu] {
        for kind in [ModelKind::Mlx4, ModelKind::GgufQ8] {
            run_split_vs_contiguous(
                &format!("quant_{kind:?}_dora_{dev:?}"),
                kind,
                dev,
                0,
                false,
                4.0,
                0.01,
                sched,
                &examples,
                2,
                1,
                &[2, 4],
                |m| {
                    let mut cfg = base_lora_cfg(42, 0.05);
                    cfg.use_dora = true;
                    LoraAdapter::new(m, cfg).unwrap().install_into(m).unwrap();
                },
            );
        }
    }
}
