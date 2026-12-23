#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Process-isolated zero-leak and unwind proof for Inkling 2 activation checkpointing (T4):
//! verifies strict `alloc::{live_bytes, owned_bytes, cached_bytes}() == 0` after normal
//! checkpointed training, mid-forward `Err` unwind, and mid-forward / mid-replay panic unwind.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
use tmp_path::TmpPath;

use rustymetal::alloc::{cached_bytes, clear_cache, live_bytes, owned_bytes};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::inkling2::register_inkling2_chunk_for_test;
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer, batch_loss, completion_mask};
use rustymetal::{BinaryOp, Device, Error};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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

fn write_tiny_inkling2_loop(path: &Path) {
    let arch = "inkling2_loop";
    let (d, h, hkv, hd, im) = (32usize, 4usize, 2usize, 8usize, 32usize);
    let (d_rel, rel_ext, swa_w) = (4usize, 8usize, 4usize);
    let (n_layers, res_blk, k_conv) = (6usize, 2usize, 4usize);
    let (n_exp, top_k, v_pad, v_unpad) = (4usize, 2usize, 64usize, 50usize);
    let is_swa = vec![true, false, true, false, true, false];

    let tok_strs: Vec<String> = (0..v_unpad).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; v_unpad];
    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-inkling2-leak".into())),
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
        (k("loop.start"), Value::U32(2)),
        (k("loop.end"), Value::U32(4)),
        (k("loop.count"), Value::U32(3)),
        (k("loop.gate_rank"), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(49)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
    ];

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 300u64;
    let mut add = |name: String, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") {
            synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        entries.push((TensorSpec { name, ty: GgmlType::F32, dims }, bytes));
    };

    add("token_embd.weight".into(), vec![d, v_pad], 0.5);
    add("token_embd_norm.weight".into(), vec![d], 1.0);
    add("output_norm.weight".into(), vec![d], 1.0);
    add("output_res_query.weight".into(), vec![d], 0.6);
    add("output.weight".into(), vec![d, v_pad], 0.4);
    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(p("attn_q.weight"), vec![d, h * hd], 0.4);
        add(p("attn_k.weight"), vec![d, hkv * hd], 0.4);
        add(p("attn_v.weight"), vec![d, hkv * hd], 0.4);
        add(p("attn_output.weight"), vec![h * hd, d], 0.4);
        add(p("attn_gate.weight"), vec![d, h * hd], 0.5);
        add(p("attn_rel.weight"), vec![d, h * d_rel], 0.5);
        add(p("attn_sink_proj.weight"), vec![d, h], 0.7);
        add(p("attn_q_clip.weight"), vec![hd, h], 1.2);
        add(p("attn_rel_clip.weight"), vec![d_rel, h], 1.2);
        add(p("attn_rel_bias.weight"), vec![d_rel, ext], 0.9);
        add(p("attn_k_conv.weight"), vec![k_conv, hkv * hd], 0.35);
        add(p("attn_v_conv.weight"), vec![k_conv, hkv * hd], 0.35);
        add(p("attn_post_conv.weight"), vec![k_conv, d], 0.35);
        add(p("ffn_post_conv.weight"), vec![k_conv, d], 0.35);
        if swa {
            add(p("attn_norm.weight"), vec![d], 1.0);
        } else {
            add(p("attn_q_inp_norm.weight"), vec![d], 1.0);
            add(p("attn_k_inp_norm.weight"), vec![d], 1.0);
            add(p("attn_v_inp_norm.weight"), vec![d], 1.0);
            add(p("attn_k_conv_proj.weight"), vec![d, k_conv * hkv], 0.5);
            add(p("attn_v_conv_proj.weight"), vec![d, k_conv * hkv], 0.5);
        }
        if i > 0 {
            add(p("attn_res_query.weight"), if swa { vec![d] } else { vec![d, 3] }, 0.6);
        }
        add(p("ffn_res_query.weight"), vec![d], 0.6);
        add(p("ffn_norm.weight"), vec![d], 1.0);
        add(p("ffn_gate_inp.weight"), vec![d, n_exp], 0.8);
        add(p("exp_probs_b.bias"), vec![n_exp], 0.15);
        add(p("ffn_gate_up_exps.weight"), vec![d, 2 * im, n_exp], 0.45);
        add(p("ffn_down_exps.weight"), vec![im, d, n_exp], 0.45);
    }
    for ip in 2..4 {
        let p = |s: &str| format!("blk.{ip}.{s}");
        add(p("loop_msg_query.weight"), vec![d, 4], 0.7);
        for nm in ["q", "k", "v", "ffn"] {
            add(p(&format!("loop_{nm}_ctrl_down.weight")), vec![2 * d, 4], 0.5);
            add(p(&format!("loop_{nm}_ctrl_gain.weight")), vec![4, d], 0.8);
            add(p(&format!("loop_{nm}_ctrl_forget.weight")), vec![4, d], 0.5);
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
fn inkling2_grad_checkpoint_gpu_zero_leak_and_unwind() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_cache();
    assert_eq!(live_bytes(), 0);
    assert_eq!(owned_bytes(), 0);
    assert_eq!(cached_bytes(), 0);

    let tmp = TmpPath::dir("rustymetal_inkling2_ck_leak", "gpu");
    let path = tmp.join("loop.gguf");
    write_tiny_inkling2_loop(&path);

    {
        let mut m = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        let lcfg = LoraConfig { r: 2, alpha: 4.0, dropout: 0.1, seed: 42, ..LoraConfig::all_linear() };
        LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
        m.checkpoint_every = 1;
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();

        let tokens = [2u32, 11, 19, 7, 25, 30];
        let mask = completion_mask(2, tokens.len());
        let batch = Batch::single(&tokens, &mask).unwrap();

        // 1. Normal checkpointed step_batch.
        let st = tr.step_batch(&mut m, &batch).unwrap();
        assert!(st.loss.is_finite());

        // 2. Genuine mid-forward `Err` unwind AFTER real GPU chunks are registered:
        //    truncate `layers` to 3 (while `loop_cfg.core_end == 4`) so layers 0..3 register 6 GPU
        //    checkpoint chunks in `CUSTOM_STACK`, then `ip = 3` hits the pinned bounds error.
        let saved_tail = m.inkling2.as_mut().unwrap().layers.split_off(3);
        let mid_err = tr.step_batch(&mut m, &batch).unwrap_err();
        match mid_err {
            Error::Internal(msg) => {
                assert_eq!(msg, "checkpoint: invalid Inkling 2 chunk layer ip=3 for 3 physical layers");
            }
            other => panic!("expected mid-forward bounds Internal error, got {other:?}"),
        }
        m.inkling2.as_mut().unwrap().layers.extend(saved_tail);

        // 3. Mid-forward panic unwind inside `grad::value_and_grad` after building checkpointed graph.
        let primals = m.adapter.as_ref().unwrap().params();
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = rustymetal::grad::value_and_grad(
                |_| {
                    let _loss = batch_loss(&m, &batch)?;
                    panic!("injected mid-forward unwind");
                },
                &primals,
            );
        }));
        assert!(panicked.is_err());

        // 4. Mid-replay `Err` unwind on GPU in BOTH traversal orders:
        //    (a) `fault_out + l1`: all 26+ real GPU Inkling 2 chunks replay first into `grads`,
        //        then `fault_out`'s replay allocates a GPU temp and returns `Err`.
        //    (b) `l1 + fault_out`: `fault_out`'s replay returns `Err` while all 26+ real GPU
        //        Inkling 2 chunks remain pending in `custom`.
        for fault_after_real_replays in [true, false] {
            let replayed = Arc::new(AtomicUsize::new(0));
            let r_cnt = Arc::clone(&replayed);
            let res = rustymetal::grad::value_and_grad(
                |ps| {
                    let l1 = batch_loss(&m, &batch)?;
                    let fault_out = ps[0].try_binary(&ps[0], BinaryOp::Add)?.try_sum(-1)?.try_sum(-1)?;
                    let rc = Arc::clone(&r_cnt);
                    register_inkling2_chunk_for_test(&m, "attn", 0, vec![ps[0].clone()], &fault_out, move |_, p| {
                        rc.fetch_add(1, Ordering::SeqCst);
                        let _gpu_tmp = p[0].try_binary(&p[0], BinaryOp::Mul)?;
                        Err(Error::Internal("injected gpu replay err".into()))
                    })?;
                    if fault_after_real_replays {
                        fault_out.try_binary(&l1, BinaryOp::Add)
                    } else {
                        l1.try_binary(&fault_out, BinaryOp::Add)
                    }
                },
                &primals,
            );
            assert!(
                matches!(&res, Err(Error::Internal(msg)) if msg == "injected gpu replay err"),
                "expected injected GPU replay Err, got {res:?}"
            );
            assert_eq!(replayed.load(Ordering::SeqCst), 1, "GPU replay Err closure must execute");
        }

        // 5. Mid-replay `panic` unwind on GPU in BOTH traversal orders (after real GPU replays
        //    and while real GPU chunks are pending in `custom`).
        for fault_after_real_replays in [true, false] {
            let replayed = Arc::new(AtomicUsize::new(0));
            let r_cnt = Arc::clone(&replayed);
            let panicked_replay = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = rustymetal::grad::value_and_grad(
                    |ps| {
                        let l1 = batch_loss(&m, &batch)?;
                        let fault_out = ps[0].try_binary(&ps[0], BinaryOp::Add)?.try_sum(-1)?.try_sum(-1)?;
                        let rc = Arc::clone(&r_cnt);
                        register_inkling2_chunk_for_test(&m, "ffn", 1, vec![ps[0].clone()], &fault_out, move |_, p| {
                            rc.fetch_add(1, Ordering::SeqCst);
                            let _gpu_tmp = p[0].try_binary(&p[0], BinaryOp::Mul)?;
                            panic!("injected gpu replay panic");
                        })?;
                        if fault_after_real_replays {
                            fault_out.try_binary(&l1, BinaryOp::Add)
                        } else {
                            l1.try_binary(&fault_out, BinaryOp::Add)
                        }
                    },
                    &primals,
                );
            }));
            assert!(panicked_replay.is_err());
            assert_eq!(replayed.load(Ordering::SeqCst), 1, "GPU replay panic closure must execute");
        }

        // 6. Subsequent normal step still succeeds cleanly after Err + panic unwinds.
        let st2 = tr.step_batch(&mut m, &batch).unwrap();
        assert!(st2.loss.is_finite());
    }

    clear_cache();
    assert_eq!(live_bytes(), 0, "live_bytes() must be 0 after Inkling 2 checkpoint unwind + drop");
    assert_eq!(owned_bytes(), 0, "owned_bytes() must be 0 after Inkling 2 checkpoint unwind + drop");
    assert_eq!(cached_bytes(), 0, "cached_bytes() must be 0 after Inkling 2 checkpoint unwind + drop");
}
