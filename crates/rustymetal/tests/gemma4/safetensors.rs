//! Zero-copy mapped dense BF16 Gemma 4 Hugging Face safetensors invariants
//! (`docs/FP_CONTRACT_GEMMA4.md` §2.4 / §5 Invariants 2, 3, 5;
//! `docs/FP_CONTRACT_LORA_MERGE.md` §3).

use super::synth_vals;
use crate::tmp_path::TmpPath;
use rustymetal::grad::value_and_grad;
use rustymetal::lora::{LoraAdapter, LoraConfig, LoraTrainer, Module, base_arrays, completion_mask};
use rustymetal::moe::{Experts, MoeConfig, V3RoutingConfig};
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Mlp, Projections, Weights};
use rustymetal::{Array, BinaryOp, Device, Dtype, Error};
use std::collections::HashMap;

#[path = "../support/gemma4_safetensors.rs"]
mod g4st;

/// Row-normalised merged-vs-unmerged logits bound for a BF16 weight merge
/// (`docs/FP_CONTRACT_LORA_MERGE.md` §3); measured `~5.06e-2` on this fixture, ~2x headroom.
const BF16_MERGE_ROW_GAP_TOL: f64 = 1.0e-1;

fn arr_bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn bf16_vals(v: &[f32], shape: &[usize], dev: Device) -> Array {
    Array::from_slice(v, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap()
}

fn owned_bf16_copy(a: &Array, dev: Device) -> Array {
    bf16_vals(&a.to_vec().unwrap(), a.shape(), dev)
}

fn dense_w(l: &Linear) -> Array {
    match l {
        Linear::Dense { w, .. } => w.clone(),
        _ => panic!("expected a dense linear"),
    }
}

fn ex_w(e: &Experts) -> Array {
    match e {
        Experts::Dense { w } => w.clone(),
        _ => panic!("expected dense experts"),
    }
}

fn sep_parts(p: &Projections) -> &[Linear] {
    match p {
        Projections::Separate(ls) => ls,
        _ => panic!("expected Separate projections"),
    }
}

fn moe_cfg() -> MoeConfig {
    MoeConfig {
        num_experts: g4st::E,
        num_experts_per_tok: g4st::TOP_K,
        moe_intermediate_size: g4st::I_MOE,
        shared_intermediate_size: None,
        norm_topk_prob: false,
        decoder_sparse_step: 1,
        mlp_only_layers: Vec::new(),
        sigmoid_pre_input: false,
        v3_routing: V3RoutingConfig::default(),
    }
}

fn logits_f32(m: &LlamaModel) -> Vec<f32> {
    m.logits_from_hidden(&m.hidden_states(&g4st::TOKENS).unwrap()).unwrap().to_vec().unwrap()
}

fn logits_bits(m: &LlamaModel) -> Vec<u32> {
    arr_bits(&m.logits_from_hidden(&m.hidden_states(&g4st::TOKENS).unwrap()).unwrap())
}

fn row_gap(a: &[f32], b: &[f32], cols: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (ra, rb) in a.chunks(cols).zip(b.chunks(cols)) {
        let scale = reference::check::max_finite_f64(rb.iter().map(|&y| f64::from(y).abs())).max(1e-12);
        let ra64: Vec<f64> = ra.iter().map(|&x| f64::from(x)).collect();
        let rb64: Vec<f64> = rb.iter().map(|&y| f64::from(y)).collect();
        let d = reference::check::max_abs_diff_f64(&ra64, &rb64);
        worst = worst.max(d / scale);
    }
    worst
}

/// `merge_weight`'s single-rounding oracle: `BF16(f32(W) + (B @ A) * scale)`.
fn merged_oracle(w: &Array, a: &Array, b: &Array, scale: f32) -> Array {
    let s = Array::scalar(scale, w.device()).unwrap();
    let delta = b.try_matmul(a).unwrap().try_binary(&s, BinaryOp::Mul).unwrap();
    let w32 = w.try_astype(Dtype::F32).unwrap().try_binary(&delta, BinaryOp::Add).unwrap();
    w32.try_astype(Dtype::BF16).unwrap().try_contiguous().unwrap()
}

/// Invariant 2: mapped dense safetensors q/k/v and gate/up projections stay `Separate` (owned
/// copies still fuse), and `Separate` forward is 0-ULP identical to `Fused`.
#[test]
fn mapped_qkv_and_gate_up_projections_stay_separate_owned_fuse() {
    let tmp = TmpPath::dir("rustymetal_gemma4_st", "separate");
    g4st::write_checkpoint(&tmp);
    let mut per_dev: Vec<Vec<u32>> = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let m = LlamaModel::load(&tmp, dev).unwrap();
        assert_eq!(m.activation_dtype(), Dtype::BF16, "{dev:?}");
        assert!(m.is_dense_float(), "{dev:?}");
        assert_eq!(m.weight_kind_summary(), "bf16 dense", "{dev:?}");
        assert_eq!(m.weight_bytes_split(), (0, g4st::expected_mapped_bytes()), "{dev:?}");
        let mut dev_bits: Vec<u32> = Vec::new();
        for i in 0..g4st::L {
            let b = &m.layers[i];
            let attn = b.attn().unwrap();
            let parts = sep_parts(&attn.qkv);
            assert_eq!(parts.len(), if i == 0 { 3 } else { 2 }, "layer {i} qkv parts ({dev:?})");
            let x = bf16_vals(&synth_vals(2 * g4st::D, 500 + i as u64, 0.5), &[2, g4st::D], dev);
            let mapped_out = attn.qkv.forward(&x).unwrap();
            let owned: Vec<Linear> = parts
                .iter()
                .map(|l| Linear::Dense { w: owned_bf16_copy(&dense_w(l), dev), bias: None })
                .collect();
            let fused = Projections::new(owned).unwrap();
            assert!(matches!(fused, Projections::Fused { .. }), "owned copies should fuse ({dev:?})");
            let fused_out = fused.forward(&x).unwrap();
            assert_eq!(mapped_out.len(), fused_out.len());
            for (p, (mo, fo)) in mapped_out.iter().zip(&fused_out).enumerate() {
                assert_eq!(arr_bits(mo), arr_bits(fo), "layer {i} qkv part {p} mapped != fused ({dev:?})");
                dev_bits.extend(arr_bits(mo));
            }
            let FeedForward::Dense(mlp) = &b.mlp else {
                panic!("layer {i}: expected a dense FFN ({dev:?})");
            };
            let gu = sep_parts(&mlp.gate_up);
            assert_eq!(gu.len(), 2, "layer {i} gate_up parts ({dev:?})");
            let xm = bf16_vals(&synth_vals(2 * g4st::D, 600 + i as u64, 0.5), &[2, g4st::D], dev);
            let m_gu = mlp.gate_up.forward(&xm).unwrap();
            let owned_gu: Vec<Linear> = gu
                .iter()
                .map(|l| Linear::Dense { w: owned_bf16_copy(&dense_w(l), dev), bias: None })
                .collect();
            let fused_gu = Projections::new(owned_gu).unwrap();
            assert!(matches!(fused_gu, Projections::Fused { .. }), "owned gate/up should fuse ({dev:?})");
            let f_gu = fused_gu.forward(&xm).unwrap();
            for (p, (mo, fo)) in m_gu.iter().zip(&f_gu).enumerate() {
                assert_eq!(arr_bits(mo), arr_bits(fo), "layer {i} gate/up part {p} mapped != fused ({dev:?})");
                dev_bits.extend(arr_bits(mo));
            }
            let owned_mlp = FeedForward::Dense(Mlp {
                gate_up: fused_gu,
                down: Linear::Dense { w: owned_bf16_copy(&dense_w(&mlp.down), dev), bias: None },
            });
            let mo = b.mlp.forward(&xm).unwrap();
            let oo = owned_mlp.forward(&xm).unwrap();
            assert_eq!(arr_bits(&mo), arr_bits(&oo), "layer {i} dense FFN mapped != owned ({dev:?})");
            dev_bits.extend(arr_bits(&mo));
        }
        per_dev.push(dev_bits);
    }
    assert_eq!(per_dev[0], per_dev[1], "mapped/fused projection outputs GPU != CPU");
}

/// Invariant 3: mapped fused BF16 `[E, 2*I, D]` gate/up stay zero-copy strided views and
/// `GatherMatmul` forward + VJP `dx` match a contiguous copy 0-ULP (forward, dx, dw).
#[test]
fn mapped_fused_bf16_experts_keep_strided_views_and_match_contiguous_gather_matmul() {
    let tmp = TmpPath::dir("rustymetal_gemma4_st", "experts");
    g4st::write_checkpoint(&tmp);
    let (t, s, d) = (3usize, 2usize, g4st::D);
    let idx_v: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % g4st::E) as u32).collect();
    let mut per_dev: Vec<Vec<u32>> = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let m = LlamaModel::load(&tmp, dev).unwrap();
        assert_eq!(m.weight_bytes_split(), (0, g4st::expected_mapped_bytes()), "{dev:?}");
        let moe = m.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap();
        let gate = ex_w(&moe.gate_exps);
        let up = ex_w(&moe.up_exps);
        let down = ex_w(&moe.down_exps);
        assert_eq!(gate.shape(), &[g4st::E, g4st::I_MOE, d]);
        assert_eq!(gate.strides(), &[2 * (g4st::I_MOE * d) as isize, d as isize, 1], "{dev:?} gate strides");
        assert_eq!(up.strides(), gate.strides(), "{dev:?} up strides");
        assert_eq!(up.offset(), gate.offset() + g4st::I_MOE * d, "{dev:?} up offset");
        assert_eq!(down.shape(), &[g4st::E, d, g4st::I_MOE]);
        assert_eq!(down.strides(), &[(d * g4st::I_MOE) as isize, g4st::I_MOE as isize, 1], "{dev:?} down strides");
        let idx = Array::from_indices(&idx_v, &[t, s], dev).unwrap();
        let run = |w: &Array| -> (Vec<u32>, Vec<u32>, Vec<u32>) {
            let n = w.shape()[1];
            let k = w.shape()[2];
            let x = bf16_vals(&synth_vals(t * s * k, 111 + k as u64, 0.7), &[t, s, k], dev);
            let g = bf16_vals(&synth_vals(t * s * n, 222 + n as u64, 0.7), &[t, s, n], dev);
            let fwd = x.try_gather_matmul(&idx, w).unwrap();
            let (_, mut grads) = value_and_grad(
                |p| (&p[0].try_gather_matmul(&idx, &p[1])? * &g).try_sum_axes(&[0, 1, 2], false),
                &[x.clone(), w.clone()],
            )
            .unwrap();
            let dw = grads.swap_remove(1);
            (arr_bits(&fwd), arr_bits(&grads[0]), arr_bits(&dw))
        };
        let mut dev_bits: Vec<u32> = Vec::new();
        for (name, w) in [("gate", gate), ("up", up), ("down", down)] {
            let wc = w.try_contiguous().unwrap();
            match name {
                "gate" | "up" => {
                    assert_eq!(wc.strides(), &[(g4st::I_MOE * d) as isize, d as isize, 1], "{dev:?} {name} contiguous strides");
                    assert_ne!(w.strides(), wc.strides(), "{dev:?} {name} is not a strided view");
                }
                _ => assert_eq!(wc.strides(), &[(d * g4st::I_MOE) as isize, g4st::I_MOE as isize, 1]),
            }
            assert_eq!(arr_bits(&w), arr_bits(&wc), "{dev:?} {name} view bits != contiguous copy");
            let (fwd_v, dx_v, dw_v) = run(&w);
            let (fwd_c, dx_c, dw_c) = run(&wc);
            assert_eq!(fwd_v, fwd_c, "{dev:?} {name} GatherMatmul forward view != contiguous");
            assert_eq!(dx_v, dx_c, "{dev:?} {name} GatherMatmul VJP dx view != contiguous");
            assert_eq!(dw_v, dw_c, "{dev:?} {name} GatherMatmul VJP dw view != contiguous");
            dev_bits.extend(fwd_v);
            dev_bits.extend(dx_v);
            dev_bits.extend(dw_v);
        }
        per_dev.push(dev_bits);
    }
    assert_eq!(per_dev[0], per_dev[1], "strided GatherMatmul GPU != CPU");
}

/// Non-mapped fused experts keep the contiguous copies with row-major strides and identical bits.
#[test]
fn non_mapped_fused_bf16_experts_fall_back_to_contiguous_copies() {
    let tmp = TmpPath::dir("rustymetal_gemma4_st", "fallback");
    g4st::write_checkpoint(&tmp);
    let mapped = LlamaModel::load(&tmp, Device::Cpu).unwrap();
    let mm = mapped.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap();
    let names = [
        format!("{}layers.0.experts.gate_up_proj", g4st::PREFIX),
        format!("{}layers.0.experts.down_proj", g4st::PREFIX),
    ];
    let mut map = HashMap::new();
    for (n, a) in g4st::tensors() {
        if names.contains(&n) {
            map.insert(n, a);
        }
    }
    assert_eq!(map.len(), 2);
    let w = Weights::from_arrays(map);
    let prefix = format!("{}layers.0.experts", g4st::PREFIX);
    let (gate, up, down) = Experts::load_hf_fused_v5(&w, &prefix, &moe_cfg()).unwrap();
    let (gate, up, down) = (ex_w(&gate), ex_w(&up), ex_w(&down));
    let (d, im, e) = (g4st::D, g4st::I_MOE, g4st::E);
    assert_eq!(gate.shape(), &[e, im, d]);
    assert_eq!(gate.strides(), &[(im * d) as isize, d as isize, 1], "non-mapped gate must be contiguous");
    assert_eq!(up.strides(), &[(im * d) as isize, d as isize, 1], "non-mapped up must be contiguous");
    assert_eq!(down.shape(), &[e, d, im]);
    assert_eq!(down.strides(), &[(d * im) as isize, im as isize, 1], "non-mapped down must be contiguous");
    assert_eq!(arr_bits(&gate), arr_bits(&ex_w(&mm.gate_exps)));
    assert_eq!(arr_bits(&up), arr_bits(&ex_w(&mm.up_exps)));
    assert_eq!(arr_bits(&down), arr_bits(&ex_w(&mm.down_exps)));
}

/// Invariant 5: a BF16 Gemma 4 safetensors LoRA merge round-trip matches the documented
/// `docs/FP_CONTRACT_LORA_MERGE.md` tolerance (not 0-ULP), with a bit-exact single-rounding
/// oracle on the merged weights and path equivalence (`merge_attached` == `merge_into`).
#[test]
fn bf16_gemma4_lora_merge_round_trip_matches_documented_tolerance() {
    let tmp = TmpPath::dir("rustymetal_gemma4_st", "merge");
    g4st::write_checkpoint(&tmp);
    let mask = completion_mask(4, g4st::TOKENS.len());
    let mut merged_per_dev: Vec<Vec<u32>> = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut m = LlamaModel::load(&tmp, dev).unwrap();
        assert_eq!(m.activation_dtype(), Dtype::BF16, "{dev:?}");
        assert!(m.is_dense_float(), "{dev:?}");
        assert_eq!(m.weight_kind_summary(), "bf16 dense", "{dev:?}");
        let base_f = logits_f32(&m);
        let base_bits = logits_bits(&m);
        let frozen_before: Vec<Vec<u32>> = base_arrays(&m).iter().map(arr_bits).collect();
        let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 31, ..LoraConfig::all_linear() };
        let ad = LoraAdapter::new(&m, lcfg).unwrap();
        assert_eq!(ad.params().len(), 26, "{dev:?}");
        assert!(ad.get(0, Module::V).is_some());
        assert!(ad.get(1, Module::V).is_none());
        assert_eq!(ad.get(0, Module::Q).unwrap().b.shape(), &[g4st::H * g4st::HD_SWA, 4]);
        assert_eq!(ad.get(1, Module::Q).unwrap().b.shape(), &[g4st::H * g4st::HD_GLOBAL, 4]);
        m.adapter = Some(ad);
        assert_eq!(logits_bits(&m), base_bits, "B=0 adapter changed logits ({dev:?})");
        let mut tr = LoraTrainer::new(&m, 1e-2, 0.0).unwrap();
        for _ in 0..3 {
            tr.step(&mut m, &g4st::TOKENS, &mask).unwrap();
        }
        let unmerged_f = logits_f32(&m);
        let unmerged_bits = logits_bits(&m);
        let adapted_gap = row_gap(&unmerged_f, &base_f, g4st::V);
        assert!(adapted_gap > 1e-2, "{dev:?} adapter barely changed logits: row_gap {adapted_gap:e}");
        let frozen_after: Vec<Vec<u32>> = base_arrays(&m).iter().map(arr_bits).collect();
        assert_eq!(frozen_before, frozen_after, "frozen base weights mutated ({dev:?})");

        let ad_dir = tmp.join(format!("ad-{dev:?}"));
        m.adapter.as_ref().unwrap().save(&ad_dir).unwrap();
        let mut m2 = LlamaModel::load(&tmp, dev).unwrap();
        LoraAdapter::load_into(&ad_dir, &mut m2).unwrap();
        assert_eq!(logits_bits(&m2), unmerged_bits, "reloaded adapter logits != trained ({dev:?})");

        // single-rounding oracle on two adapted weights, from the loaded adapter
        let o_w = dense_w(&m2.layers[0].attn().unwrap().o);
        let q_w = dense_w(&sep_parts(&m2.layers[0].attn().unwrap().qkv)[0]);
        let (want_o, want_q) = {
            let ad2 = m2.adapter.as_ref().unwrap();
            let lo = ad2.get(0, Module::O).unwrap();
            let lq = ad2.get(0, Module::Q).unwrap();
            (merged_oracle(&o_w, &lo.a, &lo.b, lo.scale), merged_oracle(&q_w, &lq.a, &lq.b, lq.scale))
        };
        LoraAdapter::merge_attached(&mut m2, None).unwrap();
        assert!(m2.adapter.is_none(), "{dev:?}");
        let qkv = &m2.layers[0].attn().unwrap().qkv;
        assert!(matches!(qkv, Projections::Separate(_)), "mapped Separate qkv fused by merge ({dev:?})");
        assert_eq!(
            arr_bits(&dense_w(&m2.layers[0].attn().unwrap().o)),
            arr_bits(&want_o),
            "merged o_proj != single-rounding oracle ({dev:?})"
        );
        assert_eq!(
            arr_bits(&dense_w(&sep_parts(qkv)[0])),
            arr_bits(&want_q),
            "merged q_proj != single-rounding oracle ({dev:?})"
        );
        let merged_f = logits_f32(&m2);
        let merged_bits = logits_bits(&m2);
        let merge_gap = row_gap(&merged_f, &unmerged_f, g4st::V);
        let base_gap = row_gap(&merged_f, &base_f, g4st::V);
        assert!(base_gap > 1e-2, "{dev:?} merged model matches base logits: row_gap {base_gap:e}");
        eprintln!(
            "{dev:?}: BF16 merge row_gap {merge_gap:e} (tol {BF16_MERGE_ROW_GAP_TOL:e}); adapted gap {adapted_gap:e}; base gap {base_gap:e}"
        );
        assert!(
            merge_gap <= BF16_MERGE_ROW_GAP_TOL,
            "{dev:?} BF16 merged vs unmerged row_gap {merge_gap:e} > tol {BF16_MERGE_ROW_GAP_TOL:e}"
        );

        let mut m3 = LlamaModel::load(&tmp, dev).unwrap();
        LoraAdapter::load_into(&ad_dir, &mut m3).unwrap();
        let ad3 = m3.adapter.take().unwrap();
        ad3.merge_into(&mut m3, None).unwrap();
        assert!(m3.adapter.is_none(), "{dev:?}");
        assert_eq!(logits_bits(&m3), merged_bits, "merge_into bits != merge_attached bits ({dev:?})");
        merged_per_dev.push(merged_bits);
    }
    assert_eq!(merged_per_dev[0], merged_per_dev[1], "merged Gemma 4 logits GPU != CPU");
}

/// Patched checkpoint export (`save_merged_checkpoint` / `rustymetal lora-merge`) on multi-shard
/// BF16 Gemma 4 with vision passthrough + `processor_config.json`: 0-ULP single-rounding oracle,
/// 0-ULP reloaded logits vs in-memory merge, untouched shard canonical symlink vs `--copy-shards`,
/// and pinned `Unsupported` refusal on `--dtype != base_dtype` (`docs/FP_CONTRACT_LORA_MERGE.md` §3).
#[test]
fn bf16_gemma4_lora_merge_patched_checkpoint_export_and_dtype_refusal() {
    use rustymetal::finetune::PatchOpts;
    use rustymetal::lora::{save_merged_checkpoint, save_merged_checkpoint_with_opts};
    use rustymetal::safetensors::SafeTensors;

    let tmp = TmpPath::dir("rustymetal_gemma4_st", "patched_merge");
    let src_dir = tmp.join("base");
    g4st::write_checkpoint(&src_dir);
    std::fs::write(src_dir.join("processor_config.json"), r#"{"processor_class":"Gemma4Processor"}"#).unwrap();

    let mask = completion_mask(4, g4st::TOKENS.len());

    // 1. Layer-1-only adapter + `lm_head` (`modules_to_save`): Shard 1 (`embed` + `layers.0`) is
    //    untouched and symlinked, Shard 2 (`layers.1` + `norm` + `lm_head`) is rewritten streaming.
    let mut m_train = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
    let base_f = logits_f32(&m_train);
    let mut lcfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        layers_to_transform: Some(vec![1]),
        seed: 73,
        ..LoraConfig::all_linear()
    };
    lcfg.modules_to_save = vec!["lm_head".into()];
    m_train.adapter = Some(LoraAdapter::new(&m_train, lcfg).unwrap());
    let mut tr = LoraTrainer::new(&m_train, 1e-2, 0.0).unwrap();
    for _ in 0..3 {
        tr.step(&mut m_train, &g4st::TOKENS, &mask).unwrap();
    }
    let unmerged_f = logits_f32(&m_train);
    let ad_dir = tmp.join("adapter-l1");
    m_train.adapter.as_ref().unwrap().save(&ad_dir).unwrap();

    // Capture single-rounding oracle for layer 1 `q_proj` and `mlp.down_proj` before merging.
    let (want_l1_q, want_l1_down, want_lm_head) = {
        let ad = m_train.adapter.as_ref().unwrap();
        let lq = ad.get(1, Module::Q).unwrap();
        let ld = ad.get(1, Module::Down).unwrap();
        let qw = dense_w(&sep_parts(&m_train.layers[1].attn().unwrap().qkv)[0]);
        let dw = match &m_train.layers[1].mlp {
            FeedForward::Dense(mlp) => dense_w(&mlp.down),
            _ => panic!("expected dense mlp"),
        };
        let hw = dense_w(m_train.lm_head.as_ref().unwrap());
        (
            merged_oracle(&qw, &lq.a, &lq.b, lq.scale),
            merged_oracle(&dw, &ld.a, &ld.b, ld.scale),
            hw,
        )
    };

    // Refuse `--dtype != base_dtype` (`F32`, `F16`) with exact pinned string and zero mutation.
    for bad_dt in [Dtype::F32, Dtype::F16] {
        let mut m_ref = LlamaModel::load(&src_dir, Device::Cpu).unwrap();
        LoraAdapter::load_into(&ad_dir, &mut m_ref).unwrap();
        let ad_ref = m_ref.adapter.clone().unwrap();
        let before_bits = logits_bits(&m_ref);
        let bad_out = tmp.join(format!("bad-dt-{bad_dt:?}"));
        let err = save_merged_checkpoint(&mut m_ref, &ad_ref, &src_dir, &bad_out, Some(bad_dt)).unwrap_err();
        match err {
            Error::Unsupported(msg) => assert_eq!(
                msg,
                "lora_merge on a multimodal/Gemma 4 checkpoint preserves the base dtype; drop --dtype or pass the base dtype"
            ),
            other => panic!("expected Unsupported, got {other:?}"),
        }
        assert!(!bad_out.exists(), "refused dtype cast must not create out_dir");
        assert!(m_ref.adapter.is_some());
        assert_eq!(logits_bits(&m_ref), before_bits);
    }

    // Same-dtype export (`None` with symlinked untouched Shard 1, and `Some(Dtype::BF16)` with `--copy-shards`).
    let out_cow = tmp.join("merged-cow");
    let mut m_cow = LlamaModel::load(&src_dir, Device::Gpu).unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m_cow).unwrap();
    let ad_cow = m_cow.adapter.take().unwrap();
    let written_cow = save_merged_checkpoint(&mut m_cow, &ad_cow, &src_dir, &out_cow, None).unwrap();
    assert_eq!(written_cow.len(), 2);
    assert!(
        std::fs::symlink_metadata(out_cow.join("model-00001-of-00002.safetensors"))
            .unwrap()
            .file_type()
            .is_symlink(),
        "untouched Shard 1 must be a canonical symlink"
    );
    assert!(
        std::fs::symlink_metadata(out_cow.join("model-00002-of-00002.safetensors"))
            .unwrap()
            .file_type()
            .is_file(),
        "touched Shard 2 must be a rewritten regular file"
    );
    assert!(out_cow.join("processor_config.json").is_file());

    // Verify 0-ULP single-rounding oracle and byte-verbatim untouched tensors in touched Shard 2.
    let st_src2 = SafeTensors::open(src_dir.join("model-00002-of-00002.safetensors"), Device::Cpu).unwrap();
    let st_out2 = SafeTensors::open(out_cow.join("model-00002-of-00002.safetensors"), Device::Cpu).unwrap();
    assert_eq!(
        arr_bits(&st_out2.get(&format!("{}layers.1.self_attn.q_proj.weight", g4st::PREFIX)).unwrap()),
        arr_bits(&want_l1_q)
    );
    assert_eq!(
        arr_bits(&st_out2.get(&format!("{}layers.1.mlp.down_proj.weight", g4st::PREFIX)).unwrap()),
        arr_bits(&want_l1_down)
    );
    assert_eq!(arr_bits(&st_out2.get("lm_head.weight").unwrap()), arr_bits(&want_lm_head));
    for untouched in [
        format!("{}layers.1.experts.down_proj", g4st::PREFIX),
        format!("{}layers.1.router.per_expert_scale", g4st::PREFIX),
        format!("{}norm.weight", g4st::PREFIX),
    ] {
        assert_eq!(
            st_out2.raw_bytes(&untouched).unwrap(),
            st_src2.raw_bytes(&untouched).unwrap(),
            "untouched tensor {untouched} in touched shard must be byte-verbatim"
        );
    }

    let rel_gpu = LlamaModel::load(&out_cow, Device::Gpu).unwrap();
    let rel_cpu = LlamaModel::load(&out_cow, Device::Cpu).unwrap();
    let merged_bits = logits_bits(&m_cow);
    assert_eq!(logits_bits(&rel_gpu), merged_bits);
    assert_eq!(logits_bits(&rel_cpu), merged_bits);
    let gap = row_gap(&logits_f32(&rel_gpu), &unmerged_f, g4st::V);
    assert!(gap <= BF16_MERGE_ROW_GAP_TOL, "BF16 merge row_gap {gap:e} > {BF16_MERGE_ROW_GAP_TOL:e}");
    assert!(row_gap(&logits_f32(&rel_gpu), &base_f, g4st::V) > 1e-2);

    // Explicit `--dtype bf16` (matching base dtype) + `copy_shards: true` writes regular files with identical bits.
    let out_copy = tmp.join("merged-copy");
    let mut m_copy = LlamaModel::load(&src_dir, Device::Cpu).unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m_copy).unwrap();
    let ad_copy = m_copy.adapter.take().unwrap();
    save_merged_checkpoint_with_opts(
        &mut m_copy,
        &ad_copy,
        &src_dir,
        &out_copy,
        Some(Dtype::BF16),
        &PatchOpts { copy_shards: true },
    )
    .unwrap();
    assert!(
        !std::fs::symlink_metadata(out_copy.join("model-00001-of-00002.safetensors"))
            .unwrap()
            .file_type()
            .is_symlink(),
        "--copy-shards must write regular file for untouched Shard 1"
    );
    let rel_copy = LlamaModel::load(&out_copy, Device::Cpu).unwrap();
    assert_eq!(logits_bits(&rel_copy), merged_bits);

    // End-to-end `rustymetal lora-merge` CLI subprocess on Gemma 4 (`--copy-shards` + `--dtype f32` refusal).
    let cli_bad = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args([
            "lora-merge",
            "--cpu",
            "--dtype",
            "f32",
            "--base",
            src_dir.to_str().unwrap(),
            "--adapter",
            ad_dir.to_str().unwrap(),
            "--out",
            tmp.join("cli-bad").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(cli_bad.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&cli_bad.stderr).contains(
            "lora_merge on a multimodal/Gemma 4 checkpoint preserves the base dtype; drop --dtype or pass the base dtype"
        )
    );
    let out_cli = tmp.join("merged-cli");
    let cli_ok = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args([
            "lora-merge",
            "--cpu",
            "--copy-shards",
            "--base",
            src_dir.to_str().unwrap(),
            "--adapter",
            ad_dir.to_str().unwrap(),
            "--out",
            out_cli.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(cli_ok.status.success(), "stderr: {}", String::from_utf8_lossy(&cli_ok.stderr));
    let rel_cli = LlamaModel::load(&out_cli, Device::Cpu).unwrap();
    assert_eq!(logits_bits(&rel_cli), merged_bits);
}

struct Case {
    label: &'static str,
    config: String,
    tensors: Vec<(String, Array)>,
    unsupported: bool,
    want: String,
}

fn without(names: &[String]) -> Vec<(String, Array)> {
    g4st::tensors().into_iter().filter(|(n, _)| !names.iter().any(|x| x == n)).collect()
}

fn with_extra(mut base: Vec<(String, Array)>, name: String, shape: &[usize], dt: Dtype) -> Vec<(String, Array)> {
    let n: usize = shape.iter().product();
    let a = Array::from_slice(&synth_vals(n, 4242, 0.1), shape, Device::Cpu).unwrap();
    base.push((name, if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }));
    base
}

/// Fail-closed refusals of the Gemma 4 HF safetensors loader (§2.4): exact variant and string.
#[test]
fn gemma4_hf_loader_refuses_unsupported_configs_and_tensors() {
    let p = g4st::PREFIX;
    let full = |l: &str| format!("{p}{l}");
    let l0 = full("layers.0");
    let cases = vec![
        Case {
            label: "ple tensor",
            config: g4st::config_json(),
            tensors: with_extra(g4st::tensors(), full("embed_tokens_per_layer.weight"), &[4, g4st::D], Dtype::BF16),
            unsupported: false,
            want: format!(
                "Gemma 4 PLE tensor {:?} present without hidden_size_per_layer_input > 0",
                full("embed_tokens_per_layer.weight")
            ),
        },
        Case {
            label: "hidden_size_per_layer_input",
            config: g4st::config_with_text_field(r#""hidden_size_per_layer_input": 16"#),
            tensors: g4st::tensors(),
            unsupported: false,
            want: format!(
                "Gemma 4 hidden_size_per_layer_input = 16 but tensor {:?} is missing",
                full("embed_tokens_per_layer.weight")
            ),
        },
        Case {
            label: "num_kv_shared_layers",
            config: g4st::config_with_text_field(r#""num_kv_shared_layers": 1"#),
            tensors: g4st::tensors(),
            unsupported: false,
            want: "Gemma 4 topology: shared layer 1 (global) has no non-shared donor in 0..1".into(),
        },
        Case {
            label: "use_double_wide_mlp",
            config: g4st::config_with_text_field(r#""use_double_wide_mlp": true"#),
            tensors: g4st::tensors(),
            unsupported: false,
            want: "Gemma 4 use_double_wide_mlp = true requires num_kv_shared_layers > 0 and dense FFN".into(),
        },
        Case {
            label: "attention_bias",
            config: g4st::config_with_text_field(r#""attention_bias": true"#),
            tensors: g4st::tensors(),
            unsupported: true,
            want: "Gemma 4 attention_bias = true is not supported".into(),
        },
        Case {
            label: "hidden_activation",
            config: g4st::config_replace(r#""hidden_activation": "gelu_pytorch_tanh""#, r#""hidden_activation": "silu""#),
            tensors: g4st::tensors(),
            unsupported: true,
            want: r#"config.json: hidden_activation "silu" (only "gelu_pytorch_tanh" is supported for Gemma 4)"#.into(),
        },
        Case {
            label: "layer_types",
            config: g4st::config_replace(
                r#""layer_types": ["sliding_attention", "full_attention"]"#,
                r#""layer_types": ["chunked_attention", "full_attention"]"#,
            ),
            tensors: g4st::tensors(),
            unsupported: true,
            want: r#"Gemma 4 layer_types entry "chunked_attention" is not supported"#.into(),
        },
        Case {
            label: "quantised scales tensor",
            config: g4st::config_json(),
            tensors: with_extra(g4st::tensors(), full("layers.0.self_attn.q_proj.scales"), &[g4st::D], Dtype::F32),
            unsupported: true,
            want: format!(
                "{}: quantised tensors are not supported by the Gemma 4 safetensors loader (dense float only)",
                full("layers.0.self_attn.q_proj")
            ),
        },
        Case {
            label: "missing v_proj",
            config: g4st::config_json(),
            tensors: without(&[full("layers.0.self_attn.v_proj.weight")]),
            unsupported: false,
            want: format!(
                "{}: missing tensor (layer 0 is sliding_attention with attention_k_eq_v = true)",
                full("layers.0.self_attn.v_proj.weight")
            ),
        },
        Case {
            label: "unexpected v_proj",
            config: g4st::config_json(),
            tensors: with_extra(g4st::tensors(), full("layers.1.self_attn.v_proj.weight"), &[g4st::HKV_GLOBAL * g4st::HD_GLOBAL, g4st::D], Dtype::BF16),
            unsupported: false,
            want: format!(
                "{}: unexpected tensor (layer 1 is full_attention with attention_k_eq_v = true)",
                full("layers.1.self_attn.v_proj.weight")
            ),
        },
        Case {
            label: "router without experts",
            config: g4st::config_json(),
            tensors: without(&[full("layers.0.router.proj.weight")]),
            unsupported: false,
            want: format!("{l0}: router.proj.weight and experts.gate_up_proj must both be present (router missing, experts present)"),
        },
        Case {
            label: "enabled MoE without router or experts",
            config: g4st::config_json(),
            tensors: without(&[full("layers.0.router.proj.weight"), full("layers.0.experts.gate_up_proj")]),
            unsupported: false,
            want: format!("{l0}: missing {l0}.router.proj.weight (config.json enable_moe_block is true)"),
        },
        Case {
            label: "MoE tensors with MoE disabled",
            config: g4st::config_replace(r#""enable_moe_block": true"#, r#""enable_moe_block": false"#),
            tensors: g4st::tensors(),
            unsupported: false,
            want: format!("{l0}: router/experts tensors present but config.json does not enable enable_moe_block"),
        },
        Case {
            label: "missing lm_head",
            config: g4st::config_json(),
            tensors: without(&["lm_head.weight".to_string()]),
            unsupported: false,
            want: "tie_word_embeddings is false but there is no lm_head.weight".into(),
        },
        Case {
            label: "missing embed_tokens",
            config: g4st::config_json(),
            tensors: without(&[full("embed_tokens.weight")]),
            unsupported: false,
            want: "no embed_tokens.weight tensor".into(),
        },
    ];
    let tmp = TmpPath::dir("rustymetal_gemma4_st", "refusals");
    for (i, c) in cases.iter().enumerate() {
        let dir = tmp.join(format!("case-{i}"));
        g4st::write_single(&dir, &c.config, &c.tensors);
        match LlamaModel::load(&dir, Device::Cpu) {
            Err(Error::Unsupported(m)) if c.unsupported => assert_eq!(m, c.want, "case {}", c.label),
            Err(Error::Format(m)) if !c.unsupported => assert_eq!(m, c.want, "case {}", c.label),
            Err(e) => panic!("case {} ({}): unexpected error {e}", c.label, i),
            Ok(_) => panic!("case {} ({}): loaded without error", c.label, i),
        }
    }
}

/// Synthetic `<256 MiB` dense-BF16 routed-MoE Gemma 4 matching 26B geometry (`256/512` head dims,
/// `k_eq_v = true`, `final_logit_softcapping = 30.0`, routed BF16 experts, saturated `|gate| >= 70`),
/// trained with `checkpoint_every = 1`, `--targets attn`, and `4x1` accumulation across the
/// 256-query attention VJP chunk boundary: finite gradients and `grad_norm` BEFORE 0-ULP GPU == CPU.
#[test]
fn bf16_gemma4_26b_shape_routed_moe_checkpointed_accum4_finite_zero_ulp() {
    use rustymetal::lora::Batch;
    let (d, h, hkv, hkv_g, hd_swa, hd_glo, f_dim, i_moe, e, top_k, v, l) = (64, 2, 1, 1, 256, 512, 64, 32, 4, 2, 64, 2);
    let p = g4st::PREFIX;
    let cfg = format!(
        r#"{{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":{l},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd_swa},"global_head_dim":{hd_glo},"num_global_key_value_heads":{hkv_g},"attention_k_eq_v":true,"intermediate_size":{f_dim},"moe_intermediate_size":{i_moe},"num_experts":{e},"top_k_experts":{top_k},"enable_moe_block":true,"vocab_size":{v},"rms_norm_eps":1e-06,"sliding_window":64,"tie_word_embeddings":false,"hidden_activation":"gelu_pytorch_tanh","final_logit_softcapping":30.0,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":10000.0}},"full_attention":{{"rope_type":"proportional","rope_theta":1000000.0,"partial_rotary_factor":0.25}}}}}}}}"#
    );
    let (mut seed, mut ts, bf, f32_) = (9100u64, Vec::new(), Dtype::BF16, Dtype::F32);
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        seed += 1;
        let vals: Vec<f32> = synth_vals(shape.iter().product(), seed, scale).into_iter().map(|x| center + x).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        ts.push((name, if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }));
    };
    let sc = |k: usize| 0.5 / (k as f32).sqrt();
    add(format!("{p}embed_tokens.weight"), &[v, d], 0.4, 0.0, bf);
    for i in 0..l {
        let lp = format!("{p}layers.{i}");
        let (hd, kv, has_v) = if i == 0 { (hd_swa, hkv, true) } else { (hd_glo, hkv_g, false) };
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], sc(d), 0.0, bf);
        add(format!("{lp}.self_attn.k_proj.weight"), &[kv * hd, d], sc(d), 0.0, bf);
        if has_v { add(format!("{lp}.self_attn.v_proj.weight"), &[kv * hd, d], sc(d), 0.0, bf); }
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], sc(h * hd), 0.0, bf);
        for qk in ["q_norm", "k_norm"] { add(format!("{lp}.self_attn.{qk}.weight"), &[hd], 0.15, 1.0, bf); }
        for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm", "pre_feedforward_layernorm_2", "post_feedforward_layernorm_1", "post_feedforward_layernorm_2"] {
            add(format!("{lp}.{nm}.weight"), &[d], 0.15, 1.0, bf);
        }
        // Saturate layer-0 dense & routed GeGLU gates (|gate| >= 70) while keeping down_proj bounded.
        add(format!("{lp}.mlp.gate_proj.weight"), &[f_dim, d], if i == 0 { 45.0 } else { sc(d) }, 0.0, bf);
        add(format!("{lp}.mlp.up_proj.weight"), &[f_dim, d], sc(d), 0.0, bf);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f_dim], if i == 0 { 0.02 / (f_dim as f32).sqrt() } else { sc(f_dim) }, 0.0, bf);
        add(format!("{lp}.layer_scalar"), &[1], 0.05, 1.0, f32_);
        add(format!("{lp}.router.proj.weight"), &[e, d], 0.4, 0.0, f32_);
        add(format!("{lp}.router.scale"), &[d], 0.1, 1.0, f32_);
        add(format!("{lp}.router.per_expert_scale"), &[e], 0.1, 1.0, f32_);
        add(format!("{lp}.experts.gate_up_proj"), &[e, 2 * i_moe, d], if i == 0 { 45.0 } else { sc(d) }, 0.0, bf);
        add(format!("{lp}.experts.down_proj"), &[e, d, i_moe], if i == 0 { 0.01 / (i_moe as f32).sqrt() } else { sc(i_moe) }, 0.0, bf);
    }
    add(format!("{p}norm.weight"), &[d], 0.15, 1.0, bf);
    add("lm_head.weight".into(), &[v, d], sc(d), 0.0, bf);
    let tmp = TmpPath::dir("rustymetal_gemma4_st", "26b_accum4");
    g4st::write_single(&tmp, &cfg, &ts);
    assert!(ts.iter().map(|(_, a)| a.size() * a.dtype().size()).sum::<usize>() < 256 * 1024 * 1024);
    let mbs: Vec<Batch> = [260usize, 258, 257, 259].iter().enumerate().map(|(k, &len)| {
        let toks: Vec<u32> = (0..len).map(|j| ((j * 7 + k * 13 + 3) % v) as u32).collect();
        Batch::single(&toks, &completion_mask(len - 32, len)).unwrap()
    }).collect();
    let lcfg = LoraConfig { r: 4, alpha: 8.0, seed: 41, target_modules: LoraConfig::parse_targets("attn").unwrap(), ..LoraConfig::default() };
    let run = |dev: Device, ck: usize| -> (Vec<Vec<u32>>, u32, u32, Vec<Vec<u32>>) {
        let mut m = LlamaModel::load(&tmp, dev).unwrap();
        m.checkpoint_every = ck;
        m.adapter = Some(LoraAdapter::new(&m, lcfg.clone()).unwrap());
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
        for mb in &mbs { tr.accumulate(&m, mb).unwrap(); }
        let (grads, loss, _) = tr.accumulated().unwrap();
        let g_bits: Vec<Vec<u32>> = grads.iter().enumerate().map(|(i, g)| {
            let vals = g.to_vec().unwrap();
            assert!(vals.iter().all(|x| x.is_finite()), "{dev:?} ck={ck}: non-finite grad[{i}]");
            vals.iter().map(|x| x.to_bits()).collect()
        }).collect();
        assert!(loss.to_vec().unwrap()[0].is_finite(), "{dev:?} ck={ck}: non-finite loss");
        let st = tr.apply(&mut m).unwrap();
        assert!(st.loss.is_finite() && st.grad_norm.is_finite() && st.grad_norm > 0.0, "{dev:?} ck={ck}: bad stats {st:?}");
        (g_bits, st.loss.to_bits(), st.grad_norm.to_bits(), m.adapter.as_ref().unwrap().params().iter().map(arr_bits).collect())
    };
    let g_ck1 = run(Device::Gpu, 1);
    assert_eq!(g_ck1, run(Device::Cpu, 1), "26B-shape BF16 routed-MoE ck=1 accum=4: GPU != CPU");
    assert_eq!(g_ck1, run(Device::Gpu, 0), "26B-shape BF16 routed-MoE accum=4: ck=1 != ck=0");
}
