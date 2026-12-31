#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Op-level SAC (`train-p2-4c-op-level-sac`) Metal dispatch-count (`1x` base forward GEMM per
//! traced side vs `2x` under `--checkpoint-every 1`, reconciled against `alloc::kernel_profile()`
//! and `alloc::kernel_trace()`) and post-step allocator release (`live_bytes == m_static`) proof.

use crate::{L, alloc_guard};
use reference::rng::Rng;
use rustymetal::alloc;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair, RefPolicyMode, policy_pair_nll_sums};
use rustymetal::lora::{Batch, LoraAdapter, LoraConfig, LoraTrainer};
use rustymetal::nn::{Config, LlamaModel, SacDecoderFamily, TrainingCheckpointSchedule, Weights};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, json};
use std::collections::HashMap;

type ProfileRows = Vec<(String, usize, f64)>;
type TraceRows = Vec<(String, f64)>;

/// RAII guard restoring global `kernel_profile` and `kernel_trace` flags on every exit path.
struct KernelProfileGuard {
    prev_profile: bool,
    prev_trace: bool,
}

impl KernelProfileGuard {
    fn enter() -> Self {
        let prev_profile = alloc::kernel_profile_active();
        let prev_trace = alloc::kernel_trace_active();
        let _ = alloc::kernel_profile();
        let _ = alloc::kernel_trace();
        alloc::set_kernel_trace(true);
        alloc::set_kernel_profile(true);
        Self { prev_profile, prev_trace }
    }

    fn drain(&self) -> (ProfileRows, TraceRows) {
        (alloc::kernel_profile(), alloc::kernel_trace())
    }
}

impl Drop for KernelProfileGuard {
    fn drop(&mut self) {
        let _ = alloc::kernel_profile();
        let _ = alloc::kernel_trace();
        alloc::set_kernel_profile(self.prev_profile);
        alloc::set_kernel_trace(self.prev_trace);
    }
}

fn q8_0_weight(vals: &[f32], rows: usize, k: usize, dev: Device) -> GgufWeight {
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
    GgufWeight::from_blocks(&out, GgufFormat::Q8_0, &[rows, k], dev).unwrap()
}

/// Build a 2-layer dense Qwen3 model on Metal GPU with distinct dimensions so every native
/// projection group has an unambiguous output width:
/// - `d = 64`, `h = 4`, `hkv = 2`, `hd = 32` (`d_q = 128`, `d_kv = 64`, fused `qkv = 256`)
/// - `inter = 160` (fused `gate_up = 320`, `o = 64`, `down = 64`)
/// - Untied `lm_head` (`V = 96`, BF16 dense — never `GgufMatmul`!)
///
/// When `gguf_base = true`, all 4 native projection groups per layer (`qkv`, `o`, `gate_up`,
/// `down`) are `GgufFormat::Q8_0` so `Prim::GgufMatmul` is 100% exclusively decoder base-forward
/// GEMMs (`4 * L = 8` per forward pass), completely disjoint from `GgufMatmulT` input VJPs,
/// `Copy` replays, `Matmul` LoRA adapter GEMMs, and dense `lm_head`.
fn build_profile_model(gguf_base: bool, seed: u64) -> LlamaModel {
    let dev = Device::Gpu;
    let (v, d, h, hkv, hd, f) = (96usize, 64usize, 4usize, 2usize, 32usize, 160usize);
    let cfg_s = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{L},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_s).unwrap()).unwrap();
    let mut r = Rng::new(seed);
    let mut arrays = HashMap::new();
    let mut gguf = HashMap::new();
    let add_dense = |r: &mut Rng, arrays: &mut HashMap<String, Array>, name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap();
        arrays.insert(name, if dt == Dtype::F32 { a } else { a.astype(dt) });
    };
    let add_proj = |r: &mut Rng, arrays: &mut HashMap<String, Array>, gguf: &mut HashMap<String, GgufWeight>, name: String, rows: usize, cols: usize, scale: f32| {
        let vals: Vec<f32> = (0..rows * cols).map(|_| r.uniform(-scale, scale)).collect();
        if gguf_base {
            gguf.insert(name, q8_0_weight(&vals, rows, cols, dev));
        } else {
            arrays.insert(name, Array::from_slice(&vals, &[rows, cols], dev).unwrap().astype(Dtype::BF16));
        }
    };
    add_dense(&mut r, &mut arrays, "model.embed_tokens.weight".into(), &[v, d], 0.5, 0.0, Dtype::BF16);
    for i in 0..L {
        let p = format!("model.layers.{i}");
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.self_attn.q_proj.weight"), h * hd, d, 0.5 / (d as f32).sqrt());
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.self_attn.k_proj.weight"), hkv * hd, d, 0.5 / (d as f32).sqrt());
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.self_attn.v_proj.weight"), hkv * hd, d, 0.5 / (d as f32).sqrt());
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.self_attn.o_proj.weight"), d, h * hd, 0.5 / ((h * hd) as f32).sqrt());
        add_dense(&mut r, &mut arrays, format!("{p}.self_attn.q_norm.weight"), &[hd], 0.2, 1.0, Dtype::BF16);
        add_dense(&mut r, &mut arrays, format!("{p}.self_attn.k_norm.weight"), &[hd], 0.2, 1.0, Dtype::BF16);
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.mlp.gate_proj.weight"), f, d, 0.5 / (d as f32).sqrt());
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.mlp.up_proj.weight"), f, d, 0.5 / (d as f32).sqrt());
        add_proj(&mut r, &mut arrays, &mut gguf, format!("{p}.mlp.down_proj.weight"), d, f, 0.5 / (f as f32).sqrt());
        add_dense(&mut r, &mut arrays, format!("{p}.input_layernorm.weight"), &[d], 0.2, 1.0, Dtype::BF16);
        add_dense(&mut r, &mut arrays, format!("{p}.post_attention_layernorm.weight"), &[d], 0.2, 1.0, Dtype::BF16);
    }
    add_dense(&mut r, &mut arrays, "model.norm.weight".into(), &[d], 0.2, 1.0, Dtype::BF16);
    // Keep lm_head dense BF16 so head GEMMs are never mixed into GgufMatmul base counts.
    add_dense(&mut r, &mut arrays, "lm_head.weight".into(), &[v, d], 0.5 / (d as f32).sqrt(), 0.0, Dtype::BF16);
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, gguf), dev)
        .unwrap()
        .with_sac_family(SacDecoderFamily::Qwen3)
}

/// Reconcile `alloc::kernel_profile()`'s `"GgufMatmul"` bucket against `alloc::kernel_trace()`'s
/// detailed entries (`GgufMatmul GgufMatmul [B, S, out_dim] ...`), returning
/// `(total_base_fwd, qkv_fwd, gate_up_fwd, o_or_down_fwd, bwd_input_vjp)`.
/// Verifies every counted dispatch matches one of the 4 native fused projection shapes
/// (`256`, `64`, `320`, `64`) and that input VJPs (`GgufMatmulT`), `Copy`, and head/adapter
/// `Matmul` are excluded from the base-forward bucket.
fn count_reconciled_gguf_base_forwards(
    label: &str,
    profile: &[(String, usize, f64)],
    trace: &[(String, f64)],
) -> (usize, usize, usize, usize, usize) {
    let bucket_count = profile.iter().find(|(k, _, _)| k == "GgufMatmul").map_or(0, |(_, c, _)| *c);
    let mut trace_qkv = 0usize;
    let mut trace_gate_up = 0usize;
    let mut trace_o_or_down = 0usize;
    let mut trace_gguf_mm = 0usize;
    let mut trace_gguf_mm_t = 0usize;
    for (detail, _) in trace {
        if detail.starts_with("GgufMatmul GgufMatmul ") {
            trace_gguf_mm += 1;
            if detail.contains(", 256]") {
                trace_qkv += 1;
            } else if detail.contains(", 320]") {
                trace_gate_up += 1;
            } else if detail.contains(", 64]") {
                trace_o_or_down += 1;
            } else {
                panic!("{label}: unexpected GgufMatmul shape in trace: {detail}");
            }
        } else if detail.contains(" GgufMatmulT ") {
            trace_gguf_mm_t += 1;
        }
    }
    assert_eq!(
        bucket_count, trace_gguf_mm,
        "{label}: kernel_profile GgufMatmul ({bucket_count}) must exactly equal kernel_trace GgufMatmul ({trace_gguf_mm})"
    );
    assert_eq!(
        trace_qkv + trace_gate_up + trace_o_or_down,
        trace_gguf_mm,
        "{label}: traced projection groups must partition GgufMatmul bucket"
    );
    (bucket_count, trace_qkv, trace_gate_up, trace_o_or_down, trace_gguf_mm_t)
}

/// Count dense BF16 fused base-forward QKV (`[..., 256]`) and gate_up (`[..., 320]`) dispatches
/// (plain `Matmul` or matmul-head fused region `[Matmul ...]`) in `kernel_trace()`, and reconcile
/// EVERY `kernel_profile()` bucket count against `kernel_trace()`.
fn count_reconciled_bf16_fused_forwards(
    label: &str,
    profile: &[(String, usize, f64)],
    trace: &[(String, f64)],
) -> (usize, usize) {
    let mut fused_qkv = 0usize;
    let mut fused_gate_up = 0usize;
    for (detail, _) in trace {
        if detail.contains(" Matmul ") || detail.contains("[Matmul") {
            if detail.contains(", 256]") {
                fused_qkv += 1;
            } else if detail.contains(", 320]") {
                fused_gate_up += 1;
            }
        }
    }
    let total_prof: usize = profile.iter().map(|(_, c, _)| *c).sum();
    assert_eq!(total_prof, trace.len(), "{label}: total profile count must equal total trace entries");
    for (bucket, count, _) in profile {
        let prefix = format!("{bucket} ");
        let traced = trace.iter().filter(|(d, _)| d.starts_with(&prefix)).count();
        assert_eq!(
            traced, *count,
            "{label}: kernel_profile bucket {bucket:?} ({count}) must exactly match kernel_trace ({traced})"
        );
    }
    (fused_qkv, fused_gate_up)
}

#[test]
fn sac_uses_one_base_forward_gemm_per_traced_side_and_releases_tape() {
    let _g = alloc_guard();
    let per_pass_groups = L * 4; // 4 native fused projection groups per layer (qkv, o, gate_up, down)
    let lcfg = LoraConfig { r: 4, alpha: 8.0, dropout: 0.2, seed: 71, ..LoraConfig::all_linear() };
    let lora_batch = Batch::new(vec![(vec![1, 2, 3, 4, 5, 6, 7], vec![false, false, true, true, true, true, true])], 0).unwrap();
    let dpo_batch = PreferenceBatch::new(
        vec![PreferencePair {
            chosen_tokens: vec![1, 2, 3, 4, 5, 6, 7],
            rejected_tokens: vec![1, 2, 8, 9, 10, 11],
            prompt_len: 2,
        }],
        0,
    )
    .unwrap();

    // 1. LoRA GGUF Q8_0: SAC executes strictly 1x base forward GEMM per native projection group
    //    (qkv=L, o=L, gate_up=L, down=L => 8 total), matching Interval(0) (8). Under Interval(1),
    //    all replayed non-epilogue projections (qkv, o, gate_up) run 2x (qkv=2L, gate_up=2L,
    //    o=2L; down's linear epilogue output is DCE-pruned on replay => 14 total). Input VJPs
    //    (`GgufMatmulT`) remain strictly 1x (8) across all schedules.
    {
        let prof = KernelProfileGuard::enter();
        for (tag, sched, want_total, want_qkv, want_gu, want_od) in [
            ("lora_interval0", TrainingCheckpointSchedule::Interval(0), per_pass_groups, L, L, L * 2),
            ("lora_sac", TrainingCheckpointSchedule::Sac, per_pass_groups, L, L, L * 2),
            ("lora_interval1", TrainingCheckpointSchedule::Interval(1), per_pass_groups + L * 3, L * 2, L * 2, L * 3),
        ] {
            let mut m = build_profile_model(true, 1001);
            LoraAdapter::new(&m, lcfg.clone().with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
            m.apply_checkpoint_schedule(sched).unwrap();
            let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
            let _ = prof.drain(); // clear setup/init
            tr.step_batch(&mut m, &lora_batch).unwrap();
            let (p, t) = prof.drain();
            let (fwd, qkv, gu, od, bwd_t) = count_reconciled_gguf_base_forwards(tag, &p, &t);
            assert_eq!(fwd, want_total, "{tag}: base-forward GgufMatmul total mismatch");
            assert_eq!(qkv, want_qkv, "{tag}: QKV base-forward count mismatch");
            assert_eq!(gu, want_gu, "{tag}: gate_up base-forward count mismatch");
            assert_eq!(od, want_od, "{tag}: O+down base-forward count mismatch");
            assert_eq!(bwd_t, per_pass_groups, "{tag}: input-VJP GgufMatmulT count must remain 1x per pass");
        }
    }

    // 2. Dense BF16 LoRA (`Projections::Fused` for mutable in-memory dense weights):
    //    fused QKV (`[..., 256]`) and fused gate_up (`[..., 320]`) run strictly `L` (1x) under
    //    Interval(0) and SAC vs `2*L` (2x) under Interval(1).
    {
        let prof = KernelProfileGuard::enter();
        for (tag, sched, want_each) in [
            ("bf16_interval0", TrainingCheckpointSchedule::Interval(0), L),
            ("bf16_sac", TrainingCheckpointSchedule::Sac, L),
            ("bf16_interval1", TrainingCheckpointSchedule::Interval(1), L * 2),
        ] {
            let mut m = build_profile_model(false, 1009);
            LoraAdapter::new(&m, lcfg.clone()).unwrap().install_into(&mut m).unwrap();
            m.apply_checkpoint_schedule(sched).unwrap();
            let mut tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
            let _ = prof.drain();
            tr.step_batch(&mut m, &lora_batch).unwrap();
            let (p, t) = prof.drain();
            let (qkv, gu) = count_reconciled_bf16_fused_forwards(tag, &p, &t);
            assert_eq!(qkv, want_each, "{tag}: dense BF16 fused QKV forward count mismatch");
            assert_eq!(gu, want_each, "{tag}: dense BF16 fused gate_up forward count mismatch");
        }
    }

    // 3. DPO GGUF Q8_0: account separately for:
    //    (a) cached-ref sequential DPO (`step_batch_with_ref`): 2 untraced policy scoring passes
    //        (chosen + rejected in `pair_nll_sums` for sequential dpo objective) + 2 traced sides
    //        (1x each under SAC = 4 * per_pass_groups = 16L total vs 2 untraced + 2*(4L + 3L) =
    //        4 * per_pass_groups + 6L = 22L under Interval(1), since `down` is DCE-pruned on
    //        replay, saving 6L = 3L per traced side).
    //    (b) live attached reference pass (`policy_pair_nll_sums(..., AttachedInitAdapter)`):
    //        strictly 2 * per_pass_groups (1x chosen + 1x rejected, zero SAC replay).
    {
        let prof = KernelProfileGuard::enter();
        let mut m_ref = build_profile_model(true, 1013);
        LoraAdapter::new(&m_ref, lcfg.clone()).unwrap().install_into(&mut m_ref).unwrap();
        m_ref.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
        let _ = prof.drain();
        let (rw, rl) = policy_pair_nll_sums(&mut m_ref, &dpo_batch, RefPolicyMode::AttachedInitAdapter).unwrap();
        let (p_ref, t_ref) = prof.drain();
        let (ref_fwd, ref_qkv, ref_gu, ref_od, ref_bwd) = count_reconciled_gguf_base_forwards("dpo_attached_ref", &p_ref, &t_ref);
        assert_eq!(ref_fwd, per_pass_groups * 2, "attached ref scores chosen+rejected 1x each");
        assert_eq!((ref_qkv, ref_gu, ref_od), (L * 2, L * 2, L * 4));
        assert_eq!(ref_bwd, 0, "attached ref is untraced (0 GgufMatmulT)");

        let mut counts = Vec::new();
        for (tag, sched) in [
            ("dpo_sac_cached", TrainingCheckpointSchedule::Sac),
            ("dpo_interval1_cached", TrainingCheckpointSchedule::Interval(1)),
        ] {
            let mut m = build_profile_model(true, 1013);
            LoraAdapter::new(&m, lcfg.clone().with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
            m.apply_checkpoint_schedule(sched).unwrap();
            let mut tr = DpoTrainer::new(&m, DpoConfig::default(), 1e-3, 0.0)
                .unwrap()
                .with_ref_cache(rw.clone(), rl.clone())
                .unwrap();
            let _ = prof.drain();
            tr.step_batch_indexed(&mut m, &dpo_batch, &[0]).unwrap();
            let (p, t) = prof.drain();
            let (fwd, qkv, gu, _od, bwd_t) = count_reconciled_gguf_base_forwards(tag, &p, &t);
            assert_eq!(bwd_t, per_pass_groups * 2, "{tag}: 1x input-VJP per traced side (chosen + rejected)");
            counts.push((fwd, qkv, gu));
        }
        let ((dpo_sac_fwd, sac_qkv, sac_gu), (dpo_ck1_fwd, ck1_qkv, ck1_gu)) = (counts[0], counts[1]);
        // Sequential DPO runs 2 untraced policy scoring passes (chosen + rejected) + 2 traced sides:
        // SAC: 2*4L (untraced) + 2*4L (traced, 1x each) = 4*per_pass_groups (qkv=4L, gate_up=4L).
        // Interval(1): 2*4L (untraced) + 2*(4L + 3L) (traced, 2x qkv/o/gate_up) => qkv=6L, gate_up=6L!
        assert_eq!(dpo_sac_fwd, per_pass_groups * 4, "DPO SAC: 2 untraced scoring + 1x per traced side");
        assert_eq!((sac_qkv, sac_gu), (L * 4, L * 4), "DPO SAC: 2 untraced + 1x per traced side for QKV & gate_up");
        assert_eq!(dpo_ck1_fwd, per_pass_groups * 4 + L * 6, "DPO Interval(1): 2 untraced + 2x replayed qkv/o/gate_up");
        assert_eq!((ck1_qkv, ck1_gu), (L * 6, L * 6), "DPO Interval(1): 2 untraced + 2x per traced side for QKV & gate_up");
    }

    // 4. Post-step allocator release: `live_bytes == m_static` exactly after real SAC LoRA & DPO steps.
    {
        // LoRA SAC step: warm persistent weights/adapter/AdamW moments on step 0, record m_static,
        // execute step 1 under SAC, drop all step-local roots, clear pool cache, and assert exact equality.
        let mut m = build_profile_model(false, 1021);
        LoraAdapter::new(&m, lcfg.clone().with_all_norms(&m)).unwrap().install_into(&mut m).unwrap();
        m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
        let mut tr = LoraTrainer::new(&m, 1e-3, 0.01).unwrap();
        tr.step_batch(&mut m, &lora_batch).unwrap();
        alloc::clear_cache();
        let m_static = alloc::live_bytes();
        assert!(m_static > 0, "persistent GPU model+adapter+optimizer buffers must be live");

        tr.step_batch(&mut m, &lora_batch).unwrap();
        alloc::clear_cache();
        assert_eq!(
            alloc::live_bytes(),
            m_static,
            "LoRA SAC step leaked GPU buffers (live_bytes != m_static)"
        );

        // DPO SAC step: same m_static check (step_batch's set_params clears neg_b_cache at step end).
        let mut md = build_profile_model(false, 1031);
        LoraAdapter::new(&md, lcfg.clone()).unwrap().install_into(&mut md).unwrap();
        md.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac).unwrap();
        let mut trd = DpoTrainer::new(&md, DpoConfig::default(), 1e-3, 0.0).unwrap();
        trd.step_batch(&mut md, &dpo_batch).unwrap();
        alloc::clear_cache();
        let m_static_dpo = alloc::live_bytes();

        trd.step_batch(&mut md, &dpo_batch).unwrap();
        alloc::clear_cache();
        assert_eq!(
            alloc::live_bytes(),
            m_static_dpo,
            "DPO SAC step leaked GPU buffers (live_bytes != m_static)"
        );
    }
}
