#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 1b GPU == CPU 0-ULP, non-empty-capture checkpoint activation, chunked loss (`n > chunk`),
//! Gemma 4 YOCO legal `0 < L_start <= min_donor`, cold-extent `MoeOffloadStore` persistence, and
//! fail-closed seal tests.

use super::extent_s1b_e2e::{load_exact, write_synth_gemma4_gguf, write_synth_lfm2_gguf};
use crate::moe_synth::tmp_path::TmpPath;
use rustymetal::extent::loss::set_extent_loss_chunk_rows_for_test;
use rustymetal::extent::{
    EXIT_OK, ExtentInitOptions, ExtentSealOptions, ExtentStepOptions, OpenLayerParams,
    SealQuantPolicy, build_rmtc_records_from_logits, cache_teacher_doc,
    check_gemma4_yoco_boundary, checkpoint_replay_count_for_test, extent_lm_nll_loss_chunked,
    forward_prefix_until, forward_with_extent_overlay, init_extent_workspace, kl65_loss_chunked,
    lego_anchor_match_loss, lego_anchor_router_js_loss, lego_margin_loss, run_extent_step,
    seal_extent_workspace,
};
use rustymetal::gguf::GgmlType;
use rustymetal::grad::value_and_grad;
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentPoolKey, ComponentRole, ComponentSource, ComponentSpec,
    MoeOffloadStore, MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PrefillStagingMode,
    VirtualExpertSegment,
};
use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{MemoryBlob, RandomAccessBlob};
use rustymetal::{Array, BinaryOp, Device, Dtype};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

struct ChunkResetGuard;
impl Drop for ChunkResetGuard {
    fn drop(&mut self) {
        set_extent_loss_chunk_rows_for_test(0);
    }
}

struct CountingBlob {
    inner: MemoryBlob,
    read_bytes: Arc<AtomicU64>,
}
impl RandomAccessBlob for CountingBlob {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> rustymetal::Result<()> {
        self.read_bytes.fetch_add(buf.len() as u64, Ordering::Relaxed);
        self.inner.read_exact_at(offset, buf)
    }
    fn byte_len(&self) -> Option<u64> {
        self.inner.byte_len()
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn det_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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

fn make_open_params(layers: &[usize], is_gemma4: bool, zero_down: bool, dev: Device) -> BTreeMap<usize, OpenLayerParams> {
    let mut ov = BTreeMap::new();
    for &l in layers {
        let down_vals = if zero_down { vec![0.0_f32; 32 * 32] } else { det_vals(32 * 32, 40 + l as u64, 0.2) };
        ov.insert(
            l,
            OpenLayerParams {
                layer: l,
                delta_e: 1,
                router_w: Array::from_slice(&det_vals(32, 10 + l as u64, 0.3), &[1, 32], dev).unwrap(),
                router_b: Array::from_slice(&[if zero_down { -8.0 } else { 0.4 }], &[1], dev).unwrap(),
                down_exps_scale: is_gemma4.then(|| Array::from_slice(&[0.5_f32], &[1], dev).unwrap()),
                exp_probs_b: (!is_gemma4).then(|| Array::from_slice(&[0.0_f32], &[1], dev).unwrap()),
                gate: Array::from_slice(&det_vals(32 * 32, 20 + l as u64, 0.2), &[1, 32, 32], dev)
                    .unwrap()
                    .try_astype(Dtype::BF16)
                    .unwrap(),
                up: Array::from_slice(&det_vals(32 * 32, 30 + l as u64, 0.2), &[1, 32, 32], dev)
                    .unwrap()
                    .try_astype(Dtype::BF16)
                    .unwrap(),
                down: Array::from_slice(&down_vals, &[1, 32, 32], dev)
                    .unwrap()
                    .try_astype(Dtype::BF16)
                    .unwrap(),
            },
        );
    }
    ov
}

#[test]
fn extent_s1b_chunked_kl65_and_lm_nll_n_gt_chunk_0ulp_gpu_cpu() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _reset = ChunkResetGuard;
    let dir = TmpPath::dir("rmx-s1b-chunk", "loss");
    let path = dir.join("lfm2.gguf");
    write_synth_lfm2_gguf(&path, GgmlType::BF16, 2);
    let (m_cpu, _) = load_exact(&path, Device::Cpu);
    let (m_gpu, _) = load_exact(&path, Device::Gpu);

    let (n, d, vocab) = (11usize, 32usize, 264usize);
    let x_vals = det_vals(n * d, 555, 0.6);
    let t_logits = det_vals(n * vocab, 666, 2.0);
    let recs = build_rmtc_records_from_logits(
        &Array::from_slice(&t_logits, &[n, vocab], Device::Cpu).unwrap(),
        vocab as u32,
    )
    .unwrap();
    let targets: Vec<u32> = (0..n).map(|i| ((i * 19 + 5) % vocab) as u32).collect();

    let eval_pair = |m: &rustymetal::nn::LlamaModel, dev: Device, chunk: usize| {
        set_extent_loss_chunk_rows_for_test(chunk);
        let x = Array::from_slice(&x_vals, &[n, d], dev).unwrap();
        let (v_kl, g_kl) = value_and_grad(|p| kl65_loss_chunked(m, &p[0], &recs), std::slice::from_ref(&x)).unwrap();
        let (v_lm, g_lm) = value_and_grad(|p| extent_lm_nll_loss_chunked(m, &p[0], &targets), &[x]).unwrap();
        rustymetal::eval(&[&v_kl, &g_kl[0], &v_lm, &g_lm[0]]).unwrap();
        (
            bits(&v_kl.to_vec().unwrap()),
            bits(&g_kl[0].to_vec().unwrap()),
            bits(&v_lm.to_vec().unwrap()),
            bits(&g_lm[0].to_vec().unwrap()),
        )
    };
    let unchunk_cpu = eval_pair(&m_cpu, Device::Cpu, 128);
    let chunk_cpu = eval_pair(&m_cpu, Device::Cpu, 4);
    let chunk_gpu = eval_pair(&m_gpu, Device::Gpu, 4);
    assert_eq!(unchunk_cpu, chunk_cpu, "chunked (c=4) != unchunked (n=11) on CPU");
    assert_eq!(chunk_cpu, chunk_gpu, "chunked (c=4) GPU != CPU 0-ULP");
}

#[test]
fn extent_s1b_lfm2_and_gemma4_checkpoint_captures_step0_and_gpu_parity() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("rmx-s1b-gpu", "ckpt_cap");
    let lfm_path = dir.join("lfm2.gguf");
    let g4_path = dir.join("gemma4.gguf");
    write_synth_lfm2_gguf(&lfm_path, GgmlType::BF16, 2);
    write_synth_gemma4_gguf(&g4_path, GgmlType::BF16, 0);
    let tokens = [2u32, 5, 11, 17, 23, 31];

    // 1. LFM2 step-0 bit-exact `L_match == 0.0` under tracing (no BF16 tracing precision fork).
    let (m_lfm_gpu, _) = load_exact(&lfm_path, Device::Gpu);
    let empty_ov = BTreeMap::new();
    let (h_anchor, _, _) = forward_with_extent_overlay(&m_lfm_gpu, &tokens, None, &empty_ov, &[2, 3], false).unwrap();
    let anchor_norm = m_lfm_gpu.norm.forward(&h_anchor).unwrap();
    rustymetal::eval(&[&anchor_norm]).unwrap();
    let ov_zero = make_open_params(&[2, 3], false, true, Device::Gpu);
    let mut z_leaves = Vec::new();
    for op in ov_zero.values() {
        op.push_trainable_leaves(&mut z_leaves);
    }
    let (l_match_step0, _) = value_and_grad(
        |p| {
            let mut cur = BTreeMap::new();
            let mut i = 0;
            for (&l, op) in &ov_zero {
                cur.insert(
                    l,
                    OpenLayerParams {
                        layer: l, delta_e: 1,
                        router_w: p[i].clone(), router_b: p[i + 1].clone(),
                        down_exps_scale: None, exp_probs_b: op.exp_probs_b.clone(),
                        gate: p[i + 2].clone(), up: p[i + 3].clone(), down: p[i + 4].clone(),
                    },
                );
                i += 5;
            }
            let (hp, _, _) = forward_with_extent_overlay(&m_lfm_gpu, &tokens, None, &cur, &[2, 3], false)?;
            let hp_norm = m_lfm_gpu.norm.forward(&hp)?;
            lego_anchor_match_loss(&hp_norm, &anchor_norm)
        },
        &z_leaves,
    )
    .unwrap();
    rustymetal::eval(&[&l_match_step0]).unwrap();
    assert_eq!(
        l_match_step0.to_vec().unwrap()[0].to_bits(),
        0.0_f32.to_bits(),
        "step-0 LFM2 traced L_match must be bit-exact 0.0"
    );

    // 2. Non-empty `capture_layers` checkpointing (`ckpt=1` vs `ckpt=0`, `L_margin` + `L_router`,
    //    prefix-cache parity, and GPU == CPU 0-ULP) on BOTH LFM2 and Gemma 4.
    for (name, path, is_g4, targets, l_start) in [
        ("lfm2", &lfm_path, false, vec![2usize, 3], 2usize),
        ("gemma4", &g4_path, true, vec![1usize, 2], 1usize),
    ] {
        let eval_case = |dev: Device, ckpt: usize, use_pref: bool| {
            let (mut m, _) = load_exact(path, dev);
            m.checkpoint_every = ckpt;
            let (_ha, anchor_caps, _) =
                forward_with_extent_overlay(&m, &tokens, None, &BTreeMap::new(), &targets, false).unwrap();
            let h_pref = if use_pref {
                let hp = forward_prefix_until(&m, &tokens, l_start).unwrap();
                rustymetal::eval(&[&hp]).unwrap();
                Some(hp)
            } else {
                None
            };
            let ov = make_open_params(&targets, is_g4, false, dev);
            let mut leaves = Vec::new();
            for op in ov.values() {
                op.push_trainable_leaves(&mut leaves);
            }
            let replays_before = checkpoint_replay_count_for_test();
            let (v, gs) = value_and_grad(
                |p| {
                    let mut cur = BTreeMap::new();
                    let mut idx = 0;
                    for (&l, op) in &ov {
                        let rw = p[idx].clone();
                        let rb = p[idx + 1].clone();
                        idx += 2;
                        let sc = if is_g4 {
                            let s = p[idx].clone();
                            idx += 1;
                            Some(s)
                        } else {
                            None
                        };
                        let g = p[idx].clone();
                        let u = p[idx + 1].clone();
                        let d = p[idx + 2].clone();
                        idx += 3;
                        cur.insert(
                            l,
                            OpenLayerParams {
                                layer: l, delta_e: 1, router_w: rw, router_b: rb,
                                down_exps_scale: sc, exp_probs_b: op.exp_probs_b.clone(),
                                gate: g, up: u, down: d,
                            },
                        );
                    }
                    let h_st = h_pref.as_ref().map(|h| (h, l_start));
                    let (h, caps, _) = forward_with_extent_overlay(&m, &tokens, h_st, &cur, &targets, false)?;
                    let mut total = h.try_astype(Dtype::F32)?.try_reshape(&[h.size()])?.try_mean(0)?;
                    for (ci, cap) in caps.iter().enumerate() {
                        let lm = lego_margin_loss(&cap.raw_logits_f32, cap.e_core, cap.top_k, 0.5)?;
                        let lr = lego_anchor_router_js_loss(
                            &cap.idx, &cap.weights_f32, &anchor_caps[ci].idx, &anchor_caps[ci].weights_f32,
                            cap.raw_logits_f32.shape()[1],
                        )?;
                        total = total.try_binary(&lm, BinaryOp::Add)?.try_binary(&lr, BinaryOp::Add)?;
                    }
                    Ok(total)
                },
                &leaves,
            )
            .unwrap();
            let replays_after = checkpoint_replay_count_for_test();
            if ckpt > 0 {
                assert!(
                    replays_after > replays_before,
                    "{name} {dev:?}: checkpoint replay did NOT activate with non-empty capture_layers!"
                );
            }
            let mut refs: Vec<&Array> = vec![&v];
            refs.extend(gs.iter());
            rustymetal::eval(&refs).unwrap();
            (
                bits(&v.to_vec().unwrap()),
                gs.iter().map(|g| bits(&g.try_astype(Dtype::F32).unwrap().to_vec().unwrap())).collect::<Vec<_>>(),
            )
        };
        let cpu_ck0 = eval_case(Device::Cpu, 0, false);
        let cpu_ck1 = eval_case(Device::Cpu, 1, false);
        let cpu_pref = eval_case(Device::Cpu, 1, true);
        let gpu_ck1 = eval_case(Device::Gpu, 1, false);
        let gpu_pref = eval_case(Device::Gpu, 1, true);
        assert_eq!(cpu_ck0, cpu_ck1, "{name} ckpt=1 != ckpt=0 with non-empty captures");
        assert_eq!(cpu_ck0, cpu_pref, "{name} prefix-cache != uncached on CPU");
        assert_eq!(cpu_ck1, gpu_ck1, "{name} ckpt=1 GPU != CPU 0-ULP");
        assert_eq!(cpu_pref, gpu_pref, "{name} prefix-cache GPU != CPU 0-ULP");
    }
}

#[test]
fn extent_s1b_gemma4_yoco_legal_l_start_gpu_step_and_cold_store_elision() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("rmx-s1b-yoco", "gpu");

    // 1. Gemma 4 YOCO `shared_kv_layers = 1` (`is_swa = [T, F, T, F]`, `cache_layers = 3`,
    //    layer 3 donor = layer 1 -> `min_donor = 1`): `l_start = 1` is legal (`0 < l_start <= min_donor`).
    let yoco_path = dir.join("g4_yoco1.gguf");
    write_synth_gemma4_gguf(&yoco_path, GgmlType::BF16, 1);
    let tokens = [2u32, 7, 13, 19, 29];
    for dev in [Device::Cpu, Device::Gpu] {
        let (m, _) = load_exact(&yoco_path, dev);
        check_gemma4_yoco_boundary(&m, 1, false).unwrap();
        let ov = make_open_params(&[1, 2], true, false, dev);
        let (h_full, _, _) = forward_with_extent_overlay(&m, &tokens, None, &ov, &[], false).unwrap();
        let h_pref = forward_prefix_until(&m, &tokens, 1).unwrap();
        rustymetal::eval(&[&h_pref]).unwrap();
        let (h_split, _, _) = forward_with_extent_overlay(&m, &tokens, Some((&h_pref, 1)), &ov, &[], false).unwrap();
        rustymetal::eval(&[&h_full, &h_split]).unwrap();
        assert_eq!(
            h_full.try_astype(Dtype::F32).unwrap().to_bits().unwrap(),
            h_split.try_astype(Dtype::F32).unwrap().to_bits().unwrap(),
            "Gemma 4 YOCO legal l_start=1 {dev:?} prefix mismatch (kv_buf index shift!)"
        );
    }

    // 2. GPU `run_extent_step` with 2 cached docs (exercises `stream_epoch_pipelined` + `grad_checkpoint=1`
    //    replay activation on Metal GPU), plus fail-closed `seal` fingerprint & corrupt `--target-core`.
    let lfm_path = dir.join("lfm2_gpu.gguf");
    write_synth_lfm2_gguf(&lfm_path, GgmlType::BF16, 2);
    let (mut m_gpu, tok) = load_exact(&lfm_path, Device::Gpu);
    let ws = dir.join("gpu_ws.extent.open");
    init_extent_workspace(
        &mut m_gpu,
        &lfm_path,
        &tok,
        &ws,
        &ExtentInitOptions {
            extent_id: "gpu_ws".into(),
            layers: vec![2, 3],
            experts_per_layer: 1,
            seal_at_docs: 2,
            anchor_probes: Vec::new(),
            index_card: String::new(),
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            seed: 7,
        },
    )
    .unwrap();
    cache_teacher_doc(&m_gpu, &lfm_path, &tok, &ws, "gd1", "w10 w11 w12 w13", None, &[]).unwrap();
    cache_teacher_doc(&m_gpu, &lfm_path, &tok, &ws, "gd2", "w20 w21 w22 w23", None, &[]).unwrap();
    let before = checkpoint_replay_count_for_test();
    let step = run_extent_step(
        &mut m_gpu,
        &lfm_path,
        &tok,
        &ws,
        &ExtentStepOptions {
            epochs: 2,
            lr: 1e-4,
            grad_checkpoint: 1,
            skip_preflight: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(step.receipt.exit_code, EXIT_OK);
    assert!(
        checkpoint_replay_count_for_test() > before,
        "GPU run_extent_step with grad_checkpoint=1 must execute checkpoint replay"
    );

    // Fail-closed seal: mismatched Core fingerprint refused; corrupt `--target-core` refused (no BF16 fallback).
    let other_core = dir.join("other_core.gguf");
    write_synth_lfm2_gguf(&other_core, GgmlType::Q8_0, 2);
    let fp_err = seal_extent_workspace(
        &m_gpu,
        &other_core,
        &tok,
        &ws,
        &dir.join("bad_fp.extent.gguf"),
        &ExtentSealOptions { allow_unexamined: true, ..Default::default() },
    )
    .unwrap_err()
    .to_string();
    assert!(fp_err.contains("extent: REFUSED: core fingerprint mismatch"), "{fp_err}");

    let corrupt_tc = dir.join("corrupt_target.gguf");
    std::fs::write(&corrupt_tc, b"NOT_A_GGUF_FILE_AT_ALL").unwrap();
    let tc_err = seal_extent_workspace(
        &m_gpu,
        &lfm_path,
        &tok,
        &ws,
        &dir.join("bad_tc.extent.gguf"),
        &ExtentSealOptions {
            quant: SealQuantPolicy::Auto,
            allow_unexamined: true,
            target_core_path: Some(corrupt_tc),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(!tc_err.to_string().is_empty(), "corrupt --target-core must fail closed");

    // 3. `MoeOffloadStore`: persistent `set_exclude_extent_prefetch(true)` before lazy prefill creation
    //    keeps cold sealed FD at 0 pread bytes on 0 hits, and demand-loads cleanly on unexpected hit.
    let spec = ComponentSpec::from_format("down", OffloadWeightFormat::Dense(Dtype::F32), 4, 4).unwrap();
    let core_vals: Vec<f32> = (0..4 * 16).map(|i| (i as f32) * 0.01).collect();
    let ext_vals: Vec<f32> = (0..2 * 16).map(|i| 10.0 + (i as f32) * 0.01).collect();
    let core_blob = Arc::new(MemoryBlob::new(core_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), "core"));
    let sealed_reads = Arc::new(AtomicU64::new(0));
    let sealed_blob: Arc<dyn RandomAccessBlob> = Arc::new(CountingBlob {
        inner: MemoryBlob::new(ext_vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), "cold"),
        read_bytes: Arc::clone(&sealed_reads),
    });
    let mut src = ComponentSource {
        role: ComponentRole::Down,
        source_id: 0,
        tensor_data_offset: 0,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        nvfp4_scales: None,
        raw_dense_dtype: Some(Dtype::F32),
        blob: core_blob,
        extent_segments: Vec::new(),
    };
    src.append_extent_segment(VirtualExpertSegment {
        expert_start: 4,
        expert_count: 2,
        source_id: 1,
        tensor_data_offset: 0,
        expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0,
        spec,
        raw_dense_dtype: Some(Dtype::F32),
        blob: sealed_blob,
    })
    .unwrap();
    let layer_desc = PhysicalMoeLayerDesc {
        phys_layer: 0,
        topology: MoeTopologyKind::SplitGateUpDown,
        num_experts: 6,
        top_k: 1,
        visit_count_per_forward: 1,
        components: vec![src],
    };
    let pool_key = ComponentPoolKey { format: spec.format, rows: 4, cols: 4 };
    let mut pools = BTreeMap::new();
    pools.insert(
        pool_key,
        ComponentPoolAllocation {
            key: pool_key,
            pool_slots: 6,
            slot_bytes: spec.arena_qs_expert_bytes as u64,
            max_top_k: 1,
        },
    );
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(),
        offloaded_layers: vec![0],
        component_pools: pools,
        prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: 65536 },
        max_layer_arena_bytes: 65536,
        resident_bytes: 0,
        total_pool_bytes: (6 * spec.arena_qs_expert_bytes) as u64,
    };
    // Rung 2 starts with `st.prefill == None`; setting exclude before first prefill MUST persist!
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![layer_desc], &plan, Device::Cpu).unwrap();
    store.set_exclude_extent_prefetch(true);
    let idx_core = Array::from_indices(&[0u32; 32], &[32, 1], Device::Cpu).unwrap();
    let _ = store
        .eval_layer(0, &idx_core, &[], |views, _, _, _| {
            assert_eq!(views[0].num_experts(), 4, "0-hit cold elision must clamp view to E_core");
            Array::scalar(0.0, Device::Cpu)
        })
        .unwrap();
    assert_eq!(sealed_reads.load(Ordering::Relaxed), 0, "0-hit prefill must issue 0 pread bytes on sealed FD");

    // Unexpected hit on expert 4 triggers demand-load (binds full 6 experts & reads sealed FD).
    let mut hit_ids = vec![0u32; 32];
    hit_ids[0] = 4;
    let idx_hit = Array::from_indices(&hit_ids, &[32, 1], Device::Cpu).unwrap();
    let _ = store
        .eval_layer(0, &idx_hit, &[], |views, _, _, _| {
            assert_eq!(views[0].num_experts(), 6, "unexpected hit must demand-load all 6 experts");
            Array::scalar(0.0, Device::Cpu)
        })
        .unwrap();
    assert!(sealed_reads.load(Ordering::Relaxed) > 0, "unexpected hit must demand-load sealed FD");
}
