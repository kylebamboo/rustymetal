#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 1b math, autograd, format, and streaming tests (`approved-spec.md` §§1–4, §8.1;
//! `docs/FP_CONTRACT_EXTENT.md`).

use crate::moe_synth::tmp_path::TmpPath;
use rustymetal::extent::{
    CoreDriftThresholds, DEFAULT_HALF_BUF_BYTES, EXIT_ERROR, EXIT_USAGE_OR_FP, MARGIN_M,
    OpenLayerParams, RMTC_FLAG_EXACT, RMTC_HEADER_BYTES, RMTC_K_TOP, RMTC_REC_BYTES,
    RmStreamChunkInput, RmStreamReader, RmtcHeader, build_rmtc_records_from_logits,
    check_cold_sealed_hits, classify_error_exit_code, combine_total_loss_f32,
    compute_chunk_max_tok, compute_log_p_tail_t0, flatten_trainable_masters_and_leaves,
    kl65_exam_t0, kl65_per_row_f32, lego_anchor_match_loss, lego_anchor_router_js_loss,
    lego_margin_loss, lfm2_open_router_bias_z0, median_f32_t0, prefix_stream_key, read_rmtc_file,
    update_lfm2_exp_probs_b_host, write_rmstream_file, write_rmtc_file,
};
use rustymetal::grad::{value_and_grad, vjp};
use rustymetal::moe::{Experts, SplitExperts};
use rustymetal::moe_store::{
    ComponentRole, ComponentSource, ComponentSpec, DirectoryLifecycle, GpuFenceTicket,
    GpuStreamSync, MoeTopologyKind, PhysicalMoeLayerDesc, PrefillStagingMode, PrefillStagingRing,
    VirtualExpertSegment,
};
use rustymetal::offload::OffloadWeightFormat;
use rustymetal::ple_store::{MemoryBlob, RandomAccessBlob};
use rustymetal::{Array, Device, Dtype, MatmulImpl};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// Counting `RandomAccessBlob` to assert `0` pread bytes on a cold sealed extent FD.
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

struct NoopDir;
impl DirectoryLifecycle for NoopDir {
    fn clear_all(&mut self) {}
    fn seed_prefill_banks(&mut self, _: Option<(u16, usize)>, _: Option<(u16, usize)>, _: usize) {}
}

struct NoopSync;
impl GpuStreamSync for NoopSync {
    fn commit_async_with_ticket(&mut self) -> GpuFenceTicket {
        GpuFenceTicket(0)
    }
    fn wait_ticket(&mut self, _: GpuFenceTicket) -> rustymetal::Result<()> {
        Ok(())
    }
}

#[test]
fn extent_s1b_kl65_gpu_eq_cpu_0ulp_and_adversarial_outside_top64() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (rows, vocab) = (6usize, 96usize);
    let teacher_logits = det_vals(rows * vocab, 11, 2.5);
    let student_logits = det_vals(rows * vocab, 29, 2.5);

    let t_cpu = Array::from_slice(&teacher_logits, &[rows, vocab], Device::Cpu).unwrap();
    let t_gpu = Array::from_slice(&teacher_logits, &[rows, vocab], Device::Gpu).unwrap();
    let recs_cpu = build_rmtc_records_from_logits(&t_cpu, vocab as u32).unwrap();
    let recs_gpu = build_rmtc_records_from_logits(&t_gpu, vocab as u32).unwrap();
    assert_eq!(recs_cpu.len(), rows);
    for (rc, rg) in recs_cpu.iter().zip(&recs_gpu) {
        assert_eq!(rc.top_ids, rg.top_ids, "teacher top-64 ids GPU != CPU");
        assert_eq!(rc.top_logprobs_f16, rg.top_logprobs_f16, "teacher top-64 f16 GPU != CPU");
        assert_eq!(rc.logsumexp.to_bits(), rg.logsumexp.to_bits());
        assert_eq!(rc.log_p_tail.to_bits(), rg.log_p_tail.to_bits());
        // Must be strictly ascending token IDs
        assert!(rc.top_ids.windows(2).all(|w| w[0] < w[1]));
    }

    // 1. 0-ULP GPU == CPU parity on kl65_per_row_f32 value AND gradient.
    let s_cpu = Array::from_slice(&student_logits, &[rows, vocab], Device::Cpu).unwrap();
    let s_gpu = Array::from_slice(&student_logits, &[rows, vocab], Device::Gpu).unwrap();
    let (vc, gc) = value_and_grad(
        |p| kl65_per_row_f32(&p[0], &recs_cpu)?.try_mean_axes(&[0], false),
        &[s_cpu],
    )
    .unwrap();
    let (vg, gg) = value_and_grad(
        |p| kl65_per_row_f32(&p[0], &recs_gpu)?.try_mean_axes(&[0], false),
        &[s_gpu],
    )
    .unwrap();
    rustymetal::eval(&[&vc, &gc[0], &vg, &gg[0]]).unwrap();
    assert_eq!(bits(&vc.to_vec().unwrap()), bits(&vg.to_vec().unwrap()), "kl65 loss GPU != CPU");
    assert_eq!(
        bits(&gc[0].to_vec().unwrap()),
        bits(&gg[0].to_vec().unwrap()),
        "kl65 grad GPU != CPU"
    );

    // 2. Mandatory adversarial +10 outside-top-64 test (`approved-spec.md` §1):
    // Adding +10 to any student logit outside the teacher's top-64 MUST strictly raise KL
    // in BOTH F32 training (`kl65_per_row_f32`) AND host T0 `f64` exam (`kl65_exam_t0`).
    let row0_top: std::collections::BTreeSet<u32> = recs_cpu[0].top_ids.iter().copied().collect();
    let outside_id = (0..vocab as u32).find(|id| !row0_top.contains(id)).unwrap() as usize;
    let mut adv_logits = student_logits.clone();
    adv_logits[outside_id] += 10.0;

    let base_f32 = kl65_per_row_f32(
        &Array::from_slice(&student_logits, &[rows, vocab], Device::Cpu).unwrap(),
        &recs_cpu,
    )
    .unwrap()
    .to_vec()
    .unwrap();
    let adv_f32 = kl65_per_row_f32(
        &Array::from_slice(&adv_logits, &[rows, vocab], Device::Cpu).unwrap(),
        &recs_cpu,
    )
    .unwrap()
    .to_vec()
    .unwrap();
    assert!(
        adv_f32[0] > base_f32[0],
        "F32 kl65 failed outside-top-64 adversarial test: base={} adv={}",
        base_f32[0],
        adv_f32[0]
    );
    let base_t0 = kl65_exam_t0(&student_logits[..vocab], &recs_cpu[0]).unwrap();
    let adv_t0 = kl65_exam_t0(&adv_logits[..vocab], &recs_cpu[0]).unwrap();
    assert!(
        adv_t0 > base_t0,
        "T0 f64 kl65_exam_t0 failed outside-top-64 adversarial test: base={base_t0} adv={adv_t0}"
    );

    // 3. `gap <= 0` drops the tail term & gradient without NaN/Inf.
    let mut peak_student = vec![-100.0_f32; vocab];
    for &id in &recs_cpu[0].top_ids {
        peak_student[id as usize] = 0.0;
    }
    let sp = Array::from_slice(&peak_student, &[1, vocab], Device::Cpu).unwrap();
    let (vp, gp) = value_and_grad(
        |p| kl65_per_row_f32(&p[0], &recs_cpu[..1])?.try_mean_axes(&[0], false),
        &[sp],
    )
    .unwrap();
    rustymetal::eval(&[&vp, &gp[0]]).unwrap();
    assert!(vp.to_vec().unwrap()[0].is_finite());
    assert!(gp[0].to_vec().unwrap().iter().all(|x| x.is_finite()));
}

#[test]
fn extent_s1b_lego_margin_tie_break_relu0_anchor_and_combine_0ulp() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Row 0: tie in open logits (ids 4 & 5 both = 0.2), z_(2) = 1.0 -> margin active, grad ONLY on lowest open ID (4).
    // Row 1: exact relu(0) boundary: max_ext = 1.7, top-2 across all=[1.7, 1.2] -> z_(2)=1.2, m=0.5 -> 0.5-(1.7-1.2)==0.0 -> grad==0.0.
    // Row 2: margin satisfied: max_ext = 2.0, top-2=[2.0, 1.2] -> z_(2)=1.2 -> 0.5-(2.0-1.2)=-0.3 -> loss==0, grad==0.
    let logits = vec![
        1.2_f32, 1.0, 0.4, -0.5, 0.2, 0.2, // row 0 (e_core=4, delta_e=2, top_k=2 -> z_(2)=1.0)
        1.2, 1.0, 0.4, -0.5, 1.7, 0.1,     // row 1 (exact relu(0): 0.5 - (1.7 - 1.2) = 0.0)
        1.2, 1.0, 0.4, -0.5, 0.1, 2.0,     // row 2 (inactive)
    ];
    let zc = Array::from_slice(&logits, &[3, 6], Device::Cpu).unwrap();
    let zg = Array::from_slice(&logits, &[3, 6], Device::Gpu).unwrap();
    let (mc, gc) = value_and_grad(|p| lego_margin_loss(&p[0], 4, 2, MARGIN_M), &[zc]).unwrap();
    let (mg, gg) = value_and_grad(|p| lego_margin_loss(&p[0], 4, 2, MARGIN_M), &[zg]).unwrap();
    rustymetal::eval(&[&mc, &gc[0], &mg, &gg[0]]).unwrap();
    let mc_v = mc.to_vec().unwrap();
    let mg_v = mg.to_vec().unwrap();
    let gc_v = gc[0].to_vec().unwrap();
    let gg_v = gg[0].to_vec().unwrap();
    assert_eq!(bits(&mc_v), bits(&mg_v), "lego_margin_loss value GPU != CPU");
    assert_eq!(bits(&gc_v), bits(&gg_v), "lego_margin_loss grad GPU != CPU");

    // Row 0: loss = (0.5 - (0.2 - 1.0)) / 3 = 1.3 / 3; grad on col 4 = -1/3, all other cols = 0.
    assert!((mc_v[0] - (1.3_f32 / 3.0)).abs() < 1e-6);
    assert_eq!(&gc_v[0..4], &[0.0, 0.0, 0.0, 0.0], "core logits must be stop_grad");
    assert!((gc_v[4] + (1.0_f32 / 3.0)).abs() < 1e-6, "lowest open ID (4) must win tie");
    assert_eq!(gc_v[5], 0.0, "higher open ID (5) must get zero grad on tie");
    // Row 1 (relu(0)) & Row 2 (inactive): exact zero grad everywhere.
    assert!(gc_v[6..18].iter().all(|&x| x == 0.0), "relu(0) and inactive rows must have exact 0 grad: {:?}", &gc_v[6..18]);

    // Anchor match + router JS (incl. p==0 / q==0 slots) value AND backward: GPU == CPU 0-ULP.
    let hs = det_vals(4 * 8, 101, 1.0);
    let ha = det_vals(4 * 8, 202, 1.0);
    let idx_s = [0u32, 4, 1, 2, 0, 5, 2, 3];
    let w_s = [0.6_f32, 0.4, 0.7, 0.3, 0.5, 0.5, 0.8, 0.2];
    let idx_a = [0u32, 1, 1, 2, 0, 3, 2, 3];
    let w_a = [0.55_f32, 0.45, 0.7, 0.3, 0.6, 0.4, 0.8, 0.2];

    let run_anchor = |dev: Device| {
        let a_hs = Array::from_slice(&hs, &[4, 8], dev).unwrap();
        let a_ha = Array::from_slice(&ha, &[4, 8], dev).unwrap();
        let a_idx_s = Array::from_indices(&idx_s, &[4, 2], dev).unwrap();
        let a_ws = Array::from_slice(&w_s, &[4, 2], dev).unwrap();
        let a_idx_a = Array::from_indices(&idx_a, &[4, 2], dev).unwrap();
        let a_wa = Array::from_slice(&w_a, &[4, 2], dev).unwrap();
        let (l_m, gm) = value_and_grad(|p| lego_anchor_match_loss(&p[0], &a_ha), &[a_hs]).unwrap();
        let (l_r, gr) = value_and_grad(
            |p| lego_anchor_router_js_loss(&a_idx_s, &p[0], &a_idx_a, &a_wa, 6),
            &[a_ws],
        )
        .unwrap();
        let z = Array::scalar(0.25, dev).unwrap();
        let tot = combine_total_loss_f32(&z, &z, &z, &l_m, &l_r, 0.0625, 0.125, 0.125).unwrap();
        rustymetal::eval(&[&l_m, &gm[0], &l_r, &gr[0], &tot]).unwrap();
        (
            l_m.to_vec().unwrap()[0],
            bits(&gm[0].to_vec().unwrap()),
            l_r.to_vec().unwrap()[0],
            bits(&gr[0].to_vec().unwrap()),
            tot.to_vec().unwrap()[0],
        )
    };
    let (mc0, gmc, rc0, grc, tc0) = run_anchor(Device::Cpu);
    let (mg0, gmg, rg0, grg, tg0) = run_anchor(Device::Gpu);
    assert_eq!(mc0.to_bits(), mg0.to_bits(), "anchor match GPU != CPU");
    assert_eq!(gmc, gmg, "anchor match grad GPU != CPU");
    assert_eq!(rc0.to_bits(), rg0.to_bits(), "anchor router JS GPU != CPU");
    assert_eq!(grc, grg, "anchor router JS grad GPU != CPU");
    assert_eq!(tc0.to_bits(), tg0.to_bits(), "combine_total_loss GPU != CPU");
    assert!(mc0 > 0.0 && rc0 > 0.0);
}

#[test]
fn extent_s1b_split_experts_custom_vjp_oob_nan_safe_0ulp_and_fd() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (t, top_k, d, n_out, e_core, delta_e) = (3usize, 2usize, 8usize, 6usize, 3usize, 2usize);
    let x_vals = det_vals(t * top_k * d, 303, 0.5);
    let w_a_vals = det_vals(e_core * n_out * d, 404, 0.4);
    let w_b_vals = det_vals(delta_e * n_out * d, 505, 0.4);
    let g_vals = det_vals(t * top_k * n_out, 606, 0.5);
    // Mix of Core (< 3) and Open (>= 3) expert indices across slots.
    let idx_vals = [0u32, 3, 4, 1, 2, 3];

    let run = |dev: Device| {
        let x = Array::from_slice(&x_vals, &[t, top_k, d], dev).unwrap();
        let w_a = Array::from_slice(&w_a_vals, &[e_core, n_out, d], dev).unwrap();
        let w_b = Array::from_slice(&w_b_vals, &[delta_e, n_out, d], dev).unwrap();
        let idx = Array::from_indices(&idx_vals, &[t, top_k], dev).unwrap();
        let g = Array::from_slice(&g_vals, &[t, top_k, n_out], dev).unwrap();
        let (ys, gs) = vjp(
            |p| {
                let sp = SplitExperts::new(
                    Experts::Dense { w: w_a.clone() },
                    Experts::Dense { w: p[1].clone() },
                    dev,
                )?;
                Ok(vec![sp.forward_with(&p[0], &idx, MatmulImpl::Exact)?])
            },
            &[x, w_b],
            &[g],
        )
        .unwrap();
        rustymetal::eval(&[&ys[0], &gs[0], &gs[1]]).unwrap();
        (ys[0].to_vec().unwrap(), gs[0].to_vec().unwrap(), gs[1].to_vec().unwrap())
    };
    let (yc, dxc, dwbc) = run(Device::Cpu);
    let (yg, dxg, dwbg) = run(Device::Gpu);
    assert_eq!(bits(&yc), bits(&yg), "SplitExperts forward GPU != CPU");
    assert_eq!(bits(&dxc), bits(&dxg), "SplitExperts dx GPU != CPU");
    assert_eq!(bits(&dwbc), bits(&dwbg), "SplitExperts dW_B GPU != CPU");
    assert!(yc.iter().all(|v| v.is_finite()), "forward poisoned by OOB NaN");
    assert!(dxc.iter().all(|v| v.is_finite()), "dx poisoned by OOB NaN");
    assert!(dwbc.iter().all(|v| v.is_finite()), "dW_B poisoned by OOB NaN");

    // Finite-difference check on `dx` and `dW_B` (central diff, eps = 1e-3).
    let eval_dot = |xv: &[f32], wbv: &[f32]| -> f32 {
        let sp = SplitExperts::new(
            Experts::Dense { w: Array::from_slice(&w_a_vals, &[e_core, n_out, d], Device::Cpu).unwrap() },
            Experts::Dense { w: Array::from_slice(wbv, &[delta_e, n_out, d], Device::Cpu).unwrap() },
            Device::Cpu,
        )
        .unwrap();
        let y = sp
            .forward_with(
                &Array::from_slice(xv, &[t, top_k, d], Device::Cpu).unwrap(),
                &Array::from_indices(&idx_vals, &[t, top_k], Device::Cpu).unwrap(),
                MatmulImpl::Exact,
            )
            .unwrap()
            .to_vec()
            .unwrap();
        y.iter().zip(&g_vals).map(|(a, b)| a * b).sum()
    };
    let eps = 1e-3_f32;
    for i in [0, 7, 13, 25] {
        let (mut xp, mut xm) = (x_vals.clone(), x_vals.clone());
        xp[i] += eps;
        xm[i] -= eps;
        let fd = (eval_dot(&xp, &w_b_vals) - eval_dot(&xm, &w_b_vals)) / (2.0 * eps);
        assert!((fd - dxc[i]).abs() < 2e-3, "dx[{i}] analytic={} fd={fd}", dxc[i]);
    }
    for i in [0, 5, 48, 60] {
        let (mut wp, mut wm) = (w_b_vals.clone(), w_b_vals.clone());
        wp[i] += eps;
        wm[i] -= eps;
        let fd = (eval_dot(&x_vals, &wp) - eval_dot(&x_vals, &wm)) / (2.0 * eps);
        assert!((fd - dwbc[i]).abs() < 2e-3, "dW_B[{i}] analytic={} fd={fd}", dwbc[i]);
    }
    // BF16 SplitExperts `dW_B` + F32-residual mixed-output `gather_matmul_f32` VJP: GPU == CPU 0-ULP.
    let run_bf16 = |dev: Device, f32_res: bool| {
        let mut x = Array::from_slice(&x_vals, &[t, top_k, d], dev).unwrap();
        if !f32_res {
            x = x.try_astype(Dtype::BF16).unwrap();
        }
        let w_a = Array::from_slice(&w_a_vals, &[e_core, n_out, d], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let w_b = Array::from_slice(&w_b_vals, &[delta_e, n_out, d], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let idx = Array::from_indices(&idx_vals, &[t, top_k], dev).unwrap();
        let mut g = Array::from_slice(&g_vals, &[t, top_k, n_out], dev).unwrap();
        if !f32_res {
            g = g.try_astype(Dtype::BF16).unwrap();
        }
        let (ys, gs) = vjp(
            |p| {
                let sp = SplitExperts::new(
                    Experts::Dense { w: w_a.clone() },
                    Experts::Dense { w: p[1].clone() },
                    dev,
                )?;
                Ok(vec![sp.forward_with(&p[0], &idx, MatmulImpl::Exact)?])
            },
            &[x, w_b],
            &[g],
        )
        .unwrap();
        rustymetal::eval(&[&ys[0], &gs[0], &gs[1]]).unwrap();
        (
            ys[0].try_astype(Dtype::F32).unwrap().to_bits().unwrap(),
            gs[0].try_astype(Dtype::F32).unwrap().to_bits().unwrap(),
            gs[1].try_astype(Dtype::F32).unwrap().to_bits().unwrap(),
        )
    };
    for f32_res in [false, true] {
        let (yc_b, dxc_b, dwbc_b) = run_bf16(Device::Cpu, f32_res);
        let (yg_b, dxg_b, dwbg_b) = run_bf16(Device::Gpu, f32_res);
        assert_eq!(yc_b, yg_b, "BF16 SplitExperts forward f32_res={f32_res} GPU != CPU");
        assert_eq!(dxc_b, dxg_b, "BF16 SplitExperts dx f32_res={f32_res} GPU != CPU");
        assert_eq!(dwbc_b, dwbg_b, "BF16 SplitExperts dW_B f32_res={f32_res} GPU != CPU");
    }
}

#[test]
fn extent_s1b_rmtc_roundtrip_t0_tail_and_corruption_refusals() {
    let dir = TmpPath::dir("rmx-s1b-rmtc", "rt");
    let logits = Array::from_slice(&det_vals(4 * 96, 707, 2.0), &[4, 96], Device::Cpu).unwrap();
    let recs = build_rmtc_records_from_logits(&logits, 96).unwrap();
    let core_fp = [0x11u8; 32];
    let doc_sha = [0x22u8; 32];
    let tok_sha = [0x33u8; 32];
    let tokens = vec![1u32, 2, 3, 4, 5];
    let sup_pos = vec![0u32, 1, 2, 3];

    let hdr = RmtcHeader {
        vocab_size: 96,
        flags: RMTC_FLAG_EXACT,
        seq_len: tokens.len() as u64,
        sup_len: sup_pos.len() as u64,
        core_fp,
        doc_sha256: doc_sha,
        tok_sha256: tok_sha,
    };
    let (nbytes, _sha) = write_rmtc_file(&dir, "doc.rmtc", &hdr, &tokens, &sup_pos, &recs).unwrap();
    let path = dir.join("doc.rmtc");
    assert_eq!(nbytes, std::fs::metadata(&path).unwrap().len());
    // Exact layout check: 160B hdr + 8B-padded tokens + 8B-padded sup_pos + 4*392B + 32B sha.
    let expected_len = RMTC_HEADER_BYTES as u64 + 24 + 16 + (4 * RMTC_REC_BYTES) as u64 + 32;
    assert_eq!(nbytes, expected_len);

    let parsed = read_rmtc_file(&path, Some(&core_fp), Some(&doc_sha), Some(&tok_sha)).unwrap();
    assert_eq!(parsed.tokens, tokens);
    assert_eq!(parsed.sup_pos, sup_pos);
    assert_eq!(parsed.records, recs);

    // T0 tail edge case: sum64 >= 1.0 -> log_p_tail == -inf (zero epsilon).
    let ids: [u32; RMTC_K_TOP] = std::array::from_fn(|i| i as u32);
    let zero_lp: [u16; RMTC_K_TOP] = [0u16; RMTC_K_TOP]; // f16 0.0 -> exp(0)=1.0 each -> sum=64 >= 1.0
    assert_eq!(compute_log_p_tail_t0(&ids, &zero_lp, 96).unwrap(), f32::NEG_INFINITY);

    // Duplicate / OOB teacher token ID refusal (exit 2 string).
    let mut dup_ids = ids;
    dup_ids[1] = dup_ids[0];
    let err_dup = compute_log_p_tail_t0(&dup_ids, &zero_lp, 96).unwrap_err().to_string();
    assert!(err_dup.contains("extent cache-teacher: duplicate or out-of-range teacher token id"), "{err_dup}");

    // Non-finite / positive log-prob refusal (exit 2 string).
    let mut bad_lp = zero_lp;
    bad_lp[0] = reference::dtype::Dtype::F16.store(0.5) as u16;
    let err_nf = compute_log_p_tail_t0(&ids, &bad_lp, 96).unwrap_err().to_string();
    assert!(err_nf.contains("extent cache-teacher: non-finite top-64 mass"), "{err_nf}");

    // Corrupt magic, SHA-256 tamper, truncation, valid-SHA tampered log_p_tail, and bad sup_pos/seq_len.
    let raw = std::fs::read(&path).unwrap();
    let rehash = |mut b: Vec<u8>| -> Vec<u8> {
        let n = b.len();
        let sha = rustymetal::sha256::sha256(&b[..n - 32]);
        b[n - 32..].copy_from_slice(&sha);
        b
    };
    let tail_tamper = {
        let mut b = raw.clone();
        // Record 0 starts at 160 + 24 (tokens) + 16 (sup_pos) = 200; log_p_tail is at +388..392.
        let bad_tail = (-9.0_f32).to_le_bytes();
        b[200 + 388..200 + 392].copy_from_slice(&bad_tail);
        rehash(b)
    };
    let sup_last_tamper = {
        let mut b = raw.clone();
        // sup_pos[3] at 160 + 24 + 12 = 196; set to seq_len - 1 = 4 (illegal for next-token target).
        b[196..200].copy_from_slice(&4u32.to_le_bytes());
        rehash(b)
    };
    for (name, mutated, needle) in [
        ("bad_magic.rmtc", { let mut b = raw.clone(); b[0] = b'X'; b }, "extent: REFUSED: corrupt teacher cache"),
        ("bad_sha.rmtc", { let mut b = raw.clone(); let last = b.len() - 1; b[last] ^= 0xff; b }, "extent: REFUSED: corrupt teacher cache"),
        ("trunc.rmtc", raw[..raw.len() - 10].to_vec(), "extent: REFUSED: corrupt teacher cache"),
        ("tamper_tail_valid_sha.rmtc", tail_tamper, "log_p_tail bit mismatch"),
        ("sup_eq_seq_minus_1.rmtc", sup_last_tamper, "extent: REFUSED: corrupt teacher cache"),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, mutated).unwrap();
        let e = read_rmtc_file(&p, Some(&core_fp), Some(&doc_sha), Some(&tok_sha)).unwrap_err().to_string();
        assert!(e.contains(needle), "{name}: expected {needle:?} in {e}");
    }
}

#[test]
fn extent_s1b_rmstream_double_buffer_clamp_and_cold_elision() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. 128-aligned half-buffer clamp (`approved-spec.md` §8.1).
    assert_eq!(compute_chunk_max_tok(DEFAULT_HALF_BUF_BYTES, 16 * 1024).unwrap(), 3968);
    assert_eq!(compute_chunk_max_tok(DEFAULT_HALF_BUF_BYTES, 8 * 1024).unwrap(), 4096);
    let ov_err = compute_chunk_max_tok(4096, 4096).unwrap_err().to_string();
    assert!(
        ov_err.contains("extent: REFUSED: prefix stream token stride")
            && ov_err.contains("exceeds half-buffer budget"),
        "{ov_err}"
    );

    // 2. Write & double-buffer stream_epoch (`eval_submit` + `pread` + `Arc::get_mut`) over 3 chunks.
    let dir = TmpPath::dir("rmx-s1b-rmts", "stream");
    let core_fp = [0x44u8; 32];
    let skey = prefix_stream_key(&core_fp, 2, &["aa".into()], 4, Dtype::F32);
    let d = 16usize;
    let logits = Array::from_slice(&det_vals(3 * 96, 808, 1.5), &[3, 96], Device::Cpu).unwrap();
    let recs = build_rmtc_records_from_logits(&logits, 96).unwrap();
    let mut chunks = Vec::new();
    for ci in 0..3usize {
        let h_vals = det_vals(3 * d, 900 + ci as u64, 0.5);
        let h_bytes: Vec<u8> = h_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        chunks.push(RmStreamChunkInput {
            h_bytes,
            tokens: vec![1, 2, 3],
            sup_pos: vec![0, 1, 2],
            records: recs.clone(),
        });
    }
    write_rmstream_file(
        &dir, "s.rmts", 2, 1, d as u32, Dtype::F32, 96, core_fp, skey, &chunks, 1 << 20,
    )
    .unwrap();
    let spath = dir.join("s.rmts");
    for dev in [Device::Cpu, Device::Gpu] {
        let mut reader = RmStreamReader::open(&spath, Some(&core_fp), Some(&skey), 1 << 20, dev).unwrap();
        let mut seen_chunks = 0usize;
        reader
            .stream_epoch(|view| {
                assert_eq!(view.h.shape(), &[1, 3, d]);
                let y = view.h.try_binary(&Array::scalar(1.0, dev)?, rustymetal::BinaryOp::Add)?;
                seen_chunks += 1;
                Ok(Some(vec![y]))
            })
            .unwrap();
        assert_eq!(seen_chunks, 3, "stream_epoch {dev:?}");
    }

    // Tampered RMSTREAM refused with verbatim §8.4 string.
    let mut bad = std::fs::read(&spath).unwrap();
    let n = bad.len();
    bad[n - 1] ^= 1;
    let bad_p = dir.join("bad.rmts");
    std::fs::write(&bad_p, bad).unwrap();
    let se = RmStreamReader::open(&bad_p, Some(&core_fp), Some(&skey), 1 << 20, Device::Cpu)
        .err()
        .unwrap()
        .to_string();
    assert!(se.contains("extent: REFUSED: corrupt prefix stream"), "{se}");

    // 3. Cold-extent elision: 0 hits -> 0 warnings; unexpected hit -> verbatim §8.4 warning.
    let no_warn = check_cold_sealed_hits(2, &[0, 1, 6, 7], &[("ext_cold", 4, 2)]);
    assert!(no_warn.is_empty());
    let warns = check_cold_sealed_hits(2, &[0, 4, 5, 6], &[("ext_cold", 4, 2)]);
    assert_eq!(warns.len(), 1);
    assert_eq!(
        warns[0].2,
        "extent: warning: cold sealed extent 'ext_cold' received 2 routed tokens at layer 2; demand-loading segment"
    );

    // 4. PrefillStagingRing with `exclude_extents = true` performs 0 pread bytes on the cold sealed FD.
    let core_blob = Arc::new(MemoryBlob::new(vec![0u8; 4096], "core"));
    let sealed_reads = Arc::new(AtomicU64::new(0));
    let sealed_blob: Arc<dyn RandomAccessBlob> = Arc::new(CountingBlob {
        inner: MemoryBlob::new(vec![0u8; 4096], "cold_ext"),
        read_bytes: Arc::clone(&sealed_reads),
    });
    let spec = ComponentSpec::from_format("down", OffloadWeightFormat::Dense(Dtype::F32), 8, 8).unwrap();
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
    let mut layers = BTreeMap::new();
    layers.insert(
        0u16,
        PhysicalMoeLayerDesc {
            phys_layer: 0,
            topology: MoeTopologyKind::SplitGateUpDown,
            num_experts: 6,
            top_k: 2,
            visit_count_per_forward: 1,
            components: vec![src],
        },
    );
    let mut ring = PrefillStagingRing::new(
        PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: 65536 },
        Device::Cpu,
    )
    .unwrap();
    ring.set_exclude_extent_prefetch(true);
    let mut dir_lc = NoopDir;
    let mut sync = NoopSync;
    ring.enter_prefill(&mut dir_lc, &mut sync, Some(0), &layers).unwrap();
    let _binding = ring.prepare_step_bank(0, 0, &layers, &mut dir_lc, &mut sync).unwrap();
    drop(ring);
    assert_eq!(sealed_reads.load(Ordering::Relaxed), 0, "cold sealed extent FD must have 0 pread bytes");
}

#[test]
fn extent_s1b_router_init_lfm2_epb_and_reference_t0_guards() {
    // Odd and even median_f32_t0 (non-1.0 even median uses exact single f64 average -> f32).
    assert_eq!(median_f32_t0(&[3.0, 1.0, 2.0], "err").unwrap(), 2.0);
    assert_eq!(median_f32_t0(&[4.0, 1.0, 2.0, 3.0], "err").unwrap(), 2.5);
    let nf = median_f32_t0(&[1.0, f32::NAN], "extent init: down_exps_scale median input is non-finite")
        .unwrap_err()
        .to_string();
    assert!(nf.contains("extent init: down_exps_scale median input is non-finite"), "{nf}");

    // LFM2 open router bias z0: target <= 0 -> -8.0, otherwise exact f64 logit.
    assert_eq!(lfm2_open_router_bias_z0(0.05).unwrap(), -8.0);
    let z_mid = lfm2_open_router_bias_z0(0.5625).unwrap(); // target = 0.5 -> logit(0.5) = 0.0
    assert_eq!(z_mid, 0.0);

    // LFM2 exp_probs_b off-tape update: ΔE == 1 pinned +0.0, ΔE > 1 ascending-ID update, non-finite refused.
    assert_eq!(update_lfm2_exp_probs_b_host(&[0.0], &[0, 4, 1, 4], 4, 2, 2).unwrap(), vec![0.0]);
    let upd = update_lfm2_exp_probs_b_host(&[0.0, 0.0], &[4, 4, 4, 4], 4, 2, 2).unwrap();
    // E_concat = 6, expected = 2/6 = 0.333, e=0 got count=4/2=2 > 0.333 -> -0.001; e=1 got 0 < 0.333 -> +0.001
    assert_eq!(upd[0], -0.001_f32);
    assert_eq!(upd[1], 0.001_f32);
    let bad_epb = update_lfm2_exp_probs_b_host(&[f32::NAN, 0.0], &[0, 1], 4, 2, 1)
        .unwrap_err()
        .to_string();
    assert!(bad_epb.contains("extent step: exp_probs_b update produced a non-finite bias"), "{bad_epb}");

    // Shared host T0 `reference::kl::{ppl_from_mean_nll_t0, moe_router_drift_t0}`.
    assert!((reference::kl::ppl_from_mean_nll_t0(0.0).unwrap() - 1.0).abs() < 1e-12);
    let (_n, jaccard, tv, js) = reference::kl::moe_router_drift_t0(
        &[vec![(0, 0.6), (1, 0.4)]],
        &[vec![(0, 0.5), (2, 0.5)]],
    )
    .unwrap();
    assert!((tv - 0.5).abs() < 1e-12);
    assert!((jaccard - (1.0 / 3.0)).abs() < 1e-12);
    assert!(js > 0.0 && js.is_finite());
}

#[test]
fn extent_s1b_large_vocab_kl65_vjp_topk_v8192_exit_codes_and_wd_mult() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. V = 8192 (> MAX_EXPERTS = 4096) `build_rmtc_records_from_logits` GPU == CPU 0-ULP.
    let (n8, v8) = (2usize, 8192usize);
    let l8 = det_vals(n8 * v8, 1234, 3.0);
    let r8_cpu = build_rmtc_records_from_logits(
        &Array::from_slice(&l8, &[n8, v8], Device::Cpu).unwrap(),
        v8 as u32,
    )
    .unwrap();
    let r8_gpu = build_rmtc_records_from_logits(
        &Array::from_slice(&l8, &[n8, v8], Device::Gpu).unwrap(),
        v8 as u32,
    )
    .unwrap();
    assert_eq!(r8_cpu, r8_gpu, "V=8192 RMTCACHE records GPU != CPU 0-ULP");
    assert!(r8_cpu[0].top_ids.iter().any(|&id| id >= 4096));

    // 2. Real LFM2 vocab V = 65_536, c = 128 `kl65_per_row_f32` VJP (formerly blew 512 MiB GatherLast cap).
    let (c, v) = (128usize, 65_536usize);
    let rec0 = rustymetal::extent::RmtcRecord {
        top_ids: std::array::from_fn(|j| (j * 1000) as u32),
        top_logprobs_f16: [reference::fp::f32_to_f16(-4.5); RMTC_K_TOP],
        logsumexp: 0.0,
        log_p_tail: compute_log_p_tail_t0(
            &std::array::from_fn(|j| (j * 1000) as u32),
            &[reference::fp::f32_to_f16(-4.5); RMTC_K_TOP],
            v as u32,
        )
        .unwrap(),
    };
    let recs = vec![rec0; c];
    let z_gpu = Array::scalar(0.125, Device::Gpu).unwrap().try_broadcast_to(&[c, v]).unwrap().try_contiguous().unwrap();
    let (lv, gs) = value_and_grad(|p| kl65_per_row_f32(&p[0], &recs)?.try_mean_axes(&[0], false), &[z_gpu]).unwrap();
    rustymetal::eval(&[&lv, &gs[0]]).unwrap();
    let lval = lv.to_vec().unwrap()[0];
    assert!(lval.is_finite(), "V=65536 c=128 kl65 loss must be finite, got {lval}");
    let g_first = gs[0].try_slice(0, 0, 1).unwrap().to_vec().unwrap();
    assert!(g_first.iter().all(|x| x.is_finite()), "V=65536 c=128 kl65 grad must be finite");

    // 3. `classify_error_exit_code` locks every §6 / §8.4 exit-1 and exit-2 error.
    use rustymetal::Error;
    for err in [
        Error::InvalidArgument("extent cache-teacher requires ExecMode::Exact (T2)".into()),
        Error::InvalidArgument("extent step requires ExecMode::Exact (T2)".into()),
        Error::InvalidArgument("extent exam requires ExecMode::Exact (T2)".into()),
        Error::InvalidArgument("extent init: layer 0 has no router (refusing extent on a dense block)".into()),
        Error::InvalidArgument("extent init: step-0 anchor routing selected an extent expert".into()),
        Error::InvalidArgument("extent init: top-k covers every core expert; no non-selected anchor logit".into()),
        Error::InvalidArgument("extent init: down_exps_scale median input is non-finite".into()),
        Error::InvalidArgument("extent cache-teacher: non-finite top-64 mass".into()),
        Error::InvalidArgument("extent cache-teacher: duplicate or out-of-range teacher token id".into()),
        Error::InvalidArgument("extent step: non-finite router logit or lm_head logit".into()),
        Error::InvalidArgument("extent step: non-finite loss".into()),
        Error::InvalidArgument("extent step: no scored tokens".into()),
        Error::InvalidArgument("extent step: exp_probs_b update produced a non-finite bias".into()),
        Error::InvalidArgument("extent exam: min_doc_recall must be in [0, 1]".into()),
        Error::InvalidArgument("bad --layers \"foo\"".into()),
        Error::InvalidArgument("unknown seal --quant type \"bogus\"".into()),
        Error::InvalidArgument("--mount-staging requires --slots 1 in Slice 1".into()),
        Error::InvalidArgument("--extent cannot be combined with --adapter in Slice 1".into()),
        Error::Unsupported("offload: training/backward requires --grad-checkpoint 1".into()),
    ] {
        assert_eq!(classify_error_exit_code(&err), EXIT_USAGE_OR_FP, "expected exit 2 for {err}");
    }
    for err in [
        Error::InvalidArgument("extent: REFUSED: duplicate doc_sha256 abc".into()),
        Error::Format("extent: REFUSED: corrupt teacher cache 'x': bad magic".into()),
        Error::Format("extent: REFUSED: corrupt prefix stream 'x': bad magic".into()),
        Error::Unsupported("extent: REFUSED: optimizer state offload/swapping is unsupported (Stream #4 must remain resident)".into()),
        Error::Unsupported("extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into()),
        Error::Unsupported("extent: REFUSED: Slice 1 training requires BF16 Core weights (layer 2 is Q8_0)".into()),
        Error::Unsupported("extent: REFUSED: Gemma 4 YOCO boundary violation (L_start=2 splits donor layer 1 from shared layer 3)".into()),
        Error::InvalidArgument("extent: REFUSED: workspace x has no passing exam for step_seq 1 (pass --allow-unexamined)".into()),
        Error::Internal("extent: FATAL: rollback verification failed (io); staging left locked for manual recovery".into()),
        Error::Unsupported("preflight: REFUSED: extent training Stream #4 resident need 99 B exceeds available budget".into()),
    ] {
        assert_eq!(classify_error_exit_code(&err), EXIT_ERROR, "expected exit 1 for {err}");
    }

    // 4. `CoreDriftThresholds::validate` rejects NaN on every threshold field.
    for bad in [
        CoreDriftThresholds { max_kl: f64::NAN, ..Default::default() },
        CoreDriftThresholds { max_ppl_rel: f64::NAN, ..Default::default() },
        CoreDriftThresholds { max_router_tv: f64::NAN, ..Default::default() },
        CoreDriftThresholds { min_router_jaccard: f64::NAN, ..Default::default() },
        CoreDriftThresholds { max_router_js: Some(f64::NAN), ..Default::default() },
    ] {
        assert!(bad.validate().is_err(), "NaN drift threshold must fail validation: {bad:?}");
    }

    // 5. AdamW `wd_mult = 0.0` on 1D `router_b` & `down_exps_scale` vs `1.0` on 2D/3D weights.
    let mut ov = BTreeMap::new();
    ov.insert(
        0usize,
        OpenLayerParams {
            layer: 0,
            delta_e: 1,
            router_w: Array::from_slice(&[1.0_f32; 4], &[1, 4], Device::Cpu).unwrap(),
            router_b: Array::from_slice(&[-2.5_f32], &[1], Device::Cpu).unwrap(),
            down_exps_scale: Some(Array::from_slice(&[0.5_f32], &[1], Device::Cpu).unwrap()),
            exp_probs_b: None,
            gate: Array::from_slice(&[1.0_f32; 8], &[1, 2, 4], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
            up: Array::from_slice(&[1.0_f32; 8], &[1, 2, 4], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
            down: Array::from_slice(&[1.0_f32; 8], &[1, 4, 2], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
        },
    );
    let (masters, _leaves, _dts, wd_mults) = flatten_trainable_masters_and_leaves(&ov).unwrap();
    assert_eq!(wd_mults, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let mut opt = rustymetal::optim::AdamW::new(&masters, 0.1, 0.5).unwrap().with_wd_mults(wd_mults).unwrap();
    let zero_grads: Vec<Array> = masters
        .iter()
        .map(|m| Array::scalar(0.0, Device::Cpu).unwrap().try_broadcast_to(m.shape()).unwrap())
        .collect();
    let updated = opt.step(&masters, &zero_grads).unwrap();
    let refs: Vec<&Array> = updated.iter().collect();
    rustymetal::eval(&refs).unwrap();
    // 1D router_b & down_exps_scale MUST NOT decay; 2D router_w MUST decay.
    assert_eq!(updated[1].to_vec().unwrap(), vec![-2.5_f32], "router_b must have wd_mult=0");
    assert_eq!(updated[2].to_vec().unwrap(), vec![0.5_f32], "down_exps_scale must have wd_mult=0");
    assert!(updated[0].to_vec().unwrap()[0] < 1.0_f32, "router_w must decay with wd_mult=1");
}
