use super::{TEST_LOCK, check_close, rand_arr, reference_ops_merge_oracle, synth_model};
use reference::rng::Rng;
use rustymetal::kvcache::{KvCache, KvCacheConfig};
use rustymetal::{
    Array, Device, Dtype, ExecMode, radix_trunk_seg_fallback_dispatches, radix_trunk_stats_snapshot,
};

#[test]
fn radix_trunk_meta_rejects_pending_and_non_row_major() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let q = Array::from_slice(&vec![0.1f32; 4 * 2 * 64], &[1, 4, 2, 64], dev)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let kv = Array::from_slice(&vec![0.1f32; 128 * 64], &[1, 1, 128, 64], dev)
        .unwrap()
        .try_astype(Dtype::F16)
        .unwrap();
    let meta_ready = Array::from_indices(&[0u32, 0, 128, 128, 1, 0, 128, 128], &[2, 4], dev).unwrap();
    assert!(meta_ready.is_evaluated() && meta_ready.is_row_major());

    // 1. Pending `meta` (lazy view / copy node) must be rejected at graph-build boundary.
    let meta_pending_view = meta_ready.try_slice(0, 0, 2).unwrap();
    assert!(!meta_pending_view.is_evaluated(), "try_slice must stay pending before eval");
    let err_pending = Array::try_fast_radix_trunk_decode_batch(
        &q,
        &meta_pending_view,
        &kv,
        &kv,
        &[kv.clone(), kv.clone()],
        &[kv.clone(), kv.clone()],
        0.125,
        128,
        0,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_pending.contains("FastRadixTrunkDecodeBatch invalid slot/trunk inputs"),
        "expected invalid-inputs refusal on pending meta view, got: {err_pending}"
    );

    // 2. Non-row-major (transposed) evaluated `meta` must be rejected at graph-build boundary.
    let meta_col = Array::from_indices(&[0u32, 1, 0, 0, 128, 128, 128, 128], &[4, 2], dev).unwrap();
    let meta_transposed = meta_col.try_transpose(&[1, 0]).unwrap();
    meta_transposed.eval().unwrap();
    assert!(meta_transposed.is_evaluated() && !meta_transposed.is_row_major());
    let err_strided = Array::try_fast_radix_trunk_decode_batch(
        &q,
        &meta_transposed,
        &kv,
        &kv,
        &[kv.clone(), kv.clone()],
        &[kv.clone(), kv.clone()],
        0.125,
        128,
        0,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_strided.contains("FastRadixTrunkDecodeBatch invalid slot/trunk inputs"),
        "expected invalid-inputs refusal on non-row-major meta, got: {err_strided}"
    );

    // 3. Pending contiguous copy produced from a non-row-major `meta` must also be rejected.
    let meta_pending_copy = meta_transposed.try_contiguous().unwrap();
    assert!(!meta_pending_copy.is_evaluated());
    let err_copy = Array::try_fast_radix_trunk_decode_batch(
        &q,
        &meta_pending_copy,
        &kv,
        &kv,
        &[kv.clone(), kv.clone()],
        &[kv.clone(), kv.clone()],
        0.125,
        128,
        0,
        true,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_copy.contains("FastRadixTrunkDecodeBatch invalid slot/trunk inputs"),
        "expected invalid-inputs refusal on pending contiguous meta copy, got: {err_copy}"
    );
}

#[test]
fn radix_trunk_col0_v_nan_and_inf_quotient_preserve_sibling_columns() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let mut rng = Rng::new(0x00fa_00c0);
    let (d, h, hkv, trunk_len, tail_len) = (64usize, 8usize, 1usize, 128usize, 17usize);
    let scale = (d as f32).recip().sqrt();

    let q_f32 = rand_arr(&mut rng, &[1, h, 2, d], 0.5, Dtype::F32);
    let q_f16 = q_f32.try_astype(Dtype::F16).unwrap();
    let tk_v: Vec<f32> = (0..hkv * trunk_len * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let tv_v: Vec<f32> = (0..hkv * trunk_len * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let sk_v: Vec<f32> = (0..hkv * tail_len * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let sv_v: Vec<f32> = (0..hkv * tail_len * d).map(|_| rng.uniform(-0.5, 0.5)).collect();

    let mk_f16 = |vals: &[f32], rows: usize| {
        Array::from_slice(vals, &[1, hkv, rows, d], dev)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap()
    };
    let clean_tk = mk_f16(&tk_v, trunk_len);
    let clean_tv = mk_f16(&tv_v, trunk_len);
    let clean_sk = mk_f16(&sk_v, tail_len);
    let clean_sv = mk_f16(&sv_v, tail_len);
    rustymetal::eval(&[&q_f32, &q_f16, &clean_tk, &clean_tv, &clean_sk, &clean_sv]).unwrap();

    // Oracle for slot 0 head 0 using rounded F16 K/V values.
    let q_h0_f32 = q_f32.try_slice(1, 0, 1).unwrap().try_slice(2, 0, 1).unwrap().to_vec().unwrap();
    let q_h0_f16 = q_f16
        .try_slice(1, 0, 1)
        .unwrap()
        .try_slice(2, 0, 1)
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    let kt_f32 = clean_tk.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let vt_f32 = clean_tv.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let ks_f32 = clean_sk.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let vs_f32 = clean_sv.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let oracle_f32 = reference_ops_merge_oracle(&q_h0_f32, &kt_f32, &vt_f32, &ks_f32, &vs_f32, d, scale);
    let oracle_f16 = reference_ops_merge_oracle(&q_h0_f16, &kt_f32, &vt_f32, &ks_f32, &vs_f32, d, scale);

    let meta = Array::from_indices(
        &[
            0u32,
            0,
            (trunk_len + tail_len) as u32,
            trunk_len as u32,
            1,
            0,
            (trunk_len + tail_len) as u32,
            trunk_len as u32,
        ],
        &[2, 4],
        dev,
    )
    .unwrap();

    // Helper checking poisoned columns emit exact canonical qNaN and all sibling columns match oracle.
    let check_poisoned_cols = |out: &Array, q_dt: Dtype, poisoned: &[usize], oracle: &[f32], label: &str| {
        let bits = out.to_bits().unwrap();
        let f32s = out.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let qnan_bits: u32 = if q_dt == Dtype::F16 { 0x7e00 } else { 0x7fc0_0000 };
        let tol: f32 = if q_dt == Dtype::F16 { 4e-3 } else { 1e-3 };
        for head in 0..h {
            let base = head * d;
            for col in 0..d {
                if poisoned.contains(&col) {
                    assert_eq!(
                        bits[base + col], qnan_bits,
                        "{label}: head={head} col={col} expected canonical qNaN {qnan_bits:#x}, got {:#x}",
                        bits[base + col]
                    );
                } else {
                    assert!(
                        f32s[base + col].is_finite(),
                        "{label}: head={head} sibling col={col} must stay finite, got {}",
                        f32s[base + col]
                    );
                }
            }
        }
        // Check head 0 sibling columns against exact merge oracle.
        for col in 0..d {
            if !poisoned.contains(&col) {
                let diff = (f32s[col] - oracle[col]).abs();
                let lim = tol.max(tol * oracle[col].abs());
                assert!(
                    diff <= lim,
                    "{label}: head=0 sibling col={col} got={} want={} diff={diff} > lim={lim}",
                    f32s[col],
                    oracle[col]
                );
            }
        }
    };

    // 1. Tail V[:, 0] = NaN at s = 0 (row 0) and s = 1 (row 1), plus nonzero col = 7, on BOTH
    //    MMA+tail (`use_mma = true`) and 2-segment fallback (`use_mma = false`) for F32 & F16.
    for use_mma in [true, false] {
        for (q_arr, q_dt, oracle) in [(&q_f32, Dtype::F32, &oracle_f32), (&q_f16, Dtype::F16, &oracle_f16)] {
            for &(row, col, tag) in [
                (0usize, 0usize, "tail_V[0,0]=NaN (s=0)"),
                (1usize, 0usize, "tail_V[1,0]=NaN (s=1)"),
                (2usize, 7usize, "tail_V[2,7]=NaN (nonzero col)"),
            ]
            .iter()
            {
                let mut bad_sv = sv_v.clone();
                bad_sv[row * d + col] = f32::NAN;
                let bad_sv_arr = mk_f16(&bad_sv, tail_len);
                let out = Array::try_fast_radix_trunk_decode_batch(
                    q_arr,
                    &meta,
                    &clean_tk,
                    &clean_tv,
                    &[clean_sk.clone(), clean_sk.clone()],
                    &[bad_sv_arr, clean_sv.clone()],
                    scale,
                    trunk_len,
                    tail_len as u32,
                    use_mma,
                )
                .unwrap();
                check_poisoned_cols(
                    &out,
                    q_dt,
                    &[col],
                    oracle,
                    &format!("{tag} use_mma={use_mma} q_dt={q_dt:?}"),
                );
            }

            // 2. Trunk V[0, 0] = NaN (MMA or 2-segment trunk s=0): col 0 == qNaN, siblings match oracle.
            let mut bad_tv = tv_v.clone();
            bad_tv[0] = f32::NAN;
            let bad_tv_arr = mk_f16(&bad_tv, trunk_len);
            let out_tr = Array::try_fast_radix_trunk_decode_batch(
                q_arr,
                &meta,
                &clean_tk,
                &bad_tv_arr,
                &[clean_sk.clone(), clean_sk.clone()],
                &[clean_sv.clone(), clean_sv.clone()],
                scale,
                trunk_len,
                tail_len as u32,
                use_mma,
            )
            .unwrap();
            check_poisoned_cols(
                &out_tr,
                q_dt,
                &[0],
                oracle,
                &format!("trunk_V[0,0]=NaN use_mma={use_mma} q_dt={q_dt:?}"),
            );

            // 3. Visible V = +Inf and -Inf (finite scores -> +/-Inf quotients) must emit canonical
            //    qNaN (`0x7fc00000` / `0x7e00`) on poisoned columns while keeping sibling columns exact.
            let mut inf_sv = sv_v.clone();
            inf_sv[0] = f32::INFINITY; // s=0 col 0 -> +Inf
            inf_sv[d + 3] = f32::NEG_INFINITY; // s=1 col 3 -> -Inf
            let inf_sv_arr = mk_f16(&inf_sv, tail_len);
            let out_inf_tail = Array::try_fast_radix_trunk_decode_batch(
                q_arr,
                &meta,
                &clean_tk,
                &clean_tv,
                &[clean_sk.clone(), clean_sk.clone()],
                &[inf_sv_arr, clean_sv.clone()],
                scale,
                trunk_len,
                tail_len as u32,
                use_mma,
            )
            .unwrap();
            check_poisoned_cols(
                &out_inf_tail,
                q_dt,
                &[0, 3],
                oracle,
                &format!("tail_V +/-Inf use_mma={use_mma} q_dt={q_dt:?}"),
            );

            let mut inf_tv = tv_v.clone();
            inf_tv[5 * d + 2] = f32::INFINITY;
            inf_tv[6 * d + 4] = f32::NEG_INFINITY;
            let inf_tv_arr = mk_f16(&inf_tv, trunk_len);
            let out_inf_tr = Array::try_fast_radix_trunk_decode_batch(
                q_arr,
                &meta,
                &clean_tk,
                &inf_tv_arr,
                &[clean_sk.clone(), clean_sk.clone()],
                &[clean_sv.clone(), clean_sv.clone()],
                scale,
                trunk_len,
                tail_len as u32,
                use_mma,
            )
            .unwrap();
            check_poisoned_cols(
                &out_inf_tr,
                q_dt,
                &[2, 4],
                oracle,
                &format!("trunk_V +/-Inf use_mma={use_mma} q_dt={q_dt:?}"),
            );
        }
    }
}

#[test]
fn radix_trunk_five_row_spec_verify_uses_zero_copy_seg_fallback() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // GQA = 1 (`h = 2, hkv = 2`): 5-row single-slot and 5+1 low-G (`G = 6 < 16`) batch decode
    // must both select the zero-copy 2-segment T1 fallback without full trunk concatenation.
    let mut model = synth_model(2, 64, 2, 2, Dtype::F16, None, 0x050c_f1ab);
    model.exec_mode = ExecMode::Fast;
    let prefix: Vec<u32> = (0..140u32).map(|i| (i * 7 + 1) % 60).collect();
    let spec5 = [3u32, 9, 15, 21, 27];

    let mut base = model.new_cache();
    model.forward(&prefix, &mut base, true).unwrap().eval().unwrap();
    let pfx = base.export_shared_prefix_for_test().unwrap();

    // Unshared Fast reference for 5-row verify.
    let mut ref_c = model.new_cache();
    model.forward(&prefix, &mut ref_c, true).unwrap().eval().unwrap();
    let want5 = model
        .forward(&spec5, &mut ref_c, false)
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();

    // 1. Single-slot 5-row speculative verify -> +2 segment fallback dispatches (2 layers), 0 MMA.
    let mut s_single = model.new_cache();
    s_single.import_shared_prefix_for_test(&pfx).unwrap();
    let mma0 = radix_trunk_stats_snapshot().0;
    let seg0 = radix_trunk_seg_fallback_dispatches();
    let got5 = model
        .forward(&spec5, &mut s_single, false)
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(radix_trunk_stats_snapshot().0, mma0, "single-slot 5-row must keep MMA delta == 0");
    assert_eq!(
        radix_trunk_seg_fallback_dispatches() - seg0,
        2,
        "single-slot 5-row verify must dispatch zero-copy 2-segment fallback on both layers"
    );
    check_close(&got5, &want5, 2e-2, 2e-2, "single-slot 5-row seg fallback vs unshared Fast");

    // 2. Low-G 2-slot batch (5-row + 1-row at GQA=1 -> G=6 < 16) -> +4 segment fallback dispatches, 0 MMA.
    let mut b0 = model.new_cache();
    let mut b1 = model.new_cache();
    b0.import_shared_prefix_for_test(&pfx).unwrap();
    b1.import_shared_prefix_for_test(&pfx).unwrap();
    let mma1 = radix_trunk_stats_snapshot().0;
    let seg1 = radix_trunk_seg_fallback_dispatches();
    let batch_got = model
        .forward_batch_tokens(&[&spec5, &[11u32]], &mut [&mut b0, &mut b1], false)
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(radix_trunk_stats_snapshot().0, mma1, "low-G 5+1 batch must keep MMA delta == 0");
    assert_eq!(
        radix_trunk_seg_fallback_dispatches() - seg1,
        4,
        "low-G 5+1 batch must dispatch zero-copy 2-segment fallback on both slots x 2 layers"
    );
    let vocab = model.config.vocab_size;
    check_close(&batch_got[..5 * vocab], &want5, 2e-2, 2e-2, "low-G batch 5-row slot vs unshared Fast");

    // 3. Control: 33-row prefill (`t > 32`) routes to tiled flash prefill (0 seg fallback, 0 MMA).
    let toks33: Vec<u32> = (0..33u32).map(|i| (i * 3 + 2) % 60).collect();
    let mut p0 = model.new_cache();
    p0.import_shared_prefix_for_test(&pfx).unwrap();
    let mma2 = radix_trunk_stats_snapshot().0;
    let seg2 = radix_trunk_seg_fallback_dispatches();
    let got33 = model
        .forward(&toks33, &mut p0, false)
        .unwrap()
        .try_astype(Dtype::F32)
        .unwrap()
        .to_vec()
        .unwrap();
    assert!(got33.iter().all(|x| x.is_finite()));
    assert_eq!(radix_trunk_stats_snapshot().0, mma2, "33-row prefill must keep MMA delta == 0");
    assert_eq!(
        radix_trunk_seg_fallback_dispatches(),
        seg2,
        "33-row prefill (> 32) must stay on tiled flash prefill rather than 2-segment fallback"
    );
}

#[test]
fn radix_trunk_public_stores_and_planes_logical_contract_and_cross_dtype_guard() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut model = synth_model(2, 64, 4, 2, Dtype::F16, None, 0x0570_8e55);
    model.exec_mode = ExecMode::Exact;
    let prefix: Vec<u32> = (0..140u32).map(|i| (i * 11 + 3) % 60).collect();
    let tail5 = [5u32, 13, 21, 29, 37];

    let mut ref_c = model.new_cache();
    model.forward(&prefix, &mut ref_c, true).unwrap().eval().unwrap();
    let mut base = model.new_cache();
    model.forward(&prefix, &mut base, true).unwrap().eval().unwrap();
    let pfx = base.export_shared_prefix_for_test().unwrap();

    let mut slot = model.new_cache();
    slot.import_shared_prefix_for_test(&pfx).unwrap();
    assert_eq!(slot.shared_trunk_len(), 140);

    let assert_logical_eq = |slot: &KvCache, ref_c: &KvCache, want_len: usize, stage: &str| {
        assert_eq!(slot.len(), want_len, "{stage}: len mismatch");
        for l in 0..2 {
            let (sk, sv) = slot.stores(l).unwrap_or_else(|| panic!("{stage}: stores({l}) must be Some"));
            let (pk, pv) = slot.planes(l).unwrap_or_else(|| panic!("{stage}: planes({l}) must be Some"));
            assert_eq!(pk.as_single().unwrap().shape(), sk.shape(), "{stage}: planes/stores K mismatch");
            assert_eq!(pv.as_single().unwrap().shape(), sv.shape(), "{stage}: planes/stores V mismatch");
            assert_eq!(sk.shape()[2], want_len, "{stage}: layer {l} K logical row count");
            assert_eq!(sv.shape()[2], want_len, "{stage}: layer {l} V logical row count");
            let (rk, rv) = ref_c.stores(l).unwrap();
            let want_k = rk.try_slice(2, 0, want_len).unwrap().to_bits().unwrap();
            let want_v = rv.try_slice(2, 0, want_len).unwrap().to_bits().unwrap();
            assert_eq!(sk.to_bits().unwrap(), want_k, "{stage}: layer {l} K bits mismatch");
            assert_eq!(sv.to_bits().unwrap(), want_v, "{stage}: layer {l} V bits mismatch");
        }
    };

    // 1. After import (len == trunk_len == 140).
    assert_logical_eq(&slot, &ref_c, 140, "after import");

    // 2. After append (len == 145 = 140 trunk + 5 tail).
    //    Also verify `add_unique_bytes` accounts for lazily materialized `logical_views` buffers
    //    (without forcing initialization beforehand) and drops them on invalidation (Should-fix #3).
    model.forward(&tail5, &mut ref_c, true).unwrap().eval().unwrap();
    model.forward(&tail5, &mut slot, true).unwrap().eval().unwrap();
    let bytes_before_views = slot.bytes();
    assert_logical_eq(&slot, &ref_c, 145, "after append");
    let bytes_after_views = slot.bytes();
    assert!(
        bytes_after_views > bytes_before_views,
        "add_unique_bytes must include materialized logical_views ({bytes_after_views} > {bytes_before_views})"
    );

    // 3. Rewind within tail (142 > trunk_len), to exact seam (140), inside trunk (80), and to 0.
    slot.truncate_stateless(142).unwrap();
    assert_eq!(
        slot.bytes(),
        bytes_before_views,
        "truncate_stateless must invalidate logical_views and drop their accounted bytes"
    );
    assert_logical_eq(&slot, &ref_c, 142, "rewind within tail (142)");

    slot.truncate_stateless(140).unwrap();
    assert_logical_eq(&slot, &ref_c, 140, "rewind to seam (140)");

    slot.truncate_stateless(80).unwrap();
    assert_eq!(slot.shared_trunk_len(), 80);
    assert_logical_eq(&slot, &ref_c, 80, "rewind inside trunk (80)");

    slot.truncate_stateless(0).unwrap();
    assert_eq!(slot.shared_trunk_len(), 0);
    for l in 0..2 {
        assert!(slot.stores(l).is_none(), "layer {l} stores must be None after truncate(0)");
        assert!(slot.planes(l).is_none(), "layer {l} planes must be None after truncate(0)");
    }

    // 4. Cross-dtype store guard (Should-fix #8): F32 model with default BF16 store (or explicit
    //    BF16 store) must NOT adopt an F16 SharedKvTrunk (falls back silently to CoW).
    let m_f32 = synth_model(2, 64, 4, 2, Dtype::F32, None, 0x00f3_2b16);
    let mut c_default_bf16 = m_f32.new_cache();
    c_default_bf16.import_shared_prefix_for_test(&pfx).unwrap();
    assert_eq!(c_default_bf16.shared_trunk_len(), 0, "F32 default-BF16 cache must not adopt F16 trunk");
    let mut c_explicit_bf16 = m_f32
        .new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() })
        .unwrap();
    c_explicit_bf16.import_shared_prefix_for_test(&pfx).unwrap();
    assert_eq!(c_explicit_bf16.shared_trunk_len(), 0, "explicit BF16 cache must not adopt F16 trunk");
}

#[test]
fn radix_trunk_neg_inf_score_visible_v_poison_parity_mma_and_seg() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let (d, h, hkv, trunk_len) = (64usize, 8usize, 1usize, 128usize);
    let scale = (d as f32).recip().sqrt();

    // F32 query with huge magnitude (`1e35`) so keys with `K[0] = -1000` produce `dot * scale = -INFINITY`
    // while keys with `K = 0` produce finite score `0.0` (exact mixed finite / `-Inf`-score tile).
    let mut q_vals = vec![0.0f32; h * 2 * d];
    for idx in 0..(h * 2) {
        q_vals[idx * d] = 1.0e35f32;
    }
    let q_f32 = Array::from_slice(&q_vals, &[1, h, 2, d], dev).unwrap();
    let mk_f16 = |vals: &[f32], rows: usize| {
        Array::from_slice(vals, &[1, hkv, rows, d], dev)
            .unwrap()
            .try_astype(Dtype::F16)
            .unwrap()
    };

    // Trunk (128 visible + 4 invisible future rows): row 1 has K[0] = -1000 (-Inf score), all others K = 0 (score 0).
    let mut tk_v = vec![0.0f32; hkv * (trunk_len + 4) * d];
    tk_v[d] = -1000.0f32; // visible row 1 -> score = -INFINITY
    tk_v[trunk_len * d] = -1000.0f32; // invisible row 128 -> score = -INFINITY
    let mut tv_clean = vec![0.0f32; hkv * (trunk_len + 4) * d];
    for r in 0..trunk_len {
        for c in 0..d {
            tv_clean[r * d + c] = 0.25 + (c as f32) * 0.01;
        }
    }
    // Tail (1 visible + 2 invisible future rows): clean control has K = 0, V = 0.25 + c*0.01.
    let sk_clean_v = vec![0.0f32; hkv * 3 * d];
    let mut sv_clean_v = vec![0.0f32; hkv * 3 * d];
    for (c, v) in sv_clean_v.iter_mut().enumerate().take(d) {
        *v = 0.25 + (c as f32) * 0.01;
    }
    let meta = Array::from_indices(
        &[
            0u32,
            0,
            (trunk_len + 1) as u32,
            trunk_len as u32,
            1,
            0,
            (trunk_len + 1) as u32,
            trunk_len as u32,
        ],
        &[2, 4],
        dev,
    )
    .unwrap();

    let tk = mk_f16(&tk_v, trunk_len + 4);
    let tv_ok = mk_f16(&tv_clean, trunk_len + 4);
    let sk_ok = mk_f16(&sk_clean_v, 3);
    let sv_ok = mk_f16(&sv_clean_v, 3);

    // 1. Mixed finite / -Inf-score key inside trunk (same split): V[1, 0] = NaN and V[1, 5] = +Inf
    //    must propagate canonical qNaN (`0x7fc00000`) on BOTH MMA and 2-segment fallback paths while
    //    keeping all sibling columns finite and accurate.
    let mut tv_bad = tv_clean.clone();
    tv_bad[d] = f32::NAN; // visible -Inf-score row 1, col 0
    tv_bad[d + 5] = f32::INFINITY; // visible -Inf-score row 1, col 5
    let tv_bad_arr = mk_f16(&tv_bad, trunk_len + 4);
    for use_mma in [true, false] {
        let ctrl = Array::try_fast_radix_trunk_decode_batch(
            &q_f32, &meta, &tk, &tv_ok, &[sk_ok.clone(), sk_ok.clone()], &[sv_ok.clone(), sv_ok.clone()],
            scale, trunk_len, 1, use_mma,
        )
        .unwrap()
        .to_vec()
        .unwrap();
        let out = Array::try_fast_radix_trunk_decode_batch(
            &q_f32, &meta, &tk, &tv_bad_arr, &[sk_ok.clone(), sk_ok.clone()], &[sv_ok.clone(), sv_ok.clone()],
            scale, trunk_len, 1, use_mma,
        )
        .unwrap();
        let bits = out.to_bits().unwrap();
        let vals = out.to_vec().unwrap();
        for head in 0..h {
            for col in 0..d {
                let idx = head * d + col;
                if col == 0 || col == 5 {
                    assert_eq!(
                        bits[idx], 0x7fc0_0000,
                        "same-split -Inf-score V poison use_mma={use_mma} head={head} col={col}: got {:#x}",
                        bits[idx]
                    );
                } else {
                    assert!(
                        vals[idx].is_finite() && (vals[idx] - ctrl[idx]).abs() <= 1e-3,
                        "same-split -Inf-score sibling use_mma={use_mma} head={head} col={col}: got={} ctrl={}",
                        vals[idx], ctrl[idx]
                    );
                }
            }
        }
    }

    // 2. Cross-split all-`-Inf`-score tail split (`tail_len = 1`, sole visible tail key has score = -Inf
    //    and V[0, 0] = NaN, V[0, 3] = -Inf) while trunk has finite scores: BOTH MMA+tail and 2-segment
    //    fallback must propagate canonical qNaN on cols 0 & 3 while preserving finite sibling columns.
    let mut sk_neg_v = vec![0.0f32; hkv * 3 * d];
    sk_neg_v[0] = -1000.0f32; // sole visible tail key scores -INFINITY
    sk_neg_v[d] = -1000.0f32; // invisible future tail key scores -INFINITY
    let sk_neg = mk_f16(&sk_neg_v, 3);
    let mut sv_neg_bad = sv_clean_v.clone();
    sv_neg_bad[0] = f32::NAN;
    sv_neg_bad[3] = f32::NEG_INFINITY;
    let sv_neg_bad_arr = mk_f16(&sv_neg_bad, 3);
    for use_mma in [true, false] {
        let ctrl = Array::try_fast_radix_trunk_decode_batch(
            &q_f32, &meta, &tk, &tv_ok, &[sk_neg.clone(), sk_neg.clone()], &[sv_ok.clone(), sv_ok.clone()],
            scale, trunk_len, 1, use_mma,
        )
        .unwrap()
        .to_vec()
        .unwrap();
        let out = Array::try_fast_radix_trunk_decode_batch(
            &q_f32, &meta, &tk, &tv_ok, &[sk_neg.clone(), sk_neg.clone()], &[sv_neg_bad_arr.clone(), sv_ok.clone()],
            scale, trunk_len, 1, use_mma,
        )
        .unwrap();
        let bits = out.to_bits().unwrap();
        let vals = out.to_vec().unwrap();
        for head in 0..h {
            for col in 0..d {
                let idx = head * d + col;
                if col == 0 || col == 3 {
                    assert_eq!(
                        bits[idx], 0x7fc0_0000,
                        "cross-split -Inf-score tail V poison use_mma={use_mma} head={head} col={col}: got {:#x}",
                        bits[idx]
                    );
                } else {
                    assert!(
                        vals[idx].is_finite() && (vals[idx] - ctrl[idx]).abs() <= 1e-3,
                        "cross-split -Inf-score sibling use_mma={use_mma} head={head} col={col}: got={} ctrl={}",
                        vals[idx], ctrl[idx]
                    );
                }
            }
        }
    }

    // 3. Causally invisible -Inf-score poison control (trunk row `trunk_len` and tail row 1 >= k_end)
    //    must stay 0-ULP identical to clean control on both MMA and 2-segment paths.
    let mut tv_inv = tv_clean.clone();
    tv_inv[trunk_len * d] = f32::NAN;
    let mut sv_inv = sv_clean_v.clone();
    sv_inv[d] = f32::NAN;
    let tv_inv_arr = mk_f16(&tv_inv, trunk_len + 4);
    let sv_inv_arr = mk_f16(&sv_inv, 3);
    for use_mma in [true, false] {
        let clean_bits = Array::try_fast_radix_trunk_decode_batch(
            &q_f32, &meta, &tk, &tv_ok, &[sk_neg.clone(), sk_neg.clone()], &[sv_ok.clone(), sv_ok.clone()],
            scale, trunk_len, 1, use_mma,
        )
        .unwrap()
        .to_bits()
        .unwrap();
        let inv_bits = Array::try_fast_radix_trunk_decode_batch(
            &q_f32, &meta, &tk, &tv_inv_arr, &[sk_neg.clone(), sk_neg.clone()], &[sv_inv_arr.clone(), sv_inv_arr.clone()],
            scale, trunk_len, 1, use_mma,
        )
        .unwrap()
        .to_bits()
        .unwrap();
        assert_eq!(inv_bits, clean_bits, "invisible -Inf-score poison must be 0-ULP immune (use_mma={use_mma})");
    }
}
