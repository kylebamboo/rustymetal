use super::*;
use rustymetal::inkling2::{try_fast_rel_sink_attention, try_rel_sink_attention};

/// The split-K decode kernels of the relative-position + zero-sink attention (`Tq <= 4`) against the T2
/// definition: several head dims, windows (including one cutting the context), extents, a multi-split
/// context, GQA, and f32 / f16 / bf16 with f16 K/V.
#[test]
fn t1_rel_sink_decode_matches_t2_exact() {
    let (b, h, hkv) = (2usize, 8usize, 2usize);
    // (d, tq, tk, offset, window, extent)
    let cases = [
        (64usize, 1usize, 40usize, 39u32, 0u32, 1usize),
        (64, 1, 700, 699, 0, 1),
        (64, 1, 700, 699, 128, 1),
        (128, 1, 300, 299, 0, 6),
        (128, 2, 150, 147, 64, 9),
        (256, 1, 90, 89, 0, 3),
        (64, 4, 130, 126, 0, 5),
        (64, 1, 1, 0, 0, 1),
    ];
    for (d, tq, tk, offset, window, extent) in cases {
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.037).sin() * 0.9).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.053 + 0.2).cos() * 0.9).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.071 - 0.1).sin() * 0.7).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.31).sin() * 1.5 - 0.5).collect();
        for (q_dt, kv_dt, tol) in [(Dtype::F32, Dtype::F32, 3e-3), (Dtype::F16, Dtype::F16, 4e-3), (Dtype::BF16, Dtype::BF16, 2e-2), (Dtype::F32, Dtype::F16, 4e-3)] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();
            let fast = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            check_close(&fast, &exact, tol, tol, &format!("rel-sink decode D={d} Tq={tq} Tk={tk} window={window} extent={extent} {q_dt:?}/{kv_dt:?}"));
        }
    }
}

/// D=256 split-K decode loads `vec<KVT, 8>` (8-element alignment). Views whose `k`/`v` offset or
/// head stride is only 4-element aligned (passing `% 4 == 0` but failing `% 8 == 0`) must fall back
/// cleanly to T2 exact (0-ULP bit-identical), while 8-element aligned views take T1 decode.
#[test]
fn t1_rel_sink_decode_d256_alignment_gate_falls_back_cleanly() {
    let (b, h, hkv, d, tk, extent) = (2usize, 4usize, 2usize, 256usize, 40usize, 3usize);
    let kv_elems = b * hkv * tk * d;
    for tq in [1usize, 2] {
        let offset = (tk - tq) as u32;
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.041).sin() * 0.8).collect();
        let k_vals: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.067 + 0.1).cos() * 0.8).collect();
        let v_vals: Vec<f32> = (0..kv_elems).map(|i| ((i as f32) * 0.083 - 0.2).sin() * 0.7).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.29).sin() - 0.3).collect();

        for (q_dt, kv_dt, tol) in [
            (Dtype::F32, Dtype::F32, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2),
            (Dtype::F32, Dtype::F16, 4e-3),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

            // 1) Offset = 4 (4-aligned, NOT 8-aligned): must fall back to T2 exact -> 0-ULP identical.
            let mut k_pad4 = vec![0.0f32; 4];
            k_pad4.extend_from_slice(&k_vals);
            let mut v_pad4 = vec![0.0f32; 4];
            v_pad4.extend_from_slice(&v_vals);
            let k4 = Array::from_slice(&k_pad4, &[4 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 4, 4 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            let v4 = Array::from_slice(&v_pad4, &[4 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 4, 4 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            assert_eq!(k4.offset(), 4);
            assert_eq!(v4.offset(), 4);
            let fast_unaligned = try_fast_rel_sink_attention(&q, &k4, &v4, &rt, tk, offset, 0, extent).unwrap();
            let exact_unaligned = try_rel_sink_attention(&q, &k4, &v4, &rt, tk, offset, 0, extent).unwrap();
            assert_eq!(
                fast_unaligned.to_bits().unwrap(),
                exact_unaligned.to_bits().unwrap(),
                "D=256 offset=4 Tq={tq} {q_dt:?}/{kv_dt:?} must fall back to 0-ULP T2 exact"
            );

            // 2) Head stride = tk * d + 4 (4-aligned, NOT 8-aligned): must fall back to T2 exact -> 0-ULP identical.
            let row_w = tk * d + 4;
            let mut k_hs = vec![0.0f32; b * hkv * row_w];
            let mut v_hs = vec![0.0f32; b * hkv * row_w];
            for bh in 0..b * hkv {
                k_hs[bh * row_w..bh * row_w + tk * d].copy_from_slice(&k_vals[bh * tk * d..(bh + 1) * tk * d]);
                v_hs[bh * row_w..bh * row_w + tk * d].copy_from_slice(&v_vals[bh * tk * d..(bh + 1) * tk * d]);
            }
            let kh = Array::from_slice(&k_hs, &[b, hkv, row_w], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(2, 0, tk * d)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            let vh = Array::from_slice(&v_hs, &[b, hkv, row_w], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(2, 0, tk * d)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            assert_eq!(kh.strides()[1] as usize, row_w);
            let fast_hs = try_fast_rel_sink_attention(&q, &kh, &vh, &rt, tk, offset, 0, extent).unwrap();
            let exact_hs = try_rel_sink_attention(&q, &kh, &vh, &rt, tk, offset, 0, extent).unwrap();
            assert_eq!(
                fast_hs.to_bits().unwrap(),
                exact_hs.to_bits().unwrap(),
                "D=256 kv_hs%8==4 Tq={tq} {q_dt:?}/{kv_dt:?} must fall back to 0-ULP T2 exact"
            );

            // 3) Offset = 8 (8-aligned): takes T1 split-K decode and matches T2 exact within tolerance.
            let mut k_pad8 = vec![0.0f32; 8];
            k_pad8.extend_from_slice(&k_vals);
            let mut v_pad8 = vec![0.0f32; 8];
            v_pad8.extend_from_slice(&v_vals);
            let k8 = Array::from_slice(&k_pad8, &[8 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 8, 8 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            let v8 = Array::from_slice(&v_pad8, &[8 + kv_elems], Device::Gpu)
                .unwrap()
                .try_astype(kv_dt)
                .unwrap()
                .try_slice(0, 8, 8 + kv_elems)
                .unwrap()
                .try_reshape(&[b, hkv, tk, d])
                .unwrap();
            assert_eq!(k8.offset(), 8);
            let fast_aligned = try_fast_rel_sink_attention(&q, &k8, &v8, &rt, tk, offset, 0, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            let exact_aligned = try_rel_sink_attention(&q, &k8, &v8, &rt, tk, offset, 0, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(&fast_aligned, &exact_aligned, tol, tol, &format!("D=256 offset=8 Tq={tq} {q_dt:?}/{kv_dt:?}"));
        }
    }
}

/// Head-grouped `BK=2` split-K decode across GQA ratios `G in {1, 2, 4, 8, 12}` (including
/// `G % G_BLK != 0` tail groups for `G_BLK = 8/4/2`), `Tq in {1, 2, 4}`, `extent in {1, 128}`,
/// and all 5 Q/KV dtype pairings, checking both accuracy vs T2 exact and 0-ULP repeat-run
/// GPU determinism (`to_bits()`).
#[test]
fn t1_rel_sink_decode_head_groups_tails_and_tq_match_t2_exact() {
    // (b, hkv, g_ratio, d, tq, tk, window, extent)
    let cases = [
        (1usize, 2usize, 1usize, 64usize, 1usize, 195usize, 0u32, 1usize),
        (2, 2, 2, 64, 2, 261, 128, 128),
        (1, 2, 4, 64, 4, 333, 0, 128),
        (1, 2, 8, 64, 1, 515, 0, 1),
        (1, 2, 12, 64, 2, 259, 131, 128),
        (1, 2, 1, 128, 1, 197, 0, 1),
        (1, 2, 2, 128, 2, 263, 128, 128),
        (1, 2, 12, 128, 4, 201, 0, 1),
        (1, 2, 1, 256, 1, 135, 0, 1),
        (1, 2, 3, 256, 2, 141, 64, 128),
    ];
    for (b, hkv, g_ratio, d, tq, tk, window, extent) in cases {
        let h = hkv * g_ratio;
        let offset = (tk - tq) as u32;
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.031 + 0.1).sin() * 0.85).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.047 - 0.2).cos() * 0.85).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.061 + 0.05).sin() * 0.7).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.23).sin() * 1.4 - 0.4).collect();
        for (q_dt, kv_dt, tol) in [
            (Dtype::F32, Dtype::F32, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2),
            (Dtype::F32, Dtype::F16, 4e-3),
            (Dtype::F32, Dtype::BF16, 2e-2),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

            let fast1 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap();
            let fast2 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap();
            assert_eq!(
                fast1.to_bits().unwrap(),
                fast2.to_bits().unwrap(),
                "non-deterministic GPU bits G={g_ratio} D={d} Tq={tq} Tk={tk} {q_dt:?}/{kv_dt:?}"
            );
            let fast = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(
                &fast,
                &exact,
                tol,
                tol,
                &format!("rel-sink G={g_ratio} D={d} Tq={tq} Tk={tk} win={window} ext={extent} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }
}

/// 8k-context multi-split decode (`Tk = 8192` & odd `Tk = 8191`, `extent = 1` gpt-oss & `extent = 128`
/// Inkling 2, full + SWA-128 + odd window) matching T2 exact with 0-ULP repeat-run determinism.
#[test]
fn t1_rel_sink_decode_8k_context_odd_vis_and_determinism() {
    // (hkv, g_ratio, d, tk, window, extent)
    let cases = [
        (2usize, 8usize, 64usize, 8192usize, 0u32, 1usize),
        (2, 8, 64, 8192, 0, 128),
        (2, 8, 64, 8192, 128, 1),
        (2, 8, 64, 8191, 0, 1),
        (2, 12, 64, 8191, 131, 128),
        (1, 6, 128, 4097, 0, 128),
    ];
    for (hkv, g_ratio, d, tk, window, extent) in cases {
        let (b, tq, h) = (1usize, 1usize, hkv * g_ratio);
        let offset = (tk - 1) as u32;
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.019 + 0.3).sin() * 0.7).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.013 - 0.1).cos() * 0.7).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.029 + 0.2).sin() * 0.6).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.17).sin() * 1.2 - 0.5).collect();

        for (q_dt, kv_dt, tol) in [(Dtype::F32, Dtype::BF16, 2e-2), (Dtype::F16, Dtype::F16, 5e-3)] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

            let fast1 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap();
            let fast2 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap();
            assert_eq!(
                fast1.to_bits().unwrap(),
                fast2.to_bits().unwrap(),
                "8k non-deterministic GPU bits G={g_ratio} D={d} Tk={tk} win={window} ext={extent} {q_dt:?}/{kv_dt:?}"
            );
            let fast = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(
                &fast,
                &exact,
                tol,
                tol,
                &format!("8k rel-sink G={g_ratio} D={d} Tk={tk} win={window} ext={extent} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }
}

/// Explicit `RowGranular` (`t1_attn_rel_sink_decode_row_*`) regression coverage: `gpt-oss-20b`
/// `ctx=64` and SWA-128 shapes (`b=1, hkv=8, G=8, D=64`), `vis=1`, odd `vis`, `D in {64, 128, 256}`,
/// and all 5 Q/KV dtype pairings — verifying accuracy vs T2 exact and 0-ULP repeat-run determinism.
#[test]
fn t1_rel_sink_decode_row_granular_gpt_oss_and_edge_shapes_match_t2_exact() {
    // (b, hkv, g_ratio, d, tq, tk, window, extent) — every case has grouped_tgs < 256 -> RowGranular.
    let cases = [
        (1usize, 8usize, 8usize, 64usize, 1usize, 64usize, 0u32, 1usize),
        (1, 8, 8, 64, 1, 512, 128, 1),
        (1, 8, 8, 64, 1, 1, 0, 1),
        (1, 4, 4, 128, 1, 129, 0, 128),
        (1, 2, 2, 256, 2, 195, 131, 128),
    ];
    for (b, hkv, g_ratio, d, tq, tk, window, extent) in cases {
        let h = hkv * g_ratio;
        let offset = (tk - tq) as u32;
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.029 + 0.15).sin() * 0.85).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.043 - 0.25).cos() * 0.85).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.059 + 0.07).sin() * 0.7).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.21).sin() * 1.3 - 0.3).collect();

        for (q_dt, kv_dt, tol) in [
            (Dtype::F32, Dtype::F32, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2),
            (Dtype::F32, Dtype::F16, 4e-3),
            (Dtype::F32, Dtype::BF16, 2e-2),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

            let fast1 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap();
            let fast2 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent).unwrap();
            assert_eq!(
                fast1.to_bits().unwrap(),
                fast2.to_bits().unwrap(),
                "RowGranular non-deterministic GPU bits G={g_ratio} D={d} Tq={tq} Tk={tk} win={window} {q_dt:?}/{kv_dt:?}"
            );
            let fast = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, window, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(
                &fast,
                &exact,
                tol,
                tol,
                &format!("RowGranular G={g_ratio} D={d} Tq={tq} Tk={tk} win={window} ext={extent} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }
}

/// Explicit `HeadGrouped` (`t1_attn_rel_sink_decode_*`, `grouped_tgs >= 256`) coverage across
/// `D in {64, 128, 256}` including `G % G_BLK != 0` tail tiles (`G in {12, 6, 3}`) and the
/// `gpt-oss` full tile (`hkv=8, G=8, D=64`), checking accuracy vs T2 exact and 0-ULP repeat-run
/// determinism across all 5 Q/KV dtype pairings.
#[test]
fn t1_rel_sink_decode_head_grouped_high_occupancy_tails_match_t2_exact() {
    // (hkv, g_ratio, d, tk, extent) — every case has groups=8, splits=32 -> 256 TGs >= 256 -> HeadGrouped.
    let cases = [
        (4usize, 12usize, 64usize, 2049usize, 128usize),
        (8, 8, 64, 2051, 1),
        (4, 6, 128, 2051, 128),
        (4, 3, 256, 2053, 128),
    ];
    for (hkv, g_ratio, d, tk, extent) in cases {
        let (b, tq, h) = (1usize, 1usize, hkv * g_ratio);
        let offset = (tk - 1) as u32;
        let q_vals: Vec<f32> = (0..b * h * tq * d).map(|i| ((i as f32) * 0.023 + 0.2).sin() * 0.75).collect();
        let k_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.017 - 0.15).cos() * 0.75).collect();
        let v_vals: Vec<f32> = (0..b * hkv * tk * d).map(|i| ((i as f32) * 0.031 + 0.1).sin() * 0.65).collect();
        let rt_vals: Vec<f32> = (0..b * h * tq * (extent + 1)).map(|i| ((i as f32) * 0.19).sin() * 1.1 - 0.4).collect();

        for (q_dt, kv_dt, tol) in [
            (Dtype::F32, Dtype::F32, 3e-3),
            (Dtype::F16, Dtype::F16, 4e-3),
            (Dtype::BF16, Dtype::BF16, 2e-2),
            (Dtype::F32, Dtype::F16, 4e-3),
            (Dtype::F32, Dtype::BF16, 2e-2),
        ] {
            let q = Array::from_slice(&q_vals, &[b, h, tq, d], Device::Gpu).unwrap().try_astype(q_dt).unwrap();
            let k = Array::from_slice(&k_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let v = Array::from_slice(&v_vals, &[b, hkv, tk, d], Device::Gpu).unwrap().try_astype(kv_dt).unwrap();
            let rt = Array::from_slice(&rt_vals, &[b, h, tq, extent + 1], Device::Gpu).unwrap();

            let fast1 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, 0, extent).unwrap();
            let fast2 = try_fast_rel_sink_attention(&q, &k, &v, &rt, tk, offset, 0, extent).unwrap();
            assert_eq!(
                fast1.to_bits().unwrap(),
                fast2.to_bits().unwrap(),
                "HeadGrouped non-deterministic GPU bits G={g_ratio} D={d} Tk={tk} ext={extent} {q_dt:?}/{kv_dt:?}"
            );
            let fast = fast1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let exact = try_rel_sink_attention(&q, &k, &v, &rt, tk, offset, 0, extent)
                .unwrap()
                .try_astype(Dtype::F32)
                .unwrap()
                .to_vec()
                .unwrap();
            check_close(
                &fast,
                &exact,
                tol,
                tol,
                &format!("HeadGrouped G={g_ratio} D={d} Tk={tk} ext={extent} {q_dt:?}/{kv_dt:?}"),
            );
        }
    }
}
