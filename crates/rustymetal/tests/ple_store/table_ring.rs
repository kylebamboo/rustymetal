#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use rustymetal::offload::OffloadWeightFormat;
use rustymetal::ple::PleTable;
use rustymetal::ple_store::{
    PleTensorDescriptor, RowKey, RowWords, ShardedRowCache, StreamedPleStore, WTINYLFU_SHARDS,
};
use rustymetal::{Device, Dtype, GgufFormat};
use std::collections::BTreeMap;
use std::fs;

fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn exact_wtinylfu_budget_zero_hot_and_evicting_overlay_parity() {
    // 1. budget_bytes == 0 allocates 0 B on the heap (`shards: Vec::new()`), peek == None.
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let (cache0, alloc_bytes) =
            metal::test_alloc::requested_bytes(|| ShardedRowCache::with_budget_bytes(0, dt).unwrap());
        assert_eq!(alloc_bytes, 0, "budget_bytes == 0 must allocate 0 B for {dt:?}");
        assert_eq!(cache0.shard_count(), 0);
        assert_eq!(cache0.peek(&RowKey { table_id: 0, row_idx: 0 }), None);
    }

    // 2. Verify positive 64-shard cache hits, same-set W-TinyLFU eviction, budget cap, and 0-ULP
    // parity against budget=0 across F32/F16/BF16, CPU + GPU, with WSP damp + overlay_version bumps.
    let path = TmpPath::new("wtinylfu-parity", "table.bin");
    let rows = 512usize;
    let cols = 8usize;
    let mut all_vals = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            // Include rounding-sensitive fractional values (not exact in F16/BF16) so
            // `reference::ops::mul(v, damp)` followed by a single cast to F16/BF16 is tested.
            let base = (((r * 13 + c * 5) as i32) - 500) as f32 * 0.0625_f32;
            let tweak = if c == 0 { 1.0_f32 / 3.0_f32 } else if c == 1 { 1.0_f32 + 1.0_f32 / 2048.0_f32 + 1.0_f32 / 16384.0_f32 } else { 0.0 };
            all_vals.push(base + tweak);
        }
    }
    fs::write(&path, make_f32_bytes(&all_vals)).unwrap();

    let min_budget = ShardedRowCache::min_active_budget_bytes();
    assert!(min_budget > 0);
    // Find 20 row keys mapping to the EXACT SAME (shard, set) to force same-set admission/eviction!
    let probe_cache = ShardedRowCache::with_budget_bytes(min_budget, Dtype::F32).unwrap();
    assert_eq!(probe_cache.shard_count(), WTINYLFU_SHARDS);
    assert_eq!(probe_cache.sets_per_shard(), 1);
    let target_loc = probe_cache.key_location(RowKey { table_id: 0, row_idx: 0 }).unwrap();
    let mut same_set_rows = Vec::new();
    for r in 0..rows as u64 {
        if probe_cache.key_location(RowKey { table_id: 0, row_idx: r }) == Some(target_loc) {
            same_set_rows.push(r);
            if same_set_rows.len() == 20 {
                break;
            }
        }
    }
    // If 512 rows weren't enough for 20 collisions in 64 shards, widen the synthetic file dynamically.
    let (rows, all_vals, same_set_rows) = if same_set_rows.len() < 18 {
        let big_rows = 2048usize;
        let mut big_vals = Vec::with_capacity(big_rows * cols);
        for r in 0..big_rows {
            for c in 0..cols {
                let base = (((r * 13 + c * 5) as i32) - 500) as f32 * 0.0625_f32;
                let tweak = if c == 0 { 1.0_f32 / 3.0_f32 } else if c == 1 { 1.0_f32 + 1.0_f32 / 2048.0_f32 + 1.0_f32 / 16384.0_f32 } else { 0.0 };
                big_vals.push(base + tweak);
            }
        }
        fs::write(&path, make_f32_bytes(&big_vals)).unwrap();
        let mut v = Vec::new();
        for r in 0..big_rows as u64 {
            if probe_cache.key_location(RowKey { table_id: 0, row_idx: r }) == Some(target_loc) {
                v.push(r);
                if v.len() == 20 {
                    break;
                }
            }
        }
        (big_rows, big_vals, v)
    } else {
        (rows, all_vals, same_set_rows)
    };
    assert!(same_set_rows.len() >= 18, "need >= 18 keys in one 16-way set to force eviction");

    let mk_descs = || {
        BTreeMap::from([
            (
                0u16,
                PleTensorDescriptor {
                    table_id: 0,
                    tensor_name: "per_layer_token_embd.weight".into(),
                    shard_path: path.to_path_buf(),
                    data_offset: 0,
                    rows,
                    cols,
                    row_bytes: cols * 4,
                    format: OffloadWeightFormat::Dense(Dtype::F32),
                    scale: None,
                    has_scale_tensor: false,
                },
            ),
            (
                1u16,
                PleTensorDescriptor {
                    table_id: 1,
                    tensor_name: "blk.1.per_layer_token_embd.weight".into(),
                    shard_path: path.to_path_buf(),
                    data_offset: (cols * 4) as u64,
                    rows: rows - 1,
                    cols,
                    row_bytes: cols * 4,
                    format: OffloadWeightFormat::Dense(Dtype::F32),
                    scale: None,
                    has_scale_tensor: false,
                },
            ),
        ])
    };

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let rdt = match dt {
            Dtype::F32 => reference::dtype::Dtype::F32,
            Dtype::F16 => reference::dtype::Dtype::F16,
            Dtype::BF16 => reference::dtype::Dtype::BF16,
            Dtype::U32 => unreachable!(),
        };
        let mut s0 = StreamedPleStore::open(mk_descs(), 0, dt, u64::MAX).unwrap();
        let mut sw = StreamedPleStore::open(mk_descs(), min_budget, dt, u64::MAX).unwrap();

        // Step 1: Fill the 16-way set to a verified full resident baseline first.
        let baseline = &same_set_rows[..16];
        let incoming = &same_set_rows[16..];
        assert!(incoming.len() >= 2, "need >= 2 incoming keys to pressure full 16-way set");
        let base_wave: Vec<(u16, Option<u64>)> = baseline.iter().map(|&r| (0u16, Some(r))).collect();
        s0.submit_step(&base_wave, 1, base_wave.len(), cols, dt).unwrap();
        sw.submit_step(&base_wave, 1, base_wave.len(), cols, dt).unwrap();
        let b0_cpu = s0.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        let bw_gpu = sw.finish_step(Device::Gpu).unwrap().to_bits().unwrap();
        assert_eq!(b0_cpu, bw_gpu, "baseline 16-way fill parity failed for {dt:?}");
        assert!(sw.cache_total_footprint_bytes() <= min_budget);
        assert!(
            baseline.iter().all(|&r| sw.cache_contains(&RowKey { table_id: 0, row_idx: r })),
            "all 16 baseline keys must be resident before eviction pressure for {dt:?}"
        );

        // Step 2: Introduce same-set pressure and prove a previously resident baseline key
        // actually disappeared while an incoming key became resident (true eviction, not refusal).
        let pressure_wave: Vec<(u16, Option<u64>)> = incoming.iter().map(|&r| (0u16, Some(r))).collect();
        s0.submit_step(&pressure_wave, 1, pressure_wave.len(), cols, dt).unwrap();
        sw.submit_step(&pressure_wave, 1, pressure_wave.len(), cols, dt).unwrap();
        let b0_press = s0.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        let bw_press = sw.finish_step(Device::Gpu).unwrap().to_bits().unwrap();
        assert_eq!(b0_press, bw_press, "eviction pressure wave parity failed for {dt:?}");
        assert!(sw.cache_total_footprint_bytes() <= min_budget);

        let evicted_row = baseline
            .iter()
            .copied()
            .find(|&r| !sw.cache_contains(&RowKey { table_id: 0, row_idx: r }))
            .expect("same-set pressure must evict a previously resident baseline key");
        let admitted_incoming = incoming
            .iter()
            .copied()
            .find(|&r| sw.cache_contains(&RowKey { table_id: 0, row_idx: r }))
            .expect("same-set pressure must admit at least one incoming key");
        let resident_count = same_set_rows
            .iter()
            .filter(|&&r| sw.cache_contains(&RowKey { table_id: 0, row_idx: r }))
            .count();
        assert!(resident_count <= 16, "16-way set cannot hold > 16 entries, got {resident_count}");

        // Re-fetch a guaranteed resident hot key + table 1 + None skip!
        let hot = admitted_incoming;
        let step2 = [(0u16, Some(hot)), (1u16, Some(hot.min((rows - 2) as u64))), (0u16, None)];
        let hits_before = sw.cache_hits();
        s0.submit_step(&step2, 1, 3, cols, dt).unwrap();
        sw.submit_step(&step2, 1, 3, cols, dt).unwrap();
        let out0 = s0.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        let outw = sw.finish_step(Device::Gpu).unwrap().to_bits().unwrap();
        assert_eq!(out0, outw, "hot + multi-table + None parity failed for {dt:?}");
        assert!(sw.cache_hits() > hits_before, "expected verified warm hit in W-TinyLFU for {dt:?}");

        // Mid-step apply-and-restore (overlay_version bump with unchanged final damp) on a
        // guaranteed cold (evicted) key: frozen output matches, cold key MUST NOT admit, and
        // cache hits/misses MUST NOT mutate!
        let cold_key = RowKey { table_id: 0, row_idx: evicted_row };
        assert!(!sw.cache_contains(&cold_key), "cold_key must start absent");
        let step3 = [(0u16, Some(hot)), (0u16, Some(evicted_row))];
        s0.submit_step(&step3, 1, 2, cols, dt).unwrap();
        sw.submit_step(&step3, 1, 2, cols, dt).unwrap();
        let undo_a = sw.apply_overlay(0, &[hot], 0.375_f32).unwrap();
        sw.restore_overlay(&undo_a);
        let hits_pre_bump = sw.cache_hits();
        let misses_pre_bump = sw.cache_misses();
        let out0_3 = s0.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        let outw_3 = sw.finish_step(Device::Gpu).unwrap().to_bits().unwrap();
        assert_eq!(out0_3, outw_3, "mid-step apply+restore parity failed for {dt:?}");
        assert!(!sw.cache_contains(&cold_key), "cold_key must remain absent after overlay epoch bump for {dt:?}");
        assert_eq!(sw.cache_hits(), hits_pre_bump, "hits must not mutate on bumped overlay epoch");
        assert_eq!(sw.cache_misses(), misses_pre_bump, "misses must not mutate on bumped overlay epoch");

        // Independent oracle for rounding-sensitive damped row: `reference::ops::mul` then single
        // `reference::dtype::Dtype::store` (zero shared decode/scale/pack code with `ple_store`).
        let damp = 0.375_f32;
        let oracle_damped_hot: Vec<u32> = all_vals[(hot as usize) * cols..(hot as usize + 1) * cols]
            .iter()
            .map(|&v| rdt.store(reference::ops::mul(v, damp)))
            .collect();
        let _ = s0.apply_overlay(0, &[hot], damp).unwrap();
        let _ = sw.apply_overlay(0, &[hot], damp).unwrap();
        let _ = s0.apply_overlay(0, &[evicted_row], 0.0_f32).unwrap();
        let _ = sw.apply_overlay(0, &[evicted_row], 0.0_f32).unwrap();
        // First damped fetch (cold post-invalidation -> admits damped row into W-TinyLFU).
        s0.submit_step(&step3, 2, 1, cols, dt).unwrap();
        sw.submit_step(&step3, 2, 1, cols, dt).unwrap();
        let d0 = s0.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        let dw = sw.finish_step(Device::Gpu).unwrap().to_bits().unwrap();
        assert_eq!(d0, dw, "cold damped + zero-cut parity failed for {dt:?}");
        assert_eq!(&d0[..cols], oracle_damped_hot.as_slice(), "damped budget=0 must match independent reference oracle for {dt:?}");
        assert_eq!(&dw[..cols], oracle_damped_hot.as_slice(), "cold damped W-TinyLFU must match independent reference oracle for {dt:?}");
        assert!(dw[cols..].iter().all(|&b| b == 0), "zero-cut segment must be literal +0.0");
        assert!(
            sw.cache_contains(&RowKey { table_id: 0, row_idx: hot }),
            "damped hot key must admit after first damped fetch for {dt:?}"
        );

        // Second damped fetch on the same hot key (warm W-TinyLFU hit path -> verify hit + oracle parity).
        let hits_before_warm_damp = sw.cache_hits();
        s0.submit_step(&step3, 2, 1, cols, dt).unwrap();
        sw.submit_step(&step3, 2, 1, cols, dt).unwrap();
        let d0_warm = s0.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        let dw_warm = sw.finish_step(Device::Gpu).unwrap().to_bits().unwrap();
        assert_eq!(
            sw.cache_hits(),
            hits_before_warm_damp + 1,
            "second damped fetch must serve hot key via warm W-TinyLFU hit for {dt:?}"
        );
        assert_eq!(d0_warm, dw_warm, "warm damped + zero-cut parity failed for {dt:?}");
        assert_eq!(
            &dw_warm[..cols],
            oracle_damped_hot.as_slice(),
            "warm damped W-TinyLFU hit must match independent reference oracle for {dt:?}"
        );
        assert!(dw_warm[cols..].iter().all(|&b| b == 0), "warm zero-cut segment must be literal +0.0");
    }
}

#[test]
fn e4m3fn_nan_and_ue8m0_fail_closed_daz_parity() {
    // 1. Scalar F8_E4M3 cold + hot gathers: 0x7f and 0xff MUST produce canonical 0x7fc0_0000 NaN!
    let path = TmpPath::new("e4m3fn-nan", "f8.bin");
    let cols = 32usize;
    let mut raw = vec![0x38_u8; 2 * cols]; // 1.0 in E4M3FN
    raw[0] = 0x7f;
    raw[1] = 0xff;
    raw[2] = 0x00;
    raw[3] = 0x80;
    raw[4] = 0x7e; // +448.0
    raw[5] = 0xfe; // -448.0
    fs::write(&path, &raw).unwrap();
    let desc = PleTensorDescriptor {
        table_id: 0,
        tensor_name: "per_layer_token_embd.weight".into(),
        shard_path: path.to_path_buf(),
        data_offset: 0,
        rows: 2,
        cols,
        row_bytes: cols,
        format: OffloadWeightFormat::F8E4M3,
        scale: Some(1.0_f32),
        has_scale_tensor: false,
    };
    let mut store = StreamedPleStore::open(
        BTreeMap::from([(0u16, desc)]),
        ShardedRowCache::min_active_budget_bytes(),
        Dtype::F32,
        u64::MAX,
    )
    .unwrap();
    // Cold gather then hot gather — both must emit canonical NaN 0x7fc0_0000 (never 0.0!).
    for pass in 0..2 {
        store.submit_step(&[(0, Some(0))], 1, 1, cols, Dtype::F32).unwrap();
        let bits = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
        assert_eq!(bits[0], reference::fp::CANONICAL_NAN_F32, "0x7f pass {pass}");
        assert_eq!(bits[1], reference::fp::CANONICAL_NAN_F32, "0xff pass {pass}");
        assert_eq!(bits[2], 0.0_f32.to_bits(), "+0.0 pass {pass}");
        assert_eq!(bits[3], (-0.0_f32).to_bits(), "-0.0 pass {pass}");
        assert_eq!(bits[4], 448.0_f32.to_bits(), "+448 pass {pass}");
        assert_eq!(bits[5], (-448.0_f32).to_bits(), "-448 pass {pass}");
    }
    assert!(store.cache_hits() >= 1);

    // 2. MXFP8 UE8M0 fail-closed 0xff, reserved weight 0x7f/0xff refusal, and DAZ-safe byte 0/1 parity!
    assert_eq!(reference::mxfp8::decode_ue8m0(0xff), Err("UE8M0 NaN scale 0xff"));
    let mut w_ok = [0x38_u8; 32]; // 1.0
    w_ok[0] = 0x40; // 2.0 in E4M3FN -> 2.0 * 2^-127 = 2^-126 (NORMAL f32 0x0080_0000, proves no DAZ!)
    w_ok[1] = 0x38; // 1.0 * 2^-127 = 2^-127 (subnormal f32 0x0040_0000)
    w_ok[2] = 0x01; // smallest E4M3FN subnormal 2^-9
    assert_eq!(
        reference::mxfp8::decode_mxfp8_block32(&w_ok, 0xff),
        Err("UE8M0 NaN scale 0xff")
    );
    let mut w_nan = w_ok;
    w_nan[5] = 0x7f;
    assert_eq!(
        reference::mxfp8::decode_mxfp8_block32(&w_nan, 127),
        Err("E4M3FN NaN weight byte")
    );
    w_nan[5] = 0xff;
    assert_eq!(
        reference::mxfp8::decode_mxfp8_block32(&w_nan, 127),
        Err("E4M3FN NaN weight byte")
    );

    // Exponent byte 0 (2^-127 subnormal scale) vs byte 1 (2^-126 normal scale) vs byte 127 (1.0).
    let b0 = reference::mxfp8::decode_mxfp8_block32(&w_ok, 0).unwrap();
    assert_eq!(b0[0].to_bits(), 0x0080_0000, "2.0 * 2^-127 must be normal 2^-126 (not DAZ 0.0)");
    assert_eq!(b0[1].to_bits(), 0x0040_0000, "1.0 * 2^-127 must preserve subnormal before store");
    let b1 = reference::mxfp8::decode_mxfp8_block32(&w_ok, 1).unwrap();
    assert_eq!(b1[0].to_bits(), 0x0100_0000, "2.0 * 2^-126 == 2^-125");
    assert_eq!(b1[1].to_bits(), 0x0080_0000, "1.0 * 2^-126 == 2^-126");
    let b127 = reference::mxfp8::decode_mxfp8_block32(&w_ok, 127).unwrap();
    assert_eq!(b127[0], 2.0_f32);
    assert_eq!(b127[1], 1.0_f32);
}

#[test]
fn streamed_gguf_all_formats_match_resident_words() {
    assert_eq!(GgufFormat::ALL.len(), 26);
    let cols = 256usize;
    let rows = 2usize;

    for fmt in GgufFormat::ALL {
        let off_fmt = OffloadWeightFormat::Gguf(fmt);
        let ggml_ty = off_fmt.ggml_type();
        let row_bytes = off_fmt.row_bytes(cols).unwrap();
        let mut raw = vec![0_u8; rows * row_bytes];
        // Populate deterministic nonzero finite block bytes (using small safe finite F16 scale 0x3800 = 0.5).
        let blk_bytes = fmt.block_bytes();
        let n_blks = (rows * row_bytes) / blk_bytes;
        for bi in 0..n_blks {
            let blk = &mut raw[bi * blk_bytes..(bi + 1) * blk_bytes];
            for (j, byte) in blk.iter_mut().enumerate() {
                *byte = (((bi * 19 + j * 7 + 3) % 127) + 1) as u8;
            }
            // Keep leading 2-byte F16 scale headers finite for standard block formats (avoid NaN/Inf).
            if blk_bytes >= 2 && !matches!(fmt, GgufFormat::MXFP4 | GgufFormat::NVFP4 | GgufFormat::Q1_0 | GgufFormat::Q2_0 | GgufFormat::PTQ1_0) {
                blk[0] = 0x00;
                blk[1] = 0x38; // 0.5 in F16
                if blk_bytes >= 4 && matches!(fmt, GgufFormat::Q4_1 | GgufFormat::Q5_1 | GgufFormat::Q4K | GgufFormat::Q5K) {
                    blk[2] = 0x00;
                    blk[3] = 0x34; // 0.25 in F16
                }
            }
            if matches!(fmt, GgufFormat::Q6K) {
                blk[blk_bytes - 2] = 0x00;
                blk[blk_bytes - 1] = 0x38;
            }
            if matches!(fmt, GgufFormat::Q3K) {
                blk[blk_bytes - 2] = 0x00;
                blk[blk_bytes - 1] = 0x38;
            }
            if matches!(fmt, GgufFormat::TQ1_0 | GgufFormat::TQ2_0) {
                blk[blk_bytes - 2] = 0x00;
                blk[blk_bytes - 1] = 0x38;
            }
            if matches!(fmt, GgufFormat::MXFP4) {
                blk[0] = 127; // E8M0 scale = 1.0
            }
            if matches!(fmt, GgufFormat::NVFP4) {
                for s in 0..4 {
                    blk[s * 9] = 0x38; // UE4M3 finite scale
                }
            }
            if matches!(fmt, GgufFormat::Q1_0 | GgufFormat::Q2_0 | GgufFormat::PTQ1_0) {
                blk[0] = 0x00;
                blk[1] = 0x38;
            }
        }

        let path = TmpPath::new("gguf-all26", &format!("{}.bin", fmt.name()));
        fs::write(&path, &raw).unwrap();
        let scale = if fmt == GgufFormat::NVFP4 { Some(0.5_f32) } else { None };
        let resident = PleTable::from_mapped_file(&path, 0, rows, cols, ggml_ty, scale).unwrap();
        let desc = PleTensorDescriptor {
            table_id: 0,
            tensor_name: "per_layer_token_embd.weight".into(),
            shard_path: path.to_path_buf(),
            data_offset: 0,
            rows,
            cols,
            row_bytes,
            format: off_fmt,
            scale,
            has_scale_tensor: scale.is_some(),
        };
        let mut streamed = StreamedPleStore::open(
            BTreeMap::from([(0u16, desc)]),
            ShardedRowCache::min_active_budget_bytes(),
            Dtype::F32,
            u64::MAX,
        )
        .unwrap();

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let res_bits = resident
                .gather_rows_opt(&[Some(0), Some(1)], dt, Device::Cpu)
                .unwrap()
                .to_bits()
                .unwrap();
            streamed
                .submit_step(&[(0, Some(0)), (0, Some(1))], 1, 2, cols, dt)
                .unwrap();
            let str_bits = streamed.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
            assert_eq!(res_bits, str_bits, "format {:?} mismatch on {dt:?}", fmt);
            assert!(str_bits.iter().any(|&b| b != 0), "format {:?} fixture unexpectedly all-zero", fmt);
        }
    }

    // Also pin NVFP4 missing-scale refusal string.
    let mut dst = vec![0.0_f32; 64];
    let raw_nvfp4 = vec![0_u8; OffloadWeightFormat::Gguf(GgufFormat::NVFP4).row_bytes(64).unwrap()];
    let err = OffloadWeightFormat::Gguf(GgufFormat::NVFP4)
        .decode_row_f32(&mut dst, &raw_nvfp4, None)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("GGUF NVFP4 PLE/Engram row decode requires a finite F32 [1] .scale tensor"),
        "unexpected NVFP4 error: {err}"
    );
    let _ = RowWords::from_f32_slice(&[1.0_f32], Dtype::F32).unwrap();
}
