#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Fix-packet regression & contract parity suite for Slice 1 (`ssd-offload-ple-store`):
//! - 2-thread concurrent `&PleTable` `submit_step`/`finish`/`gather` across differing `Dtype`s
//!   + `StreamedPleStore::submit_step` `dt`-change `BatchAlreadyInFlight` guard.
//! - `PlePrefetchPool::finish_step` output shape mismatch & `b * t` overflow rejection without panic.
//! - `NVFP4` 1-ULP scale associativity (`d=0x3f, kv=3, sc=0x3f90_0019 -> 0x404a_8022`) + missing `.scale` refusal.
//! - Special-float (`±0.0`, `±Inf`, subnormals, canonical & non-canonical `NaN` payloads), `B = 2`,
//!   and `S >= 32` (`S = 37`) `streamed == resident == Gpu == Cpu` 0-ULP `to_bits()` parity.
//! - Scaled `F8_E4M3` 2-tensor absent split, backbone `.scale` inheritance/validation, PLE vs Engram
//!   stem separation, unconsumed `--ple`/`--engram` refusals, `quantize --ple-only` planner
//!   (`fallback`, `MXFP4MoE`, overrides, quantised-input refusal), and `"null"` `config.json` non-panic.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::gguf::{GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_quantize::{PlanOverrides, QuantType, QuantizeOptions, quantize_gguf};
use rustymetal::gguf_write::{GgufWriter, PleExportMode, TensorSpec};
use rustymetal::hf_to_gguf::{Conversion, ConvertOptions};
use rustymetal::offload::{OffloadOptions, OffloadWeightFormat};
use rustymetal::ple_store::{
    MemoryBlob, PlePrefetchPool, PleRowCache2Q, PleTensorDescriptor,
    StreamedPleStore, TableBinding, descriptor_from_gguf, resolve_external_overrides,
    validate_absent_ple_split, validate_ple_scale,
};
use rustymetal::qwen4::{PleConfig, PleTable};
use rustymetal::{Device, Dtype, Error, GgufFormat};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use tmp_path::TmpPath;

fn write_gguf(path: &Path, md: &[(String, Value)], tensors: &[(&str, GgmlType, Vec<usize>, Vec<u8>)]) {
    let specs = tensors
        .iter()
        .map(|(n, ty, dims, _)| TensorSpec { name: (*n).into(), ty: *ty, dims: dims.clone() })
        .collect();
    let mut w = GgufWriter::new(File::create(path).unwrap(), md, specs).unwrap();
    for (_, _, _, data) in tensors {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn concurrent_streamed_ple_table_submit_finish_and_gather_across_dtypes() {
    let dir = TmpPath::dir("rustymetal-ple-conc", "race");
    let (rows, cols) = (32usize, 32usize);
    let mut raw = Vec::with_capacity(rows * 34);
    // Varied signed, non-unit F16 scales (+0.5, -1.5, +2.5, -0.25, +1.75, -3.25) and signed i8 quants
    // so scale-application or sign-extension bugs cannot hide behind scale == 1.0 or positive-only bytes.
    let f16_scales: [u16; 6] = [0x3800, 0xbe00, 0x4100, 0xb400, 0x3f00, 0xc280];
    for r in 0..rows {
        let scale_bits = f16_scales[r % f16_scales.len()];
        raw.extend_from_slice(&scale_bits.to_le_bytes());
        for c in 0..32 {
            let q: i8 = (((r * 29 + c * 17) % 255) as i16 - 127) as i8;
            raw.push(q as u8);
        }
    }
    let p = dir.join("ple_q8.gguf");
    write_gguf(
        &p,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("per_layer_token_embd.weight", GgmlType::Q8_0, vec![cols, rows], raw)],
    );
    let g = Gguf::open(&p, Device::Cpu).unwrap();
    let desc = descriptor_from_gguf(&g, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
    let resident =
        PleTable::from_mapped_file(&desc.shard_path, desc.data_offset as usize, rows, cols, GgmlType::Q8_0, None)
            .unwrap();
    // Small 4-row cache forces constant evictions + dtype switches across concurrent threads.
    let streamed = PleTable::from_streamed_descriptor(desc.clone(), 4 * cols * 4, Dtype::F32, u64::MAX).unwrap();
    let pc = PleConfig {
        layer: 0,
        ngram_size: 3,
        heads_per_ngram: 1,
        head_dim: cols,
        conv_kernel: 1,
        eos_token_id: 3,
        layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb],
        head_offsets: vec![0, 16],
        head_vocab_sizes: vec![16, 16],
    };

    // 1. Direct `StreamedPleStore`: calling `submit_step` with a DIFFERENT `dt` while a batch is in
    //    flight MUST return `BatchAlreadyInFlight` without cancelling/wiping the in-flight batch!
    {
        let mut descs = BTreeMap::new();
        descs.insert(0, desc);
        let mut store = StreamedPleStore::open(descs, 4096, Dtype::F32, u64::MAX).unwrap();
        store.submit_step(&[(0, Some(2)), (0, Some(19))], 1, 1, 2 * cols, Dtype::F32).unwrap();
        let err = store.submit_step(&[(0, Some(5)), (0, Some(21))], 1, 1, 2 * cols, Dtype::BF16).unwrap_err();
        assert!(
            err.to_string().contains("offload: prefetch batch already in flight"),
            "expected BatchAlreadyInFlight on dt mismatch, got: {err}"
        );
        // First batch must still finish intact in F32!
        let out = store.finish_step(Device::Cpu).unwrap();
        assert_eq!(out.dtype(), Dtype::F32);
        assert_eq!(out.shape(), &[1, 1, 2 * cols]);
    }

    // 2. 2-thread concurrent `&PleTable` stress across differing `Dtype`s (`F32`, `F16`, `BF16`):
    //    Thread A holds `PleStepTicket` across simulated layer work before `finish`, while Thread B
    //    interleaves `submit_step`+`finish`, `gather`, and early ticket `Drop` (cancellation).
    std::thread::scope(|s| {
        let t_a = s.spawn(|| {
            let dts = [Dtype::F32, Dtype::BF16, Dtype::F16];
            for step in 0..48u32 {
                let dt = dts[(step as usize) % 3];
                let toks = [step % 15, (step * 3 + 1) % 15, 3, (step * 7 + 2) % 15];
                let tkt = streamed.submit_step(&[1], &toks, 1, &pc, dt).unwrap().expect("streamed ticket");
                std::thread::yield_now();
                if step % 11 == 5 {
                    drop(tkt); // exercises early-error Drop cancellation under contention
                    continue;
                }
                let got = tkt.finish(Device::Gpu).unwrap().to_bits().unwrap();
                let want = resident.gather(&[1], &toks, 1, &pc, dt, Device::Cpu).unwrap().to_bits().unwrap();
                assert_eq!(got, want, "thread A step {step} ({dt:?}) diverged");
            }
        });
        let t_b = s.spawn(|| {
            let dts = [Dtype::F16, Dtype::F32, Dtype::BF16];
            for step in 0..48u32 {
                let dt = dts[(step as usize) % 3];
                let toks = [(step * 5 + 4) % 15, 3, (step + 9) % 15];
                let got = if step % 2 == 0 {
                    streamed.gather(&[2], &toks, 1, &pc, dt, Device::Gpu).unwrap().to_bits().unwrap()
                } else {
                    let tkt = streamed.submit_step(&[2], &toks, 1, &pc, dt).unwrap().unwrap();
                    std::thread::yield_now();
                    tkt.finish(Device::Cpu).unwrap().to_bits().unwrap()
                };
                let want = resident.gather(&[2], &toks, 1, &pc, dt, Device::Cpu).unwrap().to_bits().unwrap();
                assert_eq!(got, want, "thread B step {step} ({dt:?}) diverged");
            }
        });
        t_a.join().unwrap();
        t_b.join().unwrap();
    });
}

#[test]
fn finish_step_rejects_mismatched_output_shape_and_bt_overflow_without_panicking() {
    let raw: Vec<u8> = (0..16u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let desc = PleTensorDescriptor {
        table_id: 0,
        tensor_name: "per_layer_token_embd.weight".into(),
        shard_path: "/tmp/mem.gguf".into(),
        data_offset: 0,
        rows: 4,
        cols: 4,
        row_bytes: 16,
        format: OffloadWeightFormat::Dense(Dtype::F32),
        scale: None,
        has_scale_tensor: false,
    };
    let mut tables = BTreeMap::new();
    tables.insert(
        0,
        TableBinding { desc: desc.clone(), blob: Arc::new(MemoryBlob::new(raw.clone(), "mem")) },
    );
    let mut pool = PlePrefetchPool::new().unwrap();
    let mut cache = PleRowCache2Q::new(4096, Dtype::F32).unwrap();

    // Planned 2 * 4 = 8 elements, but caller passes shape `[1, 1, 4]` (4) or `[1, 3, 4]` (12) -> clean Err, no panic.
    for bad_shape in [&[1usize, 1, 4][..], &[1, 3, 4][..]] {
        pool.submit_step(&tables, &cache, &[(0, Some(0)), (0, Some(1))], 2, 4).unwrap();
        let err: Error = pool.finish_step(&mut cache, bad_shape, Device::Cpu).unwrap_err().into();
        assert!(matches!(err, Error::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
    }

    // `StreamedPleStore::submit_step` checked `b.checked_mul(t)` overflow -> clean Format error, no panic.
    let dir = TmpPath::dir("rustymetal-ple-bt", "ovf");
    let p = dir.join("tiny.bin");
    std::fs::write(&p, &raw).unwrap();
    let mut descs = BTreeMap::new();
    descs.insert(0, PleTensorDescriptor { shard_path: p, ..desc });
    let mut store = StreamedPleStore::open(descs, 4096, Dtype::F32, u64::MAX).unwrap();
    let err = store.submit_step(&[(0, Some(0))], usize::MAX, 2, 4, Dtype::F32).unwrap_err();
    assert!(err.to_string().contains("offload: ple_store overflow"), "got: {err}");
}

#[test]
fn nvfp4_lookup_decode_matches_reference_scale_associativity_and_refuses_missing_scale() {
    // Counterexample from rmx-quant: `d = 0x3f` (ue4m3 = 0.9375), `kv = 3`, `sc = 0x3f90_0019`.
    // Contract `mul(3.0, mul(0.9375, sc))` = `0x404a_8022` (post-multiplying `mul(mul(3.0, 0.9375), sc)` gave `0x404a_8023`).
    let cols = 64usize; // 1 NVFP4 block = 64 elements in 36 bytes
    let mut blk = [0u8; 36];
    blk[0] = 0x3f; // sub-block 0 UE4M3 scale
    blk[4] = 0x03; // element 0 low nibble = 3 -> KVALUES_MXFP4[3] = 3
    let sc = f32::from_bits(0x3f90_0019);

    let mut decoded = [0.0f32; 64];
    OffloadWeightFormat::Gguf(GgufFormat::NVFP4)
        .decode_row_f32(&mut decoded, &blk, Some(sc))
        .unwrap();
    assert_eq!(
        decoded[0].to_bits(),
        0x404a_8022,
        "NVFP4 scale associativity mismatch: got {:#010x}",
        decoded[0].to_bits()
    );
    // Missing scale on NVFP4 row decode fails closed.
    assert!(matches!(
        OffloadWeightFormat::Gguf(GgufFormat::NVFP4).decode_row_f32(&mut decoded, &blk, None),
        Err(Error::Unsupported(_))
    ));

    // Both `validate_ple_scale` and `PleTable::from_mapped_file` refuse an NVFP4 table without `.scale`,
    // and both Rung 0 and Rung 1 match `0x404a_8022` when `.scale` is present.
    let dir = TmpPath::dir("rustymetal-ple-nvfp4", "scale");
    let p_unscaled = dir.join("nvfp4_noscale.gguf");
    write_gguf(
        &p_unscaled,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("per_layer_token_embd.weight", GgmlType::NVFP4, vec![cols, 2], [blk.as_slice(), blk.as_slice()].concat())],
    );
    let g_un = Gguf::open(&p_unscaled, Device::Cpu).unwrap();
    assert!(matches!(
        validate_ple_scale(&g_un, "per_layer_token_embd.scale", GgmlType::NVFP4),
        Err(Error::Unsupported(_))
    ));
    let un_off = g_un.header().data_start + g_un.info("per_layer_token_embd.weight").unwrap().offset;
    assert!(matches!(
        PleTable::from_mapped_file(&p_unscaled, un_off, 2, cols, GgmlType::NVFP4, None),
        Err(Error::Unsupported(_))
    ));

    let p_scaled = dir.join("nvfp4_scaled.gguf");
    write_gguf(
        &p_scaled,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[
            ("per_layer_token_embd.weight", GgmlType::NVFP4, vec![cols, 2], [blk.as_slice(), blk.as_slice()].concat()),
            ("per_layer_token_embd.scale", GgmlType::F32, vec![1], sc.to_le_bytes().to_vec()),
        ],
    );
    let g_sc = Gguf::open(&p_scaled, Device::Cpu).unwrap();
    let desc = descriptor_from_gguf(&g_sc, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
    let pc = PleConfig {
        layer: 0,
        ngram_size: 2,
        heads_per_ngram: 1,
        head_dim: cols,
        conv_kernel: 1,
        eos_token_id: 0,
        layer_multipliers: vec![1, 3],
        head_offsets: vec![0],
        head_vocab_sizes: vec![2],
    };
    let r0 = PleTable::from_mapped_file(&desc.shard_path, desc.data_offset as usize, 2, cols, GgmlType::NVFP4, desc.scale)
        .unwrap()
        .gather(&[], &[0], 1, &pc, Dtype::F32, Device::Gpu)
        .unwrap()
        .to_bits()
        .unwrap();
    let r1 = PleTable::from_streamed_descriptor(desc, 4096, Dtype::F32, u64::MAX)
        .unwrap()
        .gather(&[], &[0], 1, &pc, Dtype::F32, Device::Gpu)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(r0[0], 0x404a_8022);
    assert_eq!(r0, r1);
}

#[test]
fn special_floats_nan_payloads_batch2_and_long_prefill_0ulp_parity() {
    let dir = TmpPath::dir("rustymetal-ple-special", "matrix");
    let (rows, cols) = (8usize, 16usize);
    let pc = PleConfig {
        layer: 0,
        ngram_size: 3,
        heads_per_ngram: 1,
        head_dim: cols,
        conv_kernel: 2,
        eos_token_id: 3,
        layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb],
        head_offsets: vec![0, 4],
        head_vocab_sizes: vec![4, 4],
    };

    // 16 special values per row: +0.0, -0.0, +Inf, -Inf, subnormals, normals, canonical NaN, non-canonical NaNs.
    let f32_special_bits: [u32; 16] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x7f80_0000, // +Inf
        0xff80_0000, // -Inf
        0x0000_0001, // min +subnormal (2^-149)
        0x8000_0001, // min -subnormal
        0x0008_0000, // 2^-130 subnormal
        0x8008_0000, // -2^-130 subnormal
        0x3f80_0000, // +1.0
        0xbf80_0000, // -1.0
        0x7fc0_0000, // canonical NaN
        0x7fc0_1234, // non-canonical +qNaN payload
        0xffc0_4321, // non-canonical -qNaN payload
        0x7f80_0001, // sNaN payload
        0x477f_e000, // 65504.0 (max F16 normal)
        0x3380_0000, // 2^-24 (F16 subnormal)
    ];
    let f16_special_bits: [u16; 16] = [
        0x0000, 0x8000, 0x7c00, 0xfc00, 0x0001, 0x8001, 0x03ff, 0x83ff,
        0x3c00, 0xbc00, 0x7e00, 0x7e11, 0xfe22, 0x7c01, 0x7bff, 0x0400,
    ];
    let bf16_special_bits: [u16; 16] = [
        0x0000, 0x8000, 0x7f80, 0xff80, 0x0001, 0x8001, 0x007f, 0x807f,
        0x3f80, 0xbf80, 0x7fc0, 0x7fc1, 0xffc2, 0x7f81, 0x7f7f, 0x0080,
    ];
    let f8_special_bytes: [u8; 16] = [
        0x00, 0x80, 0x01, 0x81, 0x07, 0x87, 0x08, 0x88,
        0x38, 0xb8, 0x7e, 0xfe, 0x7f, 0xff, 0x40, 0xc0,
    ];

    let rep_rows = |row_bytes: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * row_bytes.len());
        for r in 0..rows {
            // Rotate per row so different hashed rows carry distinct special values.
            let elem = row_bytes.len() / cols;
            let shift = (r * 3 % cols) * elem;
            out.extend_from_slice(&row_bytes[shift..]);
            out.extend_from_slice(&row_bytes[..shift]);
        }
        out
    };

    let cases: [(&str, GgmlType, Vec<u8>); 4] = [
        ("f32", GgmlType::F32, rep_rows(&f32_special_bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>())),
        ("f16", GgmlType::F16, rep_rows(&f16_special_bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>())),
        ("bf16", GgmlType::BF16, rep_rows(&bf16_special_bits.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<_>>())),
        ("f8_e4m3", GgmlType::F8_E4M3, rep_rows(&f8_special_bytes)),
    ];

    let batch2_toks = [1u32, 3, 5, 7, 2, 4, 3, 6]; // B = 2, T = 4
    let long_prefill: Vec<u32> = (0..37u32).map(|i| (i * 5 + 1) % 16).collect(); // S = 37 >= 32

    for (tag, ty, raw) in &cases {
        let p = dir.join(format!("special_{tag}.gguf"));
        write_gguf(
            &p,
            &[("general.architecture".into(), Value::String("qwen4exp".into()))],
            &[("per_layer_token_embd.weight", *ty, vec![cols, rows], raw.clone())],
        );
        let g = Gguf::open(&p, Device::Cpu).unwrap();
        let desc = descriptor_from_gguf(&g, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
        let resident =
            PleTable::from_mapped_file(&desc.shard_path, desc.data_offset as usize, rows, cols, *ty, desc.scale)
                .unwrap();

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            // 2-row cache cap forces misses + promotions + evictions across B=2 and S=37.
            let streamed = PleTable::from_streamed_descriptor(desc.clone(), 2 * cols * dt.size(), dt, u64::MAX).unwrap();

            for (label, prev, toks, b) in [
                ("b2", &[][..], &batch2_toks[..], 2usize),
                ("s37", &[2u32, 3][..], &long_prefill[..], 1usize),
            ] {
                let r_cpu = resident.gather(prev, toks, b, &pc, dt, Device::Cpu).unwrap().to_bits().unwrap();
                let r_gpu = resident.gather(prev, toks, b, &pc, dt, Device::Gpu).unwrap().to_bits().unwrap();
                let s_cpu = streamed.gather(prev, toks, b, &pc, dt, Device::Cpu).unwrap().to_bits().unwrap();
                let s_gpu = streamed.gather(prev, toks, b, &pc, dt, Device::Gpu).unwrap().to_bits().unwrap();
                assert_eq!(r_gpu, r_cpu, "{tag} {dt:?} {label}: resident GPU != CPU");
                assert_eq!(s_cpu, r_cpu, "{tag} {dt:?} {label}: streamed CPU != resident 0-ULP");
                assert_eq!(s_gpu, r_gpu, "{tag} {dt:?} {label}: streamed GPU != resident 0-ULP");
                if dt == Dtype::F32 {
                    // Every NaN in F32 output must be canonical 0x7fc0_0000 on both Rung 0 and Rung 1!
                    for &w in &s_gpu {
                        if f32::from_bits(w).is_nan() {
                            assert_eq!(w, 0x7fc0_0000, "{tag}: non-canonical NaN {w:#010x} leaked");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn external_shard_validation_split_scale_inheritance_and_unconsumed_override_refusals() {
    let dir = TmpPath::dir("rustymetal-ple-ext", "val");
    let ple_p = dir.join("ple.gguf");
    let eng_p = dir.join("eng.gguf");
    write_gguf(
        &ple_p,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("per_layer_token_embd.weight", GgmlType::F8_E4M3, vec![16, 4], vec![0x38u8; 64])],
    );
    write_gguf(
        &eng_p,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("engram.token_embd.weight", GgmlType::F8_E4M3, vec![16, 4], vec![0x38u8; 64])],
    );

    // 1. Stem separation: `--ple` rejects an Engram-only shard, and `--engram` rejects a PLE-only shard.
    let mut off_bad_ple = OffloadOptions::default();
    off_bad_ple.push_ple_shard(eng_p.clone());
    assert!(
        resolve_external_overrides(&off_bad_ple, None)
            .unwrap_err()
            .to_string()
            .contains("offload: --ple shard has no per_layer_token_embd.weight")
    );
    let mut off_bad_eng = OffloadOptions::default();
    off_bad_eng.push_engram_shard(ple_p.clone());
    assert!(
        resolve_external_overrides(&off_bad_eng, None)
            .unwrap_err()
            .to_string()
            .contains("offload: --engram shard has no engram.token_embd.weight")
    );

    // 2. Scaled `F8_E4M3` 2-tensor absent split (`has_scale_tensor == true` -> `ov == 2`).
    let ple_f8_scaled = dir.join("ple_f8_scaled.gguf");
    write_gguf(
        &ple_f8_scaled,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[
            ("per_layer_token_embd.weight", GgmlType::F8_E4M3, vec![16, 4], vec![0x38u8; 64]),
            ("per_layer_token_embd.scale", GgmlType::F32, vec![1], 0.5f32.to_le_bytes().to_vec()),
        ],
    );
    let mut off_f8 = OffloadOptions::default();
    off_f8.push_ple_shard(ple_f8_scaled);
    let ov_f8 = resolve_external_overrides(&off_f8, None).unwrap();
    assert!(ov_f8[&0].has_scale_tensor);
    // Found 10 non-PLE tensors in Shard 1, `split.tensors.count = 12` (2 absent PLE+scale tensors) -> valid!
    let dummy_found: Vec<_> = (0..10)
        .map(|i| rustymetal::gguf::TensorInfo {
            name: format!("blk.{i}.w"),
            ty: GgmlType::F32,
            dims: vec![4],
            offset: 0,
            nbytes: 16,
        })
        .collect();
    validate_absent_ple_split(2, 2, Some(12), &dummy_found, &ov_f8).unwrap();

    // 3. Backbone-only `per_layer_token_embd.scale` validation & inheritance when `--ple` is unscaled.
    let bg_ok_p = dir.join("bg_scale_ok.gguf");
    write_gguf(
        &bg_ok_p,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("per_layer_token_embd.scale", GgmlType::F32, vec![1], 0.25f32.to_le_bytes().to_vec())],
    );
    let bg_ok = Gguf::open(&bg_ok_p, Device::Cpu).unwrap();
    let mut off_unscaled = OffloadOptions::default();
    off_unscaled.push_ple_shard(ple_p);
    let inherited = resolve_external_overrides(&off_unscaled, Some(&bg_ok)).unwrap();
    assert_eq!(inherited[&0].scale, Some(0.25_f32));

    let bg_nan_p = dir.join("bg_scale_nan.gguf");
    write_gguf(
        &bg_nan_p,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("per_layer_token_embd.scale", GgmlType::F32, vec![1], f32::NAN.to_le_bytes().to_vec())],
    );
    let bg_nan = Gguf::open(&bg_nan_p, Device::Cpu).unwrap();
    assert!(
        resolve_external_overrides(&off_unscaled, Some(&bg_nan))
            .unwrap_err()
            .to_string()
            .contains("per_layer_token_embd.scale must be finite F32 [1]")
    );

    // 4. `--engram` override on a model without an Engram loader fails closed in `load_model_with_offload`.
    //    Give `bg_ok` minimal valid `qwen3` metadata so `model_config()` succeeds and hits the `--engram` guard.
    let q3_meta_p = dir.join("q3_meta.gguf");
    write_gguf(
        &q3_meta_p,
        &[
            ("general.architecture".into(), Value::String("qwen3".into())),
            ("qwen3.block_count".into(), Value::U32(1)),
            ("qwen3.context_length".into(), Value::U32(64)),
            ("qwen3.embedding_length".into(), Value::U32(16)),
            ("qwen3.feed_forward_length".into(), Value::U32(32)),
            ("qwen3.attention.head_count".into(), Value::U32(1)),
            ("qwen3.attention.head_count_kv".into(), Value::U32(1)),
            ("qwen3.attention.key_length".into(), Value::U32(16)),
            ("qwen3.attention.value_length".into(), Value::U32(16)),
            ("qwen3.rope.freq_base".into(), Value::F32(10000.0)),
            ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ],
        &[("token_embd.weight", GgmlType::F32, vec![16, 4], vec![0u8; 256])],
    );
    let g_q3 = Gguf::open(&q3_meta_p, Device::Cpu).unwrap();
    let mut off_eng_ok = OffloadOptions::default();
    off_eng_ok.push_engram_shard(eng_p);
    let err_eng = match g_q3.load_model_with_offload(GgufLoadOptions::default(), &off_eng_ok) {
        Err(e) => e,
        Ok(_) => panic!("expected --engram refusal"),
    };
    assert!(err_eng.to_string().contains("offload: --engram requires an Engram model"), "got: {err_eng}");

    // 5. Unoverridden PLE sibling (`blk.2.per_layer_token_embd.weight`, `table_id = 2`) is NOT skipped
    //    when `--ple` only overrides `table_id = 0`.
    let s1_p = dir.join("unovr-00001-of-00002.gguf");
    let s2_p = dir.join("unovr-00002-of-00002.gguf");
    write_gguf(
        &s1_p,
        &[
            ("general.architecture".into(), Value::String("qwen4exp".into())),
            ("split.no".into(), Value::U32(0)),
            ("split.count".into(), Value::U32(2)),
            ("split.tensors.count".into(), Value::U32(2)),
        ],
        &[("token_embd.weight", GgmlType::F32, vec![16, 4], vec![0u8; 256])],
    );
    write_gguf(
        &s2_p,
        &[
            ("split.no".into(), Value::U32(1)),
            ("split.count".into(), Value::U32(2)),
            ("split.tensors.count".into(), Value::U32(2)),
        ],
        &[("blk.2.per_layer_token_embd.weight", GgmlType::F8_E4M3, vec![16, 4], vec![0x38u8; 64])],
    );
    let g_unovr = Gguf::open_with_offload(&s1_p, Device::Cpu, &off_unscaled).unwrap();
    assert!(
        g_unovr.info("blk.2.per_layer_token_embd.weight").is_some(),
        "unoverridden table_id=2 PLE sibling must not be skipped"
    );
}

#[test]
fn quantize_ple_only_fallback_mxfp4_overrides_and_null_config_json() {
    let dir = TmpPath::dir("rustymetal-ple-quant", "plan");
    // 1. `head_dim = 32` (`32 % 256 != 0`) dense F32 PLE sidecar:
    //    - `Q4KM` falls back `Q4_K -> Q5_0`
    //    - `Q6K` falls back `Q6_K -> Q8_0`
    //    - `MXFP4MoE` maps 2-D table -> `Q8_0`
    //    - `--token-embedding-type q4_0` overrides to `Q4_0`
    let src_p = dir.join("ple_f32.gguf");
    let vals: Vec<u8> = (0..4 * 32).flat_map(|i| ((i as f32 - 64.0) * 0.05).to_le_bytes()).collect();
    write_gguf(
        &src_p,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        &[("per_layer_token_embd.weight", GgmlType::F32, vec![32, 4], vals)],
    );
    let ple_opts = QuantizeOptions { ple_export: PleExportMode::PleOnly, threads: 1, ..Default::default() };

    for (tag, qt, expected_ty) in [
        ("q4km_fb", QuantType::Q4KM, GgmlType::Q5_0),
        ("q6k_fb", QuantType::Q6K, GgmlType::Q8_0),
        ("mxfp4_2d", QuantType::MXFP4MoE, GgmlType::Q8_0),
    ] {
        let out_p = dir.join(format!("out_{tag}.gguf"));
        let rep = quantize_gguf(&src_p, &out_p, qt, &ple_opts).unwrap();
        assert_eq!(rep.len(), 1);
        assert_eq!(rep[0].to, expected_ty, "{tag}: unexpected target type {:?}", rep[0].to);
    }

    let ov_tok = PlanOverrides {
        token_embedding_type: Some(GgmlType::Q4_0),
        ..Default::default()
    };
    let rep_ov = quantize_gguf(
        &src_p,
        &dir.join("out_tok_ov.gguf"),
        QuantType::Q8_0,
        &QuantizeOptions { overrides: ov_tok, ..ple_opts.clone() },
    )
    .unwrap();
    assert_eq!(rep_ov[0].to, GgmlType::Q4_0);

    let mut ov_tt = PlanOverrides::default();
    ov_tt.push_tensor_type("per_layer_token_embd=q8_0").unwrap();
    let rep_tt = quantize_gguf(
        &src_p,
        &dir.join("out_tt_ov.gguf"),
        QuantType::Q4_0,
        &QuantizeOptions { overrides: ov_tt, ..ple_opts.clone() },
    )
    .unwrap();
    assert_eq!(rep_tt[0].to, GgmlType::Q8_0);

    // Already-quantised Q8_0 input under `quantize --ple-only` returns clean `Error::Unsupported` (never `Error::Internal`).
    let err_q = quantize_gguf(&dir.join("out_q6k_fb.gguf"), &dir.join("re_q.gguf"), QuantType::Q4_0, &ple_opts).unwrap_err();
    assert!(
        matches!(err_q, Error::Unsupported(ref m) if m.contains("dense F32/F16/BF16 input is required")),
        "expected Error::Unsupported on quantised input, got {err_q:?}"
    );

    // 2. Literal `"null"` in `config.json` returns `Error::Format`, never an `unreachable!()` panic.
    let null_dir = dir.join("hf_null_cfg");
    std::fs::create_dir_all(&null_dir).unwrap();
    std::fs::write(null_dir.join("config.json"), "null").unwrap();
    let res = Conversion::plan(&null_dir, &ConvertOptions::new(GgmlType::F16));
    assert!(matches!(res, Err(Error::Format(_))), "expected Error::Format on null config.json");
}
