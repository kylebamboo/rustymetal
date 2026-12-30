#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Slice 1 `ple_store` integration, fault-injection, `F_NOCACHE`, `F8_E4M3`, split-shard, export,
//! and 0-ULP `F32`/`F16`/`BF16` parity tests (`approved-spec.md` §3 Slice 1).

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_quantize::encode as q_encode;
use rustymetal::gguf_write::{GgufWriter, PleExportMode, TensorSpec, export_gguf_ple_split};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::offload::{OffloadMode, OffloadOptions, OffloadWeightFormat};
use rustymetal::ple_store::{
    MemoryBlob, PlePrefetchPool, PleRowCache2Q, PleStoreError, PleTensorDescriptor, PreadFile,
    RandomAccessBlob, RowKey, RowWords, StreamedPleStore, TableBinding, should_enable_ple_f_nocache,
    try_enable_nocache,
};
use rustymetal::qwen4::{PleConfig, PleTable};
use rustymetal::{Device, Dtype, Error, ExecMode, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::os::fd::OwnedFd;
use std::path::Path;
use std::sync::Arc;
use tmp_path::TmpPath;

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as i32 as f32 / (1 << 23) as f32 - 0.5) * 2.0 * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

struct PanickingBlob {
    panic_offset: u64,
    fill: u8,
}
impl RandomAccessBlob for PanickingBlob {
    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        if offset == self.panic_offset {
            panic!("synthetic ple worker panic at offset {offset}");
        }
        dst.fill(self.fill);
        Ok(())
    }
}

fn f32_binding(
    table_id: u16,
    rows: usize,
    cols: usize,
    data_offset: u64,
    blob: Arc<dyn RandomAccessBlob>,
) -> TableBinding {
    TableBinding {
        desc: PleTensorDescriptor {
            table_id,
            tensor_name: "test.weight".into(),
            shard_path: "/tmp/synth.gguf".into(),
            data_offset,
            rows,
            cols,
            row_bytes: cols * 4,
            format: OffloadWeightFormat::Dense(Dtype::F32),
            scale: None,
            has_scale_tensor: false,
        },
        blob,
    }
}

#[test]
fn prefetch_worker_panic_recovers_without_deadlock_and_joins_on_drop() {
    for n_workers in [1usize, 4] {
        let mut tables = BTreeMap::new();
        tables.insert(
            0,
            f32_binding(
                0,
                16,
                4,
                0,
                Arc::new(PanickingBlob { panic_offset: 2 * 16, fill: 0 }),
            ),
        );
        let mut pool = PlePrefetchPool::with_workers(n_workers).unwrap();
        let mut cache = PleRowCache2Q::new(4096, Dtype::F32).unwrap();
        let reqs = [(0u16, Some(0)), (0, Some(1)), (0, Some(2)), (0, Some(3))];
        pool.submit_step(&tables, &cache, &reqs, 4, 4).unwrap();
        match pool.finish_step(&mut cache, &[1, 4, 4], Device::Cpu) {
            Err(PleStoreError::WorkerPanicked) => {}
            other => panic!("n_workers={n_workers}: expected WorkerPanicked, got {other:?}"),
        }
        assert_eq!(
            PleStoreError::WorkerPanicked.to_string(),
            "offload: ple prefetch worker panicked"
        );
        assert_eq!(cache.len(), 0, "failed batch must perform 0 cache insertions");
        assert_eq!(cache.bytes_used(), 0);
        // Subsequent submissions fail closed immediately instead of hanging on dead workers.
        assert!(matches!(
            pool.submit_step(&tables, &cache, &[(0, Some(0))], 1, 4),
            Err(PleStoreError::WorkerPanicked)
        ));
        drop(pool); // Drop must join all workers without hanging or panicking
    }
}

#[test]
fn prefetch_unexpected_eof_returns_io_error_with_zero_cache_insertion() {
    let dir = TmpPath::dir("rustymetal-ple-eof", "trunc");
    let p = dir.join("short.bin");
    // Write only 24 bytes (1.5 rows of 4 F32s = 16 bytes/row), then request row 0 and row 1.
    std::fs::write(&p, [0u8; 24]).unwrap();
    let pread = Arc::new(PreadFile::open(&p, 32, u64::MAX).unwrap());
    let mut tables = BTreeMap::new();
    tables.insert(0, f32_binding(0, 4, 4, 0, pread));

    let mut pool = PlePrefetchPool::new().unwrap();
    let mut cache = PleRowCache2Q::new(4096, Dtype::F32).unwrap();
    pool.submit_step(&tables, &cache, &[(0, Some(0)), (0, Some(1))], 2, 4).unwrap();
    let err: Error = pool.finish_step(&mut cache, &[1, 2, 4], Device::Cpu).unwrap_err().into();
    match err {
        Error::Io(msg) => assert!(msg.contains("truncated read at offset 16"), "got: {msg}"),
        other => panic!("expected Error::Io on UnexpectedEof, got {other:?}"),
    }
    assert_eq!(cache.len(), 0, "UnexpectedEof must leave 0 rows in 2Q cache");
    assert_eq!(cache.bytes_used(), 0);
}

#[test]
fn prefetch_batch_already_in_flight_and_cancel_and_drain() {
    let raw: Vec<u8> = (0..32u32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let mut tables = BTreeMap::new();
    tables.insert(0, f32_binding(0, 8, 4, 0, Arc::new(MemoryBlob::new(raw, "mem"))));
    let mut pool = PlePrefetchPool::new().unwrap();
    let mut cache = PleRowCache2Q::new(4096, Dtype::F32).unwrap();

    let id1 = pool.submit_step(&tables, &cache, &[(0, Some(1))], 1, 4).unwrap();
    assert_eq!(id1, 1);
    match pool.submit_step(&tables, &cache, &[(0, Some(2))], 1, 4) {
        Err(e @ PleStoreError::BatchAlreadyInFlight { batch_id: 1 }) => {
            assert_eq!(e.to_string(), "offload: prefetch batch already in flight (batch_id=1)");
        }
        other => panic!("expected BatchAlreadyInFlight(1), got {other:?}"),
    }
    // Simulate early layer failure before Layer l_ple: cancel_and_drain resets in-flight batch cleanly.
    pool.cancel_and_drain();
    assert_eq!(cache.len(), 0);
    let id2 = pool.submit_step(&tables, &cache, &[(0, Some(2)), (0, None)], 2, 4).unwrap();
    assert_eq!(id2, 2);
    let arr = pool.finish_step(&mut cache, &[1, 2, 4], Device::Cpu).unwrap();
    assert_eq!(arr.to_vec().unwrap(), vec![8.0, 9.0, 10.0, 11.0, 0.0, 0.0, 0.0, 0.0]);
    assert_eq!(cache.len(), 1);
}

#[test]
fn prefetch_dimension_overflow_and_u64_offset_overflow_rejected() {
    let raw = vec![0u8; 64];
    let blob: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(raw, "mem"));
    let mut tables = BTreeMap::new();
    tables.insert(0, f32_binding(0, 4, 4, 0, Arc::clone(&blob)));
    tables.insert(9, f32_binding(9, 4, 4, u64::MAX - 8, blob));
    let mut pool = PlePrefetchPool::new().unwrap();
    let cache = PleRowCache2Q::new(4096, Dtype::F32).unwrap();

    // 1. Unknown table_id -> UnknownTable
    assert!(matches!(
        pool.submit_step(&tables, &cache, &[(7, Some(0))], 1, 4),
        Err(PleStoreError::UnknownTable { table_id: 7 })
    ));
    // 2. Row >= desc.rows -> RowOutOfRange
    assert!(matches!(
        pool.submit_step(&tables, &cache, &[(0, Some(4))], 1, 4),
        Err(PleStoreError::RowOutOfRange { row: 4, rows: 4 })
    ));
    // 3. Segment column sum > total_out_cols -> DimensionOverflow
    assert!(matches!(
        pool.submit_step(&tables, &cache, &[(0, Some(0)), (0, Some(1))], 1, 4),
        Err(PleStoreError::DimensionOverflow { .. })
    ));
    // 4. Segment column sum < total_out_cols -> DimensionOverflow
    assert!(matches!(
        pool.submit_step(&tables, &cache, &[(0, Some(0))], 1, 8),
        Err(PleStoreError::DimensionOverflow { .. })
    ));
    // 5. Checked u64 file offset overflow (`u64::MAX - 8 + 1 * 16`) -> DimensionOverflow
    assert!(matches!(
        pool.submit_step(&tables, &cache, &[(9, Some(1))], 1, 4),
        Err(PleStoreError::DimensionOverflow { table_id: 9, row: 1, .. })
    ));
}

#[test]
fn cache_2q_respects_byte_cap_and_independent_f_nocache_trigger_and_pipe_warning() {
    // 1. Independent F_NOCACHE trigger (`engram_table_bytes * 2 > system_free_ram_bytes`, u128 overflow-safe).
    assert!(!should_enable_ple_f_nocache(20 << 30, 40 << 30));
    assert!(should_enable_ple_f_nocache((20 << 30) + 1, 40 << 30));
    assert!(should_enable_ple_f_nocache(u64::MAX, u64::MAX));

    // 2. Non-fatal warning string on a pipe fd + success on a regular file.
    let (reader, _writer) = std::io::pipe().unwrap();
    let pipe_file = File::from(OwnedFd::from(reader));
    let (ok_pipe, warn_pipe) = try_enable_nocache(&pipe_file, Path::new("/tmp/pipe-ple.gguf"));
    assert!(!ok_pipe);
    let warn_str = warn_pipe.expect("pipe fd must emit F_NOCACHE warning");
    assert!(
        warn_str.starts_with("warning: offload: F_NOCACHE unavailable for /tmp/pipe-ple.gguf (")
            && warn_str.ends_with("); continuing with OS page cache"),
        "unexpected warning string: {warn_str}"
    );

    let dir = TmpPath::dir("rustymetal-ple-nocache", "reg");
    let reg_p = dir.join("shard.bin");
    std::fs::write(&reg_p, [0u8; 64]).unwrap();
    let pf_on = PreadFile::open(&reg_p, 1024, 512).unwrap();
    assert!(pf_on.f_nocache(), "regular file with 2*table > free_ram must enable F_NOCACHE");
    let pf_off = PreadFile::open(&reg_p, 256, 512).unwrap();
    assert!(!pf_off.f_nocache(), "2*table <= free_ram must leave F_NOCACHE off");

    // 3. Scan-resistant 2Q byte cap & active model dtype storage across F32, F16, and BF16.
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let elem_bytes = dt.size();
        let cols = 8usize;
        let row_bytes = cols * elem_bytes;
        let cap = row_bytes * 8; // 8 rows max: 6 Protected (75%), 2 Probation (25%)
        let mut c = PleRowCache2Q::new(cap, dt).unwrap();

        // Insert 4 hot rows and hit them once to promote Probation -> Protected.
        for r in 0..4u64 {
            let rk = RowKey { table_id: 0, row_idx: r };
            let rw = RowWords::from_f32_slice(&[r as f32; 8], dt).unwrap();
            assert_eq!(rw.byte_len(), row_bytes);
            c.insert_sorted_misses([(rk, rw)]);
            assert!(c.get(rk).is_some());
        }
        assert_eq!(c.protected_bytes(), row_bytes * 4);

        // Stream 32 single-touch cold scan rows through Probation: hot Protected rows must survive,
        // and bytes_used must NEVER exceed cap_bytes!
        for scan in 100..132u64 {
            let rk = RowKey { table_id: 0, row_idx: scan };
            let rw = RowWords::from_f32_slice(&[scan as f32; 8], dt).unwrap();
            c.insert_sorted_misses([(rk, rw)]);
            assert!(c.bytes_used() <= c.cap_bytes(), "dt={dt:?}: {} > {}", c.bytes_used(), c.cap_bytes());
            assert!(c.protected_bytes() <= (c.cap_bytes() * 3) / 4);
        }
        for r in 0..4u64 {
            assert!(c.contains_key(&RowKey { table_id: 0, row_idx: r }), "dt={dt:?}: hot row {r} evicted by cold scan");
        }
    }
}

#[test]
fn f8_e4m3_absent_scale_defaults_to_one_and_malformed_or_non_finite_scale_refused() {
    let dir = TmpPath::dir("rustymetal-ple-f8", "scale");
    let (rows, cols) = (8usize, 16usize);
    // Explicit patterns in every row: +0.0 (0x00), -0.0 (0x80), subnormals (0x01..0x07, 0x81), normals, +/-448.0 (0x7e, 0xfe).
    let special_row: [u8; 16] = [
        0x00, 0x80, 0x01, 0x81, 0x02, 0x07, 0x87, 0x08,
        0x38, 0xb8, 0x40, 0xc0, 0x70, 0xf0, 0x7e, 0xfe,
    ];
    let raw_f8: Vec<u8> = (0..rows)
        .flat_map(|r| {
            special_row
                .iter()
                .cycle()
                .skip(r * 3)
                .take(cols)
                .copied()
                .collect::<Vec<_>>()
        })
        .collect();
    let base_md = vec![("general.architecture".into(), Value::String("qwen4exp".into()))];
    let pc = PleConfig {
        layer: 0,
        ngram_size: 2,
        heads_per_ngram: 1,
        head_dim: cols,
        conv_kernel: 1,
        eos_token_id: 0,
        layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9],
        head_offsets: vec![0],
        head_vocab_sizes: vec![rows as u64],
    };

    // 1. Absent `per_layer_token_embd.scale` defaults to `1.0_f32`.
    let p_noscale = dir.join("f8_noscale.gguf");
    {
        let specs = vec![TensorSpec {
            name: "per_layer_token_embd.weight".into(),
            ty: GgmlType::F8_E4M3,
            dims: vec![cols, rows],
        }];
        let mut w = GgufWriter::new(File::create(&p_noscale).unwrap(), &base_md, specs).unwrap();
        w.write_tensor(&raw_f8).unwrap();
        w.finish().unwrap();
    }
    let g_ns = Gguf::open(&p_noscale, Device::Cpu).unwrap();
    let desc_ns = rustymetal::ple_store::descriptor_from_gguf(
        &g_ns,
        0,
        "per_layer_token_embd.weight",
        "per_layer_token_embd.scale",
    )
    .unwrap();
    assert_eq!(desc_ns.scale, Some(1.0_f32));
    let t_map = PleTable::from_mapped_file(
        &desc_ns.shard_path,
        desc_ns.data_offset as usize,
        rows,
        cols,
        GgmlType::F8_E4M3,
        None,
    )
    .unwrap();
    for dt in [Dtype::F16, Dtype::BF16] {
        let m_dt = t_map.gather(&[], &[1, 3, 5], 1, &pc, dt, Device::Gpu).unwrap().to_bits().unwrap();
        let s_dt = PleTable::from_streamed_descriptor(desc_ns.clone(), 4096, dt, u64::MAX)
            .unwrap()
            .gather(&[], &[1, 3, 5], 1, &pc, dt, Device::Gpu)
            .unwrap()
            .to_bits()
            .unwrap();
        assert_eq!(m_dt, s_dt, "F8_E4M3 {dt:?}: mapped != streamed 0-ULP");
    }
    let t_str = PleTable::from_streamed_descriptor(desc_ns, 4096, Dtype::F32, u64::MAX).unwrap();
    let bits_map = t_map.gather(&[], &[1, 3, 5], 1, &pc, Dtype::F32, Device::Gpu).unwrap().to_bits().unwrap();
    let bits_str = t_str.gather(&[], &[1, 3, 5], 1, &pc, Dtype::F32, Device::Gpu).unwrap().to_bits().unwrap();
    assert_eq!(bits_map, bits_str, "F8_E4M3 absent scale: mapped != streamed 0-ULP");

    // 2. Finite `per_layer_token_embd.scale = [0.25_f32]` scales via reference::ops::mul.
    let p_scaled = dir.join("f8_scaled.gguf");
    {
        let specs = vec![
            TensorSpec { name: "per_layer_token_embd.weight".into(), ty: GgmlType::F8_E4M3, dims: vec![cols, rows] },
            TensorSpec { name: "per_layer_token_embd.scale".into(), ty: GgmlType::F32, dims: vec![1] },
        ];
        let mut w = GgufWriter::new(File::create(&p_scaled).unwrap(), &base_md, specs).unwrap();
        w.write_tensor(&raw_f8).unwrap();
        w.write_tensor(&0.25f32.to_le_bytes()).unwrap();
        w.finish().unwrap();
    }
    let g_sc = Gguf::open(&p_scaled, Device::Cpu).unwrap();
    let desc_sc = rustymetal::ple_store::descriptor_from_gguf(
        &g_sc,
        0,
        "per_layer_token_embd.weight",
        "per_layer_token_embd.scale",
    )
    .unwrap();
    assert_eq!(desc_sc.scale, Some(0.25_f32));
    let vals_sc = PleTable::from_streamed_descriptor(desc_sc, 4096, Dtype::F32, u64::MAX)
        .unwrap()
        .gather(&[], &[1, 3, 5], 1, &pc, Dtype::F32, Device::Cpu)
        .unwrap()
        .to_vec()
        .unwrap();
    for (&u_bits, &s_val) in bits_map.iter().zip(&vals_sc) {
        assert_eq!(s_val.to_bits(), reference::ops::mul(f32::from_bits(u_bits), 0.25).to_bits());
    }

    // 3. Malformed shape/type or non-finite `.scale` fails closed with the pinned error prefix.
    for (tag, sc_ty, sc_dims, sc_bytes) in [
        ("nan", GgmlType::F32, vec![1], f32::NAN.to_le_bytes().to_vec()),
        ("inf", GgmlType::F32, vec![1], f32::INFINITY.to_le_bytes().to_vec()),
        ("len2", GgmlType::F32, vec![2], vec![0u8; 8]),
        ("f16", GgmlType::F16, vec![1], vec![0u8; 2]),
    ] {
        let p_bad = dir.join(format!("f8_bad_{tag}.gguf"));
        let specs = vec![
            TensorSpec { name: "per_layer_token_embd.weight".into(), ty: GgmlType::F8_E4M3, dims: vec![cols, rows] },
            TensorSpec { name: "per_layer_token_embd.scale".into(), ty: sc_ty, dims: sc_dims },
        ];
        let mut w = GgufWriter::new(File::create(&p_bad).unwrap(), &base_md, specs).unwrap();
        w.write_tensor(&raw_f8).unwrap();
        w.write_tensor(&sc_bytes).unwrap();
        w.finish().unwrap();
        let g_bad = Gguf::open(&p_bad, Device::Cpu).unwrap();
        match rustymetal::ple_store::validate_ple_scale(&g_bad, "per_layer_token_embd.scale", GgmlType::F8_E4M3) {
            Err(Error::Format(msg)) => assert!(
                msg.starts_with("per_layer_token_embd.scale must be finite F32 [1], got "),
                "{tag}: unexpected error {msg}"
            ),
            other => panic!("{tag}: expected Error::Format, got {other:?}"),
        }
    }

    // 4. Duplicate `.scale` in both backbone and `--ple` shard fails closed.
    let mut off = OffloadOptions::default();
    off.push_ple_shard(p_scaled.clone());
    let dup_msg = rustymetal::ple_store::resolve_external_overrides(&off, Some(&g_sc))
        .unwrap_err()
        .to_string();
    assert!(dup_msg.contains("given in both the model and the --ple shard"), "got: {dup_msg}");
}

#[derive(Clone)]
struct GTensor {
    name: String,
    ty: GgmlType,
    dims: Vec<usize>,
    data: Vec<u8>,
}

fn gt(name: &str, v: &[f32], shape: &[usize], ty: GgmlType) -> GTensor {
    let data = match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
        t => q_encode(t, v, *shape.last().unwrap(), 1, None).unwrap(),
    };
    GTensor { name: name.into(), ty, dims: shape.iter().rev().copied().collect(), data }
}

fn write_gguf_at(path: &Path, md: &[(String, Value)], ts: &[GTensor]) {
    let specs = ts.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let mut w = GgufWriter::new(std::io::BufWriter::new(File::create(path).unwrap()), md, specs).unwrap();
    for t in ts {
        w.write_tensor(&t.data).unwrap();
    }
    w.finish().unwrap();
}

fn synth_qwen4_parts(embd_ty: GgmlType) -> (Vec<(String, Value)>, Vec<GTensor>, GTensor) {
    let (d, v, layers) = (64usize, 64usize, 2usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k, eos) = (0usize, 3usize, 1usize, 32usize, 4usize, 3u32);
    let mut rng = Rng(0x5157_454e_3401);
    let norm_vec = |r: &mut Rng, n: usize| -> Vec<f32> { r.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect() };

    let mut ts = vec![
        gt("token_embd.weight", &rng.vec(v * d, 0.5), &[v, d], embd_ty),
        gt("output.weight", &rng.vec(v * d, 0.4), &[v, d], GgmlType::Q8_0),
        gt("output_hc_norm.weight", &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32),
        gt("output_hc_down.weight", &rng.vec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K),
        gt("output_hc_up.weight", &rng.vec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0),
    ];
    for i in 0..layers {
        let is_lin = i == 0;
        ts.push(gt(&format!("blk.{i}.hc_attn_norm.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
        ts.push(gt(&format!("blk.{i}.hc_attn_down_inject.weight"), &rng.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K));
        ts.push(gt(&format!("blk.{i}.hc_attn_up.weight"), &rng.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));
        ts.push(gt(&format!("blk.{i}.hc_ffn_norm.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
        ts.push(gt(&format!("blk.{i}.hc_ffn_down_inject.weight"), &rng.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K));
        ts.push(gt(&format!("blk.{i}.hc_ffn_up.weight"), &rng.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0));
        if is_lin {
            ts.push(gt(&format!("blk.{i}.attn_qkv_gate.weight"), &rng.vec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0));
            ts.push(gt(&format!("blk.{i}.ssm_beta_alpha.weight"), &rng.vec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0));
            ts.push(gt(&format!("blk.{i}.ssm_conv1d.weight"), &rng.vec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.ssm_dt.bias"), &rng.vec(hv, 0.2), &[hv], GgmlType::F32));
            let neg_a: Vec<f32> = (0..hv).map(|hh| -0.5 - 0.1 * hh as f32).collect();
            ts.push(gt(&format!("blk.{i}.ssm_a"), &neg_a, &[hv], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.ssm_norm.weight"), &norm_vec(&mut rng, dv), &[dv], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.ssm_out.weight"), &rng.vec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0));
        } else {
            ts.push(gt(&format!("blk.{i}.attn_q.weight"), &rng.vec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0));
            ts.push(gt(&format!("blk.{i}.attn_k.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0));
            ts.push(gt(&format!("blk.{i}.attn_v.weight"), &rng.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0));
            ts.push(gt(&format!("blk.{i}.attn_output.weight"), &rng.vec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0));
            ts.push(gt(&format!("blk.{i}.attn_q_norm.weight"), &norm_vec(&mut rng, hd), &[hd], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.attn_k_norm.weight"), &norm_vec(&mut rng, hd), &[hd], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.indexer.q_proj.weight"), &rng.vec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16));
            ts.push(gt(&format!("blk.{i}.indexer.k_proj.weight"), &rng.vec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16));
            ts.push(gt(&format!("blk.{i}.indexer.q_norm.weight"), &norm_vec(&mut rng, idx_d), &[idx_d], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.indexer.k_norm.weight"), &norm_vec(&mut rng, idx_d), &[idx_d], GgmlType::F32));
        }
        if i == ple_layer {
            ts.push(gt(&format!("blk.{i}.ple_key.weight"), &rng.vec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16));
            ts.push(gt(&format!("blk.{i}.ple_value.weight"), &rng.vec(d * d, 0.3), &[d, d], GgmlType::BF16));
            ts.push(gt(&format!("blk.{i}.ple_norm_key.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.ple_norm_query.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.ple_norm_conv.weight"), &norm_vec(&mut rng, hc_dim), &[hc_dim], GgmlType::F32));
            ts.push(gt(&format!("blk.{i}.ple_conv1d.weight"), &rng.vec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16));
        }
        ts.push(gt(&format!("blk.{i}.ffn_gate_inp.weight"), &rng.vec(ne * d, 0.3), &[ne, d], GgmlType::F32));
        ts.push(gt(&format!("blk.{i}.ffn_gate_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0));
        ts.push(gt(&format!("blk.{i}.ffn_up_exps.weight"), &rng.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0));
        ts.push(gt(&format!("blk.{i}.ffn_down_exps.weight"), &rng.vec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0));
        ts.push(gt(&format!("blk.{i}.ffn_gate_inp_shexp.weight"), &rng.vec(d, 0.3), &[d], GgmlType::F32));
        ts.push(gt(&format!("blk.{i}.ffn_gate_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0));
        ts.push(gt(&format!("blk.{i}.ffn_up_shexp.weight"), &rng.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0));
        ts.push(gt(&format!("blk.{i}.ffn_down_shexp.weight"), &rng.vec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0));
    }
    let ple_t = gt("per_layer_token_embd.weight", &rng.vec(64 * ple_hd, 0.5), &[64, ple_hd], GgmlType::Q8_0);
    let u = |x: usize| Value::U32(x as u32);
    let toks: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        ("qwen4exp.block_count".into(), u(layers)),
        ("qwen4exp.embedding_length".into(), u(d)),
        ("qwen4exp.vocab_size".into(), u(v)),
        ("qwen4exp.attention.head_count".into(), u(h)),
        ("qwen4exp.attention.head_count_kv".into(), u(hkv)),
        ("qwen4exp.attention.key_length".into(), u(hd)),
        ("qwen4exp.attention.value_length".into(), u(hd)),
        ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen4exp.rope.dimension_count".into(), u(rotary)),
        ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
        ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true, false]))),
        ("qwen4exp.ssm.conv_kernel".into(), u(kc)),
        ("qwen4exp.ssm.state_size".into(), u(dk)),
        ("qwen4exp.ssm.group_count".into(), u(hk)),
        ("qwen4exp.ssm.time_step_rank".into(), u(hv)),
        ("qwen4exp.ssm.inner_size".into(), u(hv * dv)),
        ("qwen4exp.expert_count".into(), u(ne)),
        ("qwen4exp.expert_used_count".into(), u(top_e)),
        ("qwen4exp.expert_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_shared_feed_forward_length".into(), u(exp_ff)),
        ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
        ("qwen4exp.hyper_connection.count".into(), u(hc)),
        ("qwen4exp.hyper_connection.low_rank".into(), u(lr)),
        ("qwen4exp.attention.indexer.head_count".into(), u(idx_h)),
        ("qwen4exp.attention.indexer.key_length".into(), u(idx_d)),
        ("qwen4exp.attention.indexer.top_k".into(), u(idx_topk)),
        ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0, kpool as u32]))),
        ("qwen4exp.ple.layers".into(), Value::Array(ArrayValue::U32(vec![ple_layer as u32]))),
        ("qwen4exp.ple.ngram_size".into(), u(ngram)),
        ("qwen4exp.ple.heads_per_ngram".into(), u(h_per)),
        ("qwen4exp.ple.conv_kernel".into(), u(ple_k)),
        ("qwen4exp.ple.eos_token_id".into(), u(eos as usize)),
        ("qwen4exp.embedding_length_per_layer_input".into(), u(ple_hd)),
        ("qwen4exp.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        ("qwen4exp.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 32]))),
        ("qwen4exp.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![32, 32]))),
        ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.scores".into(), Value::Array(ArrayValue::F32(vec![0.0; v]))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; v]))),
    ];
    (md, ts, ple_t)
}

#[test]
fn zero_tensor_metadata_only_shard1_and_absent_ple_only_split_vs_missing_real_split() {
    let dir = TmpPath::dir("rustymetal-ple-splits", "zero-and-absent");
    let (base_md, s1_ts, ple_t) = synth_qwen4_parts(GgmlType::Q8_0);

    // 1. 5-shard split GGUF where Shard 1 (`00001-of-00005`) has 0 tensors (metadata only, unpadded
    //    32-byte alignment) and Shards 2..=5 carry the weights: loads cleanly with `is_mapped() == true`!
    let mut all_ts = s1_ts.clone();
    all_ts.push(ple_t.clone());
    let total = all_ts.len();
    let chunk = total.div_ceil(4);
    let mut md_5 = base_md.clone();
    md_5.insert(1, ("split.no".into(), Value::U32(0)));
    md_5.insert(2, ("split.count".into(), Value::U32(5)));
    md_5.insert(3, ("split.tensors.count".into(), Value::U32(total as u32)));
    let p5_1 = dir.join("meta0-00001-of-00005.gguf");
    write_gguf_at(&p5_1, &md_5, &[]);
    for idx in 0..4 {
        let lo = (idx * chunk).min(total);
        let hi = ((idx + 1) * chunk).min(total);
        let smd = vec![
            ("split.no".into(), Value::U32((idx + 1) as u32)),
            ("split.count".into(), Value::U32(5)),
            ("split.tensors.count".into(), Value::U32(total as u32)),
        ];
        write_gguf_at(&dir.join(format!("meta0-{:05}-of-00005.gguf", idx + 2)), &smd, &all_ts[lo..hi]);
    }
    let g5 = Gguf::open(&p5_1, Device::Gpu).unwrap();
    assert!(g5.is_mapped(), "0-tensor metadata-only Shard 1 must preserve is_mapped() == true");
    let _m5 = g5.load_model().unwrap();

    // 2. Absent PLE-only Shard 2 (`00002-of-00002` deleted on disk):
    //    - Refused without `--ple`
    //    - Accepted when `--ple` supplies `per_layer_token_embd.weight` (`total - found <= overridden_ple`)
    //    - Refused when Shard 2 ALSO held a non-PLE tensor (`total - found > overridden_ple`)!
    let ext_ple = dir.join("external_ple.gguf");
    write_gguf_at(
        &ext_ple,
        &[("general.architecture".into(), Value::String("qwen4exp".into()))],
        std::slice::from_ref(&ple_t),
    );

    let mut md_2 = base_md.clone();
    md_2.insert(1, ("split.no".into(), Value::U32(0)));
    md_2.insert(2, ("split.count".into(), Value::U32(2)));
    md_2.insert(3, ("split.tensors.count".into(), Value::U32((s1_ts.len() + 1) as u32)));
    let p2_1 = dir.join("absentple-00001-of-00002.gguf");
    write_gguf_at(&p2_1, &md_2, &s1_ts); // Shard 2 intentionally not written!

    assert!(Gguf::open_with_offload(&p2_1, Device::Gpu, &OffloadOptions::default()).is_err());

    let mut invalid_override = OffloadOptions::default();
    invalid_override.push_ple_shard(&*dir);
    assert!(matches!(
        Gguf::open_header_with_offload(&p2_1, Device::Cpu, &invalid_override),
        Err(Error::Format(msg)) if msg == format!(
            "--ple: {}: expected a regular GGUF file", dir.display()
        )
    ));

    let mut off_ple = OffloadOptions { mode: OffloadMode::Engram, ..Default::default() };
    off_ple.push_ple_shard(ext_ple);
    let g_ok = Gguf::open_with_offload(&p2_1, Device::Gpu, &off_ple).unwrap();
    let _m_ok = g_ok.load_model_with_offload(GgufLoadOptions::default(), &off_ple).unwrap();

    // Now move one real non-PLE tensor (`output.weight`) out of Shard 1 while keeping `split.tensors.count`:
    // missing Shard 2 is now missing a non-PLE tensor too -> must fail closed!
    let missing_real: Vec<GTensor> = s1_ts.iter().filter(|t| t.name != "output.weight").cloned().collect();
    let p_bad_1 = dir.join("missingreal-00001-of-00002.gguf");
    write_gguf_at(&p_bad_1, &md_2, &missing_real);
    let err_msg = match Gguf::open_with_offload(&p_bad_1, Device::Gpu, &off_ple) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("expected refusal when absent split contained non-PLE tensors"),
    };
    assert!(err_msg.contains("GGUF split 2/2 missing non-PLE tensors"), "got: {err_msg}");
}

#[test]
fn ple_export_no_ple_and_ple_only_and_streamed_gather_0ulp_f32_f16_bf16_parity() {
    let dir = TmpPath::dir("rustymetal-ple-parity", "export-and-0ulp");

    // 1. Direct `PleTable::gather` resident vs streamed 0-ULP `to_bits()` parity across F32, F16, BF16
    //    and across Q8_0, Q4_0, BF16, and NVFP4 (with `.scale`), on both GPU and CPU, with tiny 2Q cap
    //    forcing evictions, cold misses, and warm hits!
    let (rows, cols) = (32usize, 64usize);
    let mut rng = Rng(0x7788_99aa);
    let vals = rng.vec(rows * cols, 0.75);
    let pc = PleConfig {
        layer: 0,
        ngram_size: 3,
        heads_per_ngram: 1,
        head_dim: cols,
        conv_kernel: 2,
        eos_token_id: 3,
        layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9, 0x94d0_49bb_1331_11eb],
        head_offsets: vec![0, 16],
        head_vocab_sizes: vec![16, 16],
    };
    for (tag, ty, with_nvfp4_scale) in [
        ("q8_0", GgmlType::Q8_0, None),
        ("q4_0", GgmlType::Q4_0, None),
        ("bf16", GgmlType::BF16, None),
        ("nvfp4", GgmlType::NVFP4, Some(0.375_f32)),
    ] {
        let p = dir.join(format!("tbl_{tag}.gguf"));
        let mut ts = vec![gt("per_layer_token_embd.weight", &vals, &[rows, cols], ty)];
        if let Some(sc) = with_nvfp4_scale {
            ts.push(gt("per_layer_token_embd.scale", &[sc], &[1], GgmlType::F32));
        }
        write_gguf_at(&p, &[("general.architecture".into(), Value::String("qwen4exp".into()))], &ts);
        let g = Gguf::open(&p, Device::Cpu).unwrap();
        let desc = rustymetal::ple_store::descriptor_from_gguf(
            &g,
            0,
            "per_layer_token_embd.weight",
            "per_layer_token_embd.scale",
        )
        .unwrap();
        let resident = PleTable::from_mapped_file(
            &desc.shard_path,
            desc.data_offset as usize,
            rows,
            cols,
            ty,
            desc.scale,
        )
        .unwrap();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            // Cap holds only 3 rows (`3 * cols * dt.size()`), forcing 2Q evictions + promotions.
            let streamed = PleTable::from_streamed_descriptor(desc.clone(), 3 * cols * dt.size(), dt, u64::MAX).unwrap();
            for seq in [&[2u32, 7, 3, 2, 11, 7][..], &[7u32, 2, 14, 15, 2, 7][..]] {
                let res_cpu = resident.gather(&[1, 5], seq, 1, &pc, dt, Device::Cpu).unwrap().to_bits().unwrap();
                let res_gpu = resident.gather(&[1, 5], seq, 1, &pc, dt, Device::Gpu).unwrap().to_bits().unwrap();
                let str_cpu = streamed.gather(&[1, 5], seq, 1, &pc, dt, Device::Cpu).unwrap().to_bits().unwrap();
                let str_gpu = streamed.gather(&[1, 5], seq, 1, &pc, dt, Device::Gpu).unwrap().to_bits().unwrap();
                assert_eq!(res_gpu, res_cpu, "{tag} {dt:?}: resident GPU != CPU");
                assert_eq!(str_cpu, res_cpu, "{tag} {dt:?}: streamed CPU != resident 0-ULP");
                assert_eq!(str_gpu, res_gpu, "{tag} {dt:?}: streamed GPU != resident 0-ULP");
            }
        }
    }

    // Also verify OOV (`None`) produces exact +0.0 bits (`0x0000_0000` / `0x0000`) in StreamedPleStore.
    {
        let p_oov = dir.join("tbl_q8_0.gguf");
        let g = Gguf::open(&p_oov, Device::Cpu).unwrap();
        let desc = rustymetal::ple_store::descriptor_from_gguf(&g, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
        let mut descs = BTreeMap::new();
        descs.insert(0, desc);
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let mut store = StreamedPleStore::open(descs.clone(), 4096, dt, u64::MAX).unwrap();
            store.submit_step(&[(0, None), (0, Some(1))], 1, 2, cols, dt).unwrap();
            let arr = store.finish_step(Device::Cpu).unwrap();
            let f32_bits = arr.try_astype(Dtype::F32).unwrap().to_bits().unwrap();
            assert!(
                f32_bits[..cols].iter().all(|&b| b == 0x0000_0000),
                "OOV None row must fill with exact +0.0 (0x0000_0000), got {:?}",
                &f32_bits[..4]
            );
        }
    }

    // 2. End-to-end Qwen4 model export (`--no-ple` + `--ple-only`) and full model forward 0-ULP parity
    //    between Rung 0 (`--offload none`) and Rung 1 (`--offload engram` + `--ple`) across F32/F16/BF16!
    for embd_ty in [GgmlType::F32, GgmlType::F16, GgmlType::BF16] {
        let (md, mut ts, ple_t) = synth_qwen4_parts(embd_ty);
        ts.push(ple_t);
        let full_p = dir.join(format!("qwen4_full_{}.gguf", embd_ty.name()));
        let nople_p = dir.join(format!("qwen4_nople_{}.gguf", embd_ty.name()));
        let pleonly_p = dir.join(format!("qwen4_pleonly_{}.gguf", embd_ty.name()));
        write_gguf_at(&full_p, &md, &ts);

        let g_src = Gguf::open(&full_p, Device::Cpu).unwrap();
        let n_nople = export_gguf_ple_split(&g_src, &nople_p, PleExportMode::NoPle).unwrap();
        let n_pleonly = export_gguf_ple_split(&g_src, &pleonly_p, PleExportMode::PleOnly).unwrap();
        assert_eq!(n_nople, ts.len() - 1);
        assert_eq!(n_pleonly, 1);

        let g_ple_check = Gguf::open(&pleonly_p, Device::Cpu).unwrap();
        assert!(g_ple_check.get("tokenizer.ggml.tokens").is_none(), "--ple-only must omit tokenizer.* metadata");
        assert!(export_gguf_ple_split(&Gguf::open(&nople_p, Device::Cpu).unwrap(), &dir.join("fail.gguf"), PleExportMode::PleOnly).is_err());

        // Rung 0 resident model vs Rung 1 streamed `--no-ple` + `--ple` model under ExecMode::Exact:
        let off_none = OffloadOptions { mode: OffloadMode::None, ..Default::default() };
        let mut m_res = Gguf::open_with_offload(&full_p, Device::Gpu, &off_none)
            .unwrap()
            .load_model_with_offload(GgufLoadOptions::default(), &off_none)
            .unwrap();
        m_res.exec_mode = ExecMode::Exact;

        let mut off_stream = OffloadOptions { mode: OffloadMode::Engram, ..Default::default() };
        off_stream.push_ple_shard(pleonly_p);
        let mut m_str = Gguf::open_with_offload(&nople_p, Device::Gpu, &off_stream)
            .unwrap()
            .load_model_with_offload(GgufLoadOptions::default(), &off_stream)
            .unwrap();
        m_str.exec_mode = ExecMode::Exact;

        let mut c_res = m_res.new_cache();
        let mut c_str = m_str.new_cache();
        let prompt = [2u32, 7, 3, 11, 5, 2, 7];
        let p_res = m_res.forward(&prompt, &mut c_res, false).unwrap().to_bits().unwrap();
        let p_str = m_str.forward(&prompt, &mut c_str, false).unwrap().to_bits().unwrap();
        assert_eq!(p_str, p_res, "Qwen4 prefill Rung 1 != Rung 0 0-ULP ({})", embd_ty.name());
        for &tok in &[13u32, 7, 3, 2] {
            let d_res = m_res.forward(&[tok], &mut c_res, true).unwrap().to_bits().unwrap();
            let d_str = m_str.forward(&[tok], &mut c_str, true).unwrap().to_bits().unwrap();
            assert_eq!(d_str, d_res, "Qwen4 decode tok={tok} Rung 1 != Rung 0 0-ULP ({})", embd_ty.name());
        }
    }

    // 3. `convert_hf_dir` `--ple-only` standalone safetensors export + refusal when no PLE tensor exists.
    let hf_dir = dir.join("hf_ple");
    std::fs::create_dir_all(&hf_dir).unwrap();
    std::fs::write(hf_dir.join("config.json"), r#"{"model_type":"qwen4exp"}"#).unwrap();
    let raw_ple: Vec<u8> = (0..16u32).flat_map(|i| (i as f32 * 0.25).to_le_bytes()).collect();
    let st_hdr = format!(
        r#"{{"model.embed_tokens_per_layer.weight":{{"dtype":"F32","shape":[4,4],"data_offsets":[0,{}]}}}}"#,
        raw_ple.len()
    );
    let mut st_bytes = (st_hdr.len() as u64).to_le_bytes().to_vec();
    st_bytes.extend_from_slice(st_hdr.as_bytes());
    st_bytes.extend_from_slice(&raw_ple);
    std::fs::write(hf_dir.join("model.safetensors"), &st_bytes).unwrap();

    let hf_ple_out = dir.join("hf_ple_only.gguf");
    let mut conv_opts = ConvertOptions::new(GgmlType::F16);
    conv_opts.ple_export = PleExportMode::PleOnly;
    let plan = convert_hf_dir(&hf_dir, &hf_ple_out, &conv_opts).unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].name, "per_layer_token_embd.weight");
    let g_hf_ple = Gguf::open(&hf_ple_out, Device::Cpu).unwrap();
    assert!(g_hf_ple.info("per_layer_token_embd.weight").is_some());

    // Without PLE tensors, `PleExportMode::PleOnly` fails closed.
    let empty_hf = dir.join("hf_nople");
    std::fs::create_dir_all(&empty_hf).unwrap();
    std::fs::write(empty_hf.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
    let ehdr = r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut ebytes = (ehdr.len() as u64).to_le_bytes().to_vec();
    ebytes.extend_from_slice(ehdr.as_bytes());
    ebytes.extend_from_slice(&[0u8; 16]);
    std::fs::write(empty_hf.join("model.safetensors"), &ebytes).unwrap();
    assert!(convert_hf_dir(&empty_hf, &dir.join("never.gguf"), &conv_opts).is_err());
}
