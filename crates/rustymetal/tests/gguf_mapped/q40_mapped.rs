//! Verbatim Q4_0 cross-device parity, mapped lifetime, and odd-row Metal offsets.

use crate::gguf_writer::{Md, T, TmpPath, build, build_sparse, tmp};
use reference::rng::Rng;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::lora::{DORA_NORM_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, LoraLayer, Module};
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::Ordering;

const FORMAT: GgufFormat = GgufFormat::Q4_0;
const D: usize = 96;
const V: usize = 16;
const ROW_BYTES: usize = 54;

fn blocks(rng: &mut Rng, count: usize) -> Vec<u8> {
    (0..count)
        .flat_map(|_| {
            let scale = 0x2500u16 | (rng.next_u32() as u16 & 0x83ff);
            let mut block = [0; 18];
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for byte in &mut block[2..] {
                *byte = rng.next_u32() as u8;
            }
            block
        })
        .collect()
}

fn write_model(align: usize, pad: usize, base: usize, edge_bits: bool) -> TmpPath {
    let kv = [
        ("general.architecture", Md::Str("qwen3".into())),
        ("general.alignment", Md::U32(align as u32)),
        ("general.name", Md::Str("q40".repeat(pad))),
        ("qwen3.block_count", Md::U32(1)),
        ("qwen3.context_length", Md::U32(256)),
        ("qwen3.embedding_length", Md::U32(D as u32)),
        ("qwen3.feed_forward_length", Md::U32(D as u32)),
        ("qwen3.attention.head_count", Md::U32(2)),
        ("qwen3.attention.head_count_kv", Md::U32(2)),
        ("qwen3.attention.key_length", Md::U32(48)),
        ("qwen3.attention.value_length", Md::U32(48)),
        ("qwen3.attention.layer_norm_rms_epsilon", Md::F32(1e-6)),
        ("qwen3.vocab_size", Md::U32(V as u32)),
    ];
    let mut rng = Rng::new(0x4400);
    let mut q = |name: &str, rows: usize| T {
        name: name.into(),
        ty: GgmlType::Q4_0,
        dims: vec![D as u64, rows as u64],
        data: blocks(&mut rng, rows * D / 32),
    };
    let norm = |name: &str, n: usize| T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: vec![n as u64],
        data: 1.0f32.to_le_bytes().repeat(n),
    };
    let mut embed = q("token_embd.weight", V);
    if edge_bits {
        for (i, scale) in [
            0x0000u16, 0x8000, 0x0001, 0x83ff, 0x7c00, 0xfc00, 0x7c01, 0xfe55,
        ]
        .into_iter()
        .enumerate()
        {
            let block = &mut embed.data[18 * i..18 * (i + 1)];
            block[0..2].copy_from_slice(&scale.to_le_bytes());
            block[2..6].copy_from_slice(&[0x01, 0x7c, 0x37, 0x7e]);
        }
    }
    let mut tensors = vec![embed, norm("output_norm.weight", D)];
    for role in [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        tensors.push(q(&format!("blk.0.{role}.weight"), D));
    }
    for (role, n) in [
        ("attn_norm", D),
        ("ffn_norm", D),
        ("attn_q_norm", 48),
        ("attn_k_norm", 48),
    ] {
        tensors.push(norm(&format!("blk.0.{role}.weight"), n));
    }
    let path = tmp("mapped-q40.gguf");
    if base == 0 {
        std::fs::write(&path, build(&kv, &tensors, align)).unwrap();
    } else {
        let (head, chunks) = build_sparse(&kv, &tensors, align, base);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&head).unwrap();
        for (off, bytes) in chunks {
            file.seek(SeekFrom::Start((head.len() + off) as u64))
                .unwrap();
            file.write_all(&bytes).unwrap();
        }
    }
    path
}

fn embedding(model: &LlamaModel) -> &GgufWeight {
    let Linear::Gguf { w, .. } = model.embed.linear() else {
        panic!("expected GGUF embedding")
    };
    w
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn raw_words(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u32::from(u16::from_le_bytes(b)))
        .collect()
}

fn force_owned(path: &TmpPath, dev: Device) -> LlamaModel {
    Gguf::open_with_buffer_limit(path, dev, kernels::metal::PAGE_SIZE - 1)
        .unwrap()
        .load_model()
        .unwrap()
}

#[test]
fn mapped_q40_preserves_raw_edge_bits_offsets_and_lifetime() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = write_model(32, 0, 0, true);
    let sparse = write_model(32, 0, 17 << 30, true);
    let before = std::fs::read(&path).unwrap();

    for dev in [Device::Cpu, Device::Gpu] {
        let start = rustymetal::alloc::mapped_view_bytes();
        let gguf = Gguf::open(&path, dev).unwrap();
        let raw = gguf.raw_bytes("token_embd.weight").unwrap();
        let mapped_model = gguf.load_model().unwrap();
        let (owned_bytes, mapped_bytes) = mapped_model.weight_bytes_split();
        let mapped = embedding(&mapped_model);
        assert_eq!(mapped.format(), FORMAT);
        assert_eq!(mapped.planes().0.dtype(), Dtype::F16);
        assert_eq!(mapped.planes().0.shape(), &[V, ROW_BYTES / 2]);
        assert_eq!(mapped.distinct_planes().len(), 1);
        assert!(mapped.planes().0.is_mapped_weight());
        let view_bytes = (V + 2 * D) * ROW_BYTES; // embedding, output attention and FFN down
        assert_eq!(
            rustymetal::alloc::mapped_view_bytes() - start,
            view_bytes as isize
        );

        let copied_model = force_owned(&path, dev);
        let (copy_bytes, copy_mapped) = copied_model.weight_bytes_split();
        assert_eq!(copy_mapped, 0);
        assert_eq!(copy_bytes - owned_bytes, mapped_bytes);

        rustymetal::set_map_weight_files(false);
        let no_mmap = Gguf::open(&path, dev);
        rustymetal::set_map_weight_files(true);
        let no_mmap = no_mmap.unwrap();
        assert!(!no_mmap.is_mapped());
        let no_map_model = no_mmap.load_model().unwrap();

        let far = Gguf::open(&sparse, dev).unwrap();
        let far_model = far.load_model().unwrap();
        assert!(embedding(&far_model).planes().0.is_mapped_weight());
        let reference = reference::gguf::repack(FORMAT, &raw, V, D).unwrap();
        let expected: Vec<_> = (0..V * D)
            .map(|i| reference::gguf::dequant_f32(FORMAT, &reference, D, i / D, i % D).to_bits())
            .collect();
        let expected_qs = raw_words(&raw);
        for model in [&mapped_model, &copied_model, &no_map_model, &far_model] {
            let w = embedding(model);
            assert_eq!(
                bits(w.planes().0),
                expected_qs,
                "{dev:?} original carrier bytes"
            );
            assert_eq!(
                bits(&w.dequantize(Dtype::F32)),
                expected,
                "{dev:?} exact edge dequantization"
            );
            let slice = w.try_slice_rows(1, 5).unwrap();
            assert_eq!(slice.planes().0.offset(), 0);
            assert_eq!(
                bits(slice.planes().0),
                expected_qs[ROW_BYTES / 2..5 * ROW_BYTES / 2]
            );
        }
        let held = mapped.clone();
        drop((
            mapped_model,
            copied_model,
            no_map_model,
            far_model,
            gguf,
            far,
            no_mmap,
        ));
        assert_eq!(
            rustymetal::alloc::mapped_view_bytes() - start,
            raw.len() as isize
        );
        assert_eq!(bits(held.planes().0), expected_qs);
        drop(held);
        assert_eq!(rustymetal::alloc::mapped_view_bytes(), start);
    }
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn q40_two_mod_four_file_start_copies_without_changing_results() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut mapping = Vec::new();
    for pad in [0, 2] {
        let path = write_model(2, pad, 0, false);
        let model = Gguf::open(&path, Device::Gpu)
            .unwrap()
            .load_model()
            .unwrap();
        let copied = force_owned(&path, Device::Gpu);
        mapping.push(embedding(&model).planes().0.is_mapped_weight());
        assert_eq!(
            bits(embedding(&model).planes().0),
            bits(embedding(&copied).planes().0)
        );
        let forward =
            |m: &LlamaModel| bits(&m.forward(&[1, 3, 2, 5], &mut m.new_cache(), false).unwrap());
        assert_eq!(forward(&model), forward(&copied));

        let dev = Device::Gpu;
        let a = Array::from_slice(&[0.03125f32; 2 * D], &[2, D], dev).unwrap();
        let b = Array::from_slice(&[0.0625f32; 2 * V], &[V, 2], dev).unwrap();
        let adapter = LoraLayer::new(a, b, 0.5);
        let x = Array::from_slice(&[0.125f32; 3 * D], &[3, D], dev).unwrap();
        let dy = Array::from_slice(&[0.25f32; 3 * V], &[3, V], dev).unwrap();
        let adapted = |w: &GgufWeight| {
            let inputs = std::slice::from_ref(&x);
            let cotangents = std::slice::from_ref(&dy);
            let (y, dx) = rustymetal::grad::vjp(
                |p| Ok(vec![adapter.apply(&p[0], &p[0].try_gguf_matmul(w)?)?]),
                inputs,
                cotangents,
            )
            .unwrap();
            (bits(&y[0]), bits(&dx[0]))
        };
        assert_eq!(
            adapted(embedding(&model)),
            adapted(embedding(&copied)),
            "LoRA forward and dX"
        );
    }
    assert!(
        mapping.contains(&true) && mapping.contains(&false),
        "one GGUF data start is 2 mod 4: {mapping:?}"
    );
}

#[test]
fn q40_expert_views_and_odd_dora_norm_chunks() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x4403);
    let k = D;
    for (e, im) in [(1, 3), (3, 3), (3, 4)] {
        let raw = blocks(&mut rng, e * 2 * im * k / 32);
        let mut halves = [Vec::new(), Vec::new()];
        for expert in raw.chunks_exact(2 * im * ROW_BYTES) {
            let (gate, up) = expert.split_at(im * ROW_BYTES);
            halves[0].extend_from_slice(gate);
            halves[1].extend_from_slice(up);
        }
        for dev in [Device::Gpu, Device::Cpu] {
            let stack = GgufWeight::from_blocks(&raw, FORMAT, &[e, 2 * im, k], dev).unwrap();
            let parts = stack.try_split_expert_rows(&[im, im]).unwrap();
            assert_eq!(
                parts[0].distinct_planes()[0].shape(),
                stack.planes().0.shape()
            );
            let actual = parts[1].distinct_planes()[0].shape();
            assert_eq!(actual[0], if im % 2 == 0 { e * 2 * im } else { e * im });
            let expected = halves
                .iter()
                .map(|bytes| GgufWeight::from_blocks(bytes, FORMAT, &[e, im, k], dev).unwrap())
                .collect::<Vec<_>>();
            let x = Array::from_slice(&vec![0.25f32; 2 * k], &[1, 2, k], dev).unwrap();
            let indices = Array::from_indices(&[0, e as u32 - 1], &[1, 2], dev).unwrap();
            for (part, want) in parts.iter().zip(&expected) {
                assert_eq!(
                    bits(&x.try_gather_gguf_matmul(&indices, part).unwrap()),
                    bits(&x.try_gather_gguf_matmul(&indices, want).unwrap())
                );
            }
            assert_eq!(
                bits(
                    &x.try_gather_gguf_swiglu(&indices, &parts[0], &parts[1])
                        .unwrap()
                ),
                bits(
                    &x.try_gather_gguf_swiglu(&indices, &expected[0], &expected[1])
                        .unwrap()
                )
            );
        }
    }

    struct ResetChunkRows;
    impl Drop for ResetChunkRows {
        fn drop(&mut self) {
            DORA_NORM_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
        }
    }
    let _reset = ResetChunkRows;
    let path = write_model(32, 0, 0, false);
    let gpu = Gguf::open(&path, Device::Gpu)
        .unwrap()
        .load_model()
        .unwrap();
    let cpu = Gguf::open(&path, Device::Cpu)
        .unwrap()
        .load_model()
        .unwrap();
    let cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        use_dora: true,
        seed: 42,
        ..LoraConfig::all_linear()
    };
    DORA_NORM_CHUNK_ROWS_FORCE.store(256, Ordering::Relaxed);
    let whole = LoraAdapter::new(&gpu, cfg.clone()).unwrap();
    DORA_NORM_CHUNK_ROWS_FORCE.store(3, Ordering::Relaxed);
    let gpu = LoraAdapter::new(&gpu, cfg.clone()).unwrap();
    let cpu = LoraAdapter::new(&cpu, cfg).unwrap();
    for m in [
        Module::Q,
        Module::K,
        Module::V,
        Module::O,
        Module::Gate,
        Module::Up,
        Module::Down,
    ] {
        let magnitude =
            |adapter: &LoraAdapter| bits(adapter.get(0, m).unwrap().magnitude().unwrap());
        assert_eq!(
            magnitude(&gpu),
            magnitude(&whole),
            "{m:?} odd-row DoRA norm"
        );
        assert_eq!(
            magnitude(&gpu),
            magnitude(&cpu),
            "{m:?} DoRA cross-device parity"
        );
    }
}

/// Verifies `rx_gguf_seg_q4_0` 0-ULP Exact GPU == CPU QMV parity on `K` divisible by 32/64 but not
/// 128 (odd 2-byte-aligned block stride `K = 160 = 5*32` and Gemma 4 `down_exps` width `K = 704 = 22*32`).
#[test]
fn q40_exact_qmv_non_128_widths_match_cpu_0ulp() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng::new(0x40_704);
    for (n, k) in [(33usize, 160usize), (65, 704)] {
        let raw = blocks(&mut rng, n * (k / 32));
        let w_gpu = GgufWeight::from_blocks(&raw, FORMAT, &[n, k], Device::Gpu).unwrap();
        let w_cpu = GgufWeight::from_blocks(&raw, FORMAT, &[n, k], Device::Cpu).unwrap();
        let x_vals: Vec<f32> = (0..k).map(|_| rng.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x_gpu = Array::from_slice(&x_vals, &[1, k], Device::Gpu).unwrap().try_astype(dt).unwrap();
            let x_cpu = Array::from_slice(&x_vals, &[1, k], Device::Cpu).unwrap().try_astype(dt).unwrap();
            let y_gpu = x_gpu.try_gguf_matmul(&w_gpu).unwrap();
            let y_cpu = x_cpu.try_gguf_matmul(&w_cpu).unwrap();
            assert_eq!(bits(&y_gpu), bits(&y_cpu), "Exact Q4_0 QMV [{n}, {k}] {dt:?} GPU != CPU");
        }
    }
}
