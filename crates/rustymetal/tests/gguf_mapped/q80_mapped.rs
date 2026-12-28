#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verbatim zero-copy mapped Q8_0 layout tests (34 bytes = 17 LE `u16` elements per 32-weight
//! block, carried in a raw `Dtype::F16` 16-bit bit-carrier, 4-byte aligned `FileImage::u16_view`):
//!   1. Zero-copy mapped Q8_0 GGUF loading (`0` owned bytes for standalone mapped Q8_0 tensors,
//!      exact `mapped_view_bytes` delta, 0-ULP parity with buffer-limit copy / `--no-mmap` /
//!      windowed >16 GiB loads on GPU and CPU, file immutability, silent fallback on `2 mod 4`).
//!   2. Odd-block / odd-row `2 mod 4` alignment (`try_slice_rows`, `try_split_expert_rows`,
//!      odd-row DoRA 2-D and 3-D MoE `Prim::Copy` realignment), F16 carrier edge bit patterns
//!      (sNaN, qNaN, subnormal, `-0.0`, `±inf`), `IQ4_NL` decoupling regression, and pinned errors.
//!   3. Fast (`T1`) bitwise determinism, `qmv_add`, fused `act` (SwiGLU / GeGLU), dense `mm16`/`mm32`/`mm64`,
//!      MoE gather/SwiGLU, massive-activation non-cancelling guard, and Fast vs Exact bounds.

#[allow(unused_imports)]
pub(crate) use crate::gguf_writer;

use gguf_writer::{Md, T, build, build_sparse, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::alloc;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::lora::{DORA_NORM_CHUNK_ROWS_FORCE, LoraAdapter, LoraConfig, Module};
use rustymetal::moe::{Experts, MoeConfig, SparseMoe};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::{Array, Device, Error, GgufFormat, GgufWeight};
use std::sync::atomic::Ordering;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const D: usize = 256;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 512;
const V: usize = 256;
const L: usize = 2;

struct ChunkGuard;
impl Drop for ChunkGuard {
    fn drop(&mut self) {
        DORA_NORM_CHUNK_ROWS_FORCE.store(0, Ordering::Relaxed);
    }
}

/// Random Q8_0 blocks (34 B each) with moderate finite f16 `d` at bytes 0..2.
fn q80_blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 34);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..34).map(|_| r.next_u32() as u8).collect();
        let h = ((r.next_u32() & 1) << 15) as u16
            | ((5 + r.next_u32() % 5) << 10) as u16
            | (r.next_u32() & 0x3ff) as u16;
        b[0..2].copy_from_slice(&h.to_le_bytes());
        raw.extend(b);
    }
    raw
}

/// Random IQ4_NL blocks (18 B each) with moderate finite f16 `d` at bytes 0..2.
fn iq4nl_blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 18);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..18).map(|_| r.next_u32() as u8).collect();
        let h = ((r.next_u32() & 1) << 15) as u16
            | ((5 + r.next_u32() % 5) << 10) as u16
            | (r.next_u32() & 0x3ff) as u16;
        b[0..2].copy_from_slice(&h.to_le_bytes());
        raw.extend(b);
    }
    raw
}

fn f32s(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| r.uniform(0.9, 1.1).to_le_bytes()).collect()
}

fn write_q80_model_dims(
    align: usize,
    pad: usize,
    base: usize,
    (d, h, hkv, hd, f, v, layers): (usize, usize, usize, usize, usize, usize, usize),
) -> gguf_writer::TmpPath {
    let mut r = Rng::new(0x8800 + align as u64 + pad as u64 + d as u64);
    let k = |s: &str| format!("qwen3.{s}");
    let kvs: Vec<(String, Md)> = vec![
        ("general.architecture".into(), Md::Str("qwen3".into())),
        ("general.alignment".into(), Md::U32(align as u32)),
        ("general.name".into(), Md::Str("x".repeat(pad))),
        (k("block_count"), Md::U32(layers as u32)),
        (k("context_length"), Md::U32(4096)),
        (k("embedding_length"), Md::U32(d as u32)),
        (k("feed_forward_length"), Md::U32(f as u32)),
        (k("attention.head_count"), Md::U32(h as u32)),
        (k("attention.head_count_kv"), Md::U32(hkv as u32)),
        (k("attention.key_length"), Md::U32(hd as u32)),
        (k("attention.value_length"), Md::U32(hd as u32)),
        (k("rope.freq_base"), Md::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Md::F32(1e-6)),
        (k("vocab_size"), Md::U32(v as u32)),
    ];
    let q = |name: String, rows: usize, cols: usize, r: &mut Rng| T {
        name,
        ty: GgmlType::Q8_0,
        dims: vec![cols as u64, rows as u64],
        data: q80_blocks(r, rows * cols / 32),
    };
    let norm = |name: String, n: usize, r: &mut Rng| T { name, ty: GgmlType::F32, dims: vec![n as u64], data: f32s(r, n) };
    let mut t = vec![q("token_embd.weight".into(), v, d, &mut r), norm("output_norm.weight".into(), d, &mut r)];
    for i in 0..layers {
        for (m, rows, cols) in [
            ("attn_q", h * hd, d),
            ("attn_k", hkv * hd, d),
            ("attn_v", hkv * hd, d),
            ("attn_output", d, h * hd),
            ("ffn_gate", f, d),
            ("ffn_up", f, d),
            ("ffn_down", d, f),
        ] {
            t.push(q(format!("blk.{i}.{m}.weight"), rows, cols, &mut r));
        }
        for (m, n) in [("attn_norm", d), ("ffn_norm", d), ("attn_q_norm", hd), ("attn_k_norm", hd)] {
            t.push(norm(format!("blk.{i}.{m}.weight"), n, &mut r));
        }
    }
    let kv_refs: Vec<(&str, Md)> = kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let p = tmp("mapped-q80.gguf");
    if base == 0 {
        std::fs::write(&p, build(&kv_refs, &t, align)).unwrap();
    } else {
        use std::io::{Seek, SeekFrom, Write};
        let (head, chunks) = build_sparse(&kv_refs, &t, align, base);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&head).unwrap();
        let ds = head.len();
        for (off, bytes) in &chunks {
            f.seek(SeekFrom::Start((ds + off) as u64)).unwrap();
            f.write_all(bytes).unwrap();
        }
    }
    p
}

fn write_q80_model_at(align: usize, pad: usize, base: usize) -> gguf_writer::TmpPath {
    write_q80_model_dims(align, pad, base, (D, H, HKV, HD, F, V, L))
}

fn logits(m: &LlamaModel) -> Vec<u32> {
    m.forward(&[3u32, 17, 95, 0, 42, 7, 200], &mut m.new_cache(), false).unwrap().to_bits().unwrap()
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn max_abs_rel(got: &[f32], want: &[f32]) -> (f32, f32) {
    assert_eq!(got.len(), want.len());
    let mut max_abs = 0.0f32;
    let mut max_w = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite() && w.is_finite(), "non-finite: got={g}, want={w}");
        max_abs = max_abs.max((g - w).abs());
        max_w = max_w.max(w.abs());
    }
    (max_abs, max_abs / max_w.max(1.0))
}

/// Zero-copy mapped Q8_0: standalone mapped tensors allocate 0 owned bytes, track exact
/// `mapped_view_bytes`, match copy / `--no-mmap` / >16 GiB sparse window 0-ULP on GPU == CPU,
/// and leave the file untouched.
#[test]
fn in_place_q80_zero_copy_matches_copy_and_windowed_loads() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_q80_model_at(32, 3, 0);
    let before = fnv(&std::fs::read(&path).unwrap());

    let expected_unstacked_q80_bytes = (V * (D / 32) + L * (D * (H * HD / 32) + D * (F / 32))) * 34;
    let mut gpu_logits: Option<Vec<u32>> = None;
    for dev in [Device::Gpu, Device::Cpu] {
        alloc::clear_cache();
        let view0 = alloc::mapped_view_bytes();
        let g = Gguf::open(&path, dev).unwrap();
        assert!(g.is_mapped());
        let m = g.load_model().unwrap();
        let (owned, mapped) = m.weight_bytes_split();
        let view1 = alloc::mapped_view_bytes();
        let Linear::Gguf { w: emb_w, .. } = m.embed.linear() else { panic!("{dev:?}: expected Linear::Gguf") };
        assert_eq!(emb_w.format(), GgufFormat::Q8_0);
        assert_eq!(emb_w.planes().0.dtype(), Dtype::F16, "{dev:?}: raw 16-bit carrier");
        assert_eq!(emb_w.planes().0.shape(), &[V, 17 * (D / 32)]);
        assert!(emb_w.planes().0.is_mapped_weight());
        assert_eq!(emb_w.distinct_planes().len(), 1);
        assert_eq!(view1 - view0, expected_unstacked_q80_bytes as isize, "{dev:?}: exact mapped_view_bytes delta");

        let copy = Gguf::open_with_buffer_limit(&path, dev, kernels::metal::PAGE_SIZE - 1).unwrap();
        let c = copy.load_model().unwrap();
        let (c_owned, c_mapped) = c.weight_bytes_split();
        assert_eq!(c_mapped, 0, "{dev:?}: below-page limit copies every tensor");
        assert!(mapped >= expected_unstacked_q80_bytes, "{dev:?}: unstacked Q8_0 tensors mapped (mapped={mapped})");
        assert_eq!(c_owned - owned, mapped, "{dev:?}: mapped Q8_0 tensors allocate 0 owned bytes");
        let l_mapped = logits(&m);
        assert_eq!(l_mapped, logits(&c), "{dev:?}: mapped vs copy logits");
        if let Some(ref gl) = gpu_logits {
            assert_eq!(&l_mapped, gl, "GPU == CPU mapped Q8_0 logits");
        } else {
            gpu_logits = Some(l_mapped.clone());
        }

        rustymetal::set_map_weight_files(false);
        let no_mmap_g = Gguf::open(&path, dev);
        rustymetal::set_map_weight_files(true);
        let no_mmap_g = no_mmap_g.unwrap();
        assert!(!no_mmap_g.is_mapped());
        let no_mmap_m = no_mmap_g.load_model().unwrap();
        assert_eq!(no_mmap_m.weight_bytes_split().1, 0);
        assert_eq!(l_mapped, logits(&no_mmap_m), "{dev:?}: mapped vs --no-mmap logits");

        drop((m, c, no_mmap_m, g, copy, no_mmap_g));
        assert_eq!(alloc::mapped_view_bytes(), view0, "{dev:?}: mapped_view_bytes returns on drop");
    }

    // Sparse file past 16 GiB exercises windowed `FileImage::u16_view` with buffer-local `u32` offset.
    let far = write_q80_model_at(32, 3, 17 << 30);
    let (g_near, g_far) = (Gguf::open(&path, Device::Gpu).unwrap(), Gguf::open(&far, Device::Gpu).unwrap());
    let (m_near, m_far) = (g_near.load_model().unwrap(), g_far.load_model().unwrap());
    assert!(m_far.weight_bytes_split().1 > 0, "later window views Q8_0 tensors past 16 GiB");
    assert_eq!(logits(&m_near), logits(&m_far), "windowed >16 GiB Q8_0 logits");

    assert_eq!(fnv(&std::fs::read(&path).unwrap()), before, "mapped Q8_0 file must not be modified");
}

/// Misaligned Q8_0 tensors (file offset `2 mod 4`, not 4-byte aligned for Metal `set_buffer`)
/// silently fall back to an owned copy and produce 0-ULP identical model logits.
#[test]
fn misaligned_q80_tensor_falls_back_to_owned_copy() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut owned_by_pad = vec![];
    for pad in [0usize, 2] {
        let path = write_q80_model_at(2, pad, 0);
        let g = Gguf::open(&path, Device::Gpu).unwrap();
        let m = g.load_model().unwrap();
        let (owned, mapped) = m.weight_bytes_split();
        let c = Gguf::open_with_buffer_limit(&path, Device::Gpu, kernels::metal::PAGE_SIZE - 1).unwrap().load_model().unwrap();
        assert_eq!(logits(&m), logits(&c), "pad {pad}: logits differ");
        let Linear::Gguf { w: emb_w, .. } = m.embed.linear() else { panic!("expected Linear::Gguf") };
        assert!((emb_w.planes().0.offset() * emb_w.planes().0.dtype().size()).is_multiple_of(4));
        owned_by_pad.push((owned, mapped));
    }
    assert!(
        owned_by_pad.iter().any(|&(_, mapped)| mapped > 0) && owned_by_pad.iter().any(|&(_, mapped)| mapped == 0),
        "one header length keeps Q8_0 on 4 bytes (mapped), the other on 2-mod-4 (fallback): {owned_by_pad:?}"
    );
}

/// Odd-row `2 mod 4` alignment (`try_slice_rows`, `try_split_expert_rows`, odd-row DoRA 2-D and
/// 3-D MoE `Prim::Copy` realignment), F16 bit-carrier edge patterns (sNaN/qNaN/subnormal/`-0`/`±inf`),
/// `IQ4_NL` decoupling regression, and pinned Q8_0 error strings.
#[test]
fn q80_odd_row_expert_split_dora_f16_edges_and_iq4nl_regression() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x0dd8);

    // 1. Odd-block / odd-row `try_slice_rows` (N = 3, K = 96 -> 51 u16s/row -> row 1 is 2 mod 4 bytes).
    for (n, k) in [(3usize, 96usize), (5, 224)] {
        let raw = q80_blocks(&mut r, n * k / 32);
        let row_bytes = (k / 32) * 34;
        let xv: Vec<f32> = (0..33 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let gv: Vec<f32> = (0..5 * 2).map(|_| r.uniform(-1.0, 1.0)).collect();
        let mut prev_gpu: Option<Vec<Vec<u32>>> = None;
        for d in [Device::Gpu, Device::Cpu] {
            let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], d).unwrap();
            let sl = w.try_slice_rows(1, 3).unwrap();
            assert!((sl.planes().0.offset() * sl.planes().0.dtype().size()).is_multiple_of(4));
            let sl_ref = GgufWeight::from_blocks(&raw[row_bytes..3 * row_bytes], GgufFormat::Q8_0, &[2, k], d).unwrap();
            let mut results = vec![];
            for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
                let d_sl = bits(&sl.try_dequantize(dt).unwrap());
                assert_eq!(d_sl, bits(&sl_ref.try_dequantize(dt).unwrap()), "{d:?} n={n} k={k} {dt:?} slice dequant");
                results.push(d_sl);
                for m in [1usize, 2, 5, 17, 33] {
                    let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                    let y_sl = bits(&x.try_gguf_matmul(&sl).unwrap());
                    assert_eq!(y_sl, bits(&x.try_gguf_matmul(&sl_ref).unwrap()), "{d:?} n={n} k={k} m={m} {dt:?} slice mm");
                    results.push(y_sl);
                }
                let x5 = Array::from_slice(&xv[..5 * k], &[5, k], d).unwrap().astype(dt);
                let g5 = Array::from_slice(&gv, &[5, 2], d).unwrap().astype(dt);
                let sc = sl.clone();
                let (_, dx) = rustymetal::grad::vjp(move |p| Ok(vec![p[0].try_gguf_matmul(&sc)?]), &[x5], &[g5]).unwrap();
                results.push(bits(&dx[0]));
            }
            if let Some(ref gpu_res) = prev_gpu {
                assert_eq!(&results, gpu_res, "n={n} k={k}: GPU != CPU on odd-row Q8_0");
            } else {
                prev_gpu = Some(results);
            }
        }
    }

    // 2. Odd-expert split (`E in {1, 3}, N=6 -> [3, 3], K=96` -> part 1 at 3*51*2=306 B (2 mod 4) -> Prim::Copy)
    //    vs even-expert split (`E=3, N=8 -> [4, 4], K=96` -> both parts stay zero-copy views).
    for (e, im, k, expect_part1_view) in [(1usize, 3usize, 96usize, false), (3, 3, 96, false), (3, 4, 96, true)] {
        let row_bytes = (k / 32) * 34;
        let g_raw = q80_blocks(&mut r, e * im * k / 32);
        let u_raw = q80_blocks(&mut r, e * im * k / 32);
        let mut fused_raw = Vec::with_capacity(g_raw.len() + u_raw.len());
        for ex in 0..e {
            fused_raw.extend_from_slice(&g_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
            fused_raw.extend_from_slice(&u_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
        }
        for d in [Device::Gpu, Device::Cpu] {
            let fused = GgufWeight::from_blocks(&fused_raw, GgufFormat::Q8_0, &[e, 2 * im, k], d).unwrap();
            let g = GgufWeight::from_blocks(&g_raw, GgufFormat::Q8_0, &[e, im, k], d).unwrap();
            let u = GgufWeight::from_blocks(&u_raw, GgufFormat::Q8_0, &[e, im, k], d).unwrap();
            let parts = fused.try_split_expert_rows(&[im, im]).unwrap();
            let (vg, vu) = (&parts[0], &parts[1]);
            let fq = fused.distinct_planes()[0];
            assert_eq!(vg.distinct_planes()[0].shape(), fq.shape(), "part 0 stays a view");
            if expect_part1_view {
                assert_eq!(vu.distinct_planes()[0].shape(), fq.shape(), "even-prefix part 1 stays a view");
            } else {
                assert_eq!(vu.distinct_planes()[0].shape(), &[e * im, 17 * (k / 32)], "odd-prefix part 1 copies");
                assert_eq!(vu.planes().0.offset(), 0);
            }
            let xv: Vec<f32> = (0..6 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
            let ix = Array::from_indices(&[0u32, (e - 1) as u32, 0, (e - 1) as u32, 0, (e - 1) as u32], &[3, 2], d).unwrap();
            let x = Array::from_slice(&xv, &[3, 2, k], d).unwrap();
            assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, vg).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, &g).unwrap()));
            assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, vu).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, &u).unwrap()));
            assert_eq!(bits(&x.try_gather_gguf_swiglu(&ix, vg, vu).unwrap()), bits(&x.try_gather_gguf_swiglu(&ix, &g, &u).unwrap()));
        }
    }

    // 3. Odd-row DoRA slice (`lora/dora.rs` Trap 2): K = 96 (51 u16s/row) with odd chunk = 3
    //    hits `r0 = 3` (`3 * 51 * 2 = 306`, `2 mod 4` bytes) on BOTH `DoraBase::Gguf2d` and
    //    `DoraBase::ExpertsGguf`. GPU chunk=3 must succeed and match GPU chunk=256 and CPU 0-ULP.
    {
        let _chunk_guard = ChunkGuard;
        let path_odd = write_q80_model_dims(32, 0, 0, (96, 2, 2, 48, 96, 32, 1));
        let dcfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 42, ..LoraConfig::all_linear() };
        let m_gpu = Gguf::open(&path_odd, Device::Gpu).unwrap().load_model().unwrap();
        let m_cpu = Gguf::open(&path_odd, Device::Cpu).unwrap().load_model().unwrap();
        DORA_NORM_CHUNK_ROWS_FORCE.store(256, Ordering::Relaxed);
        let ad_ref = LoraAdapter::new(&m_gpu, dcfg.clone()).unwrap();
        DORA_NORM_CHUNK_ROWS_FORCE.store(3, Ordering::Relaxed);
        let ad_gpu_odd = LoraAdapter::new(&m_gpu, dcfg.clone()).unwrap();
        let ad_cpu_odd = LoraAdapter::new(&m_cpu, dcfg.clone()).unwrap();
        for module in [Module::Q, Module::K, Module::V, Module::O, Module::Gate, Module::Up, Module::Down] {
            let b_ref = bits(ad_ref.get(0, module).unwrap().magnitude().unwrap());
            let b_gpu = bits(ad_gpu_odd.get(0, module).unwrap().magnitude().unwrap());
            let b_cpu = bits(ad_cpu_odd.get(0, module).unwrap().magnitude().unwrap());
            assert_eq!(b_gpu, b_ref, "2-D DoRA {module:?}: chunk=3 (2 mod 4) != chunk=256");
            assert_eq!(b_gpu, b_cpu, "2-D DoRA {module:?}: GPU != CPU");
        }

        // Also cover `DoraBase::ExpertsGguf` with odd `total_out = 5` & `K = 96` (expert 1 starts at row 5 -> 2 mod 4 bytes).
        let (ne, im_odd, kd) = (3usize, 5usize, 96usize);
        let g_raw = q80_blocks(&mut r, ne * im_odd * kd / 32);
        let u_raw = q80_blocks(&mut r, ne * im_odd * kd / 32);
        let d_dense = Array::from_slice(&(0..ne * kd * im_odd).map(|_| r.uniform(-0.2, 0.2)).collect::<Vec<_>>(), &[ne, kd, im_odd], Device::Gpu).unwrap();
        let gate_w = Array::from_slice(&(0..ne * kd).map(|_| r.uniform(-0.2, 0.2)).collect::<Vec<_>>(), &[ne, kd], Device::Gpu).unwrap();
        let mut moe_gpu = Gguf::open(&path_odd, Device::Gpu).unwrap().load_model().unwrap();
        let mut moe_cpu = Gguf::open(&path_odd, Device::Cpu).unwrap().load_model().unwrap();
        let make_moe = |dev: Device| {
            FeedForward::Moe(Box::new(SparseMoe {
                router: Linear::Dense { w: gate_w.on(dev), bias: None },
                gate: Experts::Gguf { w: GgufWeight::from_blocks(&g_raw, GgufFormat::Q8_0, &[ne, im_odd, kd], dev).unwrap() },
                up: Experts::Gguf { w: GgufWeight::from_blocks(&u_raw, GgufFormat::Q8_0, &[ne, im_odd, kd], dev).unwrap() },
                down: Experts::Dense { w: d_dense.on(dev) },
                top_k: 2,
                norm_topk_prob: true,
                sigmoid_pre_input: false,
                v3_routing: Default::default(),
                exp_probs_b: None,
                shared: None,
            }))
        };
        let moe_conf = MoeConfig {
            num_experts: ne,
            num_experts_per_tok: 2,
            moe_intermediate_size: im_odd,
            shared_intermediate_size: None,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            mlp_only_layers: vec![],
            sigmoid_pre_input: false,
            v3_routing: Default::default(),
        };
        moe_gpu.config.moe = Some(moe_conf.clone());
        moe_cpu.config.moe = Some(moe_conf);
        moe_gpu.layers[0].mlp = make_moe(Device::Gpu);
        moe_cpu.layers[0].mlp = make_moe(Device::Cpu);
        let moe_cfg = LoraConfig { r: 2, alpha: 4.0, use_dora: true, seed: 43, ..LoraConfig::all_linear() };
        DORA_NORM_CHUNK_ROWS_FORCE.store(3, Ordering::Relaxed);
        let ad_moe_g = LoraAdapter::new(&moe_gpu, moe_cfg.clone()).unwrap();
        let ad_moe_c = LoraAdapter::new(&moe_cpu, moe_cfg).unwrap();
        for module in [Module::Gate, Module::Up] {
            assert_eq!(
                bits(ad_moe_g.get(0, module).unwrap().magnitude().unwrap()),
                bits(ad_moe_c.get(0, module).unwrap().magnitude().unwrap()),
                "3-D MoE DoRA {module:?}: odd-row GPU != CPU"
            );
        }
    }

    // 4. Raw F16 bit-carrier safety: sNaN/qNaN/subnormal/`-0`/`±inf` in both `d` and `qs` bytes.
    {
        let edge_scales: [u16; 8] = [0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0x7c00, 0xfc00, 0x7c01];
        let payload_u16s: [u16; 16] = [
            0x7c01, 0x7e37, 0xfe55, 0x7c00, 0xfc00, 0x8000, 0x0000, 0x0001,
            0x03ff, 0x83ff, 0x7fff, 0xffff, 0x807f, 0x7f80, 0x01ff, 0xff01,
        ];
        let mut raw = Vec::with_capacity(edge_scales.len() * 34);
        for &d_bits in &edge_scales {
            raw.extend_from_slice(&d_bits.to_le_bytes());
            for &u in &payload_u16s {
                raw.extend_from_slice(&u.to_le_bytes());
            }
        }
        let planes = reference::gguf::repack(GgufFormat::Q8_0, &raw, edge_scales.len(), 32).unwrap();
        let want_f32: Vec<u32> = (0..edge_scales.len() * 32)
            .map(|i| reference::gguf::dequant_f32(GgufFormat::Q8_0, &planes, 32, i / 32, i % 32).to_bits())
            .collect();
        for dev in [Device::Gpu, Device::Cpu] {
            let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[edge_scales.len(), 32], dev).unwrap();
            assert_eq!(bits(&w.try_dequantize(Dtype::F32).unwrap()), want_f32, "{dev:?} F16 edge dequant");
            // Raw 16-bit payload survives odd-row slice copy bit-for-bit untouched.
            let sl = w.try_slice_rows(1, 4).unwrap();
            let got_qs = sl.planes().0.to_bits().unwrap();
            let want_qs: Vec<u32> = raw[34..4 * 34]
                .as_chunks::<2>().0.iter().map(|c| u32::from(u16::from_le_bytes(*c))).collect();
            assert_eq!(got_qs, want_qs, "{dev:?} F16 carrier bits preserved across odd-row Prim::Copy");
        }
    }

    // 5. Trap 1 (`IQ4_NL` decoupling regression): T2 0-ULP GPU == CPU == reference and T1 finite/accurate.
    {
        let (n, k) = (19usize, 128usize);
        let raw = iq4nl_blocks(&mut r, n * k / 32);
        let planes = reference::gguf::repack(GgufFormat::IQ4NL, &raw, n, k).unwrap();
        assert_eq!(planes.meta.len(), n * (k / 32), "IQ4_NL stays planar");
        let wg = GgufWeight::from_blocks(&raw, GgufFormat::IQ4NL, &[n, k], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw, GgufFormat::IQ4NL, &[n, k], Device::Cpu).unwrap();
        let ref_dq: Vec<u32> = (0..n * k)
            .map(|i| reference::gguf::dequant_f32(GgufFormat::IQ4NL, &planes, k, i / k, i % k).to_bits())
            .collect();
        assert_eq!(bits(&wg.try_dequantize(Dtype::F32).unwrap()), ref_dq, "IQ4_NL GPU dequant != ref");
        assert_eq!(bits(&wc.try_dequantize(Dtype::F32).unwrap()), ref_dq, "IQ4_NL CPU dequant != ref");
        let xv: Vec<f32> = (0..33 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        for m in [1usize, 4, 33] {
            let xg = Array::from_slice(&xv[..m * k], &[m, k], Device::Gpu).unwrap();
            let xc = Array::from_slice(&xv[..m * k], &[m, k], Device::Cpu).unwrap();
            let yg = xg.try_gguf_matmul(&wg).unwrap();
            let yc = xc.try_gguf_matmul(&wc).unwrap();
            assert_eq!(bits(&yg), bits(&yc), "IQ4_NL T2 M={m} GPU != CPU");
            let yf = xg.try_fast_gguf_matmul(&wg).unwrap();
            let (_, rel) = max_abs_rel(&yf.to_vec().unwrap(), &yc.to_vec().unwrap());
            assert!(rel < 1.5e-2, "IQ4_NL T1 M={m} rel={rel}");
        }
        // MoE IQ4_NL T2 + T1
        let raw3 = iq4nl_blocks(&mut r, 3 * n * k / 32);
        let w3g = GgufWeight::from_blocks(&raw3, GgufFormat::IQ4NL, &[3, n, k], Device::Gpu).unwrap();
        let w3c = GgufWeight::from_blocks(&raw3, GgufFormat::IQ4NL, &[3, n, k], Device::Cpu).unwrap();
        let xm_g = Array::from_slice(&xv[..6 * k], &[3, 2, k], Device::Gpu).unwrap();
        let xm_c = Array::from_slice(&xv[..6 * k], &[3, 2, k], Device::Cpu).unwrap();
        let ix_g = Array::from_indices(&[0u32, 2, 1, 0, 2, 1], &[3, 2], Device::Gpu).unwrap();
        let ix_c = Array::from_indices(&[0u32, 2, 1, 0, 2, 1], &[3, 2], Device::Cpu).unwrap();
        let mg = xm_g.try_gather_gguf_matmul(&ix_g, &w3g).unwrap();
        let mc = xm_c.try_gather_gguf_matmul(&ix_c, &w3c).unwrap();
        assert_eq!(bits(&mg), bits(&mc), "IQ4_NL MoE T2 GPU != CPU");
        let mf = xm_g.try_fast_gather_gguf_matmul(&ix_g, &w3g).unwrap();
        let (_, rel) = max_abs_rel(&mf.to_vec().unwrap(), &mc.to_vec().unwrap());
        assert!(rel < 1.5e-2, "IQ4_NL MoE T1 rel={rel}");
    }

    // 6. Pinned error strings for Q8_0.
    let d = Device::Cpu;
    assert!(matches!(GgufWeight::from_blocks(&[], GgufFormat::Q8_0, &[1, 31], d),
        Err(Error::InvalidArgument(m)) if m == "q8_0: K = 31 must be a positive multiple of 32"));
    assert!(matches!(GgufWeight::from_blocks(&[0u8; 33], GgufFormat::Q8_0, &[1, 32], d),
        Err(Error::InvalidArgument(m)) if m == "q8_0: 33 bytes for [1, 32], expected 34"));
    let w3 = GgufWeight::from_blocks(&vec![0u8; 2 * 4 * 34], GgufFormat::Q8_0, &[2, 4, 32], d).unwrap();
    assert!(matches!(w3.try_split_expert_rows(&[2, 1]),
        Err(Error::InvalidArgument(m)) if m == "GGUF split_expert_rows [2, 1] of [2, 4, 32] (Q8_0, view: false)"));
}

/// Fast (`T1`) Q8_0: 0-ULP repeat determinism, `qmv_add` 0-ULP vs unfused, fused `act` (SwiGLU / GeGLU),
/// dense `M in {1, 2, 4, 5, 17, 33, 64}`, MoE gather/SwiGLU, and massive-activation non-cancelling guard.
#[test]
fn q80_t1_fast_accuracy_determinism_qmv_add_act_moe_and_non_cancelling() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x7180);
    let d = Device::Gpu;

    for (n, k) in [(37usize, 96usize), (40, 256)] {
        let raw = q80_blocks(&mut r, n * k / 32);
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], d).unwrap();
        let xv: Vec<f32> = (0..64 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let rv: Vec<f32> = (0..n).map(|_| r.uniform(-0.5, 0.5)).collect();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let tol = match dt {
                Dtype::F32 => 5e-3,
                Dtype::F16 => 1.5e-2,
                Dtype::BF16 => 3.5e-2,
                _ => unreachable!(),
            };
            for m in [1usize, 2, 4, 5, 17, 33, 64] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                let y1 = x.try_fast_gguf_matmul(&w).unwrap();
                let y2 = x.try_fast_gguf_matmul(&w).unwrap();
                assert_eq!(bits(&y1), bits(&y2), "Q8_0 T1 repeat n={n} k={k} m={m} {dt:?}");
                let want = x.try_gguf_matmul(&w).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let (_, rel) = max_abs_rel(&got, &want);
                assert!(rel < tol, "Q8_0 T1 n={n} k={k} m={m} {dt:?}: rel={rel} >= {tol}");
                if m == 1 {
                    let res = Array::from_slice(&rv, &[1, n], d).unwrap().astype(dt);
                    let fused = x.try_fast_gguf_matmul_add(&w, &res).unwrap();
                    let unfused = &y1 + &res;
                    assert_eq!(bits(&fused), bits(&unfused), "Q8_0 T1 qmv_add 0-ULP n={n} k={k} {dt:?}");
                }
            }
        }
        // Fused `try_fast_gguf_act` (SwiGLU & GeGLU) at M=1 (q80_act) and M=33 (mm64_act / mm32)
        let raw_gu = q80_blocks(&mut r, 2 * n * k / 32);
        let w_gu = GgufWeight::from_blocks(&raw_gu, GgufFormat::Q8_0, &[2 * n, k], d).unwrap();
        let wg = w_gu.try_slice_rows(0, n).unwrap();
        let wu = w_gu.try_slice_rows(n, 2 * n).unwrap();
        for is_geglu in [false, true] {
            for m in [1usize, 33] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(Dtype::F16);
                let y1 = x.try_fast_gguf_act(&w_gu, is_geglu).unwrap();
                let y2 = x.try_fast_gguf_act(&w_gu, is_geglu).unwrap();
                assert_eq!(bits(&y1), bits(&y2), "Q8_0 act repeat geglu={is_geglu} m={m}");
                let ref_g = x.try_gguf_matmul(&wg).unwrap();
                let ref_u = x.try_gguf_matmul(&wu).unwrap();
                let want = if is_geglu {
                    rustymetal::gemma4::geglu(&ref_g, &ref_u).unwrap()
                } else {
                    Array::try_swiglu(&ref_g, &ref_u).unwrap()
                }
                .try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let got = y1.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
                let (_, rel) = max_abs_rel(&got, &want);
                assert!(rel < 2e-2, "Q8_0 act geglu={is_geglu} m={m} n={n} k={k}: rel={rel}");
            }
        }
    }

    // Massive-activation non-overflow guard in `t1_q80_half_dot` (`math_mode(safe)` pre-scaled `char4 * d`):
    // `d = 2^-14` (`0x0400`), `q = 127`, `x = 1e36` -> `q * x` would overflow F32 if unscaled,
    // while `(q * d) * x` stays finite (~`7.75e33`).
    {
        let mut blk = [0u8; 34];
        blk[0..2].copy_from_slice(&0x0400u16.to_le_bytes()); // d = 2^-14
        blk[2..34].fill(127u8);
        let w = GgufWeight::from_blocks(&blk, GgufFormat::Q8_0, &[1, 32], d).unwrap();
        let x = Array::from_slice(&[1e36f32; 32], &[1, 32], d).unwrap();
        let got = x.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
        let want = x.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
        assert!(got[0].is_finite() && want[0].is_finite(), "pre-scaled Q8_0 dot must stay finite: got={} want={}", got[0], want[0]);
        let (_, rel) = max_abs_rel(&got, &want);
        assert!(rel < 1e-5, "Q8_0 massive-activation non-overflow rel={rel}");
    }
}
