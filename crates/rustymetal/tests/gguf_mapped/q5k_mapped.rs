#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verbatim zero-copy mapped Q5_K layout tests (176 bytes = 44 LE `u32` words per 256-element
//! super-block, `Dtype::U32`, 16-byte aligned `FileImage::words_view`):
//!   1. Zero-copy mapped Q5_K GGUF loading (`0` owned bytes for standalone mapped Q5_K tensors,
//!      exact `mapped_view_bytes` delta, 0-ULP parity with buffer-limit copy / `--no-mmap` /
//!      windowed >16 GiB loads on GPU and CPU, file immutability, silent fallback on 8-mod-16).
//!   2. Exact (`T2`) 0-ULP GPU == CPU == `reference::gguf::dequant_f32` across all 32 5-bit codes,
//!      all 8 sub-blocks, F16 edge scales (subnormal, `-0.0`, `d*sc > 65504` overflow, NaN),
//!      `try_slice_rows`, `try_split_expert_rows` (`w_es = 2*I`, zero-copy views on odd/even `I`),
//!      and pinned error strings.
//!   3. Fast (`T1`) bitwise determinism, `qmv_add`, fused `act` (SwiGLU / GeGLU), MoE gather/SwiGLU,
//!      massive-activation non-cancelling guard, and Fast vs Exact bounds matching `deq_tiles.rs`.

#[allow(unused_imports)]
pub(crate) use crate::gguf_writer;

use gguf_writer::{Md, T, build, build_sparse, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::alloc;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::{Array, Device, Error, GgufFormat, GgufWeight};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const D: usize = 256;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 512;
const V: usize = 256;
const L: usize = 2;

/// Random Q5_K blocks (176 B each) with moderate finite f16 `d` / `dmin` at bytes 0..4.
fn q5k_blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 176);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..176).map(|_| r.next_u32() as u8).collect();
        for o in [0usize, 2] {
            let h = ((r.next_u32() & 1) << 15) as u16
                | ((3 + r.next_u32() % 5) << 10) as u16
                | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn make_q5k_block(
    d_bits: u16,
    dmin_bits: u16,
    sc: [u8; 8],
    mn: [u8; 8],
    qh: [u8; 32],
    qs: [u8; 128],
) -> [u8; 176] {
    let mut blk = [0u8; 176];
    blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_bits.to_le_bytes());
    let mut s = [0u8; 12];
    for j in 0..4 {
        s[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        s[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
        s[j + 8] = (sc[j + 4] & 0xf) | ((mn[j + 4] & 0xf) << 4);
    }
    blk[4..16].copy_from_slice(&s);
    blk[16..48].copy_from_slice(&qh);
    blk[48..176].copy_from_slice(&qs);
    blk
}

fn f32s(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| r.uniform(0.9, 1.1).to_le_bytes()).collect()
}

fn write_q5k_model_at(align: usize, pad: usize, base: usize) -> gguf_writer::TmpPath {
    let mut r = Rng::new(0x5500 + align as u64 + pad as u64);
    let k = |s: &str| format!("qwen3.{s}");
    let kvs: Vec<(String, Md)> = vec![
        ("general.architecture".into(), Md::Str("qwen3".into())),
        ("general.alignment".into(), Md::U32(align as u32)),
        ("general.name".into(), Md::Str("x".repeat(pad))),
        (k("block_count"), Md::U32(L as u32)),
        (k("context_length"), Md::U32(4096)),
        (k("embedding_length"), Md::U32(D as u32)),
        (k("feed_forward_length"), Md::U32(F as u32)),
        (k("attention.head_count"), Md::U32(H as u32)),
        (k("attention.head_count_kv"), Md::U32(HKV as u32)),
        (k("attention.key_length"), Md::U32(HD as u32)),
        (k("attention.value_length"), Md::U32(HD as u32)),
        (k("rope.freq_base"), Md::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Md::F32(1e-6)),
        (k("vocab_size"), Md::U32(V as u32)),
    ];
    let q = |name: String, rows: usize, cols: usize, r: &mut Rng| T {
        name,
        ty: GgmlType::Q5_K,
        dims: vec![cols as u64, rows as u64],
        data: q5k_blocks(r, rows * cols / 256),
    };
    let norm = |name: String, n: usize, r: &mut Rng| T { name, ty: GgmlType::F32, dims: vec![n as u64], data: f32s(r, n) };
    let mut t = vec![q("token_embd.weight".into(), V, D, &mut r), norm("output_norm.weight".into(), D, &mut r)];
    for i in 0..L {
        for (m, rows, cols) in [
            ("attn_q", H * HD, D),
            ("attn_k", HKV * HD, D),
            ("attn_v", HKV * HD, D),
            ("attn_output", D, H * HD),
            ("ffn_gate", F, D),
            ("ffn_up", F, D),
            ("ffn_down", D, F),
        ] {
            t.push(q(format!("blk.{i}.{m}.weight"), rows, cols, &mut r));
        }
        for (m, n) in [("attn_norm", D), ("ffn_norm", D), ("attn_q_norm", HD), ("attn_k_norm", HD)] {
            t.push(norm(format!("blk.{i}.{m}.weight"), n, &mut r));
        }
    }
    let kv_refs: Vec<(&str, Md)> = kvs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let p = tmp("mapped-q5k.gguf");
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

/// Zero-copy mapped Q5_K: standalone mapped tensors allocate 0 owned bytes, track exact
/// `mapped_view_bytes`, match copy / `--no-mmap` / >16 GiB sparse window 0-ULP on GPU == CPU,
/// and leave the file untouched.
#[test]
fn in_place_q5k_zero_copy_matches_copy_and_windowed_loads() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_q5k_model_at(32, 3, 0);
    let before = fnv(&std::fs::read(&path).unwrap());

    let expected_unstacked_q5k_bytes = (V * (D / 256) + L * (D * (H * HD / 256) + D * (F / 256))) * 176;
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
        assert_eq!(emb_w.format(), GgufFormat::Q5K);
        assert_eq!(emb_w.planes().0.dtype(), Dtype::U32);
        assert_eq!(emb_w.planes().0.shape(), &[V, 44 * (D / 256)]);
        assert!(emb_w.planes().0.is_mapped_weight());
        assert_eq!(emb_w.distinct_planes().len(), 1);
        assert_eq!(view1 - view0, expected_unstacked_q5k_bytes as isize, "{dev:?}: exact mapped_view_bytes delta");

        let copy = Gguf::open_with_buffer_limit(&path, dev, kernels::metal::PAGE_SIZE - 1).unwrap();
        let c = copy.load_model().unwrap();
        let (c_owned, c_mapped) = c.weight_bytes_split();
        assert_eq!(c_mapped, 0, "{dev:?}: below-page limit copies every tensor");
        assert!(mapped >= expected_unstacked_q5k_bytes, "{dev:?}: unstacked Q5_K tensors mapped (mapped={mapped})");
        assert_eq!(c_owned - owned, mapped, "{dev:?}: mapped Q5_K tensors allocate 0 owned bytes");
        let l_mapped = logits(&m);
        assert_eq!(l_mapped, logits(&c), "{dev:?}: mapped vs copy logits");
        if let Some(ref gl) = gpu_logits {
            assert_eq!(&l_mapped, gl, "GPU == CPU mapped Q5_K logits");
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

    // Sparse file past 16 GiB exercises windowed `FileImage::words_view` with buffer-local `u32` offset.
    let far = write_q5k_model_at(32, 3, 17 << 30);
    let (g_near, g_far) = (Gguf::open(&path, Device::Gpu).unwrap(), Gguf::open(&far, Device::Gpu).unwrap());
    let words = g_far.raw_words("token_embd.weight").unwrap();
    assert!(words.offset() <= u32::MAX as usize && words.offset() < (17 << 28), "buffer-local offset, got {}", words.offset());
    let (m_near, m_far) = (g_near.load_model().unwrap(), g_far.load_model().unwrap());
    assert!(m_far.weight_bytes_split().1 > 0, "later window views Q5_K tensors past 16 GiB");
    assert_eq!(logits(&m_near), logits(&m_far), "windowed >16 GiB Q5_K logits");

    assert_eq!(fnv(&std::fs::read(&path).unwrap()), before, "mapped Q5_K file must not be modified");
}

/// Misaligned Q5_K tensors (file offset `8 mod 16`, not 16-byte aligned for `words_view`) silently
/// fall back to an owned copy and produce 0-ULP identical model logits.
#[test]
fn misaligned_q5k_tensor_falls_back_to_owned_copy() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut owned_by_pad = vec![];
    for pad in [0usize, 8] {
        let path = write_q5k_model_at(8, pad, 0);
        let g = Gguf::open(&path, Device::Gpu).unwrap();
        let m = g.load_model().unwrap();
        let (owned, mapped) = m.weight_bytes_split();
        let c = Gguf::open_with_buffer_limit(&path, Device::Gpu, kernels::metal::PAGE_SIZE - 1).unwrap().load_model().unwrap();
        assert_eq!(logits(&m), logits(&c), "pad {pad}: logits differ");
        let Linear::Gguf { w: emb_w, .. } = m.embed.linear() else { panic!("expected Linear::Gguf") };
        assert!((emb_w.planes().0.offset() * 4).is_multiple_of(16));
        owned_by_pad.push((owned, mapped));
    }
    assert!(
        owned_by_pad.iter().any(|&(_, mapped)| mapped > 0) && owned_by_pad.iter().any(|&(_, mapped)| mapped == 0),
        "one header length keeps Q5_K on 16 bytes (mapped), the other on 8-mod-16 (fallback): {owned_by_pad:?}"
    );
}

/// Exact (`T2`) 0-ULP GPU == CPU == `reference::gguf::dequant_f32` on F16 edge scales (subnormal,
/// `-0.0`, `d*sc > 65504` overflow, NaN payload), `try_slice_rows`, `try_split_expert_rows` (`w_es`),
/// and pinned error strings.
#[test]
fn q5k_exact_dequant_f16_edges_expert_split_and_pinned_errors() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 4 rows x 512 cols (2 super-blocks/row): normal, overflow `d*sc > 65504`, subnormal `d`/`dmin`, NaN / `-0.0`
    let (n, k) = (4usize, 512usize);
    let mut raw = Vec::with_capacity(n * 2 * 176);
    for row in 0..n {
        for sb in 0..2usize {
            let (d, dmin, sc, mn) = match row {
                0 => (0x3400u16, 0x3000u16, [1, 7, 15, 31, 42, 51, 58, 63], [2, 5, 11, 19, 29, 37, 49, 61]),
                1 => (0x6800u16, 0x6800u16, [60, 48, 36, 40, 52, 44, 56, 60], [59, 47, 35, 39, 51, 43, 55, 59]),
                2 => (0x0040u16, 0x0080u16, [17, 23, 31, 45, 53, 59, 61, 63], [3, 9, 13, 21, 27, 33, 41, 55]),
                _ => (if sb == 0 { 0x8000u16 } else { 0x7e55u16 }, 0x8000u16, [1, 2, 3, 4, 5, 6, 7, 8], [0, 1, 2, 3, 4, 5, 6, 7]),
            };
            let mut qh = [0u8; 32];
            let mut qs = [0u8; 128];
            if row == 1 {
                qs.fill(0x11);
            } else {
                for (i, slot) in qh.iter_mut().enumerate() {
                    *slot = ((i * 37 + row * 19 + sb * 73 + 0xa5) & 0xff) as u8;
                }
                for (i, slot) in qs.iter_mut().enumerate() {
                    let lo = ((i + row * 5 + sb * 3) & 0xf) as u8;
                    let hi = ((15 - (i & 0xf) + row * 7 + sb * 11) & 0xf) as u8;
                    *slot = lo | (hi << 4);
                }
            }
            raw.extend_from_slice(&make_q5k_block(d, dmin, sc, mn, qh, qs));
        }
    }
    let planes = reference::gguf::repack(GgufFormat::Q5K, &raw, n, k).unwrap();
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let want: Vec<u32> = (0..n * k)
            .map(|i| dt.store(reference::gguf::dequant_f32(GgufFormat::Q5K, &planes, k, i / k, i % k)))
            .collect();
        for dev in [Device::Gpu, Device::Cpu] {
            let w = GgufWeight::from_blocks(&raw, GgufFormat::Q5K, &[n, k], dev).unwrap();
            let got = bits(&w.try_dequantize(dt).unwrap());
            assert_eq!(got, want, "{dev:?} {dt:?}: 0-ULP mismatch vs reference::gguf::dequant_f32");
            // Row slice (row 1..3 -> offset = 88 u32s = 352 B, 16-byte aligned view)
            let sl = w.try_slice_rows(1, 3).unwrap();
            assert!((sl.planes().0.offset() * 4).is_multiple_of(16));
            assert_eq!(bits(&sl.try_dequantize(dt).unwrap()), want[k..3 * k], "{dev:?} {dt:?} slice");
        }
    }

    // `try_split_expert_rows` (`w_es = 2 * im`): 176 B/SB is 16-byte aligned for BOTH odd and even `im`!
    let mut r = Rng::new(0x5e71);
    for (e, im, k_e) in [(1usize, 3usize, 256usize), (3, 3, 256), (3, 4, 512)] {
        let row_bytes = (k_e / 256) * 176;
        let g_raw = q5k_blocks(&mut r, e * im * k_e / 256);
        let u_raw = q5k_blocks(&mut r, e * im * k_e / 256);
        let mut fused_raw = Vec::with_capacity(g_raw.len() + u_raw.len());
        for ex in 0..e {
            fused_raw.extend_from_slice(&g_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
            fused_raw.extend_from_slice(&u_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
        }
        for dev in [Device::Gpu, Device::Cpu] {
            let fused = GgufWeight::from_blocks(&fused_raw, GgufFormat::Q5K, &[e, 2 * im, k_e], dev).unwrap();
            let g = GgufWeight::from_blocks(&g_raw, GgufFormat::Q5K, &[e, im, k_e], dev).unwrap();
            let u = GgufWeight::from_blocks(&u_raw, GgufFormat::Q5K, &[e, im, k_e], dev).unwrap();
            let parts = fused.try_split_expert_rows(&[im, im]).unwrap();
            let (vg, vu) = (&parts[0], &parts[1]);
            // Both parts stay zero-copy views (`w_es = 2 * im`) for odd and even `im`.
            let fq = fused.distinct_planes()[0];
            assert_eq!(vg.distinct_planes()[0].shape(), fq.shape(), "part 0 stays a view");
            assert_eq!(vu.distinct_planes()[0].shape(), fq.shape(), "part 1 stays a view for 16B-aligned Q5_K");
            assert_eq!(bits(&vg.try_dequantize(Dtype::F32).unwrap()), bits(&g.try_dequantize(Dtype::F32).unwrap()));
            assert_eq!(bits(&vu.try_dequantize(Dtype::F32).unwrap()), bits(&u.try_dequantize(Dtype::F32).unwrap()));
            for (t, s) in [(1usize, 2usize), (4, 2), (10, 2)] {
                let xv: Vec<f32> = (0..t * s * k_e).map(|_| r.uniform(-1.0, 1.0)).collect();
                let ids: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % (e + 1)) as u32).collect();
                let ix = Array::from_indices(&ids, &[t, s], dev).unwrap();
                let x = Array::from_slice(&xv, &[t, s, k_e], dev).unwrap();
                assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, vg).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, &g).unwrap()));
                assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, vu).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, &u).unwrap()));
                assert_eq!(bits(&x.try_gather_gguf_swiglu(&ix, vg, vu).unwrap()), bits(&x.try_gather_gguf_swiglu(&ix, &g, &u).unwrap()));
            }
            // Pinned error string on bad split sizes
            let err = fused.try_split_expert_rows(&[im, im + 1]).err().unwrap();
            assert!(
                matches!(err, Error::InvalidArgument(ref m) if m == &format!("GGUF split_expert_rows [{im}, {}] of [{e}, {}, {k_e}] (Q5K, view: false)", im + 1, 2 * im)),
                "unexpected split error: {err:?}"
            );
        }
    }
}

/// Fast (`T1`) bitwise determinism, `qmv_add`, fused `act` (SwiGLU / GeGLU), MoE gather/SwiGLU,
/// massive-activation non-cancelling guard, and Fast vs Exact bounds matching `deq_tiles.rs`.
#[test]
fn q5k_t1_fast_accuracy_determinism_qmv_add_act_moe_and_non_cancelling() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x7150);
    let d = Device::Gpu;

    // Dense QMV (M=1 -> t1_gguf_q5k_qmv / qmv_add), small-M QMV (M=2,4,5), and tiled GEMM (M=17,33)
    for (n, k) in [(37usize, 256usize), (40, 768)] {
        let raw = q5k_blocks(&mut r, n * k / 256);
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q5K, &[n, k], d).unwrap();
        let xv: Vec<f32> = (0..33 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let resv: Vec<f32> = (0..n).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let (abs_tol, rel_tol) = match dt {
                Dtype::F32 | Dtype::F16 => (1.5e-2, 5e-3),
                Dtype::BF16 => (3.5e-2, 2.5e-2),
                _ => unreachable!(),
            };
            for m in [1usize, 2, 4, 5, 17, 33] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                let f1 = x.try_fast_gguf_matmul(&w).unwrap();
                let f2 = x.try_fast_gguf_matmul(&w).unwrap();
                assert_eq!(bits(&f1), bits(&f2), "dense fast repeat n={n} k={k} m={m} {dt:?}");
                let exact = x.try_gguf_matmul(&w).unwrap().astype(Dtype::F32).to_vec().unwrap();
                let got = f1.astype(Dtype::F32).to_vec().unwrap();
                let (abs, rel) = max_abs_rel(&got, &exact);
                assert!(abs <= abs_tol || rel <= rel_tol, "dense fast vs exact n={n} k={k} m={m} {dt:?}: abs={abs} rel={rel}");
            }
            // M=1 `qmv_add`: 0-ULP repeat across all dtypes, and 0-ULP vs `qmv + res` in F32.
            let x1 = Array::from_slice(&xv[..k], &[1, k], d).unwrap().astype(dt);
            let res = Array::from_slice(&resv, &[1, n], d).unwrap().astype(dt);
            let a1 = x1.try_fast_gguf_matmul_add(&w, &res).unwrap();
            let a2 = x1.try_fast_gguf_matmul_add(&w, &res).unwrap();
            assert_eq!(bits(&a1), bits(&a2), "qmv_add repeat n={n} k={k} {dt:?}");
            if dt == Dtype::F32 {
                let sep = &x1.try_fast_gguf_matmul(&w).unwrap() + &res;
                assert_eq!(bits(&a1), bits(&sep), "qmv_add F32 0-ULP vs qmv + res n={n} k={k}");
            }
        }
    }

    // Fused dense `[gate; up]` + SwiGLU / GeGLU (M=1 -> t1_gguf_q5k_act, M=5 -> t1_gguf_mm16_act)
    let (im, k) = (64usize, 768usize);
    let g_raw = q5k_blocks(&mut r, im * k / 256);
    let u_raw = q5k_blocks(&mut r, im * k / 256);
    let mut gu_raw = g_raw.clone();
    gu_raw.extend_from_slice(&u_raw);
    let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q5K, &[im, k], d).unwrap();
    let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q5K, &[im, k], d).unwrap();
    let wgu = GgufWeight::from_blocks(&gu_raw, GgufFormat::Q5K, &[2 * im, k], d).unwrap();
    let xv: Vec<f32> = (0..5 * k).map(|_| r.uniform(-0.5, 0.5)).collect();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for m in [1usize, 5] {
            let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
            let eg = x.try_gguf_matmul(&wg).unwrap();
            let eu = x.try_gguf_matmul(&wu).unwrap();
            for is_geglu in [false, true] {
                let f1 = x.try_fast_gguf_act(&wgu, is_geglu).unwrap();
                let f2 = x.try_fast_gguf_act(&wgu, is_geglu).unwrap();
                assert_eq!(bits(&f1), bits(&f2), "dense act repeat m={m} geglu={is_geglu} {dt:?}");
                let exact_arr = if is_geglu { rustymetal::gemma4::geglu(&eg, &eu).unwrap() } else { Array::try_swiglu(&eg, &eu).unwrap() };
                let (abs, rel) = max_abs_rel(&f1.astype(Dtype::F32).to_vec().unwrap(), &exact_arr.astype(Dtype::F32).to_vec().unwrap());
                assert!(abs <= 3.5e-2 || rel <= 2.5e-2, "dense act vs exact m={m} geglu={is_geglu} {dt:?}: abs={abs} rel={rel}");
            }
        }
    }

    // MoE Q5_K: decode (1x2), bucketed (4x2), prefill (16x2)
    let (e, n_m, k_m) = (4usize, 40usize, 512usize);
    let wg3 = GgufWeight::from_blocks(&q5k_blocks(&mut r, e * n_m * k_m / 256), GgufFormat::Q5K, &[e, n_m, k_m], d).unwrap();
    let wu3 = GgufWeight::from_blocks(&q5k_blocks(&mut r, e * n_m * k_m / 256), GgufFormat::Q5K, &[e, n_m, k_m], d).unwrap();
    for (t, s) in [(1usize, 2usize), (4, 2), (16, 2)] {
        let xv: Vec<f32> = (0..t * s * k_m).map(|_| r.uniform(-0.5, 0.5)).collect();
        let ids: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let ix = Array::from_indices(&ids, &[t, s], d).unwrap();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = Array::from_slice(&xv, &[t, s, k_m], d).unwrap().astype(dt);
            let f1 = x.try_fast_gather_gguf_matmul(&ix, &wg3).unwrap();
            let f2 = x.try_fast_gather_gguf_matmul(&ix, &wg3).unwrap();
            assert_eq!(bits(&f1), bits(&f2), "moe gather repeat {t}x{s} {dt:?}");
            let ex = x.try_gather_gguf_matmul(&ix, &wg3).unwrap().astype(Dtype::F32).to_vec().unwrap();
            let (abs, rel) = max_abs_rel(&f1.astype(Dtype::F32).to_vec().unwrap(), &ex);
            assert!(abs <= 3.5e-2 || rel <= 2.5e-2, "moe gather vs exact {t}x{s} {dt:?}: abs={abs} rel={rel}");

            let s1 = x.try_fast_gather_gguf_swiglu(&ix, &wg3, &wu3).unwrap();
            let s2 = x.try_fast_gather_gguf_swiglu(&ix, &wg3, &wu3).unwrap();
            assert_eq!(bits(&s1), bits(&s2), "moe swiglu repeat {t}x{s} {dt:?}");
            let ex_s = x.try_gather_gguf_swiglu(&ix, &wg3, &wu3).unwrap().astype(Dtype::F32).to_vec().unwrap();
            let (abs, rel) = max_abs_rel(&s1.astype(Dtype::F32).to_vec().unwrap(), &ex_s);
            assert!(abs <= 3.5e-2 || rel <= 2.5e-2, "moe swiglu vs exact {t}x{s} {dt:?}: abs={abs} rel={rel}");
        }
    }

    // Massive-activation non-cancelling guard on `t1_gguf_q5k_qmv` (M=1):
    // `sc = 2`, `mn = 32`, `d = dmin = 1.0`: element 0 has `q = 16` (`w = 0.0`, `x = 2^24`),
    // element 1 has `q = 17` (`w = 2.0`, `x = 1.0`), all other `x = 0`. Per-weight `fma(q, d1, -m1)`
    // before `dot` yields exact `2.0`, whereas regrouped `d1*dot(q,x) - m1*sum(x)` loses `x[1]` in
    // `2^24 + 1` and rounds `16*2^24 + 17` to `2^28 + 32`, yielding `64.0`.
    let mut cancel_qs = [0x00u8; 128];
    cancel_qs[1] = 0x01;
    let cancel_blk = make_q5k_block(0x3c00, 0x3c00, [2; 8], [32; 8], [0xff; 32], cancel_qs);
    let w_cancel = GgufWeight::from_blocks(&cancel_blk, GgufFormat::Q5K, &[1, 256], d).unwrap();
    let mut big_x = vec![0.0f32; 256];
    big_x[0] = (1u32 << 24) as f32;
    big_x[1] = 1.0;
    let y_cancel = Array::from_slice(&big_x, &[1, 256], d).unwrap().try_fast_gguf_matmul(&w_cancel).unwrap().to_vec().unwrap();
    assert_eq!(y_cancel, vec![2.0f32], "t1_gguf_q5k_qmv must evaluate fma(q, d1, -m1) before dot");
}
