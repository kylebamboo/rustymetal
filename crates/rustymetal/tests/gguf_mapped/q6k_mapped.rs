#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Verbatim zero-copy mapped Q6_K layout tests (210 bytes = 105 LE `u16`s per 256-element block,
//! carried in a raw `Dtype::F16` 16-bit bit-carrier without introducing a new `Dtype` variant):
//!   1. Zero-copy mapped Q6_K GGUF loading (`owned_bytes == 0` for standalone mapped Q6_K tensors,
//!      `mapped_view_bytes > 0`, 0-ULP parity with copying / `--no-mmap` / windowed >16 GiB loads,
//!      silent fallback on 2-byte-only file offsets).
//!   2. Odd-block / odd-row 2-byte alignment edge cases (`K = 256, N = 3`, `try_slice_rows(1, 3)`
//!      and `try_split_expert_rows(&[3, 3])` odd-prefix fallback to owned contiguous copy, plus
//!      even-prefix zero-copy split views).
//!   3. T1 Fast vs T2 Exact accuracy and bitwise `to_bits()` determinism across dense QMV (`M=1`),
//!      dense QMV/MM (`M = 2, 4, 5, 17, 33`), fused `try_fast_gguf_act` (SwiGLU & GeGLU), and MoE
//!      Q6_K (`M = 1`, bucketed, and prefill).
//!   4. Raw `F16` 16-bit bit-carrier safety: F16 sNaN, qNaN payload, subnormal, `-0.0`, and `±inf`
//!      bit patterns inside `ql`/`qh`/`scales` survive every weight operation bit-for-bit intact.

#[allow(unused_imports)]
pub(crate) use crate::gguf_writer;

use gguf_writer::{Md, T, build, build_sparse, tmp};
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::alloc;
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::{Array, Device, GgufFormat, GgufWeight};

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

const D: usize = 256;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 64;
const F: usize = 512;
const V: usize = 256;
const L: usize = 2;

/// Random Q6_K blocks (210 B each) with moderate finite f16 `d` at bytes 208..210.
fn q6k_blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 210);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..210).map(|_| r.next_u32() as u8).collect();
        let h = ((r.next_u32() & 1) << 15) as u16 | ((3 + r.next_u32() % 5) << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
        b[208..210].copy_from_slice(&h.to_le_bytes());
        raw.extend(b);
    }
    raw
}

fn f32s(r: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).flat_map(|_| r.uniform(0.9, 1.1).to_le_bytes()).collect()
}

fn write_q6k_model_at(align: usize, pad: usize, base: usize) -> gguf_writer::TmpPath {
    let mut r = Rng::new(0x6600 + align as u64 + pad as u64);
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
        ty: GgmlType::Q6_K,
        dims: vec![cols as u64, rows as u64],
        data: q6k_blocks(r, rows * cols / 256),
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
    let p = tmp("mapped-q6k.gguf");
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

fn max_rel_err(got: &[f32], want: &[f32]) -> (f32, f32) {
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

/// Zero-copy mapped Q6_K: standalone mapped Q6_K allocates 0 owned bytes, tracks exact mapped_view_bytes,
/// full model matches copy / `--no-mmap` / >16 GiB sparse window 0-ULP on GPU and CPU, and leaves file intact.
#[test]
fn in_place_q6k_zero_copy_matches_copy_and_windowed_loads() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let path = write_q6k_model_at(32, 3, 0);
    let before = fnv(&std::fs::read(&path).unwrap());

    // Full model: mapped vs buffer-limit copy vs --no-mmap on GPU and CPU.
    let expected_unstacked_q6k_bytes = (V * (D / 256) + L * (D * (H * HD / 256) + D * (F / 256))) * 210;
    for dev in [Device::Gpu, Device::Cpu] {
        alloc::clear_cache();
        let view0 = alloc::mapped_view_bytes();
        let g = Gguf::open(&path, dev).unwrap();
        assert!(g.is_mapped());
        let m = g.load_model().unwrap();
        let (owned, mapped) = m.weight_bytes_split();
        let view1 = alloc::mapped_view_bytes();
        let Linear::Gguf { w: emb_w, .. } = m.embed.linear() else { panic!("{dev:?}: expected Linear::Gguf") };
        assert_eq!(emb_w.format(), GgufFormat::Q6K);
        assert_eq!(emb_w.planes().0.dtype(), Dtype::F16, "{dev:?}: raw 16-bit carrier");
        assert_eq!(emb_w.planes().0.shape(), &[V, 105 * (D / 256)]);
        assert_eq!(view1 - view0, expected_unstacked_q6k_bytes as isize, "{dev:?}: exact mapped_view_bytes delta");

        let copy = Gguf::open_with_buffer_limit(&path, dev, kernels::metal::PAGE_SIZE - 1).unwrap();
        let c = copy.load_model().unwrap();
        let (c_owned, c_mapped) = c.weight_bytes_split();
        assert_eq!(c_mapped, 0, "{dev:?}: below-page limit copies every tensor");
        assert!(mapped >= expected_unstacked_q6k_bytes, "{dev:?}: unstacked Q6_K tensors mapped (mapped={mapped})");
        assert_eq!(c_owned - owned, mapped, "{dev:?}: mapped Q6_K tensors allocate 0 owned bytes (owned={owned}, mapped={mapped}, c_owned={c_owned})");
        assert_eq!(logits(&m), logits(&c), "{dev:?}: mapped vs copy logits");

        rustymetal::set_map_weight_files(false);
        let no_mmap_g = Gguf::open(&path, dev);
        rustymetal::set_map_weight_files(true);
        let no_mmap_g = no_mmap_g.unwrap();
        assert!(!no_mmap_g.is_mapped());
        let no_mmap_m = no_mmap_g.load_model().unwrap();
        assert_eq!(no_mmap_m.weight_bytes_split().1, 0);
        assert_eq!(logits(&m), logits(&no_mmap_m), "{dev:?}: mapped vs --no-mmap logits");

        drop((m, c, no_mmap_m, g, copy, no_mmap_g));
        assert_eq!(alloc::mapped_view_bytes(), view0, "{dev:?}: mapped_view_bytes returns on drop");
    }

    // Sparse file past 16 GiB exercises windowed FileImage::u16_view (buffer-local u32 offset).
    let far = write_q6k_model_at(32, 3, 17 << 30);
    let (g_near, g_far) = (Gguf::open(&path, Device::Gpu).unwrap(), Gguf::open(&far, Device::Gpu).unwrap());
    let (m_near, m_far) = (g_near.load_model().unwrap(), g_far.load_model().unwrap());
    assert!(m_far.weight_bytes_split().1 > 0, "later window views Q6_K tensors past 16 GiB");
    assert_eq!(logits(&m_near), logits(&m_far), "windowed >16 GiB Q6_K logits");

    assert_eq!(fnv(&std::fs::read(&path).unwrap()), before, "mapped Q6_K file must not be modified");
}

/// Misaligned Q6_K tensors (file offset `2 mod 4`, not 4-byte aligned for Metal `set_buffer`) silently
/// fall back to an owned copy and produce 0-ULP identical model logits.
#[test]
fn misaligned_q6k_tensor_falls_back_to_owned_copy() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // alignment 2: the data section starts on a 0-mod-4 or 2-mod-4 boundary depending on header length.
    // Every tensor in write_q6k_model_at has an even number of 210-byte rows, so all tensors share the
    // same offset mod 4 (either all 4-byte aligned -> mapped, or all 2-mod-4 -> copy fallback).
    let mut owned_by_pad = vec![];
    for pad in [0usize, 2] {
        let path = write_q6k_model_at(2, pad, 0);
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
        "one header length keeps Q6_K on 4 bytes (mapped), the other on 2-mod-4 (fallback): {owned_by_pad:?}"
    );
}

/// Odd-block / odd-row 2-byte alignment (`K = 256, N = 3`) and odd-expert `try_split_expert_rows`:
/// odd row offsets (`2 mod 4` bytes) realign cleanly via contiguous copy while even offsets stay views;
/// every consumer is 0-ULP GPU == CPU == unsplit/reference.
#[test]
fn q6k_odd_block_odd_row_and_expert_split_alignment() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x0dd6);
    for (n, k) in [(3usize, 256usize), (5, 768)] {
        let raw = q6k_blocks(&mut r, n * k / 256);
        let row_bytes = (k / 256) * 210;
        let xv: Vec<f32> = (0..33 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let gv: Vec<f32> = (0..5 * 2).map(|_| r.uniform(-1.0, 1.0)).collect();

        let mut prev_gpu: Option<Vec<Vec<u32>>> = None;
        for d in [Device::Gpu, Device::Cpu] {
            let w = GgufWeight::from_blocks(&raw, GgufFormat::Q6K, &[n, k], d).unwrap();
            // Row 1 starts at an odd multiple of 105 u16s (2 mod 4 bytes) -> realigned owned copy.
            let sl = w.try_slice_rows(1, 3).unwrap();
            assert!((sl.planes().0.offset() * sl.planes().0.dtype().size()).is_multiple_of(4));
            let sl_ref = GgufWeight::from_blocks(&raw[row_bytes..3 * row_bytes], GgufFormat::Q6K, &[2, k], d).unwrap();
            let idx = Array::from_indices(&[n as u32 - 1, 0, 1], &[3], d).unwrap();
            let tk = w.try_take_rows(&idx).unwrap();

            let mut results = vec![];
            for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
                let d_sl = bits(&sl.try_dequantize(dt).unwrap());
                assert_eq!(d_sl, bits(&sl_ref.try_dequantize(dt).unwrap()), "{d:?} n={n} k={k} {dt:?} slice dequant");
                results.push(d_sl);
                results.push(bits(&tk.try_dequantize(dt).unwrap()));
                for m in [1usize, 2, 5, 17, 33] {
                    let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                    let y_sl = bits(&x.try_gguf_matmul(&sl).unwrap());
                    assert_eq!(y_sl, bits(&x.try_gguf_matmul(&sl_ref).unwrap()), "{d:?} n={n} k={k} m={m} {dt:?} slice mm");
                    results.push(y_sl);
                    results.push(bits(&x.try_gguf_matmul(&w).unwrap()));
                }
                let x5 = Array::from_slice(&xv[..5 * k], &[5, k], d).unwrap().astype(dt);
                let g5 = Array::from_slice(&gv, &[5, 2], d).unwrap().astype(dt);
                let sc = sl.clone();
                let (_, dx) = rustymetal::grad::vjp(move |p| Ok(vec![p[0].try_gguf_matmul(&sc)?]), &[x5], &[g5]).unwrap();
                results.push(bits(&dx[0]));
            }
            if let Some(ref gpu_res) = prev_gpu {
                assert_eq!(&results, gpu_res, "n={n} k={k}: GPU != CPU on odd-row Q6_K");
            } else {
                prev_gpu = Some(results);
            }
        }
    }

    // Odd-expert split (`E in {1, 3}, N=6 -> [3, 3], K=256`): part 0 is a view (offset 0), part 1 falls back
    // to an owned contiguous copy (`Prim::Copy`, including `E == 1` where `qs3` is already row-major;
    // offset 3*105 = 315 u16s = 630 bytes, 2 mod 4).
    // Even-expert split (`E=3, N=8 -> [4, 4], K=256`): both parts stay zero-copy views (4*210 = 840 B, 0 mod 4).
    for (e, im, k, expect_part1_view) in [(1usize, 3usize, 256usize, false), (3, 3, 256, false), (3, 4, 256, true)] {
        let row_bytes = (k / 256) * 210;
        let g_raw = q6k_blocks(&mut r, e * im * k / 256);
        let u_raw = q6k_blocks(&mut r, e * im * k / 256);
        let mut fused_raw = Vec::with_capacity(g_raw.len() + u_raw.len());
        for ex in 0..e {
            fused_raw.extend_from_slice(&g_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
            fused_raw.extend_from_slice(&u_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
        }
        for d in [Device::Gpu, Device::Cpu] {
            let fused = GgufWeight::from_blocks(&fused_raw, GgufFormat::Q6K, &[e, 2 * im, k], d).unwrap();
            let g = GgufWeight::from_blocks(&g_raw, GgufFormat::Q6K, &[e, im, k], d).unwrap();
            let u = GgufWeight::from_blocks(&u_raw, GgufFormat::Q6K, &[e, im, k], d).unwrap();
            let parts = fused.try_split_expert_rows(&[im, im]).unwrap();
            let (vg, vu) = (&parts[0], &parts[1]);

            // Part 0 always stays a view (offset 0); part 1 is a view iff offset*2 % 4 == 0.
            let fq = fused.distinct_planes()[0];
            assert_eq!(vg.distinct_planes()[0].shape(), fq.shape(), "part 0 stays a view");
            if expect_part1_view {
                assert_eq!(vu.distinct_planes()[0].shape(), fq.shape(), "even-prefix part 1 stays a view");
            } else {
                assert_eq!(vu.distinct_planes()[0].shape(), &[e * im, 105 * (k / 256)], "odd-prefix part 1 falls back to contiguous owned copy");
                assert_eq!(vu.planes().0.offset(), 0);
            }

            for (view, sep, tag) in [(vg, &g, "gate"), (vu, &u, "up")] {
                assert_eq!(bits(&view.try_dequantize(Dtype::F32).unwrap()), bits(&sep.try_dequantize(Dtype::F32).unwrap()), "{d:?} e={e} im={im} {tag} dequant");
            }
            for (t, s) in [(1usize, 2usize), (3, 2), (10, 2)] {
                let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-1.0, 1.0)).collect();
                let ids: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % (e + 1)) as u32).collect();
                let ix = Array::from_indices(&ids, &[t, s], d).unwrap();
                let x = Array::from_slice(&xv, &[t, s, k], d).unwrap();
                assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, vg).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, &g).unwrap()), "{d:?} e={e} im={im} gate {t}x{s}");
                assert_eq!(bits(&x.try_gather_gguf_matmul(&ix, vu).unwrap()), bits(&x.try_gather_gguf_matmul(&ix, &u).unwrap()), "{d:?} e={e} im={im} up {t}x{s}");
                assert_eq!(bits(&x.try_gather_gguf_swiglu(&ix, vg, vu).unwrap()), bits(&x.try_gather_gguf_swiglu(&ix, &g, &u).unwrap()), "{d:?} e={e} im={im} swiglu {t}x{s}");
                if d == Device::Gpu {
                    let fg = x.try_fast_gather_gguf_matmul(&ix, vg).unwrap().to_vec().unwrap();
                    let tg = x.try_gather_gguf_matmul(&ix, &g).unwrap().to_vec().unwrap();
                    let fu = x.try_fast_gather_gguf_matmul(&ix, vu).unwrap().to_vec().unwrap();
                    let tu = x.try_gather_gguf_matmul(&ix, &u).unwrap().to_vec().unwrap();
                    for (got, want, name) in [(fg, tg, "gate"), (fu, tu, "up")] {
                        let finite_got: Vec<f32> = got.iter().copied().filter(|v| v.is_finite()).collect();
                        let finite_want: Vec<f32> = want.iter().copied().filter(|v| v.is_finite()).collect();
                        assert!(!finite_want.is_empty());
                        assert_eq!(finite_got.len(), finite_want.len());
                        let (_, rel) = max_rel_err(&finite_got, &finite_want);
                        assert!(rel < 2e-2, "e={e} im={im} fast {name} {t}x{s}: rel={rel}");
                    }
                }
            }
        }
    }
}

/// T1 Fast vs T2 Exact accuracy + bitwise `to_bits()` determinism across dense QMV, dense MM,
/// fused dense gate+up+act (SwiGLU/GeGLU), and MoE Q6_K (decode, bucketed, prefill).
#[test]
fn q6k_t1_fast_matches_t2_exact_and_is_deterministic() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x7160);
    let d = Device::Gpu;

    // Dense QMV (M=1), small-M QMV (M=2,4,5), and tiled GEMM (M=17,33) across odd/even K blocks & all dtypes.
    for (n, k) in [(37usize, 256usize), (40, 768)] {
        let raw = q6k_blocks(&mut r, n * k / 256);
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q6K, &[n, k], d).unwrap();
        let xv: Vec<f32> = (0..33 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let tol = match dt {
                Dtype::F32 => 1e-2,
                Dtype::F16 => 2e-2,
                Dtype::BF16 => 3e-2,
                _ => unreachable!(),
            };
            for m in [1usize, 2, 4, 5, 17, 33] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                let fast1 = x.try_fast_gguf_matmul(&w).unwrap();
                let fast2 = x.try_fast_gguf_matmul(&w).unwrap();
                assert_eq!(bits(&fast1), bits(&fast2), "dense fast non-deterministic n={n} k={k} m={m} {dt:?}");
                let exact = x.try_gguf_matmul(&w).unwrap().astype(Dtype::F32).to_vec().unwrap();
                let got = fast1.astype(Dtype::F32).to_vec().unwrap();
                let (abs, rel) = max_rel_err(&got, &exact);
                assert!(rel < tol, "dense fast vs exact n={n} k={k} m={m} {dt:?}: abs={abs} rel={rel} tol={tol}");
            }
        }
    }

    // Fused dense gate+up + SwiGLU / GeGLU (M=1 -> t1_q6k_act, M=5 -> t1_gguf_mm16_act).
    let (im, k) = (64usize, 768usize);
    let g_raw = q6k_blocks(&mut r, im * k / 256);
    let u_raw = q6k_blocks(&mut r, im * k / 256);
    let mut gu_raw = g_raw.clone();
    gu_raw.extend_from_slice(&u_raw);
    let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q6K, &[im, k], d).unwrap();
    let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q6K, &[im, k], d).unwrap();
    let wgu = GgufWeight::from_blocks(&gu_raw, GgufFormat::Q6K, &[2 * im, k], d).unwrap();
    let xv: Vec<f32> = (0..5 * k).map(|_| r.uniform(-0.5, 0.5)).collect();
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        for m in [1usize, 5] {
            let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
            let eg = x.try_gguf_matmul(&wg).unwrap();
            let eu = x.try_gguf_matmul(&wu).unwrap();
            for is_geglu in [false, true] {
                let fast1 = x.try_fast_gguf_act(&wgu, is_geglu).unwrap();
                let fast2 = x.try_fast_gguf_act(&wgu, is_geglu).unwrap();
                assert_eq!(bits(&fast1), bits(&fast2), "dense act non-deterministic m={m} geglu={is_geglu} {dt:?}");
                let exact_arr = if is_geglu {
                    rustymetal::gemma4::geglu(&eg, &eu).unwrap()
                } else {
                    Array::try_swiglu(&eg, &eu).unwrap()
                };
                let exact = exact_arr.astype(Dtype::F32).to_vec().unwrap();
                let got = fast1.astype(Dtype::F32).to_vec().unwrap();
                let (abs, rel) = max_rel_err(&got, &exact);
                assert!(rel < 4e-2, "dense act vs exact m={m} geglu={is_geglu} {dt:?}: abs={abs} rel={rel}");
            }
        }
    }

    // MoE Q6_K: decode (1x2 -> t1_moe_gguf_qmv), bucketed (4x2 -> t1_moe_gguf_bucket_qmv),
    // and prefill (16x2 -> t1_moe_gguf_mm32/64), both plain gather and fused SwiGLU.
    let (e, n, k) = (4usize, 40usize, 512usize);
    let wg3 = GgufWeight::from_blocks(&q6k_blocks(&mut r, e * n * k / 256), GgufFormat::Q6K, &[e, n, k], d).unwrap();
    let wu3 = GgufWeight::from_blocks(&q6k_blocks(&mut r, e * n * k / 256), GgufFormat::Q6K, &[e, n, k], d).unwrap();
    for (t, s) in [(1usize, 2usize), (4, 2), (16, 2)] {
        let xv: Vec<f32> = (0..t * s * k).map(|_| r.uniform(-0.5, 0.5)).collect();
        let ids: Vec<u32> = (0..t * s).map(|i| ((i * 3 + 1) % e) as u32).collect();
        let ix = Array::from_indices(&ids, &[t, s], d).unwrap();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(dt);
            let f1 = x.try_fast_gather_gguf_matmul(&ix, &wg3).unwrap();
            let f2 = x.try_fast_gather_gguf_matmul(&ix, &wg3).unwrap();
            assert_eq!(bits(&f1), bits(&f2), "moe gather fast non-deterministic {t}x{s} {dt:?}");
            let ex = x.try_gather_gguf_matmul(&ix, &wg3).unwrap().astype(Dtype::F32).to_vec().unwrap();
            let (abs, rel) = max_rel_err(&f1.astype(Dtype::F32).to_vec().unwrap(), &ex);
            assert!(rel < 4e-2, "moe gather fast vs exact {t}x{s} {dt:?}: abs={abs} rel={rel}");

            let s1 = x.try_fast_gather_gguf_swiglu(&ix, &wg3, &wu3).unwrap();
            let s2 = x.try_fast_gather_gguf_swiglu(&ix, &wg3, &wu3).unwrap();
            assert_eq!(bits(&s1), bits(&s2), "moe swiglu fast non-deterministic {t}x{s} {dt:?}");
            let ex_s = x.try_gather_gguf_swiglu(&ix, &wg3, &wu3).unwrap().astype(Dtype::F32).to_vec().unwrap();
            let (abs, rel) = max_rel_err(&s1.astype(Dtype::F32).to_vec().unwrap(), &ex_s);
            assert!(rel < 4e-2, "moe swiglu fast vs exact {t}x{s} {dt:?}: abs={abs} rel={rel}");
        }
    }
}

/// Carrier safety: raw `F16` 16-bit bit-carrier preserves F16 sNaN, qNaN-with-payload, subnormal,
/// `-0.0`, and `±inf` bit patterns in `ql`/`qh`/`scales` across `from_blocks`, mapped `u16_view`,
/// odd-row `try_slice_rows` (`Prim::Copy`), `try_take_rows`, `Linear::fuse`, and device moves, with
/// 0-ULP agreement against `reference::gguf::dequant_f32`.
#[test]
fn q6k_f16_carrier_preserves_nan_and_subnormal_bit_patterns() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let patterns: [u16; 12] = [
        0x7C01, // +sNaN
        0xFC01, // -sNaN
        0x7E55, // +qNaN with payload
        0xFEAA, // -qNaN with payload
        0x7FFF, // max +qNaN
        0xFFFF, // max -qNaN
        0x0001, // smallest +subnormal
        0x03FF, // largest +subnormal
        0x8001, // smallest -subnormal
        0x8000, // -0.0
        0x7C00, // +inf
        0xFC00, // -inf
    ];
    let n = 3usize;
    let k = 256usize;
    let mut raw = vec![0u8; n * 210];
    let mut want_u16 = Vec::with_capacity(n * 105);
    for row in 0..n {
        let base = row * 210;
        for w in 0..104 {
            let pat = patterns[(row * 7 + w) % patterns.len()];
            raw[base + 2 * w..base + 2 * w + 2].copy_from_slice(&pat.to_le_bytes());
            want_u16.push(u32::from(pat));
        }
        // Finite `d = 1.0f16` (0x3C00) at bytes 208..210
        let d_bits: u16 = 0x3C00;
        raw[base + 208..base + 210].copy_from_slice(&d_bits.to_le_bytes());
        want_u16.push(u32::from(d_bits));
    }

    // Write a 1-layer Qwen3 GGUF whose `token_embd.weight` holds the adversarial Q6_K blocks so
    // `Gguf::open` + `load_model` exercises the mapped `FileImage::u16_view` path end-to-end.
    let path = tmp("q6k-carrier-bits.gguf");
    std::fs::write(&path, build_1layer_qwen3_q6k(D, H, HKV, n, Some(raw.clone()), 0xca12)).unwrap();

    // Independent reference dequantization of the raw bytes.
    let ref_planes = reference::gguf::repack(GgufFormat::Q6K, &raw, n, k).unwrap();
    let mut ref_f32_bits = Vec::with_capacity(n * k);
    for r in 0..n {
        for c in 0..k {
            ref_f32_bits.push(reference::gguf::dequant_f32(GgufFormat::Q6K, &ref_planes, k, r, c).to_bits());
        }
    }

    for dev in [Device::Gpu, Device::Cpu] {
        let g = Gguf::open(&path, dev).unwrap();
        let m = g.load_model().unwrap();
        assert!(m.weight_bytes_split().1 > 0, "{dev:?}: expected mapped Q6_K embedding");
        let Linear::Gguf { w: w_mapped, .. } = m.embed.linear() else { panic!("{dev:?}: expected Linear::Gguf") };
        let w_mapped = w_mapped.clone();
        let w_owned = GgufWeight::from_blocks(&raw, GgufFormat::Q6K, &[n, k], dev).unwrap();

        for (tag, w) in [("mapped", &w_mapped), ("owned", &w_owned)] {
            assert_eq!(w.planes().0.dtype(), Dtype::F16, "{dev:?} {tag}");
            assert_eq!(bits(w.planes().0), want_u16, "{dev:?} {tag}: carrier bits altered");
            assert_eq!(bits(&w.try_dequantize(Dtype::F32).unwrap()), ref_f32_bits, "{dev:?} {tag}: dequant mismatch");

            // Odd-row slice forces `Prim::Copy` on the `F16` carrier: raw bits must stay untouched.
            let sl = w.try_slice_rows(1, 3).unwrap();
            assert_eq!(bits(sl.planes().0), want_u16[105..315], "{dev:?} {tag}: slice Copy altered carrier bits");

            // Row gather (`Prim::TakeRows`) must preserve raw bits.
            let idx = Array::from_indices(&[2u32, 0], &[2], dev).unwrap();
            let tk = w.try_take_rows(&idx).unwrap();
            let mut want_tk = want_u16[210..315].to_vec();
            want_tk.extend_from_slice(&want_u16[0..105]);
            assert_eq!(bits(tk.planes().0), want_tk, "{dev:?} {tag}: take_rows altered carrier bits");

            // `Linear::fuse` (`Prim::Concatenate`) must preserve raw bits.
            let fused = Linear::fuse(&[&Linear::Gguf { w: w.clone(), bias: None }, &Linear::Gguf { w: sl.clone(), bias: None }]).unwrap().unwrap();
            let Linear::Gguf { w: fw, .. } = fused else { panic!("expected fused Linear::Gguf") };
            let mut want_fused = want_u16.clone();
            want_fused.extend_from_slice(&want_u16[105..315]);
            assert_eq!(bits(fw.planes().0), want_fused, "{dev:?} {tag}: Linear::fuse altered carrier bits");
        }
    }
}

/// Build a 1-layer Qwen3 Q6_K GGUF (`align = 32`); places `custom_emb` first when `Some`,
/// or generates `token_embd.weight` (`[vocab, d_emb]`) as the final tensor at EOF when `None`.
fn build_1layer_qwen3_q6k(d_emb: usize, h: usize, hkv: usize, vocab: usize, custom_emb: Option<Vec<u8>>, seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let kvs: Vec<(&str, Md)> = vec![
        ("general.architecture", Md::Str("qwen3".into())),
        ("general.alignment", Md::U32(32)),
        ("qwen3.block_count", Md::U32(1)),
        ("qwen3.context_length", Md::U32(4096)),
        ("qwen3.embedding_length", Md::U32(d_emb as u32)),
        ("qwen3.feed_forward_length", Md::U32(F as u32)),
        ("qwen3.attention.head_count", Md::U32(h as u32)),
        ("qwen3.attention.head_count_kv", Md::U32(hkv as u32)),
        ("qwen3.attention.key_length", Md::U32(HD as u32)),
        ("qwen3.attention.value_length", Md::U32(HD as u32)),
        ("qwen3.rope.freq_base", Md::F32(1_000_000.0)),
        ("qwen3.attention.layer_norm_rms_epsilon", Md::F32(1e-6)),
        ("qwen3.vocab_size", Md::U32(vocab as u32)),
    ];
    let q = |name: &str, rows: usize, cols: usize, r: &mut Rng| T {
        name: name.into(),
        ty: GgmlType::Q6_K,
        dims: vec![cols as u64, rows as u64],
        data: q6k_blocks(r, rows * cols / 256),
    };
    let norm = |name: &str, len: usize, r: &mut Rng| T { name: name.into(), ty: GgmlType::F32, dims: vec![len as u64], data: f32s(r, len) };
    let mut tensors = Vec::new();
    let emb_eof = custom_emb.is_none();
    if let Some(data) = custom_emb {
        tensors.push(T { name: "token_embd.weight".into(), ty: GgmlType::Q6_K, dims: vec![d_emb as u64, vocab as u64], data });
    }
    tensors.push(norm("output_norm.weight", d_emb, &mut r));
    for (m_name, rows, cols) in [
        ("blk.0.attn_q.weight", h * HD, d_emb),
        ("blk.0.attn_k.weight", hkv * HD, d_emb),
        ("blk.0.attn_v.weight", hkv * HD, d_emb),
        ("blk.0.attn_output.weight", d_emb, h * HD),
        ("blk.0.ffn_gate.weight", F, d_emb),
        ("blk.0.ffn_up.weight", F, d_emb),
        ("blk.0.ffn_down.weight", d_emb, F),
    ] {
        tensors.push(q(m_name, rows, cols, &mut r));
    }
    for (m_name, len) in [("blk.0.attn_norm.weight", d_emb), ("blk.0.ffn_norm.weight", d_emb), ("blk.0.attn_q_norm.weight", HD), ("blk.0.attn_k_norm.weight", HD)] {
        tensors.push(norm(m_name, len, &mut r));
    }
    if emb_eof {
        tensors.push(q("token_embd.weight", vocab, d_emb, &mut r));
    }
    build(&kvs, &tensors, 32)
}

fn dt_tol(dt: Dtype) -> f32 {
    match dt {
        Dtype::F32 => 1e-2,
        Dtype::F16 => 2e-2,
        Dtype::BF16 => 3e-2,
        _ => unreachable!(),
    }
}

fn check_det_tol(f1: Array, f2: Array, exact: Array, tol: f32, ctx: &str) {
    assert_eq!(bits(&f1), bits(&f2), "{ctx}: non-deterministic");
    let (abs, rel) = max_rel_err(&f1.astype(Dtype::F32).to_vec().unwrap(), &exact.astype(Dtype::F32).to_vec().unwrap());
    assert!(rel < tol, "{ctx}: abs={abs} rel={rel} tol={tol}");
}

/// `T1DeqTile<T1GgufQ6K, 64u>` across `mm16`, `mm64`, `mm16_sk` (`m <= 32` & `few_tiles`), and `mm16_act`
/// (incl. odd-row / odd-SB / split-K / strided & unaligned `A` views) with 0-ULP `to_bits()` determinism.
#[test]
fn q6k_t1_bk64_tiles_splitk_and_odd_boundaries_match_t2_and_are_deterministic() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x6b64_0001);
    let d = Device::Gpu;

    // 1. `mm16` (`M in 8..=16`, `K < 1024`) and `mm64` (`M >= 32`, `K < 4096`) over odd N, 1-SB & odd 3-SB K,
    //    odd-row sliced weight (`try_slice_rows(1, n)`), transposed `A`, and unaligned `A` offset.
    for (n, k, ms) in [(3usize, 256usize, &[8usize, 13, 16, 32, 65][..]), (67, 768, &[8, 16, 32, 65][..])] {
        let w = GgufWeight::from_blocks(&q6k_blocks(&mut r, n * k / 256), GgufFormat::Q6K, &[n, k], d).unwrap();
        let w_odd = w.try_slice_rows(1, n).unwrap();
        let xv: Vec<f32> = (0..65 * (k + 1)).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let tol = dt_tol(dt);
            for &m in ms {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                for (wtag, wt) in [("full", &w), ("odd_slice", &w_odd)] {
                    check_det_tol(x.try_fast_gguf_matmul(wt).unwrap(), x.try_fast_gguf_matmul(wt).unwrap(), x.try_gguf_matmul(wt).unwrap(), tol, &format!("{wtag} {n}x{k} m={m} {dt:?}"));
                }
            }
            let m = 33usize;
            let x_t = Array::from_slice(&xv[..k * m], &[k, m], d).unwrap().astype(dt).t();
            let x_off = Array::from_slice(&xv[..m * (k + 1)], &[m, k + 1], d).unwrap().astype(dt).slice(1, 1, 1 + k);
            for (xtag, x) in [("transposed", &x_t), ("offset", &x_off)] {
                check_det_tol(x.try_fast_gguf_matmul(&w).unwrap(), x.try_fast_gguf_matmul(&w).unwrap(), x.try_gguf_matmul(&w).unwrap(), tol, &format!("{xtag} A {n}x{k} {dt:?}"));
            }
        }
    }

    // 2. `mm16_sk` split-K (`m <= 32` with `K = 1024` even-SB & `K = 1280` odd 5-SB uneven splits,
    //    plus `few_tiles` `m = 33, n = 35, K = 4352` odd 17-SB).
    for (n, k, ms) in [(35usize, 1024usize, &[8usize, 16, 31][..]), (35, 1280, &[8, 16, 31][..]), (35, 4352, &[33][..])] {
        let w = GgufWeight::from_blocks(&q6k_blocks(&mut r, n * k / 256), GgufFormat::Q6K, &[n, k], d).unwrap();
        let max_m = *ms.iter().max().unwrap();
        let xv: Vec<f32> = (0..max_m * k).map(|_| r.uniform(-0.5, 0.5)).collect();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            for &m in ms {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                check_det_tol(x.try_fast_gguf_matmul(&w).unwrap(), x.try_fast_gguf_matmul(&w).unwrap(), x.try_gguf_matmul(&w).unwrap(), dt_tol(dt), &format!("mm16_sk {n}x{k} m={m} {dt:?}"));
            }
        }
    }

    // 3. `mm16_act` (`M in 5..=32`) with odd `im = 19` and odd 3-SB `K = 768` (`W_up` at `2 mod 4` bytes).
    let (im, k) = (19usize, 768usize);
    let g_raw = q6k_blocks(&mut r, im * k / 256);
    let u_raw = q6k_blocks(&mut r, im * k / 256);
    let mut gu_raw = g_raw.clone();
    gu_raw.extend_from_slice(&u_raw);
    let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q6K, &[im, k], d).unwrap();
    let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q6K, &[im, k], d).unwrap();
    let wgu = GgufWeight::from_blocks(&gu_raw, GgufFormat::Q6K, &[2 * im, k], d).unwrap();
    let xv: Vec<f32> = (0..19 * k).map(|_| r.uniform(-0.5, 0.5)).collect();
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for m in [5usize, 16, 19] {
            let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
            let (eg, eu) = (x.try_gguf_matmul(&wg).unwrap(), x.try_gguf_matmul(&wu).unwrap());
            for is_geglu in [false, true] {
                let exact = if is_geglu { rustymetal::gemma4::geglu(&eg, &eu).unwrap() } else { Array::try_swiglu(&eg, &eu).unwrap() };
                check_det_tol(x.try_fast_gguf_act(&wgu, is_geglu).unwrap(), x.try_fast_gguf_act(&wgu, is_geglu).unwrap(), exact, 4e-2, &format!("mm16_act m={m} geglu={is_geglu} {dt:?}"));
            }
        }
    }
}

/// `t1_moe_gguf_mm64_q6_k_<dt>` (`rows > E * 256`, `BK = 64`) over odd `N`, odd 3-SB `K = 768`,
/// both `len >= 4` (`T1DeqTile<T1GgufQ6K, 64u>`) and `len < 4` (`T1QRead<T1GgufQ6K>`), split expert views, and OOB NaN fill.
#[test]
fn q6k_t1_moe_mm64_and_split_views_match_t2_and_are_deterministic() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x6b64_0002);
    let d = Device::Gpu;
    let (e, k, t, s) = (2usize, 768usize, 260usize, 2usize); // rows = 520 > e * 256 = 512 -> moe_mm64
    let rows = t * s;
    let xv: Vec<f32> = (0..rows * k).map(|_| r.uniform(-0.5, 0.5)).collect();
    let mut ids = vec![0u32; rows]; // 517 rows -> expert 0 (len >= 4), 3 rows -> expert 1 (len < 4)
    for idx in [17usize, 259, 518] {
        ids[idx] = 1;
    }
    let ix = Array::from_indices(&ids, &[t, s], d).unwrap();

    for im in [33usize, 34] {
        let row_bytes = (k / 256) * 210;
        let g_raw = q6k_blocks(&mut r, e * im * k / 256);
        let u_raw = q6k_blocks(&mut r, e * im * k / 256);
        let mut fused_raw = Vec::with_capacity(g_raw.len() + u_raw.len());
        for ex in 0..e {
            fused_raw.extend_from_slice(&g_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
            fused_raw.extend_from_slice(&u_raw[ex * im * row_bytes..(ex + 1) * im * row_bytes]);
        }
        let fused = GgufWeight::from_blocks(&fused_raw, GgufFormat::Q6K, &[e, 2 * im, k], d).unwrap();
        let parts = fused.try_split_expert_rows(&[im, im]).unwrap();
        let (vg, vu) = (&parts[0], &parts[1]);

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let x = Array::from_slice(&xv, &[t, s, k], d).unwrap().astype(dt);
            for (tag, w) in [("fused_full", &fused), ("split_gate", vg), ("split_up", vu)] {
                check_det_tol(x.try_fast_gather_gguf_matmul(&ix, w).unwrap(), x.try_fast_gather_gguf_matmul(&ix, w).unwrap(), x.try_gather_gguf_matmul(&ix, w).unwrap(), 4e-2, &format!("moe_mm64 im={im} {tag} {dt:?}"));
            }
            check_det_tol(x.try_fast_gather_gguf_swiglu(&ix, vg, vu).unwrap(), x.try_fast_gather_gguf_swiglu(&ix, vg, vu).unwrap(), x.try_gather_gguf_swiglu(&ix, vg, vu).unwrap(), 4e-2, &format!("moe_mm64 swiglu im={im} {dt:?}"));
        }
    }

    ids[0] = e as u32;
    let ix_oob = Array::from_indices(&ids, &[t, s], d).unwrap();
    let w67 = GgufWeight::from_blocks(&q6k_blocks(&mut r, e * 67 * k / 256), GgufFormat::Q6K, &[e, 67, k], d).unwrap();
    let x = Array::from_slice(&xv, &[t, s, k], d).unwrap();
    let f_oob = x.try_fast_gather_gguf_matmul(&ix_oob, &w67).unwrap();
    assert_eq!(bits(&f_oob), bits(&x.try_fast_gather_gguf_matmul(&ix_oob, &w67).unwrap()), "moe_mm64 oob determinism");
    assert_eq!(&bits(&f_oob)[..67], &bits(&x.try_gather_gguf_matmul(&ix_oob, &w67).unwrap())[..67], "moe_mm64 oob NaN");
}

/// `gguf_q6k_t1.metal` (`t1_q6k_qmv`, `t1_q6k_act`), `!il_x_ok` fallback to `t1_gguf_qmv_m1`,
/// exact zero-weight (`q = 32`) `-32` pre-subtraction invariant, and mapped-file EOF `blk[0..104]` bounds.
#[test]
fn q6k_t1_decode_qmv_act_zero_weight_and_eof_bounds() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut r = Rng::new(0x6b64_0003);
    let d = Device::Gpu;

    // 1. `q6k_qmv` (`M = 1`), `!il_x_ok` fallbacks, and `q6k_act` (`M in 1..=4`) on odd `N = 19`, odd 3-SB `K = 768`.
    let (n, k) = (19usize, 768usize);
    let g_raw = q6k_blocks(&mut r, n * k / 256);
    let u_raw = q6k_blocks(&mut r, n * k / 256);
    let mut gu_raw = g_raw.clone();
    gu_raw.extend_from_slice(&u_raw);
    let wg = GgufWeight::from_blocks(&g_raw, GgufFormat::Q6K, &[n, k], d).unwrap();
    let wu = GgufWeight::from_blocks(&u_raw, GgufFormat::Q6K, &[n, k], d).unwrap();
    let wgu = GgufWeight::from_blocks(&gu_raw, GgufFormat::Q6K, &[2 * n, k], d).unwrap();
    let xv: Vec<f32> = (0..4 * (k + 1)).map(|_| r.uniform(-0.5, 0.5)).collect();

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let x_al = Array::from_slice(&xv[..k], &[1, k], d).unwrap().astype(dt);
        let x_off = Array::from_slice(&xv[..k + 1], &[1, k + 1], d).unwrap().astype(dt).slice(1, 1, 1 + k);
        let x_tr = Array::from_slice(&xv[..k], &[k, 1], d).unwrap().astype(dt).t();
        for (xtag, x) in [("q6k_qmv", &x_al), ("fallback_off", &x_off), ("fallback_strided", &x_tr)] {
            check_det_tol(x.try_fast_gguf_matmul(&wg).unwrap(), x.try_fast_gguf_matmul(&wg).unwrap(), x.try_gguf_matmul(&wg).unwrap(), dt_tol(dt), &format!("{xtag} {dt:?}"));
        }
        for m in [1usize, 3, 4] {
            let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
            let (eg, eu) = (x.try_gguf_matmul(&wg).unwrap(), x.try_gguf_matmul(&wu).unwrap());
            for is_geglu in [false, true] {
                let exact = if is_geglu { rustymetal::gemma4::geglu(&eg, &eu).unwrap() } else { Array::try_swiglu(&eg, &eu).unwrap() };
                check_det_tol(x.try_fast_gguf_act(&wgu, is_geglu).unwrap(), x.try_fast_gguf_act(&wgu, is_geglu).unwrap(), exact, 4e-2, &format!("q6k_act m={m} geglu={is_geglu} {dt:?}"));
            }
        }
    }

    // 2. Exact zero-weight (`q = 32`: `ql = 0`, `qh = 0xAA`, nonzero `scales` & `d = 2.0f16`) -> exact `0.0`.
    let (zn, zk) = (19usize, 1024usize);
    let mut zblock = [0u8; 210];
    zblock[128..192].fill(0xAA);
    for (i, sb) in zblock[192..208].iter_mut().enumerate() {
        *sb = ((i as i8) * 7 - 53) as u8;
    }
    zblock[208..210].copy_from_slice(&0x4000u16.to_le_bytes());
    let zraw2: Vec<u8> = (0..2 * zn * (zk / 256)).flat_map(|_| zblock).collect();
    let zw = GgufWeight::from_blocks(&zraw2[..zn * (zk / 256) * 210], GgufFormat::Q6K, &[zn, zk], d).unwrap();
    let zw_gu = GgufWeight::from_blocks(&zraw2, GgufFormat::Q6K, &[2 * zn, zk], d).unwrap();
    let zw_moe = GgufWeight::from_blocks(&zraw2, GgufFormat::Q6K, &[2, zn, zk], d).unwrap();
    let zx_vals: Vec<f32> = (0..520 * zk).map(|i| ((i % 97) as f32 - 48.0) * 3.5).collect();
    for m in [1usize, 4, 16, 33] {
        let zx = Array::from_slice(&zx_vals[..m * zk], &[m, zk], d).unwrap();
        assert!(zx.try_fast_gguf_matmul(&zw).unwrap().to_vec().unwrap().iter().all(|&v| v == 0.0), "q=32 mm m={m}");
    }
    for m in [1usize, 8] {
        let zx = Array::from_slice(&zx_vals[..m * zk], &[m, zk], d).unwrap();
        for is_geglu in [false, true] {
            assert!(zx.try_fast_gguf_act(&zw_gu, is_geglu).unwrap().to_vec().unwrap().iter().all(|&v| v == 0.0));
        }
    }
    let zix = Array::from_indices(&vec![0u32; 520], &[260, 2], d).unwrap();
    let zx_moe = Array::from_slice(&zx_vals[..520 * zk], &[260, 2, zk], d).unwrap();
    assert!(zx_moe.try_fast_gather_gguf_matmul(&zix, &zw_moe).unwrap().to_vec().unwrap().iter().all(|&v| v == 0.0));

    // 3. Mapped-file EOF bounds check: odd-row, odd-SB (`[19, 768]`, `2 mod 4` file end) last tensor at EOF.
    let (d_eof, v_eof) = (768usize, 19usize);
    let eof_path = tmp("q6k-eof-bounds.gguf");
    let eof_bytes = build_1layer_qwen3_q6k(d_eof, 12, 6, v_eof, None, 0x6b64_e0f0);
    assert_eq!(eof_bytes.len() % 4, 2, "odd-row odd-SB Q6_K at EOF ends on a 2-mod-4 byte boundary");
    std::fs::write(&eof_path, eof_bytes).unwrap();

    let g_eof = Gguf::open(&eof_path, d).unwrap();
    assert!(g_eof.is_mapped());
    let m_eof = g_eof.load_model().unwrap();
    let Linear::Gguf { w: w_eof, .. } = m_eof.embed.linear() else { panic!("expected mapped Linear::Gguf") };
    assert!(m_eof.weight_bytes_split().1 >= v_eof * (d_eof / 256) * 210);
    let eof_xv: Vec<f32> = (0..64 * d_eof).map(|_| r.uniform(-1.0, 1.0)).collect();
    for m in [1usize, 16, 64] {
        let x = Array::from_slice(&eof_xv[..m * d_eof], &[m, d_eof], d).unwrap();
        check_det_tol(x.try_fast_gguf_matmul(w_eof).unwrap(), x.try_fast_gguf_matmul(w_eof).unwrap(), x.try_gguf_matmul(w_eof).unwrap(), 1e-2, &format!("mapped EOF m={m}"));
    }
}
