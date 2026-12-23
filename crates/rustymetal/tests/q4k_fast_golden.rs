#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tier T1 (`ExecMode::Fast`) Q4_K consumers: dense matvec and tiled product, the fused gate/up
//! activation, gathered experts (sparse decode, bucketed decode, prefill) and the fused expert
//! SwiGLU. The `BF16`/`F16` dense hashes match the values recorded before the quant words moved
//! to the file's own byte order (docs/QUANT_LAYOUT.md); the three `F32` dense hashes and the
//! `rows2`/`rows12` unbucketed MoE decode hashes reflect the 8-lanes/SB localized per-`sb`
//! regrouped decode kernels (`gguf_q4k_t1.metal`, `moe_q4k_t1.metal`; `docs/fp-contract/fast_q4k.md`);
//! the three `rows40` prefill gather hashes reflect the combined `t1_moe_gguf_mm16` +
//! `t1_moe_gguf_mm16_act` schedule (`moe_mm16_t1.metal`, `prefill-s3a-moe-mm16-act`; each `rows40`
//! entry hashes both `try_fast_gather_gguf_matmul` and `try_fast_gather_gguf_swiglu`).

use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::{Array, Device, GgufFormat, GgufWeight};

fn fnv(h: &mut u64, bits: &[u32]) {
    for &b in bits {
        for byte in b.to_le_bytes() {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn blocks(r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * 144);
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..144).map(|_| r.next_u32() as u8).collect();
        for o in [0usize, 2] {
            let e = 1 + r.next_u32() % 17;
            let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
            b[o..o + 2].copy_from_slice(&h.to_le_bytes());
        }
        raw.extend(b);
    }
    raw
}

fn run() -> Vec<(String, u64)> {
    let d = Device::Gpu;
    let mut out = vec![];
    let mut r = Rng::new(0x7f11);
    for (n, k) in [(40usize, 256usize), (70, 768), (18, 1536)] {
        let w = GgufWeight::from_blocks(&blocks(&mut r, n * k / 256), GgufFormat::Q4K, &[n, k], d).unwrap();
        let xv: Vec<f32> = (0..70 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for m in [1usize, 2, 5, 16, 17, 33, 70] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                fnv(&mut h, &x.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap());
                if m <= 16 && n % 2 == 0 {
                    fnv(&mut h, &x.try_fast_gguf_act(&w, false).unwrap().to_bits().unwrap());
                    fnv(&mut h, &x.try_fast_gguf_act(&w, true).unwrap().to_bits().unwrap());
                }
            }
            out.push((format!("dense n{n} k{k} {dt:?}"), h));
        }
        // gathered experts over 4 experts: rows 2 (sparse decode), 12 (bucketed), 40 (prefill)
        let e = 4usize;
        let w3 = GgufWeight::from_blocks(&blocks(&mut r, e * n * k / 256), GgufFormat::Q4K, &[e, n, k], d).unwrap();
        let u3 = GgufWeight::from_blocks(&blocks(&mut r, e * n * k / 256), GgufFormat::Q4K, &[e, n, k], d).unwrap();
        for (t, j) in [(1usize, 2usize), (3, 4), (10, 4)] {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            let x = Array::from_slice(&xv[..t * j * k], &[t, j, k], d).unwrap();
            let ids: Vec<u32> = (0..t * j).map(|i| ((i * 5 + i / 3) % e) as u32).collect();
            let ix = Array::from_indices(&ids, &[t, j], d).unwrap();
            fnv(&mut h, &x.try_fast_gather_gguf_matmul(&ix, &w3).unwrap().to_bits().unwrap());
            fnv(&mut h, &x.try_fast_gather_gguf_swiglu(&ix, &w3, &u3).unwrap().to_bits().unwrap());
            out.push((format!("gather n{n} k{k} rows{}", t * j), h));
        }
    }
    out
}

const GOLDEN: &[(&str, u64)] = &[
    ("dense n40 k256 F32", 0xaa76b986470a7b03),
    ("dense n40 k256 BF16", 0x41ab396e9475c504),
    ("dense n40 k256 F16", 0x1da4747e2b8623ea),
    ("gather n40 k256 rows2", 0x573cc3d4e45e9549),
    ("gather n40 k256 rows12", 0xf133907b30b0e650),
    ("gather n40 k256 rows40", 0xb4ec3f7d557974de),
    ("dense n70 k768 F32", 0x4253fbb5d2bab9a8),
    ("dense n70 k768 BF16", 0xdfa49c4e839c8d4c),
    ("dense n70 k768 F16", 0xe2d632cd08bc14ad),
    ("gather n70 k768 rows2", 0xf1b0fb53cf1caa6d),
    ("gather n70 k768 rows12", 0xee3264a0bf28a5d2),
    ("gather n70 k768 rows40", 0x59eaf1c3aa319904),
    ("dense n18 k1536 F32", 0xf67919bd642e4609),
    ("dense n18 k1536 BF16", 0x87f8627ad7398c89),
    ("dense n18 k1536 F16", 0x845050c185af666b),
    ("gather n18 k1536 rows2", 0x6ec7ea5f7e835081),
    ("gather n18 k1536 rows12", 0xe9d91ffe76009f00),
    ("gather n18 k1536 rows40", 0xfa37f827de5f7e6e),
];

#[test]
fn q4k_fast_consumers_hash_as_before_the_file_order_change() {
    let got = run();
    assert_eq!(got.len(), GOLDEN.len(), "record the printed hashes into GOLDEN");
    for ((name, h), (gn, gh)) in got.iter().zip(GOLDEN) {
        assert_eq!(name, gn);
        assert_eq!(h, gh, "{name}: Q4_K T1 output changed");
    }
}
