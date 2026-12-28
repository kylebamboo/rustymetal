#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Q8_0 storage layout pin (the Q4_0 twin is `q40_layout.rs`): the results of every consumer of a
//! Q8_0 weight (dequantise, the exact-tier matmuls on GPU and CPU, the transposed product, row
//! slicing, row gathers, fused row stacks and the gathered expert matmul) hash to the values
//! recorded on the planar layout before Q8_0 moved to verbatim 34-byte / 17-u16 interleaved rows
//! (docs/QUANT_LAYOUT.md). The layout changes addresses only, so every hash is unchanged.
//! K covers odd and even block counts (3, 2, 7, 32 blocks per row) and odd/even row counts.
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::nn::Linear;
use rustymetal::{Array, Device, GgufFormat, GgufWeight};

fn fnv(h: &mut u64, bits: &[u32]) {
    for &b in bits {
        for byte in b.to_le_bytes() {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
}

/// Random Q8_0 blocks (34 bytes) with a moderate finite f16 `d` (the first two bytes).
fn blocks(fmt: GgufFormat, r: &mut Rng, n_blocks: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity(n_blocks * fmt.block_bytes());
    for _ in 0..n_blocks {
        let mut b: Vec<u8> = (0..fmt.block_bytes()).map(|_| r.next_u32() as u8).collect();
        let e = 1 + r.next_u32() % 17;
        let h = ((r.next_u32() & 1) << 15) as u16 | (e << 10) as u16 | (r.next_u32() & 0x3ff) as u16;
        b[0..2].copy_from_slice(&h.to_le_bytes());
        raw.extend(b);
    }
    raw
}

fn run(d: Device, fmt: GgufFormat, seed: u64) -> Vec<(String, u64)> {
    let mut out = vec![];
    let mut r = Rng::new(seed);
    for (n, k) in [(37usize, 96usize), (40, 64), (9, 224), (12, 1024)] {
        let raw = blocks(fmt, &mut r, n * k / 32);
        let w = GgufWeight::from_blocks(&raw, fmt, &[n, k], d).unwrap();
        let xv: Vec<f32> = (0..70 * k).map(|_| r.uniform(-1.0, 1.0)).collect();
        let gv: Vec<f32> = (0..5 * n).map(|_| r.uniform(-1.0, 1.0)).collect();
        for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            fnv(&mut h, &w.try_dequantize(dt).unwrap().to_bits().unwrap());
            let sl = w.try_slice_rows(3, n - 2).unwrap();
            fnv(&mut h, &sl.try_dequantize(dt).unwrap().to_bits().unwrap());
            let idx = Array::from_indices(&[n as u32 - 1, 0, 5, 5, 2], &[5], d).unwrap();
            let tk = w.try_take_rows(&idx).unwrap();
            fnv(&mut h, &tk.try_dequantize(dt).unwrap().to_bits().unwrap());
            for m in [1usize, 2, 5, 33, 70] {
                let x = Array::from_slice(&xv[..m * k], &[m, k], d).unwrap().astype(dt);
                for wt in [&w, &sl, &tk] {
                    fnv(&mut h, &x.try_gguf_matmul(wt).unwrap().to_bits().unwrap());
                }
            }
            let x = Array::from_slice(&xv[..3 * k], &[3, k], d).unwrap().astype(dt);
            let fused = Linear::fuse(&[
                &Linear::Gguf { w: w.clone(), bias: None },
                &Linear::Gguf { w: tk.clone(), bias: None },
            ])
            .unwrap()
            .unwrap();
            fnv(&mut h, &fused.forward(&x).unwrap().to_bits().unwrap());
            // the transposed product through the autodiff of the matmul: dx = g @ W
            let g = Array::from_slice(&gv[..5 * n], &[5, n], d).unwrap().astype(dt);
            let wc = w.clone();
            let xs = Array::from_slice(&xv[..5 * k], &[5, k], d).unwrap().astype(dt);
            let (_, dx) = rustymetal::grad::vjp(move |p| Ok(vec![p[0].try_gguf_matmul(&wc)?]), &[xs], &[g]).unwrap();
            fnv(&mut h, &dx[0].to_bits().unwrap());
            out.push((format!("{d:?} n{n} k{k} {dt:?}"), h));
        }
        // gathered experts: [E, N, K] over 3 experts
        let e = 3usize;
        let raw3 = blocks(fmt, &mut r, e * n * k / 32);
        let w3 = GgufWeight::from_blocks(&raw3, fmt, &[e, n, k], d).unwrap();
        let x3 = Array::from_slice(&xv[..4 * 2 * k], &[4, 2, k], d).unwrap();
        let ix = Array::from_indices(&[0u32, 2, 1, 1, 2, 0, 0, 1], &[4, 2], d).unwrap();
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        fnv(&mut h, &x3.try_gather_gguf_matmul(&ix, &w3).unwrap().to_bits().unwrap());
        out.push((format!("{d:?} gather n{n} k{k}"), h));
    }
    out
}

const GOLDEN_Q80: &[(&str, u64)] = &[
    ("Gpu n37 k96 F32", 0x55b7aa333c7c1c52),
    ("Gpu n37 k96 BF16", 0xc3fadc32dd677deb),
    ("Gpu n37 k96 F16", 0x203cfe7f10c5c464),
    ("Gpu gather n37 k96", 0xcd99843a5fcf5329),
    ("Gpu n40 k64 F32", 0x0b2fa605dc937f9a),
    ("Gpu n40 k64 BF16", 0xcc52668658cdd5b9),
    ("Gpu n40 k64 F16", 0x297c665de6b153d4),
    ("Gpu gather n40 k64", 0xdf564a94b95e201a),
    ("Gpu n9 k224 F32", 0x3b5b6e7390153d4d),
    ("Gpu n9 k224 BF16", 0x8602caec8ad7d3b7),
    ("Gpu n9 k224 F16", 0x407ff5899e6ebd01),
    ("Gpu gather n9 k224", 0xf9b7b3cafed9ef09),
    ("Gpu n12 k1024 F32", 0xca5a16cc51ef8dd3),
    ("Gpu n12 k1024 BF16", 0x219ec82d70d44b9c),
    ("Gpu n12 k1024 F16", 0x1e2837734be5664d),
    ("Gpu gather n12 k1024", 0x8f1eba67ddd41064),
    ("Cpu n37 k96 F32", 0x55b7aa333c7c1c52),
    ("Cpu n37 k96 BF16", 0xc3fadc32dd677deb),
    ("Cpu n37 k96 F16", 0x203cfe7f10c5c464),
    ("Cpu gather n37 k96", 0xcd99843a5fcf5329),
    ("Cpu n40 k64 F32", 0x0b2fa605dc937f9a),
    ("Cpu n40 k64 BF16", 0xcc52668658cdd5b9),
    ("Cpu n40 k64 F16", 0x297c665de6b153d4),
    ("Cpu gather n40 k64", 0xdf564a94b95e201a),
    ("Cpu n9 k224 F32", 0x3b5b6e7390153d4d),
    ("Cpu n9 k224 BF16", 0x8602caec8ad7d3b7),
    ("Cpu n9 k224 F16", 0x407ff5899e6ebd01),
    ("Cpu gather n9 k224", 0xf9b7b3cafed9ef09),
    ("Cpu n12 k1024 F32", 0xca5a16cc51ef8dd3),
    ("Cpu n12 k1024 BF16", 0x219ec82d70d44b9c),
    ("Cpu n12 k1024 F16", 0x1e2837734be5664d),
    ("Cpu gather n12 k1024", 0x8f1eba67ddd41064),
];

#[test]
fn q8_0_consumers_hash_as_before_the_layout_change() {
    let fmt = GgufFormat::Q8_0;
    let mut got = run(Device::Gpu, fmt, 0x8080);
    got.extend(run(Device::Cpu, fmt, 0x8080));
    if std::env::var_os("QL_RECORD").is_some() {
        for (n, h) in &got {
            println!("    (\"{n}\", {h:#018x}),");
        }
    }
    assert_eq!(got.len(), GOLDEN_Q80.len());
    for ((name, h), (gn, gh)) in got.iter().zip(GOLDEN_Q80) {
        assert_eq!(name, gn);
        assert_eq!(h, gh, "{name}: {fmt:?} consumer output changed");
    }
}
