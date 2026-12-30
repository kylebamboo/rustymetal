use reference::rng::Rng;
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};

fn blocks(fmt: GgufFormat, count: usize) -> Vec<u8> {
    let mut rng = Rng::new(0x2300);
    let mut raw = vec![0; fmt.block_bytes() * count];
    for (i, block) in raw.chunks_exact_mut(fmt.block_bytes()).enumerate() {
        for byte in block.iter_mut() {
            *byte = rng.next_u32() as u8;
        }
        let d = [0x2800u16, 0xb000, 0x3400][i % 3].to_le_bytes();
        match fmt {
            GgufFormat::Q2K => {
                block[80..82].copy_from_slice(&d);
                block[82..84].copy_from_slice(&0x2c00u16.to_le_bytes());
            }
            GgufFormat::Q3K => {
                block[0] = [0x11, 0xe2, 0x64][i % 3];
                block[96] = [0x5a, 0xc3, 0x39][i % 3];
                block[108..110].copy_from_slice(&d);
            }
            _ => unreachable!(),
        }
    }
    raw
}

fn digest(arrays: &[Array]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for a in arrays {
        for word in a.to_bits().unwrap() {
            for byte in word.to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    hash
}

fn consumer_digests(fmt: GgufFormat, n: usize, k: usize, device: Device) -> [[u64; 3]; 3] {
    let raw = blocks(fmt, 3 * n * (k / 256));
    let w = GgufWeight::from_blocks(
        &raw[..n * (k / 256) * fmt.block_bytes()],
        fmt,
        &[n, k],
        device,
    )
    .unwrap();
    let experts = GgufWeight::from_blocks(&raw, fmt, &[3, n, k], device).unwrap();
    let rows = Array::from_indices(&[n as u32 - 1, 0, 1, 1], &[4], device).unwrap();
    let gathered = w.try_take_rows(&rows).unwrap();
    let slice = w.try_slice_rows(1, n).unwrap();
    let routing = Array::from_indices(&[2, 1, 0, 1, 2, 0], &[3, 2], device).unwrap();
    let mut rng = Rng::new(0x2535);
    let x: Vec<_> = (0..33 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let g: Vec<_> = (0..5 * n).map(|_| rng.uniform(-1.0, 1.0)).collect();
    [Dtype::F32, Dtype::F16, Dtype::BF16].map(|dt| {
        let dequant = digest(&[
            w.try_dequantize(dt).unwrap(),
            gathered.try_dequantize(dt).unwrap(),
            slice.try_dequantize(dt).unwrap(),
        ]);
        let mut dense: Vec<_> = [1, 5, 33]
            .into_iter()
            .map(|m| {
                Array::from_slice(&x[..m * k], &[m, k], device)
                    .unwrap()
                    .astype(dt)
                    .try_gguf_matmul(&w)
                    .unwrap()
            })
            .collect();
        let g = Array::from_slice(&g, &[5, n], device).unwrap().astype(dt);
        dense.push(g.try_gguf_matmul_t_weight(&w).unwrap());
        let xd = Array::from_slice(&x[..6 * k], &[3, 2, k], device)
            .unwrap()
            .astype(dt);
        let gathered = digest(&[xd.try_gather_gguf_matmul(&routing, &experts).unwrap()]);
        [dequant, digest(&dense), gathered]
    })
}

// F32, F16 and BF16, each with dequant/row views, dense/dX and gathered matmul.
// Recorded on CPU and Metal at planar baseline 4039963f.
const Q2K_PLANAR: [[u64; 3]; 3] = [
    [
        0xbf3b_325f_886d_3065,
        0xe1d6_149b_a65c_d551,
        0x292d_e271_3b7c_e5db,
    ],
    [
        0xb495_459d_4a09_95e9,
        0x1329_ece2_e267_8659,
        0x063c_fbc0_9c53_d45d,
    ],
    [
        0xb89a_7e6b_02e9_6c95,
        0xf294_f923_fb1b_ad30,
        0x2560_0c7d_a368_a4fc,
    ],
];
const Q3K_PLANAR: [[u64; 3]; 3] = [
    [
        0x58e2_2316_09d6_7baf,
        0x2154_433e_91e4_19bb,
        0xa7aa_6624_55b2_b7cc,
    ],
    [
        0xf06f_05cb_3352_20fe,
        0x7691_3bfc_2a9f_e2e7,
        0x9a39_75fc_3e7c_08a1,
    ],
    [
        0xbea5_e355_149e_4a0f,
        0xb9c3_abed_8b90_fa02,
        0x5b20_85e8_576d_cf77,
    ],
];

#[test]
fn gguf_q2k_verbatim_block_stride() {
    let fmt = GgufFormat::Q2K;
    let raw = blocks(fmt, 6);
    let words: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    for dev in [Device::Cpu, Device::Gpu] {
        assert_eq!(consumer_digests(fmt, 3, 512, dev), Q2K_PLANAR, "{dev:?}");
        let w = GgufWeight::from_blocks(&raw, fmt, &[3, 512], dev).unwrap();
        let (qs, meta) = w.planes();
        assert_eq!((qs.dtype(), qs.shape()), (Dtype::U32, &[3, 42][..]));
        assert_eq!(qs.to_bits().unwrap(), words);
        assert_eq!(meta.to_bits().unwrap(), words);
    }
}

#[test]
fn gguf_q3k_odd_block_tail() {
    let fmt = GgufFormat::Q3K;
    let raw = blocks(fmt, 4);
    let bytes = fmt.block_bytes();
    let words = |r: &[u8]| {
        r.as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u32::from(u16::from_le_bytes(b)))
            .collect::<Vec<_>>()
    };
    for dev in [Device::Cpu, Device::Gpu] {
        assert_eq!(consumer_digests(fmt, 9, 768, dev), Q3K_PLANAR, "{dev:?}");
        let w = GgufWeight::from_blocks(&raw[..3 * bytes], fmt, &[3, 256], dev).unwrap();
        let (qs, meta) = w.planes();
        assert_eq!((qs.dtype(), qs.shape()), (Dtype::F16, &[3, 55][..]));
        assert_eq!(qs.to_bits().unwrap(), words(&raw[..3 * bytes]));
        assert_eq!(meta.to_bits().unwrap(), words(&raw[..3 * bytes]));
        let sub = w.try_slice_rows(1, 3).unwrap();
        let direct = GgufWeight::from_blocks(&raw[bytes..3 * bytes], fmt, &[2, 256], dev).unwrap();
        assert_eq!(sub.planes().0.offset(), 0);
        assert_eq!(
            sub.planes().0.to_bits().unwrap(),
            words(&raw[bytes..3 * bytes])
        );
        assert_eq!(
            digest(&[sub.try_dequantize(Dtype::F32).unwrap()]),
            digest(&[direct.try_dequantize(Dtype::F32).unwrap()])
        );

        let fused = GgufWeight::from_blocks(&raw, fmt, &[2, 2, 256], dev).unwrap();
        let x = Array::from_slice(&[0.5; 512], &[2, 1, 256], dev).unwrap();
        let route = Array::from_indices(&[1, 0], &[2, 1], dev).unwrap();
        for (i, part) in fused
            .try_split_expert_rows(&[1, 1])
            .unwrap()
            .iter()
            .enumerate()
        {
            let mut subset = raw[i * bytes..(i + 1) * bytes].to_vec();
            subset.extend(&raw[(2 + i) * bytes..(3 + i) * bytes]);
            let direct = GgufWeight::from_blocks(&subset, fmt, &[2, 1, 256], dev).unwrap();
            assert_eq!(
                x.try_gather_gguf_matmul(&route, part)
                    .unwrap()
                    .to_bits()
                    .unwrap(),
                x.try_gather_gguf_matmul(&route, &direct)
                    .unwrap()
                    .to_bits()
                    .unwrap()
            );
            // The odd half has its own planes because it cannot bind at +2 bytes.
            let (qs, _) = if i == 1 {
                part.planes()
            } else {
                part.try_planes().unwrap()
            };
            assert_eq!(qs.offset(), 0);
            assert_eq!(qs.to_bits().unwrap(), words(&subset));
        }
    }
}
