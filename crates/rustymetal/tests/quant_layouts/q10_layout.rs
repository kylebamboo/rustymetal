//! Q1_0 layout migration pins from the planar decoder at 6af953e1.
use reference::dtype::Dtype;
use reference::gguf::{dequant_f32, repack};
use reference::rng::Rng;
use rustymetal::nn::Linear;
use rustymetal::{Array, Device, GgufFormat, GgufWeight};

const FORMAT: GgufFormat = GgufFormat::Q1_0;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_bits(hash: &mut u64, bits: impl IntoIterator<Item = u32>) {
    for word in bits {
        for byte in word.to_le_bytes() {
            *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
        }
    }
}

fn blocks(rng: &mut Rng, scales: impl IntoIterator<Item = u16>) -> Vec<u8> {
    let mut raw = Vec::new();
    for scale in scales {
        raw.extend(scale.to_le_bytes());
        raw.extend((0..16).map(|_| rng.next_u32() as u8));
    }
    raw
}

#[test]
fn q1_0_exact_dequant_special_scales_match_planar_and_reference() {
    let scales = [
        0x0000, 0x8000, 0x0001, 0x83ff, 0x0400, 0xbc00, 0x7c00, 0xfc00, 0x7e00, 0xfe12, 0x7c01,
        0xfc01,
    ];
    let (n, k) = (scales.len(), 128);
    let raw = blocks(&mut Rng::new(0x100), scales);
    let planes = repack(FORMAT, &raw, n, k).unwrap();
    let want: Vec<_> = (0..n * k)
        .map(|i| dequant_f32(FORMAT, &planes, k, i / k, i % k).to_bits())
        .collect();
    let mut hash = FNV_OFFSET;
    hash_bits(&mut hash, want.iter().copied());
    assert_eq!(hash, 0xd363_4260_c0d5_10a5);
    for device in [Device::Cpu, Device::Gpu] {
        let weight = GgufWeight::from_blocks(&raw, FORMAT, &[n, k], device).unwrap();
        let got = weight
            .try_dequantize(Dtype::F32)
            .unwrap()
            .to_bits()
            .unwrap();
        assert_eq!(got, want, "{device:?} F32 dequantization");
    }
}

fn consumer_hashes(device: Device) -> [u64; 4] {
    let mut rng = Rng::new(0x101);
    let (n, k) = (9, 128);
    let scales: Vec<_> = (0..3 * n).map(|i| 0x2800 + 97 * i as u16).collect();
    let raw = blocks(&mut rng, scales);
    let w = GgufWeight::from_blocks(&raw[..n * 18], FORMAT, &[n, k], device).unwrap();
    let odd = w.try_slice_rows(1, 8).unwrap();
    let even = w.try_slice_rows(2, 9).unwrap();
    let (qs, _) = w.planes();
    assert_eq!(w.distinct_planes().len(), 1);
    assert_eq!((qs.dtype(), qs.shape()), (Dtype::F16, &[n, 9][..]));
    assert_eq!(odd.planes().0.offset(), 0);
    assert_eq!(even.planes().0.offset(), 18);
    let idx = Array::from_indices(&[8, 0, 5, 5, 2], &[5], device).unwrap();
    let take = w.try_take_rows(&idx).unwrap();
    let xv: Vec<_> = (0..70 * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let gv: Vec<_> = (0..5 * n).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let mut hashes = [FNV_OFFSET; 4];
    for (dt, hash) in [Dtype::F32, Dtype::F16, Dtype::BF16]
        .into_iter()
        .zip(&mut hashes)
    {
        for weight in [&w, &odd, &even, &take] {
            hash_bits(hash, weight.try_dequantize(dt).unwrap().to_bits().unwrap());
        }
        for m in 1..=70 {
            let x = Array::from_slice(&xv[..m * k], &[m, k], device)
                .unwrap()
                .astype(dt);
            hash_bits(hash, x.try_gguf_matmul(&w).unwrap().to_bits().unwrap());
            if [1, 16, 33, 70].contains(&m) {
                for weight in [&odd, &even, &take] {
                    hash_bits(hash, x.try_gguf_matmul(weight).unwrap().to_bits().unwrap());
                }
            }
        }
        let fused = Linear::fuse(&[
            &Linear::Gguf {
                w: w.clone(),
                bias: None,
            },
            &Linear::Gguf {
                w: take.clone(),
                bias: None,
            },
        ])
        .unwrap()
        .unwrap();
        let x = Array::from_slice(&xv[..5 * k], &[5, k], device)
            .unwrap()
            .astype(dt);
        hash_bits(hash, fused.forward(&x).unwrap().to_bits().unwrap());
        let g = Array::from_slice(&gv, &[5, n], device).unwrap().astype(dt);
        let (_, dx) =
            rustymetal::grad::vjp(|p| Ok(vec![p[0].try_gguf_matmul(&w)?]), &[x], &[g]).unwrap();
        hash_bits(hash, dx[0].to_bits().unwrap());
    }
    let stack = GgufWeight::from_blocks(&raw, FORMAT, &[3, n, k], device).unwrap();
    let x = Array::from_slice(&xv[..8 * k], &[4, 2, k], device).unwrap();
    let ix = Array::from_indices(&[0, 2, 1, 1, 2, 0, 0, 1], &[4, 2], device).unwrap();
    hash_bits(
        &mut hashes[3],
        x.try_gather_gguf_matmul(&ix, &stack)
            .unwrap()
            .to_bits()
            .unwrap(),
    );
    hashes
}

#[test]
fn q1_0_exact_consumers_match_planar_hashes() {
    for device in [Device::Cpu, Device::Gpu] {
        assert_eq!(
            consumer_hashes(device),
            [
                0x63c3_d7db_18bc_40b5,
                0xfb28_fedf_ef8a_1a6f,
                0x48c4_bca9_ff91_4fb4,
                0x2041_0e4c_f282_ec53
            ],
            "{device:?} F32, F16, BF16 and gathered-expert hashes"
        );
    }
}

#[test]
fn q1_0_expert_splits_match_aligned_views_and_odd_row_copies() {
    let (e, n, k) = (3, 5, 128);
    let raw = blocks(
        &mut Rng::new(0x102),
        (0..e * n).map(|i| 0x2800 + 173 * i as u16),
    );
    for device in [Device::Cpu, Device::Gpu] {
        let w = GgufWeight::from_blocks(&raw, FORMAT, &[e, n, k], device).unwrap();
        let parts = w.try_split_expert_rows(&[1, 1, 3]).unwrap();
        let x = Array::from_slice(&vec![0.25; e * k], &[e, 1, k], device).unwrap();
        let ids = Array::from_indices(&[2, 0, 1], &[e, 1], device).unwrap();
        let mut first = 0;
        for (weight, rows) in parts.iter().zip([1, 1, 3]) {
            let separate: Vec<_> = raw
                .chunks_exact(n * 18)
                .flat_map(|expert| &expert[first * 18..(first + rows) * 18])
                .copied()
                .collect();
            let copy = GgufWeight::from_blocks(&separate, FORMAT, &[e, rows, k], device).unwrap();
            assert_eq!(
                weight
                    .try_dequantize(Dtype::F32)
                    .unwrap()
                    .to_bits()
                    .unwrap(),
                copy.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap()
            );
            assert_eq!(
                x.try_gather_gguf_matmul(&ids, weight)
                    .unwrap()
                    .to_bits()
                    .unwrap(),
                x.try_gather_gguf_matmul(&ids, &copy)
                    .unwrap()
                    .to_bits()
                    .unwrap()
            );
            first += rows;
        }
    }
}

#[test]
fn q1_0_weight_construction_preserves_error_messages() {
    use rustymetal::Error;
    let d = Device::Cpu;
    assert!(matches!(GgufWeight::from_blocks(&[], FORMAT, &[1, 127], d),
        Err(Error::InvalidArgument(m)) if m == "q1_0: K = 127 must be a positive multiple of 128"));
    assert!(
        matches!(GgufWeight::from_blocks(&[0; 17], FORMAT, &[1, 128], d),
        Err(Error::InvalidArgument(m)) if m == "q1_0: 17 bytes for [1, 128], expected 18")
    );
    assert!(
        matches!(GgufWeight::from_blocks_scaled(&[0; 18], FORMAT, &[1, 128], d, &[1.0]),
        Err(Error::InvalidArgument(m)) if m == "q1_0: a tensor scale applies to NVFP4 only")
    );
}
