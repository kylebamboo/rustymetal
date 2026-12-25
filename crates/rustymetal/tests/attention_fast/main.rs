#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated Flash / MLA / SWA / TQ4 attention & RoPE-scaling suite.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

pub(crate) static TELEMETRY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod flash_attention;
mod flash_d72;
mod flash_kv;
mod mistral_swa;
mod mla_attention;
mod mla_decode_splitk;
mod rope_scaling;
mod tq4_kv_s3;

#[path = "../support/swa_ring_fixture.rs"]
mod swa_ring_fixture;
mod tq16_verify_and_overflow_boundaries;

#[test]
fn nemochonk_qsa_splitk_matches_exact_at_full_and_partial_counts() {
    use rustymetal::qwen4::{QsaSelection, sparse_gqa_attention_cached_with};
    use rustymetal::{Array, Device, Dtype};

    let (h, d, keys, cap) = (16, 256, 2048, 2051);
    let mut rng = reference::rng::Rng::new(30);
    let mut input = |shape: &[usize]| {
        let data: Vec<_> = (0..shape.iter().product()).map(|_| rng.uniform(-0.6, 0.6)).collect();
        Array::from_slice(&data, shape, Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap()
    };
    let k = input(&[1, 1, cap, d]);
    let v = input(&[1, 1, cap, d]);
    // Two and four base groups use the new rule. Six use the existing rule.
    for tq in [1, 2, 3] {
        let q = input(&[1, h, tq, d]);
        let counts = [keys, 23, keys - 7];
        let indices: Vec<_> = (0..tq).flat_map(|row| (0..keys).map(move |i| (i + row) as u32)).collect();
        let sel = QsaSelection::Gathered {
            key_idx: Array::from_indices(&indices, &[1, tq, keys], Device::Gpu).unwrap(),
            counts: Array::from_indices(
                &counts[..tq].iter().map(|&n| n as u32).collect::<Vec<_>>(), &[1, tq], Device::Gpu,
            ).unwrap(),
            row_counts: counts[..tq].to_vec(),
            max_keys: keys,
        };
        let run = |fast| {
            sparse_gqa_attention_cached_with(&q, &k, &v, cap, 0.0625, &sel, 0, fast)
                .unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap()
        };
        for (i, (got, want)) in run(true).into_iter().zip(run(false)).enumerate() {
            assert!((got - want).abs() <= 2e-2 + 2e-2 * want.abs(), "Tq={tq} output[{i}]: {got} vs {want}");
        }
    }
}
