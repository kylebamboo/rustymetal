use reference::rng::Rng;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::{Array, AttnMask, Device, Dtype};

const D: usize = 72;
const SCALE: f32 = 0.11785113; // 1/sqrt(72)

fn input(h: usize, s: usize, dt: Dtype, offset: usize, seed: u64) -> Array {
    let n = h * s * D;
    let mut rng = Rng::new(seed);
    let data: Vec<_> = (0..offset + n).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let a = Array::from_slice(&data, &[data.len()], Device::Gpu)
        .unwrap()
        .try_astype(dt)
        .unwrap()
        .try_slice(0, offset, offset + n)
        .unwrap()
        .try_reshape(&[1, h, s, D])
        .unwrap();
    assert_eq!(a.offset(), offset);
    a
}

fn profiled_fast(q: &Array, k: &Array, v: &Array, mask: AttnMask, expected_label: &str) -> Array {
    let out = Array::try_fast_flash_attention(q, k, v, SCALE, mask).unwrap();
    set_kernel_profile(true);
    let _ = kernel_profile();
    let result = out.eval();
    let profile = kernel_profile();
    set_kernel_profile(false);
    result.unwrap();
    let labels: Vec<_> = profile
        .iter()
        .filter(|(name, _, _)| name.starts_with("t1_flash_attn"))
        .collect();
    assert_eq!(
        labels.len(),
        1,
        "q={:?} k={:?} mask={mask:?}: {profile:?}",
        q.shape(),
        k.shape()
    );
    assert_eq!(
        labels[0].0,
        expected_label,
        "q={:?} k={:?} mask={mask:?}",
        q.shape(),
        k.shape()
    );
    out
}

fn check_prefill(q: &Array, k: &Array, v: &Array, mask: AttnMask, tol: f32) {
    let fast = profiled_fast(q, k, v, mask, "t1_flash_attn")
        .to_vec()
        .unwrap();
    let exact = Array::try_attention(q, k, v, SCALE, mask)
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(fast.len(), exact.len());
    for (i, (&got, &want)) in fast.iter().zip(&exact).enumerate() {
        assert!(
            got.is_finite() && want.is_finite() && (got - want).abs() <= tol + tol * want.abs(),
            "D=72 q={:?} k={:?} mask={mask:?} {:?}/{:?} at {i}: got={got}, want={want}, abs/rel tol={tol}",
            q.shape(),
            k.shape(),
            q.dtype(),
            k.dtype()
        );
    }
}

#[test]
fn d72_flash_prefill_matches_exact_across_vision_grids() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for s in [17, 64, 137, 576, 1025] {
        for h in [1, 8, 16] {
            let q = input(h, s, Dtype::F32, 0, 1);
            let k = input(h, s, Dtype::F32, 0, 2);
            let v = input(h, s, Dtype::F32, 0, 3);
            for mask in [
                AttnMask::None,
                AttnMask::BidirectionalWindow { half_window: 19 },
            ] {
                check_prefill(&q, &k, &v, mask, 3e-3);
            }
        }
    }
}

#[test]
fn d72_flash_prefill_matches_exact_for_causal_offsets_and_all_dtype_tags() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (q_dt, kv_dt, tol) in [
        (Dtype::F32, Dtype::F32, 3e-3),
        (Dtype::F16, Dtype::F16, 4e-3),
        (Dtype::BF16, Dtype::BF16, 2e-2),
        (Dtype::F32, Dtype::F16, 4e-3),
        (Dtype::F32, Dtype::BF16, 2e-2),
    ] {
        for (tq, window, offset) in [(16, 0, 0), (37, 13, 1)] {
            // GQA with a shorter, independently tiled Q and an optional scalar load path.
            let q = input(4, tq, q_dt, offset, 4);
            let k = input(2, 83, kv_dt, offset, 5);
            let v = input(2, 83, kv_dt, offset, 6);
            check_prefill(&q, &k, &v, AttnMask::Causal { offset: 46, window }, tol);
        }
    }
}

#[test]
fn d72_short_queries_use_bit_exact_t2_fallback() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for tq in [1, 15] {
        let q = input(1, tq, Dtype::F32, 0, 7);
        let k = input(1, 37, Dtype::F32, 0, 8);
        let v = input(1, 37, Dtype::F32, 0, 9);
        for mask in [
            AttnMask::None,
            AttnMask::Causal {
                offset: 21,
                window: 9,
            },
            AttnMask::BidirectionalWindow { half_window: 0 },
        ] {
            let fast = profiled_fast(&q, &k, &v, mask, "t1_flash_attn_t2_fallback");
            let exact = if matches!(mask, AttnMask::BidirectionalWindow { .. }) {
                Array::try_attention(&q, &k, &v, SCALE, mask)
            } else {
                Array::try_flash_attention(&q, &k, &v, SCALE, mask)
            }
            .unwrap();
            assert_eq!(
                fast.to_bits().unwrap(),
                exact.to_bits().unwrap(),
                "Tq={tq} mask={mask:?}"
            );
        }
    }
}
