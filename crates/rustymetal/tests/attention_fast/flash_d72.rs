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
    assert!(labels[0].1 >= 1, "{expected_label}: {profile:?}");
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

#[test]
fn d72_empty_bidirectional_keys_use_t2_and_return_positive_zero() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let q = input(1, 16, Dtype::F32, 0, 10);
    let kv = Array::from_slice(&[], &[1, 1, 0, D], Device::Gpu).unwrap();
    let mask = AttnMask::BidirectionalWindow { half_window: 0 };
    let fast = profiled_fast(&q, &kv, &kv, mask, "t1_flash_attn_t2_fallback");
    let exact = Array::try_attention(&q, &kv, &kv, SCALE, mask).unwrap();
    let bits = fast.to_bits().unwrap();
    assert_eq!(bits, vec![0x0000_0000; 16 * D]);
    assert_eq!(bits, exact.to_bits().unwrap());
}

#[test]
fn d72_flash_prefill_variants_have_no_register_spill_and_use_7680_bytes() {
    let ctx = rustymetal::context().unwrap();
    let lib = ctx
        .compile_domain_for("t1_attn_flash_prefill_d72_f32")
        .unwrap();
    for tag in ["f32", "f16", "bf16", "f32_kvf16", "f32_kvbf16"] {
        let name = format!("t1_attn_flash_prefill_d72_{tag}");
        let function = lib.function(&name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&function).unwrap();
        assert!(!flags.register_spill, "{name}: {flags:?}");
        let pipeline = ctx.pipeline(&name).unwrap();
        assert_eq!(pipeline.static_threadgroup_memory_length(), 7680, "{name}");
    }
}

#[test]
fn d72_rectangular_window_with_padded_kv_is_deterministic_and_masks_empty_rows() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (h, hkv, tq, tk) = (4, 2, 37, 19);
    let stride = tk * D + 2;
    let padded_kv = |seed| {
        let mut rng = Rng::new(seed);
        let data: Vec<_> = (0..hkv * stride).map(|_| rng.uniform(-1.5, 1.5)).collect();
        let view = Array::from_slice(&data, &[hkv, stride], Device::Gpu)
            .unwrap()
            .try_slice(1, 0, tk * D)
            .unwrap()
            .try_reshape(&[1, hkv, tk, D])
            .unwrap();
        assert_eq!(view.strides()[1], stride as isize);
        view
    };
    let q = input(h, tq, Dtype::F32, 0, 11);
    let (k, v) = (padded_kv(12), padded_kv(13));
    let mask = AttnMask::BidirectionalWindow { half_window: 0 };
    let fast = profiled_fast(&q, &k, &v, mask, "t1_flash_attn");
    let repeat = Array::try_fast_flash_attention(&q, &k, &v, SCALE, mask).unwrap();
    assert_eq!(fast.to_bits().unwrap(), repeat.to_bits().unwrap());
    let exact = Array::try_attention(&q, &k, &v, SCALE, mask).unwrap();
    let fast = fast.to_vec().unwrap();
    let exact = exact.to_vec().unwrap();
    for head in 0..h {
        let start = head * tq * D;
        let end = start + tk * D;
        reference::check::assert_max_diff_le(
            &fast[start..end],
            &exact[start..end],
            3e-3,
            "visible rows",
        );
        for i in end..start + tq * D {
            assert!(
                fast[i].is_nan() && exact[i].is_nan(),
                "fully masked output at {i}"
            );
        }
    }
}
