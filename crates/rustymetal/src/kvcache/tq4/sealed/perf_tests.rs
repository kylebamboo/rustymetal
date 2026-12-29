use super::super::{SealedPlane, attend, attend_with_extra};
use super::{
    SEALED_MERGE_THREADS, check_sealed_threads, sealed_attention_threads, sealed_split_bytes,
    select_sealed_dispatch,
};
use crate::kvcache::{KvCache, KvCacheConfig, KvPlane, KvQuant};
use crate::{Array, Device, Dtype, Error, Result};

const WIDTHS: [usize; 4] = [64, 128, 256, 512];
const MODES: [KvQuant; 3] = [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2];
const TYPES: [(Dtype, Dtype, f32); 4] = [
    (Dtype::F16, Dtype::F16, 1e-3),
    (Dtype::BF16, Dtype::BF16, 1e-2),
    (Dtype::F32, Dtype::F16, 1e-4),
    (Dtype::F32, Dtype::BF16, 1e-4),
];

fn cache(mode: KvQuant) -> KvCache {
    KvCache::new(
        1,
        KvCacheConfig {
            quant: Some(mode),
            ..Default::default()
        },
    )
}

fn sample(shape: &[usize], seed: u64, dtype: Dtype) -> Result<Array> {
    let mut rng = reference::rng::Rng::new(seed);
    let values = (0..shape.iter().product())
        .map(|_| rng.uniform(-0.75, 0.75))
        .collect::<Vec<_>>();
    Array::from_slice(&values, shape, Device::Gpu)?.try_astype(dtype)
}

fn append(c: &mut KvCache, k: &Array, v: &Array) -> Result<()> {
    let planes = c.append_kv_layer(0, k, v)?;
    c.commit(vec![Some(planes)], vec![None], k.shape()[2]);
    crate::eval(&c.arrays())
}

fn sealed_pair<'a>(planes: (&'a KvPlane, &'a KvPlane)) -> (&'a SealedPlane, &'a SealedPlane) {
    let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = planes else {
        panic!("expected sealed K/V")
    };
    (k, v)
}

fn assert_parity(actual: &Array, exact: &Array, tol: f32, label: &str) -> Result<()> {
    let actual = actual.to_vec()?;
    let exact = exact.to_vec()?;
    assert!(
        actual.iter().chain(&exact).all(|v| v.is_finite()),
        "{label}: expected finite output"
    );
    reference::check::assert_max_diff_le(&actual, &exact, tol, label);
    Ok(())
}

#[test]
fn sealed_gqa_multisplit_decode_modes_widths_dtypes_and_gate() -> Result<()> {
    for d in WIDTHS {
        for mode in MODES {
            for (qd, kd, tol) in TYPES {
                let (hkv, tk) = (if d == 512 { 1 } else { 2 }, 1040);
                let mut c = cache(mode);
                let key = sample(&[1, hkv, tk, d], 71, kd)?;
                let value = sample(&[1, hkv, tk, d], 42, kd)?;
                append(&mut c, &key, &value)?;
                let (key, value) = sealed_pair(
                    c.planes(0)
                        .ok_or_else(|| Error::Internal("missing test planes".into()))?,
                );
                for group in [1, 3, 4, 8] {
                    let h = group * hkv;
                    for tq in [1, 2, 5, 16] {
                        let offset = tk - tq;
                        assert!(select_sealed_dispatch(true, d, h, hkv, tq, offset).2 > 1);
                        let q = sample(&[1, h, tq, d], 25, qd)?;
                        let rel = (tq == 1 || tq == 5)
                            .then(|| sample(&[1, h, tq, 193], 17, Dtype::F32))
                            .transpose()?;
                        let run =
                            |fast| attend(&q, key, value, 0, offset, 0.125, fast, rel.as_ref());
                        let label = format!("{mode:?}/{qd:?}/{kd:?}, D={d}, GQA={group}, Tq={tq}");
                        assert_parity(&run(true)?, &run(false)?, tol, &label)?;
                        if tq == 1 {
                            let gate = sample(q.shape(), 33, Dtype::F32)?;
                            let run = |fast| {
                                attend_with_extra(
                                    &q,
                                    key,
                                    value,
                                    0,
                                    offset,
                                    0.125,
                                    fast,
                                    None,
                                    Some(&gate),
                                )
                            };
                            assert_parity(&run(true)?, &run(false)?, tol, &label)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sealed_mma_prefill_modes_widths_dtypes_and_fresh_seams() -> Result<()> {
    for d in WIDTHS {
        for mode in MODES {
            for (qd, kd, tol) in TYPES {
                for offset in [0, 77, 512] {
                    let mut c = cache(mode);
                    if offset > 0 {
                        let prefix = sample(&[1, 1, offset, d], 28, kd)?;
                        append(&mut c, &prefix, &prefix)?;
                    }
                    for tq in [17, 33, 64, 80, 129] {
                        let q = sample(&[1, 3, tq, d], 19, qd)?;
                        let k = sample(&[1, 1, tq, d], 20, kd)?;
                        let v = sample(&[1, 1, tq, d], 21, kd)?;
                        let pair = c.append_kv_layer(0, &k, &v)?;
                        let (k, v) = sealed_pair((&pair.0, &pair.1));
                        let rel = (offset != 0)
                            .then(|| sample(&[1, 3, tq, 89], 22, Dtype::F32))
                            .transpose()?;
                        let run = |fast| attend(&q, k, v, 0, offset, 0.125, fast, rel.as_ref());
                        let label =
                            format!("{mode:?}/{qd:?}/{kd:?}, D={d}, Tq={tq}, offset={offset}");
                        assert_parity(&run(true)?, &run(false)?, tol, &label)?;
                        if offset == 77 && tq == 33 {
                            let gate = sample(q.shape(), 23, Dtype::F32)?;
                            let run = |fast| {
                                attend_with_extra(
                                    &q,
                                    k,
                                    v,
                                    0,
                                    offset,
                                    0.125,
                                    fast,
                                    None,
                                    Some(&gate),
                                )
                            };
                            assert_parity(&run(true)?, &run(false)?, tol, &label)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sealed_mma_masks_future_nonfinite_k_and_v() -> Result<()> {
    for (d, q_dtype, kv_dtype, tol) in [
        (64, Dtype::F32, Dtype::F16, 1e-4),
        (512, Dtype::F16, Dtype::F16, 1e-3),
        (512, Dtype::BF16, Dtype::BF16, 1e-2),
    ] {
        for (offset, tq, poison) in [(0, 33, 15), (77, 33, 79), (77, 33, 94)] {
            let end = offset + tq;
            let q = Array::from_slice(&vec![0.0; tq * d], &[1, 1, tq, d], Device::Gpu)?.try_astype(q_dtype)?;
            for poison_key in [false, true] {
                let mut c = cache(KvQuant::TqK3V2);
                if offset > 0 {
                    let prefix = sample(&[1, 1, offset, d], 27, kv_dtype)?;
                    append(&mut c, &prefix, &prefix)?;
                }
                let clean = sample(&[1, 1, tq, d], 32, kv_dtype)?;
                let poison_bits = kv_dtype.store(f32::NAN) as u16 | 1;
                let poisoned = Array::from_bits16(
                    &vec![poison_bits; d], &[1, 1, 1, d], kv_dtype, Device::Gpu,
                )?;
                let poisoned = Array::try_write_slice(&clean, &poisoned, 2, poison - offset)?;
                let (k, v) = if poison_key {
                    (&poisoned, &clean)
                } else {
                    (&clean, &poisoned)
                };
                let pair = c.append_kv_layer(0, k, v)?;
                let (k, v) = sealed_pair((&pair.0, &pair.1));
                let run = |fast| attend(&q, k, v, 0, offset, 0.125, fast, None);
                let before = poison - offset;
                assert_parity(
                    &run(true)?.try_slice(2, 0, before)?,
                    &run(false)?.try_slice(2, 0, before)?,
                    tol,
                    "future poison",
                )?;
                for fast in [false, true] {
                    let bits = run(fast)?.try_slice(2, before, end - offset)?.to_bits()?;
                    assert!(
                        bits.iter().all(|&b| b == q_dtype.store(f32::NAN)),
                        "fast={fast}, poison={poison}, K={poison_key}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn shared_plane_rejects_independent_append_and_sparse_decode() -> Result<()> {
    use crate::kvcache::persist::{StateReader, StateWriter};
    use crate::kvcache::tq4::persist;
    use crate::kvcache::{DyadicLayerState, DyadicRope, DyadicSparseConfig};
    use crate::{AttnImpl, ExecMode};

    let (d, len) = (512, 85);
    let input = sample(&[1, 1, len, d], 19, Dtype::F16)?;
    let one = input.try_slice(2, 0, 1)?;
    let weights = Array::from_slice(&vec![1.0; d], &[d], Device::Gpu)?;
    let update_needed = "shared-plane sealed KV requires Fast Gemma 4 attention";
    let sparse_error = "dyadic sparse attention does not support shared-plane sealed KV";
    for half in [0, 64] {
        let mut c = cache(KvQuant::SealedTq4);
        let mut divisors = vec![f32::INFINITY; d / 2];
        divisors[..half].fill(1.0);
        let (_, pair) = super::super::keqv::try_append(
            &c, 0, &input, &input, &input, &weights, Some(&divisors), AttnImpl::Exact, true,
        )?.ok_or_else(|| Error::Internal("expected shared-plane sealed KV".into()))?;
        c.commit(vec![Some(pair)], vec![None], len);
        let (k, v) = c.planes(0).ok_or_else(|| Error::Internal("missing sealed planes".into()))?;
        assert!(matches!(
            c.attend_window_mode(0, &one, &one, &one, 1.0, 0, AttnImpl::Exact, false),
            Err(Error::Unsupported(s)) if s == update_needed
        ));
        let mut state = DyadicLayerState::try_new(
            DyadicSparseConfig::new(1), 0, 1, DyadicRope::try_new(d, vec![], false)?,
        )?;
        let pos = (len - 1) as u32;
        assert!(matches!(
            state.try_decode_metal((k, v), &one, pos, 1.0, ExecMode::Fast),
            Err(Error::Unsupported(s)) if s == sparse_error
        ));

        let (k, v) = sealed_pair((k, v));
        let mut incompatible = v.clone();
        incompatible.rotary_half = None;
        let bad_geometry = |v, w| {
            super::super::attend_impl(&one, k, v, 0, len - 1, 1.0, true, None, None, Some(w))
        };
        for (v, w) in [
            (&incompatible, &weights),
            (v, &weights.try_slice(0, 0, d - 1)?),
            (v, &Array::from_slice(&vec![1.0; d], &[d], Device::Cpu)?),
        ] {
            assert!(matches!(
                bad_geometry(v, w),
                Err(Error::InvalidArgument(s)) if s == "sealed KV attention shape or dtype mismatch"
            ));
        }
        let limit = crate::eval::fast_attn::T1_LOGICAL_ENDPOINT_MAX;
        assert!(matches!(
            super::super::keqv::attend_donor(
                &one, &KvPlane::Sealed(k.clone()), &KvPlane::Sealed(v.clone()), 0, limit as usize, true, &weights,
            ),
            Err(Error::Unsupported(s)) if s == format!("attention logical endpoint {} exceeds T1 limit {limit}", limit + 1)
        ));

        let mut writer = StateWriter::new(Vec::new());
        persist::write_sealed(&mut writer, k, v, len)?;
        let (bytes, _) = writer.finish()?;
        let mut reader = StateReader::new(bytes.as_slice());
        assert_eq!(reader.u8()?, persist::TAG_SEALED);
        let (k, v) = persist::read_sealed(&mut reader, Device::Cpu, Some(KvQuant::SealedTq4), len, false)?;
        reader.finish()?;
        assert!(matches!(
            state.try_decode(&k, &v, pos, &vec![0.0; d]),
            Err(Error::Unsupported(s)) if s == sparse_error
        ));
        if half != 0 {
            let (k, v) = sealed_pair((&k, &v));
            let (mut k, mut v) = (k.clone(), v.clone());
            k.rotary_half = None;
            v.rotary_half = None;
            assert!(matches!(
                state.try_decode(&KvPlane::Sealed(k), &KvPlane::Sealed(v), pos, &vec![0.0; d]),
                Err(Error::InvalidArgument(s)) if s == "dyadic sealed KV prefix or geometry mismatch"
            ));
        }
        let mut reader = StateReader::new(bytes.as_slice());
        assert_eq!(reader.u8()?, persist::TAG_SEALED);
        assert!(matches!(
            persist::read_sealed(&mut reader, Device::Cpu, Some(KvQuant::SealedTq4), len, true),
            Err(Error::Format(s)) if s == format!("KV state: {sparse_error}")
        ));
    }
    Ok(())
}

#[test]
fn sealed_multisplit_ignores_empty_rows_and_canonicalizes_poisoned_meta() -> Result<()> {
    let (d, tk, tq) = (64, 600, 16);
    assert!(select_sealed_dispatch(true, d, 1, 1, tq, tk - tq).2 > 1);
    let zero = Array::from_slice(&vec![0.0; tk * d], &[1, 1, tk, d], Device::Gpu)?;
    for (qd, kd, canonical) in [
        (Dtype::F32, Dtype::BF16, 0x7fc00000),
        (Dtype::F16, Dtype::F16, 0x7e00),
        (Dtype::BF16, Dtype::BF16, 0x7fc0),
    ] {
        let mut c = cache(KvQuant::TqK3V2);
        let kv = zero.try_astype(kd)?;
        append(&mut c, &kv, &kv)?;
        let (k, v) = sealed_pair(
            c.planes(0)
                .ok_or_else(|| Error::Internal("missing test planes".into()))?,
        );
        let q = zero.try_slice(2, 0, tq)?.try_astype(qd)?;
        let good = attend(&q, k, v, 0, tk - tq, 1.0, true, None)?;
        assert!(good.to_bits()?.iter().all(|&x| x == 0));
        let mut broken = k.clone();
        let poison = Array::from_bits16(&[0x7e00], &[1, 1, 1, 1], Dtype::F16, Device::Gpu)?;
        broken.meta = Array::try_write_slice(&k.meta, &poison, 2, 128)?;
        let bad = attend(&q, &broken, v, 0, tk - tq, 1.0, true, None)?;
        assert!(bad.to_bits()?.iter().all(|&x| x == canonical));

        // The last split starts at position 592, after the first query in this tile.
        assert_eq!(select_sealed_dispatch(true, d, 1, 1, 2, 591).2, 10);
        let early = attend(&q.try_slice(2, 0, 2)?, k, v, 0, 591, 1.0, true, None)?;
        assert!(early.to_bits()?.iter().all(|&x| x == 0));
    }
    Ok(())
}

#[test]
fn sealed_split_and_mma_preserve_dense_sink_isolation_to_bits() -> Result<()> {
    for d in WIDTHS {
        let tk = 600;
        let zeros = Array::from_slice(&vec![0.0; tk * d], &[1, 1, tk, d], Device::Gpu)?;
        for first in [8192.0f32, f32::INFINITY] {
            let mut data = vec![0.0; tk * d];
            data[0] = first;
            data[1] = 1.0 / 4096.0;
            let v = Array::from_slice(&data, zeros.shape(), Device::Gpu)?.try_astype(Dtype::BF16)?;
            let mut c = cache(KvQuant::TqK4V2);
            append(&mut c, &zeros.try_astype(Dtype::BF16)?, &v)?;
            let (k, v) = sealed_pair(
                c.planes(0)
                    .ok_or_else(|| Error::Internal("missing test planes".into()))?,
            );
            for tq in [1, 17, 33] {
                let q = zeros.try_slice(2, 0, tq)?;
                let offset = tk - tq;
                let mut data_rel = vec![0.0; tq * tk];
                for r in 0..tq {
                    data_rel[r * tk + offset + r] = 150.0;
                }
                let rel = Array::from_slice(&data_rel, &[1, 1, tq, tk], Device::Gpu)?;
                for fast in [false, true] {
                    let got = attend(&q, k, v, 0, offset, 1.0, fast, Some(&rel))?.to_bits()?;
                    let expected = (0..tq)
                        .flat_map(|_| data[..d].iter().map(|x| x.to_bits()))
                        .collect::<Vec<_>>();
                    assert_eq!(got, expected, "D={d}, V[0]={first}, Tq={tq}, fast={fast}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sealed_t1_chunk_parity_and_repeatability() -> Result<()> {
    let d = 128;
    let kv = sample(&[1, 1, 97, d], 71, Dtype::BF16)?;
    let q = sample(&[1, 2, 20, d], 33, Dtype::F32)?;
    let run = |chunks: &[usize], fast| -> Result<Vec<u32>> {
        let mut c = cache(KvQuant::TqK4V2);
        let prefix = kv.try_slice(2, 0, 77)?;
        append(&mut c, &prefix, &prefix)?;
        let mut output = Vec::new();
        let mut offset = 0;
        for &tq in chunks {
            let q = q.try_slice(2, offset, offset + tq)?;
            let kv = kv.try_slice(2, offset + 77, offset + 77 + tq)?;
            let pair = c.append_kv_layer(0, &kv, &kv)?;
            let (k, v) = sealed_pair((&pair.0, &pair.1));
            let y = attend(&q, k, v, 0, offset + 77, 0.125, fast, None)?;
            output.extend(y.try_transpose(&[0, 2, 1, 3])?.to_bits()?);
            c.commit(vec![Some(pair)], vec![None], tq);
            offset += tq;
        }
        Ok(output)
    };
    for chunks in [&[20][..], &[1; 20][..]] {
        let t1 = run(chunks, true)?;
        assert_eq!(t1, run(chunks, true)?);
        let to_floats = |bits: Vec<u32>| bits.into_iter().map(f32::from_bits).collect::<Vec<_>>();
        reference::check::assert_max_diff_le(
            &to_floats(t1),
            &to_floats(run(chunks, false)?),
            1e-4,
            "T1 chunk parity",
        );
    }
    Ok(())
}

#[test]
fn sealed_pipeline_geometry_and_dispatch_limits() -> Result<()> {
    let ctx = kernels::Context::new()?;
    let lib = ctx.compile_domain_for("t1_tq4_sealed_prefill_d128_f32_kvf16")?;
    for d in WIDTHS {
        for (stage, suffixes, threads) in [
            (
                "decode",
                &["f16", "bf16", "f32_kvf16", "f32_kvbf16"][..],
                sealed_attention_threads(true, 16),
            ),
            (
                "prefill",
                &["f16", "bf16", "f32_kvf16", "f32_kvbf16"][..],
                sealed_attention_threads(true, 17),
            ),
            ("merge", &["f16", "bf16", "f32"][..], SEALED_MERGE_THREADS),
        ] {
            for suffix in suffixes {
                let name = format!("t1_tq4_sealed_{stage}_d{d}_{suffix}");
                let pipeline = ctx.pipeline(&name)?;
                assert!(
                    pipeline.max_total_threads_per_threadgroup() >= threads,
                    "{name}, threads={threads}"
                );
                let scratch_limit = if stage == "prefill" {
                    16 * 1024
                } else {
                    20 * 1024
                };
                assert!(
                    pipeline.static_threadgroup_memory_length() <= scratch_limit,
                    "{name}, scratch limit {scratch_limit}"
                );
                if stage == "decode" {
                    let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
                    assert!(
                        !flags.register_spill && !flags.thread_invariant_register_spill,
                        "{name} must have zero register spills: {flags:?}"
                    );
                }
            }
        }
        if d >= 128 {
            for dt in [Dtype::F16, Dtype::BF16, Dtype::F32] {
                let name = format!("t1_tq4_sealed_qrot_d{d}_{}", dt.name());
                let pso = ctx.pipeline(&name)?;
                assert!(pso.max_total_threads_per_threadgroup() >= 128, "{name}");
                assert_eq!(pso.static_threadgroup_memory_length(), 0, "{name}");
                let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
                assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
            }
        }
    }
    let shared_dense = "t1_tq4_sealed_decode_d128_f32_kvbf16_shared_dense";
    let pso = ctx.pipeline(shared_dense)?;
    assert!(pso.max_total_threads_per_threadgroup() >= 128, "{shared_dense}");
    assert!(pso.static_threadgroup_memory_length() <= 6 * 1024, "{shared_dense}");
    let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(shared_dense)?)?;
    assert!(
        !flags.register_spill && !flags.thread_invariant_register_spill,
        "{shared_dense} must have zero register spills: {flags:?}"
    );
    assert!(matches!(
        check_sealed_threads("prefill", 256, 128),
        Err(Error::Unsupported(s)) if s == "prefill: 256 threads per threadgroup, pipeline max 128"
    ));
    let limit = 8 * 2 * 3 * 129;
    assert_eq!(sealed_split_bytes(2, 3, 128, limit)?, limit);
    for (rows, cap) in [(2, limit - 1), (usize::MAX, usize::MAX)] {
        assert!(matches!(
            sealed_split_bytes(rows, 3, 128, cap),
            Err(Error::Unsupported(s)) if s == "sealed attention split buffer exceeds Metal allocation limit"
        ));
    }
    Ok(())
}

#[test]
fn sealed_dispatch_occupancy_static_table() {
    let decode = "t1_tq4_sealed_decode";
    let prefill = "t1_tq4_sealed_prefill";
    for (d, h, hkv, tq, offset, expected) in [
        (64, 8, 2, 1, 128, (decode, 4, 2, 64)),
        (128, 32, 8, 1, 8191, (decode, 4, 32, 256)),
        (256, 32, 8, 5, 8191, (decode, 2, 4, 2048)),
        (512, 32, 2, 1, 8191, (decode, 1, 8, 1024)),
        (512, 32, 2, 1, 599, (decode, 1, 5, 128)),
        (64, 8, 2, 17, 0, (prefill, 16, 1, 256)),
        (128, 32, 8, 33, 77, (prefill, 16, 1, 256)),
        (256, 32, 8, 64, 0, (prefill, 8, 1, 256)),
        (512, 32, 2, 129, 512, (prefill, 8, 1, 256)),
    ] {
        assert_eq!(
            select_sealed_dispatch(true, d, h, hkv, tq, offset),
            expected
        );
    }
}

#[test]
fn sealed_gpu_rejects_mismatched_capacities() -> Result<()> {
    let c = cache(KvQuant::TqK3V2);
    let data = sample(&[1, 1, 80, 64], 16, Dtype::BF16)?;
    let pair = c.append_kv_layer(0, &data, &data)?;
    let (k, v) = sealed_pair((&pair.0, &pair.1));
    let mut v = v.clone();
    v.meta = v.meta.try_slice(2, 0, 1)?;
    let q = data.try_slice(2, 0, 1)?;
    assert!(matches!(
        attend(&q, k, &v, 0, 79, 0.125, true, None)?.to_bits(),
        Err(Error::Internal(s)) if s == "sealed KV K/V capacities disagree"
    ));
    Ok(())
}

#[test]
fn sealed_shared_dense_d128_f32_kvbf16_poison_isolation_and_splits() -> Result<()> {
    let (d, hkv, group, tk) = (128, 2, 3, 81);
    let h = hkv * group;
    let mut c = cache(KvQuant::SealedTq4);
    let key = sample(&[1, hkv, tk, d], 71, Dtype::BF16)?;
    let value = sample(&[1, hkv, tk, d], 42, Dtype::BF16)?;
    append(&mut c, &key, &value)?;
    let (k, v) = sealed_pair(
        c.planes(0)
            .ok_or_else(|| Error::Internal("missing test planes".into()))?,
    );
    let q = sample(&[1, h, 1, d], 25, Dtype::F32)?;
    let q_clean = q.to_vec()?;
    let meta_shape = k.meta.shape();
    let meta_clean: Vec<u16> = k.meta.to_bits()?.into_iter().map(|b| b as u16).collect();
    let (cap, groups) = (meta_shape[2], meta_shape[3]);
    let canonical_qnan = 0x7fc0_0000u32;

    for (offset, expected_splits) in [(79, 1), (80, 2)] {
        let dispatch = select_sealed_dispatch(true, d, h, hkv, 1, offset);
        assert_eq!(dispatch.0, "t1_tq4_sealed_decode");
        assert_eq!(dispatch.2, expected_splits);

        let clean = attend(&q, k, v, 0, offset, 0.125, true, None)?;
        let repeat = attend(&q, k, v, 0, offset, 0.125, true, None)?;
        let exact = attend(&q, k, v, 0, offset, 0.125, false, None)?;
        assert_parity(&clean, &exact, 1e-4, &format!("shared_dense offset={offset}"))?;
        let clean_bits = clean.to_bits()?;
        assert_eq!(
            clean_bits,
            repeat.to_bits()?,
            "shared_dense Fast repeatability offset={offset}"
        );

        for poisoned_kv in 0..hkv {
            let mut broken_k = k.clone();
            let mut meta_bits = meta_clean.clone();
            meta_bits[(poisoned_kv * cap + 17) * groups] = 0x7e00;
            broken_k.meta = Array::from_bits16(&meta_bits, meta_shape, Dtype::F16, Device::Gpu)?;
            let got = attend(&q, &broken_k, v, 0, offset, 0.125, true, None)?.to_bits()?;
            for qh in 0..h {
                let row = &got[qh * d..(qh + 1) * d];
                if qh / group == poisoned_kv {
                    assert!(
                        row.iter().all(|&b| b == canonical_qnan),
                        "expected canonical qNaN on poisoned kv={poisoned_kv} qh={qh} offset={offset}"
                    );
                } else {
                    assert_eq!(
                        row,
                        &clean_bits[qh * d..(qh + 1) * d],
                        "expected clean bitwise match on kv={} qh={qh} offset={offset}",
                        qh / group
                    );
                }
            }
        }

        for poisoned_q in [0, 1, 2] {
            let mut q_vals = q_clean.clone();
            q_vals[poisoned_q * d + 7] = f32::from_bits(0x7fc0_0001);
            let q_bad = Array::from_slice(&q_vals, &[1, h, 1, d], Device::Gpu)?;
            let got = attend(&q_bad, k, v, 0, offset, 0.125, true, None)?.to_bits()?;
            for qh in 0..h {
                let row = &got[qh * d..(qh + 1) * d];
                if qh == poisoned_q {
                    assert!(
                        row.iter().all(|&b| b == canonical_qnan),
                        "expected canonical qNaN on poisoned_q={poisoned_q} offset={offset}"
                    );
                } else {
                    assert_eq!(
                        row,
                        &clean_bits[qh * d..(qh + 1) * d],
                        "expected clean bitwise match on partner/clean qh={qh} (poisoned_q={poisoned_q}) offset={offset}"
                    );
                }
            }
        }
    }
    Ok(())
}
