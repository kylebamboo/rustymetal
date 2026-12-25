use super::super::super::{KvCache, KvCacheConfig, KvPlane, KvQuant};
use super::{attend, ops::seal_64};
use crate::{Array, Device, Dtype, Result};
use reference::tq4::{CodeWidth, SEAL_ROWS};

fn sample(device: Device, heads: usize, rows: usize, d: usize, mut seed: u64) -> Result<Array> {
    let values = (0..heads * rows * d)
        .map(|i| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 48) as i32 - 32768) as f32 * (1.0 / 65536.0) + (i % d) as f32 * 0.002
        })
        .collect::<Vec<_>>();
    Array::from_slice(&values, &[1, heads, rows, d], device)?.try_astype(Dtype::BF16)
}

fn modes() -> [KvQuant; 3] {
    [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2]
}

fn cache(quant: Option<KvQuant>) -> KvCache {
    KvCache::new(
        1,
        KvCacheConfig {
            quant,
            ..Default::default()
        },
    )
}

fn append(c: &mut KvCache, k: &Array, v: &Array) -> Result<()> {
    let kv = c.append_kv_layer(0, k, v)?;
    c.commit(vec![Some(kv)], vec![None], k.shape()[2]);
    crate::eval(&c.arrays())
}

#[test]
fn sealed_codec_t2_cpu_gpu_zero_ulp() -> Result<()> {
    for d in [64, 128, 256, 512] {
        for width in [CodeWidth::Two, CodeWidth::Three, CodeWidth::Four] {
            let encode = |dev| {
                let x = sample(dev, 2, SEAL_ROWS * 2, d, 78)?;
                let (qs, meta, mean) = seal_64(&x, 5, width == CodeWidth::Two, width)?;
                Ok::<_, crate::Error>((qs.to_bits()?, meta.to_bits()?, mean.to_bits()?))
            };
            assert_eq!(encode(Device::Cpu)?, encode(Device::Gpu)?, "{d}, {width:?}");
        }
    }
    Ok(())
}

#[test]
fn sealed_hoisted_dot_identity() -> Result<()> {
    use reference::ops::{add, mul, sub};
    use reference::tq4::{h64_forward, sign_mask};
    let mask = sign_mask(3, 4, 0, false).map_err(crate::Error::Internal)?;
    let checked = |sample: [f32; 64], q: [f32; 64], mean: [f32; 64]| {
        let dot = |a: &[f32; 64], b: &[f32; 64]| {
            a.iter()
                .zip(b)
                .fold(0.0, |sum, (&a, &b)| add(sum, mul(a, b)))
        };
        let centered = std::array::from_fn(|c| sub(sample[c], mean[c]));
        let fused = add(
            dot(&h64_forward(&q, mask), &h64_forward(&centered, mask)),
            dot(&q, &mean),
        );
        assert!(sub(fused, dot(&q, &sample)).abs() <= 1e-4);
    };
    let mut rng = reference::rng::Rng::new(720);
    for _ in 0..64 {
        checked(
            std::array::from_fn(|_| rng.uniform(-1.0, 1.0)),
            std::array::from_fn(|_| rng.uniform(-1.0, 1.0)),
            std::array::from_fn(|_| rng.uniform(-1.0, 1.0)),
        );
    }
    Ok(())
}

#[test]
fn sealed_flash_prefill_and_mq_decode_match_t2() -> Result<()> {
    for d in [64, 128, 256, 512] {
        for mode in modes() {
            for (tq, rel_sink) in [(17, false), (5, true), (16, false)] {
                let run = |device, fast| -> Result<Vec<u32>> {
                    let mut c = cache(Some(mode));
                    let k = sample(device, 1, 96, d, 81)?;
                    let v = sample(device, 1, 96, d, 93)?;
                    append(&mut c, &k, &v)?;
                    let Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) = &c.layers[0] else {
                        return Err(crate::Error::Internal("test expected sealed KV".into()));
                    };
                    let q = sample(device, 2, tq, d, 9)?;
                    let rel = if rel_sink {
                        Some(sample(device, 2, tq, 913, 7)?.try_astype(Dtype::F32)?)
                    } else {
                        None
                    };
                    attend(&q, k, v, 0, 96 - tq, 0.125, fast, rel.as_ref())?.to_bits()
                };
                let cpu = run(Device::Cpu, false)?;
                assert_eq!(
                    run(Device::Gpu, false)?,
                    cpu,
                    "T2, {mode:?}, D={d}, Tq={tq}"
                );
                assert_eq!(run(Device::Gpu, true)?, cpu, "T1, {mode:?}, D={d}, Tq={tq}");
            }
        }
    }
    Ok(())
}

fn sealed_cursor(c: &KvCache) -> (usize, usize, usize) {
    let Some((KvPlane::Sealed(k), _)) = &c.layers[0] else {
        panic!("missing sealed plane")
    };
    (k.sealed_len, k.tail_len, k.qs.ptr_id() as usize)
}

#[test]
fn sealed_spec_rollback_and_checkpoint_roundtrip() -> Result<()> {
    use crate::kvcache::persist::{StateReader, StateWriter};
    let dev = Device::Cpu;
    for mode in modes() {
        let mut c = cache(Some(mode));
        let start = sample(dev, 1, 79, 64, 2)?;
        append(&mut c, &start, &start)?;
        let (_, _, packed_before) = sealed_cursor(&c);
        let draft = sample(dev, 1, 16, 64, 42)?;
        let too_long = c.with_sealed_verify(17, |_| Ok(()));
        assert!(
            matches!(too_long, Err(crate::Error::Unsupported(s)) if s == super::ERR_SEALED_VERIFY)
        );
        c.with_sealed_verify(16, |c| append(c, &draft, &draft))?;
        assert_eq!(c.len(), 95);
        assert_eq!(sealed_cursor(&c), (0, 79, packed_before));
        c.truncate_speculative(83)?;
        assert_eq!(sealed_cursor(&c), (0, 67, packed_before));
        let next = sample(dev, 1, 1, 64, 42)?;
        c.with_sealed_verify(1, |c| append(c, &next, &next))?;
        assert_eq!(c.len(), 84);
        assert_eq!(sealed_cursor(&c).0, 64);
        assert_eq!(sealed_cursor(&c).1, 4);

        let mut writer = StateWriter::new(Vec::new());
        c.write_state(&mut writer)?;
        let (bytes, _) = writer.finish()?;
        let mut r = StateReader::new(bytes.as_slice());
        let mut loaded = cache(Some(mode));
        loaded.read_state(&mut r, dev)?;
        r.finish()?;
        assert_eq!(sealed_cursor(&loaded).0, 64);
        assert_eq!(sealed_cursor(&loaded).1, 4);
        let mut ck = c.checkpoint()?;
        let more = sample(dev, 1, 130, 64, 65)?;
        c.begin_chunk(&mut ck, 130)?;
        append(&mut c, &more, &more)?;
        c.rollback(ck);
        assert_eq!(c.len(), 84);
        assert_eq!(sealed_cursor(&c).0, 64);
        assert_eq!(sealed_cursor(&c).1, 4);
        let (o, _) = c.attend_mode(0, &next, &next, &next, 0.125, crate::AttnImpl::Exact, false)?;
        let (expected, _) =
            loaded.attend_mode(0, &next, &next, &next, 0.125, crate::AttnImpl::Exact, false)?;
        assert_eq!(o.to_bits()?, expected.to_bits()?);
        let mut stepped = cache(Some(mode));
        append(&mut stepped, &start, &start)?;
        append(&mut stepped, &next, &next)?;
        assert_eq!(
            (
                stepped.len(),
                sealed_cursor(&stepped).0,
                sealed_cursor(&stepped).1
            ),
            (80, 64, 0)
        );
    }
    Ok(())
}

#[test]
fn sealed_twenty_turn_kl_and_sink_retention() -> Result<()> {
    let dev = Device::Cpu;
    let dims = 64;
    for (mode, ceiling) in modes().into_iter().zip([0.05, 0.10, 0.25]) {
        let mut bf16 = cache(None);
        let mut sealed = cache(Some(mode));
        let mut turn_5 = 0.0;
        let mut turn_20 = 0.0;
        for turn in 1..=20u64 {
            let k = sample(dev, 1, 16, dims, turn * 3)?;
            let v = sample(dev, 1, 16, dims, turn * 5)?;
            let q = sample(dev, 1, 16, dims, turn * 7)?;
            let (k, v) = if turn == 1 {
                let values: Vec<f32> = (0..16 * dims)
                    .map(|i| if i % dims == 0 { 4.0 } else { 0.0 })
                    .collect();
                let sink =
                    Array::from_slice(&values, &[1, 1, 16, dims], dev)?.try_astype(Dtype::BF16)?;
                (sink.clone(), sink)
            } else {
                (k, v)
            };
            let q = if turn == 20 {
                let mut needle = vec![0.0; 16 * dims];
                needle[15 * dims] = 8.0;
                Array::from_slice(&needle, &[1, 1, 16, dims], dev)?.try_astype(Dtype::BF16)?
            } else {
                q
            };
            let compare = |cache: &mut KvCache| -> Result<Vec<f32>> {
                let (o, kv) =
                    cache.attend_mode(0, &q, &k, &v, 0.125, crate::AttnImpl::Exact, false)?;
                cache.commit(vec![Some(kv)], vec![None], 16);
                crate::eval(&cache.arrays())?;
                o.to_vec()
            };
            let base = compare(&mut bf16)?;
            let coded = compare(&mut sealed)?;
            let kl = base
                .chunks_exact(dims)
                .zip(coded.chunks_exact(dims))
                .try_fold(0.0, |acc, (p, q)| {
                    reference::kl::kl_divergence_logits_t0_shifted(p, q).map(|v| acc + v)
                })
                .map_err(crate::Error::Internal)?
                / 16.0;
            assert!(kl <= ceiling, "{mode:?}, turn {turn}, KL={kl}");
            if turn == 5 {
                turn_5 = kl;
            }
            if turn == 20 {
                turn_20 = kl;
                for logits in [&base[15 * dims..], &coded[15 * dims..]] {
                    let argmax = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(_, x)| x);
                    assert_eq!(argmax, logits.first());
                }
            }
        }
        assert!(sealed_cursor(&sealed).0 >= 128 && sealed_cursor(&sealed).1 > 0);
        assert!(
            turn_20 <= 3.0 * turn_5.max(0.01),
            "{mode:?}, KL drift {turn_5} -> {turn_20}"
        );
    }
    Ok(())
}

#[test]
fn sealed_auto_policy_prefers_lossless_then_balanced_then_compact() -> Result<()> {
    use crate::preflight::{
        Facts,
        autotune::{ArchTuneCaps, KvQuantCap, ModelByteInventory, solve_auto_kv},
    };
    let mut inv = ModelByteInventory {
        arch_caps: ArchTuneCaps {
            kv_quant_cap: KvQuantCap::SealedTq4 {
                supports_spec_verify: true,
            },
            ..Default::default()
        },
        num_layers: 4,
        f16_kv_bytes_per_token: 4096,
        lm_head_read_bytes: 2 << 20,
        resident_weight_bytes: 1 << 20,
        ..Default::default()
    };
    let reserve = crate::alloc::max_cached_bytes() as u64;
    let facts = |pool: u64| Facts {
        wired_limit_bytes: Some(pool + inv.resident_weight_bytes + reserve),
        ..Default::default()
    };
    let candidates = [9 << 20, 4 << 20, 3 << 20];
    assert_eq!(
        solve_auto_kv(&inv, &facts(32 << 20), 32, 2, candidates, reserve)?.0,
        None
    );
    assert_eq!(
        solve_auto_kv(&inv, &facts(24 << 20), 32, 2, candidates, reserve)?.0,
        Some(KvQuant::TqK4V2)
    );
    assert_eq!(
        solve_auto_kv(&inv, &facts(8 << 20), 32, 2, candidates, reserve)?.0,
        Some(KvQuant::TqK4V2)
    );
    assert_eq!(
        solve_auto_kv(&inv, &facts(7 << 20), 32, 2, candidates, reserve)?.0,
        Some(KvQuant::TqK3V2)
    );
    assert!(
        matches!(solve_auto_kv(&inv, &facts(5 << 20), 32, 2, candidates, reserve),
        Err(crate::Error::Unsupported(s)) if s == "preflight: sealed KV does not fit for ctx=32, slots=2 (pool budget 5242880 B)")
    );
    assert_eq!(
        solve_auto_kv(
            &inv,
            &facts(900 << 10),
            32,
            2,
            [6 << 20, 480 << 10, 352 << 10],
            reserve
        )?
        .0,
        Some(KvQuant::TqK3V2)
    );
    let with_qsa = facts(7 << 20);
    inv.arch_caps.kv_quant_cap = KvQuantCap::None;
    assert_eq!(
        solve_auto_kv(&inv, &with_qsa, 32, 2, candidates, reserve)?.0,
        None
    );
    Ok(())
}

#[test]
fn sealed_split_k_with_fused_gate_matches_exact_output() -> Result<()> {
    let dev = Device::Gpu;
    let mut c = cache(Some(KvQuant::TqK3V2));
    let k = sample(dev, 1, 573, 128, 99)?;
    let v = sample(dev, 1, 573, 128, 171)?;
    append(&mut c, &k, &v)?;
    let Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) = &c.layers[0] else {
        return Err(crate::Error::Internal("test expected sealed KV".into()));
    };
    let q = sample(dev, 4, 1, 128, 63)?.try_astype(Dtype::F32)?;
    let gate = sample(dev, 1, 1, 512, 41)?
        .try_astype(Dtype::F32)?
        .try_reshape(&[1, 1, 512])?;
    let exact = attend(&q, k, v, 0, 572, 0.125, false, None)?.try_reshape(&[1, 1, 512])?;
    let sigmoid = crate::linear::sigmoid_f32(&gate)?;
    let expected = exact.try_binary(&sigmoid, crate::BinaryOp::Mul)?.to_vec()?;
    let observed = super::attend_gated(&q, k, v, 0, 572, 0.125, &gate)?.to_vec()?;
    let err = reference::check::max_abs_diff(&expected, &observed);
    assert!(err <= 1e-4, "split-K and gate max error {err}");
    Ok(())
}

#[test]
fn sealed_global_layout_keeps_swa_bf16_and_rejects_unresolved_auto() -> Result<()> {
    let input = sample(Device::Cpu, 1, 84, 64, 12)?;
    let config = KvCacheConfig {
        quant: Some(KvQuant::TqK4V2),
        ..Default::default()
    };
    let mut cache = KvCache::new(2, config);
    cache.layer_layouts[1] = crate::kvcache::LayerLayout::SwaRing {
        window: 32,
        ring: 1056,
    };
    let full = cache.append_kv_layer(0, &input, &input)?;
    let local = cache.append_kv_layer(1, &input, &input)?;
    assert!(matches!(full, (KvPlane::Sealed(_), KvPlane::Sealed(_))));
    for plane in [&local.0, &local.1] {
        let store = plane
            .as_single()
            .ok_or_else(|| crate::Error::Internal("SWA cache must be single-plane".into()))?;
        assert_eq!(store.dtype(), Dtype::BF16);
        assert_eq!(store.try_slice(2, 0, 84)?.to_bits()?, input.to_bits()?);
    }
    let auto = KvCacheConfig {
        quant: Some(KvQuant::Auto),
        ..config
    };
    assert!(
        matches!(auto.validate(64), Err(crate::Error::InvalidArgument(s))
        if s == "KV storage auto must be resolved before allocating a cache")
    );
    Ok(())
}

fn check_prefill_chunk_invariance(device: Device) -> Result<()> {
    let rows = sample(device, 1, 97, 64, 71)?;
    let q = sample(device, 2, 20, 64, 39)?;
    let run = |chunks: &[usize]| -> Result<Vec<u32>> {
        let mut c = cache(Some(KvQuant::TqK4V2));
        let start = rows.try_slice(2, 0, 77)?;
        append(&mut c, &start, &start)?;
        let mut output = Vec::new();
        let mut offset = 0;
        for &n in chunks {
            let qchunk = q.try_slice(2, offset, offset + n)?;
            let kv = rows.try_slice(2, offset + 77, offset + 77 + n)?;
            let (o, pair) =
                c.attend_mode(0, &qchunk, &kv, &kv, 0.125, crate::AttnImpl::Exact, true)?;
            c.commit(vec![Some(pair)], vec![None], n);
            let Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) = &c.layers[0] else {
                return Err(crate::Error::Internal("test expected sealed KV".into()));
            };
            assert!(k.fresh.is_none() && v.fresh.is_none());
            output.extend(o.try_transpose(&[0, 2, 1, 3])?.to_bits()?);
            offset += n;
        }
        Ok(output)
    };
    assert_eq!(run(&[20])?, run(&[1; 20])?, "{device:?}");
    Ok(())
}

#[test]
fn sealed_prefill_causal_chunk_invariance_cpu() -> Result<()> {
    check_prefill_chunk_invariance(Device::Cpu)
}

#[test]
fn sealed_prefill_causal_chunk_invariance_gpu() -> Result<()> {
    check_prefill_chunk_invariance(Device::Gpu)
}
