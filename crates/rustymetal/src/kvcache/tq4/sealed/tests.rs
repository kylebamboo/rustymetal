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
                    let q = sample(device, 2, tq, d, 9)?.try_astype(Dtype::F32)?;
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
                let fast = run(Device::Gpu, true)?;
                let floats = |bits: Vec<u32>| bits.into_iter().map(f32::from_bits).collect::<Vec<_>>();
                let err = reference::check::max_abs_diff(&floats(fast), &floats(cpu));
                assert!(err <= 1e-4, "T1, {mode:?}, D={d}, Tq={tq}, error={err}");
            }
        }
    }
    Ok(())
}

#[test]
fn sealed_wide_t1_preserves_dense_sink_channels() -> Result<()> {
    let dev = Device::Gpu;
    let d = 512;
    for first in [8192.0f32, f32::INFINITY] {
        let mut values = vec![0.0; 17 * d];
        values[0] = first;
        values[1] = 1.0 / 4096.0;
        let k = Array::from_slice(&vec![0.0f32; 17 * d], &[1, 1, 17, d], dev)?;
        let v = Array::from_slice(&values, k.shape(), dev)?.try_astype(Dtype::BF16)?;
        for tq in [1, 17] {
            let q = k.try_slice(2, 0, tq)?;
            let mut c = cache(Some(KvQuant::TqK4V2));
            append(&mut c, &q.try_astype(Dtype::BF16)?, &v.try_slice(2, 0, tq)?)?;
            let (k, v) = sealed_pair(&c);
            for fast in [false, true] {
                let out = attend(&q, k, v, 0, 0, 1.0, fast, None)?.try_slice(2, 0, 1)?.to_bits()?;
                let expected: Vec<u32> = values[..d].iter().map(|x| x.to_bits()).collect();
                assert_eq!(out, expected, "Tq={tq} fast={fast} sink V[0]={first}");
            }
        }
    }
    Ok(())
}

#[test]
fn sealed_t1_has_zero_register_spills() -> Result<()> {
    let ctx = kernels::Context::new()?;
    let lib = ctx.compile_domain_for("t1_tq4_sealed_decode_d64_bf16")?;
    let mut count = 0;
    for d in [64, 128, 256, 512] {
        for (stage, dtypes) in [
            ("decode", &["f16", "bf16", "f32_kvf16", "f32_kvbf16"][..]),
            ("prefill", &["f16", "bf16", "f32_kvf16", "f32_kvbf16"][..]),
            ("merge", &["f16", "bf16", "f32"][..]),
        ] {
            for dtype in dtypes {
                let name = format!("t1_tq4_sealed_{stage}_d{d}_{dtype}");
                let flags = ctx.device.compute_pipeline_spill_flags(&lib.function(&name)?)?;
                assert!(!flags.register_spill, "{name} must have kernelRegisterSpill=0");
                count += 1;
            }
        }
    }
    assert_eq!(count, 44);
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
    const D: usize = 64;
    const VOCAB: usize = 13;
    let dev = Device::Cpu;
    let w_out = Array::from_slice(
        &(0..D * VOCAB).map(|i| match i {
            0 => 1.0,
            VOCAB => -1.0,
            i if i % VOCAB >= 2 => ((i * 31 % 97) as f32 / 96.0 - 0.5) * 0.25,
            _ => 0.0,
        }).collect::<Vec<_>>(),
        &[D, VOCAB], dev,
    )?;
    let argmax = |z: &[f32]| {
        // Ascending vocabulary order breaks ties in favor of the first token.
        (1..z.len()).fold(0, |best, i| if z[i] > z[best] { i } else { best })
    };
    let rollout = |mode, sink: bool| -> Result<_> {
        let mut c = cache(mode);
        let mut prior = 0;
        let mut turns = Vec::new();
        for turn in 1..=20u64 {
            let seed = turn * 187 + prior as u64;
            let mut k = sample(dev, 1, 16, D, seed * 3)?;
            let mut v = sample(dev, 1, 16, D, seed * 5)?;
            let mut q = sample(dev, 1, 16, D, seed * 7)?;
            if turn == 1 {
                let axis = |ch, x| Array::from_slice(
                    &(0..16 * D).map(|i| if i % D == ch { x } else { 0.0 }).collect::<Vec<_>>(),
                    &[1, 1, 16, D], dev,
                )?.try_astype(Dtype::BF16);
                k = axis(0, if sink { 8.0 } else { 0.0 })?;
                v = axis(if sink { 0 } else { 1 }, 4.0)?;
            }
            if turn == 20 {
                let mut needle = vec![0.0; D];
                needle[0] = 16.0;
                q = Array::try_write_slice(&q, &Array::from_slice(&needle, &[1, 1, 1, D], dev)?.try_astype(Dtype::BF16)?, 2, 15)?;
            }
            let (o, kv) = c.attend_mode(0, &q, &k, &v, 0.125, crate::AttnImpl::Exact, false)?;
            c.commit(vec![Some(kv)], vec![None], 16);
            crate::eval(&c.arrays())?;
            let logits = o.try_astype(Dtype::F32)?.try_reshape(&[16, D])?.try_matmul(&w_out)?.to_vec()?;
            prior = argmax(&logits[15 * VOCAB..]);
            turns.push(logits);
        }
        if mode.is_some() {
            assert!(sealed_cursor(&c).0 >= 128 && sealed_cursor(&c).1 > 0);
        }
        Ok((turns, prior))
    };
    let (base, token) = rollout(None, true)?;
    assert_eq!(token, 0);
    assert_ne!(rollout(None, false)?.1, token, "last-turn token depends on the sink");
    for (mode, ceiling) in modes().into_iter().zip([0.05, 0.10, 0.25]) {
        let (sealed, sealed_token) = rollout(Some(mode), true)?;
        assert_eq!(sealed_token, token);
        let mut kl = Vec::new();
        for (turn, (p, q)) in base.iter().zip(&sealed).enumerate() {
            let divergence = p.as_chunks::<VOCAB>().0.iter().zip(q.as_chunks::<VOCAB>().0)
                .try_fold(0.0, |acc, (p, q)| {
                    reference::kl::kl_divergence_logits_t0_shifted(p, q).map(|v| acc + v)
                }).map_err(crate::Error::Internal)? / 16.0;
            assert!(divergence <= ceiling, "{mode:?}, turn {}, KL={divergence}", turn + 1);
            kl.push(divergence);
        }
        assert!(kl[19] <= 3.0 * kl[4].max(0.01), "{mode:?}, KL drift {} -> {}", kl[4], kl[19]);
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
    for d in [128, 512] {
        let mut c = cache(Some(KvQuant::TqK3V2));
        let k = sample(dev, 1, 573, d, 99)?;
        let v = sample(dev, 1, 573, d, 171)?;
        append(&mut c, &k, &v)?;
        let Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) = &c.layers[0] else {
            return Err(crate::Error::Internal("test expected sealed KV".into()));
        };
        let q = sample(dev, 4, 1, d, 63)?.try_astype(Dtype::F32)?;
        let gate = sample(dev, 1, 1, 4 * d, 41)?
            .try_astype(Dtype::F32)?
            .try_reshape(&[1, 1, 4 * d])?;
        let exact = attend(&q, k, v, 0, 572, 0.125, false, None)?.try_reshape(&[1, 1, 4 * d])?;
        let sigmoid = crate::linear::sigmoid_f32(&gate)?;
        let expected = exact.try_binary(&sigmoid, crate::BinaryOp::Mul)?.to_vec()?;
        let observed = super::attend_gated(&q, k, v, 0, 572, 0.125, &gate)?.to_vec()?;
        let err = reference::check::max_abs_diff(&expected, &observed);
        assert!(err <= 1e-4, "split-K and gate at D={d}, max error {err}");
    }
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
                c.attend_mode(0, &qchunk, &kv, &kv, 0.125, crate::AttnImpl::Exact, false)?;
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

fn sealed_pair(cache: &KvCache) -> (&super::SealedPlane, &super::SealedPlane) {
    let Some((KvPlane::Sealed(k), KvPlane::Sealed(v))) = cache.planes(0) else {
        panic!("missing sealed K/V")
    };
    (k, v)
}

fn saved_kv(cache: &KvCache) -> Result<Vec<u8>> {
    let mut writer = crate::kvcache::persist::StateWriter::new(Vec::new());
    cache.write_state(&mut writer)?;
    Ok(writer.finish()?.0)
}

#[test]
fn sealed_persistence_omits_unsaved_rejected_and_rolled_back_rows() -> Result<()> {
    let (dev, mode) = (Device::Cpu, Some(KvQuant::TqK4V2));
    let prefix = sample(dev, 2, 80, 64, 2)?;
    let make = |seed| -> Result<_> {
        let mut c = cache(mode);
        append(&mut c, &prefix, &prefix)?;
        let suffix = sample(dev, 2, 3, 64, seed)?;
        append(&mut c, &suffix, &suffix)?;
        let mut imported = cache(mode);
        imported.import_shared_prefix(&c.export_shared_stateless_at(80)?)?;
        Ok(imported)
    };
    let mut a = make(11)?;
    let b = make(29)?;
    let original = saved_kv(&b)?;
    assert_eq!(saved_kv(&a)?, original);
    let draft = sample(dev, 2, 16, 64, 31)?;
    a.with_sealed_verify(16, |c| append(c, &draft, &draft))?;
    a.truncate_speculative(80)?;
    assert_eq!(saved_kv(&a)?, original);
    let grow = sample(dev, 2, 64, 64, 89)?;
    let ck = a.checkpoint_chunk(64)?;
    append(&mut a, &grow, &grow)?;
    a.rollback(ck);
    let snapshot = saved_kv(&a)?;
    // Backing capacity may grow. Only the packed prefix and occupied 16-bit rows have payload.
    let mut loaded = cache(mode);
    let mut reader = crate::kvcache::persist::StateReader::new(snapshot.as_slice());
    loaded.read_state(&mut reader, dev)?;
    reader.finish()?;
    let (k, v) = sealed_pair(&loaded);
    for p in [k, v] {
        for (a, occupied) in p.arrays().into_iter().zip([16, 64, 64, 1, 0]) {
            assert!(a.try_slice(2, occupied, a.shape()[2])?.to_bits()?.iter().all(|&x| x == 0));
        }
    }
    Ok(())
}

#[test]
fn sealed_v3_wrapped_swa_save_scrubs_rejected_rows() -> Result<()> {
    use crate::kvcache::{LayerLayout, persist::StateReader};
    let dev = Device::Cpu;
    let cfg = KvCacheConfig { quant: Some(KvQuant::TqK4V2), ..Default::default() };
    let make = || {
        let mut c = KvCache::new(2, cfg);
        c.layer_layouts[1] = LayerLayout::SwaRing { window: 16, ring: 128 };
        c
    };
    let push = |c: &mut KvCache, x: &Array| -> Result<()> {
        let full = c.append_kv_layer(0, x, x)?;
        let swa = c.append_kv_layer(1, x, x)?;
        c.commit(vec![Some(full), Some(swa)], vec![None; 2], x.shape()[2]);
        crate::eval(&c.arrays())
    };
    for keep in [124, 144, 252] {
        let run = |seed| -> Result<_> {
            let mut c = make();
            for start in (0..keep).step_by(112) {
                push(&mut c, &sample(dev, 2, (keep - start).min(112), 64, 71 + start as u64)?)?;
            }
            let draft = sample(dev, 2, 8, 64, seed)?;
            c.with_sealed_verify(8, |c| push(c, &draft))?;
            c.truncate_speculative(keep)?;
            assert_eq!(c.ring_end(), keep + 8);
            let (k, v) = c.stores(1).expect("live SWA planes");
            let live = (k.to_bits()?, v.to_bits()?);
            let payload = saved_kv(&c)?;
            assert_eq!((k.to_bits()?, v.to_bits()?), live);
            assert_eq!(c.ring_end(), keep + 8);
            let mut restored = make();
            let mut reader = StateReader::new(payload.as_slice());
            restored.read_state(&mut reader, dev)?;
            reader.finish()?;
            assert_eq!(restored.ring_end(), keep + 8);
            let (rk, rv) = restored.stores(1).expect("restored SWA planes");
            for (before, after) in [(k, rk), (v, rv)] {
                assert_eq!(c.layer_rows(1, before, keep - 16, keep)?.to_bits()?,
                    restored.layer_rows(1, after, keep - 16, keep)?.to_bits()?);
            }
            Ok(payload)
        };
        assert_eq!(run(17)?, run(79)?, "kept {keep} rows");
    }
    Ok(())
}

#[test]
fn sealed_partial_growth_rollback_recovers_coherent_capacities() -> Result<()> {
    use crate::alloc::fault;
    let dev = Device::Gpu;
    let mode = Some(KvQuant::TqK3V2);
    for n in [79, 84] {
        let prefix = sample(dev, 2, n, 64, 12)?;
        let mut c = cache(mode);
        append(&mut c, &prefix, &prefix)?;
        let orig_cap = sealed_pair(&c).0.qs.shape()[2];
        let next = sample(dev, 2, 1, 64, 57)?;
        let eval_next = |c: &KvCache| {
            c.attend_mode(0, &next, &next, &next, 0.125, crate::AttnImpl::Exact, false)?.0.to_bits()
        };
        let expected = eval_next(&c)?;
        let grow = sample(dev, 2, 66, 64, 41)?;
        let ck = c.checkpoint_chunk(66)?;
        let pair = c.append_kv_layer(0, &grow, &grow)?;
        c.commit(vec![Some(pair)], vec![None], 66);
        let (k, v) = sealed_pair(&c);
        k.qs.eval()?;
        assert!(k.qs.shape()[2] > orig_cap && !v.qs.is_evaluated());
        fault::fail_after(0);
        let failed = v.qs.eval();
        c.rollback(ck);
        fault::clear();
        assert!(failed.is_err());
        assert!(!c.poisoned);
        assert_eq!(c.len(), n);
        let (k, v) = sealed_pair(&c);
        for p in [k, v] {
            assert_eq!((p.qs.shape()[2], p.meta.shape()[2], p.blk_mean.shape()[2]), (orig_cap, orig_cap, orig_cap / 64));
        }
        assert_eq!(eval_next(&c)?, expected);
    }
    Ok(())
}

#[test]
fn sealed_shared_prefix_and_turn_rewind_rebase_tail() -> Result<()> {
    use crate::kvcache::rewind::{capture_turn_checkpoint, kv_quant_tag, restore_checkpoint_into_cache};
    let dev = Device::Cpu;
    let mode = Some(KvQuant::SealedTq4);
    let mut c = cache(mode);
    let x = sample(dev, 1, 100, 64, 71)?;
    append(&mut c, &x, &x)?;
    let full = c.export_shared_stateless_at(100)?;
    assert!(full.slice_stateless(50).is_none());
    let prefix = full.slice_stateless(90).expect("90 retains the sealed block");
    let mut imported = cache(mode);
    imported.import_shared_prefix(&prefix)?;
    assert_eq!(sealed_cursor(&imported).1, 10);

    let mut draft = cache(mode);
    let first = x.try_slice(2, 0, 79)?;
    let more = x.try_slice(2, 79, 83)?;
    append(&mut draft, &first, &first)?;
    draft.with_sealed_verify(4, |c| append(c, &more, &more))?;
    imported.import_shared_prefix(&draft.export_shared_stateless_at(79)?)?;
    assert_eq!(sealed_cursor(&imported).1, 63);
    imported.with_sealed_verify(4, |c| append(c, &more, &more))?;
    assert_eq!((sealed_cursor(&imported).0, sealed_cursor(&imported).1), (0, 67));

    let mut c = KvCache::new(2, *c.config());
    c.layer_layouts[1] = crate::kvcache::LayerLayout::SwaRing { window: 16, ring: 128 };
    let fill = |c: &mut KvCache, x: &Array| -> Result<()> {
        let pair = (c.append_kv_layer(0, x, x)?, c.append_kv_layer(1, x, x)?);
        c.commit(vec![Some(pair.0), Some(pair.1)], vec![None; 2], x.shape()[2]);
        crate::eval(&c.arrays())
    };
    fill(&mut c, &x.try_slice(2, 0, 90)?)?;
    let tag = kv_quant_tag(c.config());
    let cp = capture_turn_checkpoint(&c, &[0; 90], None, 17, tag)?;
    fill(&mut c, &x.try_slice(2, 90, 100)?)?;
    assert!(restore_checkpoint_into_cache(&mut c, &cp, 17, tag, dev).is_ok());
    assert_eq!(sealed_cursor(&c).1, 10);
    Ok(())
}

#[test]
fn sealed_relative_buckets_reach_past_1024() -> Result<()> {
    let run = |dev, fast| -> Result<Vec<f32>> {
        let mut c = cache(Some(KvQuant::SealedTq4));
        let zeros = Array::from_slice(&vec![0.0; 1026 * 64], &[1, 1, 1026, 64], dev)?;
        let mut values = vec![0.0; 1026 * 64];
        for j in 0..3 { values[j * 64 + j] = 1.0; }
        let values = Array::from_slice(&values, zeros.shape(), dev)?;
        append(&mut c, &zeros, &values)?;
        let (k, v) = sealed_pair(&c);
        let q = zeros.try_slice(2, 0, 1)?;
        let mut out = Vec::new();
        for distance in [1023, 1024, 1025] {
            let mut rel = vec![0.0; 1030];
            rel[distance] = 25.0;
            let rel = Array::from_slice(&rel, &[1, 1, 1, 1030], dev)?;
            let y = attend(&q, k, v, 0, 1025, 0.125, fast, Some(&rel))?.to_vec()?;
            assert!(y[1025 - distance] > 0.999);
            out.extend(y);
        }
        Ok(out)
    };
    let cpu = run(Device::Cpu, false)?;
    assert_eq!(cpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        run(Device::Gpu, false)?.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
    reference::check::assert_max_diff_le(&run(Device::Gpu, true)?, &cpu, 1e-4, "relative buckets");
    Ok(())
}

#[test]
fn sealed_codec_raw_bits_f16_bf16_and_causal_poison() -> Result<()> {
    for dt in [Dtype::F16, Dtype::BF16] {
        let encode = |dev| -> Result<_> {
            let mut bits = vec![0; 64 * 64];
            for row in 0..64 {
                let start = row * 64;
                bits[start] = if row % 2 == 0 { 0x8000 } else { 0 };
                bits[start + 1] = 1 + (row % 2) as u16;
                bits[start + 2] = if dt == Dtype::F16 { 0x7c00 } else { 0x7f80 };
                bits[start + 3] = if dt == Dtype::F16 { 0x7e01 } else { 0x7fc1 };
                if dt == Dtype::BF16 {
                    bits[start + 4] = 0x4800; // F16 mean overflow
                    bits[start + 5] = match row { 0 => 0x4c00, 1 => 0x3f80, 2 => 0xcc00, _ => 0 };
                }
            }
            let raw = Array::from_bits16(&bits, &[1, 1, 64, 64], dt, dev)?;
            let (q, m, mean) = seal_64(&raw, 0, false, CodeWidth::Three)?;
            let mean = mean.to_bits()?;
            assert_eq!(mean[0], 0);
            assert_eq!(&mean[2..4], &[0x7e00, 0x7e00]);
            if dt == Dtype::BF16 {
                // 2^25, 1, -2^25 gives zero with the ordered f32 left fold.
                assert_eq!(&mean[4..6], &[0x7e00, 0]);
            } else {
                assert_eq!(mean[1], 2);
            }
            // Separate finite rows from the non-finite group to check subnormal scales.
            let sub = Array::from_bits16(
                &(0..64 * 64).map(|i| (i / 64 % 2) as u16).collect::<Vec<_>>(),
                &[1, 1, 64, 64], Dtype::F16, dev,
            )?;
            let scale = seal_64(&sub, 0, false, CodeWidth::Four)?.1.to_bits()?;
            assert!(scale.iter().any(|&m| m > 0 && m < 0x400));
            let max_f16 = Array::from_bits16(
                &(0..64 * 64).map(|i| if i / 64 % 2 == 0 { 0x7bff } else { 0xfbff }).collect::<Vec<_>>(),
                &[1, 1, 64, 64], Dtype::F16, dev,
            )?;
            let (words, scales, mean_zero) = seal_64(&max_f16, 0, false, CodeWidth::Four)?;
            assert!(mean_zero.to_bits()?.iter().all(|&x| x == 0));
            assert!(scales.to_bits()?.iter().all(|&x| x == 0x7e00));
            assert!(words.to_bits()?.iter().all(|&x| x == 0));
            Ok((q.to_bits()?, m.to_bits()?, mean, scale))
        };
        assert_eq!(encode(Device::Cpu)?, encode(Device::Gpu)?, "{dt:?}");
    }

    let run = |dev, fast, poison| -> Result<Vec<u32>> {
        let k = sample(dev, 1, 80, 64, 99)?.try_astype(Dtype::F16)?;
        let v = sample(dev, 1, 80, 64, 83)?.try_astype(Dtype::F16)?;
        let k = if poison {
            let bad = Array::from_bits16(&[0x7e01; 64], &[1, 1, 1, 64], Dtype::F16, dev)?;
            Array::try_write_slice(&k, &bad, 2, 79)?
        } else { k };
        let c = cache(Some(KvQuant::TqK4V2));
        let (KvPlane::Sealed(k), KvPlane::Sealed(v)) = c.append_kv_layer(0, &k, &v)? else {
            panic!("missing sealed planes");
        };
        let q = sample(dev, 1, 17, 64, 2)?.try_astype(Dtype::F32)?;
        attend(&q, &k, &v, 0, 63, 0.125, fast, None)?.to_bits()
    };
    let finite = run(Device::Cpu, false, false)?;
    let poison = run(Device::Cpu, false, true)?;
    let before = 16 * 64;
    let floats = |bits: &[u32]| bits.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
    assert_eq!(poison[..before], finite[..before]);
    assert!(poison[before..].iter().all(|&x| x == 0x7fc00000));
    assert_eq!(run(Device::Gpu, false, false)?, finite);
    assert_eq!(run(Device::Gpu, false, true)?, poison);
    let fast = run(Device::Gpu, true, true)?;
    assert!(fast[before..].iter().all(|&x| x == 0x7fc00000));
    reference::check::assert_max_diff_le(&floats(&fast[..before]), &floats(&finite[..before]), 1e-4, "F16 sealed prefill");
    let fast = run(Device::Gpu, true, false)?;
    reference::check::assert_max_diff_le(&floats(&fast), &floats(&finite), 1e-4, "F16 sealed prefill with packed row");
    Ok(())
}

#[test]
fn sealed_spec_verify_t2_and_rejected_suffix_replay_are_bit_exact() -> Result<()> {
    let run = |dev, n, reject| -> Result<_> {
        let mut c = cache(Some(KvQuant::TqK3V2));
        let prefix = sample(dev, 1, 79, 64, 79)?;
        append(&mut c, &prefix, &prefix)?;
        let xs = sample(dev, 1, n, 64, 37)?;
        let kept = n.div_ceil(2);
        let poison = if reject {
            let ignored = Array::from_bits16(&vec![0x7fc1; (n - kept) * 64], &[1, 1, n - kept, 64], Dtype::BF16, dev)?;
            Array::try_write_slice(&xs, &ignored, 2, kept)?
        } else { xs };
        let rows = if reject { n } else { kept };
        let xs = poison.try_slice(2, 0, rows)?;
        let step = |c: &mut KvCache, k: &Array| -> Result<_> {
            let q = sample(dev, 1, k.shape()[2], 64, 45)?;
            let (y, pair) = c.attend_mode(0, &q, k, k, 0.125, crate::AttnImpl::Exact, false)?;
            c.commit(vec![Some(pair)], vec![None], k.shape()[2]);
            y.to_bits()
        };
        let verify = c.with_sealed_verify(rows, |c| step(c, &xs))?;
        c.truncate_speculative(79 + kept)?;
        let retained = saved_kv(&c)?;
        let next = sample(dev, 1, 1, 64, 38)?;
        let next_bits = step(&mut c, &next)?;
        Ok((verify, retained, next_bits, saved_kv(&c)?))
    };
    for n in 1..=16 {
        let cpu = run(Device::Cpu, n, true)?;
        assert_eq!(run(Device::Gpu, n, true)?, cpu, "verify tq={n}");
        let replay = run(Device::Cpu, n, false)?;
        assert_eq!(&cpu.0[..replay.0.len()], replay.0);
        assert_eq!((cpu.1, cpu.2, cpu.3), (replay.1, replay.2, replay.3), "replay tq={n}");
    }
    Ok(())
}

#[test]
fn sealed_dispatch_locks_verification_prefill_and_split_geometry() {
    use super::ops::select_sealed_dispatch as dispatch;
    assert_eq!(dispatch(false, 512, 16, 2, 16, 1024), ("kv_tq4_sealed_attention", 2, 1, 256));
    assert_eq!(dispatch(true, 256, 16, 2, 16, 1024), ("t1_tq4_sealed_decode", 2, 2, 512));
    assert_eq!(dispatch(true, 512, 16, 2, 17, 1024), ("t1_tq4_sealed_prefill", 8, 1, 256));
    assert_eq!(dispatch(true, 64, 1, 1, 16, 0), ("t1_tq4_sealed_decode", 4, 1, 64));
    assert_eq!(dispatch(true, 128, 4, 1, 5, 16384), ("t1_tq4_sealed_decode", 4, 52, 320));
}
