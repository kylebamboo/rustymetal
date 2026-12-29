use super::paged_nemotron_h_fixture::{
    write_paged_nemotron_attn_before_moe_fixture, write_paged_nemotron_fixture,
};
use super::{ALLOC_GATE, TmpPath};
use rustymetal::gguf::{Gguf, GgufLoadOptions};
use rustymetal::kvcache::{KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::serve::paged::paged_raw_bytes;
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};

fn bits_eq(actual: &Array, expected: &Array, label: &str) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape(), "{label}");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}");
    let actual = actual.to_bits()?;
    let expected = expected.to_bits()?;
    if let Some(index) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
        panic!("{label}: first difference at element {index}: {} != {}", actual[index], expected[index]);
    }
    Ok(())
}

fn check_state(
    pool: &PagedKvPool, seq: &PagedSeq, cache: &KvCache, output: &mut Vec<u32>, label: &str,
) -> Result<()> {
    for (pool_layer, model_layer) in [2, 4].into_iter().enumerate() {
        let (pk, pv) = pool.gather_layer(pool_layer, seq)?;
        let (ck, cv) = cache.stores(model_layer).unwrap();
        bits_eq(&pk, &ck.try_slice(2, 0, seq.len())?, &format!("{label}: K layer {model_layer}"))?;
        bits_eq(&pv, &cv.try_slice(2, 0, seq.len())?, &format!("{label}: V layer {model_layer}"))?;
        output.extend(pk.to_bits()?);
        output.extend(pv.to_bits()?);
    }
    for index in 0..5 {
        match (seq.linear_state(index), cache.linear_state(index)) {
            (Some(p), Some(c)) if [0, 3].contains(&index) => {
                assert_eq!(p.conv.shape(), &[1, 3, 96]);
                assert_eq!(p.s.shape(), &[1, 4, 8, 16]);
                assert_eq!(p.conv.dtype(), Dtype::F32);
                assert_eq!(p.s.dtype(), Dtype::F32);
                assert!(p.conv.is_evaluated() && p.s.is_evaluated());
                bits_eq(&p.conv, &c.conv, &format!("{label}: conv layer {index}"))?;
                bits_eq(&p.s, &c.s, &format!("{label}: scan layer {index}"))?;
                output.extend(p.conv.to_bits()?);
                output.extend(p.s.to_bits()?);
            }
            (None, None) if ![0, 3].contains(&index) => {}
            _ => panic!("{label}: recurrent state presence differs at block {index}"),
        }
    }
    Ok(())
}

#[test]
fn nemotron_h_paged_exact_bit_parity() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|err| err.into_inner());
    for moe in [false, true] {
        for (weights, store) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::F32, Dtype::F16),
            (Dtype::F32, Dtype::BF16),
            (Dtype::F16, Dtype::F16),
            (Dtype::BF16, Dtype::BF16),
        ] {
            let path = TmpPath::new("rmx-paged-nemotron", "model.gguf");
            write_paged_nemotron_fixture(&path, moe, weights)?;
            let cfg = KvCacheConfig { store_dtype: Some(store), ..Default::default() };
            for attn in [AttnImpl::Exact, AttnImpl::Flash] {
                let mut gpu_bits = Vec::new();
                for device in [Device::Gpu, Device::Cpu] {
                    let mut model = Gguf::open(&path, device)?.load_model()?;
                    model.exec_mode = ExecMode::Exact;
                    model.attn_impl = attn;
                    let label = format!("moe={moe} {weights:?}/{store:?} {attn:?} {device:?}");
                    let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
                    assert_eq!(geom.paged_layers, 2, "{label}");
                    assert_eq!(geom.layer_to_pool, [None, None, Some(0), None, Some(1)], "{label}");
                    assert_eq!(geom.recurrent_layers, [0, 3], "{label}");
                    assert!(model.arch_caps().kv.supports_paged_kv);
                    let one_state = PagedPoolGeometry::recurrent_slot_bytes(&model);
                    assert!(one_state > 0);
                    assert!(paged_raw_bytes(&model, &cfg, 2, Some(4)) >= one_state * 8);

                    let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
                    let (mut p0, mut c0) = (pool.new_seq(), model.new_cache_with(cfg)?);
                    let prefix = [1, 4, 8, 13, 18, 21, 27];
                    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut p0], &[&prefix], &[true])?;
                    bits_eq(&p[0], &model.forward(&prefix, &mut c0, false)?, &format!("{label}: cold prefill"))?;
                    let mut output = p[0].to_bits()?;
                    check_state(&pool, &p0, &c0, &mut output, &label)?;

                    assert!(matches!(p0.fork_prefix(6), Err(Error::Unsupported(msg))
                        if msg == "paged_kv: cannot fork recurrent PagedSeq to intermediate prefix"));
                    assert!(matches!(p0.truncate(6), Err(Error::Unsupported(msg))
                        if msg == "paged_kv: cannot truncate recurrent PagedSeq to intermediate prefix"));
                    let mut p1 = p0.fork()?;
                    let mut c1 = model.new_cache_with(cfg)?;
                    model.forward(&prefix, &mut c1, true)?.eval()?;

                    let ragged = [&[32][..], &[33, 37, 40, 43, 47][..]];
                    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut p0, &mut p1], &ragged, &[false, true])?;
                    bits_eq(&p[0], &model.forward(ragged[0], &mut c0, true)?, &format!("{label}: slot 0"))?;
                    bits_eq(&p[1], &model.forward(ragged[1], &mut c1, false)?, &format!("{label}: slot 1"))?;
                    check_state(&pool, &p0, &c0, &mut output, &label)?;
                    check_state(&pool, &p1, &c1, &mut output, &label)?;
                    output.extend(p[0].to_bits()?);
                    output.extend(p[1].to_bits()?);

                    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut p1, &mut p0], &[&[52], &[55]], &[false, false])?;
                    bits_eq(&p[0], &model.forward(&[52], &mut c1, true)?, &format!("{label}: reordered slot 1"))?;
                    bits_eq(&p[1], &model.forward(&[55], &mut c0, true)?, &format!("{label}: reordered slot 0"))?;
                    check_state(&pool, &p1, &c1, &mut output, &label)?;
                    check_state(&pool, &p0, &c0, &mut output, &label)?;
                    output.extend(p[0].to_bits()?);
                    output.extend(p[1].to_bits()?);
                    p0.truncate(0)?;
                    let mut fresh = model.new_cache_with(cfg)?;
                    let divergent = [1, 4, 8, 61, 68];
                    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut p0], &[&divergent], &[true])?;
                    bits_eq(&p[0], &model.forward(&divergent, &mut fresh, false)?, &format!("{label}: cold replay"))?;
                    output.extend(p[0].to_bits()?);
                    check_state(&pool, &p0, &fresh, &mut output, &label)?;

                    p1.truncate(0)?;
                    let mut poisoned = model.new_cache_with(cfg)?;
                    let p = model.forward_batch_tokens_paged(
                        &mut pool, &mut [&mut p0, &mut p1], &[&[71], &[126, 72]], &[false, true],
                    )?;
                    bits_eq(&p[0], &model.forward(&[71], &mut fresh, true)?, &format!("{label}: finite sibling"))?;
                    bits_eq(&p[1], &model.forward(&[126, 72], &mut poisoned, false)?, &format!("{label}: nonfinite sibling"))?;
                    assert!(p[0].to_vec()?.iter().all(|x| x.is_finite()));
                    assert!(p[1].to_vec()?.iter().any(|x| !x.is_finite()));
                    output.extend(p[0].to_bits()?);
                    output.extend(p[1].to_bits()?);
                    check_state(&pool, &p0, &fresh, &mut output, &label)?;
                    check_state(&pool, &p1, &poisoned, &mut output, &label)?;
                    if device == Device::Gpu {
                        gpu_bits = output;
                    } else {
                        assert_eq!(gpu_bits, output, "{label}: GPU/CPU logits, K/V and recurrent states");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn nemotron_h_paged_modes_fail_before_pool_allocation() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|err| err.into_inner());
    const DENSE_ONLY: &str = "--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV";
    const RECURRENT: &str = "paged_kv: model has recurrent state; paged KV is not supported";
    let path = TmpPath::new("rmx-paged-nemotron-refuse", "model.gguf");
    write_paged_nemotron_fixture(&path, false, Dtype::F32)?;
    let mut model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let refusal = |cfg: KvCacheConfig, model: &rustymetal::nn::LlamaModel| {
        assert!(matches!(PagedKvPool::check_eligible(model, &cfg), Err(Error::Unsupported(msg)) if msg == DENSE_ONLY));
        assert!(matches!(PagedKvPool::for_model(model, 1, 4, &cfg), Err(Error::Unsupported(msg)) if msg == DENSE_ONLY));
    };
    for mode in [ExecMode::Fast, ExecMode::Exact] {
        model.exec_mode = mode;
        assert!(PagedKvPool::check_eligible(&model, &KvCacheConfig::default()).is_ok(), "{mode:?} dense admitted");
        for q in [
            KvQuant::Auto, KvQuant::Q8, KvQuant::Tq4, KvQuant::TqK8V4,
            KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2,
        ] {
            refusal(KvCacheConfig { quant: Some(q), ..Default::default() }, &model);
        }
        refusal(
            KvCacheConfig { dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(4)), ..Default::default() },
            &model,
        );
    }
    // Pure-Mamba (zero attention layers) stays refused with ERR_RECURRENT_UNSUPPORTED in both Fast and Exact.
    let pure_path = TmpPath::new("rmx-paged-nemotron-pure-mamba", "model.gguf");
    super::paged_hybrid_fixtures::write_tiny_nemotron_h_mamba_gguf(&pure_path)?;
    let mut pure = Gguf::open(&pure_path, Device::Gpu)?.load_model()?;
    for mode in [ExecMode::Fast, ExecMode::Exact] {
        pure.exec_mode = mode;
        for cfg in [KvCacheConfig::default(), KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() }] {
            assert!(matches!(PagedKvPool::for_model(&pure, 1, 4, &cfg), Err(Error::Unsupported(msg)) if msg == RECURRENT));
        }
    }
    Ok(())
}

/// Offloaded `nemotron_h_moe` (`--offload moe`) with Attention layers preceding offloaded MoE layers
/// eagerly evaluates earlier paged KV writes mid-loop inside `MoeOffloadStore::eval_layer`.
/// Commit must succeed with 0-ULP parity against GPU contiguous and CPU resident execution.
#[test]
fn nemotron_h_paged_offloaded_moe_after_attention_parity() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|err| err.into_inner());
    let path = TmpPath::new("rmx-paged-nemotron-offload", "model.gguf");
    write_paged_nemotron_attn_before_moe_fixture(&path, Dtype::BF16)?;
    let cfg = KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() };
    let offload = OffloadOptions { mode: OffloadMode::Moe, ..Default::default() };
    let mut model = Gguf::open_with_offload(&path, Device::Gpu, &offload)?
        .load_model_with_offload(GgufLoadOptions::default(), &offload)?;
    model.exec_mode = ExecMode::Exact;
    model.attn_impl = AttnImpl::Exact;
    let mut cpu_model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    cpu_model.exec_mode = ExecMode::Exact;
    cpu_model.attn_impl = AttnImpl::Exact;

    let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
    let (mut p0, mut c0, mut cpu0) =
        (pool.new_seq(), model.new_cache_with(cfg)?, cpu_model.new_cache_with(cfg)?);
    let prefix = [1, 4, 8, 13, 18, 21];
    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut p0], &[&prefix], &[true])?;
    bits_eq(&p[0], &model.forward(&prefix, &mut c0, false)?, "GPU offloaded prefill vs contiguous")?;
    bits_eq(&p[0], &cpu_model.forward(&prefix, &mut cpu0, false)?, "GPU offloaded prefill vs CPU")?;

    // Fork partial tail block (len=6, block_size=4) to exercise CoW + mid-loop eval together.
    let mut p1 = p0.fork()?;
    let (mut c1, mut cpu1) = (model.new_cache_with(cfg)?, cpu_model.new_cache_with(cfg)?);
    model.forward(&prefix, &mut c1, true)?.eval()?;
    cpu_model.forward(&prefix, &mut cpu1, true)?.eval()?;
    let ragged = [&[27][..], &[31, 35, 39][..]];
    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut p0, &mut p1], &ragged, &[false, true])?;
    bits_eq(&p[0], &model.forward(ragged[0], &mut c0, true)?, "GPU offloaded slot 0 vs contiguous")?;
    bits_eq(&p[0], &cpu_model.forward(ragged[0], &mut cpu0, true)?, "GPU offloaded slot 0 vs CPU")?;
    bits_eq(&p[1], &model.forward(ragged[1], &mut c1, false)?, "GPU offloaded slot 1 vs contiguous")?;
    bits_eq(&p[1], &cpu_model.forward(ragged[1], &mut cpu1, false)?, "GPU offloaded slot 1 vs CPU")?;
    for (pool_layer, model_layer) in [1, 4].into_iter().enumerate() {
        let (pk, pv) = pool.gather_layer(pool_layer, &p1)?;
        let (ck, cv) = c1.stores(model_layer).unwrap();
        bits_eq(&pk, &ck.try_slice(2, 0, p1.len())?, &format!("K layer {model_layer}"))?;
        bits_eq(&pv, &cv.try_slice(2, 0, p1.len())?, &format!("V layer {model_layer}"))?;
    }
    Ok(())
}
