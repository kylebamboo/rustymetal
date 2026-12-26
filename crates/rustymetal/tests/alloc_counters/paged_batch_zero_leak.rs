#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Process-isolated zero-leak and page-bucketed memory accounting proof for Slice 2A
//! `PagedBatchWriteTx` + `LlamaModel::forward_batch_tokens_paged`.

use reference::rng::Rng;
use rustymetal::alloc::{clear_cache, in_place_writes, owned_bytes};
use rustymetal::kvcache::{KvCacheConfig, KvPlane, KvQuant, PagedKvPool};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, ExecMode, Result};
use std::collections::HashMap;

const PAGE_BYTES: usize = 16 * 1024;

fn bucket_page(bytes: usize) -> usize {
    bytes.max(1).div_ceil(PAGE_BYTES) * PAGE_BYTES
}

fn sum_plane_buckets(pool: &PagedKvPool) -> Result<usize> {
    let one = |a: &Array| bucket_page(a.size() * a.dtype().size());
    let plane = |p: &KvPlane| match p {
        KvPlane::Single(a) => one(a),
        KvPlane::Tq4 { qs, meta } => one(qs) + one(meta),
        KvPlane::Sealed(_) => unreachable!(),
    };
    let mut sum = 0usize;
    for l in 0..pool.layers() {
        sum += plane(pool.k_plane(l)?) + plane(pool.v_plane(l)?);
    }
    Ok(sum)
}

fn tiny_model(layers: usize, hd: usize, dev: Device) -> Result<LlamaModel> {
    let (d, h, hkv, f, vocab) = (64usize, 4usize, 2usize, 96usize, 80usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    let config = Config::from_json(&rustymetal::json::parse(&cfg)?)?;
    let mut r = Rng::new(0x5A2A);
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        wts.insert(name, Array::from_slice(&v, shape, dev)?.try_astype(Dtype::BF16)?);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), &[vocab, d], 1.0, 0.0)?;
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", h * hd, d),
            ("k_proj", hkv * hd, d),
            ("v_proj", hkv * hd, d),
            ("o_proj", d, h * hd),
        ] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0)?;
        }
        add(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.3, 1.0)?;
        add(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.3, 1.0)?;
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.up_proj.weight"), &[f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.down_proj.weight"), &[d, f], 1.0 / (f as f32).sqrt(), 0.0)?;
        add(format!("{p}.input_layernorm.weight"), &[d], 0.3, 1.0)?;
        add(format!("{p}.post_attention_layernorm.weight"), &[d], 0.3, 1.0)?;
    }
    add("model.norm.weight".into(), &[d], 0.3, 1.0)?;
    add("lm_head.weight".into(), &[vocab, d], 1.0 / (d as f32).sqrt(), 0.0)?;
    LlamaModel::from_weights(config, &Weights::from_arrays(wts), dev)
}

#[test]
fn paged_batch_zero_leak() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_cache();
    assert_eq!(owned_bytes(), 0);
    {
        for mode in [ExecMode::Exact, ExecMode::Fast] {
            let mut model = tiny_model(3, 64, Device::Gpu)?;
            model.exec_mode = mode;
            for cfg in [
                KvCacheConfig::default(),
                KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() },
                KvCacheConfig { quant: Some(KvQuant::TqK8V4), tq4_protect_boundaries: true, ..Default::default() },
                KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: false, ..Default::default() },
            ] {
                let before_pool = owned_bytes();
                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
                let pool_delta = (owned_bytes() - before_pool) as usize;
                let exact_planes = sum_plane_buckets(&pool)?;
                let reported = pool.bucketed_bytes();
                let estimated = PagedKvPool::estimate_bucketed_bytes_for_model(&model, 16, 4, &cfg);
                assert_eq!(reported, estimated, "mode={mode:?} cfg={cfg:?} bucketed_bytes != static estimate");
                assert!(
                    reported >= exact_planes,
                    "mode={mode:?} cfg={cfg:?} bucketed_bytes ({reported}) < sum_l bucket(planes) ({exact_planes})"
                );
                assert!(
                    reported >= pool_delta,
                    "mode={mode:?} cfg={cfg:?} bucketed_bytes ({reported}) < actual pool owned_bytes delta ({pool_delta})"
                );

                let ipw_before = in_place_writes();
                let mut s0 = pool.new_seq();
                // 18 tokens exercises Fast T1 prefill (Tq >= 16 / >= 17) as well as decode below.
                let prompt18: Vec<u32> = (1..=18).collect();
                let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&prompt18], &[false])?;
                let mut s1 = s0.fork_prefix(6)?;
                let mut s2 = pool.new_seq();
                let _ = model.forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut s0, &mut s1, &mut s2],
                    &[&[10], &[11, 12, 13], &[20, 21, 22, 23, 24]],
                    &[false, true, false],
                )?;
                s1.truncate(4)?;
                let _ = model.forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut s0, &mut s1, &mut s2],
                    &[&[30], &[31], &[32]],
                    &[false, false, false],
                )?;
                assert!(
                    in_place_writes() > ipw_before,
                    "mode={mode:?} cfg={cfg:?}: expected in-place pool donation (in_place_writes > 0)"
                );
                drop(s2);
                drop(s1);
                drop(s0);
                assert_eq!(pool.num_free(), 16);
            }
        }
    }
    clear_cache();
    assert_eq!(owned_bytes(), 0, "process-wide owned_bytes() must be 0 after paged batch drop + clear_cache");
    Ok(())
}
