#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Process-isolated zero-leak and page-bucketed memory accounting proof for Slice 2A
//! `PagedBatchWriteTx` + `LlamaModel::forward_batch_tokens_paged`.

use reference::rng::Rng;
use rustymetal::alloc::{clear_cache, in_place_writes, live_bytes, owned_bytes, peak_bytes, reset_peak};
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::kvcache::{KV_BLOCK_SIZE, KvCacheConfig, KvPlane, KvQuant, PagedKvPool};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::paged::{PagedEngineState, paged_raw_bytes_for_ctx, paged_resident_weight_bytes};
use rustymetal::serve::spill_arena::KvSpillConfig;
use rustymetal::{Array, AttnImpl, Device, Dtype, ExecMode, Result};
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

fn write_llama4_c0_dense_gguf(
    path: &std::path::Path,
    layers: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    ff: usize,
    v: usize,
) -> Result<()> {
    use crate::gguf_writer::{Md, T, build, strs};

    let d = h * hd;
    let tok_names: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
    let tok_refs: Vec<&str> = tok_names.iter().map(String::as_str).collect();
    let md = vec![
        ("general.architecture", Md::Str("llama4".into())),
        ("llama4.block_count", Md::U32(layers as u32)),
        ("llama4.context_length", Md::U32(4096)),
        ("llama4.embedding_length", Md::U32(d as u32)),
        ("llama4.feed_forward_length", Md::U32(ff as u32)),
        ("llama4.attention.head_count", Md::U32(h as u32)),
        ("llama4.attention.head_count_kv", Md::U32(hkv as u32)),
        ("llama4.attention.key_length", Md::U32(hd as u32)),
        ("llama4.attention.value_length", Md::U32(hd as u32)),
        ("llama4.attention.layer_norm_rms_epsilon", Md::F32(1e-5)),
        ("llama4.attention.sliding_window", Md::U32(0)),
        ("llama4.attention.temperature_floor_scale", Md::U32(6)),
        ("llama4.attention.temperature_scale", Md::F32(0.1)),
        ("llama4.rope.dimension_count", Md::U32(hd as u32)),
        ("llama4.rope.freq_base", Md::F32(500_000.0)),
        ("llama4.expert_count", Md::U32(4)),
        ("llama4.expert_used_count", Md::U32(1)),
        ("llama4.expert_feed_forward_length", Md::U32(ff as u32)),
        ("llama4.vocab_size", Md::U32(v as u32)),
        ("tokenizer.ggml.model", Md::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Md::Str("llama4".into())),
        ("tokenizer.ggml.tokens", strs(&tok_refs)),
        ("tokenizer.ggml.token_type", Md::Arr(5, vec![Md::I32(1); v])),
        ("tokenizer.ggml.merges", strs(&[])),
    ];

    let mut tensors = Vec::new();
    let mut push = |name: String, dims: Vec<u64>, scale: f32, base: f32| {
        let n: usize = dims.iter().map(|&x| x as usize).product();
        let data: Vec<u8> = (0..n)
            .map(|i| base + ((i % 17) as f32 - 8.0) * scale)
            .flat_map(f32::to_le_bytes)
            .collect();
        tensors.push(T { name, ty: GgmlType::F32, dims, data });
    };
    push("token_embd.weight".into(), vec![d as u64, v as u64], 0.004, 0.01);
    push("output_norm.weight".into(), vec![d as u64], 0.01, 1.0);
    push("output.weight".into(), vec![d as u64, v as u64], 0.004, 0.01);
    for i in 0..layers {
        push(format!("blk.{i}.attn_norm.weight"), vec![d as u64], 0.01, 1.0);
        push(format!("blk.{i}.attn_q.weight"), vec![d as u64, (h * hd) as u64], 0.003, 0.0);
        push(format!("blk.{i}.attn_k.weight"), vec![d as u64, (hkv * hd) as u64], 0.003, 0.0);
        push(format!("blk.{i}.attn_v.weight"), vec![d as u64, (hkv * hd) as u64], 0.003, 0.0);
        push(format!("blk.{i}.attn_output.weight"), vec![(h * hd) as u64, d as u64], 0.003, 0.0);
        push(format!("blk.{i}.ffn_norm.weight"), vec![d as u64], 0.01, 1.0);
        push(format!("blk.{i}.ffn_gate.weight"), vec![d as u64, ff as u64], 0.003, 0.0);
        push(format!("blk.{i}.ffn_up.weight"), vec![d as u64, ff as u64], 0.003, 0.0);
        push(format!("blk.{i}.ffn_down.weight"), vec![ff as u64, d as u64], 0.003, 0.0);
    }

    let bytes = build(&md, &tensors, 32);
    std::fs::write(path, bytes).map_err(|e| rustymetal::Error::Io(e.to_string()))?;
    Ok(())
}

/// Process-isolated `alloc::peak_bytes()` and exact-limit GPU `PagedEngineState::new` proof for
/// Llama 4 `C == 0` Exact GPU multi-block prefill (`256@256`, 8-layer vs 1-layer per-layer staging
/// and consumed-by-value residual release bound) and 2-slot short-append (`Tq = 3, 4` at
/// `offset = 256` within `paged_raw_bytes_for_ctx`).
#[test]
fn llama4_c0_exact_gpu_multiblock_prefill_peak_workspace() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_cache();
    assert_eq!(owned_bytes(), 0);
    {
        let tmp = crate::gguf_writer::TmpPath::dir("alloc-l4-c0-gpu", "case");
        let path1 = tmp.join("llama4_c0_gpu_1l.gguf");
        let path8 = tmp.join("llama4_c0_gpu_8l.gguf");
        let (h, hkv, hd, ff, v) = (8usize, 2, 64, 64, 32);
        let d = h * hd;
        write_llama4_c0_dense_gguf(&path1, 1, h, hkv, hd, ff, v)?;
        write_llama4_c0_dense_gguf(&path8, 8, h, hkv, hd, ff, v)?;

        let mut model1 = Gguf::open(&path1, Device::Gpu)?.load_model()?;
        model1.exec_mode = ExecMode::Exact;
        model1.attn_impl = AttnImpl::Exact;
        let mut model8 = Gguf::open(&path8, Device::Gpu)?.load_model()?;
        model8.exec_mode = ExecMode::Exact;
        model8.attn_impl = AttnImpl::Exact;

        let ctx = 512usize; // 2 blocks of KV_BLOCK_SIZE = 256
        let chunk = 256usize;
        let kv_cfg = KvCacheConfig { store_dtype: Some(Dtype::BF16), prefill_chunk: Some(chunk), ..Default::default() };
        let pool_bytes_1s = PagedKvPool::estimate_bucketed_bytes_for_model(&model8, 2, KV_BLOCK_SIZE, &kv_cfg) as u64;
        let raw_loaded_1s = paged_raw_bytes_for_ctx(&model8, &kv_cfg, ctx, 1, None) as u64;
        let raw_loaded_2s = paged_raw_bytes_for_ctx(&model8, &kv_cfg, ctx, 2, None) as u64;

        // Exact-limit GPU `PagedEngineState::new` acceptance/rejection under TELEMETRY_LOCK (immune
        // to parallel `--lib` allocations that race `paged_resident_weight_bytes`).
        let old_gather = 2 * bucket_page(hkv * ctx * hd * Dtype::BF16.size()) as u64;
        let resident = paged_resident_weight_bytes(&model8, model8.weight_bytes() as u64);
        let old_total = resident + pool_bytes_1s + old_gather;
        let corrected_total = resident + pool_bytes_1s + raw_loaded_1s;
        assert!(corrected_total > old_total + (2 << 20));
        let mid_budget = old_total + (corrected_total - old_total) / 2;
        let spill = KvSpillConfig::default();
        assert!(PagedEngineState::new(&model8, kv_cfg, 1, ctx, None, None, &spill, Some(mid_budget)).is_err());
        assert!(PagedEngineState::new(&model8, kv_cfg, 1, ctx, None, None, &spill, Some(corrected_total - 1)).is_err());
        let state = PagedEngineState::new(&model8, kv_cfg, 1, ctx, None, None, &spill, Some(corrected_total))?;
        drop(state);

        let part1: Vec<u32> = (0..chunk).map(|i| (i % v) as u32).collect();
        let part2: Vec<u32> = (chunk..ctx).map(|i| ((i * 3 + 1) % v) as u32).collect();

        let measure_append_peak = |m: &LlamaModel| -> Result<u64> {
            let mut best = u64::MAX;
            for _ in 0..2 {
                let mut pool = PagedKvPool::for_model(m, 2, KV_BLOCK_SIZE, &kv_cfg)?;
                let mut s = pool.new_seq();
                let _ = m.forward_batch_tokens_paged(&mut pool, &mut [&mut s], &[&part1], &[false])?;
                clear_cache();
                let base = live_bytes();
                reset_peak();
                let out = m.forward_batch_tokens_paged(&mut pool, &mut [&mut s], &[&part2], &[false])?;
                let peak = (peak_bytes() - base).max(0) as u64;
                drop(out);
                best = best.min(peak);
            }
            Ok(best)
        };
        let peak_1l = measure_append_peak(&model1)?;
        let peak_8l = measure_append_peak(&model8)?;
        let residual_bytes = bucket_page(chunk * d * Dtype::F32.size()) as u64;
        // 8 layers retaining all 7 earlier `[1, 256, 512]` F32 residuals would add `7 * 512 KiB = 3.5 MiB`
        // above 1 layer. Consuming `blocks` by value in `commit_with_block_roots` / `eval_with_donation`
        // drops each layer's residual once consumed by the next layer, keeping 8-layer peak within 2 residuals.
        assert!(
            peak_8l <= peak_1l + 2 * residual_bytes,
            "8-layer C=0 Exact peak ({peak_8l}) scaled with layer count beyond 1-layer ({peak_1l} + 2 * {residual_bytes}; retaining 7 earlier residuals would add >= {})",
            7 * residual_bytes
        );

        let s0_tail = [1u32, 5, 9];
        let s1_tail = [2u32, 6, 10, 14];
        let mut short_best = u64::MAX;
        for _ in 0..2 {
            let mut pool2 = PagedKvPool::for_model(&model8, 4, KV_BLOCK_SIZE, &kv_cfg)?;
            let (mut sa, mut sb) = (pool2.new_seq(), pool2.new_seq());
            let _ = model8.forward_batch_tokens_paged(
                &mut pool2, &mut [&mut sa, &mut sb], &[&part1, &part1], &[false, false],
            )?;
            clear_cache();
            let base = live_bytes();
            reset_peak();
            let outs = model8.forward_batch_tokens_paged(
                &mut pool2, &mut [&mut sa, &mut sb], &[&s0_tail, &s1_tail], &[false, false],
            )?;
            let peak = (peak_bytes() - base).max(0) as u64;
            drop(outs);
            short_best = short_best.min(peak);
        }
        assert!(
            short_best <= raw_loaded_2s,
            "8-layer 2-slot short-append peak ({short_best}) exceeded modeled workspace budget ({raw_loaded_2s})"
        );
    }
    clear_cache();
    assert_eq!(owned_bytes(), 0, "process-wide owned_bytes() must be 0 after Llama 4 C=0 Exact peak drop + clear_cache");
    Ok(())
}
