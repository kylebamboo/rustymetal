//! Speculative verify dispatch and numerical parity, mask overflow ordering, and flat sink VJP guards.

use crate::swa_ring_fixture::write_gemma4_ring_fixture_window;
use crate::tmp_path::TmpPath;
use reference::check::{assert_max_diff_le, max_finite_f32};
use reference::rng::Rng;
use rustymetal::gguf::Gguf;
use rustymetal::inkling2::rel_sink_attention_vjp;
use rustymetal::kvcache::{KvCache, KvCacheConfig, KvQuant, swa_ring_rows};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, AttnImpl, AttnMask, Device, Dtype, Error, ExecMode, graph_stats};
use std::collections::HashMap;

fn prefill(model: &LlamaModel, cfg: KvCacheConfig, tokens: &[u32]) -> KvCache {
    let mut cache = model.new_cache_with(cfg).unwrap();
    for chunk in tokens.chunks(32) {
        model
            .forward(chunk, &mut cache, true)
            .unwrap()
            .eval()
            .unwrap();
    }
    cache
}

fn assert_logit_rows(
    actual: &Array,
    expected: &Array,
    rows: usize,
    relative_tol: f32,
    context: &str,
) {
    assert_eq!(actual.shape(), &[rows, 32], "{context}");
    assert_eq!(actual.shape(), expected.shape(), "{context}");
    let actual = actual.to_vec().unwrap();
    let expected = expected.to_vec().unwrap();
    for (row, (got, want)) in actual
        .as_chunks::<32>()
        .0
        .iter()
        .zip(expected.as_chunks::<32>().0)
        .enumerate()
    {
        let peak = max_finite_f32(want.iter().map(|v| v.abs()));
        assert!(
            peak > 0.01,
            "{context}, row {row}: degenerate oracle peak {peak}"
        );
        assert_max_diff_le(
            got,
            want,
            relative_tol * peak,
            &format!("{context}, row {row}"),
        );
    }
}

#[test]
fn wrapped_swa_verify_matches_exact_at_every_width_through_the_t1_dispatch_seam() {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("swa-t1-speculative", "model.gguf");
    let window = 4;
    write_gemma4_ring_fixture_window(&path, false, window);
    let mut fast = Gguf::open(&path, Device::Gpu)
        .unwrap()
        .load_model()
        .unwrap();
    fast.exec_mode = ExecMode::Fast;
    fast.attn_impl = AttnImpl::Flash;
    let mut exact = Gguf::open(&path, Device::Cpu)
        .unwrap()
        .load_model()
        .unwrap();
    exact.exec_mode = ExecMode::Exact;
    let cfg = KvCacheConfig {
        prefill_chunk: Some(32),
        ..Default::default()
    };
    let ring = swa_ring_rows(window as usize, cfg.prefill_chunk);
    let base = 2 * ring - 2;
    let prefix: Vec<u32> = (0..base).map(|i| ((17 * i + i / 67) % 29) as u32).collect();
    let draft: Vec<u32> = (0..17).map(|i| (i * 7 + 2) % 31).collect();
    let mut wrapped = prefill(&fast, cfg, &prefix);
    let flat_cfg = KvCacheConfig {
        prefill_chunk: Some(4096),
        ..cfg
    };
    let mut flat = prefill(&exact, flat_cfg, &prefix);
    let mut flat_fast = prefill(&fast, flat_cfg, &prefix);
    assert_eq!(wrapped.stores(0).unwrap().0.shape()[2], ring);
    assert!(flat.stores(0).unwrap().0.shape()[2] >= base);

    for width in 1..=draft.len() {
        let a = wrapped.forward_speculative(&fast, &draft[..width]).unwrap();
        let stats = graph_stats(&[&a]);
        let hits = stats
            .iter()
            .find(|(name, _)| name == "FastFlashAttention")
            .map_or(0, |(_, n)| *n);
        assert_eq!(hits, 4, "width={width}, stats={stats:?}");
        let b = flat.forward_speculative(&exact, &draft[..width]).unwrap();

        let linear = flat_fast
            .forward_speculative(&fast, &draft[..width])
            .unwrap();
        assert_logit_rows(
            &a,
            &linear,
            width,
            1e-4,
            &format!("wrapped vs flat Fast, width={width}"),
        );
        // At width 17 the Fast prefill kernel stages F32 inputs and probabilities as half.
        // Both Fast layouts show this rounding against Exact, so check layout parity separately.
        let exact_tol = if width <= 16 { 0.03 } else { 0.05 };
        assert_logit_rows(
            &a,
            &b,
            width,
            exact_tol,
            &format!("wrapped SWA vs CPU Exact, width={width}"),
        );
        flat_fast.truncate_speculative(base).unwrap();
        assert_eq!(wrapped.len(), base + width);
        assert_eq!(wrapped.stores(0).unwrap().0.shape()[2], ring);
        assert!(wrapped.stores(1).unwrap().0.shape()[2] >= base + width);

        // For wider proposals, keep five rows and verify a replacement after the ring wraps.
        let accepted = if width >= 8 { 5 } else { 0 };
        wrapped.truncate_speculative(base + accepted).unwrap();
        flat.truncate_speculative(base + accepted).unwrap();
        assert_eq!(
            (wrapped.len(), flat.len()),
            (base + accepted, base + accepted)
        );
        if accepted > 0 {
            let a = wrapped.forward_speculative(&fast, &[19]).unwrap();
            let b = flat.forward_speculative(&exact, &[19]).unwrap();
            assert_logit_rows(&a, &b, 1, 0.03, &format!("replacement after width={width}"));
            wrapped.truncate_speculative(base).unwrap();
            flat.truncate_speculative(base).unwrap();
        }
    }
    assert!(matches!(
        fast.new_cache_with(KvCacheConfig { quant: Some(KvQuant::Tq4), ..cfg }),
        Err(Error::Unsupported(msg)) if msg == "Gemma 4 heterogeneous SWA / global-512 attention does not support --kv-window or --kv-quant cache overrides"
    ));
}

fn packed_gqa_model(dev: Device) -> LlamaModel {
    let cfg = Config::from_json(
        &rustymetal::json::parse(
            r#"{
                "architectures":["Qwen3ForCausalLM"], "model_type":"qwen3",
                "hidden_size":128, "num_hidden_layers":2, "intermediate_size":64,
                "num_attention_heads":2, "num_key_value_heads":1, "head_dim":64,
                "vocab_size":32, "rms_norm_eps":0.000001, "tie_word_embeddings":false,
                "rope_theta":10000.0
            }"#,
        )
        .unwrap(),
    )
    .unwrap();
    let mut rng = Rng::new(109);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let values: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|_| center + rng.uniform(-scale, scale))
            .collect();
        let a = Array::from_slice(&values, shape, dev)
            .unwrap()
            .astype(Dtype::BF16);
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[32, 128], 0.3, 0.0);
    put("model.norm.weight".into(), &[128], 0.1, 1.0);
    put("lm_head.weight".into(), &[32, 128], 0.2, 0.0);
    for i in 0..2 {
        for (name, shape, scale, center) in [
            ("input_layernorm", &[128][..], 0.1, 1.0),
            ("post_attention_layernorm", &[128][..], 0.1, 1.0),
            ("self_attn.q_proj", &[128, 128][..], 0.13, 0.0),
            ("self_attn.k_proj", &[64, 128][..], 0.13, 0.0),
            ("self_attn.v_proj", &[64, 128][..], 0.13, 0.0),
            ("self_attn.o_proj", &[128, 128][..], 0.13, 0.0),
            ("self_attn.q_norm", &[64][..], 0.1, 1.0),
            ("self_attn.k_norm", &[64][..], 0.1, 1.0),
            ("mlp.gate_proj", &[64, 128][..], 0.13, 0.0),
            ("mlp.up_proj", &[64, 128][..], 0.13, 0.0),
            ("mlp.down_proj", &[128, 64][..], 0.13, 0.0),
        ] {
            put(
                format!("model.layers.{i}.{name}.weight"),
                shape,
                scale,
                center,
            );
        }
    }
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

#[test]
fn packed_verify_matches_cpu_exact_from_one_row_through_decoded_t1_prefill() {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let mut fast = packed_gqa_model(Device::Gpu);
    fast.exec_mode = ExecMode::Fast;
    fast.attn_impl = AttnImpl::Flash;
    let mut exact = packed_gqa_model(Device::Cpu);
    exact.exec_mode = ExecMode::Exact;
    let prompt: Vec<u32> = (0..96).map(|i| (i * 11 + i / 8) % 32).collect();
    let draft: Vec<u32> = (0..17).map(|i| (i * 7 + 23) % 32).collect();
    for quant in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let cfg = KvCacheConfig {
            quant: Some(quant),
            tq4_protect_boundaries: false,
            prefill_chunk: Some(32),
            ..Default::default()
        };
        let mut gpu = prefill(&fast, cfg, &prompt);
        let mut cpu = prefill(&exact, cfg, &prompt);
        for width in 1..=draft.len() {
            let a = gpu.forward_speculative(&fast, &draft[..width]).unwrap();
            let stats = graph_stats(&[&a]);
            let expected_op = if width <= 16 {
                "FastTq4FlashDecode"
            } else {
                "FastFlashAttention"
            };
            assert!(
                stats.iter().any(|(name, n)| name == expected_op && *n == 2),
                "{quant:?}, width={width}: {stats:?}"
            );
            let b = cpu.forward_speculative(&exact, &draft[..width]).unwrap();
            assert_logit_rows(&a, &b, width, 0.03, &format!("{quant:?}, width={width}"));
            assert_eq!(gpu.len(), prompt.len() + width);
            gpu.truncate_speculative(prompt.len()).unwrap();
            cpu.truncate_speculative(prompt.len()).unwrap();
        }
        assert!(matches!(
            fast.new_cache_with(KvCacheConfig { window: Some(4), ..cfg }),
            Err(Error::Unsupported(msg)) if msg == "kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1"
        ));
    }
}

#[test]
fn causal_endpoint_overflow_precedes_t1_limit_in_dense_and_q8_flash() {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (tq, d) = (4, 64);
    let q = Array::from_slice(&vec![0.0; tq * d], &[1, 1, tq, d], Device::Gpu).unwrap();
    let k = Array::from_slice(&vec![0.0; 4 * d], &[1, 1, 4, d], Device::Gpu).unwrap();
    let values: Vec<_> = (0..4).flat_map(|row| vec![row as f32 - 1.0; d]).collect();
    let v = Array::from_slice(&values, &[1, 1, 4, d], Device::Gpu).unwrap();
    let k8 = k.try_kv_quantize(KvQuant::Q8).unwrap();
    let v8 = v.try_kv_quantize(KvQuant::Q8).unwrap();
    let limit = u32::MAX - 1024;

    for (flash, key, val, name) in [
        (
            Array::try_fast_flash_attention as fn(_, _, _, _, _) -> _,
            &k,
            &v,
            "fast flash attention",
        ),
        (
            Array::try_fast_flash_attention_q8,
            &k8,
            &v8,
            "fast Q8 flash decode",
        ),
    ] {
        let at = |end| AttnMask::Causal {
            offset: end - tq as u32,
            window: 0,
        };
        let y = flash(&q, key, val, 1.0, at(limit)).unwrap();
        assert_max_diff_le(&y.to_vec().unwrap(), &vec![0.5; tq * d], 1e-5, name);
        for end in [limit + 1, u32::MAX] {
            assert!(matches!(
                flash(&q, key, val, 1.0, at(end)),
                Err(Error::Unsupported(msg)) if msg == format!("attention logical endpoint {end} exceeds T1 limit {limit}")
            ));
        }
        let offset = u32::MAX - tq as u32 + 1;
        assert!(matches!(
            flash(&q, key, val, 1.0, AttnMask::Causal { offset, window: 0 }),
            Err(Error::InvalidArgument(msg)) if msg == format!("{name} mask offset {offset} + Tq {tq} exceeds 2^32-1")
        ));
    }
    let offset = u32::MAX - tq as u32;
    let y = Array::try_flash_attention(&q, &k, &v, 1.0, AttnMask::Causal { offset, window: 0 })
        .unwrap();
    assert_max_diff_le(
        &y.to_vec().unwrap(),
        &vec![0.5; tq * d],
        1e-6,
        "T2 causal mask endpoint",
    );
}

#[test]
fn flat_relative_sink_vjp_checks_capacity_before_short_circuiting() {
    let array = |shape: &[usize], value| {
        Array::from_slice(&vec![value; shape.iter().product()], shape, Device::Cpu).unwrap()
    };
    for (batch, tq) in [(1, 1), (1, 0), (0, 1)] {
        let q = array(&[batch, 1, tq, 1], 0.0);
        let g = array(&[batch, 1, tq, 1], 1.0);
        let kv = array(&[batch, 1, 3, 1], 0.0);
        let rel = array(&[batch, 1, tq, 3], 0.0);
        for need in [[false; 4], [false, false, true, false], [true; 4]] {
            assert!(matches!(
                rel_sink_attention_vjp(&q, &kv, &kv, &rel, &g, 4, 3, 2, 2, need),
                Err(Error::InvalidArgument(msg)) if msg.starts_with("rel_sink_attention VJP shape mismatch:") && msg.ends_with("tk=4, extent=2")
            ));
        }
        let empty = rel_sink_attention_vjp(&q, &kv, &kv, &rel, &g, 3, 2, 2, 2, [false; 4]).unwrap();
        assert_eq!(empty.len(), 4);
        assert!(empty.iter().all(Option::is_none));
        let only_v = [false, false, true, false];
        let result = rel_sink_attention_vjp(&q, &kv, &kv, &rel, &g, 3, 2, 2, 2, only_v).unwrap();
        assert_eq!(
            result.iter().map(Option::is_some).collect::<Vec<_>>(),
            only_v
        );
        let values = result[2].as_ref().unwrap();
        assert_eq!(values.shape(), kv.shape());
        let expected = if tq == 0 || batch == 0 {
            vec![0.0; batch * 3]
        } else {
            // Two visible keys and the zero-logit sink each get probability 1/3.
            vec![0.0, 1.0 / 3.0, 1.0 / 3.0]
        };
        assert_max_diff_le(&values.to_vec().unwrap(), &expected, 1e-6, "flat VJP dV");
    }
}
