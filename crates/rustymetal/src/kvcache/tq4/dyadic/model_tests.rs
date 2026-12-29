use super::*;
use crate::gemma4::{Gemma4Config, Gemma4Extra, Gemma4LayerExtra, resolve_gemma4_layer_topology};
use crate::kvcache::{KvCache, KvCacheConfig, KvPlane, KvQuant};
use crate::linear::LinearAttnConfig;
use crate::muse::{MuseConfig, MuseExtra, MuseLayerExtra};
use crate::nn::{ArchId, Config, HybridConfig, LayerKind, Linear, LlamaModel, Mixer, Projections, Weights};
use crate::{Array, Device, Dtype, ExecMode};
use reference::check::max_abs_diff;
use reference::rng::Rng;
use reference::rope::Scaling;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
fn config() -> KvCacheConfig {
    KvCacheConfig { quant: Some(KvQuant::TqK4V2), dyadic_sparse: Some(DyadicSparseConfig::new(8)), ..Default::default() }
}
fn model(arch: ArchId, dt: Dtype, dev: Device) -> Result<LlamaModel> {
    let (d, hd, h, kv, f, vocab, layers) = (32, 64, 4, 2, 64, 48, 3);
    let gated = matches!(arch, ArchId::MiniCpm5 | ArchId::Qwen35Hybrid);
    let actual_hybrid = arch == ArchId::Qwen35Hybrid;
    let lin = LinearAttnConfig { num_k_heads: 1, num_v_heads: 1, k_head_dim: 16, v_head_dim: 16, conv_kernel: 3 };
    let hybrid = gated.then(|| HybridConfig {
        layer_types: if actual_hybrid { vec![LayerKind::Linear, LayerKind::Full, LayerKind::Full] } else { vec![LayerKind::Full; layers] },
        linear: lin.clone(),
        rotary_dim: if actual_hybrid { hd / 4 } else { hd },
        attn_output_gate: true,
        attn_gate_folded: None,
        zero_centred_norms: false,
        sigmoid_gate: false,
    });
    let mut weights = HashMap::new();
    let mut rng = Rng::new(0x7042);
    let mut add = |name: String, shape: &[usize], spread: f32, mean: f32| -> Result<()> {
        let data: Vec<_> = (0..shape.iter().product()).map(|_| mean + rng.uniform(-spread, spread)).collect();
        weights.insert(name, Array::from_slice(&data, shape, dev)?.try_astype(dt)?);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), &[vocab, d], 0.4, 0.0)?;
    add("model.norm.weight".into(), &[d], 0.0, 0.25)?;
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[d], 0.1, 1.0)?;
        }
        for (n, out, inp) in [("gate_proj", f, d), ("up_proj", f, d), ("down_proj", d, f)] {
            add(format!("{p}.mlp.{n}.weight"), &[out, inp], 0.1, 0.0)?;
        }
        if actual_hybrid && i == 0 {
            let p = format!("{p}.linear_attn");
            let c = lin.conv_dim();
            for (name, out) in [("in_proj_qkv", c), ("in_proj_z", 16), ("in_proj_b", 1), ("in_proj_a", 1)] {
                add(format!("{p}.{name}.weight"), &[out, d], 0.15, 0.0)?;
            }
            add(format!("{p}.out_proj.weight"), &[d, 16], 0.15, 0.0)?;
            add(format!("{p}.conv1d.weight"), &[c, 3], 0.1, 0.0)?;
            add(format!("{p}.A"), &[1], 0.0, -1.0)?;
            add(format!("{p}.dt_bias"), &[1], 0.0, 0.0)?;
            add(format!("{p}.norm.weight"), &[16], 0.0, 1.0)?;
        } else {
            let q = h * hd * if gated { 2 } else { 1 };
            for (n, out, inp) in [("q_proj", q, d), ("k_proj", kv * hd, d), ("v_proj", kv * hd, d), ("o_proj", d, h * hd)] {
                add(format!("{p}.self_attn.{n}.weight"), &[out, inp], 0.1, 0.0)?;
            }
            for n in ["q_norm", "k_norm"] {
                add(format!("{p}.self_attn.{n}.weight"), &[hd], 0.0, 1.0)?;
            }
            add(format!("{p}.gate.weight"), &[h * hd, d], 0.1, 0.0)?;
        }
    }
    let weights = Weights::from_arrays(weights);
    let cfg = Config {
        hidden_size: d, num_layers: layers, num_heads: h, num_kv_heads: kv,
        head_dim: hd, intermediate_size: f, vocab_size: vocab,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_scaling: Scaling::None,
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: None,
        hybrid,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    let mut model = LlamaModel::from_weights(cfg, &weights, dev)?;
    if arch == ArchId::MiniCpm5 {
        model.config.hybrid = None;
    }
    if arch == ArchId::MuseGlimmer {
        let layers = model
            .layers
            .iter()
            .enumerate()
            .map(|(i, layer)| -> Result<_> {
                Ok(MuseLayerExtra {
                    attn_gate: Some(Linear::load(&weights, &format!("model.layers.{i}.gate"), None)?),
                    post_attn_norm: layer.input_norm.clone(),
                    post_ffn_norm: layer.input_norm.clone(),
                })
            })
            .collect::<Result<_>>()?;
        model.muse = Some(Box::new(MuseExtra {
            config: MuseConfig {
                sliding_window: 16,
                is_swa: vec![true, false, false],
                rope_freq_base_swa: 10000.0,
                post_norm_eps: 1e-8,
                logit_scale: None,
                final_logit_softcapping: 0.0,
            },
            layers,
        }));
    }
    if arch == ArchId::Gemma4 {
        let cfg = Gemma4Config {
            sliding_window: 16,
            is_swa: vec![true, false, false],
            head_dim_global: hd,
            head_dim_swa: hd,
            num_kv_heads_per_layer: vec![kv; layers],
            rope_freq_base_global: 1e6,
            rope_freq_base_swa: 10000.0,
            final_logit_softcapping: 0.0,
            num_experts: 0,
            num_experts_per_tok: 0,
            expert_intermediate_size: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            num_kv_shared_layers: 1,
            use_double_wide_mlp: false,
        };
        let topology = resolve_gemma4_layer_topology(&cfg, layers, f, &[])?;
        let mut extras = Vec::new();
        for (i, layer) in model.layers.iter_mut().enumerate() {
            let Mixer::Attention(a) = &mut layer.mixer else { panic!("expected attention") };
            if i > 0 {
                let mut projections = vec![Linear::load(&weights, &format!("model.layers.{i}.self_attn.q_proj"), None)?];
                if i == 1 {
                    projections.push(Linear::load(&weights, &format!("model.layers.{i}.self_attn.k_proj"), None)?);
                }
                a.qkv = Projections::new(projections)?;
            }
            extras.push(Gemma4LayerExtra {
                head_dim: hd,
                num_kv_heads: kv,
                has_v_proj: i == 0,
                mlp_intermediate: f,
                post_attn_norm: layer.input_norm.clone(),
                post_ffn_norm: layer.input_norm.clone(),
                layer_output_scale: None,
                moe: None,
                ple: None,
            });
        }
        let mut freqs = vec![1.0; hd / 2];
        freqs[hd / 8..].fill(f32::INFINITY);
        model.gemma4 = Some(Box::new(Gemma4Extra { config: cfg, topology, ple: None, rope_freqs_global: Some(freqs), layers: extras }));
    }
    model.exec_mode = ExecMode::Fast;
    assert_eq!(model.arch_id(), arch);
    Ok(model)
}
fn count(cache: &KvCache) -> (usize, usize) {
    cache.dyadic.as_ref().unwrap().counts()
}
fn warm(m: &LlamaModel, cfg: KvCacheConfig, prompt: &[u32]) -> Result<KvCache> {
    let mut c = m.new_cache_with(cfg)?;
    let y = m.forward(prompt, &mut c, true)?;
    let mut roots = c.arrays();
    roots.push(&y);
    crate::eval(&roots)?;
    Ok(c)
}
#[test]
fn dyadic_model_fixtures_run_the_dense_cpu_path() -> Result<()> {
    for arch in [ArchId::Standard, ArchId::Qwen35Hybrid, ArchId::MiniCpm5, ArchId::Gemma4, ArchId::MuseGlimmer] {
        let m = model(arch, Dtype::F32, Device::Cpu)?;
        let c = warm(&m, KvCacheConfig::default(), &[8, 2, 3])?;
        assert_eq!(c.len(), 3);
    }
    Ok(())
}
#[test]
fn dyadic_model_forward_architectures_yarn_mistral_and_seal_boundaries() -> Result<()> {
    let modes = [
        (ArchId::Standard, Dtype::F32, 1e-4, false),
        (ArchId::Standard, Dtype::F32, 1e-4, true),
        (ArchId::Standard, Dtype::BF16, 1e-2, true),
        (ArchId::Qwen35Hybrid, Dtype::F16, 1e-3, false),
        (ArchId::MiniCpm5, Dtype::BF16, 1e-2, false),
        (ArchId::Gemma4, Dtype::F32, 1e-4, false),
        (ArchId::MuseGlimmer, Dtype::BF16, 1e-2, false),
    ];
    let prompt: Vec<_> = (0..(SINK_ROWS + SEAL_ROWS - 1)).map(|i| (i % 37) as u32).collect();
    for (arch, dt, tol, yarn) in modes {
        let mut m = model(arch, dt, Device::Gpu)?;
        if yarn {
            m.config.rope_scaling = Scaling::Yarn {
                factor: 2.0,
                original_max_position_embeddings: 64.0,
                beta_fast: 32.0,
                beta_slow: 1.0,
                truncate: false,
                attention_factor: 1.1,
            };
        } else if arch == ArchId::Standard {
            m.config.attn_temp_scale = Some((0.2, 8));
        }
        let mut dense = warm(&m, KvCacheConfig { dyadic_sparse: None, ..config() }, &prompt)?;
        let mut sparse = warm(&m, config(), &prompt)?;
        let mut repeat = warm(&m, config(), &prompt)?;
        let base = m.forward(&[2], &mut dense, true)?;
        let boundary = m.forward(&[2], &mut sparse, true)?;
        let boundary_again = m.forward(&[2], &mut repeat, true)?;
        let global = if matches!(arch, ArchId::Gemma4 | ArchId::MuseGlimmer | ArchId::Qwen35Hybrid) { 1 } else { 0 };
        let Some((KvPlane::Sealed(k), _)) = sparse.planes(global) else { panic!("expected sealed global layer") };
        assert_eq!(k.sealed_len, SEAL_ROWS);
        assert!(!k.qs.is_evaluated(), "{arch:?}: seal evaluated the packed write");
        assert_eq!(count(&sparse), (0, 0));
        assert_eq!(base.to_bits()?, boundary.to_bits()?, "{arch:?}: dense seal boundary");
        boundary_again.eval()?;
        let want = m.forward(&[3], &mut dense, true)?.to_vec()?;
        let got = m.forward(&[3], &mut sparse, true)?;
        let again = m.forward(&[3], &mut repeat, true)?;
        assert_eq!(got.to_bits()?, again.to_bits()?, "{arch:?}: repeatability");
        let diff = max_abs_diff(&got.to_vec()?, &want);
        assert!(diff <= tol, "{arch:?} {dt:?} YaRN={yarn}: sparse/dense logit diff {diff} > {tol}");
        let donors = match arch {
            ArchId::Gemma4 => 1,
            ArchId::MuseGlimmer | ArchId::Qwen35Hybrid => 2,
            _ => 3,
        };
        assert_eq!(count(&sparse), (donors, usize::from(arch == ArchId::Gemma4)));
        if matches!(arch, ArchId::Gemma4 | ArchId::MuseGlimmer) {
            let (kd, vd) = dense.stores(0).unwrap();
            let (ks, vs) = sparse.stores(0).unwrap();
            assert_eq!(kd.to_bits()?, ks.to_bits()?);
            assert_eq!(vd.to_bits()?, vs.to_bits()?);
        }
    }
    Ok(())
}

#[test]
fn dyadic_model_reuses_donor_moments_until_seal_or_reset() -> Result<()> {
    let m = model(ArchId::Gemma4, Dtype::F32, Device::Gpu)?;
    let mut c = warm(&m, config(), &vec![7; SINK_ROWS + 2 * SEAL_ROWS - 3])?;
    let moments = |c: &KvCache| c.dyadic.as_ref()?.donor_moments(1);
    let routes = |c: &KvCache, layer| c.dyadic.as_ref().and_then(|d| d.routing_arrays(1, layer))
        .ok_or_else(|| Error::Internal("missing Gemma route".into()));
    let step = |c: &mut KvCache| m.forward(&[4], c, true)?.eval();
    step(&mut c)?;
    let Some((1, first)) = moments(&c) else { panic!("missing donor moments for one block") };
    assert_eq!(count(&c), (1, 1));

    let (donor, first_sketch) = routes(&c, 1)?;
    let (consumer, consumer_sketch) = routes(&c, 2)?;
    assert!(donor.is_evaluated() && consumer.is_evaluated());
    assert!(!Arc::ptr_eq(&donor.0, &consumer.0));
    assert!(Arc::ptr_eq(&first_sketch.0, &consumer_sketch.0));
    let q = Array::from_slice(&[0.0; 4 * 64], &[1, 4, 1, 64], Device::Gpu)?;
    let kv = Array::from_slice(&[0.0; 2 * 64], &[1, 2, 1, 64], Device::Gpu)?;
    let planes = c.append_kv_layer(1, &kv, &kv)?;
    let mut layout = None;
    for layer in [1, 2] {
        let y = c.attend_dyadic_shared(1, layer, &q, &q, (&planes.0, &planes.1), 1.0, m.attn_impl, true)?;
        let Some((_, inputs)) = y.pending() else { panic!("expected a pending sparse output") };
        assert_eq!(inputs.len(), metal_ops::INPUT_COUNT);
        assert!(Arc::ptr_eq(&inputs[metal_ops::INPUT_COUNT - 2].0, &first.0));
        let block_layout = layout.get_or_insert_with(|| inputs[12].clone());
        assert!(Arc::ptr_eq(&inputs[12].0, &block_layout.0));
        let (route, sketches) = routes(&c, layer)?;
        assert!(Arc::ptr_eq(&route.0, &inputs[13].0));
        assert!(Arc::ptr_eq(&sketches.0, &first_sketch.0));
    }

    step(&mut c)?;
    let Some((1, reused)) = moments(&c) else { panic!("missing reused donor moments") };
    assert!(Arc::ptr_eq(&first.0, &reused.0));
    step(&mut c)?;
    let Some((1, at_seal)) = moments(&c) else { panic!("dense seal step touched the moments") };
    assert!(Arc::ptr_eq(&first.0, &at_seal.0));
    let undo = c.graph_undo();
    step(&mut c)?;
    let Some((2, refreshed)) = moments(&c) else { panic!("missing donor moments for two blocks") };
    assert!(!Arc::ptr_eq(&first.0, &refreshed.0));
    assert!(!Arc::ptr_eq(&first_sketch.0, &routes(&c, 1)?.1.0));
    c.restore_graph_undo(undo);
    assert!(moments(&c).is_none());
    step(&mut c)?;
    let Some((2, rebuilt)) = moments(&c) else { panic!("missing rebuilt donor moments") };
    assert!(!Arc::ptr_eq(&refreshed.0, &rebuilt.0));
    assert_eq!(refreshed.to_bits()?, rebuilt.to_bits()?);
    let (_, sketches) = routes(&c, 1)?;
    c.truncate_stateless(c.len() - 1)?;
    assert!(routes(&c, 1).is_err() && routes(&c, 2).is_err());
    let Some((2, preserved)) = moments(&c) else { panic!("missing preserved donor moments") };
    assert!(Arc::ptr_eq(&preserved.0, &rebuilt.0));
    step(&mut c)?;
    assert!(Arc::ptr_eq(&sketches.0, &routes(&c, 1)?.1.0));
    Ok(())
}

#[test]
fn dyadic_model_rejects_invalid_rope_divisors_at_cache_construction() -> Result<()> {
    let mut m = model(ArchId::Gemma4, Dtype::F32, Device::Gpu)?;
    for (divisor, expected) in [
        (0.0, "invalid dyadic rotary frequency divisors"),
        (0.125, "dyadic RoPE frequencies or dimensions are invalid"),
    ] {
        let Some(divisors) = m.gemma4.as_mut().and_then(|g| g.rope_freqs_global.as_mut()) else {
            panic!("missing Gemma rotary divisors");
        };
        divisors[0] = divisor;
        assert!(matches!(DyadicCache::for_model(&m, &config()), Err(Error::InvalidArgument(msg)) if msg == expected));
    }
    Ok(())
}
#[test]
fn dyadic_model_rollback_rewind_radix_and_v3_restore() -> Result<()> {
    use crate::kvcache::persist::{StateReader, StateWriter};
    use crate::serve::slot_store::{decode_state, encode_state, model_fingerprint};
    let m = model(ArchId::Standard, Dtype::F32, Device::Gpu)?;
    let prompt = vec![7; SINK_ROWS + SEAL_ROWS];
    let mut c = warm(&m, config(), &prompt)?;
    let undo = c.graph_undo();
    let first = m.forward(&[4], &mut c, true)?.to_bits()?;
    assert_eq!(count(&c), (3, 0));
    c.restore_graph_undo(undo);
    assert_eq!(count(&c), (0, 0));
    let ck = c.checkpoint_chunk(1)?;
    assert_eq!(first, m.forward(&[4], &mut c, true)?.to_bits()?);
    c.rollback(ck);
    assert_eq!(count(&c), (0, 0));
    assert_eq!(first, m.forward(&[4], &mut c, true)?.to_bits()?);
    c.truncate_stateless(prompt.len())?;
    assert_eq!(count(&c), (3, 0));
    assert_eq!(first, m.forward(&[4], &mut c, true)?.to_bits()?);
    c.truncate_stateless(prompt.len())?;
    let shared = c.export_shared_stateless_at(prompt.len())?;
    let fp = model_fingerprint(&m, &config(), "dyadic")?;
    assert_eq!(fp, model_fingerprint(&m, &KvCacheConfig { dyadic_sparse: None, ..config() }, "dyadic")?);
    let (bytes, _) = encode_state(Vec::new(), "dyadic", &fp, &prompt, &c, None)?;
    let (mut restored, _) = decode_state(bytes.as_slice(), &fp, &m, config(), None)?;
    assert_eq!(count(&restored.cache), (0, 0));
    assert_eq!(first, m.forward(&[4], &mut restored.cache, true)?.to_bits()?);
    let mut payload = Vec::new();
    c.write_state(&mut StateWriter::new(&mut payload))?;
    m.forward(&[5], &mut c, true)?.eval()?;
    c.read_state_versioned(3, &mut StateReader::new(payload.as_slice()), Device::Gpu, None)?;
    assert_eq!(count(&c), (0, 0));
    assert_eq!(first, m.forward(&[4], &mut c, true)?.to_bits()?);
    c.import_shared_prefix(&shared)?;
    assert_eq!(count(&c), (0, 0));
    assert_eq!(first, m.forward(&[4], &mut c, true)?.to_bits()?);
    c.truncate_stateless(0)?;
    assert_eq!(count(&c), (0, 0));
    c.forget_stateless()?;
    assert_eq!(c.len(), 0);
    Ok(())
}
#[test]
fn dyadic_model_refuses_unsupported_modes_and_positions() -> Result<()> {
    use crate::inkling2::{Inkling2Config, Inkling2Extra};
    let mut m = model(ArchId::Standard, Dtype::F32, Device::Gpu)?;
    let rejects = |m: &LlamaModel, expected: &str| {
        assert!(matches!(m.new_cache_with(config()), Err(Error::Unsupported(msg)) if msg == expected));
    };
    m.config.sliding_window = Some(8);
    rejects(&m, "--kv-sparse-top-k requires a model supporting sealed KV");
    m.config.sliding_window = None;
    m.exec_mode = ExecMode::Exact;
    rejects(&m, "dyadic sparse KV requires ExecMode::Fast");
    m.exec_mode = ExecMode::Fast;
    m.config.rope_scaling = Scaling::Dynamic { factor: 2.0, max_position_embeddings: 64.0 };
    rejects(&m, "dyadic sparse KV does not support dynamic NTK RoPE scaling");
    m.config.rope_scaling = Scaling::None;
    let mut ca = m.new_cache_with(config())?;
    ca.mm_record(&[[0, 1, 2]]);
    assert!(matches!(m.forward(&[0], &mut ca, true), Err(Error::Unsupported(msg))
                     if msg == "dyadic sparse KV does not support multi-axis vision RoPE positions"));
    m.inkling2 = Some(Box::new(Inkling2Extra {
        config: Inkling2Config {
            vocab_size_unpadded: 48, is_swa: vec![false; 3], sliding_window: 8,
            relative_length: 64,
            relative_extent: 64,
            qk_clip: 1.0,
            relative_clip: 1.0,
            log_scale_floor: 1,
            log_scale_alpha: 1.0,
            shortconv_l_cache: 1,
            attn_res_block_size: 0,
            situ_beta: 1.0,
            situ_linear_beta: 1.0,
            route_scale: 1.0,
            final_logit_softcapping: 0.0,
            loop_cfg: None,
        },
        tok_norm: m.norm.clone(),
        unit_d: m.norm.weight.clone(),
        unit_hd: m.norm.weight.clone(),
        output_res_query: m.norm.weight.clone(),
        layers: vec![],
        loop_layers: vec![],
    }));
    rejects(&m, "dyadic sparse KV is not supported with Inkling 2 relative-bias attention");
    Ok(())
}
#[test]
fn dyadic_cross_simdgroup_nonfinite_canonicalizes_entire_row() -> Result<()> {
    let d = 128;
    let len = SINK_ROWS + SEAL_ROWS + 1;
    let data = Array::from_slice(&vec![0.0; len * d], &[1, 1, len, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
    let mut c = KvCache::new(1, config());
    let kv = c.append_kv_layer(0, &data, &data)?;
    c.commit(vec![Some(kv)], vec![None], len);
    let mut pre = [0.0; 128];
    pre[117] = f32::INFINITY;
    let pre = Array::from_slice(&pre, &[1, 1, 1, d], Device::Gpu)?;
    let mut state = DyadicLayerState::try_new(DyadicSparseConfig::new(1), 0, 1, DyadicRope::try_new(d, vec![], false)?)?;
    let y = state.try_decode_metal(c.planes(0).unwrap(), &pre, (len - 1) as u32, 0.125, ExecMode::Fast)?;
    assert_eq!(y.to_bits()?, vec![0x7fc00000; d]);
    Ok(())
}

#[test]
fn dyadic_model_clears_pending_routes_and_counts_unique_gpu_bytes() -> Result<()> {
    let m = model(ArchId::Gemma4, Dtype::F32, Device::Gpu)?;
    let sim_cfg = KvCacheConfig {
        quant: Some(KvQuant::TqK4V2),
        dyadic_sparse: Some(DyadicSparseConfig::new(8).with_router_mode(DyadicRouterMode::SimHash)),
        ..Default::default()
    };
    let c = warm(&m, sim_cfg, &[7; SINK_ROWS + SEAL_ROWS])?;
    let (q, kv) = (
        Array::from_slice(&[0.0; 4 * 64], &[1, 4, 1, 64], Device::Gpu)?,
        Array::from_slice(&[0.0; 2 * 64], &[1, 2, 1, 64], Device::Gpu)?,
    );
    let planes = c.append_kv_layer(1, &kv, &kv)?;
    let attend = |layer| c.attend_dyadic_shared(1, layer, &q, &q, (&planes.0, &planes.1), 1.0, m.attn_impl, true);
    let d = c.dyadic.as_ref().ok_or_else(|| Error::Internal("missing dyadic cache".into()))?;
    let previous = attend(1)?;
    let (first, _) = d.routing_arrays(1, 1).ok_or_else(|| Error::Internal("missing donor route".into()))?;
    assert!(!first.is_evaluated());
    let current = attend(1)?;
    let (route, _) = d.routing_arrays(1, 1).ok_or_else(|| Error::Internal("missing donor route".into()))?;
    let (_, inputs) = route.pending().ok_or_else(|| Error::Internal("expected pending route".into()))?;
    assert_eq!(inputs[2].shape()[1], route_ops::HEADER);
    assert!(!Arc::ptr_eq(&inputs[2].0, &first.0));
    drop(previous);
    drop(inputs);

    current.eval()?;
    let shared = attend(2)?;
    let (pending, _) = d.routing_arrays(1, 2).ok_or_else(|| Error::Internal("missing shared route".into()))?;
    assert!(!pending.is_evaluated());
    d.drop_pending_routes();
    assert!(d.routing_arrays(1, 2).is_none());
    assert!(d.routing_arrays(1, 1).is_some());
    drop(shared);
    drop(pending);

    let shared = attend(2)?;
    let (_, inputs) = shared.pending().ok_or_else(|| Error::Internal("missing attend inputs".into()))?;
    shared.eval()?;
    let (share, sketches) = d.routing_arrays(1, 2).ok_or_else(|| Error::Internal("missing shared route".into()))?;
    let mut seen = HashSet::new();
    let expected = [
        route,
        share,
        sketches,
        inputs[11].clone(),
        inputs[12].clone(),
        inputs[14].clone(),
        inputs[15].clone(),
    ]
    .into_iter()
    .filter_map(|a| a.storage())
    .map(|s| s.buffer().len())
    .sum::<usize>();
    assert!(expected > 0);
    assert_eq!(d.add_unique_bytes(&mut seen), expected);
    assert_eq!(seen.len(), 7);
    assert_eq!(d.add_unique_bytes(&mut seen), 0);
    let dense = warm(&m, KvCacheConfig { dyadic_sparse: None, ..config() }, &[7; SINK_ROWS + SEAL_ROWS])?;
    assert_eq!(c.bytes(), dense.bytes() + expected);
    assert!(dense.dyadic.is_none());

    let pending = attend(2)?;
    let snap = c.snapshot_prefix()?;
    assert!(d.routing_arrays(1, 2).is_none());
    assert!(d.routing_arrays(1, 1).is_some());
    drop(pending);

    let pending = attend(2)?;
    c.export_shared_from_snapshot(&snap)?;
    assert!(d.routing_arrays(1, 2).is_none());
    drop(pending);

    let pending = attend(2)?;
    c.export_shared_stateless_at(c.len())?;
    assert!(d.routing_arrays(1, 2).is_none());
    drop(pending);
    Ok(())
}

#[test]
fn dyadic_model_packed_tail_and_swa_buffers_can_donate() -> Result<()> {
    for arch in [ArchId::Gemma4, ArchId::MuseGlimmer] {
        let m = model(arch, Dtype::F32, Device::Gpu)?;
        let mut c = warm(&m, config(), &[7; SINK_ROWS + 2 * SEAL_ROWS - 2])?;
        for seal in [false, true, false] {
            let len = c.len();
            let y = m.forward(&[4], &mut c, true)?;
            let Some((KvPlane::Sealed(k), _)) = c.planes(1) else { panic!("missing packed plane") };
            assert_eq!(k.sealed_len, if seal || len >= SINK_ROWS + 2 * SEAL_ROWS { 128 } else { 64 });
            assert!(!k.tail.is_evaluated());
            y.eval()?;
            for a in [&k.qs, &k.tail] {
                assert!(a.donatable(1, 1), "{arch:?} seal={seal} shape={:?}", a.shape());
            }
            let (k, v) = c.stores(0).ok_or_else(|| Error::Internal("missing SWA ring".into()))?;
            assert!(k.donatable(1, 1) && v.donatable(1, 1), "{arch:?} seal={seal}");
        }
    }
    Ok(())
}

#[test]
fn dyadic_model_releases_gpu_buffers_after_200_steps_and_rewinds() -> Result<()> {
    const CHILD: &str = "RMX_DYADIC_ALLOC_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Storage counters are process-wide. Isolate this test from parallel GPU tests.
        let exe = std::env::current_exe().map_err(|e| Error::Io(e.to_string()))?;
        let name = "kvcache::tq4::dyadic::model_tests::dyadic_model_releases_gpu_buffers_after_200_steps_and_rewinds";
        let output = std::process::Command::new(exe)
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1").output().map_err(|e| Error::Io(e.to_string()))?;
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"), "{}", String::from_utf8_lossy(&output.stdout));
    } else {
        check_gpu_buffer_release()?;
    }
    Ok(())
}

fn check_gpu_buffer_release() -> Result<()> {
    let m = model(ArchId::Gemma4, Dtype::F32, Device::Gpu)?;
    let prompt = [7; SINK_ROWS + SEAL_ROWS];
    let run = || -> Result<()> {
        let mut c = warm(&m, config(), &prompt)?;
        let cp = c.checkpoint_chunk(1)?;
        m.forward(&[4], &mut c, true)?.eval()?;
        c.rollback(cp);
        for step in 0..200 {
            m.forward(&[4], &mut c, true)?.eval()?;
            if step % SEAL_ROWS == 3 {
                c.truncate_stateless(c.len() - 1)?;
            }
        }
        c.truncate_stateless(0)?;
        Ok(())
    };
    run()?;
    crate::alloc::set_max_cached_bytes(0);
    let bytes = || (crate::alloc::live_bytes(), crate::alloc::owned_bytes());
    let before = bytes();
    run()?;
    assert_eq!(bytes(), before);
    Ok(())
}

#[test]
fn dyadic_snapshot_sidecar_ablation_and_oracle_diag_round_trip() -> Result<()> {
    use super::{DyadicAblation, DyadicDiagConfig, DyadicGqaPool, DyadicRouterSource, DyadicScoreNorm};
    let m = model(ArchId::Gemma4, Dtype::F32, Device::Gpu)?;
    let prompt = [7; SINK_ROWS + 2 * SEAL_ROWS + 5];
    let mut c_orig = warm(&m, config(), &prompt)?;
    let tmp = std::env::temp_dir().join(format!("rmx-dyadic-snap-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| Error::Io(e.to_string()))?;
    let kv_path = tmp.join("kv.rmxkv");
    let sum_path = tmp.join("sum.bin");
    let diag_path = tmp.join("diag.jsonl");
    let _ = std::fs::remove_file(&diag_path);

    c_orig.save_snapshot_file(&kv_path)?;
    assert_eq!(c_orig.sync_dyadic_summaries()?, 2);
    c_orig.save_dyadic_summaries_file(&sum_path)?;
    let orig_bits = m.forward(&[4], &mut c_orig, true)?.to_bits()?;

    // Restoring snapshot + saved summary sidecar produces bit-identical decode logits.
    let mut c_reuse = m.new_cache_with(config())?;
    c_reuse.load_snapshot_file(&kv_path, Device::Gpu)?;
    assert_eq!(c_reuse.load_dyadic_summaries_file(&sum_path)?, 2);
    c_reuse.set_dyadic_diag(Some(DyadicDiagConfig {
        positions: vec![prompt.len()],
        out_path: diag_path.clone(),
    }));
    let reuse_bits = m.forward(&[4], &mut c_reuse, true)?.to_bits()?;
    assert_eq!(reuse_bits, orig_bits);
    let diag_text = std::fs::read_to_string(&diag_path).map_err(|e| Error::Io(e.to_string()))?;
    assert!(diag_text.contains("\"top8\":") && diag_text.contains("\"r_s16_lse\":"));

    // Offline float router ablations (blk64 / sub16, KvHead / PerQuery, drop_forest = true) execute cleanly.
    for ablation in [
        DyadicAblation {
            source: DyadicRouterSource::BlkMean64,
            gqa: DyadicGqaPool::KvHead,
            norm: DyadicScoreNorm::LseMax { add_log_len: false },
            drop_forest: false,
        },
        DyadicAblation {
            source: DyadicRouterSource::SubMean16,
            gqa: DyadicGqaPool::PerQuery,
            norm: DyadicScoreNorm::RawMax,
            drop_forest: true,
        },
    ] {
        let mut c_ab = m.new_cache_with(config())?;
        c_ab.load_snapshot_file(&kv_path, Device::Gpu)?;
        c_ab.set_dyadic_ablation(Some(ablation));
        let y = m.forward(&[4], &mut c_ab, true)?.to_vec()?;
        assert!(y.iter().all(|v| v.is_finite()), "non-finite logits for {ablation:?}");
    }
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
