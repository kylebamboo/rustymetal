use super::*;

#[test]
fn reasoning_lru_distinguishes_identical_calls_on_different_prefixes() {
    let cache = ReasoningCache::default();
    let call = || {
        (
            "read".to_string(),
            Json::String(r#"{"path":"Cargo.toml"}"#.into()),
        )
    };
    let assistant = visible_hash("", [call()]);
    let turn_three = prefix_hash(&[1, 2, 3]);
    let turn_eleven = prefix_hash(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    cache.insert(turn_three, assistant, "first trace".into());
    assert_eq!(cache.get(turn_eleven, assistant), None);
    cache.insert(turn_eleven, assistant, "later trace".into());
    assert_eq!(
        cache.get(turn_three, assistant).as_deref(),
        Some("first trace")
    );
    assert_eq!(
        cache.get(turn_eleven, assistant).as_deref(),
        Some("later trace")
    );
}

#[test]
fn reasoning_lru_enforces_entry_and_byte_caps() {
    let cache = ReasoningCache::default();
    let assistant = visible_hash("answer", []);
    for index in 0..=MAX_ENTRIES as u32 {
        cache.insert(prefix_hash(&[index]), assistant, "thought".into());
    }
    assert_eq!(cache.get(prefix_hash(&[0]), assistant), None);
    let large = prefix_hash(&[99]);
    cache.insert(large, assistant, "a".repeat(MAX_BYTES));
    assert_eq!(cache.get(prefix_hash(&[1]), assistant), None);
    cache.insert(large, assistant, "a".repeat(MAX_BYTES + 1));
    assert_eq!(
        cache.get(large, assistant).map(|trace| trace.len()),
        Some(MAX_BYTES)
    );
}

fn byte_tokenizer() -> Tokenizer {
    let mut vocab: Vec<_> = (32u8..127)
        .map(|byte| {
            let ch = if byte == b' ' { 'Ġ' } else { char::from(byte) };
            (ch.to_string(), Json::from_u64(u64::from(byte) - 32))
        })
        .collect();
    vocab.push(("Ċ".into(), Json::from_u64(vocab.len() as u64)));
    let mut root = json::parse(
        r#"{
        "model":{"type":"BPE","merges":[]},
        "pre_tokenizer":{"type":"ByteLevel","use_regex":false},
        "decoder":{"type":"ByteLevel"}
    }"#,
    )
    .unwrap();
    if let Json::Object(fields) = &mut root
        && let Some((_, Json::Object(model))) = fields.iter_mut().find(|(k, _)| k == "model")
    {
        model.push(("vocab".into(), Json::Object(vocab)));
    }
    Tokenizer::from_json(&root).unwrap()
}

#[test]
fn reasoning_anchor_is_the_first_divergent_token_for_each_thought_protocol() {
    for (live, historical, expected) in [
        (
            "user assistant <think>",
            "user assistant <think>  </think>",
            "user assistant <think>",
        ),
        (
            "User Assistant <think>",
            "User Assistant EOS",
            "User Assistant ",
        ),
        ("model <|channel>thought", "model <turn|>", "model <"),
        (
            "<|message_model|><|content_thinking|>",
            "<|message_model|><|content_text|>",
            "<|message_model|><|content_t",
        ),
    ] {
        let tok = byte_tokenizer();
        let live = tok.encode(live, false).unwrap();
        let historical = tok.encode(historical, false).unwrap();
        let expected = tok.encode(expected, false).unwrap();
        assert!(!expected.is_empty());
        assert_eq!(rewind_anchor(&live, &historical), expected.len());
        assert_eq!(&live[..expected.len()], expected);
    }
}

#[test]
fn reasoning_interleaved_after_tool_uses_rehydrate_fallback() {
    let template = ChatTemplate::parse("{% for m in messages %}{{m.content}}{% endfor %}").unwrap();
    let tok = byte_tokenizer();
    let state = ReasoningState::default();
    let mut turn = state
        .plan(
            ReasoningCachePolicy::Excise,
            &tok,
            &template,
            HashMap::new(),
            vec![message("user", "question", "", Vec::new())],
            &tok.encode("question", false).unwrap(),
            false,
            None,
        )
        .unwrap();
    turn.observe("first thought", "", false);
    turn.observe("", "", true);
    turn.observe("another thought", "", false);
    assert!(turn.clean_tokens(&tok, &[]).is_none());
    turn.remember(&[]);
    let key = visible_hash("", []);
    assert_eq!(
        state.cache.get(turn.prefix, key).as_deref(),
        Some("first thoughtanother thought")
    );
}

#[test]
fn reasoning_replay_gqa_swa_sealed_tq4_gdn_and_shortconv_match_fresh_next_turn_0_ulp() -> Result<()>
{
    use crate::kvcache::{KvCacheConfig, KvQuant};
    use crate::serve::chat::ChatRenderConfig;
    use crate::serve::engine::SharedScheduler;
    use crate::serve::engine::tick::EngineState;
    use crate::serve::profile::ServeProfile;
    use crate::{AttnImpl, Device, Dtype, ExecMode};
    let tok = byte_tokenizer();
    let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
    let sched = SharedScheduler::new(
        "test".into(),
        2048,
        1,
        8,
        true,
        None,
        false,
        ExecMode::Exact,
        render,
    );
    sched.set_rewind_options(4, 8);
    let prefix: Vec<u32> = (0..79).map(|n| n % 31).collect();
    let answer = [13, 3, 19, 23, 31];
    let next = [3, 7, 14];
    for (label, quant, swa, shortconv, gdn) in [
        ("GQA", None, false, false, false),
        ("SealedTq4", Some(KvQuant::SealedTq4), false, false, false),
        (
            "SwaRing and SealedTq4",
            Some(KvQuant::SealedTq4),
            true,
            false,
            false,
        ),
        ("ShortConv", None, false, true, false),
        (
            "GDN and SealedTq4",
            Some(KvQuant::SealedTq4),
            false,
            false,
            true,
        ),
    ] {
        let mut model = crate::serve::disk_cache::tests::tiny_gqa_model_64();
        let mut rng = reference::rng::Rng::new(127);
        let embed = (0..32 * 128)
            .map(|_| rng.uniform(-0.2, 0.2))
            .collect::<Vec<_>>();
        model.embed.0 = crate::nn::Linear::Dense {
            w: Array::from_slice(&embed, &[32, 128], model.device)?.try_astype(Dtype::BF16)?,
            bias: None,
        };
        model.exec_mode = ExecMode::Exact;
        model.attn_impl = AttnImpl::Flash;
        if swa {
            with_swa(&mut model)?;
        } else if shortconv {
            with_shortconv(&mut model)?;
        } else if gdn {
            with_gdn(&mut model)?;
        }
        let thought_len = if swa { 1_100 } else { 72 };
        let thought: Vec<u32> = (0..thought_len).map(|n| (n + 11) % 31).collect();
        let cfg = KvCacheConfig {
            quant,
            prefill_chunk: Some(32),
            store_dtype: Some(Dtype::BF16),
            ..Default::default()
        };
        let ctx = EngineCtx::new(
            &model,
            &tok,
            &sched,
            cfg,
            32,
            ServeProfile::Auto,
            None,
            0,
            0.0,
            0.0,
        )?;
        let mut st = EngineState::new(&ctx)?;
        let slot = &mut st.slots[0];
        model.forward(&prefix, &mut slot.cache, true)?;
        assert_eq!(slot.cache.has_swa_rings(), swa);
        assert_eq!(slot.cache.has_recurrent_state(), shortconv || gdn);
        let anchor = ReplayAnchor::capture(slot, &prefix, None, ctx.rewind_ring, 1)?;
        model.forward(&thought, &mut slot.cache, true)?;
        model.forward(&answer, &mut slot.cache, true)?;
        let mut replay = replay_delta(&ctx, slot, &anchor, prefix.len(), &answer)?;
        assert_eq!(replay.cache.len(), prefix.len() + answer.len());
        let restored = model.forward(&next, &mut replay.cache, false)?.to_bits()?;

        let mut fresh = model.new_cache_with(cfg)?;
        model.forward(&prefix, &mut fresh, true)?;
        model.forward(&answer, &mut fresh, true)?;
        let expected = model.forward(&next, &mut fresh, false)?.to_bits()?;
        assert_eq!(restored, expected, "{label} next-turn logits at 0 ULP");
        assert_eq!(model.device, Device::Cpu);
    }
    Ok(())
}

fn with_swa(model: &mut crate::nn::LlamaModel) -> Result<()> {
    use crate::gemma4::{
        Gemma4Config, Gemma4Extra, Gemma4LayerExtra, resolve_gemma4_layer_topology,
    };
    let cfg = Gemma4Config {
        sliding_window: 16,
        is_swa: vec![true, false, true],
        head_dim_global: 64,
        head_dim_swa: 64,
        num_kv_heads_per_layer: vec![2; 3],
        rope_freq_base_global: 10_000.0,
        rope_freq_base_swa: 10_000.0,
        final_logit_softcapping: 0.0,
        num_experts: 0,
        num_experts_per_tok: 0,
        expert_intermediate_size: 0,
        hidden_size_per_layer_input: 0,
        vocab_size_per_layer_input: 0,
        num_kv_shared_layers: 0,
        use_double_wide_mlp: false,
    };
    let topology = resolve_gemma4_layer_topology(&cfg, 3, 64, &[])?;
    let layers = model
        .layers
        .iter()
        .map(|layer| Gemma4LayerExtra {
            head_dim: 64,
            num_kv_heads: 2,
            has_v_proj: true,
            mlp_intermediate: 64,
            post_attn_norm: layer.post_attn_norm.clone(),
            post_ffn_norm: layer.post_attn_norm.clone(),
            layer_output_scale: None,
            moe: None,
            ple: None,
        })
        .collect();
    model.gemma4 = Some(Box::new(Gemma4Extra {
        config: cfg,
        topology,
        ple: None,
        rope_freqs_global: None,
        layers,
    }));
    Ok(())
}

fn with_shortconv(model: &mut crate::nn::LlamaModel) -> Result<()> {
    use crate::lfm2::{Lfm2Config, ShortConv};
    use crate::nemotron_h::{NemotronHConfig, NemotronHExtra, NhBlock, NhKind, NhMixer};
    use crate::{Dtype, nn::Linear};
    let d = model.config.hidden_size;
    let dense = |out| -> Result<Linear> {
        let w = Array::from_slice(&vec![0.01f32; out * d], &[out, d], model.device)?
            .try_astype(Dtype::BF16)?;
        Ok(Linear::Dense { w, bias: None })
    };
    let taps = Array::from_slice(&vec![0.03f32; d * 3], &[d, 3], model.device)?;
    let conv = ShortConv::new(dense(3 * d)?, dense(d)?, &taps)?;
    let source = &model.layers[0];
    let fp32_norm = |norm: &crate::nn::RmsNorm| -> Result<crate::nn::RmsNorm> {
        let mut converted = norm.clone();
        converted.weight = norm.weight.try_astype(Dtype::F32)?;
        Ok(converted)
    };
    let mut attn = source.attn().unwrap().clone();
    attn.q_norm = attn.q_norm.as_ref().map(fp32_norm).transpose()?;
    attn.k_norm = attn.k_norm.as_ref().map(fp32_norm).transpose()?;
    let layers = vec![
        NhBlock {
            norm: fp32_norm(&source.input_norm)?,
            mixer: NhMixer::Conv(Box::new(conv)),
        },
        NhBlock {
            norm: fp32_norm(&source.input_norm)?,
            mixer: NhMixer::Attention(attn),
        },
        NhBlock {
            norm: fp32_norm(&source.post_attn_norm)?,
            mixer: NhMixer::Ffn(source.mlp.clone()),
        },
    ];
    model.norm = fp32_norm(&model.norm)?;
    let config = NemotronHConfig {
        lfm2: Some(Lfm2Config { conv_kernel: 3 }),
        mamba: None,
        kinds: vec![NhKind::Conv, NhKind::Attention, NhKind::Ffn],
        ff: vec![0, 0, 64],
        num_experts: 0,
        num_experts_per_tok: 0,
        norm_topk_prob: false,
        routed_scale: 1.0,
    };
    model.nemotron_h = Some(Box::new(NemotronHExtra { config, layers }));
    model.layers.clear();
    Ok(())
}

#[test]
fn builtin_reasoning_policy_uses_the_historical_formatter() -> Result<()> {
    use crate::serve::chat::{ChatMessage, ChatRenderConfig};
    use crate::serve::tools::{ToolChoice, ToolFamily};
    let tok = byte_tokenizer();
    let root = json::parse(r#"{"messages":[{"role":"user","content":"query"}]}"#).unwrap();
    let history = [ChatMessage {
        role: "user".into(),
        content: "query".into(),
        reasoning: String::new(),
        cache_prefix_bytes: None,
    }];
    let mut config = ChatRenderConfig::build(&tok, false, false, None, None)?;
    for policy in [
        ReasoningCachePolicy::Off,
        ReasoningCachePolicy::Rehydrate,
        ReasoningCachePolicy::Excise,
        ReasoningCachePolicy::Auto,
    ] {
        config.reasoning_policy = policy;
        let encoded = config.encode_openai_request(
            &tok,
            &root,
            &history,
            &[],
            &ToolChoice::Auto,
            ToolFamily::Generic,
            false,
        )?;
        let Some(mut turn) = encoded.reasoning_turn else {
            assert_eq!(policy, ReasoningCachePolicy::Off);
            continue;
        };
        assert_eq!(
            turn.anchor.is_some(),
            matches!(
                policy,
                ReasoningCachePolicy::Auto | ReasoningCachePolicy::Excise
            )
        );
        turn.observe("private trace", "answer", false);
        if let Some(anchor) = turn.anchor {
            let expected = crate::serve::chat::template::encode_history(
                &tok,
                &[
                    history[0].clone(),
                    ChatMessage {
                        role: "assistant".into(),
                        content: "answer".into(),
                        reasoning: String::new(),
                        cache_prefix_bytes: None,
                    },
                ],
                false,
                false,
                None,
            )?;
            assert_eq!(
                turn.clean_tokens(&tok, &[]).as_deref(),
                Some(expected.as_slice())
            );
            assert_eq!(encoded.tokens[..anchor], expected[..anchor]);
        }
    }
    Ok(())
}

fn with_gdn(model: &mut crate::nn::LlamaModel) -> Result<()> {
    use crate::Dtype;
    use crate::linear::{GatedDeltaNet, LinearAttnConfig};
    use crate::nn::{Mixer, Weights};
    let cfg = LinearAttnConfig {
        num_k_heads: 2,
        num_v_heads: 2,
        k_head_dim: 16,
        v_head_dim: 16,
        conv_kernel: 3,
    };
    let d = model.config.hidden_size;
    let c = cfg.conv_dim();
    let mut rng = reference::rng::Rng::new(381);
    let mut weights = HashMap::new();
    for (name, shape) in [
        ("gdn.in_proj_qkv.weight", vec![c, d]),
        ("gdn.in_proj_z.weight", vec![32, d]),
        ("gdn.in_proj_b.weight", vec![2, d]),
        ("gdn.in_proj_a.weight", vec![2, d]),
        ("gdn.conv1d.weight", vec![c, 3]),
        ("gdn.norm.weight", vec![16]),
        ("gdn.out_proj.weight", vec![d, 32]),
    ] {
        let n = shape.iter().product();
        let values = (0..n).map(|_| rng.uniform(-0.2, 0.2)).collect::<Vec<_>>();
        weights.insert(
            name.into(),
            Array::from_slice(&values, &shape, model.device)?.try_astype(Dtype::BF16)?,
        );
    }
    weights.insert(
        "gdn.dt_bias".into(),
        Array::from_slice(&[0.1f32, 0.01], &[2], model.device)?,
    );
    weights.insert(
        "gdn.A".into(),
        Array::from_slice(&[-0.8f32, -0.3], &[2], model.device)?,
    );
    let gdn = GatedDeltaNet::load(&Weights::from_arrays(weights), "gdn", &cfg, 1e-6, None)?;
    model.layers[0].mixer = Mixer::Linear(Box::new(gdn));
    Ok(())
}
