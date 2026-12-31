use super::*;

#[test]
fn reasoning_cache_isolates_identical_prefix_and_assistant_across_adapter_and_loop_depth_scopes() {
    let cache = ReasoningCache::default();
    let base_scope = scope_hash(&AdapterSetKey::default());
    let lowrank_scope = scope_hash(&AdapterSetKey::from_lowrank([0x42; 32], [1.0f32.to_bits(); 3]));
    let depth_scope = scope_hash(&AdapterSetKey::default().with_loop_depth(Some(2)));
    assert_ne!(base_scope, lowrank_scope);
    assert_ne!(base_scope, depth_scope);
    assert_ne!(lowrank_scope, depth_scope);

    let prefix = prefix_hash(&[1, 2, 3, 4]);
    let assistant = visible_hash("same visible answer", []);
    cache.insert(base_scope, prefix, assistant, "base trace".into());
    assert!(cache.contains_visible(base_scope, assistant));
    assert!(!cache.contains_visible(lowrank_scope, assistant));
    assert!(!cache.contains_visible(depth_scope, assistant));
    assert_eq!(cache.get(base_scope, prefix, assistant).as_deref(), Some("base trace"));
    assert_eq!(cache.get(lowrank_scope, prefix, assistant), None);
    assert_eq!(cache.get(depth_scope, prefix, assistant), None);

    cache.insert(depth_scope, prefix, assistant, "depth trace".into());
    assert_eq!(cache.get(base_scope, prefix, assistant).as_deref(), Some("base trace"));
    assert_eq!(cache.get(depth_scope, prefix, assistant).as_deref(), Some("depth trace"));
    assert_eq!(cache.get(lowrank_scope, prefix, assistant), None);
}

#[test]
fn reasoning_rehydrate_isolates_adapter_and_loop_depth_scopes_across_render_paths() {
    use crate::serve::chat::{self, ChatRenderConfig};
    use crate::serve::tools::{ToolChoice, ToolFamily};

    let tok = Tokenizer::from_json(
        &json::parse(
            r###"{
        "added_tokens":[
            {"id":10,"content":"<|im_start|>","special":true},
            {"id":11,"content":"<|im_end|>","special":true},
            {"id":12,"content":"<think>","special":true},
            {"id":13,"content":"</think>","special":true}
        ],
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##",
            "vocab":{
                "[UNK]":0,"user":1,"assistant":2,"hello":3,"world":4,"next":5,
                "secretbase":6,"secretdepth":7
            }}
    }"###,
        )
        .unwrap(),
    )
    .unwrap();
    let template = concat!(
        "{% for m in messages %}{{ m.role }} ",
        "{% if m.reasoning_content %}{{ m.reasoning_content }} {% endif %}",
        "{{ m.content }} {% endfor %}assistant "
    );
    let base_key = AdapterSetKey::default();
    let lowrank_key = AdapterSetKey::from_lowrank([0x19; 32], [1.0f32.to_bits(); 3]);
    let depth_key = AdapterSetKey::default().with_loop_depth(Some(2));

    for jinja in [false, true] {
        let mut cfg = ChatRenderConfig::build(&tok, false, jinja, Some(template), None).unwrap();
        cfg.reasoning_policy = ReasoningCachePolicy::Rehydrate;

        let turn1 = json::parse(r#"{"messages":[{"role":"user","content":"hello"}]}"#).unwrap();
        let msgs1 = chat::parse_messages(&turn1).unwrap();
        let mut t_base = cfg
            .encode_openai_media(&tok, &turn1, &msgs1, &[], &ToolChoice::Auto, ToolFamily::Generic, false, None, &base_key)
            .unwrap()
            .reasoning_turn
            .unwrap();
        t_base.observe("secretbase", "world", false);
        t_base.remember(&[]);

        let mut t_depth = cfg
            .encode_openai_media(&tok, &turn1, &msgs1, &[], &ToolChoice::Auto, ToolFamily::Generic, false, None, &depth_key)
            .unwrap()
            .reasoning_turn
            .unwrap();
        t_depth.observe("secretdepth", "world", false);
        t_depth.remember(&[]);

        let turn2 = json::parse(r#"{"messages":[
            {"role":"user","content":"hello"},
            {"role":"assistant","content":"world"},
            {"role":"user","content":"next"}
        ]}"#).unwrap();
        let msgs2 = chat::parse_messages(&turn2).unwrap();

        let toks = |key: &AdapterSetKey| {
            cfg.encode_openai_media(&tok, &turn2, &msgs2, &[], &ToolChoice::Auto, ToolFamily::Generic, false, None, key)
                .unwrap()
                .tokens
        };
        let t_b = toks(&base_key);
        let t_d = toks(&depth_key);
        let t_lr = toks(&lowrank_key);
        // Token 6 = "secretbase", token 7 = "secretdepth".
        assert!(t_b.contains(&6) && !t_b.contains(&7), "jinja={jinja}: {t_b:?}");
        assert!(t_d.contains(&7) && !t_d.contains(&6), "jinja={jinja}: {t_d:?}");
        assert!(!t_lr.contains(&6) && !t_lr.contains(&7), "jinja={jinja}: {t_lr:?}");
    }
}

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
    let scope = scope_hash(&AdapterSetKey::default());
    let turn_three = prefix_hash(&[1, 2, 3]);
    let turn_eleven = prefix_hash(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    cache.insert(scope, turn_three, assistant, "first trace".into());
    assert_eq!(cache.get(scope, turn_eleven, assistant), None);
    cache.insert(scope, turn_eleven, assistant, "later trace".into());
    assert_eq!(
        cache.get(scope, turn_three, assistant).as_deref(),
        Some("first trace")
    );
    assert_eq!(
        cache.get(scope, turn_eleven, assistant).as_deref(),
        Some("later trace")
    );
}

#[test]
fn reasoning_lru_enforces_entry_and_byte_caps() {
    let cache = ReasoningCache::default();
    let scope = scope_hash(&AdapterSetKey::default());
    let assistant = visible_hash("answer", []);
    for index in 0..=MAX_ENTRIES as u32 {
        cache.insert(scope, prefix_hash(&[index]), assistant, "thought".into());
    }
    assert_eq!(cache.get(scope, prefix_hash(&[0]), assistant), None);
    let large = prefix_hash(&[99]);
    cache.insert(scope, large, assistant, "a".repeat(MAX_BYTES));
    assert_eq!(cache.get(scope, prefix_hash(&[1]), assistant), None);
    cache.insert(scope, large, assistant, "a".repeat(MAX_BYTES + 1));
    assert_eq!(
        cache.get(scope, large, assistant).map(|trace| trace.len()),
        Some(MAX_BYTES)
    );
}

fn byte_tokenizer() -> Tokenizer {
    let mut fallback = 256;
    let vocab = (0u8..=255).map(|byte| {
        let code = match byte {
            33..=126 | 161..=172 | 174..=255 => u32::from(byte),
            _ => {
                let code = fallback;
                fallback += 1;
                code
            }
        };
        (char::from_u32(code).unwrap().to_string(), Json::from_u64(u64::from(byte)))
    }).collect();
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
    if let Json::Object(fields) = &mut root {
        let added = ["<|im_end|>", "<think>", "<turn|>", "<|channel>", "<|end_message|>", "<|content_thinking|>"]
            .into_iter().enumerate().map(|(i, token)| Json::Object(vec![
                ("id".into(), Json::from_u64(256 + i as u64)),
                ("content".into(), Json::String(token.into())),
                ("special".into(), Json::Bool(true)),
            ])).collect();
        fields.push(("added_tokens".into(), Json::Array(added)));
    }
    Tokenizer::from_json(&root).unwrap()
}

// Qwen 3/3.5's last_query_index branch. The assistant immediately after the
// last real user keeps its think frame even when reasoning_content is absent.
const QWEN_HISTORY: &str = concat!(
    "{%- set ns = namespace(last_query_index=-1) -%}",
    "{%- for m in messages -%}{%- if m.role == 'user' -%}",
    "{%- set ns.last_query_index = loop.index0 -%}{%- endif -%}{%- endfor -%}",
    "{%- for m in messages -%}<|im_start|>{{ m.role }}{{ '\n' }}",
    "{%- if m.role == 'assistant' and loop.index0 > ns.last_query_index -%}",
    "<think>{{ '\n' }}{{ m.reasoning_content or '' }}</think>{{ '\n\n' }}",
    "{%- endif -%}{{ m.content }}",
    "{%- for c in m.tool_calls -%}<tool_call>{{ c.function.name }}</tool_call>{%- endfor -%}",
    "<|im_end|>{{ '\n' }}{%- endfor -%}",
    "{%- if add_generation_prompt -%}<|im_start|>assistant{{ '\n' }}<think>{{ '\n' }}{%- endif -%}",
);

#[test]
fn reasoning_anchor_is_the_first_divergent_token_for_each_thought_protocol() {
    use crate::tokenizer::jinja::presets::{PRESET_DEEPSEEK_R1, PRESET_GEMMA4};
    // Inkling 2's historical strip and its generation-only thinking opener.
    const INKLING_STRIP: &str = concat!(
        "{%- for m in messages -%}",
        "<|message_{{ 'model' if m.role == 'assistant' else m.role }}|><|content_text|>",
        "{{ m.content }}<|end_message|>{%- endfor -%}",
        "{%- if add_generation_prompt -%}<|message_model|><|content_thinking|>{%- endif -%}",
    );
    let tok = byte_tokenizer();
    let state = ReasoningState::default();
    for (source, opener) in [
        (QWEN_HISTORY, "<think>"),
        (PRESET_DEEPSEEK_R1, "<think>"),
        (PRESET_GEMMA4, "<|channel>thought"),
        (INKLING_STRIP, "<|content_thinking|>"),
    ] {
        let tpl = ChatTemplate::parse(source).unwrap();
        let base = HashMap::from([("bos_token".into(), Value::Str(String::new()))]);
        let user = message("user", "question", "", Vec::new());
        let live = render_with_msgs(&tpl, &base, std::slice::from_ref(&user), true).unwrap();
        let prompt = encode_rendered_cached(&tok, &live).unwrap();
        let base_scope = AdapterSetKey::default();
        let mut turn = state.plan(
            &base_scope,
            ReasoningCachePolicy::Excise, &tok, &tpl, base.clone(), vec![user.clone()],
            &prompt, false, None,
        ).unwrap();
        // The empty historical turn and opener can share punctuation bytes. Compare against
        // the real historical stub in its continued position to locate the first divergence.
        let historical_stub = render_with_msgs(&tpl, &base, &[
            user.clone(), message("assistant", "", "", Vec::new()),
            message("user", "next", "", Vec::new()),
        ], true).unwrap();
        let stub = encode_rendered_cached(&tok, &historical_stub).unwrap();
        let anchor = turn.anchor.unwrap();
        assert_eq!(anchor, rewind_anchor(&prompt, &stub), "{opener}");
        assert!(anchor < prompt.len(), "{opener}");
        if source == QWEN_HISTORY {
            assert!(!historical_stub.contains("<think>\n</think>"));
            assert_eq!(anchor, tok.encode(live.split_once(opener).unwrap().0, false).unwrap().len());
        }
        turn.observe("thought", "answer", false);
        let clean = turn.clean_tokens(&tok, &[]).unwrap();
        let next = render_with_msgs(&tpl, &base, &[
            user, message("assistant", "answer", "", Vec::new()),
            message("user", "next", "", Vec::new()),
        ], true).unwrap();
        let next = encode_rendered_cached(&tok, &next).unwrap();
        assert!(next.starts_with(&clean), "{opener}: {}", tok.decode(&clean, false).unwrap());
        assert_eq!(&prompt[..anchor], &clean[..anchor], "{opener}");
    }
}

#[test]
fn qwen_multistep_tool_loop_uses_rehydrate_when_history_changes() {
    let tok = byte_tokenizer();
    let tpl = ChatTemplate::parse(QWEN_HISTORY).unwrap();
    let base = HashMap::new();
    let call = ParsedToolCall { id: "call-1".into(), name: "read".into(), arguments_json: "{}".into() };
    let prior = vec![
        message("user", "question", "", Vec::new()),
        message("assistant", "", "first thought", vec![jinja_call(&call, false)]),
        message("tool", "first result", "", Vec::new()),
    ];
    let live = render_with_msgs(&tpl, &base, &prior, true).unwrap();
    assert!(live.contains("<think>\nfirst thought</think>"));
    assert!(live.contains("<tool_call>read</tool_call>"));
    let prompt = encode_rendered_cached(&tok, &live).unwrap();
    let state = ReasoningState::default();
    let base_scope = AdapterSetKey::default();
    let mut turn = state.plan(
        &base_scope,
        ReasoningCachePolicy::Excise, &tok, &tpl, base, prior, &prompt, false, None,
    ).unwrap();
    assert!(turn.anchor.is_none());
    turn.observe("second thought", "answer", false);
    assert!(turn.clean_tokens(&tok, &[]).is_none());
    turn.remember(&[]);
    assert_eq!(
        state.cache.get(scope_hash(&base_scope), turn.prefix, visible_hash("answer", [])).as_deref(),
        Some("second thought"),
    );
}

#[test]
fn historical_tool_turn_that_preserves_reasoning_falls_back() {
    let tok = byte_tokenizer();
    let tpl = ChatTemplate::parse(concat!(
        "{%- for m in messages -%}{{ m.role }}:{{ m.content }}",
        "{%- if m.role == 'assistant' -%}",
        "{%- if messages[-1].role == 'tool' -%}{{ m.reasoning_content or '' }}{%- endif -%}",
        "{%- for c in m.tool_calls -%}{{ c.function.name }}{%- endfor -%}",
        "{%- endif -%};{%- endfor -%}",
        "{%- if add_generation_prompt -%}assistant:<think>{%- endif -%}",
    )).unwrap();
    let prior = vec![message("user", "question", "", Vec::new())];
    let base = HashMap::new();
    let prompt = encode_rendered_cached(&tok, &render_with_msgs(&tpl, &base, &prior, true).unwrap()).unwrap();
    let state = ReasoningState::default();
    let base_scope = AdapterSetKey::default();
    let mut turn = state.plan(&base_scope, ReasoningCachePolicy::Excise, &tok, &tpl, base, prior, &prompt, false, None).unwrap();
    let call = ParsedToolCall { id: "call-1".into(), name: "read".into(), arguments_json: "{}".into() };
    turn.observe("thought", "answer", false);
    assert!(turn.clean_tokens(&tok, std::slice::from_ref(&call)).is_none());
    turn.remember(std::slice::from_ref(&call));
    let key = visible_hash("answer", [(call.name, Json::String(call.arguments_json))]);
    assert_eq!(state.cache.get(scope_hash(&base_scope), turn.prefix, key).as_deref(), Some("thought"));
}

#[test]
fn reasoning_interleaved_after_tool_uses_rehydrate_fallback() {
    let template = ChatTemplate::parse("{% for m in messages %}{{m.content}}{% endfor %}").unwrap();
    let tok = byte_tokenizer();
    let state = ReasoningState::default();
    let base_scope = AdapterSetKey::default();
    let mut turn = state
        .plan(
            &base_scope,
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
        state.cache.get(scope_hash(&base_scope), turn.prefix, key).as_deref(),
        Some("first thoughtanother thought")
    );
}

#[test]
fn reasoning_jobs_batch_decode_and_publish_clean_cache_before_done() -> Result<()> {
    use crate::serve::chat::ChatRenderConfig;
    use crate::serve::engine::tick::{EngineCtx, EngineState, run_admit_phase, step_one_prefill};
    use crate::serve::engine::{JobEvent, SharedScheduler};
    use crate::serve::profile::ServeProfile;
    use crate::serve::radix::reuse::tests::dummy_job;

    let tok = byte_tokenizer();
    let model = crate::serve::disk_cache::tests::tiny_gqa_model_64();
    let render = Arc::new(ChatRenderConfig::build(&tok, false, false, None, None)?);
    let sched = SharedScheduler::new(
        "test".into(), 64, 2, 8, false, None, false, crate::ExecMode::Exact, render,
    );
    let mut ctx = EngineCtx::new(
        &model, &tok, &sched, Default::default(), 8, ServeProfile::Auto, None, 0, 0.0, 0.0,
    )?;
    let mut state = EngineState::new(&ctx)?;
    let mut jobs = Vec::new();
    let mut receivers = Vec::new();
    for id in 0..2 {
        let mut job = dummy_job(vec![id + 1, 8, 9, 10, 11]);
        job.req_id = u64::from(id + 1);
        job.max_new = 3;
        let (tx, rx) = std::sync::mpsc::channel();
        job.tx = tx;
        let clean = vec![id + 1, 8, 9, 28, 29];
        let expected = clean.clone();
        let mut turn = ReasoningTurn::new(
            Arc::default(), scope_hash(&AdapterSetKey::default()), prefix_hash(&job.prompt_tokens), Some(3),
            Some(Box::new(move |_, _, _| Some(clean.clone()))),
        );
        turn.observe("thought", "", false);
        job.cache.reasoning = Some(turn);
        jobs.push((job, std::time::Instant::now()));
        receivers.push((rx, expected));
    }
    run_admit_phase(&ctx, &mut state, Vec::new(), jobs);
    // Reach the anchor without a rewind checkpoint, as when prefill resumes at that boundary.
    let rewind_ring = ctx.rewind_ring;
    ctx.rewind_ring.cap = 0;
    assert!(step_one_prefill(&ctx, &mut state, None) > 0);
    ctx.rewind_ring = rewind_ring;
    let at_anchor = state.slots.iter().position(|slot| slot.active.as_ref().is_some_and(|act| {
        act.prefill_pos == 3
            && act.job.cache.reasoning.as_ref().is_some_and(|turn| turn.rewind.is_none())
    })).unwrap();
    let mut fallback = vec![at_anchor];
    assert!(crate::serve::batch_prefill::select_piggyback_prefill(
        &model, ctx.chunk_policy, 0, 1, false, ctx.allow_prefix_reuse, &mut state.radix,
        state.clock, &mut state.slots, &mut fallback,
    ).is_none());
    assert_eq!(fallback, [at_anchor]);
    for _ in 0..3 {
        assert!(step_one_prefill(&ctx, &mut state, None) > 0);
    }
    assert!(state.slots.iter().all(|slot| slot.active.as_ref().is_some_and(|act| {
        act.job.cache.reasoning.as_ref().is_some_and(|turn| turn.rewind.is_some())
    })));
    for _ in 0..3 {
        let (fallback, _) = crate::serve::batch_step::step_ready_decode_batch(
            &ctx, state.vocab_trie.as_ref(), 0, false, &mut state.radix, &mut state.clock, &mut state.slots, &mut state.graph_exec,
        );
        assert!(fallback.is_empty(), "reasoning jobs must stay in the batch");
    }
    for (rx, expected) in receivers {
        assert!(rx.try_iter().any(|ev| matches!(ev, JobEvent::Done { completion_tokens: 3, .. })));
        assert!(state.slots.iter().any(|slot| slot.active.is_none() && slot.cached_tokens == expected));
    }
    Ok(())
}

#[test]
fn reasoning_replay_gqa_swa_sealed_tq4_gdn_and_shortconv_match_fresh_next_turn_0_ulp() -> Result<()>
{
    use super::replay::replay_delta;
    use crate::kvcache::{KvCacheConfig, KvQuant};
    use crate::serve::engine::tick::EngineCtx;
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
        model.embed = crate::nn::Embedding::device(crate::nn::Linear::Dense {
            w: Array::from_slice(&embed, &[32, 128], model.device)?.try_astype(Dtype::BF16)?,
            bias: None,
        }, false);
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
        model.forward(&prefix, slot.cache.require_contiguous_mut()?, true)?;
        assert_eq!(slot.cache.require_contiguous()?.has_swa_rings(), swa);
        assert_eq!(slot.cache.has_recurrent_state(), shortconv || gdn);
        let anchor = ReplayAnchor::capture(slot, &prefix, None, ctx.rewind_ring, &sched, &model, prefix.len() + thought.len() + answer.len())?;
        model.forward(&thought, slot.cache.require_contiguous_mut()?, true)?;
        model.forward(&answer, slot.cache.require_contiguous_mut()?, true)?;
        replay_delta(&ctx, slot, anchor, prefix.len(), &answer)?;
        assert_eq!(sched.metrics.replay_bytes(), 0);
        assert_eq!(slot.cache.len(), prefix.len() + answer.len());
        let restored = model.forward(&next, slot.cache.require_contiguous_mut()?, false)?.to_bits()?;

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
