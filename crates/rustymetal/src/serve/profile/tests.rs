use super::{CoopChunkPolicy, ServeProfile, memory_headroom_ceiling};

#[test]
fn memory_headroom_caps_tight_systems() {
    const GIB: u64 = 1024 * 1024 * 1024;
    assert_eq!(memory_headroom_ceiling(32 * GIB, 29 * GIB), 512);
    assert_eq!(memory_headroom_ceiling(32 * GIB, 26 * GIB), 1024);
    assert_eq!(memory_headroom_ceiling(96 * GIB, 40 * GIB), 2048);
}

#[test]
fn auto_profile_switches_between_interactive_floor_and_batch_ceiling() {
    let p = CoopChunkPolicy {
        profile: ServeProfile::Auto,
        explicit_override: None,
        prefill_chunk: 2048,
        arch_floor: 1024,
        mem_ceiling: 2048,
    };
    // Interactive streaming with spare slots -> architecture floor (1024 for 256E MoE).
    assert_eq!(p.chunk_for_tick(true, 0, 2, 4, false, true, 1, true, None), 1024);
    // Queued requests -> ramp to batch ceiling (2048).
    assert_eq!(p.chunk_for_tick(true, 1, 2, 4, false, false, 1, true, None), 2048);
    // All slots saturated with long prompts -> ramp to batch ceiling (2048).
    assert_eq!(p.chunk_for_tick(true, 0, 4, 4, false, true, 2, true, None), 2048);
    // Non-streaming request -> ramp to batch ceiling (2048).
    assert_eq!(p.chunk_for_tick(true, 0, 2, 4, true, false, 1, false, None), 2048);
    // Explicit override pins deterministically regardless of profile/pressure.
    let pinned = CoopChunkPolicy { explicit_override: Some(768), ..p };
    assert_eq!(pinned.chunk_for_tick(true, 5, 4, 4, true, true, 4, true, None), 768);
    assert_eq!(pinned.chunk_for_tick(false, 5, 4, 4, true, true, 0, false, None), 2048);
    // Interactive profile always pins floor while decoding.
    let inter = CoopChunkPolicy { profile: ServeProfile::Interactive, ..p };
    assert_eq!(inter.chunk_for_tick(true, 5, 4, 4, true, true, 4, true, None), 1024);
    // Batch profile always pins ceiling (respecting mem_ceiling).
    let tight = CoopChunkPolicy { profile: ServeProfile::Batch, mem_ceiling: 1024, ..p };
    assert_eq!(tight.chunk_for_tick(true, 0, 1, 4, false, false, 1, true, None), 1024);
}

#[test]
fn desktop_stream_priority_on_nonzero_slot_and_code_bounds() {
    use crate::kvcache::{KvCache, KvCacheConfig};
    use crate::serve::chat::{ThoughtProtocol, TokenStreamDecoder};
    use crate::serve::engine::GenerationJob;
    use crate::serve::radix::{ActiveJob, EngineSlot, RadixPrefixCache, RewindRingConfig, SlotRewindRing};
    use crate::serve::tools::{ToolFamily, ToolStreamParser};
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    let make_job = |req_id: u64, prompt_len: usize, prefill_pos: usize, stream: bool| -> ActiveJob {
        let (tx, _rx) = std::sync::mpsc::channel();
        ActiveJob {
            job: GenerationJob {
                cache: Default::default(),
                req_id,
                prompt_tokens: vec![1; prompt_len],
                system_prefix_len: 0,
                history_calls: 0,
                explicit_prefix_len: None,
                cache_prompt: false,
                stream,
                protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
                split_reasoning: false,
                max_new: 16,
                loop_guard: None,
                params: Default::default(),
                custom_dry_breakers: false,
                seed: 0,
                stop_strings: Vec::new(),
                grammar: None,
                tools: None,
                ext: Default::default(),
                lora: Default::default(),
                media: Vec::new(),
                audio: Vec::new(),
                cancelled: Arc::new(AtomicBool::new(false)),
                tx,
            },
            reused_tokens: 0,
            prefill_pos,
            sys_anchor_at: None,
            shared_anchor_at: None,
            body_anchor_at: None,
            prompt_anchor_at: None,
            next_logits: None,
            pending_token: None,
            sampler: crate::random::SamplerState::new(&Default::default(), Default::default(), &[]),
            completion_tokens: 0,
            decoder: TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: false }, false, Vec::new()),
            loop_guard: None,
            emitted_answer: String::new(),
            grammar_session: None,
            tool_parser: ToolStreamParser::new(false, ToolFamily::QwenJson, Vec::new(), 1),
            call_opener: None,
            enqueued_at: Instant::now(),
            started_at: Instant::now(),
            prefill_done_at: None,
            first_token_at: None,
            last_token_at: None,
            pld_miss: false,
            mtp_stats: Default::default(),
            spec_stats: Default::default(),
        }
    };
    let make_slot = |id: usize, active: Option<ActiveJob>| -> EngineSlot {
        EngineSlot {
            id,
            cache: KvCache::new(1, KvCacheConfig::default()).into(),
            mtp_state: None,
            mtp_last_hc: None,
            draft: None,
            cached_tokens: Vec::new(),
            system_anchor: None,
            shared_anchor: None,
            body_anchor: None,
            prompt_anchor: None,
            last_used: 0,
            active,
            shifted_keep: None,
            lora: Default::default(),
            ns: Default::default(),
            cache_gen: 0,
            rewind_ring: SlotRewindRing::new(id, RewindRingConfig::default()),
        }
    };

    let desk = CoopChunkPolicy {
        profile: ServeProfile::Desktop,
        explicit_override: None,
        prefill_chunk: 2048,
        arch_floor: 512,
        mem_ceiling: 2048,
    };
    // Slot 0 prefilling non-stream, slot 1 idle, slot 2 decoding stream: true -> MUST enforce c = 1 (63).
    let slots_stream_s2 = vec![
        make_slot(0, Some(make_job(1, 200, 0, false))),
        make_slot(1, None),
        make_slot(2, Some(make_job(2, 10, 10, true))),
    ];
    assert_eq!(desk.chunk_for_slots(&slots_stream_s2, 3), 63);

    // Slot 2 decoding stream: false (no streaming foreground slot) -> relaxes to c = 2 (127).
    let slots_bg_only = vec![
        make_slot(0, Some(make_job(1, 200, 0, false))),
        make_slot(1, None),
        make_slot(2, Some(make_job(2, 10, 10, false))),
    ];
    assert_eq!(desk.chunk_for_slots(&slots_bg_only, 0), 127);

    // Code profile RadixPrefixCache bounds: cap = 32, max_bytes clamped to [128 MiB, 8 GiB].
    let pol = super::ServeProfilePolicy::derive(
        ServeProfile::Code,
        (1, 1),
        false,
        false,
        16 << 30,
        2 << 30,
    );
    let radix = RadixPrefixCache::new_with_limits(4, pol.radix_cap, pol.radix_max_bytes);
    assert_eq!(radix.cap(), super::CODE_RADIX_CAP);
    assert_eq!(radix.max_bytes(), 4 << 30);
}

#[test]
fn tuned_serve_knobs_precedence_caps_and_provenance() {
    use super::{
        ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs,
        format_applied_tune_profile_notice,
    };
    use crate::kvcache::KvQuant;
    use crate::mtp::PrunedDraftHeadMode;
    use crate::preflight::autotune::{KvChoice, TunedServeKnobs};
    use crate::serve::ServeConfig;
    use crate::T1Thresholds;

    let knobs = TunedServeKnobs {
        attn: None,
        spec_k: Some(2), kv_quant: Some(KvChoice::Tq4), slots: Some(4),
        prefill_chunk: Some(512), profile: Some(ServeProfile::Code), pruned_draft_head: Some("auto"),
    };
    let all_caps = ServeModelCapabilities {
        has_mtp: true, has_rmvf_table: true, requires_single_slot: false, supports_tq4_kv: true,
    };

    // 1. MTP active (spec_k=2) forbids TQ4 KV even when supports_tq4_kv=true; other 5 knobs apply.
    let mut cfg = ServeConfig::default();
    let applied = apply_tuned_serve_knobs(&mut cfg, &knobs, ExplicitServeFlags::default(), all_caps);
    assert_eq!(applied, vec!["spec_k=2", "slots=4", "prefill_chunk=512", "profile=code", "pruned_draft_head=auto"]);
    assert_eq!((cfg.mtp_draft_k, cfg.kv_config.quant, cfg.slots, cfg.prefill_chunk, cfg.profile, cfg.pruned_draft_head),
        (Some(2), None, 4, 512, ServeProfile::Code, PrunedDraftHeadMode::Auto));
    assert_eq!(
        format_applied_tune_profile_notice("qwen3", T1Thresholds::DEFAULT, &applied),
        "serve: applied tune_profile.json (arch=qwen3; t1=default; serve_knobs: spec_k=2, slots=4, prefill_chunk=512, profile=code, pruned_draft_head=auto)"
    );

    // 2. Non-MTP model skips spec_k & pruned_draft_head, applies TQ4 when supported, skips when MLA/unsupported.
    let mut cfg_dense = ServeConfig::default();
    let dense_caps = ServeModelCapabilities { has_mtp: false, ..all_caps };
    let app_dense = apply_tuned_serve_knobs(&mut cfg_dense, &knobs, ExplicitServeFlags::default(), dense_caps);
    assert_eq!(app_dense, vec!["kv_quant=tq4", "slots=4", "prefill_chunk=512", "profile=code"]);
    assert_eq!(cfg_dense.kv_config.quant, Some(KvQuant::Tq4));
    let mut cfg_mla = ServeConfig::default();
    let mla_caps = ServeModelCapabilities { has_mtp: false, supports_tq4_kv: false, ..all_caps };
    assert_eq!(apply_tuned_serve_knobs(&mut cfg_mla, &knobs, ExplicitServeFlags::default(), mla_caps),
        vec!["slots=4", "prefill_chunk=512", "profile=code"]);

    // 3. Explicit CLI flags, --low-mem, --slots auto, --embeddings, --draft-model, and caps all win.
    let mut cfg_cli = ServeConfig {
        slots: 1, prefill_chunk: 1024, profile: ServeProfile::Desktop, mtp_draft_k: Some(1),
        pruned_draft_head: PrunedDraftHeadMode::Blocks256, ..ServeConfig::default()
    };
    let all_exp = ExplicitServeFlags {
        mtp: true, kv_quant: true, kv_dtype: false, slots: true, slots_auto: false,
        prefill_chunk: true, profile: true, pruned_draft_head: true, low_mem: false, draft_model: false,
    };
    assert!(apply_tuned_serve_knobs(&mut cfg_cli, &knobs, all_exp, all_caps).is_empty());
    assert_eq!((cfg_cli.slots, cfg_cli.prefill_chunk, cfg_cli.profile, cfg_cli.mtp_draft_k, cfg_cli.pruned_draft_head),
        (1, 1024, ServeProfile::Desktop, Some(1), PrunedDraftHeadMode::Blocks256));

    let mut cfg_low = ServeConfig { prefill_chunk: 512, ..ServeConfig::default() };
    let app_low = apply_tuned_serve_knobs(
        &mut cfg_low, &knobs, ExplicitServeFlags { low_mem: true, ..Default::default() }, dense_caps,
    );
    assert_eq!(app_low, vec!["profile=code"]);
    assert_eq!((cfg_low.kv_config.quant, cfg_low.slots, cfg_low.prefill_chunk), (None, 2, 512));

    let mut cfg_auto = ServeConfig::default();
    let app_auto = apply_tuned_serve_knobs(
        &mut cfg_auto, &knobs, ExplicitServeFlags { slots_auto: true, ..Default::default() }, dense_caps,
    );
    assert_eq!(app_auto, vec!["kv_quant=tq4", "prefill_chunk=512", "profile=code"]);
    assert_eq!(cfg_auto.slots, 2);

    let mut cfg_emb = ServeConfig { embeddings_only: true, ..ServeConfig::default() };
    assert!(apply_tuned_serve_knobs(&mut cfg_emb, &knobs, ExplicitServeFlags::default(), all_caps).is_empty());
    let custom_t1 = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
    assert_eq!(format_applied_tune_profile_notice("glm5", custom_t1, &[]),
        "serve: applied tune_profile.json (arch=glm5; t1=custom; serve_knobs: none)");

    // 4. Gemma 4 single-slot gate, missing RMVF table gate, and explicit TQ4 vs tuned MTP.
    let mut cfg_g4 = ServeConfig::default();
    let g4_caps = ServeModelCapabilities { has_mtp: true, has_rmvf_table: false, requires_single_slot: true, supports_tq4_kv: true };
    let app_g4 = apply_tuned_serve_knobs(&mut cfg_g4, &knobs, ExplicitServeFlags::default(), g4_caps);
    assert_eq!(app_g4, vec!["spec_k=2", "prefill_chunk=512", "profile=code"]);
    assert_eq!((cfg_g4.slots, cfg_g4.pruned_draft_head), (2, PrunedDraftHeadMode::Off));
    let mut cfg_tq4 = ServeConfig::default();
    cfg_tq4.kv_config.quant = Some(KvQuant::Tq4);
    let app_tq4 = apply_tuned_serve_knobs(&mut cfg_tq4, &knobs, ExplicitServeFlags { kv_quant: true, ..Default::default() }, all_caps);
    assert!(!app_tq4.iter().any(|s| s.starts_with("spec_k=")));
    assert!(!app_tq4.iter().any(|s| s.starts_with("pruned_draft_head=")));
    assert_eq!(cfg_tq4.mtp_draft_k, None);
    assert_eq!(cfg_tq4.pruned_draft_head, PrunedDraftHeadMode::Off);
}

#[test]
fn explicit_kv_dtype_blocks_tuned_kv_quant() {
    use super::{ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs};
    use crate::Dtype;
    use crate::kvcache::KvQuant;
    use crate::preflight::autotune::{KvChoice, TunedServeKnobs};
    use crate::serve::ServeConfig;

    let explicit = ExplicitServeFlags { kv_dtype: true, ..Default::default() };
    let caps = ServeModelCapabilities { supports_tq4_kv: true, ..Default::default() };
    for (choice, original_quant) in [(KvChoice::Tq4, None), (KvChoice::F16, Some(KvQuant::Q8))] {
        let mut cfg = ServeConfig::default();
        cfg.kv_config.store_dtype = Some(Dtype::F32);
        cfg.kv_config.quant = original_quant;
        let knobs = TunedServeKnobs { kv_quant: Some(choice), ..Default::default() };
        assert!(apply_tuned_serve_knobs(&mut cfg, &knobs, explicit, caps).is_empty());
        assert_eq!(cfg.kv_config.quant, original_quant);
        assert_eq!(cfg.kv_config.store_dtype, Some(Dtype::F32));
    }
}

#[test]
fn context_shift_blocks_tuned_tq4() {
    use super::{ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs};
    use crate::preflight::autotune::{KvChoice, TunedServeKnobs};
    use crate::serve::ServeConfig;

    let mut cfg = ServeConfig::default();
    cfg.persist.context_shift = true;
    let knobs = TunedServeKnobs { kv_quant: Some(KvChoice::Tq4), ..Default::default() };
    let caps = ServeModelCapabilities { supports_tq4_kv: true, ..Default::default() };
    assert!(apply_tuned_serve_knobs(&mut cfg, &knobs, ExplicitServeFlags::default(), caps).is_empty());
    assert_eq!(cfg.kv_config.quant, None);
}

#[test]
fn paged_kv_blocks_tuned_flash_attn() {
    use super::{
        ExplicitServeFlags, apply_resolved_serve_tune_profile, supports_flash_attention,
    };
    use crate::nn::{Config, Embedding, Linear, LlamaModel, RmsNorm};
    use crate::preflight::autotune::{AppliedServeTuneEntry, TunedServeKnobs};
    use crate::serve::ServeConfig;
    use crate::serve::paged::validate_paged_kv_config;
    use crate::{Array, AttnImpl, Device, Dtype, ExecMode, MatmulImpl, T1Thresholds};
    use std::path::Path;

    let weight = Array::from_slice(&[0.0f32], &[1, 1], Device::Cpu).unwrap().try_astype(Dtype::F16).unwrap();
    let mut model = LlamaModel {
        config: Config {
            hidden_size: 256, num_layers: 1, num_heads: 4, num_kv_heads: 2, head_dim: 64,
            intermediate_size: 1, vocab_size: 1, rms_norm_eps: 1e-5, rope_theta: 1e4,
            rope_scaling: crate::rope::Scaling::None, tie_word_embeddings: Some(true),
            quantization: None, moe: None, hybrid: None, language_model_prefix: false,
            layer_attn: None, attn_temp_scale: None, sliding_window: None,
        },
        embed: Embedding::device(Linear::Dense { w: weight.clone(), bias: None }, false),
        layers: Vec::new(), norm: RmsNorm::new(weight, 1e-5), lm_head: None,
        device: Device::Gpu, adapter: None, attn_impl: AttnImpl::Exact,
        matmul_impl: MatmulImpl::Exact, exec_mode: ExecMode::Fast, install_in_progress: false,
        steer: None, decoder_prefix: "model.".into(), lm_head_prefix: "lm_head".into(),
        qwen4: None, llama4: None, inkling2: None, muse: None, gemma4: None, deepseek2: None,
        glm5: None, gpt_oss: None, nemotron_h: None, nemochonk: None, nanbeige: None,
        deepseek41: None, f32_residual: false, checkpoint_every: 0, checkpoint_mask: None, sac_enabled: false, sac_family: None, media: None,
        sampling_arch: None, source_dir: None, max_position_embeddings: None,
        pooling_type: None, w0_identity: None, wsp_mutated: false, wsp_patch_digest: None,
        wsp_edit_epoch: 0,
    };
    let mut cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    let orig_slots = cfg.slots;
    assert!(
        supports_flash_attention(&model, &crate::kvcache::resolve_kv_config(&model, cfg.kv_config).0),
        "test fixture must admit flash attention so the paged_kv guard is genuinely exercised"
    );

    let custom_t1 = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
    let entry = AppliedServeTuneEntry {
        t1_thresholds: custom_t1,
        serve_knobs: Some(TunedServeKnobs {
            attn: Some(AttnImpl::Flash),
            slots: Some(8),
            ..Default::default()
        }),
        notice: None,
        applied: true,
        bypassed: false,
    };
    let notice = apply_resolved_serve_tune_profile(
        entry.clone(),
        Path::new("/nonexistent/model.gguf"),
        &mut model,
        &mut cfg,
        ExplicitServeFlags::default(),
    )
    .expect("applied tune profile must emit provenance notice");

    assert_eq!(model.attn_impl, AttnImpl::Exact);
    assert_eq!(cfg.slots, orig_slots);
    assert_eq!(cfg.t1_thresholds, custom_t1);
    assert!(notice.contains("t1=custom"), "expected custom t1 in notice: {notice}");
    assert!(notice.ends_with("serve_knobs: none)"), "expected serve_knobs: none in notice: {notice}");
    assert!(
        validate_paged_kv_config(&cfg, model.attn_impl, model.exec_mode, model.device, false, false, false).is_ok()
    );

    // Positive control: without paged_kv, the same entry applies both slots and flash attn.
    let mut cfg_contig = ServeConfig::default();
    let notice_contig = apply_resolved_serve_tune_profile(
        entry,
        Path::new("/nonexistent/model.gguf"),
        &mut model,
        &mut cfg_contig,
        ExplicitServeFlags::default(),
    )
    .expect("applied tune profile must emit provenance notice");
    assert_eq!(model.attn_impl, AttnImpl::Flash);
    assert_eq!(cfg_contig.slots, 8);
    assert!(notice_contig.contains("attn=flash"), "{notice_contig}");
}

#[test]
fn resolve_router_attn_and_windowed_auto_kv_normalization() {
    use super::{resolve_attn_for_model, resolve_router_attn};
    use crate::kvcache::{KvCacheConfig, KvQuant};
    use crate::nn::{Config, Embedding, Linear, LlamaModel, RmsNorm};
    use crate::serve::ServeConfig;
    use crate::serve::config::ExplicitServeOverrides;
    use crate::{Array, AttnImpl, Device, Dtype, ExecMode, MatmulImpl};

    let weight = Array::from_slice(&[0.0f32], &[1, 1], Device::Cpu).unwrap().try_astype(Dtype::F16).unwrap();
    let mut model = LlamaModel {
        config: Config {
            hidden_size: 256, num_layers: 1, num_heads: 4, num_kv_heads: 2, head_dim: 64,
            intermediate_size: 1, vocab_size: 1, rms_norm_eps: 1e-5, rope_theta: 1e4,
            rope_scaling: crate::rope::Scaling::None, tie_word_embeddings: Some(true),
            quantization: None, moe: None, hybrid: None, language_model_prefix: false,
            layer_attn: None, attn_temp_scale: None, sliding_window: None,
        },
        embed: Embedding::device(Linear::Dense { w: weight.clone(), bias: None }, false),
        layers: Vec::new(), norm: RmsNorm::new(weight, 1e-5), lm_head: None,
        device: Device::Gpu, adapter: None, attn_impl: AttnImpl::Exact,
        matmul_impl: MatmulImpl::Exact, exec_mode: ExecMode::Fast, install_in_progress: false,
        steer: None, decoder_prefix: "model.".into(), lm_head_prefix: "lm_head".into(),
        qwen4: None, llama4: None, inkling2: None, muse: None, gemma4: None, deepseek2: None,
        glm5: None, gpt_oss: None, nemotron_h: None, nemochonk: None, nanbeige: None,
        deepseek41: None, f32_residual: false, checkpoint_every: 0, checkpoint_mask: None, sac_enabled: false, sac_family: None, media: None,
        sampling_arch: None, source_dir: None, max_position_embeddings: None,
        pooling_type: None, w0_identity: None, wsp_mutated: false, wsp_patch_digest: None,
        wsp_edit_epoch: 0,
    };

    // Omitted / "auto" in models.json (requested=Exact, ATTN unset): Fast -> Flash (including
    // paged_kv when head_dim <= 512), Exact or head_dim > 512 -> Exact.
    let mut cfg = ServeConfig::default();
    assert_eq!(resolve_router_attn(&model, AttnImpl::Exact, &cfg), AttnImpl::Flash);
    cfg.paged_kv = true;
    assert_eq!(resolve_router_attn(&model, AttnImpl::Exact, &cfg), AttnImpl::Flash);
    model.config.head_dim = 576;
    assert_eq!(resolve_router_attn(&model, AttnImpl::Exact, &cfg), AttnImpl::Exact);
    model.config.head_dim = 64;
    model.exec_mode = ExecMode::Exact;
    assert_eq!(resolve_router_attn(&model, AttnImpl::Exact, &cfg), AttnImpl::Exact);
    cfg.paged_kv = false;
    assert_eq!(resolve_router_attn(&model, AttnImpl::Exact, &cfg), AttnImpl::Exact);

    // Explicit ATTN override stays fail-closed (preserves requested even under unsupported KV/Exact).
    model.exec_mode = ExecMode::Fast;
    cfg.kv_config.quant = Some(KvQuant::Q4);
    assert_eq!(resolve_router_attn(&model, AttnImpl::Flash, &cfg), AttnImpl::Exact);
    cfg.explicit_tune_overrides.insert(ExplicitServeOverrides::ATTN);
    assert_eq!(resolve_router_attn(&model, AttnImpl::Flash, &cfg), AttnImpl::Flash);
    assert_eq!(resolve_router_attn(&model, AttnImpl::Exact, &cfg), AttnImpl::Exact);

    // Windowed `--kv-quant auto` normalizes to unquantized before Flash check, keeping Flash in Fast.
    let win_auto = KvCacheConfig { window: Some(1024), quant: Some(KvQuant::Auto), ..Default::default() };
    assert_eq!(resolve_attn_for_model(None, ExecMode::Fast, &model, &win_auto), AttnImpl::Flash);
    assert_eq!(resolve_attn_for_model(None, ExecMode::Exact, &model, &win_auto), AttnImpl::Exact);
}
