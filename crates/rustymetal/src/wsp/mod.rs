//! Weight-space patching (WSP): loop detection, contrastive rollout mining, T0 acceptance guards,
//! T0 `f64` differential localization, surgical `EditOp` rounding, and lifetime-free transactional
//! [`WeightEditSession`].
//!
//! All T0 host `f64` primitives use plain IEEE-754 `+ - * /` and owned
//! `reference::ops::sqrt_f64` / `reference::rope::{exp_f64, ln_f64}` (zero platform libm, zero FMA).

pub mod atomic_io;
pub mod cov;
pub mod cov_build;
mod detach;
pub mod discover;
pub mod discover_format;
mod discover_pass;
mod discover_svd;
pub mod edit_bundle;
pub mod encoder;
pub mod gguf_export;
pub mod guards;
pub mod identity;
pub mod locate;
mod locate_ext;
mod locate_multi;
pub mod loop_detect;
pub mod low_rank;
pub mod lowrank_mount;
pub mod miner;
pub mod mutate;
pub mod nullspace;
pub mod ops;
pub mod patch;
pub mod path1;
pub mod prelude;
pub mod prelude_exec;
mod prelude_glm5;
pub mod report;
mod report_replay;
mod report_v3;
pub mod session;
pub mod state;
mod state_ext;
pub mod stream_ring;
pub mod verify_quant;
mod tune_loop;
mod tune_loop_budget;
mod tune_loop_checkpoint;
mod tune_loop_inputs;
mod tune_loop_pass;
mod tune_loop_quant;
mod tune_loop_trace;
#[doc(hidden)]
pub use tune_loop::run_streaming_tune_loop_with_hooks;
pub use tune_loop::{TuneLoopCandidate, TuneLoopOpts, TuneLoopReport, run_streaming_tune_loop, run_streaming_tune_loop_observed};

pub use atomic_io::{
    MAX_WSP_JSON_BYTES, check_write_destination, read_bounded_file, read_bounded_utf8,
    write_atomic_file,
};
pub use edit_bundle::{
    EditBundle, EditBundleEntry, EditBundlePatchReport, EditModule, EditRegionScale, ExportDtype,
    ExportEditsOpts, ExportFormat, ExportSummary, Mxfp8FeedbackAudit, Mxfp8FeedbackOpts,
    PatchEditBundleOpts, PatchedTensorReport, SafeTargetClass, check_safe_edit_target,
    classify_edit_target, export_edits_to_adapter, format_patch_manifest_json,
    format_patch_report_json, parse_edit_bundle_safetensors,
    patch_safetensors_dir_from_edit_bundle, save_edit_bundle_safetensors,
    save_edit_bundle_safetensors_with_dtype,
};
pub use encoder::{
    EncoderEditSession, EncoderLayerProbe, check_encoder_wsp_supported,
    detach_mapped_float_encoder_targets, probe_encoder_layer_exact, save_patched_encoder_gguf_cow,
};
pub use identity::{W0Identity, WSP_EXPORT_METADATA_KEY};
pub use discover::{
    DISCOVER_MOE_CHUNK_TOKENS, DiscoverOpts, DiscoverReport, run_streaming_discover_dir,
    run_streaming_discover_dir_with_final_hidden,
};
pub use discover_format::{
    DEFAULT_DISCOVER_MAX_RANK, DEFAULT_DISCOVER_RANK, DiscoverRegion, LOWRANK_EDIT_FORMAT_VERSION,
    LowRankEditMetadata, LowRankEditTarget, LowRankEditV1, MAX_DISCOVER_ACCUM_BYTES,
    load_lowrank_edit_v1, load_lowrank_edit_v1_from_bytes, read_lowrank_edit_bytes,
    save_lowrank_edit_v1_atomic,
};
pub use prelude::{
    PRELUDE_EXEC_MODE, PRELUDE_FORMAT_VERSION, PreludeBundle, PreludeMetadata, PreludeModelSpec,
    load_prelude, parse_prelude_metadata, save_prelude_atomic,
};
pub use prelude_exec::{
    CachePreludeOpts, CachePreludeReport, read_prompts_jsonl, run_model_prelude_exact,
    run_streaming_prelude_dir, tokenize_prelude_batch,
};
pub use stream_ring::{
    CatalogTensor, LayerLoadPlan, PlannedSlotTensor, RING_SLOTS, RingLease, SLOT_TENSOR_ALIGN,
    ShardCatalog, StreamRing, StreamRingConfig, check_slot_buffer_limit, check_stream_preflight,
    truncated_read_error, try_enable_wsp_nocache,
};
pub use lowrank_mount::{
    WSP_LOWRANK_GGUF_NOTE, WSP_LOWRANK_NON_GLM5_ERR, apply_draft_target_patch, build_lowrank_overlay_from_edit,
    format_lowrank_cache_tag, load_lowrank_edit_overlay, stream_file_sha256_bytes,
};
pub use patch::{
    ResolvedWspScales, WSP_ALLOW_ROUTED_LOWRANK_ERR, WSP_LOWRANK_INPLACE_REFUSED_ERR,
    WSP_LOWRANK_LORA_MUTEX_ERR, WSP_PATCH_SAVE_MERGED_ERR, WSP_PATCH_SESSION_MUTEX_ERR,
    WSP_PATCH_UNSUPPORTED_MODEL_ERR, WSP_SCALES_REQUIRE_PATCH_CLI_ERR,
    WSP_SCALES_REQUIRE_SAFETENSORS_ERR, WspPatchKind, WspPatchReport, WspScaleArgs,
    apply_wsp_patch_file, apply_wsp_patch_file_with_opts, apply_wsp_patch_file_with_routed_experts,
    apply_wsp_patch_file_with_scale, apply_wsp_patch_str, apply_wsp_patch_str_with_routed_experts,
    apply_wsp_routed_experts_only_patch, check_wsp_patch_model_path, check_wsp_patch_path,
    check_wsp_patch_path_with_plan, parse_wsp_scale_f64, validate_wsp_patch_and_scales,
};
pub use report::{canonical_ops_digest, canonical_patch_digest};
pub use state::{
    DIRTY_MODEL_LOAD_ERR, MISSING_W0_IDENTITY_ERR, ParsedSessionState, SESSION_JSON_FORMAT,
    SESSION_SCHEMA_VERSION,
};

pub use gguf_export::{CowGgufExportSummary, save_patched_gguf_cow};
pub use guards::{
    DEFAULT_MAX_KL, DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE,
    DEFAULT_MAX_ROUTER_D_JS_NATS, DEFAULT_MAX_ROUTER_TV, DEFAULT_MIN_ROUTER_JACCARD,
    GuardConfig, GuardForwardCost, GuardReport, KlGuardReport, LoopRateGuardReport, NllDriftStats,
    PplGuardReport, RouterDriftConfig, RouterDriftStats, base_nll_drift_from_slices_t0,
    base_nll_drift_t0, check_kl_guard_t0, check_loop_rate_guard, check_ppl_guard_t0,
    evaluate_guards, kl_divergence_logits_t0, moe_router_drift_t0, ppl_chunk_forward_count,
    ppl_from_mean_nll_t0,
};
pub use locate::{
    ColumnScore, HeadScore, MoePassSlotInput, PassSlotInput, locate_attention_heads,
    locate_columns_differential_t0, locate_columns_multipass_t0, locate_down_proj_columns,
    locate_down_proj_columns_looped, locate_expert_columns_differential_t0,
    locate_moe_expert_columns, locate_moe_expert_columns_looped, locate_qwen4_attention_heads, locate_qwen4_expert_columns, unconditional_moe_mean_act_t0,
};
pub use locate_ext::{
    locate_attention_heads_differential, locate_attention_heads_differential_t0,
    mean_attention_o_input_t0, mean_shared_expert_act_t0,
};
pub use locate_multi::{
    CANONICAL_DOMAIN_BUCKETS, DEFAULT_MIN_DOMAIN_CONSISTENCY, DownProjScoringCache,
    MultiRecordColumnScorer, canonical_domain_bucket_index, score_columns_multipass_raw_t0,
    score_moe_record_looped_t0, select_round_robin_bucket_indices, validate_domain_buckets,
};
pub use loop_detect::{LoopConfig, LoopReport, detect_loop};
pub use miner::{
    ContrastiveSpans, MineConfig, Rollout, RolloutQueries, TokenSpan, mine_contrastive_spans,
    span_text, span_tokens,
};
pub use cov::{
    ALGO_DENSE_MM32, ALGO_MOE_F64, COV_JSON_FORMAT, COV_MAGIC, COV_MAX_DIM, COV_MAX_HEADER_BYTES,
    COV_MICROBATCH_TOKENS, COV_TILE_BYTES, COV_TILE_NB, COV_VERSION, CovCacheReader, CovEntryMeta,
    CovHeader, CovStreamingWriter, checked_num_tiles, cov_corpus_sha256, packed_gram_trace_t0,
};
pub use cov_build::{
    CovBuildConfig, CovBuildReport, CovTargetMode, WSP_COV_STRIP_CANDIDATES,
    accumulate_dense_gram_strip_t2, accumulate_moe_gram_t0, build_cov_cache,
    resolve_cov_layer_chunk, select_wsp_cov_strip_rows,
};
pub use low_rank::{
    MAX_COMMITTED_KEYS_PER_TARGET, MAX_LOW_RANK, decode_f64_hex, encode_f64_hex,
    ple_identity_of_model, resolve_ple_table,
};
pub use mutate::{
    MAX_CONTIGUOUS_STAGE_BYTES, MAX_UNDO_SLICE_BYTES, check_write_slice_offset,
    check_wsp_supported, detach_mapped_float_wsp_targets, detach_mapped_float_wsp_targets_for,
    has_any_float_moe_target, has_any_float_wsp_target, maybe_cap_wsp_metal_pool,
    metal_wired_headroom_bytes, set_write_slice_post_submit_fail_for_test,
    set_write_slice_test_hook_for_test,
};
pub use nullspace::{
    DEFAULT_NULL_LAMBDA, DEFAULT_PREV_LAMBDA, DEFAULT_RIDGE_LAMBDA, KvAxiomRecord, LowRankFactors,
    NullSpaceHyperparams, check_predown_axiom_supported, extract_principal_submatrix_t0,
    parse_kv_axioms_jsonl, prepare_and_factor_c0_t0, regime1_pullback_dir_t0, solve_regime1_t0,
    solve_regime2_woodbury_t0,
};
pub use path1::{
    DEFAULT_IGD_WARN_THRESHOLD, ExpertSpecificity, ImplantDeltaSplit, PROBE_DEPTH_JSON_FORMAT,
    ProbeDepthLayerEntry, ProbeDepthReport, SPECIFICITY_EPS, compute_expert_specificity_t0,
    default_probe_depth_layers, default_unlearn_layer_range, distribute_implant_delta_t0,
    parse_unlearn_layer_range, probe_depth_t0, score_expert_specificity_t0,
    select_uncollided_ple_rows_t0,
};
pub use ops::{
    ColumnTarget, EditOp, ExpertTarget, NORM_PRESERVE_MAX_RATIO, TargetKey, dot_f64, norm_f64,
    normalize_f64,
};
pub use session::{AppliedEdit, DEFAULT_COLLINEARITY_FLOOR, TensorTarget, WeightEditSession};
pub use verify_quant::{
    ActEditSnrAccum, ColumnQuantAudit, ColumnQuantPowerAudit, DEFAULT_MIN_ACT_SNR_DB,
    Gemma4Variant, QuantAuditSummary, dequantize_gguf_column_3d_t0, gemma4_model_turn_prefix,
    ggml_to_ref_format, gguf_row_strides, imatrix_column_weight_t0, is_gemma4_rmsnorm_weight,
    power_ratio_to_db_t0, read_float_gguf_column_streaming, read_gguf_column_streaming,
    read_safetensors_column_streaming, should_mmap_gemma4_text_tensor, summarize_column_audits_t0,
    verify_column_edit_snr_t0, verify_column_edit_snr_with_power_t0,
};

/// Exact WSP activation capture, including Qwen4's cacheless routed FFN.
pub fn probe_mlp_activations(
    model: &crate::nn::LlamaModel, tokens: &[u32], layers: &[usize], positions: Option<&[usize]>, chunk: usize,
) -> crate::Result<Vec<crate::steer::MlpActivationTap>> {
    if model.qwen4.is_some() {
        crate::qwen4::probe_mlp_activations(model, tokens, layers, positions, chunk)
    } else {
        model.mlp_activations_at(tokens, layers, positions, chunk)
    }
}

/// Exact WSP post-block residual readout.
pub fn probe_hidden_states(
    model: &crate::nn::LlamaModel, tokens: &[u32], layers: &[usize],
) -> crate::Result<Vec<crate::Array>> {
    if model.qwen4.is_some() {
        crate::qwen4::probe_hidden_states(model, tokens, layers, None)
    } else {
        model.hidden_states_at_exact(tokens, layers)
    }
}
