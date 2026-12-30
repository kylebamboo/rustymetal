//! Live model-backed lever evaluator for `rustymetal tune --model <path>`.
//!
//! Uses a fixed tokenized code/prose panel with per-triplet nonce cold prefixes, resets KV
//! caches and Metal buffer pool (`rustymetal::alloc::clear_cache()`) between arms, enforces
//! the 1-second wired/`phys_footprint`/Metal allocation watchdog, and checks first greedy
//! divergence (`<= 0.025` nat T0 `f64`), zero shingle loops, and 3-depth passkey recall.

mod decode;

use super::candidates::decode_primary;
use super::gates::{
    MemoryWatchdog, PASSKEY_DEPTHS, WatchdogLimits, build_passkey_prompt,
    check_greedy_divergence, check_passkey_3depth, check_shingle_loop,
};
use super::stats::{ArmMetrics, EnvSnapshot, TripletSample};
use super::{LeverEvaluator, TuneConfig};
use rustymetal::gguf::{Gguf, GgufLoadOptions};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, resolve_kv_config};
use rustymetal::mtp::{PrunedDraftHead, PrunedDraftHeadMode};
use rustymetal::nn::LlamaModel;
use rustymetal::offload::OffloadOptions;
use rustymetal::preflight::{self, Facts};
use rustymetal::preflight::autotune::{
    KnobSolveRequest, KvChoice, ModelByteInventory, ServeProfile, SolvedKnobs,
    autotune_memory_budget, solve_knobs,
};
use rustymetal::serve::profile::supports_flash_attention;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, Dtype, ExecMode, T1ThresholdsGuard};
use std::path::Path;
use std::time::Instant;

const PANEL_TEXT: &str = "\
fn binary_search(xs: &[i32], target: i32) -> Option<usize> {\n\
    let (mut lo, mut hi) = (0usize, xs.len());\n\
    while lo < hi {\n\
        let mid = lo + (hi - lo) / 2;\n\
        if xs[mid] < target { lo = mid + 1; } else { hi = mid; }\n\
    }\n\
    (lo < xs.len() && xs[lo] == target).then_some(lo)\n\
}\n\
Summarize the loop invariant and termination bound in two concise sentences:\n";

const QUALITY_STEPS: usize = 32;
const PASSKEY_MAX_TOKENS: usize = 24;
const PASSKEY_NOTES: usize = 18;

/// Target prompt lengths for the multi-length panel:
/// - `micro` (6 tok): exercises GGUF `t1_gemm_min_m` QMV vs GEMM boundary (`M ∈ 5..=7`, `T1_GGUF_QMV_MAX_M = 7`)
/// - `short` (12 tok): exercises dense float `t1_gemm_min_m ∈ {5, 8, 12, 16}`
/// - `medium` (40 tok): exercises `t1_gemm_mm64_min_m` & `t1_gguf_act_mm64_min_rows ∈ {24, 32, 48, 64}`
/// - `long` (up to 2560 tok): crosses 2048-token SWA, DSA, and prefill chunk boundaries.
/// - `deep` (up to 8192 tok): samples long-context decode.
pub const PANEL_MICRO_TOKS: usize = 6;
pub const PANEL_SHORT_TOKS: usize = 12;
pub const PANEL_MEDIUM_TOKS: usize = 40;
pub const PANEL_LONG_TOKS: usize = 2560;
const PANEL_DEEP_TOKS: usize = 8192;

/// Matched code/prose probes with per-triplet cold nonce prefixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiLengthPanel {
    pub micro: Vec<u32>,
    pub short: Vec<u32>,
    pub medium: Vec<u32>,
    pub long: Vec<u32>,
    pub deep: Option<Vec<u32>>,
}

/// Build a deterministic panel with optional deep context and space for verified decode.
pub fn build_multi_length_panel(
    base_tokens: &[u32],
    nonce_tokens: &[u32],
    ctx_len: usize,
    decode_steps: usize,
    vocab_size: usize,
    long_ctx: bool,
) -> MultiLengthPanel {
    let v_mod = vocab_size.max(2) as u32;
    let fallback_tok = |i: usize| -> u32 {
        (1 + ((i as u32).wrapping_mul(7919) % (v_mod - 1).max(1))) % v_mod
    };
    let make_len = |target: usize| -> Vec<u32> {
        let nonce_take = nonce_tokens.len().min(target / 3);
        let mut out = Vec::with_capacity(target);
        out.extend_from_slice(&nonce_tokens[..nonce_take]);
        let mut idx = 0usize;
        while out.len() < target {
            if !base_tokens.is_empty() {
                out.push(base_tokens[idx % base_tokens.len()]);
            } else {
                out.push(fallback_tok(idx));
            }
            idx += 1;
        }
        out
    };
    let max_long = ctx_len.saturating_sub(decode_steps.saturating_add(8));
    let long_target = PANEL_LONG_TOKS.min(max_long);
    let deep_target = PANEL_DEEP_TOKS.min(max_long);
    MultiLengthPanel {
        micro: make_len(PANEL_MICRO_TOKS.min(max_long)),
        short: make_len(PANEL_SHORT_TOKS.min(max_long)),
        medium: make_len(PANEL_MEDIUM_TOKS.min(max_long)),
        long: make_len(long_target),
        deep: ((long_ctx || ctx_len >= 16384) && deep_target > long_target)
            .then(|| make_len(deep_target)),
    }
}

/// Returns `true` when `model_path` points to a `.gguf` file (case-insensitive).
pub fn is_gguf_model_path(model_path: &Path) -> bool {
    model_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Header-only roofline seed computed before loading model weights.
pub struct RooflineSeed {
    pub inventory: ModelByteInventory,
    pub solved: Option<SolvedKnobs>,
    pub has_rmvf_table: bool,
    pub watchdog_limits: WatchdogLimits,
}

/// Inspect `model_path` strictly header-only to seed initial knobs and watchdog ceilings.
pub fn compute_roofline_seed(
    model_path: &Path,
    facts: &Facts,
    ctx_len: usize,
    allow_battery: bool,
) -> Result<RooflineSeed, String> {
    let inventory = ModelByteInventory::from_path(model_path)
        .map_err(|e| format!("tune: header inventory failed for {}: {e}", model_path.display()))?;
    let req = KnobSolveRequest {
        target_slots: 2,
        target_ctx: ctx_len.max(64),
        spec_k: inventory.arch_caps.default_mtp_k,
        uses_mtp_or_draft: inventory.has_mtp,
        tq4_supported: inventory.arch_caps.kv_quant_cap.supports_tq4(),
        ..KnobSolveRequest::default()
    };
    let solved = solve_knobs(&inventory, facts, &req).ok();
    let has_rmvf_table = rustymetal::mtp::default_pruned_head_table_path(Some(model_path)).is_file();
    let mem_budget = autotune_memory_budget(facts);
    let wired_limit = facts.effective_wired_limit();
    let watchdog_limits = WatchdogLimits {
        metal_alloc_limit_bytes: wired_limit.or(mem_budget),
        phys_footprint_limit_bytes: mem_budget,
        wired_limit_bytes: wired_limit,
        allow_battery,
    };
    Ok(RooflineSeed { inventory, solved, has_rmvf_table, watchdog_limits })
}

/// Live model-backed evaluator implementing [`LeverEvaluator`] for `rustymetal tune`.
pub struct LiveModelEvaluator {
    model: LlamaModel,
    tok: Tokenizer,
    ctx_len: usize,
    decode_steps: usize,
    metric_profile: ServeProfile,
    panel_tokens: Vec<u32>,
    watchdog_limits: WatchdogLimits,
    model_path: std::path::PathBuf,
    long_ctx: bool,
}

impl LiveModelEvaluator {
    pub fn load(
        model_path: &Path,
        ctx_len: usize,
        decode_steps: usize,
        metric_profile: ServeProfile,
        watchdog_limits: WatchdogLimits,
        initial: &mut TuneConfig,
        long_ctx: bool,
    ) -> Result<Self, String> {
        let offload = OffloadOptions::default();
        let (mut model, tok) = if is_gguf_model_path(model_path) {
            let g = Gguf::open_with_options(model_path, Device::Gpu, GgufLoadOptions::default(), &offload, None, None)
                .map_err(|e| format!("tune: failed opening GGUF {}: {e}", model_path.display()))?;
            let tok = Tokenizer::from_gguf(&g)
                .map_err(|e| format!("tune: failed loading GGUF tokenizer: {e}"))?;
            let model = g
                .load_model_with_offload(GgufLoadOptions::default(), &offload)
                .map_err(|e| format!("tune: failed loading GGUF model: {e}"))?;
            (model, tok)
        } else {
            let model = LlamaModel::load(model_path, Device::Gpu)
                .map_err(|e| format!("tune: failed loading model {}: {e}", model_path.display()))?;
            let tok = Tokenizer::from_file(model_path.join("tokenizer.json"))
                .map_err(|e| format!("tune: failed loading tokenizer {}: {e}", model_path.display()))?;
            (model, tok)
        };
        model.exec_mode = ExecMode::Fast;
        if supports_flash_attention(&model, &kv_config_for(&model, initial)) {
            model.attn_impl = AttnImpl::Flash;
            initial.serve.attn = "flash".into();
        }

        let mut panel_tokens = tok.encode(PANEL_TEXT, true).unwrap_or_default();
        if panel_tokens.len() < 32 {
            let v_mod = model.config.vocab_size.max(2) as u32;
            panel_tokens = (0..128)
                .map(|i| (1 + ((i as u32).wrapping_mul(7919) % (v_mod - 1).max(1))) % v_mod)
                .collect();
        }
        Ok(Self {
            model,
            tok,
            ctx_len: ctx_len.max(512),
            decode_steps: decode_steps.max(8),
            metric_profile,
            panel_tokens,
            watchdog_limits,
            model_path: model_path.into(),
            long_ctx,
        })
    }

    pub(super) fn calibrate_checkpoint(
        &self,
        mode: rustymetal::preflight::autotune::UnifiedProfileMode,
    ) -> rustymetal::Result<Option<rustymetal::preflight::autotune::UnifiedProfile>> {
        rustymetal::preflight::autotune::calibrate::calibrate_checkpoint(
            mode, &super::calibration::LiveCalibrationModel::new(&self.model), &self.panel_tokens,
        )
    }

    /// True when the loaded architecture requires single-slot serving (e.g., Gemma 4 PLE/shared-KV).
    pub fn requires_single_slot(&self) -> bool {
        self.model
            .gemma4
            .as_ref()
            .is_some_and(|g| g.config.has_ple_or_kv_sharing())
    }

    pub(super) fn refine_seed(&self, initial: &mut TuneConfig, bounds: &mut super::ModelKnobBounds) {
        let caps = self.model.arch_caps();
        bounds.supports_batched_decode = self.model.supports_batch_decode();
        bounds.is_moe = caps.ffn.has_moe;
        bounds.has_flash_splitk &= !matches!(
            caps.kv.cache_kind,
            rustymetal::nn::KvCacheKind::MlaLatent
                | rustymetal::nn::KvCacheKind::HybridMlaRecurrent
                | rustymetal::nn::KvCacheKind::SparseMqaRecurrent
        ) && (self.model.layers.iter().any(|layer| layer.attn().is_some())
            || self.model.qwen4.is_some()
            || self.model.gemma4.is_some()
            || self.model.muse.is_some()
            || self.model.inkling2.is_some()
            || self.model.llama4.is_some()
            || self.model.gpt_oss.is_some());
        let head = self.model.mtp_head();
        bounds.has_mtp = head.is_some();
        bounds.max_spec_k = head.map_or(0, rustymetal::mtp::MtpHeadRef::max_k);
        initial.serve.spec_k = initial.serve.spec_k.min(bounds.max_spec_k);
        let kv = kv_config_for(&self.model, initial);
        bounds.mtp_eval_wired = bounds.has_mtp
            && caps.spec.supports_spec_verify
            && kv.window.is_none()
            && !matches!(self.model.config.rope_scaling, rustymetal::rope::Scaling::Dynamic { .. });
        bounds.supports_flash = supports_flash_attention(&self.model, &kv);
        if !bounds.mtp_eval_wired || kv.quant.is_some_and(|q| q.is_tq4()) {
            initial.serve.spec_k = 0;
            initial.serve.pruned_draft_head = "off".into();
        }
        if self.requires_single_slot() {
            bounds.max_slots = 1;
            initial.serve.slots = 1;
        }
    }

    fn eff_slots(&self, cfg: &TuneConfig) -> usize {
        if self.requires_single_slot() { 1 } else { cfg.serve.slots.max(1) }
    }

    fn prepare_arm(&mut self, cfg: &TuneConfig) -> Result<(KvCacheConfig, T1ThresholdsGuard), String> {
        let thresholds = T1ThresholdsGuard::new(cfg.t1).map_err(|e| format!("tune: invalid T1 thresholds: {e}"))?;
        rustymetal::alloc::clear_cache();
        let kv = kv_config_for(&self.model, cfg);
        self.model.attn_impl = if cfg.serve.attn == "flash" && supports_flash_attention(&self.model, &kv) {
            AttnImpl::Flash
        } else {
            AttnImpl::Exact
        };
        Ok((kv, thresholds))
    }

    fn pruned_head(&self, cfg: &TuneConfig) -> Result<Option<PrunedDraftHead>, String> {
        if cfg.serve.spec_k == 0 {
            return Ok(None);
        }
        let mode = PrunedDraftHeadMode::parse(&cfg.serve.pruned_draft_head)
            .map_err(|e| format!("tune: {e}"))?;
        let (head, notice) = PrunedDraftHead::load_for_model(
            mode, None, Some(&self.model_path), &self.model, &self.tok,
        )
        .map_err(|e| format!("tune: {e}"))?;
        if let Some(notice) = notice {
            eprintln!("{notice}");
        }
        Ok(head)
    }

    fn nonce_panel(&self, nonce_id: u64) -> MultiLengthPanel {
        let nonce_txt = format!("[tune-nonce-{nonce_id:08x}]\n");
        let mut nonce_toks = self.tok.encode(&nonce_txt, false).unwrap_or_default();
        if nonce_toks.is_empty() {
            let v_mod = self.model.config.vocab_size.max(2) as u32;
            nonce_toks.push(((nonce_id as u32).wrapping_mul(2654435761) % (v_mod - 1).max(1)) + 1);
        }
        build_multi_length_panel(
            &self.panel_tokens,
            &nonce_toks,
            self.ctx_len,
            self.decode_steps,
            self.model.config.vocab_size,
            self.long_ctx,
        )
    }

    fn run_arm(&mut self, cfg: &TuneConfig, panel: &MultiLengthPanel) -> Result<ArmMetrics, String> {
        let (kv, _thresholds) = self.prepare_arm(cfg)?;
        let pruned = self.pruned_head(cfg)?;
        let decoder = decode::Decoder::new(&self.model, cfg.serve.spec_k, pruned.as_ref()).map_err(decode_error)?;
        let eff_slots = self.eff_slots(cfg);

        let t_pp = Instant::now();
        let mut pp_toks = 0;
        for prompt in [&panel.micro, &panel.short, &panel.medium] {
            let mut cache = self.model.new_cache_with(kv).map_err(|e| e.to_string())?;
            step_argmax(&self.model, prompt, &mut cache)?;
            pp_toks += prompt.len();
        }
        let mut slots = decoder.prefill_slots(&panel.long, kv, eff_slots).map_err(decode_error)?;
        pp_toks += panel.long.len() * eff_slots;
        let prefill_tps = pp_toks as f64 / t_pp.elapsed().as_secs_f64().max(1e-9);

        let t_dec = Instant::now();
        decoder.run(&mut slots, self.decode_steps, |_, _| {}).map_err(decode_error)?;
        let mut dec_sec = t_dec.elapsed().as_secs_f64();
        let mut dec_steps = self.decode_steps;
        drop(slots);
        if let Some(deep) = &panel.deep {
            let mut slots = decoder.prefill_slots(deep, kv, eff_slots).map_err(decode_error)?;
            let t_dec = Instant::now();
            decoder.run(&mut slots, self.decode_steps, |_, _| {}).map_err(decode_error)?;
            dec_sec += t_dec.elapsed().as_secs_f64();
            dec_steps += self.decode_steps;
        }
        rustymetal::alloc::clear_cache();
        let decode_tps = (dec_steps * eff_slots) as f64 / dec_sec.max(1e-9);
        let (primary, secondary) = if decode_primary(self.metric_profile) {
            (decode_tps, prefill_tps)
        } else {
            (prefill_tps, decode_tps)
        };
        Ok(ArmMetrics { primary, secondary })
    }

    fn run_greedy_rollout(&mut self, cfg: &TuneConfig, prompt: &[u32], steps: usize) -> Result<Vec<u32>, String> {
        let (kv, _thresholds) = self.prepare_arm(cfg)?;
        let pruned = self.pruned_head(cfg)?;
        let decoder = decode::Decoder::new(&self.model, cfg.serve.spec_k, pruned.as_ref()).map_err(decode_error)?;
        let mut slots = decoder.prefill_slots(prompt, kv, self.eff_slots(cfg)).map_err(decode_error)?;
        let mut out = Vec::with_capacity(steps);
        decoder.run(&mut slots, steps, |i, tok| {
            if i == 0 {
                out.push(tok);
            }
        }).map_err(decode_error)?;
        Ok(out)
    }

    fn eval_logits_for_prefix(&mut self, cfg: &TuneConfig, prefix: &[u32]) -> Result<Vec<f32>, String> {
        let (kv, _thresholds) = self.prepare_arm(cfg)?;
        let mut cache = self.model.new_cache_with(kv).map_err(|e| e.to_string())?;
        let logits = self
            .model
            .forward(prefix, &mut cache, true)
            .and_then(|l| l.try_astype(Dtype::F32))
            .and_then(|l| l.to_vec())
            .map_err(|e| format!("tune: divergence forward failed: {e}"))?;
        Ok(logits)
    }

    fn run_passkey_3depth(&mut self, cfg: &TuneConfig) -> Result<(), String> {
        let mut outputs: Vec<(usize, &str, String)> = Vec::with_capacity(PASSKEY_DEPTHS.len());
        for &(depth, needle) in &PASSKEY_DEPTHS {
            let prompt_txt = build_passkey_prompt(depth, needle, PASSKEY_NOTES);
            let prompt_ids = self
                .tok
                .encode(&prompt_txt, true)
                .map_err(|e| format!("tune: passkey encode failed: {e}"))?;
            if prompt_ids.len() + PASSKEY_MAX_TOKENS > self.ctx_len {
                return Err(format!(
                    "passkey prompt ({} tok) exceeds ctx_len {}",
                    prompt_ids.len(),
                    self.ctx_len
                ));
            }
            let gen_ids = self.run_greedy_rollout(cfg, &prompt_ids, PASSKEY_MAX_TOKENS)?;
            let decoded = self.tok.decode(&gen_ids, true).unwrap_or_default();
            outputs.push((depth, needle, decoded));
        }
        check_passkey_3depth(&outputs)
    }
}

impl LeverEvaluator for LiveModelEvaluator {
    fn check_lever_wired(&self, lever: &str) -> Result<(), String> {
        match lever {
            "spec_k" | "pruned_draft_head" if self.model.mtp_head().is_none() => {
                Err("tune: speculative arms require an inline MTP head".into())
            }
            _ => Ok(()),
        }
    }

    fn eval_aba(
        &mut self,
        baseline: &TuneConfig,
        candidate: &TuneConfig,
        n_triplets: usize,
        nonce_base: u64,
    ) -> Result<(Vec<TripletSample>, Option<String>), String> {
        let watchdog = MemoryWatchdog::start_live(self.watchdog_limits);
        let run_res = (|| -> Result<Vec<TripletSample>, String> {
            let mut triplets = Vec::with_capacity(n_triplets);
            for i in 0..n_triplets {
                let panel = self.nonce_panel(nonce_base.wrapping_add(i as u64));
                let env_start = EnvSnapshot::capture();
                let a1 = self.run_arm(baseline, &panel)?;
                let env_mid = EnvSnapshot::capture();
                let b = self.run_arm(candidate, &panel)?;
                let a2 = self.run_arm(baseline, &panel)?;
                let env_end = EnvSnapshot::capture();
                triplets.push(TripletSample { a1, b, a2, env_start, env_mid, env_end });
                if watchdog.current_violation().is_some() {
                    break;
                }
            }
            Ok(triplets)
        })();
        let wd_err = watchdog.stop().err();
        Ok((run_res?, wd_err))
    }

    fn eval_held_out(
        &mut self,
        baseline: &TuneConfig,
        candidate: &TuneConfig,
        n_held_out: usize,
        nonce_base: u64,
    ) -> Result<(Vec<TripletSample>, Option<String>), String> {
        let watchdog = MemoryWatchdog::start_live(self.watchdog_limits);
        let run_res = (|| -> Result<Vec<TripletSample>, String> {
            let mut held_out = Vec::with_capacity(n_held_out);
            for i in 0..n_held_out {
                let panel = self.nonce_panel(nonce_base.wrapping_add(10_000 + i as u64));
                let env_start = EnvSnapshot::capture();
                let a1 = self.run_arm(baseline, &panel)?;
                let env_mid = EnvSnapshot::capture();
                let b = self.run_arm(candidate, &panel)?;
                let a2 = self.run_arm(baseline, &panel)?;
                let env_end = EnvSnapshot::capture();
                held_out.push(TripletSample { a1, b, a2, env_start, env_mid, env_end });
                if watchdog.current_violation().is_some() {
                    break;
                }
            }
            Ok(held_out)
        })();
        let wd_err = watchdog.stop().err();
        Ok((run_res?, wd_err))
    }

    fn eval_quality_gates(
        &mut self,
        baseline: &TuneConfig,
        candidate: &TuneConfig,
        nonce_base: u64,
    ) -> Result<Option<(&'static str, String)>, String> {
        let watchdog = MemoryWatchdog::start_live(self.watchdog_limits);
        let gate_res = (|| -> Result<Option<(&'static str, String)>, String> {
            let q_prompt = self.nonce_panel(nonce_base.wrapping_add(20_000)).medium;
            let base_toks = self.run_greedy_rollout(baseline, &q_prompt, QUALITY_STEPS)?;
            let cand_toks = self.run_greedy_rollout(candidate, &q_prompt, QUALITY_STEPS)?;
            if let Err(detail) = check_shingle_loop(&cand_toks) {
                return Ok(Some(("shingle_loop", detail)));
            }
            let first_diff = base_toks.iter().zip(&cand_toks).position(|(a, b)| a != b);
            let div_logits = match first_diff {
                Some(pos) => {
                    let mut prefix = q_prompt.clone();
                    prefix.extend_from_slice(&base_toks[..pos]);
                    Some(self.eval_logits_for_prefix(baseline, &prefix)?)
                }
                None => None,
            };
            if let Err(detail) =
                check_greedy_divergence(&base_toks, &cand_toks, div_logits.as_deref())
            {
                return Ok(Some(("divergence", detail)));
            }
            if let Err(detail) = self.run_passkey_3depth(candidate) {
                return Ok(Some(("passkey", detail)));
            }
            Ok(None)
        })();
        let wd_res = watchdog.stop();
        let mut out = gate_res?;
        if out.is_none()
            && let Err(msg) = wd_res
        {
            out = Some(("watchdog", msg));
        }
        Ok(out)
    }
}

fn kv_config_for(model: &LlamaModel, cfg: &TuneConfig) -> KvCacheConfig {
    let quant = match cfg.serve.kv_quant.as_str() {
        "tq4" => Some(KvQuant::Tq4),
        "q8" => Some(KvQuant::Q8),
        "q4" => Some(KvQuant::Q4),
        _ => None,
    };
    resolve_kv_config(
        model,
        KvCacheConfig {
            quant,
            prefill_chunk: Some(cfg.serve.prefill_chunk),
            tq4_protect_boundaries: true,
            ..Default::default()
        },
    ).0
}

fn decode_error(e: rustymetal::Error) -> String {
    format!("tune: decode probe failed: {e}")
}

fn step_argmax(
    model: &LlamaModel,
    tokens: &[u32],
    cache: &mut rustymetal::nn::KvCache,
) -> Result<u32, String> {
    let bits = model
        .forward(tokens, cache, true)
        .and_then(|l| l.try_argmax(-1))
        .and_then(|a| a.to_bits())
        .map_err(|e| format!("tune: forward failed: {e}"))?;
    bits.first().copied().ok_or_else(|| "tune: empty argmax output".into())
}

/// Convert a roofline [`SolvedKnobs`] into initial [`super::profile_io::ServeKnobs`].
pub fn serve_knobs_from_roofline(solved: Option<&SolvedKnobs>, has_rmvf_table: bool) -> super::profile_io::ServeKnobs {
    let mut knobs = super::profile_io::ServeKnobs::default();
    if let Some(s) = solved {
        knobs.spec_k = s.spec_k;
        knobs.kv_quant = match s.kv_choice {
            KvChoice::F16 => "none".into(),
            KvChoice::Tq4 => "tq4".into(),
        };
        knobs.slots = s.slots.clamp(1, 4);
        knobs.prefill_chunk = s.prefill_chunk;
        if s.spec_k > 0 && has_rmvf_table {
            knobs.pruned_draft_head = "auto".into();
        }
    }
    knobs
}

/// Probe host [`Facts`] once for `tune`.
pub fn probe_host_facts() -> Facts {
    preflight::probe()
}

#[cfg(test)]
pub(crate) mod tests;
