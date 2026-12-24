//! Live model-backed lever evaluator for `rustymetal tune --model <path>`.
//!
//! Uses a fixed tokenized code/prose panel with per-triplet nonce cold prefixes, resets KV
//! caches and Metal buffer pool (`rustymetal::alloc::clear_cache()`) between arms, enforces
//! the 1-second wired/`phys_footprint`/Metal allocation watchdog, and checks first greedy
//! divergence (`<= 0.025` nat T0 `f64`), zero shingle loops, and 3-depth passkey recall.

use super::gates::{
    MemoryWatchdog, PASSKEY_DEPTHS, WatchdogLimits, build_passkey_prompt,
    check_greedy_divergence, check_passkey_3depth, check_shingle_loop,
};
use super::stats::{ArmMetrics, EnvSnapshot, TripletSample};
use super::{LeverEvaluator, TuneConfig};
use rustymetal::gguf::{Gguf, GgufLoadOptions};
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nn::LlamaModel;
use rustymetal::offload::OffloadOptions;
use rustymetal::preflight::{self, Facts};
use rustymetal::preflight::autotune::{
    KnobSolveRequest, KvChoice, ModelByteInventory, SolvedKnobs, autotune_memory_budget,
    solve_knobs,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, Dtype, ExecMode, set_active_t1_thresholds};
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
const PASSKEY_NOTES: usize = 24;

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
        spec_k: usize::from(inventory.has_mtp),
        uses_mtp_or_draft: inventory.has_mtp,
        tq4_supported: !inventory.is_mla,
        ..KnobSolveRequest::default()
    };
    let solved = solve_knobs(&inventory, facts, &req).ok();
    let has_rmvf_table = if model_path.is_dir() {
        model_path.join("mtp_vocab_freq.bin").is_file()
    } else {
        model_path
            .parent()
            .is_some_and(|p| p.join("mtp_vocab_freq.bin").is_file())
    };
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
    metric_profile: String,
    panel_tokens: Vec<u32>,
    watchdog_limits: WatchdogLimits,
}

impl LiveModelEvaluator {
    pub fn load(
        model_path: &Path,
        ctx_len: usize,
        decode_steps: usize,
        metric_profile: String,
        watchdog_limits: WatchdogLimits,
    ) -> Result<Self, String> {
        let offload = OffloadOptions::default();
        let (mut model, tok) = if model_path.extension().and_then(|e| e.to_str()) == Some("gguf") {
            let g = Gguf::open_with_offload(model_path, Device::Gpu, &offload)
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
        model.attn_impl = AttnImpl::Exact;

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
            ctx_len: ctx_len.max(256),
            decode_steps: decode_steps.max(8),
            metric_profile,
            panel_tokens,
            watchdog_limits,
        })
    }

    fn kv_config_for(&self, cfg: &TuneConfig) -> KvCacheConfig {
        let quant = match cfg.serve.kv_quant.as_str() {
            "tq4" => Some(KvQuant::Tq4),
            "q8" => Some(KvQuant::Q8),
            "q4" => Some(KvQuant::Q4),
            _ => None,
        };
        rustymetal::kvcache::resolve_kv_config_with_notice(
            &self.model,
            KvCacheConfig {
                quant,
                prefill_chunk: Some(cfg.serve.prefill_chunk),
                tq4_protect_boundaries: true,
                ..Default::default()
            },
        )
    }

    fn nonce_prompt(&self, nonce_id: u64) -> Vec<u32> {
        let nonce_txt = format!("[tune-nonce-{nonce_id:08x}]\n");
        let mut toks = self.tok.encode(&nonce_txt, false).unwrap_or_default();
        if toks.is_empty() {
            let v_mod = self.model.config.vocab_size.max(2) as u32;
            toks.push(((nonce_id as u32).wrapping_mul(2654435761) % (v_mod - 1).max(1)) + 1);
        }
        toks.extend_from_slice(&self.panel_tokens);
        let max_prompt = self.ctx_len.saturating_sub(self.decode_steps + 8).max(8);
        if toks.len() > max_prompt {
            toks.truncate(max_prompt);
        }
        toks
    }

    fn run_arm(&self, cfg: &TuneConfig, prompt: &[u32]) -> Result<ArmMetrics, String> {
        set_active_t1_thresholds(cfg.t1).map_err(|e| format!("tune: invalid T1 thresholds: {e}"))?;
        rustymetal::alloc::clear_cache();
        let kv_cfg = self.kv_config_for(cfg);
        let mut cache = self
            .model
            .new_cache_with(kv_cfg)
            .map_err(|e| format!("tune: cache init failed: {e}"))?;

        let t_pp = Instant::now();
        let mut cur = step_argmax(&self.model, prompt, &mut cache)?;
        let pp_sec = t_pp.elapsed().as_secs_f64().max(1e-9);
        let prefill_tps = prompt.len() as f64 / pp_sec;

        let t_dec = Instant::now();
        for _ in 0..self.decode_steps {
            cur = step_argmax(&self.model, &[cur], &mut cache)?;
        }
        let dec_sec = t_dec.elapsed().as_secs_f64().max(1e-9);
        let decode_tps = self.decode_steps as f64 / dec_sec;

        drop(cache);
        rustymetal::alloc::clear_cache();

        let (primary, secondary) = match self.metric_profile.as_str() {
            "latency" => (prefill_tps, decode_tps),
            _ => (decode_tps, prefill_tps),
        };
        Ok(ArmMetrics { primary, secondary })
    }

    fn run_greedy_rollout(&self, cfg: &TuneConfig, prompt: &[u32], steps: usize) -> Result<Vec<u32>, String> {
        set_active_t1_thresholds(cfg.t1).map_err(|e| e.to_string())?;
        rustymetal::alloc::clear_cache();
        let kv_cfg = self.kv_config_for(cfg);
        let mut cache = self
            .model
            .new_cache_with(kv_cfg)
            .map_err(|e| format!("tune: quality cache init failed: {e}"))?;
        let mut out = Vec::with_capacity(steps);
        let mut cur = step_argmax(&self.model, prompt, &mut cache)?;
        out.push(cur);
        for _ in 1..steps {
            cur = step_argmax(&self.model, &[cur], &mut cache)?;
            out.push(cur);
        }
        Ok(out)
    }

    fn eval_logits_for_prefix(&self, cfg: &TuneConfig, prefix: &[u32]) -> Result<Vec<f32>, String> {
        set_active_t1_thresholds(cfg.t1).map_err(|e| e.to_string())?;
        let kv_cfg = self.kv_config_for(cfg);
        let mut cache = self
            .model
            .new_cache_with(kv_cfg)
            .map_err(|e| format!("tune: divergence cache init failed: {e}"))?;
        let logits = self
            .model
            .forward(prefix, &mut cache, true)
            .and_then(|l| l.try_astype(Dtype::F32))
            .and_then(|l| l.to_vec())
            .map_err(|e| format!("tune: divergence forward failed: {e}"))?;
        Ok(logits)
    }

    fn run_passkey_3depth(&self, cfg: &TuneConfig) -> Result<(), String> {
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
                let prompt = self.nonce_prompt(nonce_base.wrapping_add(i as u64));
                let env_start = EnvSnapshot::capture();
                let a1 = self.run_arm(baseline, &prompt)?;
                let env_mid = EnvSnapshot::capture();
                let b = self.run_arm(candidate, &prompt)?;
                let a2 = self.run_arm(baseline, &prompt)?;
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
                let prompt = self.nonce_prompt(nonce_base.wrapping_add(10_000 + i as u64));
                let env_start = EnvSnapshot::capture();
                let a1 = self.run_arm(baseline, &prompt)?;
                let env_mid = EnvSnapshot::capture();
                let b = self.run_arm(candidate, &prompt)?;
                let a2 = self.run_arm(baseline, &prompt)?;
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
            let q_prompt = self.nonce_prompt(nonce_base.wrapping_add(20_000));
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
