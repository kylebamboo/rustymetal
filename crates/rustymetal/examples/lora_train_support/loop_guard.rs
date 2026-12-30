//! Periodic in-training loop-depth trajectory gate (`--loop-depth-eval-jsonl`,
//! `--loop-depth-eval-every`, `--loop-depth-ref`, `--loop-depth-max-drift`,
//! `--loop-depth-min-final-gain`) and deterministic `--loop-aux-exit-weight` setup hook.

use rustymetal::json::{self, Json};
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, parse_canonical_step_dir, write_atomic_file_checked,
};
use rustymetal::lora::{LoraTrainer, validate_loop_aux_exit_weight};
use rustymetal::nn::{LlamaModel, inkling2_loop_depth_nlls};
use rustymetal::{Error, Result};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Default max allowed NLL drift on early loop passes `k < P` (`0.025` nats).
pub const DEFAULT_LOOP_DEPTH_MAX_DRIFT: f32 = 0.025;
/// Default min final-pass NLL gain `NLL_{P-1} - NLL_P` (`0.38` nats).
pub const DEFAULT_LOOP_DEPTH_MIN_FINAL_GAIN: f32 = 0.38;
/// JSONL log recording every evaluated `(step, nlls, passed)` tuple under `<out_dir>`.
pub const LOOP_DEPTH_HISTORY_FILE: &str = "loop_depth_history.jsonl";
/// Atomic JSON baseline snapshot preserving exact `f32::to_bits()` reference NLLs across forks.
pub const LOOP_DEPTH_REF_FILE: &str = "loop_depth_ref.json";
/// JSON diagnostic written atomically under `<out_dir>` when a gate violation aborts training.
pub const LOOP_DEPTH_ABORT_FILE: &str = "loop_depth_abort.json";

/// CLI configuration for periodic in-training loop-depth trajectory evaluation.
#[derive(Clone, Debug)]
pub struct LoopDepthConfig {
    pub eval_jsonl: Option<String>,
    pub eval_every: Option<usize>,
    pub ref_nlls: Option<Vec<f32>>,
    pub max_drift: f32,
    pub min_final_gain: f32,
    pub max_drift_set: bool,
    pub min_final_gain_set: bool,
}

impl Default for LoopDepthConfig {
    fn default() -> Self {
        Self {
            eval_jsonl: None, eval_every: None, ref_nlls: None,
            max_drift: DEFAULT_LOOP_DEPTH_MAX_DRIFT, min_final_gain: DEFAULT_LOOP_DEPTH_MIN_FINAL_GAIN,
            max_drift_set: false, min_final_gain_set: false,
        }
    }
}

impl LoopDepthConfig {
    pub fn is_enabled(&self) -> bool { self.eval_jsonl.is_some() }

    /// Fail-closed pre-load validation of `--loop-depth-*` flags (prefixes with `lora-train:` for `exit 2`).
    pub fn validate_cli(&self) -> Result<()> {
        if self.eval_jsonl.is_none() {
            if self.eval_every.is_some() || self.ref_nlls.is_some() || self.max_drift_set || self.min_final_gain_set {
                return Err(Error::InvalidArgument(
                    "lora-train: --loop-depth-eval-every, --loop-depth-ref, --loop-depth-max-drift, and --loop-depth-min-final-gain require --loop-depth-eval-jsonl <file>".into(),
                ));
            }
            return Ok(());
        }
        if matches!(self.eval_every, None | Some(0)) {
            return Err(Error::InvalidArgument("lora-train: --loop-depth-eval-jsonl requires --loop-depth-eval-every <N> (N >= 1)".into()));
        }
        if !self.max_drift.is_finite() || self.max_drift < 0.0 {
            return Err(Error::InvalidArgument(format!("lora-train: --loop-depth-max-drift must be finite and >= 0, got {}", self.max_drift)));
        }
        if !self.min_final_gain.is_finite() {
            return Err(Error::InvalidArgument(format!("lora-train: --loop-depth-min-final-gain must be finite, got {}", self.min_final_gain)));
        }
        Ok(())
    }
}

/// Parse `--loop-depth-ref k1,k2,...` into a finite `Vec<f32>` of length `>= 2`.
pub fn parse_loop_depth_ref(raw: &str) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        let v: f32 = s.parse().map_err(|_| Error::InvalidArgument(format!("lora-train: --loop-depth-ref invalid float {s:?}")))?;
        if !v.is_finite() {
            return Err(Error::InvalidArgument(format!("lora-train: --loop-depth-ref value must be finite, got {s:?}")));
        }
        out.push(v);
    }
    if out.len() < 2 {
        return Err(Error::InvalidArgument(format!("lora-train: --loop-depth-ref requires at least 2 comma-separated NLLs, got {}", out.len())));
    }
    Ok(out)
}

/// Outcome of one periodic loop-depth evaluation.
#[derive(Clone, Debug)]
pub struct LoopDepthReport {
    pub step: usize,
    pub nlls: Vec<f32>,
    pub ref_nlls: Vec<f32>,
    pub max_early_drift: f32,
    pub final_gain: f32,
    pub new_inversions: usize,
    pub passed: bool,
    pub reasons: Vec<String>,
}

/// Stateful periodic trajectory gate writing `loop_depth_history.jsonl` and `loop_depth_abort.json`.
pub struct LoopDepthGuard {
    eval_every: usize,
    max_drift: f32,
    min_final_gain: f32,
    num_passes: usize,
    ref_nlls: Option<Vec<f32>>,
    out_dir: PathBuf,
}

impl LoopDepthGuard {
    pub fn new(
        cfg: &LoopDepthConfig,
        model: &LlamaModel,
        out_dir: &Path,
        resume_dir: Option<&Path>,
        start_step: usize,
    ) -> Result<Option<Self>> {
        if !cfg.is_enabled() { return Ok(None); }
        let spans = model.looped_layer_spans();
        if model.inkling2.is_none() || spans.len() != 1 || spans[0].num_passes < 2 {
            return Err(Error::InvalidArgument("lora-train: --loop-depth-eval-jsonl requires a looped Inkling 2 model with num_passes >= 2".into()));
        }
        let num_passes = spans[0].num_passes;
        if let Some(r) = &cfg.ref_nlls && r.len() != num_passes {
            return Err(Error::InvalidArgument(format!("lora-train: --loop-depth-ref has {} entries, expected {num_passes}", r.len())));
        }
        let ref_nlls = if let Some(r) = &cfg.ref_nlls {
            Some(r.clone())
        } else if let Some(rdir) = resume_dir {
            let mut found = load_baseline_from_ref_file(rdir, num_passes)?;
            let mut search_dirs: Vec<&Path> = vec![rdir];
            if found.is_none() {
                let mut fallbacks: Vec<&Path> = vec![out_dir];
                if rdir != out_dir {
                    fallbacks.push(rdir);
                }
                if let Some(root) = periodic_parent_root(rdir)
                    && !fallbacks.contains(&root)
                {
                    fallbacks.push(root);
                }
                for &dir in &fallbacks {
                    if !search_dirs.contains(&dir) {
                        search_dirs.push(dir);
                    }
                    if dir != rdir
                        && let Some(b) = load_baseline_from_ref_file(dir, num_passes)?
                    {
                        found = Some(b);
                        break;
                    }
                    if let Some(b) = load_baseline_from_history(dir, num_passes)? {
                        found = Some(b);
                        break;
                    }
                }
            }
            if found.is_none() && start_step > 0 {
                let searched: Vec<String> = search_dirs.iter().map(|d| d.display().to_string()).collect();
                return Err(Error::InvalidArgument(format!(
                    "lora-train: --resume at step {start_step} with --loop-depth-eval-jsonl requires a saved baseline in {LOOP_DEPTH_REF_FILE} or {LOOP_DEPTH_HISTORY_FILE} (searched {}); pass --loop-depth-ref <k1,k2,...>",
                    searched.join(", ")
                )));
            }
            found
        } else {
            None
        };
        Ok(Some(Self {
            eval_every: cfg.eval_every.unwrap_or(1), max_drift: cfg.max_drift,
            min_final_gain: cfg.min_final_gain, num_passes, ref_nlls, out_dir: out_dir.to_path_buf(),
        }))
    }

    /// Atomically persist the active baseline (`ref_nlls` + exact `ref_nlls_bits`) to
    /// `<dir>/loop_depth_ref.json` so periodic snapshots and multi-hop forks remain self-contained
    /// without adding synthetic lines to `loop_depth_history.jsonl`.
    pub fn persist_baseline_to(&self, dir: &Path) -> Result<()> {
        let Some(ref_nlls) = &self.ref_nlls else {
            return Ok(());
        };
        if !ref_nlls.iter().all(|v| v.is_finite()) {
            return Ok(());
        }
        let body = format!(
            "{{\"ref_nlls\":{},\"ref_nlls_bits\":{}}}\n",
            fmt_f32_array(ref_nlls),
            fmt_u32_array(ref_nlls),
        );
        write_atomic_file_checked(dir, LOOP_DEPTH_REF_FILE, body.as_bytes())
    }

    /// Atomically persist the active baseline to `<out_dir>/loop_depth_ref.json`.
    pub fn persist_baseline(&self) -> Result<()> {
        self.persist_baseline_to(&self.out_dir)
    }

    pub fn should_eval(&self, completed_steps: usize) -> bool {
        completed_steps > 0 && completed_steps.is_multiple_of(self.eval_every)
    }

    /// Evaluate via a caller-supplied closure (`FnOnce() -> Result<Vec<f32>>`) for zero DAG coupling.
    pub fn evaluate_with<F: FnOnce() -> Result<Vec<f32>>>(&mut self, step: usize, eval_fn: F) -> Result<LoopDepthReport> {
        let cur = eval_fn()?;
        self.check_and_record(step, cur)
    }

    /// Check `(NLL_k1, ..., NLL_kP)` against baseline/reference gates, append `loop_depth_history.jsonl`,
    /// and atomically write `loop_depth_abort.json` on violation.
    pub fn check_and_record(&mut self, step: usize, cur: Vec<f32>) -> Result<LoopDepthReport> {
        let p = self.num_passes;
        if cur.len() != p {
            return Err(Error::Internal(format!("loop-depth guard expected {p} depths, got {}", cur.len())));
        }
        let newly_established = self.ref_nlls.is_none();
        let ref_nlls = match &self.ref_nlls {
            Some(r) => r.clone(),
            None => { self.ref_nlls = Some(cur.clone()); cur.clone() }
        };
        let mut reasons = Vec::new();
        if let Some((i, &v)) = cur.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            reasons.push(format!("non-finite NLL at pass {}: {v}", i + 1));
        }
        let mut max_early_drift = 0.0_f32;
        for i in 0..(p - 1) {
            let drift = (cur[i] - ref_nlls[i]).abs();
            if !drift.is_finite() || drift > max_early_drift { max_early_drift = drift; }
            if !drift.is_finite() || drift > self.max_drift {
                reasons.push(format!("pass {} drift {:.6} nats exceeds max_drift {:.6} (cur={:.6}, ref={:.6})", i + 1, drift, self.max_drift, cur[i], ref_nlls[i]));
            }
        }
        let final_gain = cur[p - 2] - cur[p - 1];
        if !final_gain.is_finite() || final_gain < self.min_final_gain {
            reasons.push(format!("final gain NLL_{}-NLL_{} = {:.6} nats < min_final_gain {:.6}", p - 1, p, final_gain, self.min_final_gain));
        }
        let mut new_inversions = 0usize;
        for i in 0..(p - 1) {
            if cur[i + 1] > cur[i] && ref_nlls[i + 1] <= ref_nlls[i] {
                new_inversions += 1;
                reasons.push(format!("monotonicity inversion at pass {}->{} ({:.6} -> {:.6})", i + 1, i + 2, cur[i], cur[i + 1]));
            }
        }
        let passed = reasons.is_empty();
        let rep = LoopDepthReport { step, nlls: cur, ref_nlls, max_early_drift, final_gain, new_inversions, passed, reasons };
        self.append_history(&rep)?;
        if rep.passed && (newly_established || step == 0) {
            self.persist_baseline()?;
        }
        if !rep.passed { self.write_abort_atomic(&rep)?; }
        Ok(rep)
    }

    fn append_history(&self, rep: &LoopDepthReport) -> Result<()> {
        std::fs::create_dir_all(&self.out_dir).map_err(|e| Error::Io(format!("{}: {e}", self.out_dir.display())))?;
        let path = self.out_dir.join(LOOP_DEPTH_HISTORY_FILE);
        let mut f = OpenOptions::new().create(true).append(true).open(&path)
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        writeln!(f, "{}", format_report_json(rep, self.max_drift, self.min_final_gain))
            .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        f.sync_all().map_err(|e| Error::Io(format!("{}: {e}", path.display())))
    }

    fn write_abort_atomic(&self, rep: &LoopDepthReport) -> Result<()> {
        std::fs::create_dir_all(&self.out_dir).map_err(|e| Error::Io(format!("{}: {e}", self.out_dir.display())))?;
        let final_path = self.out_dir.join(LOOP_DEPTH_ABORT_FILE);
        let tmp_path = self.out_dir.join(format!("{LOOP_DEPTH_ABORT_FILE}.tmp.{}", std::process::id()));
        let body = format_report_json(rep, self.max_drift, self.min_final_gain);
        let res = (|| -> Result<()> {
            let mut f = std::fs::File::create(&tmp_path).map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
            f.write_all(body.as_bytes()).map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
            f.write_all(b"\n").map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
            f.sync_all().map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))?;
            std::fs::rename(&tmp_path, &final_path).map_err(|e| Error::Io(format!("{}: {e}", final_path.display())))
        })();
        if res.is_err() { let _ = std::fs::remove_file(&tmp_path); }
        res
    }
}

/// Evaluate cacheless exact per-depth NLLs `(NLL_k1, ..., NLL_kP)` averaged over all target tokens
/// of `probe_examples` via [`inkling2_loop_depth_nlls`].
pub fn eval_inkling2_probe_set(model: &LlamaModel, probe_examples: &[(Vec<u32>, Vec<bool>)]) -> Result<Vec<f32>> {
    if probe_examples.is_empty() {
        return Err(Error::InvalidArgument("lora-train: --loop-depth-eval-jsonl contains no examples".into()));
    }
    let mut sums: Vec<f64> = Vec::new();
    let mut total_targets: u64 = 0;
    for (tokens, mask) in probe_examples {
        let target_mask = &mask[1..];
        let n_scored = target_mask.iter().filter(|&&b| b).count();
        let nlls = inkling2_loop_depth_nlls(model, tokens, target_mask)?;
        if sums.is_empty() {
            sums.resize(nlls.len(), 0.0);
        }
        for (acc, &v) in sums.iter_mut().zip(&nlls) {
            *acc += f64::from(v) * (n_scored as f64);
        }
        total_targets += n_scored as u64;
    }
    if total_targets == 0 {
        return Err(Error::InvalidArgument("lora-train: loop-depth probe examples have 0 target tokens".into()));
    }
    Ok(sums.into_iter().map(|s| (s / (total_targets as f64)) as f32).collect())
}

/// Header-only pre-load validation (`< 5 ms`, zero weight mapping) for `--loop-aux-exit-weight`
/// and `--loop-depth-*` flags against the target model path.
pub fn precheck_loop_flags_from_path(cfg: &LoopDepthConfig, aux_weight: f32, path: &Path) -> Result<()> {
    if aux_weight == 0.0 && !cfg.is_enabled() {
        return Ok(());
    }
    let header = rustymetal::nn::looped_header_from_path(path)?;
    if aux_weight > 0.0 {
        if header.is_glm5 {
            return Err(Error::InvalidArgument(format!(
                "lora-train: --loop-aux-exit-weight {aux_weight} is not supported for GLM 5.4 (only Inkling-2 and Nanbeige)"
            )));
        }
        if header.spans.len() != 1 || header.spans[0].num_passes < 2 {
            return Err(Error::InvalidArgument(format!(
                "lora-train: --loop-aux-exit-weight {aux_weight} requires a single-span looped model with num_passes >= 2 (found {} span(s))",
                header.spans.len()
            )));
        }
    }
    if cfg.is_enabled() {
        if !header.is_inkling2 || header.spans.len() != 1 || header.spans[0].num_passes < 2 {
            return Err(Error::InvalidArgument(
                "lora-train: --loop-depth-eval-jsonl requires a looped Inkling 2 model with num_passes >= 2".into(),
            ));
        }
        if let Some(r) = &cfg.ref_nlls && r.len() != header.spans[0].num_passes {
            return Err(Error::InvalidArgument(format!(
                "lora-train: --loop-depth-ref has {} entries, expected {}",
                r.len(),
                header.spans[0].num_passes
            )));
        }
        if let Some(pf) = cfg.eval_jsonl.as_deref() {
            let text = std::fs::read_to_string(pf).map_err(|e| {
                Error::InvalidArgument(format!("lora-train: --loop-depth-eval-jsonl {pf}: {e}"))
            })?;
            if !text.lines().any(|l| !l.trim().is_empty()) {
                return Err(Error::InvalidArgument(format!(
                    "lora-train: --loop-depth-eval-jsonl {pf} contains no examples"
                )));
            }
        }
    }
    Ok(())
}

/// Configure `--loop-aux-exit-weight` on `trainer` with strict single-span `num_passes >= 2` preflight.
pub fn configure_aux_exit(model: &LlamaModel, trainer: &mut LoraTrainer, weight: f32) -> Result<Option<usize>> {
    let passes = validate_loop_aux_exit_weight(model, weight)?;
    trainer.set_loop_aux_exit_weight(model, weight)?;
    Ok(passes)
}

fn periodic_parent_root(dir: &Path) -> Option<&Path> {
    let name = dir.file_name()?.to_str()?;
    parse_canonical_step_dir(name)?;
    let parent = dir.parent()?;
    if parent.file_name().and_then(|n| n.to_str()) == Some(CHECKPOINTS_DIR) {
        parent.parent()
    } else {
        None
    }
}

fn parse_ref_nlls_from_json(j: &Json, path: &Path, expected_passes: usize) -> Result<Vec<f32>> {
    if let Some(bits_val) = j.get("ref_nlls_bits") {
        let arr = bits_val.as_array().ok_or_else(|| {
            Error::InvalidArgument(format!("lora-train: malformed {}: \"ref_nlls_bits\" must be an array", path.display()))
        })?;
        if arr.len() != expected_passes {
            return Err(Error::InvalidArgument(format!(
                "lora-train: {} ref_nlls_bits has {} entries, expected {expected_passes}",
                path.display(),
                arr.len()
            )));
        }
        let mut out = Vec::with_capacity(expected_passes);
        for v in arr {
            let Some(bits) = v.as_u64().and_then(|u| u32::try_from(u).ok()) else {
                return Err(Error::InvalidArgument(format!(
                    "lora-train: malformed {}: non-u32 entry in \"ref_nlls_bits\"",
                    path.display()
                )));
            };
            let f = f32::from_bits(bits);
            if !f.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "lora-train: malformed {}: non-finite entry in \"ref_nlls_bits\"",
                    path.display()
                )));
            }
            out.push(f);
        }
        return Ok(out);
    }
    let arr = j.get("ref_nlls").and_then(Json::as_array).ok_or_else(|| {
        Error::InvalidArgument(format!("lora-train: malformed {}: missing array \"ref_nlls\"", path.display()))
    })?;
    if arr.len() != expected_passes {
        return Err(Error::InvalidArgument(format!(
            "lora-train: {} ref_nlls has {} entries, expected {expected_passes}",
            path.display(),
            arr.len()
        )));
    }
    let mut out = Vec::with_capacity(expected_passes);
    for v in arr {
        let Some(x) = v.as_f64() else {
            return Err(Error::InvalidArgument(format!(
                "lora-train: malformed {}: non-numeric entry in \"ref_nlls\"",
                path.display()
            )));
        };
        let f = x as f32;
        if !f.is_finite() {
            return Err(Error::InvalidArgument(format!(
                "lora-train: malformed {}: non-finite entry in \"ref_nlls\"",
                path.display()
            )));
        }
        out.push(f);
    }
    Ok(out)
}

fn load_baseline_from_ref_file(dir: &Path, expected_passes: usize) -> Result<Option<Vec<f32>>> {
    let path = dir.join(LOOP_DEPTH_REF_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::InvalidArgument(format!("lora-train: failed to read {}: {e}", path.display()))),
    };
    let j = json::parse(&text)
        .map_err(|e| Error::InvalidArgument(format!("lora-train: malformed {}: {e}", path.display())))?;
    parse_ref_nlls_from_json(&j, &path, expected_passes).map(Some)
}

fn load_baseline_from_history(dir: &Path, expected_passes: usize) -> Result<Option<Vec<f32>>> {
    let path = dir.join(LOOP_DEPTH_HISTORY_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(Error::InvalidArgument(format!("lora-train: failed to read {}: {e}", path.display()))),
    };
    let Some(first) = text.lines().find(|l| !l.trim().is_empty()) else {
        return Err(Error::InvalidArgument(format!("lora-train: malformed {}: file is empty", path.display())));
    };
    let j = json::parse(first)
        .map_err(|e| Error::InvalidArgument(format!("lora-train: malformed {}: {e}", path.display())))?;
    parse_ref_nlls_from_json(&j, &path, expected_passes).map(Some)
}

fn fmt_f32_array(vals: &[f32]) -> String {
    let parts: Vec<String> = vals.iter().map(|v| if v.is_finite() { format!("{v:.6}") } else { "null".into() }).collect();
    format!("[{}]", parts.join(","))
}

fn fmt_u32_array(vals: &[f32]) -> String {
    let parts: Vec<String> = vals.iter().map(|v| v.to_bits().to_string()).collect();
    format!("[{}]", parts.join(","))
}

fn format_report_json(rep: &LoopDepthReport, max_drift: f32, min_final_gain: f32) -> String {
    let reasons: Vec<String> = rep.reasons.iter().map(|r| json::json_quote(r)).collect();
    let d = if rep.max_early_drift.is_finite() { rep.max_early_drift } else { -1.0 };
    let g = if rep.final_gain.is_finite() { rep.final_gain } else { -1.0 };
    format!(
        "{{\"step\":{},\"nlls\":{},\"ref_nlls\":{},\"ref_nlls_bits\":{},\"max_early_drift\":{d:.6},\"max_drift\":{max_drift:.6},\"final_gain\":{g:.6},\"min_final_gain\":{min_final_gain:.6},\"new_inversions\":{},\"passed\":{},\"reasons\":[{}]}}",
        rep.step, fmt_f32_array(&rep.nlls), fmt_f32_array(&rep.ref_nlls), fmt_u32_array(&rep.ref_nlls), rep.new_inversions, rep.passed, reasons.join(","),
    )
}
