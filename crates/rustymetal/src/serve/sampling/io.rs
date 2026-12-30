//! Hardened HF `generation_config.json` loader, `--models-config` sampling parser, CLI sampling
//! flag parser, and unified `GET /props` JSON serializer.

use super::{
    MAX_GENERATION_CONFIG_BYTES, SamplingDefaults, canonicalize_f32,
};
use crate::json::{self, Json};
use crate::random::SamplerChainParams;
use crate::serve::chat::{json_quote, thinking_disabled_from_default_kwargs};
use crate::serve::engine::SharedScheduler;
use crate::{Error, Result};
use std::io::Read as _;
use std::path::Path;

/// Load HF `generation_config.json` from `model_dir` (printing any warnings to `stderr`).
/// Silently returns empty defaults if `model_dir` is not a directory or the file is absent.
pub fn load_generation_config(model_dir: &Path) -> SamplingDefaults {
    let (defaults, warnings) = load_generation_config_with_warnings(model_dir);
    for w in warnings {
        eprintln!("{w}");
    }
    defaults
}

/// Hardened `generation_config.json` loader returning `(defaults, warnings)` for direct testing.
pub fn load_generation_config_with_warnings(model_dir: &Path) -> (SamplingDefaults, Vec<String>) {
    let mut warnings = Vec::new();
    if !model_dir.is_dir() {
        return (SamplingDefaults::default(), warnings);
    }
    let path = model_dir.join("generation_config.json");
    let meta = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return (SamplingDefaults::default(), warnings);
        }
        Err(e) => {
            warnings.push(format!("sampling defaults: ignoring {}: {e}", path.display()));
            return (SamplingDefaults::default(), warnings);
        }
    };
    if !meta.is_file() {
        warnings.push(format!("sampling defaults: ignoring {}: not a regular file", path.display()));
        return (SamplingDefaults::default(), warnings);
    }
    let file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return (SamplingDefaults::default(), warnings);
        }
        Err(e) => {
            warnings.push(format!("sampling defaults: ignoring {}: {e}", path.display()));
            return (SamplingDefaults::default(), warnings);
        }
    };
    match file.metadata() {
        Ok(m) if m.is_file() => {}
        Ok(_) => {
            warnings.push(format!("sampling defaults: ignoring {}: not a regular file", path.display()));
            return (SamplingDefaults::default(), warnings);
        }
        Err(e) => {
            warnings.push(format!("sampling defaults: ignoring {}: {e}", path.display()));
            return (SamplingDefaults::default(), warnings);
        }
    }
    let mut buf = Vec::new();
    if let Err(e) = file.take((MAX_GENERATION_CONFIG_BYTES + 1) as u64).read_to_end(&mut buf) {
        warnings.push(format!("sampling defaults: ignoring {}: {e}", path.display()));
        return (SamplingDefaults::default(), warnings);
    }
    if buf.len() > MAX_GENERATION_CONFIG_BYTES {
        warnings.push(format!(
            "sampling defaults: ignoring {}: exceeds {MAX_GENERATION_CONFIG_BYTES} byte limit",
            path.display()
        ));
        return (SamplingDefaults::default(), warnings);
    }
    let text = match std::str::from_utf8(&buf) {
        Ok(t) => t,
        Err(e) => {
            warnings.push(format!("sampling defaults: ignoring {}: invalid UTF-8 ({e})", path.display()));
            return (SamplingDefaults::default(), warnings);
        }
    };
    let root = match json::parse(text) {
        Ok(j) => j,
        Err(e) => {
            warnings.push(format!("sampling defaults: ignoring {}: {e}", path.display()));
            return (SamplingDefaults::default(), warnings);
        }
    };
    if !matches!(root, Json::Object(_)) {
        warnings.push(format!("sampling defaults: ignoring {}: root must be a JSON object", path.display()));
        return (SamplingDefaults::default(), warnings);
    }

    let mut skip_stochastic = false;
    if let Some(ds) = root.get("do_sample").filter(|v| !v.is_null()) {
        match ds.as_bool() {
            Some(false) => {
                skip_stochastic = true;
                warnings.push(format!(
                    "sampling defaults: ignoring stochastic fields in {}: do_sample is false",
                    path.display()
                ));
            }
            Some(true) => {}
            None => warnings.push(format!(
                "sampling defaults: ignoring {} field \"do_sample\": expected boolean",
                path.display()
            )),
        }
    }

    let mut out = SamplingDefaults::default();
    let parse_f32_field = |key: &str,
                           set: &mut Option<f32>,
                           check: fn(f32) -> std::result::Result<f32, String>,
                           warnings: &mut Vec<String>| {
        let Some(v) = root.get(key).filter(|v| !v.is_null()) else { return };
        match parse_json_f32(v) {
            Some(f) => match check(f) {
                Ok(ok) => *set = Some(canonicalize_f32(ok)),
                Err(reason) => warnings.push(format!(
                    "sampling defaults: ignoring {} field \"{key}\": {reason}",
                    path.display()
                )),
            },
            None => warnings.push(format!(
                "sampling defaults: ignoring {} field \"{key}\": expected number",
                path.display()
            )),
        }
    };

    if !skip_stochastic {
        parse_f32_field("temperature", &mut out.temperature, check_server_temperature, &mut warnings);
        parse_f32_field("top_p", &mut out.top_p, check_unit_prob, &mut warnings);
        parse_f32_field("min_p", &mut out.min_p, check_unit_prob, &mut warnings);
        if let Some(v) = root.get("top_k").filter(|v| !v.is_null()) {
            match v.as_u64().and_then(|u| usize::try_from(u).ok()) {
                Some(k) => out.top_k = Some(k),
                None => warnings.push(format!(
                    "sampling defaults: ignoring {} field \"top_k\": expected non-negative integer",
                    path.display()
                )),
            }
        }
    }
    parse_f32_field("presence_penalty", &mut out.presence_penalty, check_penalty, &mut warnings);
    parse_f32_field("frequency_penalty", &mut out.frequency_penalty, check_penalty, &mut warnings);
    if root.get("repeat_penalty").is_some_and(|v| !v.is_null()) {
        parse_f32_field("repeat_penalty", &mut out.repeat_penalty, check_repeat_penalty, &mut warnings);
    } else if root.get("repetition_penalty").is_some_and(|v| !v.is_null()) {
        parse_f32_field("repetition_penalty", &mut out.repeat_penalty, check_repeat_penalty, &mut warnings);
    }
    if let Some(v) = root.get("repeat_last_n").filter(|v| !v.is_null()) {
        match parse_json_i32(v) {
            Some(n) => out.repeat_last_n = Some(n),
            None => warnings.push(format!(
                "sampling defaults: ignoring {} field \"repeat_last_n\": expected 32-bit integer",
                path.display()
            )),
        }
    }

    (out.canonicalized(), warnings)
}

/// Convert a `Json::Number` to `f32`, preserving `±inf` on `f64` overflow so range validation
/// reports non-finite values with the pinned error format instead of silently clamping.
pub(crate) fn parse_json_f32(v: &Json) -> Option<f32> {
    match v {
        Json::Number(n) => match n.as_f64() {
            Some(f) => Some(f as f32),
            None => Some(if n.as_str().starts_with('-') {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }),
        },
        _ => None,
    }
}

fn parse_json_i32(v: &Json) -> Option<i32> {
    if let Some(u) = v.as_u64() {
        return i32::try_from(u).ok();
    }
    if let Some(f) = v.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= (i32::MIN as f64)
        && f <= (i32::MAX as f64)
    {
        return Some(f as i32);
    }
    None
}

fn check_server_temperature(v: f32) -> std::result::Result<f32, String> {
    if v.is_finite() && (v == 0.0 || reference::fp::flush(v) > 0.0) {
        Ok(canonicalize_f32(v))
    } else {
        Err(format!("must be finite and >= 0.0 (0.0 or normal > 0.0), got {v}"))
    }
}

fn check_unit_prob(v: f32) -> std::result::Result<f32, String> {
    if v.is_finite() && (0.0..=1.0).contains(&v) {
        Ok(canonicalize_f32(v))
    } else {
        Err(format!("must be finite and in [0.0, 1.0], got {v}"))
    }
}

fn check_penalty(v: f32) -> std::result::Result<f32, String> {
    if v.is_finite() && (-2.0..=2.0).contains(&v) {
        Ok(canonicalize_f32(v))
    } else {
        Err(format!("must be finite and in [-2.0, 2.0], got {v}"))
    }
}

fn check_repeat_penalty(v: f32) -> std::result::Result<f32, String> {
    if v.is_finite() && reference::fp::flush(v) > 0.0 {
        Ok(canonicalize_f32(v))
    } else {
        Err(format!("must be finite and > 0.0 (above subnormal FTZ), got {v}"))
    }
}

/// Apply a `--models-config` `"sampling_defaults"` JSON object onto `dst` (fail-closed pre-bind).
pub(crate) fn apply_models_config_sampling_defaults(dst: &mut SamplingDefaults, obj: &Json) -> Result<()> {
    let Json::Object(entries) = obj else {
        return Err(Error::InvalidArgument("\"sampling_defaults\" must be a JSON object".into()));
    };
    for (k, v) in entries {
        if v.is_null() {
            continue;
        }
        match k.as_str() {
            "temperature" => {
                let f = parse_json_f32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("temperature must be a finite number >= 0.0, got {}", v.to_json()))
                })?;
                dst.temperature = Some(canonicalize_f32(f));
            }
            "top_p" => {
                let f = parse_json_f32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("top_p must be a finite number in [0.0, 1.0], got {}", v.to_json()))
                })?;
                dst.top_p = Some(canonicalize_f32(f));
            }
            "top_k" => {
                let u = v.as_u64().and_then(|u| usize::try_from(u).ok()).ok_or_else(|| {
                    Error::InvalidArgument(format!("top_k must be a non-negative integer, got {}", v.to_json()))
                })?;
                dst.top_k = Some(u);
            }
            "min_p" => {
                let f = parse_json_f32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("min_p must be a finite number in [0.0, 1.0], got {}", v.to_json()))
                })?;
                dst.min_p = Some(canonicalize_f32(f));
            }
            "presence_penalty" => {
                let f = parse_json_f32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("presence_penalty must be a finite number in [-2.0, 2.0], got {}", v.to_json()))
                })?;
                dst.presence_penalty = Some(canonicalize_f32(f));
            }
            "frequency_penalty" => {
                let f = parse_json_f32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("frequency_penalty must be a finite number in [-2.0, 2.0], got {}", v.to_json()))
                })?;
                dst.frequency_penalty = Some(canonicalize_f32(f));
            }
            "repeat_penalty" => {
                let f = parse_json_f32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("repeat_penalty must be a finite number > 0.0, got {}", v.to_json()))
                })?;
                dst.repeat_penalty = Some(canonicalize_f32(f));
            }
            "repeat_last_n" => {
                let n = parse_json_i32(v).ok_or_else(|| {
                    Error::InvalidArgument(format!("repeat_last_n must be a 32-bit integer, got {}", v.to_json()))
                })?;
                dst.repeat_last_n = Some(n);
            }
            other => {
                return Err(Error::InvalidArgument(format!("unknown sampling_defaults field {other:?}")));
            }
        }
    }
    dst.validate_server_config()
}

/// Parse one CLI sampling default flag (`--temp`/`--temperature`, `--top-p`, `--top-k`, `--min-p`,
/// `--presence-penalty`/`--pres-penalty`). On error returns the expected range description for
/// `<flag>: expected <range>, got "<val>"`.
pub fn parse_cli_sampling_flag(name: &str, val: &str, out: &mut SamplingDefaults) -> std::result::Result<(), &'static str> {
    let parse_f32 = |s: &str| -> Option<f32> {
        let f = s.parse::<f64>().ok()?;
        let v = f as f32;
        v.is_finite().then_some(canonicalize_f32(v))
    };
    match name {
        "--temp" | "--temperature" => {
            let v = parse_f32(val)
                .filter(|&v| v == 0.0 || reference::fp::flush(v) > 0.0)
                .ok_or("a finite float >= 0.0")?;
            out.temperature = Some(v);
        }
        "--top-p" => {
            let v = parse_f32(val)
                .filter(|v| (0.0..=1.0).contains(v))
                .ok_or("a finite float in [0.0, 1.0]")?;
            out.top_p = Some(v);
        }
        "--top-k" => {
            let k: usize = val.parse().map_err(|_| "a non-negative integer")?;
            out.top_k = Some(k);
        }
        "--min-p" => {
            let v = parse_f32(val)
                .filter(|v| (0.0..=1.0).contains(v))
                .ok_or("a finite float in [0.0, 1.0]")?;
            out.min_p = Some(v);
        }
        "--presence-penalty" | "--pres-penalty" => {
            let v = parse_f32(val)
                .filter(|v| (-2.0..=2.0).contains(v))
                .ok_or("a finite float in [-2.0, 2.0]")?;
            out.presence_penalty = Some(v);
        }
        _ => return Err("a valid sampling default"),
    }
    Ok(())
}

/// Format a finite `f32` for JSON, guarding against non-finite values and canonicalizing `-0.0` -> `0`.
fn json_f32(v: f32) -> String {
    if v.is_finite() {
        let c = canonicalize_f32(v);
        format!("{c}")
    } else {
        "null".to_string()
    }
}

fn format_params_json(p: &SamplerChainParams) -> String {
    format!(
        "{{\"temperature\":{},\"top_p\":{},\"top_k\":{},\"min_p\":{},\"presence_penalty\":{},\"frequency_penalty\":{},\"repeat_penalty\":{},\"repeat_last_n\":{}}}",
        json_f32(p.temperature),
        json_f32(p.top_p),
        p.top_k,
        json_f32(p.min_p),
        json_f32(p.presence_penalty),
        json_f32(p.frequency_penalty),
        json_f32(p.repeat_penalty),
        p.repeat_last_n,
    )
}

/// Shared `GET /props` serializer used by both single-model (`serve.rs`) and router (`router_serve.rs`).
pub fn format_props_json(sched: &SharedScheduler) -> String {
    let mode = match sched.exec_mode {
        crate::ExecMode::Fast => "fast",
        crate::ExecMode::Exact => "exact",
    };
    let sampling = sched.sampling();
    let startup_thinking_disabled = thinking_disabled_from_default_kwargs(&sched.chat_render.default_kwargs);
    let default_params = sampling.resolved_params(startup_thinking_disabled);
    let thinking_params = sampling.resolved_params(false);
    let non_thinking_params = sampling.resolved_params(true);
    let arch_json = match sampling.arch {
        Some(a) => json_quote(a.as_str()),
        None => "null".to_string(),
    };
    let source = sampling.source_label(startup_thinking_disabled);
    let extents_suffix = crate::serve::extent::format_props_extent_suffix(sched.mounted_extents());
    let fuse_suffix = crate::serve::fuse_adapter::format_props_fuse_suffix(sched.fused_adapter());
    let vision_props = crate::serve::media::vision_props(sched.vision());
    format!(
        "{{\"default_generation_settings\":{{\"n_ctx\":{},\"n_predict\":{},\"params\":{}}},\"total_slots\":{},\"model_alias\":{},\"exec_mode\":{},\"kv_quant\":{},\"paged_kv\":{},\"profile\":{},\"modalities\":{{\"vision\":{},\"audio\":{}}},{vision_props},\"sampling_defaults\":{{\"arch\":{arch_json},\"arch_defaults_enabled\":{},\"source\":{},\"thinking\":{},\"non_thinking\":{}}}{extents_suffix}{fuse_suffix}}}",
        sched.ctx_size,
        sched.default_max_tokens,
        format_params_json(&default_params),
        sched.num_slots,
        json_quote(&sched.alias),
        json_quote(mode),
        json_quote(sched.kv_quant()),
        sched.paged_kv(),
        json_quote(sched.profile().as_str()),
        sched.vision().is_some(),
        sched.audio().is_some(),
        sampling.arch_defaults_enabled,
        json_quote(source),
        format_params_json(&thinking_params),
        format_params_json(&non_thinking_params),
    )
}
