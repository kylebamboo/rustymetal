//! OpenAI + reference-server generation & sampler parameter parsing (`POST /v1/chat/completions`
//! and `POST /v1/completions`).

use super::engine::SharedScheduler;
use super::sampling::{SamplingContext, SamplingDefaults, ValidationMode, parse_json_f32, validate_serve_sampling};
use crate::json::Json;
use crate::random::SamplerChainParams;
use crate::steer::bank::{MAX_ACTIVE_SUBSPACES, SubspaceBank, SubspaceOverlay, validate_alpha};

pub(crate) struct ParsedGenOpts {
    pub params: SamplerChainParams,
    pub custom_dry_breakers: bool,
    pub seed: u64,
    pub max_tokens: usize,
    pub stream: bool,
    pub include_usage: bool,
    pub stop_strings: Vec<String>,
    pub split_reasoning: bool,
    pub cache_prompt: bool,
    pub cache_prefix_tokens: Option<usize>,
    pub grammar: Option<crate::grammar::Grammar>,
    /// The request's LoRA adapter set (`lora: [{id, scale}]`, else the global scales).
    pub lora: super::lora_set::AdapterSetKey,
}

/// Parse the per-request selection against the model's immutable bank.
pub(super) fn parse_subspace(
    value: Option<&Json>,
    bank: Option<&SubspaceBank>,
) -> Result<SubspaceOverlay, (u16, &'static str, String)> {
    let bad = |m: &str| (400u16, "invalid_request_error", m.to_owned());
    let invalid = |e: crate::Error| (400u16, "invalid_request_error", e.to_string());
    let Some(value) = value.filter(|v| !v.is_null() && v.as_str() != Some("off")) else {
        return Ok(SubspaceOverlay::default());
    };
    let obj = value.as_object().ok_or_else(|| bad(r#""subspace" must be an object or "off""#))?;
    if obj.iter().any(|(k, _)| k != "entries") {
        return Err(bad("subspace contains an unknown field"));
    }
    let entries = value.get("entries").and_then(Json::as_array)
        .ok_or_else(|| bad("subspace.entries must be an array"))?;
    if entries.len() > MAX_ACTIVE_SUBSPACES {
        return Err(bad("subspace.entries supports at most 8 entries"));
    }
    if entries.is_empty() {
        return Ok(SubspaceOverlay::default());
    }
    let bank = bank.ok_or_else(|| bad("subspace entries require a loaded subspace bank"))?;
    let mut selection = Vec::with_capacity(entries.len());
    for entry in entries {
        let fields = entry.as_object().ok_or_else(|| bad("subspace.entries items must be objects"))?;
        if fields.iter().any(|(k, _)| !matches!(k.as_str(), "id" | "name" | "alpha")) {
            return Err(bad("subspace entry contains an unknown field"));
        }
        let id = entry.get("id").map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| bad("subspace entry id must be a 32-bit unsigned integer"))).transpose()?;
        let name = entry.get("name").map(|v| v.as_str().filter(|name| !name.is_empty())
            .ok_or_else(|| bad("subspace entry name must be a non-empty string"))).transpose()?;
        let alpha = entry.get("alpha").and_then(Json::as_f64)
            .ok_or_else(|| bad("subspace entry alpha must be finite and within [-4, 4]"))?;
        validate_alpha(alpha).map_err(invalid)?;
        selection.push((bank.resolve_id(id, name).map_err(invalid)?, alpha as f32));
    }
    let overlay = bank.select(&selection).map_err(invalid)?;
    if overlay.kv_modifier_hash() != [0; 32] {
        return Err(bad("subspace: trunk execution is not supported"));
    }
    Ok(overlay)
}

fn parse_f32_opt(
    root: &Json,
    keys: &[&str],
) -> std::result::Result<Option<f32>, (u16, &'static str, String)> {
    for &k in keys {
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            let f = parse_json_f32(v).ok_or_else(|| {
                (400u16, "invalid_request_error", format!("{k:?} must be a number"))
            })?;
            return Ok(Some(f));
        }
    }
    Ok(None)
}

fn parse_usize_opt(
    root: &Json,
    keys: &[&str],
) -> std::result::Result<Option<usize>, (u16, &'static str, String)> {
    for &k in keys {
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            let u = v.as_u64().ok_or_else(|| {
                (400u16, "invalid_request_error", format!("{k:?} must be a non-negative integer"))
            })?;
            let n = usize::try_from(u).map_err(|_| {
                (400u16, "invalid_request_error", format!("{k:?} integer overflow"))
            })?;
            return Ok(Some(n));
        }
    }
    Ok(None)
}

fn parse_i32_opt(
    root: &Json,
    keys: &[&str],
) -> std::result::Result<Option<i32>, (u16, &'static str, String)> {
    for &k in keys {
        if let Some(v) = root.get(k).filter(|v| !v.is_null()) {
            if let Some(u) = v.as_u64() {
                let n = i32::try_from(u).map_err(|_| {
                    (400u16, "invalid_request_error", format!("{k:?} exceeds i32::MAX"))
                })?;
                return Ok(Some(n));
            }
            if let Some(f) = v.as_f64()
                && f.is_finite()
                && f.fract() == 0.0
                && f >= (i32::MIN as f64)
                && f <= (i32::MAX as f64)
            {
                return Ok(Some(f as i32));
            }
            return Err((400u16, "invalid_request_error", format!("{k:?} must be a 32-bit integer")));
        }
    }
    Ok(None)
}

pub(crate) fn parse_gen_opts(
    root: &Json,
    sched: &SharedScheduler,
    sampling_ctx: SamplingContext,
) -> std::result::Result<ParsedGenOpts, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    // HTTP bank mounting and request forwarding are enabled together in the serving integration.
    parse_subspace(root.get("subspace"), None)?;
    let req_sampling = SamplingDefaults {
        temperature: parse_f32_opt(root, &["temperature"])?,
        top_p: parse_f32_opt(root, &["top_p"])?,
        top_k: parse_usize_opt(root, &["top_k"])?,
        min_p: parse_f32_opt(root, &["min_p"])?,
        presence_penalty: parse_f32_opt(root, &["presence_penalty"])?,
        frequency_penalty: parse_f32_opt(root, &["frequency_penalty"])?,
        repeat_penalty: parse_f32_opt(root, &["repeat_penalty"])?,
        repeat_last_n: parse_i32_opt(root, &["repeat_last_n"])?,
    };
    validate_serve_sampling(&req_sampling, ValidationMode::HttpRequest).map_err(bad)?;

    let mut params = SamplerChainParams::default();
    sched.sampling().resolve_request(req_sampling, sampling_ctx, &mut params);

    if let Some(mk) = parse_usize_opt(root, &["min_keep"])? {
        params.min_keep = mk;
    }
    if let Some(ns) = parse_f32_opt(root, &["top_n_sigma"])? {
        params.top_n_sigma = ns;
    }
    if let Some(tp) = parse_f32_opt(root, &["typical_p"])? {
        params.typical_p = tp;
    }
    if let Some(xp) = parse_f32_opt(root, &["xtc_probability"])? {
        params.xtc_probability = xp;
    }
    if let Some(xt) = parse_f32_opt(root, &["xtc_threshold"])? {
        params.xtc_threshold = xt;
    }
    if let Some(dm) = parse_f32_opt(root, &["dry_multiplier"])? {
        params.dry_multiplier = dm;
    }
    if let Some(db) = parse_f32_opt(root, &["dry_base"])? {
        params.dry_base = db;
    }
    if let Some(da) = parse_usize_opt(root, &["dry_allowed_length"])? {
        params.dry_allowed_length = da;
    }
    if let Some(dn) = parse_i32_opt(root, &["dry_penalty_last_n"])? {
        params.dry_penalty_last_n = dn;
    }
    let mut custom_dry_breakers = false;
    if let Some(sb) = root.get("dry_sequence_breakers").filter(|v| !v.is_null()) {
        let arr = sb
            .as_array()
            .ok_or_else(|| bad("\"dry_sequence_breakers\" must be an array of strings".into()))?;
        let mut list = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| bad("\"dry_sequence_breakers\" entries must be strings".into()))?;
            list.push(s.to_string());
        }
        params.dry_sequence_breakers = list;
        custom_dry_breakers = true;
    }
    if let Some(m) = parse_usize_opt(root, &["mirostat"])? {
        params.mirostat = u8::try_from(m).unwrap_or(u8::MAX);
    }
    if let Some(tau) = parse_f32_opt(root, &["mirostat_tau"])? {
        params.mirostat_tau = tau;
    }
    if let Some(eta) = parse_f32_opt(root, &["mirostat_eta"])? {
        params.mirostat_eta = eta;
    }
    params.validate().map_err(bad)?;

    let seed = match root.get("seed").filter(|v| !v.is_null()) {
        None => 0,
        Some(v) => v
            .as_u64()
            .or_else(|| {
                v.as_f64()
                    .filter(|&f| {
                        f.is_finite()
                            && f.fract() == 0.0
                            && f >= (i64::MIN as f64)
                            && f < 9_223_372_036_854_775_808.0
                    })
                    .map(|f| (f as i64) as u64)
            })
            .ok_or_else(|| bad("\"seed\" must be a 64-bit integer".into()))?,
    };
    let (max_key, max_val) = if let Some(v) = root.get("max_tokens").filter(|v| !v.is_null()) {
        ("max_tokens", Some(v))
    } else if let Some(v) = root.get("max_completion_tokens").filter(|v| !v.is_null()) {
        ("max_completion_tokens", Some(v))
    } else if let Some(v) = root.get("n_predict").filter(|v| !v.is_null()) {
        ("n_predict", Some(v))
    } else {
        ("max_tokens", None)
    };
    let max_tokens = match max_val {
        None => sched.default_max_tokens,
        Some(v) => {
            if let Some(u) = v.as_u64() {
                usize::try_from(u).unwrap_or(sched.ctx_size)
            } else if max_key == "n_predict" && v.as_f64() == Some(-1.0) {
                sched.ctx_size
            } else {
                return Err(bad(format!("\"{max_key}\" must be a non-negative integer")));
            }
        }
    };
    let stream = match root.get("stream").filter(|v| !v.is_null()) {
        None => false,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"stream\" must be a boolean".into()))?,
    };
    let include_usage = match root
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .filter(|v| !v.is_null())
    {
        None => false,
        Some(v) => v
            .as_bool()
            .ok_or_else(|| bad("\"stream_options.include_usage\" must be a boolean".into()))?,
    };

    let mut stop_strings = Vec::new();
    if let Some(st) = root.get("stop").filter(|v| !v.is_null()) {
        match st {
            Json::String(s) => stop_strings.push(s.clone()),
            Json::Array(arr) => {
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| bad("\"stop\" array entries must be strings".into()))?;
                    stop_strings.push(s.to_string());
                }
            }
            _ => return Err(bad("\"stop\" must be a string or array of strings".into())),
        }
    }

    let split_reasoning = match root.get("reasoning_format").and_then(Json::as_str) {
        Some("none") => false,
        Some("deepseek" | "auto") => true,
        Some(other) => {
            return Err(bad(format!(
                "unsupported reasoning_format {other:?} (expected \"deepseek\" or \"none\")"
            )));
        }
        None => sched.reasoning_split,
    };

    let cache_prompt = match root.get("cache_prompt").filter(|v| !v.is_null()) {
        None => true,
        Some(v) => v.as_bool().ok_or_else(|| bad("\"cache_prompt\" must be a boolean".into()))?,
    };
    let cache_prefix_tokens = match root.get("cache_prefix_tokens").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| bad("\"cache_prefix_tokens\" must be a non-negative integer".into()))?;
            let n = usize::try_from(n).map_err(|_| bad("\"cache_prefix_tokens\" overflow".into()))?;
            (n > 0).then_some(n)
        }
    };

    let grammar = parse_response_grammar(root)?;

    Ok(ParsedGenOpts {
        params,
        custom_dry_breakers,
        seed,
        max_tokens,
        stream,
        include_usage,
        stop_strings,
        split_reasoning,
        cache_prompt,
        cache_prefix_tokens,
        grammar,
        lora: sched.lora.request_key(root)?,
    })
}

fn parse_response_grammar(
    root: &Json,
) -> std::result::Result<Option<crate::grammar::Grammar>, (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    if let Some(g_val) = root.get("grammar").filter(|v| !v.is_null()) {
        let g_str = g_val
            .as_str()
            .ok_or_else(|| bad("\"grammar\" must be a GBNF string".into()))?;
        let compiled =
            crate::grammar::cached_compile_gbnf(g_str).map_err(|e| bad(e.to_string()))?;
        return Ok(Some(compiled));
    }
    if let Some(js_val) = root.get("json_schema").filter(|v| !v.is_null()) {
        let compiled =
            crate::grammar::cached_compile_json_schema(js_val).map_err(|e| bad(e.to_string()))?;
        return Ok(Some(compiled));
    }
    let Some(rf) = root.get("response_format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    if let Some(s) = rf.as_str() {
        return match s {
            "json" | "json_object" => crate::grammar::cached_compile_json_object_grammar()
                .map(Some)
                .map_err(|e| bad(e.to_string())),
            "text" => Ok(None),
            other => Err(bad(format!("unsupported response_format {other:?}"))),
        };
    }
    let ty = rf
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| bad("\"response_format.type\" must be a string".into()))?;
    match ty {
        "text" => Ok(None),
        "json_object" => {
            if let Some(sch) = rf.get("schema").filter(|v| !v.is_null()) {
                let compiled = crate::grammar::cached_compile_json_schema(sch)
                    .map_err(|e| bad(e.to_string()))?;
                Ok(Some(compiled))
            } else {
                crate::grammar::cached_compile_json_object_grammar()
                    .map(Some)
                    .map_err(|e| bad(e.to_string()))
            }
        }
        "json_schema" => {
            let js_obj = rf.get("json_schema").unwrap_or(rf);
            let schema = js_obj
                .get("schema")
                .ok_or_else(|| bad("\"response_format.json_schema.schema\" is required".into()))?;
            let compiled = crate::grammar::cached_compile_json_schema(schema)
                .map_err(|e| bad(e.to_string()))?;
            Ok(Some(compiled))
        }
        other => Err(bad(format!(
            "unsupported response_format.type {other:?} (expected \"text\", \"json_object\", or \"json_schema\")"
        ))),
    }
}

#[cfg(test)]
mod subspace_tests {
    use super::*;
    use crate::steer::bank::{HookPoint, test_bank};

    #[test]
    fn subspace_http_accepts_canonical_selection_and_off_forms() {
        let bank = test_bank(2, crate::Device::Cpu, HookPoint::ReadoutPostNorm);
        let off = |s| parse_subspace(Some(&crate::json::parse(s).unwrap()), Some(&bank)).unwrap().is_off();
        assert!(parse_subspace(None, None).unwrap().is_off());
        assert!(off("null"));
        assert!(off(r#""off""#));
        assert!(off(r#"{"entries":[]}"#));
        assert!(off(r#"{"entries":[{"id":1,"alpha":0},{"name":"second","alpha":-0.0}]}"#));
        assert!(!off(r#"{"entries":[{"id":1,"name":"first","alpha":4},{"name":"second","alpha":-4}]}"#));
        let raw = crate::json::parse(r#"{"entries":[{"id":1,"alpha":1}]}"#).unwrap();
        let (_, _, msg) = parse_subspace(Some(&raw), None).err().unwrap();
        assert_eq!(msg, "subspace entries require a loaded subspace bank");
    }

    #[test]
    fn subspace_http_rejects_bad_schema_duplicate_ids_and_invalid_strength() {
        let bank = test_bank(2, crate::Device::Cpu, HookPoint::ReadoutPostNorm);
        let check = |raw: &Json, message: &str| {
            let (status, code, error) = parse_subspace(Some(raw), Some(&bank)).err().unwrap();
            assert_eq!((status, code), (400, "invalid_request_error"));
            assert!(error.ends_with(message), "{error:?}");
        };
        for (raw, message) in [
            ("[]", r#""subspace" must be an object or "off""#),
            (r#""on""#, r#""subspace" must be an object or "off""#),
            (r#"{"extra":true}"#, "subspace contains an unknown field"),
            (r#"{"entries":null}"#, "subspace.entries must be an array"),
            (r#"{"entries":[0]}"#, "subspace.entries items must be objects"),
            (r#"{"entries":[{"extra":0}]}"#, "subspace entry contains an unknown field"),
            (r#"{"entries":[{"id":4294967296}]}"#, "subspace entry id must be a 32-bit unsigned integer"),
            (r#"{"entries":[{"name":""}]}"#, "subspace entry name must be a non-empty string"),
            (r#"{"entries":[{"alpha":1}]}"#, "subspace entry requires id or name"),
            (r#"{"entries":[{"id":9,"alpha":1}]}"#, "subspace entry has an unknown id"),
            (r#"{"entries":[{"name":"third","alpha":1}]}"#, "subspace entry has an unknown name"),
            (r#"{"entries":[{"id":1,"name":"second","alpha":1}]}"#, "subspace entry id and name do not match"),
            (r#"{"entries":[{"id":1,"alpha":0},{"name":"first","alpha":1}]}"#, "subspace.entries contains a duplicate id"),
            (r#"{"entries":[{"id":1}]}"#, "subspace entry alpha must be finite and within [-4, 4]"),
            (r#"{"entries":[{"id":1,"alpha":4.000000001}]}"#, "subspace entry alpha must be finite and within [-4, 4]"),
            (r#"{"entries":[{"id":1,"alpha":-5}]}"#, "subspace entry alpha must be finite and within [-4, 4]"),
            (r#"{"entries":[0,0,0,0,0,0,0,0,0]}"#, "subspace.entries supports at most 8 entries"),
        ] {
            check(&crate::json::parse(raw).unwrap(), message);
        }
        for alpha in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(validate_alpha(alpha).is_err());
        }
        let trunk = test_bank(2, crate::Device::Cpu, HookPoint::TrunkLayers);
        let raw = crate::json::parse(r#"{"entries":[{"id":1,"alpha":1}]}"#).unwrap();
        let (status, _, error) = parse_subspace(Some(&raw), Some(&trunk)).err().unwrap();
        assert_eq!((status, error.as_str()), (400, "subspace: trunk execution is not supported"));
    }
}
