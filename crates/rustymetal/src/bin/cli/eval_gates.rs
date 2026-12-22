//! Deterministic `eval-v1` correctness gates (`code`, `math`, `niah`, `tool_call`) for
//! `rustymetal bench --eval` (`docs/FP_CONTRACT_EVAL.md`).
//!
//! All 4 gates ALWAYS run in `ExecMode::Exact`, strictly sequential (`batch=1`, `tq=1`, `mtp=0`),
//! with pinned neutral greedy sampling (`temperature=0.0`, `seed=0`, `enable_thinking=false`,
//! ignoring user `--chat-template-kwargs`).

use rustymetal::json::{self, Json};
use rustymetal::nn::LlamaModel;
use rustymetal::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustymetal::serve::chat::{ChatMessage, ChatRenderConfig, ThoughtProtocol};
use rustymetal::serve::stream::{TokenStreamDecoder, default_stop_token_ids};
use rustymetal::serve::tools::{ParsedToolCall, ToolChoice, ToolDef, ToolFamily, ToolStreamParser};
use rustymetal::sha256::sha256_hex;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, ExecMode, MatmulImpl};
use std::time::Instant;

pub const EVAL_SUITE_VERSION: &str = "eval-v1";
pub const EVAL_PREIMAGE_HEADER: &str = "rustymetal-eval-v1\n";
pub const REQUIRED_GATES: [&str; 4] = ["code", "math", "niah", "tool_call"];
/// Fixed UTC timestamp (`2026-01-01T00:00:00Z`) pinned for Jinja `strftime_now(...)` in `eval-v1`.
pub const EVAL_FIXED_NOW_UNIX_SECS: i64 = 1_767_225_600;

pub const NIAH_NEEDLE: &str = "7391-OMEGA";

const CODE_MAX_TOKENS: usize = 128;
const MATH_MAX_TOKENS: usize = 64;
const NIAH_MAX_TOKENS: usize = 32;
const TOOL_CALL_MAX_TOKENS: usize = 128;

const CODE_SYSTEM: &str =
    "You are a concise coding assistant. Reply with only the requested code.";
const CODE_USER: &str =
    "Write a Python function `def fib(n):` that returns the nth Fibonacci number (with fib(0)=0, fib(1)=1) using an iterative loop.";

const MATH_SYSTEM: &str = "You are a precise calculator. Reply with only the final integer.";
const MATH_USER: &str =
    "Compute (37 * 29) + (144 / 12) - 85. Reply with only the final integer.";

const NIAH_SYSTEM: &str =
    "You are a helpful assistant. Answer strictly from the provided text.";

const TOOL_SYSTEM: &str =
    "You have access to tools. When a tool can answer the user's question, call it.";
const TOOL_USER: &str = "What is the current weather in Tokyo in celsius?";

/// Outcome of a single `eval-v1` gate.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalGateResult {
    pub gate_id: String,
    pub suite_version: String,
    pub passed: u8,
    pub tokens_generated: u32,
    pub elapsed_ms: f64,
    pub output_sha256: String,
}

/// Complete `eval-v1` run summary across all 4 sorted gates.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalSummary {
    pub suite_version: String,
    pub passed: u32,
    pub total: u32,
    pub eval_sha256: String,
    pub gates: Vec<EvalGateResult>,
}

/// Fail closed if `mode` is not `ExecMode::Exact`.
pub fn ensure_exact_mode(mode: ExecMode) -> Result<(), String> {
    if mode != ExecMode::Exact {
        return Err("bench: eval-v1 requires ExecMode::Exact".into());
    }
    Ok(())
}

/// Fail closed unless execution, attention, and matmul modes are all strictly `Exact`.
pub fn ensure_exact_execution(
    exec_mode: ExecMode,
    attn_impl: AttnImpl,
    matmul_impl: MatmulImpl,
) -> Result<(), String> {
    ensure_exact_mode(exec_mode)?;
    if attn_impl != AttnImpl::Exact || matmul_impl != MatmulImpl::Exact {
        return Err("bench: eval-v1 requires ExecMode::Exact".into());
    }
    Ok(())
}

/// Fail closed if the `niah` gate prompt exceeds the configured context window (never truncate).
pub fn check_niah_context(prompt_tokens: usize, ctx_len: usize) -> Result<(), String> {
    if prompt_tokens > ctx_len {
        return Err(format!(
            "bench: eval-v1 gate niah: prompt exceeds model context ({prompt_tokens} > {ctx_len})"
        ));
    }
    Ok(())
}

/// Construct the literal deterministic `niah` haystack prompt with pinned 50% needle depth.
pub fn niah_user_prompt() -> String {
    let mut out = String::from("Read the following archival notes carefully:\n\n");
    for i in 1..=12 {
        out.push_str(&format!(
            "Note {i:02}: The regional archive cataloged routine weather measurements and ledger entries for sector {i:02} without incident.\n"
        ));
    }
    out.push_str("The secret verification code is 7391-OMEGA.\n");
    for i in 13..=24 {
        out.push_str(&format!(
            "Note {i:02}: The regional archive cataloged routine weather measurements and ledger entries for sector {i:02} without incident.\n"
        ));
    }
    out.push_str(
        "\nWhat is the secret verification code mentioned in the text? Reply with only the code.",
    );
    out
}

/// Literal `tool_call` gate tool declaration (`get_weather`).
pub fn eval_tool_def() -> ToolDef {
    let params = Json::Object(vec![
        ("type".into(), Json::String("object".into())),
        (
            "properties".into(),
            Json::Object(vec![
                (
                    "city".into(),
                    Json::Object(vec![("type".into(), Json::String("string".into()))]),
                ),
                (
                    "unit".into(),
                    Json::Object(vec![
                        ("type".into(), Json::String("string".into())),
                        (
                            "enum".into(),
                            Json::Array(vec![
                                Json::String("celsius".into()),
                                Json::String("fahrenheit".into()),
                            ]),
                        ),
                    ]),
                ),
            ]),
        ),
        (
            "required".into(),
            Json::Array(vec![
                Json::String("city".into()),
                Json::String("unit".into()),
            ]),
        ),
        ("additionalProperties".into(), Json::Bool(false)),
    ]);
    ToolDef {
        name: "get_weather".into(),
        description: "Get the current weather for a city.".into(),
        parameters: params,
        strict: false,
    }
}

/// Expected tool-call JSON arguments for `get_weather`.
pub fn expected_tool_args() -> Json {
    Json::Object(vec![
        ("city".into(), Json::String("Tokyo".into())),
        ("unit".into(), Json::String("celsius".into())),
    ])
}

/// Key-order-independent JSON structural equality (sorts object entries by key before comparing).
pub fn json_eq_sorted_keys(a: &Json, b: &Json) -> bool {
    match (a, b) {
        (Json::Null, Json::Null) => true,
        (Json::Bool(x), Json::Bool(y)) => x == y,
        (Json::String(x), Json::String(y)) => x == y,
        (Json::Number(x), Json::Number(y)) => {
            if x == y {
                return true;
            }
            match (x.as_f64(), y.as_f64()) {
                (Some(fx), Some(fy)) if fx.is_finite() && fy.is_finite() => fx == fy,
                _ => false,
            }
        }
        (Json::Array(xa), Json::Array(xb)) => {
            xa.len() == xb.len()
                && xa
                    .iter()
                    .zip(xb.iter())
                    .all(|(ea, eb)| json_eq_sorted_keys(ea, eb))
        }
        (Json::Object(oa), Json::Object(ob)) => {
            if oa.len() != ob.len() {
                return false;
            }
            let mut sa: Vec<(&str, &Json)> = oa.iter().map(|(k, v)| (k.as_str(), v)).collect();
            let mut sb: Vec<(&str, &Json)> = ob.iter().map(|(k, v)| (k.as_str(), v)).collect();
            sa.sort_by(|x, y| x.0.as_bytes().cmp(y.0.as_bytes()));
            sb.sort_by(|x, y| x.0.as_bytes().cmp(y.0.as_bytes()));
            sa.iter()
                .zip(sb.iter())
                .all(|((ka, va), (kb, vb))| ka == kb && json_eq_sorted_keys(va, vb))
        }
        _ => false,
    }
}

/// Pass criterion (`0 | 1`) for the `code` gate.
pub fn evaluate_code_output(text: &str) -> bool {
    let has_def = text.contains("def fib(");
    let has_return = text.contains("return");
    let has_loop = text.contains("for ") || text.contains("while ");
    let has_base = text.contains('0') && text.contains('1');
    has_def && has_return && has_loop && has_base
}

/// Pass criterion (`0 | 1`) for the `math` gate (`(37 * 29) + (144 / 12) - 85 == 1000`).
pub fn evaluate_math_output(text: &str) -> bool {
    let mut last_int: Option<i64> = None;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let sign_start = if bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()
        {
            let s = i;
            i += 1;
            Some(s)
        } else {
            None
        };
        if bytes[i].is_ascii_digit() {
            let start = sign_start.unwrap_or(i);
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
                i += 1;
            }
            let cleaned: String = text[start..i].chars().filter(|&c| c != ',').collect();
            if let Ok(v) = cleaned.parse::<i64>() {
                last_int = Some(v);
            }
        } else {
            i += 1;
        }
    }
    last_int == Some(1000)
}

/// Pass criterion (`0 | 1`) for the `niah` gate (`7391-OMEGA`).
pub fn evaluate_niah_output(text: &str) -> bool {
    text.contains(NIAH_NEEDLE)
}

/// Pass criterion (`0 | 1`) for the `tool_call` gate using sorted-key JSON comparison.
pub fn evaluate_tool_call_calls(calls: &[ParsedToolCall]) -> bool {
    let expected = expected_tool_args();
    calls.iter().any(|c| {
        c.name == "get_weather"
            && json::parse(&c.arguments_json)
                .ok()
                .is_some_and(|parsed| json_eq_sorted_keys(&parsed, &expected))
    })
}

/// Parse raw assistant text with `ToolStreamParser` for `family` and check `get_weather`.
pub fn evaluate_tool_call_output(text: &str, family: ToolFamily) -> bool {
    let mut parser = ToolStreamParser::new(true, family, vec![eval_tool_def()], 1);
    let _ = parser.push(text);
    let _ = parser.finish();
    evaluate_tool_call_calls(parser.completed_calls())
}

fn is_hex64_lower(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Compute `eval_sha256` over the 4 sorted `eval-v1` gate records (`elapsed_ms` excluded).
pub fn compute_eval_sha256(gates: &[EvalGateResult]) -> Result<String, String> {
    if gates.len() != REQUIRED_GATES.len() {
        return Err(format!(
            "bench: eval-v1 requires {} gates, got {}",
            REQUIRED_GATES.len(),
            gates.len()
        ));
    }
    let mut sorted: Vec<&EvalGateResult> = gates.iter().collect();
    sorted.sort_by(|a, b| a.gate_id.as_bytes().cmp(b.gate_id.as_bytes()));
    for (i, &req) in REQUIRED_GATES.iter().enumerate() {
        let g = sorted[i];
        if g.gate_id != req {
            return Err(format!(
                "bench: eval-v1 gate set mismatch (expected {req:?}, got {:?})",
                g.gate_id
            ));
        }
        if g.suite_version != EVAL_SUITE_VERSION {
            return Err(format!(
                "bench: eval-v1 gate {} has invalid suite_version {:?}",
                g.gate_id, g.suite_version
            ));
        }
        if g.passed > 1 {
            return Err(format!(
                "bench: eval-v1 gate {} has invalid passed value {}",
                g.gate_id, g.passed
            ));
        }
        if !is_hex64_lower(&g.output_sha256) {
            return Err(format!(
                "bench: eval-v1 gate {} has invalid output_sha256 {:?}",
                g.gate_id, g.output_sha256
            ));
        }
    }

    let mut preimage = String::from(EVAL_PREIMAGE_HEADER);
    for g in sorted {
        preimage.push_str(&format!(
            "{}|{}|{}|{}|{}\n",
            g.suite_version, g.gate_id, g.passed, g.tokens_generated, g.output_sha256
        ));
    }
    Ok(sha256_hex(preimage.as_bytes()))
}

fn chat_messages(system: &str, user: &str) -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "system".into(),
            content: system.into(),
            reasoning: String::new(),
            cache_prefix_bytes: None,
        },
        ChatMessage {
            role: "user".into(),
            content: user.into(),
            reasoning: String::new(),
            cache_prefix_bytes: None,
        },
    ]
}

fn request_root_json(system: &str, user: &str, include_tool: bool) -> Json {
    let msgs = Json::Array(vec![
        Json::Object(vec![
            ("role".into(), Json::String("system".into())),
            ("content".into(), Json::String(system.into())),
        ]),
        Json::Object(vec![
            ("role".into(), Json::String("user".into())),
            ("content".into(), Json::String(user.into())),
        ]),
    ]);
    let mut fields = vec![
        ("messages".into(), msgs),
        ("enable_thinking".into(), Json::Bool(false)),
    ];
    if include_tool {
        let td = eval_tool_def();
        fields.push((
            "tools".into(),
            Json::Array(vec![Json::Object(vec![
                ("type".into(), Json::String("function".into())),
                (
                    "function".into(),
                    Json::Object(vec![
                        ("name".into(), Json::String(td.name)),
                        ("description".into(), Json::String(td.description)),
                        ("parameters".into(), td.parameters),
                    ]),
                ),
            ])]),
        ));
        fields.push(("tool_choice".into(), Json::String("auto".into())));
        fields.push(("parallel_tool_calls".into(), Json::Bool(false)));
    }
    Json::Object(fields)
}

/// Pinned neutral greedy sampler parameters (`docs/FP_CONTRACT_EVAL.md` §1).
pub fn neutral_greedy_sampler() -> SamplerChainParams {
    SamplerChainParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_keep: 1,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        dry_multiplier: 0.0,
        dry_base: 1.75,
        dry_allowed_length: 2,
        dry_penalty_last_n: -1,
        dry_sequence_breakers: Vec::new(),
        top_n_sigma: -1.0,
        typical_p: 1.0,
        min_p: 0.0,
        xtc_probability: 0.0,
        xtc_threshold: 0.1,
        mirostat: 0,
        mirostat_tau: 5.0,
        mirostat_eta: 0.1,
    }
}

fn decode_with_tool_tags(
    tok: &Tokenizer,
    kept: &[u32],
    protocol: ThoughtProtocol,
    family: ToolFamily,
) -> Result<String, String> {
    let mut decoder = TokenStreamDecoder::new(protocol, true, Vec::new());
    family.configure_decoder(&mut decoder, false);
    let mut out = String::new();
    for &id in kept {
        let step = decoder
            .push_token(tok, &[], id)
            .map_err(|e| format!("bench: eval-v1 tool decode failed: {e}"))?;
        out.push_str(&step.content_delta);
    }
    let (_, tail) = decoder
        .finish_on_length(tok)
        .map_err(|e| format!("bench: eval-v1 tool decode finish failed: {e}"))?;
    out.push_str(&tail);
    Ok(out)
}

fn run_single_gate(
    model: &LlamaModel,
    tok: &Tokenizer,
    prompt_tokens: &[u32],
    stop_ids: &[u32],
    max_tokens: usize,
) -> Result<(Vec<u32>, String, u32, f64, String), String> {
    let params = neutral_greedy_sampler();
    let mut state = SamplerState::new(&params, DryBreakers::default(), &[]);
    let mut cache = model.new_cache();
    let t0 = Instant::now();
    let raw_ids = model
        .generate_with_sampler_in(
            &mut cache,
            prompt_tokens,
            max_tokens,
            stop_ids,
            &params,
            &mut state,
            Key::new(0),
            |_| {},
        )
        .map_err(|e| format!("bench: eval-v1 generation failed: {e}"))?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Exclude terminating EOS/stop token from completion text and token count.
    let kept: Vec<u32> = match raw_ids.last() {
        Some(last) if stop_ids.contains(last) => raw_ids[..raw_ids.len() - 1].to_vec(),
        _ => raw_ids,
    };
    let text = tok
        .decode(&kept, true)
        .map_err(|e| format!("bench: eval-v1 detokenize failed: {e}"))?;
    let tokens_generated = u32::try_from(kept.len()).unwrap_or(u32::MAX);
    let output_sha256 = sha256_hex(text.as_bytes());
    Ok((kept, text, tokens_generated, elapsed_ms, output_sha256))
}

/// Run all 4 `eval-v1` gates sequentially under `ExecMode::Exact` (`batch=1, tq=1, mtp=0`).
pub fn run_eval_v1(
    model: &LlamaModel,
    tok: &Tokenizer,
    ctx_len: usize,
) -> Result<EvalSummary, String> {
    ensure_exact_execution(model.exec_mode, model.attn_impl, model.matmul_impl)?;

    let mut render = ChatRenderConfig::build(tok, model.qwen4.is_some(), true, None, None)
        .map_err(|e| format!("bench: eval-v1 chat render setup failed: {e}"))?;
    render.default_template = render
        .default_template
        .map(|t| t.with_fixed_now_unix_secs(EVAL_FIXED_NOW_UNIX_SECS));
    render.tool_use_template = render
        .tool_use_template
        .map(|t| t.with_fixed_now_unix_secs(EVAL_FIXED_NOW_UNIX_SECS));
    let family = ToolFamily::detect(tok, model.qwen4.is_some());
    let stop_ids = default_stop_token_ids(tok);

    let mut gates = Vec::with_capacity(4);

    // 1. code
    let code_root = request_root_json(CODE_SYSTEM, CODE_USER, false);
    let code_msgs = chat_messages(CODE_SYSTEM, CODE_USER);
    let code_enc = render
        .encode_openai_request(tok, &code_root, &code_msgs, &[], &ToolChoice::None, family, true)
        .map_err(|e| format!("bench: eval-v1 gate code encode failed: {e}"))?;
    let (_, code_txt, code_toks, code_ms, code_sha) =
        run_single_gate(model, tok, &code_enc.tokens, &stop_ids, CODE_MAX_TOKENS)?;
    gates.push(EvalGateResult {
        gate_id: "code".into(),
        suite_version: EVAL_SUITE_VERSION.into(),
        passed: u8::from(evaluate_code_output(&code_txt)),
        tokens_generated: code_toks,
        elapsed_ms: code_ms,
        output_sha256: code_sha,
    });

    // 2. math
    let math_root = request_root_json(MATH_SYSTEM, MATH_USER, false);
    let math_msgs = chat_messages(MATH_SYSTEM, MATH_USER);
    let math_enc = render
        .encode_openai_request(tok, &math_root, &math_msgs, &[], &ToolChoice::None, family, true)
        .map_err(|e| format!("bench: eval-v1 gate math encode failed: {e}"))?;
    let (_, math_txt, math_toks, math_ms, math_sha) =
        run_single_gate(model, tok, &math_enc.tokens, &stop_ids, MATH_MAX_TOKENS)?;
    gates.push(EvalGateResult {
        gate_id: "math".into(),
        suite_version: EVAL_SUITE_VERSION.into(),
        passed: u8::from(evaluate_math_output(&math_txt)),
        tokens_generated: math_toks,
        elapsed_ms: math_ms,
        output_sha256: math_sha,
    });

    // 3. niah (fail closed if prompt exceeds ctx_len — never truncate needle)
    let niah_user = niah_user_prompt();
    let niah_root = request_root_json(NIAH_SYSTEM, &niah_user, false);
    let niah_msgs = chat_messages(NIAH_SYSTEM, &niah_user);
    let niah_enc = render
        .encode_openai_request(tok, &niah_root, &niah_msgs, &[], &ToolChoice::None, family, true)
        .map_err(|e| format!("bench: eval-v1 gate niah encode failed: {e}"))?;
    check_niah_context(niah_enc.tokens.len(), ctx_len)?;
    let (_, niah_txt, niah_toks, niah_ms, niah_sha) =
        run_single_gate(model, tok, &niah_enc.tokens, &stop_ids, NIAH_MAX_TOKENS)?;
    gates.push(EvalGateResult {
        gate_id: "niah".into(),
        suite_version: EVAL_SUITE_VERSION.into(),
        passed: u8::from(evaluate_niah_output(&niah_txt)),
        tokens_generated: niah_toks,
        elapsed_ms: niah_ms,
        output_sha256: niah_sha,
    });

    // 4. tool_call
    let tool_defs = vec![eval_tool_def()];
    let tool_root = request_root_json(TOOL_SYSTEM, TOOL_USER, true);
    let tool_msgs = chat_messages(TOOL_SYSTEM, TOOL_USER);
    let tool_enc = render
        .encode_openai_request(
            tok,
            &tool_root,
            &tool_msgs,
            &tool_defs,
            &ToolChoice::Auto,
            family,
            true,
        )
        .map_err(|e| format!("bench: eval-v1 gate tool_call encode failed: {e}"))?;
    let (tool_ids, _tool_txt, tool_toks, tool_ms, tool_sha) =
        run_single_gate(model, tok, &tool_enc.tokens, &stop_ids, TOOL_CALL_MAX_TOKENS)?;
    let tool_stream_txt = decode_with_tool_tags(tok, &tool_ids, tool_enc.protocol, family)?;
    gates.push(EvalGateResult {
        gate_id: "tool_call".into(),
        suite_version: EVAL_SUITE_VERSION.into(),
        passed: u8::from(evaluate_tool_call_output(&tool_stream_txt, family)),
        tokens_generated: tool_toks,
        elapsed_ms: tool_ms,
        output_sha256: tool_sha,
    });

    let passed: u32 = gates.iter().map(|g| u32::from(g.passed)).sum();
    let total = gates.len() as u32;
    let eval_sha256 = compute_eval_sha256(&gates)?;
    Ok(EvalSummary {
        suite_version: EVAL_SUITE_VERSION.into(),
        passed,
        total,
        eval_sha256,
        gates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_v1_refuses_flash_attention_and_non_exact_matmul() {
        let want = Err("bench: eval-v1 requires ExecMode::Exact".into());
        assert_eq!(
            ensure_exact_execution(ExecMode::Exact, AttnImpl::Flash, MatmulImpl::Exact),
            want
        );
        assert_eq!(
            ensure_exact_execution(ExecMode::Exact, AttnImpl::Exact, MatmulImpl::SplitK),
            want
        );
        assert_eq!(
            ensure_exact_execution(ExecMode::Fast, AttnImpl::Exact, MatmulImpl::Exact),
            want
        );
        assert_eq!(
            ensure_exact_execution(ExecMode::Exact, AttnImpl::Exact, MatmulImpl::Exact),
            Ok(())
        );
    }
}
