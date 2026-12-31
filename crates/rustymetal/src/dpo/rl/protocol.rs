//! Strict reward schemas and bounded JSONL framing.

use super::{canonical_zero, invalid_payload};
use crate::Result;
use crate::json::{self, Json};
use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

pub const MAX_REWARD_REQ_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_REWARD_RESP_BYTES: usize = 4 * 1024 * 1024;
pub(super) const MAX_REWARD_COMPONENTS: usize = 64;
pub(super) const MAX_REWARD_COMPONENT_KEY_BYTES: usize = 128;
const MAX_REWARD_SPANS_PER_ROLLOUT: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    LoopGuard,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::LoopGuard => "loop_guard",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rollout {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub finish: FinishReason,
    pub thought_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RewardRequest {
    pub prompt_id: String,
    pub group: Vec<Rollout>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TokenSpan {
    pub start: usize,
    pub end: usize,
    pub delta: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RewardResult {
    pub idx: usize,
    pub scalar: Option<f32>,
    pub components: Option<BTreeMap<String, f32>>,
    pub token_spans: Vec<TokenSpan>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RewardResponse {
    pub results: Vec<RewardResult>,
}

#[derive(Debug)]
pub(super) enum FrameError {
    Invalid,
    IdMismatch,
}

#[derive(Default)]
struct BoundedLine(String);

impl fmt::Write for BoundedLine {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if text.len() > MAX_REWARD_REQ_BYTES - self.0.len() {
            return Err(fmt::Error);
        }
        self.0.push_str(text);
        Ok(())
    }
}

impl BoundedLine {
    fn string(&mut self, value: &str) -> fmt::Result {
        self.write_char('"')?;
        for c in value.chars() {
            match c {
                '"' => self.write_str("\\\"")?,
                '\\' => self.write_str("\\\\")?,
                '\n' => self.write_str("\\n")?,
                '\r' => self.write_str("\\r")?,
                c if c <= '\u{1f}' => write!(self, "\\u{:04x}", u32::from(c))?,
                c => self.write_char(c)?,
            }
        }
        self.write_char('"')
    }
}

impl RewardRequest {
    pub(super) fn encode(&self, req_id: u64, horizon: usize) -> Result<String> {
        if req_id == 0
            || self.group.len() < 2
            || self.group.iter().any(|rollout| {
                rollout.token_ids.is_empty()
                    || rollout.token_ids.len() > horizon
                    || rollout.thought_tokens > rollout.token_ids.len()
            })
        {
            return Err(invalid_payload());
        }
        let mut out = BoundedLine::default();
        self.write(req_id, &mut out)
            .map_err(|_| invalid_payload())?;
        out.0.push('\n');
        Ok(out.0)
    }

    fn write(&self, req_id: u64, out: &mut BoundedLine) -> fmt::Result {
        write!(out, "{{\"req_id\":{req_id},\"prompt_id\":")?;
        out.string(&self.prompt_id)?;
        out.write_str(",\"group\":[")?;
        for (idx, rollout) in self.group.iter().enumerate() {
            if idx != 0 {
                out.write_char(',')?;
            }
            write!(out, "{{\"idx\":{idx},\"text\":")?;
            out.string(&rollout.text)?;
            out.write_str(",\"token_ids\":[")?;
            for (pos, token) in rollout.token_ids.iter().enumerate() {
                if pos != 0 {
                    out.write_char(',')?;
                }
                write!(out, "{token}")?;
            }
            write!(
                out,
                "],\"finish\":\"{}\",\"thought_tokens\":{}}}",
                rollout.finish.as_str(),
                rollout.thought_tokens
            )?;
        }
        out.write_str("]}")
    }
}

pub(super) fn parse_response(
    bytes: &[u8],
    id: u64,
    request: &RewardRequest,
    weights: &BTreeMap<String, f32>,
) -> std::result::Result<RewardResponse, FrameError> {
    use FrameError::Invalid;
    if bytes.len() > MAX_REWARD_RESP_BYTES || bytes.contains(&b'\n') || bytes.contains(&b'\r') {
        return Err(Invalid);
    }
    let root = json::parse_bytes(bytes).map_err(|_| Invalid)?;
    require_keys(&root, &["req_id", "results"]).ok_or(Invalid)?;
    let response_id = root
        .get("req_id")
        .and_then(Json::as_u64)
        .filter(|&id| id > 0)
        .ok_or(Invalid)?;
    if response_id != id {
        return Err(FrameError::IdMismatch);
    }
    let items = root
        .get("results")
        .and_then(Json::as_array)
        .filter(|items| items.len() == request.group.len())
        .ok_or(Invalid)?;
    let mut response = RewardResponse {
        results: items
            .iter()
            .map(parse_result)
            .collect::<Option<_>>()
            .ok_or(Invalid)?,
    };
    response.validate(request, weights).map_err(|_| Invalid)?;
    Ok(response)
}

fn require_keys(value: &Json, allowed: &[&str]) -> Option<()> {
    value
        .as_object()?
        .iter()
        .all(|(key, _)| allowed.contains(&key.as_str()))
        .then_some(())
}

fn usize_field(value: &Json, name: &str) -> Option<usize> {
    usize::try_from(value.get(name)?.as_u64()?).ok()
}

fn reward_float(value: &Json) -> Option<f32> {
    let value = value.as_number()?.as_str().parse::<f32>().ok()?;
    value.is_finite().then(|| canonical_zero(value))
}

fn parse_result(value: &Json) -> Option<RewardResult> {
    require_keys(
        value,
        &["idx", "scalar", "components", "token_spans", "meta"],
    )?;
    let scalar = match value.get("scalar") {
        Some(value) => Some(reward_float(value)?),
        None => None,
    };
    let components = match value.get("components") {
        Some(value) => {
            let items = value.as_object()?;
            if items.len() > MAX_REWARD_COMPONENTS {
                return None;
            }
            Some(
                items
                    .iter()
                    .map(|(key, value)| {
                        if key.is_empty() || key.len() > MAX_REWARD_COMPONENT_KEY_BYTES {
                            return None;
                        }
                        Some((key.clone(), reward_float(value)?))
                    })
                    .collect::<Option<_>>()?,
            )
        }
        None => None,
    };
    let token_spans = match value.get("token_spans") {
        Some(value) => {
            let items = value.as_array()?;
            if items.len() > MAX_REWARD_SPANS_PER_ROLLOUT {
                return None;
            }
            items.iter().map(parse_span).collect::<Option<_>>()?
        }
        None => Vec::new(),
    };
    if let Some(meta) = value.get("meta") {
        meta.as_object()?;
    }
    Some(RewardResult {
        idx: usize_field(value, "idx")?,
        scalar,
        components,
        token_spans,
    })
}

fn parse_span(value: &Json) -> Option<TokenSpan> {
    require_keys(value, &["start", "end", "delta"])?;
    Some(TokenSpan {
        start: usize_field(value, "start")?,
        end: usize_field(value, "end")?,
        delta: reward_float(value.get("delta")?)?,
    })
}

impl RewardResponse {
    pub(super) fn validate(
        &mut self,
        request: &RewardRequest,
        weights: &BTreeMap<String, f32>,
    ) -> Result<()> {
        if self.results.len() != request.group.len() {
            return Err(invalid_payload());
        }
        self.results.sort_unstable_by_key(|item| item.idx);
        for (idx, (item, rollout)) in self.results.iter_mut().zip(&request.group).enumerate() {
            if item.idx != idx || item.token_spans.len() > MAX_REWARD_SPANS_PER_ROLLOUT {
                return Err(invalid_payload());
            }
            match (&mut item.scalar, &mut item.components) {
                (Some(value), None) if weights.is_empty() => normalize_float(value)?,
                (None, Some(values)) if !weights.is_empty() && values.keys().eq(weights.keys()) => {
                    for value in values.values_mut() {
                        normalize_float(value)?;
                    }
                }
                _ => return Err(invalid_payload()),
            }
            for span in &mut item.token_spans {
                if span.start >= span.end || span.end > rollout.token_ids.len() {
                    return Err(invalid_payload());
                }
                normalize_float(&mut span.delta)?;
            }
        }
        Ok(())
    }
}

fn normalize_float(value: &mut f32) -> Result<()> {
    if !value.is_finite() {
        return Err(invalid_payload());
    }
    *value = canonical_zero(*value);
    Ok(())
}

#[cfg(test)]
fn request_fixture() -> RewardRequest {
    RewardRequest {
        prompt_id: "row_1".into(),
        group: vec![
            Rollout {
                text: "a\nλ".into(),
                token_ids: vec![0, 1],
                finish: FinishReason::Length,
                thought_tokens: 1,
            };
            2
        ],
    }
}

#[test]
fn strict_schema_refusals() -> Result<()> {
    let weights = BTreeMap::new();
    let request = request_fixture();
    let encoded = request.encode(1, 2)?;
    assert_eq!(encoded.lines().count(), 1);
    assert_eq!(
        json::parse(&encoded)?
            .get("prompt_id")
            .and_then(Json::as_str),
        Some("row_1")
    );
    let mut request_cap = request.clone();
    request_cap.prompt_id =
        "x".repeat(MAX_REWARD_REQ_BYTES - (encoded.len() - 1) + request.prompt_id.len());
    assert_eq!(request_cap.encode(1, 2)?.len(), MAX_REWARD_REQ_BYTES + 1);
    request_cap.prompt_id.push('x');
    assert!(request_cap.encode(1, 2).is_err());

    let valid = r#"{"req_id":1,"results":[{"idx":1,"scalar":-1e-40,"token_spans":[{"start":0,"end":2,"delta":0.25}],"meta":{"note":"λ"}},{"idx":0,"scalar":1}]}"#;
    let valid = valid.as_bytes();
    let response = parse_response(valid, 1, &request, &weights).map_err(|_| invalid_payload())?;
    assert_eq!(response.results[0].scalar, Some(1.0));
    assert_eq!(response.results[1].scalar.map(f32::to_bits), Some(0));
    let mut cap = valid.to_vec();
    cap.resize(MAX_REWARD_RESP_BYTES, b' ');
    assert!(parse_response(&cap, 1, &request, &weights).is_ok());
    cap.push(b' ');
    assert!(matches!(
        parse_response(&cap, 1, &request, &weights),
        Err(FrameError::Invalid)
    ));
    assert!(matches!(
        parse_response(valid, 2, &request, &weights),
        Err(FrameError::IdMismatch)
    ));
    for body in [
        r#"{"req_id":0,"results":[]}"#,
        r#"{"req_id":18446744073709551616,"results":[]}"#,
        r#"{"req_id":1,"req_id":2,"results":[]}"#,
        r#"{"req_id":1,"results":[],"unknown":true}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1},{"idx":0,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1},{"idx":2,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1},{"idx":1,"scalar":1e40}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1},{"idx":1,"scalar":2,"scalar":3}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1,"components":{}},{"idx":1,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1,"token_spans":[{"start":0,"end":3,"delta":1}]},{"idx":1,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1,"token_spans":[{"start":1,"end":1,"delta":1}]},{"idx":1,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1,"token_spans":[{"start":2,"end":1,"delta":1}]},{"idx":1,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1,"meta":null},{"idx":1,"scalar":2}]}"#,
        r#"{"req_id":1,"results":[{"idx":0,"scalar":1,"extra":2},{"idx":1,"scalar":2}]}"#,
    ] {
        assert!(
            matches!(
                parse_response(body.as_bytes(), 1, &request, &weights),
                Err(FrameError::Invalid)
            ),
            "{body}"
        );
    }
    let component_weights = BTreeMap::from([("a".into(), 1.0)]);
    let components = br#"{"req_id":1,"results":[{"idx":0,"components":{"a":1}},{"idx":1,"components":{"a":0}}]}"#;
    assert!(parse_response(components, 1, &request, &component_weights).is_ok());
    assert!(parse_response(components, 1, &request, &weights).is_err());
    assert!(
        parse_response(
            components,
            1,
            &request,
            &BTreeMap::from([("b".into(), 1.0)])
        )
        .is_err()
    );
    assert!(parse_response(b"\xff\n", 1, &request, &weights).is_err());
    Ok(())
}
