use super::super::http::HttpRequest;
use super::super::loop_guard::{GuardRequest, LoopGuardConfig, Wire};
use crate::json::{self, Json};

pub(super) const THINK_LEVELS: [&str; 4] = ["low", "medium", "high", "max"];

pub(super) fn parse_body(req: &HttpRequest) -> Result<Json, (u16, String)> {
    let text = std::str::from_utf8(&req.body)
        .map_err(|_| (400, "request body is not valid UTF-8".to_string()))?;
    json::parse(text).map_err(|e| (400, format!("invalid JSON: {e:?}")))
}

pub(crate) fn parse_generation_body(
    req: &HttpRequest,
    config: Option<&LoopGuardConfig>,
) -> Result<(Json, Option<GuardRequest>), (u16, String)> {
    let mut root = parse_body(req)?;
    let guard = GuardRequest::resolve(config, &root, Wire::Ollama)
        .map_err(|(code, _, message)| (code, message))?;
    // Resolve against the wire fields before synthesizing a Jinja template alias.
    let has_effort = if config.is_some_and(|cfg| cfg.effort_elasticity) {
        [
            root.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")),
            root.get("reasoning_effort"),
            root.get("effort"),
        ].into_iter().flatten().any(|v| !v.is_null())
    } else {
        root.get("reasoning_effort").is_some()
    };
    if !has_effort {
        let level = root.get("think").and_then(Json::as_str).map(str::to_ascii_lowercase)
            .filter(|l| THINK_LEVELS.contains(&l.as_str()));
        if let (Some(level), Json::Object(entries)) = (level, &mut root) {
            // Elasticity treats an explicit null as absent. Replace it so get() sees the alias.
            if let Some((_, value)) = entries.iter_mut().find(|(key, _)| key == "reasoning_effort") {
                *value = Json::String(level);
            } else {
                entries.push(("reasoning_effort".into(), Json::String(level)));
            }
        }
    }
    Ok((root, guard))
}
