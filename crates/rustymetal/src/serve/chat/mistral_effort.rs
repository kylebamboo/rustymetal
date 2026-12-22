//! Mistral `reasoning_effort` policies for Small 4 (`none` | `high`, default `none`) and
//! `v15` / NemoChonk (`low` | `high` | `max`, default `high`).
//!
//! Both templates emit `[MODEL_SETTINGS]{"reasoning_effort": ...}`, so Small 4 is disambiguated
//! from `v15` by the allowed levels present in the Jinja source (`low` / `max` => `v15`, else
//! Small 4). Unknown effort words are left untouched so the template reports them.

use crate::tokenizer::jinja::Value;
use std::collections::HashMap;

/// Whether a chat template source is Mistral `v15` (`low` | `high` | `max`, default `high`).
pub(super) fn is_v15_template(src: &str) -> bool {
    src.contains("[MODEL_SETTINGS]")
        && src.contains("reasoning_effort")
        && (src.contains("'max'")
            || src.contains("\"max\"")
            || src.contains("'low'")
            || src.contains("\"low\""))
}

/// Detect `(is_small4, is_v15)` from a Jinja template source.
pub(super) fn detect(src: &str) -> (bool, bool) {
    let v15 = is_v15_template(src);
    let s4 = !v15 && src.contains("[MODEL_SETTINGS]") && src.contains("reasoning_effort");
    (s4, v15)
}

/// Map an OpenAI effort word onto Small 4's two levels (`none` | `high`).
pub(super) fn level(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => Some("none"),
        "medium" | "high" | "xhigh" | "max" => Some("high"),
        _ => None,
    }
}

/// Map an OpenAI effort word onto `v15`'s three levels (`low` | `high` | `max`).
pub(super) fn v15_level(word: &str) -> Option<&'static str> {
    match word.to_ascii_lowercase().as_str() {
        "none" | "off" | "minimal" | "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "xhigh" | "max" => Some("max"),
        _ => None,
    }
}

/// Normalize `reasoning_effort` for Small 4 (`none` | `high`) or `v15` (`low` | `high` | `max`,
/// default `high`).
pub(super) fn normalize_for(
    small4: bool,
    v15: bool,
    ctx: &mut HashMap<String, Value>,
    disable_thinking: bool,
) {
    if small4 {
        if let Some(Value::Str(s)) = ctx.get("reasoning_effort")
            && let Some(l) = level(s)
        {
            ctx.insert("reasoning_effort".into(), Value::Str(l.into()));
        }
    } else if v15 {
        if let Some(Value::Str(s)) = ctx.get("reasoning_effort") {
            if let Some(l) = v15_level(s) {
                ctx.insert("reasoning_effort".into(), Value::Str(l.into()));
            }
        } else if disable_thinking {
            ctx.insert("reasoning_effort".into(), Value::Str("low".into()));
        } else {
            ctx.insert("reasoning_effort".into(), Value::Str("high".into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_map_onto_none_and_high() {
        for (w, l) in [
            ("None", "none"),
            ("off", "none"),
            ("minimal", "none"),
            ("LOW", "none"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "high"),
            ("max", "high"),
        ] {
            assert_eq!(level(w), Some(l), "{w}");
        }
        assert_eq!(level("bogus"), None);
        let mut ctx = HashMap::new();
        ctx.insert("reasoning_effort".into(), Value::Str("medium".into()));
        normalize_for(true, false, &mut ctx, false);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "high"));
        ctx.insert("reasoning_effort".into(), Value::Str("bogus".into()));
        normalize_for(true, false, &mut ctx, false);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "bogus"));
    }

    #[test]
    fn v15_preserves_low_high_max_small4_unchanged() {
        let small4_src = r#"[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort | default('none') }}"}{% if reasoning_effort not in ['none', 'high'] %}err{% endif %}"#;
        let v15_src = r#"[MODEL_SETTINGS]{"reasoning_effort": "{{ reasoning_effort | default('high') }}"}{% if reasoning_effort not in ['low', 'high', 'max'] %}err{% endif %}"#;
        assert_eq!(detect(small4_src), (true, false));
        assert_eq!(detect(v15_src), (false, true));
        assert_eq!(detect("plain template"), (false, false));

        for (w, l) in [
            ("none", "low"),
            ("off", "low"),
            ("minimal", "low"),
            ("low", "low"),
            ("medium", "high"),
            ("high", "high"),
            ("xhigh", "max"),
            ("MAX", "max"),
        ] {
            assert_eq!(v15_level(w), Some(l), "{w}");
        }
        assert_eq!(v15_level("bogus"), None);

        // Omitted defaults to "high" on v15, and "low" when thinking is disabled.
        let mut ctx = HashMap::new();
        normalize_for(false, true, &mut ctx, false);
        assert!(matches!(ctx.get("reasoning_effort"), Some(Value::Str(s)) if s == "high"));

        let mut ctx_dis = HashMap::new();
        normalize_for(false, true, &mut ctx_dis, true);
        assert!(matches!(ctx_dis.get("reasoning_effort"), Some(Value::Str(s)) if s == "low"));

        // Explicit low / high / max preserved on v15 (not crushed to none / high like Small 4).
        for want in ["low", "high", "max"] {
            let mut c = HashMap::new();
            c.insert("reasoning_effort".into(), Value::Str(want.into()));
            normalize_for(false, true, &mut c, false);
            assert!(matches!(c.get("reasoning_effort"), Some(Value::Str(s)) if s == want));
        }
    }
}
