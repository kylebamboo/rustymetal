use super::{RlConfig, invalid};
use crate::Result;
use crate::dpo::chat::ChatDelimiters;
use crate::json;
use crate::sha256::Sha256;
use crate::tokenizer::Tokenizer;

/// Encoded causal prefix and its judge-visible identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RlPrompt {
    pub id: String,
    pub tokens: Vec<u32>,
}

pub fn parse_rl_prompts(
    text: &str,
    tokenizer: &Tokenizer,
    delimiters: ChatDelimiters,
    config: &RlConfig,
    context: usize,
) -> Result<Vec<RlPrompt>> {
    let mut prompts = Vec::new();
    for (offset, line) in text.lines().enumerate() {
        let row = offset + 1;
        let bad_row = || invalid(format_args!("invalid prompt dataset at row {row}"));
        let value = json::parse(line).map_err(|_| bad_row())?;
        let object = value.as_object().ok_or_else(bad_row)?;
        if object
            .iter()
            .any(|(key, _)| !matches!(key.as_str(), "prompt" | "prompt_id"))
        {
            return Err(bad_row());
        }
        let prompt = value
            .get("prompt")
            .and_then(json::Json::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(bad_row)?;
        let id = match value.get("prompt_id") {
            Some(id) => id.as_str().ok_or_else(bad_row)?.to_owned(),
            None => format!("row_{row}"),
        };
        let tokens = delimiters.encode_prompt(tokenizer, prompt)?;
        if tokens.is_empty() {
            return Err(bad_row());
        }
        if tokens
            .len()
            .saturating_add(config.rollout_max_tokens as usize)
            > context
        {
            return Err(invalid(format_args!(
                "--rollout-max-tokens exceeds model context with prompt at row {row}"
            )));
        }
        prompts.push(RlPrompt { id, tokens });
    }
    if prompts.is_empty() {
        return Err(invalid("empty prompt dataset"));
    }
    Ok(prompts)
}

pub fn rl_dataset_sha256(prompts: &[RlPrompt], delimiters: ChatDelimiters) -> String {
    let mut digest = Sha256::new();
    digest.update(b"rustymetal.rl-trainer.dataset.v1");
    for piece in [
        delimiters.user_open,
        delimiters.assistant_open,
        delimiters.turn_close,
    ] {
        digest.update_u64_le(piece.len() as u64);
        digest.update(piece.as_bytes());
    }
    digest.update_u64_le(prompts.len() as u64);
    for prompt in prompts {
        digest.update_u64_le(prompt.id.len() as u64);
        digest.update(prompt.id.as_bytes());
        digest.update_u64_le(prompt.tokens.len() as u64);
        for &token in &prompt.tokens {
            digest.update_u32_le(token);
        }
    }
    digest.finalize_hex()
}

/// Bind model and tokenizer bytes with no tensor mappings, including all split GGUF shards.
pub fn rl_model_and_tokenizer_sha256(path: &std::path::Path) -> Result<(String, String)> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return crate::dpo::ref_cache::model_and_tokenizer_sha256(path);
    }
    crate::lora::train_probe::rollout_header::gguf_checkpoint_digests(path)
}
