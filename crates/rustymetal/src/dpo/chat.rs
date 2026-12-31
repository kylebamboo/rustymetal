//! Chat-template detection and preference `(prompt, chosen, rejected)` / SFT `(prompt, response)`
//! JSONL encoding across all 7 `rustymetal` chat formats (ChatML, DeepSeek-R1, Llama 4, Llama 3,
//! Muse ATEM, Gemma 4, Inkling 2) plus `--raw`.

use super::PreferencePair;
use crate::json;
use crate::tokenizer::Tokenizer;
use crate::{Error, Result};

/// `(user_open, assistant_open)` and `turn_close` delimiters detected from a [`Tokenizer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ChatDelimiters {
    pub user_open: &'static str,
    pub assistant_open: &'static str,
    pub turn_close: &'static str,
}

impl ChatDelimiters {
    /// Auto-detect chat delimiters from `tok`'s special tokens, or `Err(Error::Format)` when
    /// none of the 7 known chat templates is present.
    pub fn detect(tok: &Tokenizer) -> Result<Self> {
        if tok.token_to_id("<|im_start|>").is_some() {
            Ok(ChatDelimiters {
                user_open: "<|im_start|>user\n",
                assistant_open: "<|im_end|>\n<|im_start|>assistant\n",
                turn_close: "<|im_end|>",
            })
        } else if tok.token_to_id("<｜User｜>").is_some() && tok.token_to_id("<｜Assistant｜>").is_some() {
            let user_open = if tok.token_to_id("<｜begin▁of▁sentence｜>").is_some() {
                "<｜begin▁of▁sentence｜><｜User｜>"
            } else {
                "<｜User｜>"
            };
            let assistant_open = if tok.token_to_id("<think>").is_some() {
                "<｜Assistant｜><think>\n"
            } else {
                "<｜Assistant｜>"
            };
            Ok(ChatDelimiters { user_open, assistant_open, turn_close: "<｜end▁of▁sentence｜>" })
        } else if tok.token_to_id("<|header_start|>").is_some() && tok.token_to_id("<|eot|>").is_some() {
            let user_open = if tok.token_to_id("<|begin_of_text|>").is_some() {
                "<|begin_of_text|><|header_start|>user<|header_end|>\n\n"
            } else {
                "<|header_start|>user<|header_end|>\n\n"
            };
            Ok(ChatDelimiters {
                user_open,
                assistant_open: "<|eot|><|header_start|>assistant<|header_end|>\n\n",
                turn_close: "<|eot|>",
            })
        } else if tok.token_to_id("<|start_header_id|>").is_some() {
            Ok(ChatDelimiters {
                user_open: "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
                assistant_open: "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                turn_close: "<|eot_id|>",
            })
        } else if tok.token_to_id("<|start|>").is_some()
            && tok.token_to_id("<|message|>").is_some()
            && tok.token_to_id("<|eot|>").is_some()
        {
            let user_open = if tok.token_to_id("<|begin_of_text|>").is_some() {
                "<|begin_of_text|><|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>"
            } else {
                "<|start|>system<|message|>You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.\n\nReasoning strength: high.\n\n# Valid recipients: \"self\", \"user\".<|eot|><|start|>user<|message|>"
            };
            Ok(ChatDelimiters {
                user_open,
                assistant_open: "<|eot|><|start|>assistant to=user<|message|>",
                turn_close: "<|eot|>",
            })
        } else if tok.token_to_id("<|turn>").is_some() && tok.token_to_id("<turn|>").is_some() {
            let user_open = if tok.token_to_id("<bos>").is_some() { "<bos><|turn>user\n" } else { "<|turn>user\n" };
            let assistant_open = if tok.token_to_id("<|channel>").is_some() && tok.token_to_id("<channel|>").is_some() {
                "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
            } else {
                "<turn|>\n<|turn>model\n"
            };
            Ok(ChatDelimiters { user_open, assistant_open, turn_close: "<turn|>" })
        } else if tok.token_to_id("<|message_user|>").is_some() && tok.token_to_id("<|message_model|>").is_some() {
            let turn_close = if tok.token_to_id("<|content_model_end_sampling|>").is_some() {
                "<|content_model_end_sampling|>"
            } else {
                "<|end_message|>"
            };
            Ok(ChatDelimiters {
                user_open: "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>",
                assistant_open: "<|end_message|><|message_model|><|content_text|>",
                turn_close,
            })
        } else {
            Err(Error::Format(
                "unknown chat format (no ChatML, DeepSeek, Llama 3/4, Muse ATEM, Gemma 4, or Inkling 2 special tokens; pass --raw)".into(),
            ))
        }
    }

    /// Raw (no chat template) delimiter wrapper.
    pub fn raw() -> Self {
        ChatDelimiters { user_open: "", assistant_open: "", turn_close: "" }
    }

    /// Encode the same causal prefix used by preference training.
    pub fn encode_prompt(&self, tok: &Tokenizer, prompt: &str) -> Result<Vec<u32>> {
        tok.encode(&format!("{}{prompt}{}", self.user_open, self.assistant_open), false)
    }

    /// Encode `(prompt, chosen, rejected)` into a validated [`PreferencePair`].
    pub fn encode_pair(&self, tok: &Tokenizer, prompt: &str, chosen: &str, rejected: &str) -> Result<PreferencePair> {
        let p_str = format!("{}{prompt}{}", self.user_open, self.assistant_open);
        let c_str = format!("{p_str}{chosen}{}", self.turn_close);
        let r_str = format!("{p_str}{rejected}{}", self.turn_close);
        let p_ids = tok.encode(&p_str, false)?;
        let c_ids = tok.encode(&c_str, false)?;
        let r_ids = tok.encode(&r_str, false)?;
        if c_ids.get(..p_ids.len()) != Some(&p_ids[..]) || r_ids.get(..p_ids.len()) != Some(&p_ids[..]) {
            return Err(Error::Format(format!(
                "prompt tokens are not a clean prefix of chosen/rejected sequence for prompt {prompt:?}"
            )));
        }
        PreferencePair::new(p_ids.len(), c_ids, r_ids)
    }

    /// Encode one [`LoraRow`] into `(full_tokens, completion_mask)`, applying
    /// `row.append_eos.unwrap_or(default_append_eos)` to control `self.turn_close` and failing
    /// closed on BPE prefix merges or zero target tokens.
    pub fn encode_lora_row(
        &self,
        tok: &Tokenizer,
        row: &LoraRow,
        default_append_eos: bool,
        source: &str,
        row_idx: usize,
    ) -> Result<(Vec<u32>, Vec<bool>)> {
        let append_eos = row.append_eos.unwrap_or(default_append_eos);
        let suffix = if append_eos { self.turn_close } else { "" };
        let p_str = format!("{}{}{}", self.user_open, row.prompt, self.assistant_open);
        let full_str = format!("{p_str}{}{suffix}", row.response);
        let prompt = tok.encode(&p_str, false)?;
        let full = tok.encode(&full_str, false)?;
        if full.get(..prompt.len()) != Some(&prompt[..]) {
            return Err(Error::Format(format!(
                "{source}: row {row_idx} prompt tokens are not a clean prefix of full sequence for prompt {:?}",
                row.prompt
            )));
        }
        let mask = crate::lora::completion_mask(prompt.len(), full.len());
        if !mask.iter().any(|&b| b) {
            return Err(Error::InvalidArgument(format!(
                "{source}: row {row_idx} selects no target tokens"
            )));
        }
        Ok((full, mask))
    }
}

/// One `(prompt, response)` SFT training row with an optional per-row `"append_eos"` override.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraRow {
    pub prompt: String,
    pub response: String,
    pub append_eos: Option<bool>,
}

/// Parse a JSONL file of `{"prompt": "...", "response": "...", "append_eos"?: true|false}` lines.
pub fn parse_lora_jsonl(text: &str, source: &str) -> Result<Vec<LoraRow>> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let j = json::parse(line).map_err(|e| Error::Format(format!("{source}:{line_no}: {e}")))?;
        let field = |k: &str| {
            j.get(k)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| Error::Format(format!("{source}:{line_no}: missing string \"{k}\"")))
        };
        let prompt = field("prompt")?;
        let response = field("response")?;
        let append_eos = match j.get("append_eos") {
            None => None,
            Some(v) => Some(
                v.as_bool().ok_or_else(|| {
                    Error::Format(format!("{source}:{line_no}: \"append_eos\" must be a boolean"))
                })?,
            ),
        };
        out.push(LoraRow { prompt, response, append_eos });
    }
    if out.is_empty() {
        return Err(Error::Format(format!("{source}: no training pairs found")));
    }
    Ok(out)
}

/// Parse a JSONL file of `{"prompt": "...", "chosen": "...", "rejected": "..."}` lines.
pub fn parse_preference_jsonl(text: &str, source: &str) -> Result<Vec<(String, String, String)>> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let j = json::parse(line).map_err(|e| Error::Format(format!("{source}:{}: {e}", idx + 1)))?;
        let field = |k: &str| {
            j.get(k)
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| Error::Format(format!("{source}:{}: missing string \"{k}\"", idx + 1)))
        };
        out.push((field("prompt")?, field("chosen")?, field("rejected")?));
    }
    if out.is_empty() {
        return Err(Error::Format(format!("{source}: no preference pairs found")));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn test_tokenizer(gemma4_specials: bool) -> Tokenizer {
        let (added, head_vocab) = if gemma4_specials {
            (
                r#"[
                    {"id":0,"content":"<bos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                    {"id":1,"content":"<|turn>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                    {"id":2,"content":"<turn|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                    {"id":3,"content":"<|channel>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                    {"id":4,"content":"<channel|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}
                ]"#,
                r#""<bos>":0,"<|turn>":1,"<turn|>":2,"<|channel>":3,"<channel|>":4"#,
            )
        } else {
            (r#"[]"#, r#""q":0,"w":1,"n":2,"p":3,"k":4"#)
        };
        let j = format!(
            r#"{{
                "version":"1.0",
                "truncation":null,
                "padding":null,
                "added_tokens":{added},
                "normalizer":null,
                "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},
                "post_processor":null,
                "decoder":{{"type":"ByteLevel"}},
                "model":{{
                    "type":"BPE",
                    "dropout":null,
                    "unk_token":null,
                    "continuing_subword_prefix":null,
                    "end_of_word_suffix":null,
                    "fuse_unk":false,
                    "byte_fallback":false,
                    "ignore_merges":false,
                    "vocab":{{
                        {head_vocab},
                        "Ċ":5,"Ġ":6,"u":7,"s":8,"e":9,"r":10,"m":11,"o":12,"d":13,"l":14,
                        "t":15,"h":16,"g":17,"a":18,"b":19,"c":20,"x":21,"y":22,"z":23,"ab":24
                    }},
                    "merges":[["a","b"]]
                }}
            }}"#
        );
        Tokenizer::from_json(&json::parse(&j).unwrap()).unwrap()
    }

    #[test]
    fn parse_lora_jsonl_refusals_and_booleans() {
        let valid = "\n{\"prompt\":\"p1\",\"response\":\"r1\"}\n\n{\"prompt\":\"p2\",\"response\":\"r2\",\"append_eos\":true}\n{\"prompt\":\"p3\",\"response\":\"r3\",\"append_eos\":false}\n";
        let rows = parse_lora_jsonl(valid, "train.jsonl").unwrap();
        assert_eq!(
            rows,
            vec![
                LoraRow { prompt: "p1".into(), response: "r1".into(), append_eos: None },
                LoraRow { prompt: "p2".into(), response: "r2".into(), append_eos: Some(true) },
                LoraRow { prompt: "p3".into(), response: "r3".into(), append_eos: Some(false) },
            ]
        );

        for bad_val in ["\"false\"", "\"true\"", "0", "1", "null", "[]", "{}"] {
            let text = format!("{{\"prompt\":\"p\",\"response\":\"r\"}}\n\n{{\"prompt\":\"p\",\"response\":\"r\",\"append_eos\":{bad_val}}}\n");
            let err = parse_lora_jsonl(&text, "bad.jsonl").unwrap_err();
            assert_eq!(
                err,
                Error::Format("bad.jsonl:3: \"append_eos\" must be a boolean".into()),
                "bad append_eos={bad_val}"
            );
        }

        assert_eq!(
            parse_lora_jsonl(" \n\t\n", "empty.jsonl").unwrap_err(),
            Error::Format("empty.jsonl: no training pairs found".into())
        );
        assert_eq!(
            parse_lora_jsonl("{\"response\":\"r\"}\n", "m.jsonl").unwrap_err(),
            Error::Format("m.jsonl:1: missing string \"prompt\"".into())
        );
        assert_eq!(
            parse_lora_jsonl("{\"prompt\":\"p\",\"response\":123}\n", "m.jsonl").unwrap_err(),
            Error::Format("m.jsonl:1: missing string \"response\"".into())
        );
        match parse_lora_jsonl("{not-json}\n", "syn.jsonl").unwrap_err() {
            Error::Format(m) => assert!(m.starts_with("syn.jsonl:1: "), "unexpected syntax error: {m}"),
            other => panic!("expected Error::Format, got {other:?}"),
        }
    }

    #[test]
    fn encode_lora_row_eos_precedence_raw_and_zero_targets() {
        let plain_tok = test_tokenizer(false);
        assert_eq!(
            ChatDelimiters::detect(&plain_tok).unwrap_err(),
            Error::Format(
                "unknown chat format (no ChatML, DeepSeek, Llama 3/4, Muse ATEM, Gemma 4, or Inkling 2 special tokens; pass --raw)".into()
            )
        );

        let tok = test_tokenizer(true);
        let g4 = ChatDelimiters::detect(&tok).unwrap();
        assert_eq!(
            g4,
            ChatDelimiters {
                user_open: "<bos><|turn>user\n",
                assistant_open: "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
                turn_close: "<turn|>",
            }
        );
        let turn_close_id = tok.token_to_id("<turn|>").unwrap();
        let chan_close_id = tok.token_to_id("<channel|>").unwrap();
        let expected_prompt_ids =
            tok.encode(&format!("{}x{}", g4.user_open, g4.assistant_open), false).unwrap();
        assert_eq!(expected_prompt_ids.last().copied(), Some(chan_close_id));

        // 1. Default (`append_eos: None`, `default_append_eos: true`) ends with `<turn|>` and masks
        //    entire prompt + `<channel|>` prefix out of loss.
        let r_none = LoraRow { prompt: "x".into(), response: "yz".into(), append_eos: None };
        let (ids_def, mask_def) = g4.encode_lora_row(&tok, &r_none, true, "t.jsonl", 1).unwrap();
        assert_eq!(ids_def.last().copied(), Some(turn_close_id));
        assert_eq!(ids_def.len(), expected_prompt_ids.len() + 3);
        assert!(mask_def[..expected_prompt_ids.len()].iter().all(|&b| !b));
        assert!(mask_def[expected_prompt_ids.len()..].iter().all(|&b| b));

        // 2. Per-row `"append_eos": false` overrides `default_append_eos: true`, omitting `<turn|>`.
        let r_false = LoraRow { prompt: "x".into(), response: "yz".into(), append_eos: Some(false) };
        let (ids_f, mask_f) = g4.encode_lora_row(&tok, &r_false, true, "t.jsonl", 2).unwrap();
        assert_eq!(ids_f, &ids_def[..ids_def.len() - 1]);
        assert!(mask_f[..expected_prompt_ids.len()].iter().all(|&b| !b));
        assert_eq!(mask_f[expected_prompt_ids.len()..], [true, true]);

        // 3. `--no-append-eos` (`default_append_eos: false`) omits `<turn|>` when `None`, and
        //    includes `<turn|>` when per-row `"append_eos": true`.
        let (ids_no_def, mask_no_def) = g4.encode_lora_row(&tok, &r_none, false, "t.jsonl", 3).unwrap();
        assert_eq!((ids_no_def, mask_no_def), (ids_f, mask_f));
        let r_true = LoraRow { prompt: "x".into(), response: "yz".into(), append_eos: Some(true) };
        let (ids_t, mask_t) = g4.encode_lora_row(&tok, &r_true, false, "t.jsonl", 4).unwrap();
        assert_eq!((ids_t, mask_t), (ids_def, mask_def));

        // 4. `--raw` emits zero chat delimiters, masks prompt tokens, and accepts `"prompt": ""`
        //    when response has >= 2 tokens while refusing <= 1 token.
        let raw = ChatDelimiters::raw();
        let (raw_ids, raw_mask) = raw.encode_lora_row(&tok, &r_none, true, "raw.jsonl", 1).unwrap();
        assert_eq!(raw_ids, vec![21, 22, 23]); // "x", "y", "z"
        assert_eq!(raw_mask, vec![false, true, true]);

        let empty_p_ok = LoraRow { prompt: "".into(), response: "yz".into(), append_eos: None };
        let (ep_ids, ep_mask) = raw.encode_lora_row(&tok, &empty_p_ok, true, "raw.jsonl", 2).unwrap();
        assert_eq!(ep_ids, vec![22, 23]);
        assert_eq!(ep_mask, vec![false, true]);

        for bad_resp in ["", "y"] {
            let empty_p_bad = LoraRow { prompt: "".into(), response: bad_resp.into(), append_eos: None };
            assert_eq!(
                raw.encode_lora_row(&tok, &empty_p_bad, true, "raw.jsonl", 5).unwrap_err(),
                Error::InvalidArgument("raw.jsonl: row 5 selects no target tokens".into())
            );
        }

        // 5. Empty response with `append_eos = false` / `--raw` fails closed with zero-target refusal.
        let empty_resp = LoraRow { prompt: "x".into(), response: "".into(), append_eos: Some(false) };
        assert_eq!(
            g4.encode_lora_row(&tok, &empty_resp, true, "g4.jsonl", 7).unwrap_err(),
            Error::InvalidArgument("g4.jsonl: row 7 selects no target tokens".into())
        );
        assert_eq!(
            raw.encode_lora_row(&tok, &empty_resp, true, "raw.jsonl", 8).unwrap_err(),
            Error::InvalidArgument("raw.jsonl: row 8 selects no target tokens".into())
        );

        // 6. BPE boundary merge ("a" + "b" -> "ab") fails closed with pinned Format string.
        let merge_row = LoraRow { prompt: "a".into(), response: "b".into(), append_eos: None };
        assert_eq!(
            raw.encode_lora_row(&tok, &merge_row, true, "raw.jsonl", 9).unwrap_err(),
            Error::Format(
                "raw.jsonl: row 9 prompt tokens are not a clean prefix of full sequence for prompt \"a\"".into()
            )
        );
    }
}
