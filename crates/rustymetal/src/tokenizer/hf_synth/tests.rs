//! Unit tests for reverse GGUF -> HF `tokenizer.json`, `tokenizer_config.json`, and
//! conditional `chat_template.jinja` synthesis.

use super::*;
use crate::gguf::{ArrayValue, Header, Value};
use crate::json;
use crate::tmp_path::TmpPath;
use crate::tokenizer::{Tokenizer, byte_chars};

const CHKTXT: &str = "\n \n\n \n\n\n \t \t\t \t\n  \n   \n    \n     \n🚀 (normal) 😶\u{200d}🌫️ (multiple emojis concatenated) ✅ 🦙🦙 3 33 333 3333 33333 333333 3333333 33333333 3.3 3..3 3...3 កាន់តែពិសេសអាច😁 ?我想在apple工作1314151天～ ------======= нещо на Български ''''''```````\"\"\"\"......!!!!!!?????? I've been 'told he's there, 'RE you sure? 'M not sure I'll make it, 'D you like some tea? We'Ve a'lL";

fn ok<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> T {
    r.unwrap_or_else(|e| panic!("unexpected error: {e}"))
}

fn make_gpt2_header(
    pre: Option<&str>,
    with_merges: bool,
    add_bos: Option<bool>,
    add_eos: Option<bool>,
    chat_template: Option<&str>,
) -> Header {
    let bc = byte_chars();
    let mut tokens: Vec<String> = bc.iter().map(|c| c.to_string()).collect();
    let mut types = vec![1i32; 256];
    let sp_a = format!("{}a", bc[b' ' as usize]);
    tokens.push("he".into()); // 256
    types.push(1);
    tokens.push(sp_a.clone()); // 257
    types.push(1);
    tokens.push("<|begin_of_text|>".into()); // 258
    types.push(3);
    tokens.push("<|end_of_text|>".into()); // 259
    types.push(3);
    tokens.push("<|eot_id|>".into()); // 260
    types.push(3);
    tokens.push("<|user_custom|>".into()); // 261
    types.push(4);

    let mut md = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.context_length".into(), Value::U32(8192)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(258)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(259)),
        ("tokenizer.ggml.eot_token_id".into(), Value::U32(260)),
    ];
    if let Some(p) = pre {
        md.push(("tokenizer.ggml.pre".into(), Value::String(p.into())));
    }
    if with_merges {
        md.push((
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(vec![
                "h e".into(),
                format!("{} a", bc[b' ' as usize]),
            ])),
        ));
    }
    if let Some(b) = add_bos {
        md.push(("tokenizer.ggml.add_bos_token".into(), Value::Bool(b)));
    }
    if let Some(e) = add_eos {
        md.push(("tokenizer.ggml.add_eos_token".into(), Value::Bool(e)));
    }
    if let Some(ct) = chat_template {
        md.push(("tokenizer.chat_template".into(), Value::String(ct.into())));
    }
    Header { version: 3, alignment: 32, data_start: 0, metadata: md, tensors: Vec::new() }
}

fn make_gemma4_header(add_eos: bool) -> Header {
    let mut tokens: Vec<String> = (0..256u32).map(|b| format!("<0x{b:02X}>")).collect();
    let mut types = vec![6i32; 256];
    tokens.push("\u{2581}".into()); // 256
    types.push(1);
    tokens.push("a".into()); // 257
    types.push(1);
    tokens.push("b".into()); // 258
    types.push(1);
    tokens.push("ab".into()); // 259
    types.push(1);
    tokens.push("\u{2581}a".into()); // 260
    types.push(1);
    tokens.push("<bos>".into()); // 261
    types.push(3);
    tokens.push("<eos>".into()); // 262
    types.push(3);
    // Gemma 4 `<|tool_response>` demotes normal `</s>` (`token_type = 1`).
    tokens.push("<|tool_response>".into()); // 263
    types.push(3);
    tokens.push("</s>".into()); // 264
    types.push(1);

    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(vec!["a b".into(), "\u{2581} a".into()])),
        ),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(261)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(262)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
        ("tokenizer.ggml.add_eos_token".into(), Value::Bool(add_eos)),
    ];
    Header { version: 3, alignment: 32, data_start: 0, metadata: md, tensors: Vec::new() }
}

pub(super) fn run_refuses_spm() {
    let cases: [(&str, Option<&str>); 9] = [
        ("llama", None),
        ("llama", Some("default")),
        ("bert", None),
        ("wpm", None),
        ("t5", None),
        ("gpt2", None),
        ("gpt2", Some("deepseek-v3")),
        ("gpt2", Some("kimi-k2")),
        ("gpt2", Some("minicpm5")),
    ];
    for (model, pre) in cases {
        let mut md = vec![("tokenizer.ggml.model".into(), Value::String(model.into()))];
        if let Some(p) = pre {
            md.push(("tokenizer.ggml.pre".into(), Value::String(p.into())));
        }
        let h = Header { version: 3, alignment: 32, data_start: 0, metadata: md, tensors: Vec::new() };
        let err = synthesize_hf_tokenizer_from_header(&h)
            .err()
            .unwrap_or_else(|| panic!("expected refusal for model={model:?} pre={pre:?}"));
        assert_eq!(
            err,
            Error::Unsupported(format!(
                "gguf hf-synth: unsupported GGUF tokenizer model {model:?} (pre={pre:?})"
            ))
        );
    }

    // Gemma4 with mismatched pre must also fail with verbatim refusal #2.
    let h_bad_g4 = Header {
        version: 3,
        alignment: 32,
        data_start: 0,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ],
        tensors: Vec::new(),
    };
    assert_eq!(
        synthesize_hf_tokenizer_from_header(&h_bad_g4).err(),
        Some(Error::Unsupported(
            "gguf hf-synth: unsupported GGUF tokenizer model \"gemma4\" (pre=Some(\"qwen2\"))".into()
        ))
    );
}

#[test]
fn chktxt_parity_across_admitted_families() {
    struct Gpt2Case {
        tag: &'static str,
        pre: &'static str,
        with_merges: bool,
        add_bos: Option<bool>,
        add_eos: Option<bool>,
    }
    let gpt2_cases = [
        Gpt2Case { tag: "llama3_bos", pre: "llama3", with_merges: true, add_bos: None, add_eos: None },
        Gpt2Case { tag: "qwen2_plain", pre: "qwen2", with_merges: true, add_bos: Some(false), add_eos: None },
        Gpt2Case { tag: "qwen35_plain", pre: "qwen35", with_merges: true, add_bos: Some(false), add_eos: None },
        Gpt2Case { tag: "tekken_empty_merges", pre: "tekken", with_merges: false, add_bos: None, add_eos: None },
        Gpt2Case { tag: "lfm2_bos", pre: "lfm2", with_merges: true, add_bos: None, add_eos: None },
        Gpt2Case { tag: "llama3_bos_eos", pre: "llama3", with_merges: true, add_bos: Some(true), add_eos: Some(true) },
    ];
    for c in gpt2_cases {
        let (tag, pre, with_merges, add_bos, add_eos) = (c.tag, c.pre, c.with_merges, c.add_bos, c.add_eos);
        let h = make_gpt2_header(Some(pre), with_merges, add_bos, add_eos, None);
        let dir = TmpPath::dir("rmx_tok_synth", tag);
        let files = ok(write_hf_tokenizer_files(&dir, &h, false));
        assert!(files.chat_template_jinja.is_none());
        assert!(!dir.join("chat_template.jinja").exists());

        let tok_gguf = ok(Tokenizer::from_gguf_header(&h));
        let tok_hf = ok(Tokenizer::from_file(dir.join("tokenizer.json")));
        assert_eq!(
            ok(tok_gguf.encode(CHKTXT, true)),
            ok(tok_hf.encode(CHKTXT, true)),
            "{tag}: CHKTXT +special parity failed"
        );
        assert_eq!(
            ok(tok_gguf.encode(CHKTXT, false)),
            ok(tok_hf.encode(CHKTXT, false)),
            "{tag}: CHKTXT raw parity failed"
        );
    }

    // Gemma 4: byte fallback + `</s>` demotion + TemplateProcessing BOS/EOS.
    let h_g4 = make_gemma4_header(true);
    let dir_g4 = TmpPath::dir("rmx_tok_synth", "g4_parity");
    let files_g4 = ok(write_hf_tokenizer_files(&dir_g4, &h_g4, false));
    let tj = ok(json::parse(&files_g4.tokenizer_json));
    let added = tj.get("added_tokens").and_then(json::Json::as_array).unwrap_or(&[]);
    assert!(
        !added.iter().any(|a| a.get("content").and_then(json::Json::as_str) == Some("</s>")),
        "</s> must be demoted out of added_tokens when <|tool_response> is control"
    );
    let tok_g4_gguf = ok(Tokenizer::from_gguf_header(&h_g4));
    let tok_g4_hf = ok(Tokenizer::from_file(dir_g4.join("tokenizer.json")));
    assert_eq!(ok(tok_g4_gguf.encode(CHKTXT, true)), ok(tok_g4_hf.encode(CHKTXT, true)));
    assert_eq!(ok(tok_g4_gguf.encode(CHKTXT, false)), ok(tok_g4_hf.encode(CHKTXT, false)));
    assert_eq!(ok(tok_g4_gguf.encode("ab </s>", true)), ok(tok_g4_hf.encode("ab </s>", true)));
}

#[test]
fn chat_template_sidecar_exclusivity_and_stale_refusal() {
    let tmpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let h_with = make_gpt2_header(Some("llama3"), true, Some(true), Some(false), Some(tmpl));
    let h_without = make_gpt2_header(Some("llama3"), true, Some(true), Some(false), None);

    let dir = TmpPath::dir("rmx_tok_synth", "chat_sidecar");
    let out = ok(write_hf_tokenizer_files(&dir, &h_with, false));
    assert_eq!(out.chat_template_jinja.as_deref(), Some(tmpl));
    assert_eq!(ok(std::fs::read_to_string(dir.join("chat_template.jinja"))), tmpl);
    let tok = ok(Tokenizer::from_file(dir.join("tokenizer.json")));
    assert_eq!(tok.chat_template(), Some(tmpl));

    // Overwriting with a tokenizer lacking chat_template MUST fail closed and keep all files intact.
    let orig_tj = ok(std::fs::read(dir.join("tokenizer.json")));
    let orig_tc = ok(std::fs::read(dir.join("tokenizer_config.json")));
    let orig_ct = ok(std::fs::read(dir.join("chat_template.jinja")));
    let err = write_hf_tokenizer_files(&dir, &h_without, true)
        .err()
        .unwrap_or_else(|| panic!("expected stale chat_template.jinja refusal"));
    assert!(matches!(err, Error::InvalidArgument(ref m) if m.contains("incompatible existing sidecar")));
    assert_eq!(ok(std::fs::read(dir.join("tokenizer.json"))), orig_tj);
    assert_eq!(ok(std::fs::read(dir.join("tokenizer_config.json"))), orig_tc);
    assert_eq!(ok(std::fs::read(dir.join("chat_template.jinja"))), orig_ct);

    // Stale `chat_template.json` conflict is also refused both with and without chat_template.
    let dir2 = TmpPath::dir("rmx_tok_synth", "stale_ct_json");
    ok(std::fs::write(dir2.join("chat_template.json"), b"{\"chat_template\":\"stale\"}"));
    for (label, hdr) in [("with_tmpl", &h_with), ("without_tmpl", &h_without)] {
        let err2 = write_hf_tokenizer_files(&dir2, hdr, true)
            .err()
            .unwrap_or_else(|| panic!("{label}: expected stale chat_template.json refusal"));
        assert!(matches!(err2, Error::InvalidArgument(ref m) if m.contains("incompatible existing sidecar")));
        assert!(!dir2.join("tokenizer.json").exists());
    }
}
