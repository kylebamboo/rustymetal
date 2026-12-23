#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! End-to-end `lora_train::run_cli` tests for per-row `"append_eos"`, `--no-append-eos`, `--raw`,
//! `--ia3` compatibility, 0-ULP EOS precedence equivalence, and fail-closed diagnostics
//! (`wsp-cow-clone-and-lora-eos` Slice 2).

#[path = "../../examples/lora_train.rs"]
mod lora_train;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::safetensors::SafeTensors;
use rustymetal::{Array, Device, Dtype, Error, safetensors};
use std::path::Path;
use tmp_path::TmpPath;

fn write_tiny_model(dir: &Path, gemma4_specials: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let (v, d, inter) = (32usize, 16usize, 32usize);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},
            "intermediate_size":{inter},"num_hidden_layers":1,"num_attention_heads":2,
            "num_key_value_heads":2,"head_dim":8,"vocab_size":{v},"rms_norm_eps":1e-6,
            "rope_theta":10000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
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
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":{added},
            "normalizer":null,"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}},
            "post_processor":null,"decoder":{{"type":"ByteLevel"}},
            "model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
            "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
            "vocab":{{{head_vocab},
            "Ċ":5,"Ġ":6,"u":7,"s":8,"e":9,"r":10,"m":11,"o":12,"d":13,"l":14,
            "t":15,"h":16,"g":17,"a":18,"b":19,"c":20,"x":21,"y":22,"z":23,"ab":24}},
            "merges":[["a","b"]]}}}}"#
        ),
    )
    .unwrap();

    let mk = |sh: &[usize], seed: usize| -> Array {
        let n: usize = sh.iter().product();
        let vals: Vec<f32> = (0..n).map(|i| (((i + seed * 7) % 19) as f32 - 9.0) * 0.05).collect();
        let a = Array::from_slice(&vals, sh, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
        a.eval().unwrap();
        a
    };
    let ts: Vec<(&str, Array)> = vec![
        ("model.embed_tokens.weight", mk(&[v, d], 1)),
        ("model.layers.0.input_layernorm.weight", mk(&[d], 2)),
        ("model.layers.0.self_attn.q_proj.weight", mk(&[d, d], 3)),
        ("model.layers.0.self_attn.k_proj.weight", mk(&[d, d], 4)),
        ("model.layers.0.self_attn.v_proj.weight", mk(&[d, d], 5)),
        ("model.layers.0.self_attn.o_proj.weight", mk(&[d, d], 6)),
        ("model.layers.0.self_attn.q_norm.weight", mk(&[8], 7)),
        ("model.layers.0.self_attn.k_norm.weight", mk(&[8], 8)),
        ("model.layers.0.post_attention_layernorm.weight", mk(&[d], 9)),
        ("model.layers.0.mlp.gate_proj.weight", mk(&[inter, d], 10)),
        ("model.layers.0.mlp.up_proj.weight", mk(&[inter, d], 11)),
        ("model.layers.0.mlp.down_proj.weight", mk(&[d, inter], 12)),
        ("model.norm.weight", mk(&[d], 13)),
    ];
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (*n, a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn run(args: &[&str]) -> rustymetal::Result<()> {
    lora_train::run_cli(args.iter().map(|s| (*s).to_string()).collect())
}

fn adapter_bits(dir: &Path) -> Vec<(String, Vec<u32>)> {
    let st = SafeTensors::open(dir.join("adapter_model.safetensors"), Device::Cpu).unwrap();
    let mut names: Vec<String> = st.names().map(str::to_string).collect();
    names.sort();
    names.into_iter().map(|n| {
        let bits = st.get(&n).unwrap().to_bits().unwrap();
        (n, bits)
    }).collect()
}

#[test]
fn lora_train_cli_eos_precedence_raw_ia3_and_refusals() {
    let work = TmpPath::dir("lora-train-eos-raw", "work");
    let g4_model = work.join("g4_model");
    let plain_model = work.join("plain_model");
    write_tiny_model(&g4_model, true);
    write_tiny_model(&plain_model, false);
    let g4_s = g4_model.to_str().unwrap();
    let plain_s = plain_model.to_str().unwrap();

    // 1. 0-ULP EOS precedence: default (omitted append_eos) == --no-append-eos + `"append_eos": true`,
    //    and per-row `"append_eos": false` == `--no-append-eos` with omitted append_eos (and differs
    //    from default because `<turn|>` is excluded from the trained target tokens).
    let d_def = work.join("def.jsonl");
    let d_ovr_true = work.join("ovr_true.jsonl");
    let d_ovr_false = work.join("ovr_false.jsonl");
    std::fs::write(&d_def, "{\"prompt\":\"x\",\"response\":\"yz\"}\n").unwrap();
    std::fs::write(&d_ovr_true, "{\"prompt\":\"x\",\"response\":\"yz\",\"append_eos\":true}\n").unwrap();
    std::fs::write(&d_ovr_false, "{\"prompt\":\"x\",\"response\":\"yz\",\"append_eos\":false}\n").unwrap();

    let ad_def = work.join("ad_def");
    let ad_ovr_true = work.join("ad_ovr_true");
    let ad_no_eos = work.join("ad_no_eos");
    let ad_ovr_false = work.join("ad_ovr_false");
    run(&["--cpu", "--steps", "1", "--rank", "2", "--alpha", "4", "--seed", "7", "--data", d_def.to_str().unwrap(), "--out", ad_def.to_str().unwrap(), g4_s]).unwrap();
    run(&["--cpu", "--no-append-eos", "--steps", "1", "--rank", "2", "--alpha", "4", "--seed", "7", "--data", d_ovr_true.to_str().unwrap(), "--out", ad_ovr_true.to_str().unwrap(), g4_s]).unwrap();
    run(&["--cpu", "--no-append-eos", "--steps", "1", "--rank", "2", "--alpha", "4", "--seed", "7", "--data", d_def.to_str().unwrap(), "--out", ad_no_eos.to_str().unwrap(), g4_s]).unwrap();
    run(&["--cpu", "--steps", "1", "--rank", "2", "--alpha", "4", "--seed", "7", "--data", d_ovr_false.to_str().unwrap(), "--out", ad_ovr_false.to_str().unwrap(), g4_s]).unwrap();

    let bits_def = adapter_bits(&ad_def);
    assert_eq!(bits_def, adapter_bits(&ad_ovr_true), "per-row append_eos:true must override --no-append-eos 0-ULP");
    let bits_no_eos = adapter_bits(&ad_no_eos);
    assert_eq!(bits_no_eos, adapter_bits(&ad_ovr_false), "per-row append_eos:false must match --no-append-eos 0-ULP");
    assert_ne!(bits_def, bits_no_eos, "omitting <turn|> must change target loss and trained adapter bits");

    // 2. Plain model without chat tokens fails closed without `--raw`, and succeeds with `--raw`
    //    (including empty prompt with >= 2 response tokens, and `--ia3` + `--raw` + `--no-append-eos`).
    let d_raw = work.join("raw.jsonl");
    std::fs::write(&d_raw, "{\"prompt\":\"\",\"response\":\"xyz\"}\n{\"prompt\":\"x\",\"response\":\"yz\"}\n").unwrap();
    assert_eq!(
        run(&["--cpu", "--steps", "1", "--data", d_raw.to_str().unwrap(), "--out", work.join("ad_fail").to_str().unwrap(), plain_s]).unwrap_err(),
        Error::Format("unknown chat format (no ChatML, DeepSeek, Llama 3/4, Muse ATEM, Gemma 4, or Inkling 2 special tokens; pass --raw)".into())
    );
    let ad_raw_lora = work.join("ad_raw_lora");
    run(&["--cpu", "--raw", "--no-append-eos", "--steps", "1", "--rank", "2", "--alpha", "4", "--data", d_raw.to_str().unwrap(), "--out", ad_raw_lora.to_str().unwrap(), plain_s]).unwrap();
    assert!(ad_raw_lora.join("adapter_model.safetensors").is_file());

    let ad_raw_ia3 = work.join("ad_raw_ia3");
    run(&["--cpu", "--ia3", "--raw", "--no-append-eos", "--steps", "1", "--data", d_raw.to_str().unwrap(), "--out", ad_raw_ia3.to_str().unwrap(), plain_s]).unwrap();
    assert!(ad_raw_ia3.join("adapter_model.safetensors").is_file());

    // 3. CLI fail-closed refusals: non-boolean append_eos, zero targets, BPE boundary merge, and
    //    --targets validation precedence before --data JSONL parsing.
    let d_bad_bool = work.join("bad_bool.jsonl");
    std::fs::write(&d_bad_bool, "{\"prompt\":\"x\",\"response\":\"y\",\"append_eos\":\"false\"}\n").unwrap();
    assert_eq!(
        run(&["--cpu", "--raw", "--steps", "1", "--data", d_bad_bool.to_str().unwrap(), "--out", work.join("u1").to_str().unwrap(), plain_s]).unwrap_err(),
        Error::Format(format!("{}:1: \"append_eos\" must be a boolean", d_bad_bool.display()))
    );

    let d_zero_tgt = work.join("zero_tgt.jsonl");
    std::fs::write(&d_zero_tgt, "{\"prompt\":\"\",\"response\":\"x\"}\n").unwrap();
    assert_eq!(
        run(&["--cpu", "--raw", "--steps", "1", "--data", d_zero_tgt.to_str().unwrap(), "--out", work.join("u2").to_str().unwrap(), plain_s]).unwrap_err(),
        Error::InvalidArgument(format!("{}: row 1 selects no target tokens", d_zero_tgt.display()))
    );

    let d_bpe = work.join("bpe.jsonl");
    std::fs::write(&d_bpe, "{\"prompt\":\"a\",\"response\":\"b\"}\n").unwrap();
    assert_eq!(
        run(&["--cpu", "--raw", "--steps", "1", "--data", d_bpe.to_str().unwrap(), "--out", work.join("u3").to_str().unwrap(), plain_s]).unwrap_err(),
        Error::Format(format!("{}: row 1 prompt tokens are not a clean prefix of full sequence for prompt \"a\"", d_bpe.display()))
    );

    let plain_txt = work.join("not_json.txt");
    std::fs::write(&plain_txt, "plain calibration words\n").unwrap();
    let tgt_err = run(&["--cpu", "--targets", "per_layer_projection", "--data", plain_txt.to_str().unwrap(), "--out", work.join("u4").to_str().unwrap(), plain_s]).unwrap_err();
    match tgt_err {
        Error::Unsupported(m) | Error::InvalidArgument(m) => {
            assert!(m.contains("per_layer_projection"), "expected --targets refusal before JSONL parse, got: {m}");
        }
        other => panic!("expected --targets refusal before JSONL parse, got: {other:?}"),
    }
}
