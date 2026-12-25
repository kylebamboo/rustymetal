use crate::tmp_path::TmpPath;
use rustymetal::gguf::GgmlType;
use rustymetal::hf_to_gguf::{ConvertOptions, TensorHook, convert_hf_dir};
use rustymetal::{Array, Device, Error, safetensors};
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const EMBED: &str = "model.embed_tokens.weight";
const NORM: &str = "model.norm.weight";
const INDEX: &str = "model.safetensors.index.json";
const PREVIOUS: &[u8] = b"previous conversion";
const LLAMA_CONFIG: &str = r#"{
    "architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":4,
    "intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,
    "max_position_embeddings":32,"vocab_size":704,"tie_word_embeddings":true
}"#;
const BERT_CONFIG: &str = r#"{
    "architectures":["BertModel"],"model_type":"bert","hidden_size":4,
    "intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,"vocab_size":8
}"#;

fn output_options(ty: GgmlType) -> ConvertOptions {
    let mut opts = ConvertOptions::new(ty);
    opts.pre_tokenizer = Some("llama-bpe".into());
    opts
}

fn write_llama_metadata(dir: &Path) {
    fs::write(dir.join("config.json"), LLAMA_CONFIG).unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        include_bytes!("../fixtures/tokenizer_llama3.json"),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<|begin_of_text|>","eos_token":"<|eot_id|>"}"#,
    )
    .unwrap();
}

fn decoder_weights() -> Vec<(&'static str, Array)> {
    [
        (NORM, &[4][..]),
        ("model.layers.0.input_layernorm.weight", &[4]),
        ("model.layers.0.post_attention_layernorm.weight", &[4]),
        ("model.layers.0.self_attn.q_proj.weight", &[4, 4]),
        ("model.layers.0.self_attn.k_proj.weight", &[4, 4]),
        ("model.layers.0.self_attn.v_proj.weight", &[4, 4]),
        ("model.layers.0.self_attn.o_proj.weight", &[4, 4]),
        ("model.layers.0.mlp.gate_proj.weight", &[8, 4]),
        ("model.layers.0.mlp.up_proj.weight", &[8, 4]),
        ("model.layers.0.mlp.down_proj.weight", &[4, 8]),
    ]
    .into_iter()
    .map(|(name, shape)| {
        let values = vec![0.25; shape.iter().product()];
        (
            name,
            Array::from_slice(&values, shape, Device::Cpu).unwrap(),
        )
    })
    .collect()
}

fn save_weights(path: &Path, weights: &[(&str, Array)]) {
    let refs: Vec<_> = weights.iter().map(|(name, value)| (*name, value)).collect();
    safetensors::save(path, &refs, &[]).unwrap();
}

fn write_llama(dir: &Path) {
    write_llama_metadata(dir);
    let mut weights = decoder_weights();
    let embedding = Array::from_slice(&[0.25; 704 * 4], &[704, 4], Device::Cpu).unwrap();
    weights.push((EMBED, embedding));
    save_weights(&dir.join("model.safetensors"), &weights);
}

fn names(dir: &Path) -> Vec<std::ffi::OsString> {
    let mut names: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    names.sort_unstable();
    names
}

fn refused(dir: &Path, out: &Path, opts: &ConvertOptions) -> Error {
    fs::write(out, PREVIOUS).unwrap();
    let before = names(out.parent().unwrap());
    let error = convert_hf_dir(dir, out, opts).unwrap_err();
    assert_eq!(fs::read(out).unwrap(), PREVIOUS);
    assert_eq!(names(out.parent().unwrap()), before, "left a staging file");
    error
}

#[test]
fn malformed_config_and_index_preserve_previous_output() {
    let dir = TmpPath::dir("hf-export-boundaries", "bad-json");
    let out = dir.join("out.gguf");
    let opts = output_options(GgmlType::F32);
    write_llama(&dir);

    for bad in [b"{\"architectures\":[".as_slice(), b"{\"model_type\":\xFF}"] {
        fs::write(dir.join("config.json"), bad).unwrap();
        let err = refused(&dir, &out, &opts);
        assert!(matches!(err, Error::Format(_)), "{err}");
    }
    fs::write(dir.join("config.json"), LLAMA_CONFIG).unwrap();
    for (index, diagnostic) in [
        (r#"{"weight_map":{"x":"model.safetensors""#, "JSON error"),
        (r#"{"weight_map":[]}"#, "index without weight_map"),
        (
            r#"{"weight_map":{"x":null}}"#,
            "weight_map value is not a string",
        ),
        (
            r#"{"weight_map":{"x":"model.safetensors","x":"other.safetensors"}}"#,
            "duplicate key",
        ),
        (
            r#"{"weight_map":{"x":"nested/model.safetensors"}}"#,
            "forbidden path traversal",
        ),
        (
            r#"{"weight_map":{"x":"../missing.safetensors"}}"#,
            "forbidden path traversal",
        ),
    ] {
        fs::write(dir.join(INDEX), index).unwrap();
        let err = refused(&dir, &out, &opts);
        assert!(
            matches!(&err, Error::Format(msg) if msg.contains(diagnostic)),
            "{err}"
        );
    }
}

#[test]
fn missing_indexed_shard_falls_back_only_to_available_weights() {
    let dir = TmpPath::dir("hf-export-boundaries", "missing-shard");
    let out = dir.join("out.gguf");
    let opts = output_options(GgmlType::F32);
    write_llama(&dir);
    let expected = convert_hf_dir(&dir, &out, &opts).unwrap();
    let baseline = fs::read(&out).unwrap();
    fs::write(
        dir.join(INDEX),
        r#"{"weight_map":{"model.embed_tokens.weight":"model.safetensors","model.norm.weight":"missing.safetensors"}}"#,
    )
    .unwrap();
    let fallback = convert_hf_dir(&dir, &out, &opts).unwrap();
    assert_eq!(fallback.len(), expected.len());
    assert_eq!(fs::read(&out).unwrap(), baseline);

    fs::remove_file(dir.join("model.safetensors")).unwrap();
    let err = refused(&dir, &out, &opts);
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg.contains("no model*.safetensors")),
        "{err}"
    );
}

#[test]
fn shared_shard_names_are_deduplicated_but_duplicate_tensors_are_refused() {
    let dir = TmpPath::dir("hf-export-boundaries", "duplicate-shard");
    let out = dir.join("out.gguf");
    let opts = output_options(GgmlType::F32);
    write_llama(&dir);
    fs::write(
        dir.join(INDEX),
        r#"{"weight_map":{"model.embed_tokens.weight":"model.safetensors","model.norm.weight":"model.safetensors"}}"#,
    )
    .unwrap();
    let plan = convert_hf_dir(&dir, &out, &opts).unwrap();
    assert_eq!(plan.len(), decoder_weights().len() + 1);

    fs::copy(
        dir.join("model.safetensors"),
        dir.join("second.safetensors"),
    )
    .unwrap();
    fs::write(
        dir.join(INDEX),
        r#"{"weight_map":{"model.embed_tokens.weight":"model.safetensors","model.norm.weight":"second.safetensors"}}"#,
    )
    .unwrap();
    let err = refused(&dir, &out, &opts);
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains(EMBED) && msg.contains("appears twice")),
        "{err}"
    );
}

#[test]
fn encoder_config_and_embedding_geometry_fail_closed() {
    let dir = TmpPath::dir("hf-export-boundaries", "encoder");
    let out = dir.join("out.gguf");
    let shard = dir.join("model.safetensors");
    let opts = ConvertOptions::new(GgmlType::F32);
    let embedding_name = "embeddings.word_embeddings.weight";
    let bad_shape = Array::from_slice(&[0.25; 32], &[4, 8], Device::Cpu).unwrap();
    safetensors::save(&shard, &[(embedding_name, &bad_shape)], &[]).unwrap();

    for (config, diagnostic) in [
        (
            r#"{"architectures":["UnknownEncoderModel"]}"#.to_owned(),
            "architecture",
        ),
        (
            BERT_CONFIG.replace("\"num_attention_heads\":1", "\"num_attention_heads\":3"),
            "not divisible",
        ),
        (
            BERT_CONFIG.replace("\"hidden_size\":4", "\"hidden_size\":0"),
            "hidden_size",
        ),
    ] {
        fs::write(dir.join("config.json"), config).unwrap();
        let err = refused(&dir, &out, &opts);
        assert!(
            matches!(&err, Error::Format(msg) | Error::Unsupported(msg) if msg.contains(diagnostic)),
            "{err}"
        );
    }

    fs::write(dir.join("config.json"), BERT_CONFIG).unwrap();
    let err = refused(&dir, &out, &opts);
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains(embedding_name) && msg.contains("expected [8, 4]")),
        "{err}"
    );
    let indices = Array::from_indices(&[0; 32], &[8, 4], Device::Cpu).unwrap();
    safetensors::save(&shard, &[(embedding_name, &indices)], &[]).unwrap();
    let err = refused(&dir, &out, &opts);
    assert!(
        matches!(&err, Error::Unsupported(msg) if msg.contains(embedding_name) && msg.contains("dtype U32")),
        "{err}"
    );
}

#[test]
fn non_finite_and_f16_overflow_leave_no_partial_gguf() {
    let dir = TmpPath::dir("hf-export-boundaries", "streaming-refusal");
    let out = dir.join("out.gguf");
    write_llama_metadata(&dir);
    for (value, ty, diagnostic) in [
        (f32::NAN, GgmlType::F32, "non-finite value at 0"),
        (f32::NEG_INFINITY, GgmlType::F32, "non-finite value at 0"),
        (65_520.0, GgmlType::F16, "overflows F16"),
    ] {
        // Write a good tensor before the bad one so the failure is after streaming begins.
        let first = decoder_weights();
        save_weights(&dir.join("first.safetensors"), &first);
        let embedding = Array::from_slice(&[value; 704 * 4], &[704, 4], Device::Cpu).unwrap();
        safetensors::save(dir.join("second.safetensors"), &[(EMBED, &embedding)], &[]).unwrap();
        fs::write(
            dir.join(INDEX),
            r#"{"weight_map":{"model.norm.weight":"first.safetensors","model.embed_tokens.weight":"second.safetensors"}}"#,
        )
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let mut opts = output_options(ty);
        opts.on_tensor = Some(TensorHook(Arc::new(move |_| {
            counter.fetch_add(1, Ordering::Relaxed);
        })));
        let err = refused(&dir, &out, &opts);
        assert!(
            matches!(&err, Error::Unsupported(msg) if msg.contains(EMBED) && msg.contains(diagnostic)),
            "{err}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), first.len() + 1);
    }
}

#[test]
fn output_links_to_inputs_and_non_file_destinations_are_refused() {
    let dir = TmpPath::dir("hf-export-boundaries", "output-path");
    write_llama(&dir);
    let opts = output_options(GgmlType::F32);
    let shard = dir.join("model.safetensors");
    let alias = dir.join("shard-alias.gguf");
    std::os::unix::fs::symlink("model.safetensors", &alias).unwrap();
    let before = fs::read(&shard).unwrap();
    let directory = dir.join("directory.gguf");
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join("marker"), PREVIOUS).unwrap();
    let dir_alias = dir.join("directory-alias.gguf");
    std::os::unix::fs::symlink("directory.gguf", &dir_alias).unwrap();
    let entries = names(&dir);
    let err = convert_hf_dir(&dir, &alias, &opts).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(msg) if msg.contains("one of the input files")),
        "{err}"
    );
    for bad_out in [&directory, &dir_alias] {
        let err = convert_hf_dir(&dir, bad_out, &opts).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidArgument(msg) if msg.contains("is a directory")),
            "{err}"
        );
    }
    assert_eq!(
        fs::read_link(alias).unwrap(),
        Path::new("model.safetensors")
    );
    assert_eq!(
        fs::read_link(dir_alias).unwrap(),
        Path::new("directory.gguf")
    );
    assert_eq!(fs::read(shard).unwrap(), before);
    assert_eq!(fs::read(directory.join("marker")).unwrap(), PREVIOUS);
    assert_eq!(names(&dir), entries);
}
