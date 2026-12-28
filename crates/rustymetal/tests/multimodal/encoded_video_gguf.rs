//! Synthetic Qwen3.5 checkpoints for encoded-video admission and Exact readout.

use super::encoded_video::{FIRST, SECOND, fixture};
use crate::audio_fixture::{bits, det_vec, pack_f32, write_tiny_vis_gguf};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::{Device, Error, weight_file_mappings_created};
use std::path::Path;
use std::process::Command;

#[path = "../../examples/embed.rs"]
mod embed_cli;
const WIDTH: usize = 16;
const VOCAB: usize = 16;

fn write_host(path: &Path, arch: &str, context: u32, weights: bool) {
    let mut tokens: Vec<String> = [
        "!",
        "a",
        "b",
        "c",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    tokens.extend(('d'..='l').map(|c| c.to_string()));
    assert_eq!(tokens.len(), VOCAB);
    let mut types = vec![1; VOCAB];
    types[4..7].fill(4); // user-defined tokens
    let mut metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen35".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(tokens)),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Value::Array(ArrayValue::I32(types)),
        ),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(Vec::new())),
        ),
    ];
    for (key, value) in [
        ("context_length", context),
        ("embedding_length", WIDTH as u32),
        ("block_count", 2),
        ("feed_forward_length", 32),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 8),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 1),
        ("ssm.inner_size", 8),
        ("full_attention_interval", 2),
    ] {
        metadata.push((format!("{arch}.{key}"), Value::U32(value)));
    }
    metadata.push((
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-6),
    ));

    let mut tensors = Vec::new();
    let mut add = |name: &str, dims: &[usize], fill: Option<f32>| {
        let count = dims.iter().product();
        let vals = fill.map_or_else(
            || det_vec(count, tensors.len() as f32, 0.2),
            |v| vec![v; count],
        );
        tensors.push((
            TensorSpec {
                name: name.into(),
                ty: GgmlType::F32,
                dims: dims.to_vec(),
            },
            pack_f32(&vals),
        ));
    };
    if weights {
        add("token_embd.weight", &[WIDTH, VOCAB], None);
        add("output_norm.weight", &[WIDTH], Some(1.0));
        for i in 0..2 {
            let mut add = |name, dims: &[usize], fill| add(&format!("blk.{i}.{name}"), dims, fill);
            add("attn_norm.weight", &[WIDTH], Some(1.0));
            add("post_attention_norm.weight", &[WIDTH], Some(1.0));
            add("ffn_gate.weight", &[WIDTH, 32], None);
            add("ffn_up.weight", &[WIDTH, 32], None);
            add("ffn_down.weight", &[32, WIDTH], None);
            if i == 0 {
                add("attn_qkv.weight", &[WIDTH, 24], None);
                add("attn_gate.weight", &[WIDTH, 8], None);
                add("ssm_beta.weight", &[WIDTH, 1], None);
                add("ssm_alpha.weight", &[WIDTH, 1], None);
                add("ssm_conv1d.weight", &[4, 24], None);
                add("ssm_dt.bias", &[1], Some(0.25));
                add("ssm_a", &[1], Some(-0.5));
                add("ssm_norm.weight", &[8], Some(1.0));
                add("ssm_out.weight", &[8, WIDTH], None);
            } else {
                add("attn_q.weight", &[WIDTH, 32], None);
                add("attn_k.weight", &[WIDTH, 8], None);
                add("attn_v.weight", &[WIDTH, 8], None);
                add("attn_output.weight", &[16, WIDTH], None);
                add("attn_q_norm.weight", &[8], Some(1.0));
                add("attn_k_norm.weight", &[8], Some(1.0));
            }
        }
    }
    let specs = tensors.iter().map(|(spec, _)| spec.clone()).collect();
    let mut writer =
        GgufWriter::new(std::fs::File::create(path).unwrap(), &metadata, specs).unwrap();
    for (_, bytes) in tensors {
        writer.write_tensor(&bytes).unwrap();
    }
    writer.finish().unwrap();
}

fn args(model: &Path, projector: &Path, input: &str, extra: &[&str]) -> Vec<String> {
    [
        "--cpu",
        "--json",
        "--mmproj",
        projector.to_str().unwrap(),
        "--video-frames",
        input,
    ]
    .into_iter()
    .chain(extra.iter().copied())
    .chain([model.to_str().unwrap()])
    .map(str::to_owned)
    .collect()
}

fn refuse_unmapped(args: Vec<String>, expected: &str) {
    let before = weight_file_mappings_created();
    let err = embed_cli::run_cli(args).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(s) | Error::Unsupported(s) if s.contains(expected)),
        "{err}"
    );
    assert_eq!(
        weight_file_mappings_created(),
        before,
        "AVI refusal created a weight mapping"
    );
}

#[test]
fn encoded_video_tensor_bearing_gguf_preflight_refusal_creates_no_weight_mappings() {
    let dir = TmpPath::dir("encoded-video", "mappings");
    let model = dir.join("model.gguf");
    let projector = dir.join("projector.gguf");
    let wrong = dir.join("wrong.gguf");
    let avi = dir.join("clip.avi");
    write_host(&model, "qwen35", 4, true);
    write_tiny_vis_gguf(&projector, WIDTH);
    write_tiny_vis_gguf(&wrong, WIDTH * 2);
    std::fs::write(&avi, fixture::avi(3, 2, &[FIRST], &[])).unwrap();

    // Positive control: the old header loader maps these same tensor-bearing fixtures.
    let before = weight_file_mappings_created();
    for path in [&model, &projector] {
        let g = Gguf::open_header_only(path, Device::Cpu).unwrap();
        assert!(!g.tensors().is_empty());
    }
    assert_eq!(weight_file_mappings_created() - before, 2);
    refuse_unmapped(
        args(&model, &wrong, avi.to_str().unwrap(), &[]),
        "vision projection_dim 32 != model hidden_size 16",
    );
    refuse_unmapped(
        args(&model, &projector, avi.to_str().unwrap(), &[]),
        "exceeds max_position_embeddings 4",
    );
}

#[test]
fn encoded_video_gguf_host_admission_precedes_weights() {
    let dir = TmpPath::dir("encoded-video", "host-admission");
    let projector = dir.join("projector.gguf");
    let avi = dir.join("clip.avi");
    write_tiny_vis_gguf(&projector, WIDTH);
    std::fs::write(&avi, fixture::avi(3, 2, &[FIRST], &[])).unwrap();
    for arch in ["qwen35", "qwen35moe", "lfm2", "lfm2moe"] {
        let path = dir.join(format!("{arch}.gguf"));
        let supported = arch.starts_with("qwen35");
        write_host(&path, arch, if supported { 4 } else { 128 }, false);
        let expected = if supported {
            "exceeds max_position_embeddings 4"
        } else {
            "hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1"
        };
        refuse_unmapped(
            args(&path, &projector, avi.to_str().unwrap(), &[]),
            expected,
        );
    }
}

#[test]
fn encoded_video_qwen35_gguf_exact_readout_and_preweight_prompt_limit() {
    let dir = TmpPath::dir("encoded-video", "qwen35-readout");
    let projector = dir.join("projector.gguf");
    let model = dir.join("model.gguf");
    let avi = dir.join("clip.avi");
    let first = dir.join("first.jpg");
    let second = dir.join("second.jpg");
    write_host(&model, "qwen35", 128, true);
    write_tiny_vis_gguf(&projector, WIDTH);
    std::fs::write(&avi, fixture::avi(3, 2, &[FIRST, SECOND], &[])).unwrap();
    std::fs::write(&first, FIRST).unwrap();
    std::fs::write(&second, SECOND).unwrap();
    let stills = format!("{},{}", first.display(), second.display());
    let run = |input| {
        let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .arg("embed")
            .args(args(&model, &projector, input, &["--text", "abc"]))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&out.stderr)
                .matches("lacks task metadata")
                .count(),
            1
        );
        let parsed = json::parse_bytes(&out.stdout).unwrap();
        let rows = parsed.as_array().unwrap();
        assert_eq!(rows.len(), 1);
        let row: Vec<_> = rows[0]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(row.len(), WIDTH);
        bits(&row)
    };
    assert_eq!(run(avi.to_str().unwrap()), run(&stills));
    let text = "a".repeat(128);
    refuse_unmapped(
        args(
            &model,
            &projector,
            avi.to_str().unwrap(),
            &["--text", &text],
        ),
        "exceeds max_position_embeddings 128",
    );
}
