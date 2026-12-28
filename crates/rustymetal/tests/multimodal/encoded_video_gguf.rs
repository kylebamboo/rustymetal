//! Synthetic Qwen3.5 checkpoints for encoded-video admission and Exact readout.

use super::encoded_video::{FIRST, SECOND, fixture};
use crate::audio_fixture::{bits, det_vec, pack_f32, write_tiny_vis_gguf};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value, parse_header_from_file};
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
    types[0] = 4; // Separate long batch input into small BPE fragments.
    types[4..7].fill(4); // user-defined vision tokens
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

    write_host(&model, "qwen35", 128, true);
    let primary = dir.join("split-00001-of-00002.gguf");
    let sibling = dir.join("split-00002-of-00002.gguf");
    let mut metadata = parse_header_from_file(&projector).unwrap().metadata;
    metadata.extend([
        ("split.no".into(), Value::U16(0)),
        ("split.count".into(), Value::U16(2)),
        ("split.tensors.count".into(), Value::U64(2)),
    ]);
    write_split_tensor(&primary, &metadata, "split_tensor_0");
    let before = weight_file_mappings_created();
    let err = embed_cli::run_cli(args(&model, &primary, avi.to_str().unwrap(), &[])).unwrap_err();
    let message = format!("missing GGUF split shard 2 of 2: {}", sibling.display());
    assert!(matches!(err, Error::Io(ref s) if s == &message), "{err}");
    assert_eq!(weight_file_mappings_created(), before);

    let tok = rustymetal::tokenizer::Tokenizer::from_gguf_header(
        &parse_header_from_file(&model).unwrap(),
    )
    .unwrap();
    let preflight_store = || rustymetal::vision::header_only_store(&primary, (None, None), &tok);
    assert!(matches!(preflight_store(), Err(Error::Io(s)) if s == message));
    let mut sibling_meta = [
        ("split.no".into(), Value::U16(1)),
        ("split.count".into(), Value::U16(2)),
        ("split.tensors.count".into(), Value::U64(2)),
    ];
    write_split_tensor(&sibling, &sibling_meta, "split_tensor_0");
    assert!(
        matches!(preflight_store(), Err(Error::Format(s)) if s == "duplicate tensor \"split_tensor_0\" across GGUF split shards")
    );
    sibling_meta[2].1 = Value::U64(3);
    write_split_tensor(&sibling, &sibling_meta, "split_tensor_1");
    let message = format!(
        "GGUF shard {} has split.tensors.count 3 (expected 2)",
        sibling.display()
    );
    assert!(matches!(preflight_store(), Err(Error::Format(s)) if s == message));
    let primary_total = metadata.len() - 1;
    metadata[primary_total].1 = Value::U64(3);
    write_split_tensor(&primary, &metadata, "split_tensor_0");
    assert!(
        matches!(preflight_store(), Err(Error::Format(s)) if s == "GGUF metadata: split.tensors.count is 3, found 2 tensors across 2 shard(s)")
    );
    metadata[primary_total].1 = Value::U64(2);
    sibling_meta[2].1 = Value::U64(2);
    write_split_tensor(&primary, &metadata, "split_tensor_0");
    write_split_tensor(&sibling, &sibling_meta, "split_tensor_1");
    assert!(preflight_store().is_ok());
    assert_eq!(weight_file_mappings_created(), before);
}

fn write_split_tensor(path: &Path, metadata: &[(String, Value)], name: &str) {
    let spec = TensorSpec {
        name: name.into(),
        ty: GgmlType::F32,
        dims: vec![1],
    };
    let mut writer =
        GgufWriter::new(std::fs::File::create(path).unwrap(), metadata, vec![spec]).unwrap();
    writer.write_tensor(&[0; 4]).unwrap();
    writer.finish().unwrap();
}

#[test]
fn encoded_video_cli_batch_prompt_caps_raw_ids_before_weights_or_pixels() {
    const CLIP_BYTES: usize = 16 << 20;
    const RAW_BYTES: usize = (64 << 20) - CLIP_BYTES;
    // The first padded luma plane of the 67x45 4:2:0 fixture.
    const PLANE_BYTES: usize = 80 * 48;
    let dir = TmpPath::dir("encoded-video", "batch-prompt");
    let model = dir.join("model.gguf");
    let projector = dir.join("projector.gguf");
    let avi = dir.join("clip.avi");
    let batch = dir.join("prefix.txt");
    write_host(&model, "qwen35", u32::MAX, true);
    write_tiny_vis_gguf(&projector, WIDTH);

    let sample = include_bytes!("../fixtures/images/j_420.jpg");
    let small = fixture::avi(67, 45, &[sample], &[]);
    {
        let junk = fixture::chunk(b"JUNK", &vec![0; CLIP_BYTES - small.len() - 8]);
        let input = fixture::avi(67, 45, &[sample], &junk);
        assert_eq!(input.len(), CLIP_BYTES);
        std::fs::write(&avi, &input).unwrap();
    }
    let control = rustymetal::video::EncodedVideo::parse(&small).unwrap();
    let (decoded, usage) = metal::test_alloc::heap_usage_with_size(PLANE_BYTES, || {
        control.visit_frames(|_, _| Ok(()))
    });
    decoded.unwrap();
    assert!(
        usage.matching_allocations > 0,
        "pixel allocation probe missed the control"
    );

    // One ID per byte. Short fragments keep tokenizer scratch allocations distinct
    // from the raw-ID buffer, and the automatic vision marker makes the prompt over budget.
    let piece = format!("{}!", "a".repeat(4095));
    std::fs::write(
        &batch,
        piece.repeat(RAW_BYTES / size_of::<u32>() / piece.len()),
    )
    .unwrap();
    let argv = args(
        &model,
        &projector,
        avi.to_str().unwrap(),
        &["--batch-file", batch.to_str().unwrap()],
    );
    let before = weight_file_mappings_created();
    let (result, usage) =
        metal::test_alloc::heap_usage_with_size(PLANE_BYTES, || embed_cli::run_cli(argv));
    assert!(
        matches!(&result, Err(Error::InvalidArgument(s)) if s == "video: preparation exceeds 67108864 bytes"),
        "{result:?}"
    );
    assert_eq!(
        usage.largest_allocation, RAW_BYTES,
        "raw-ID capacity reached its cap without growing past it"
    );
    assert_eq!(
        usage.matching_allocations, 0,
        "CLI refusal allocated a JPEG plane"
    );
    assert_eq!(weight_file_mappings_created(), before);
}

#[test]
fn legacy_video_reports_early_webp_header_error_before_later_read_error() {
    let dir = TmpPath::dir("video-stills", "early-webp-error");
    let model = dir.join("model.gguf");
    let projector = dir.join("projector.gguf");
    let malformed = dir.join("bad.webp");
    let missing = dir.join("missing.jpg");
    write_host(&model, "qwen35", 128, true);
    write_tiny_vis_gguf(&projector, WIDTH);
    let bytes = b"RIFF\x04\0\0\0WEBP";
    std::fs::write(&malformed, bytes).unwrap();
    let list = format!("{},{}", malformed.display(), missing.display());
    let actual = embed_cli::run_cli(args(&model, &projector, &list, &[])).unwrap_err();
    assert!(
        matches!(&actual, Error::Format(s) if s == "image: bad WebP RIFF size"),
        "{actual}"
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
