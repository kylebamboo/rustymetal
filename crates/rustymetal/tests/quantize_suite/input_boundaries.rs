//! Bounded malformed imatrix fixtures and quantizer input refusals.

use crate::ext::tmp;
use rustymetal::Error;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_quantize::{
    PlanOverrides, QuantImatrix, QuantType, QuantizeOptions, quantize_gguf,
};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::imatrix::Imatrix;
use std::fs;
use std::path::Path;

const TENSOR: &str = "blk.0.attn_q.weight";

fn legacy_entry(out: &mut Vec<u8>, name: &[u8], calls: i32, values: &[f32]) {
    out.extend((name.len() as i32).to_le_bytes());
    out.extend(name);
    out.extend(calls.to_le_bytes());
    out.extend((values.len() as i32).to_le_bytes());
    out.extend(values.iter().flat_map(|x| x.to_le_bytes()));
}

fn legacy(values: &[f32]) -> Vec<u8> {
    let mut bytes = 1_i32.to_le_bytes().to_vec();
    legacy_entry(&mut bytes, TENSOR.as_bytes(), 2, values);
    bytes
}

fn write_gguf(md: &[(String, Value)], tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    let specs = tensors
        .iter()
        .map(|(name, dims, _)| TensorSpec {
            name: (*name).into(),
            dims: dims.to_vec(),
            ty: GgmlType::F32,
        })
        .collect();
    let mut bytes = Vec::new();
    let mut writer = GgufWriter::new(std::io::Cursor::new(&mut bytes), md, specs).unwrap();
    for (_, _, values) in tensors {
        let data: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        writer.write_tensor(&data).unwrap();
    }
    writer.finish().unwrap();
    bytes
}

fn gguf_imatrix(values: &[f32], counts: &[f32], chunk_count: Value) -> Vec<u8> {
    write_gguf(
        &[
            (
                "imatrix.datasets".into(),
                Value::Array(ArrayValue::String(vec![])),
            ),
            ("imatrix.chunk_count".into(), chunk_count),
            ("imatrix.chunk_size".into(), Value::U32(16)),
        ],
        &[
            ("blk.0.attn_q.weight.in_sum2", &[values.len(), 1], values),
            ("blk.0.attn_q.weight.counts", &[1, counts.len()], counts),
        ],
    )
}

fn expect_format(bytes: &[u8], diagnostic: &str) {
    let err = Imatrix::from_bytes(bytes).unwrap_err();
    assert!(
        matches!(&err, Error::Format(s) if s.contains(diagnostic)),
        "{err:?}"
    );
}

#[test]
fn legacy_imatrix_refuses_truncated_entries_bad_lengths_and_non_utf8_names() {
    let valid = legacy(&[2.0, 4.0]);
    for n in 0..valid.len() {
        assert!(
            matches!(Imatrix::from_bytes(&valid[..n]), Err(Error::Format(_))),
            "accepted truncated entry at byte {n}"
        );
    }
    for count in [0, -1] {
        expect_format(&i32::to_le_bytes(count), "no data");
    }
    expect_format(&i32::MAX.to_le_bytes(), "failed reading name");
    for length in [-1, i32::MAX] {
        let bytes: Vec<_> = 1_i32
            .to_le_bytes()
            .into_iter()
            .chain(length.to_le_bytes())
            .collect();
        expect_format(&bytes, "failed reading name");
    }
    let mut name = 1_i32.to_le_bytes().to_vec();
    legacy_entry(&mut name, &[0xff], 2, &[2.0]);
    expect_format(&name, "name is not UTF-8");

    let count_start = 4 + 4 + TENSOR.len() + 4;
    for (count, diagnostic) in [
        (0_i32, "number of values"),
        (-1, "number of values"),
        (i32::MAX, "failed reading data"),
    ] {
        let mut bytes = valid.clone();
        bytes[count_start..count_start + 4].copy_from_slice(&count.to_le_bytes());
        expect_format(&bytes, diagnostic);
    }
    assert_eq!(
        Imatrix::from_bytes(&valid).unwrap().quant_weights()[TENSOR],
        [1.0, 2.0]
    );
}

#[test]
fn imatrix_duplicate_names_and_nonpositive_counts_follow_format_contracts() {
    let mut duplicate = 2_i32.to_le_bytes().to_vec();
    legacy_entry(&mut duplicate, TENSOR.as_bytes(), 7, &[70.0]);
    legacy_entry(&mut duplicate, TENSOR.as_bytes(), 0, &[3.0, 5.0]);
    let parsed = Imatrix::from_bytes(&duplicate).unwrap();
    assert_eq!(parsed.entries.len(), 1);
    assert_eq!(parsed.quant_weights()[TENSOR], [3.0, 5.0]);

    for count in [0.0, -1.0] {
        let bytes = gguf_imatrix(&[2.0, 6.0], &[count], Value::U32(1));
        assert_eq!(
            Imatrix::from_bytes(&bytes).unwrap().quant_weights()[TENSOR],
            [1.0, 1.0]
        );
    }

    let mut bytes = write_gguf(
        &[],
        &[
            ("blk.0.attn_q.weight.counts", &[1], &[2.0]),
            ("blk.1.attn_q.weight.counts", &[1], &[3.0]),
        ],
    );
    let original = b"blk.1.attn_q.weight.counts";
    let start = bytes
        .windows(original.len())
        .position(|s| s == original)
        .unwrap();
    bytes[start..start + original.len()].copy_from_slice(b"blk.0.attn_q.weight.counts");
    expect_format(&bytes, "duplicate tensor name");
}

#[test]
fn gguf_imatrix_refuses_malformed_headers_counts_and_tensor_names() {
    let valid = gguf_imatrix(&[2.0, 6.0], &[2.0], Value::U32(1));
    let header = rustymetal::gguf::parse_header(&valid).unwrap();
    let last_tensor_byte = header
        .tensors
        .iter()
        .map(|t| t.offset + t.nbytes)
        .max()
        .unwrap();
    for n in [
        4,
        7,
        23,
        header.data_start - 1,
        header.data_start + last_tensor_byte - 1,
    ] {
        assert!(
            matches!(Imatrix::from_bytes(&valid[..n]), Err(Error::Format(_))),
            "accepted truncated GGUF at byte {n}"
        );
    }
    let mut corrupt = valid.clone();
    corrupt[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    expect_format(&corrupt, "version");
    corrupt.clone_from(&valid);
    corrupt[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    expect_format(&corrupt, "tensor infos cannot fit");
    let name = b"blk.0.attn_q.weight.counts";
    let start = valid.windows(name.len()).position(|s| s == name).unwrap();
    corrupt.clone_from(&valid);
    corrupt[start] = 0xff;
    expect_format(&corrupt, "UTF-8");

    expect_format(
        &gguf_imatrix(&[2.0], &[1.0], Value::I32(-1)),
        "must be a u32",
    );
    expect_format(
        &gguf_imatrix(&[2.0], &[1.0, 2.0], Value::U32(1)),
        "mismatched sums and counts",
    );
    for count in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        expect_format(
            &gguf_imatrix(&[2.0], &[count], Value::U32(1)),
            "non-finite count",
        );
    }
    assert_eq!(
        Imatrix::from_bytes(&valid).unwrap().quant_weights()[TENSOR],
        [1.0, 3.0]
    );
}

fn write_source(path: &Path) {
    let md = [
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(1)),
        ("llama.context_length".into(), Value::U32(32)),
        ("llama.embedding_length".into(), Value::U32(32)),
        ("llama.attention.head_count".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    fs::write(path, write_gguf(&md, &[(TENSOR, &[32, 2], &[0.5; 64])])).unwrap();
}

#[test]
fn quantize_refuses_nonfinite_importance_without_replacing_output() {
    let src = tmp("boundary-source.gguf");
    let im_path = tmp("boundary-imatrix");
    let out = tmp("boundary-output.gguf");
    write_source(&src);
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut values = [2.0; 32];
        values[31] = invalid;
        for bytes in [
            legacy(&values),
            gguf_imatrix(&values, &[2.0], Value::U32(1)),
        ] {
            fs::write(&im_path, bytes).unwrap();
            fs::write(&out, b"previous output").unwrap();
            let opts = QuantizeOptions {
                imatrix: Some(QuantImatrix::open(&im_path).unwrap()),
                ..Default::default()
            };
            let err = quantize_gguf(&src, &out, QuantType::Q4_0, &opts).unwrap_err();
            assert!(
                matches!(&err, Error::Format(s) if s.contains("non-finite") && s.contains(TENSOR)),
                "{err:?}"
            );
            assert_eq!(fs::read(&out).unwrap(), b"previous output");
        }
    }
    fs::write(&im_path, legacy(&[2.0; 32])).unwrap();
    let opts = QuantizeOptions {
        imatrix: Some(QuantImatrix::open(&im_path).unwrap()),
        ..Default::default()
    };
    let report = quantize_gguf(&src, &out, QuantType::Q4_0, &opts).unwrap();
    assert_eq!(report.len(), 1);
    assert!(report[0].imatrix);
    assert_eq!(
        Gguf::open(&out, rustymetal::Device::Cpu)
            .unwrap()
            .info(TENSOR)
            .unwrap()
            .ty,
        GgmlType::Q4_0
    );
}

#[test]
fn malformed_type_rules_preserve_prior_rules_and_allow_a_valid_retry() {
    let mut overrides = PlanOverrides::default();
    overrides.push_tensor_type("ATTN_Q=Q8_0").unwrap();
    for rule in [
        "",
        "attn_q",
        "=q8_0",
        "attn_q=",
        "attn_q=q4_0=q8_0",
        "[=q8_0",
        "(attn=q8_0",
        "attn=unknown",
    ] {
        assert!(
            matches!(
                overrides.push_tensor_type(rule),
                Err(Error::InvalidArgument(_))
            ),
            "{rule:?}"
        );
        assert_eq!(overrides.tensor_types.len(), 1);
        assert!(overrides.tensor_types[0].0.is_match(TENSOR));
        assert_eq!(overrides.tensor_types[0].1, GgmlType::Q8_0);
    }
    overrides.push_tensor_type("attn=nvfp4").unwrap();
    assert_eq!(overrides.tensor_types[1].1, GgmlType::NVFP4);
    overrides.push_tensor_type("attn=tq1_0").unwrap();
    assert_eq!(overrides.tensor_types[2].1, GgmlType::TQ1_0);
    overrides.push_tensor_type("attn=tq2_0").unwrap();
    assert_eq!(overrides.tensor_types[3].1, GgmlType::TQ2_0);
    overrides.push_tensor_type("attn_k=q4_1").unwrap();
    assert_eq!(overrides.tensor_types.len(), 5);
    assert_eq!(overrides.tensor_types[4].1, GgmlType::Q4_1);
}

#[test]
fn cli_refuses_bad_type_overrides_before_publishing() {
    let src = tmp("cli-boundary-source.gguf");
    let out = tmp("cli-boundary-output.gguf");
    let rules = tmp("cli-boundary-rules.txt");
    write_source(&src);
    fs::write(&rules, b"attn_q=q8_0\nattn_k=unknown\n").unwrap();
    fs::write(&out, b"previous output").unwrap();
    let run = |flag: &str, value: &std::ffi::OsStr| {
        std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(["quantize", "--type", "q4_k_m", "--input"])
            .arg(&*src)
            .arg("--output")
            .arg(&*out)
            .arg(flag)
            .arg(value)
            .output()
            .unwrap()
    };
    for (flag, value, code, diagnostic) in [
        (
            "--override",
            std::ffi::OsStr::new("attn_q=q8_0"),
            2,
            "usage: quantize",
        ),
        (
            "--tensor-type",
            std::ffi::OsStr::new("[=q8_0"),
            1,
            "--tensor-type pattern",
        ),
        (
            "--tensor-type-file",
            rules.as_os_str(),
            1,
            "unknown ggml type",
        ),
    ] {
        let result = run(flag, value);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(code), "{flag}: {stderr}");
        assert!(stderr.contains(diagnostic), "{flag}: {stderr}");
        assert_eq!(fs::read(&out).unwrap(), b"previous output");
    }
    let result = run("--tensor-type", std::ffi::OsStr::new("attn_q=q8_0"));
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let gguf = Gguf::open(&out, rustymetal::Device::Cpu).unwrap();
    assert_eq!(gguf.info(TENSOR).unwrap().ty, GgmlType::Q8_0);
}

#[test]
fn cli_iq3_flag_value_parity_imatrix_and_hf_outtype_refusals() {
    let missing = "/nonexistent-rustymetal-iq3-input.gguf";
    let out = tmp("cli-iq3-output.gguf");
    let out_str = out.to_str().unwrap();
    let run = |args: &[&str]| {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(args)
            .output()
            .unwrap();
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };
    for cli_name in ["iq3_s", "iq3_s_pure"] {
        let space = run(&["quantize", "--type", cli_name, "--input", missing, "--output", out_str]);
        let eq_type = format!("--type={cli_name}");
        let eq_in = format!("--input={missing}");
        let eq_out = format!("--output={out_str}");
        let equals = run(&["quantize", &eq_type, &eq_in, &eq_out]);
        assert_eq!(space, equals, "{cli_name}");
        assert_eq!(space.0, Some(1), "{cli_name}: {}", space.2);
        assert!(space.2.contains(missing), "{cli_name}: {}", space.2);
    }
    let expected_err =
        "IQ3_XXS requires an importance matrix (--imatrix), matching the reference quantiser";
    for cli_name in ["iq3_xxs", "iq3_xxs_pure"] {
        let eq_type = format!("--type={cli_name}");
        for extra in [&[][..], &["--ple-only"][..]] {
            let mut space_args = vec![
                "quantize", "--type", cli_name, "--input", missing, "--output", "unused.gguf",
            ];
            space_args.extend_from_slice(extra);
            let mut eq_args = vec![
                "quantize", &eq_type, "--input", missing, "--output", "unused.gguf",
            ];
            eq_args.extend_from_slice(extra);
            let space = run(&space_args);
            let equals = run(&eq_args);
            assert_eq!(space, equals, "{cli_name} {extra:?}");
            assert_eq!(space.0, Some(2), "{cli_name} {extra:?}: {}", space.2);
            assert_eq!(space.2.trim_end(), expected_err, "{cli_name} {extra:?}");
        }
    }
    for cli_name in ["iq3_s", "iq3_s_pure", "iq3_xxs", "iq3_xxs_pure"] {
        let outtype = format!("--outtype={cli_name}");
        let (code, _, stderr) =
            run(&["hf-to-gguf", &outtype, "--input", missing, "--output", "unused.gguf"]);
        assert_eq!(code, Some(1), "{cli_name}: {stderr}");
        assert!(
            stderr.contains(&format!("--outtype must be f16, bf16 or f32, got \"{cli_name}\"")),
            "{cli_name}: {stderr}"
        );
    }
}

#[test]
fn cli_iq2_help_flag_value_parity_imatrix_hf_outtype_and_prewrite_refusals() {
    let missing = "/nonexistent-rustymetal-iq2-input.gguf";
    let run = |args: &[&str]| {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(args)
            .output()
            .unwrap();
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };
    let iq2_types = [
        ("iq2_xxs", "IQ2_XXS"),
        ("iq2_xxs_pure", "IQ2_XXS"),
        ("iq2_xs", "IQ2_XS"),
        ("iq2_xs_pure", "IQ2_XS"),
        ("iq2_s", "IQ2_S"),
        ("iq2_s_pure", "IQ2_S"),
        ("iq2_m", "IQ2_M"),
        ("iq2_m_pure", "IQ2_M"),
    ];
    // (a) `rustymetal quantize --help` (and exit-2 usage) enumerate all 8 iq2_* names.
    let (help_code, help_out, help_err) = run(&["quantize", "--help"]);
    assert_eq!(help_code, Some(0), "{help_err}");
    let (usage_code, _, usage_err) = run(&["quantize"]);
    assert_eq!(usage_code, Some(2), "{usage_err}");
    for (cli_name, _) in iq2_types {
        assert!(help_out.contains(cli_name), "--help missing {cli_name}");
        assert!(usage_err.contains(cli_name), "usage missing {cli_name}");
    }
    // (b) `--type <t>` and `--type=<t>` (plain and --ple-only) exit 2 upfront without --imatrix.
    for (cli_name, label) in iq2_types {
        let expected_err =
            format!("{label} requires an importance matrix (--imatrix), matching the reference quantiser");
        let eq_type = format!("--type={cli_name}");
        for extra in [&[][..], &["--ple-only"][..]] {
            let mut space_args = vec![
                "quantize", "--type", cli_name, "--input", missing, "--output", "unused.gguf",
            ];
            space_args.extend_from_slice(extra);
            let mut eq_args = vec![
                "quantize", &eq_type, "--input", missing, "--output", "unused.gguf",
            ];
            eq_args.extend_from_slice(extra);
            let space = run(&space_args);
            let equals = run(&eq_args);
            assert_eq!(space, equals, "{cli_name} {extra:?}");
            assert_eq!(space.0, Some(2), "{cli_name} {extra:?}: {}", space.2);
            assert_eq!(space.2.trim_end(), expected_err, "{cli_name} {extra:?}");
        }
    }
    // (c) `rustymetal hf-to-gguf --outtype=<t>` refuses all 8 iq2_* names with exit 1.
    for (cli_name, _) in iq2_types {
        let outtype = format!("--outtype={cli_name}");
        let (code, _, stderr) =
            run(&["hf-to-gguf", &outtype, "--input", missing, "--output", "unused.gguf"]);
        assert_eq!(code, Some(1), "{cli_name}: {stderr}");
        assert!(
            stderr.contains(&format!("--outtype must be f16, bf16 or f32, got \"{cli_name}\"")),
            "{cli_name}: {stderr}"
        );
    }
    // (d) Per-tensor override to iq2_xxs/iq2_xs on a later tensor without --imatrix fails
    // before creating or overwriting output (`previous output` untouched).
    let src = tmp("cli-iq2-prewrite-source.gguf");
    let out = tmp("cli-iq2-prewrite-output.gguf");
    let out_new = tmp("cli-iq2-prewrite-new.gguf");
    let md = [
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(1)),
        ("llama.context_length".into(), Value::U32(256)),
        ("llama.embedding_length".into(), Value::U32(256)),
        ("llama.attention.head_count".into(), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let zeros = vec![0.25f32; 256 * 2];
    fs::write(
        &src,
        write_gguf(
            &md,
            &[
                ("blk.0.attn_q.weight", &[256, 2], &zeros),
                ("blk.0.ffn_down.weight", &[256, 2], &zeros),
            ],
        ),
    )
    .unwrap();
    fs::write(&out, b"previous output").unwrap();
    let src_str = src.to_str().unwrap();
    let out_str = out.to_str().unwrap();
    let out_new_str = out_new.to_str().unwrap();
    for ty in ["iq2_xxs", "iq2_xs"] {
        let rule = format!("ffn_down={ty}");
        let (code, _, stderr) = run(&[
            "quantize", "--type", "q4_k_m", "--input", src_str, "--output", out_str,
            "--tensor-type", &rule,
        ]);
        assert_eq!(code, Some(1), "{ty}: {stderr}");
        assert!(
            stderr.contains(&format!("tensor \"blk.0.ffn_down.weight\": {ty}: importance weights are required")),
            "{ty}: {stderr}"
        );
        assert_eq!(fs::read(&out).unwrap(), b"previous output");
        let (code_new, _, stderr_new) = run(&[
            "quantize", "--type", "q4_k_m", "--input", src_str, "--output", out_new_str,
            "--tensor-type", &rule,
        ]);
        assert_eq!(code_new, Some(1), "{ty} new: {stderr_new}");
        assert!(!out_new.exists(), "{ty} created output on pre-write failure");
    }
}

#[test]
fn cli_iq1_help_flag_value_parity_imatrix_hf_outtype_and_prewrite_refusals() {
    let missing = "/nonexistent-rustymetal-iq1-input.gguf";
    let run = |args: &[&str]| {
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(args)
            .output()
            .unwrap();
        (
            output.status.code(),
            String::from_utf8_lossy(&output.stdout).into_owned(),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    };
    let iq1_types = [
        ("iq1_s", "IQ1_S"),
        ("iq1_s_pure", "IQ1_S"),
        ("iq1_m", "IQ1_M"),
        ("iq1_m_pure", "IQ1_M"),
    ];
    // (a) `rustymetal quantize --help` (and exit-2 usage) enumerate all 4 iq1_* names.
    let (help_code, help_out, help_err) = run(&["quantize", "--help"]);
    assert_eq!(help_code, Some(0), "{help_err}");
    let (usage_code, _, usage_err) = run(&["quantize"]);
    assert_eq!(usage_code, Some(2), "{usage_err}");
    for (cli_name, _) in iq1_types {
        assert!(help_out.contains(cli_name), "--help missing {cli_name}");
        assert!(usage_err.contains(cli_name), "usage missing {cli_name}");
    }
    // (b) `--type <t>` and `--type=<t>` (plain and --ple-only) exit 2 upfront without --imatrix.
    for (cli_name, label) in iq1_types {
        let expected_err =
            format!("{label} requires an importance matrix (--imatrix), matching the reference quantiser");
        let eq_type = format!("--type={cli_name}");
        for extra in [&[][..], &["--ple-only"][..]] {
            let mut space_args = vec![
                "quantize", "--type", cli_name, "--input", missing, "--output", "unused.gguf",
            ];
            space_args.extend_from_slice(extra);
            let mut eq_args = vec![
                "quantize", &eq_type, "--input", missing, "--output", "unused.gguf",
            ];
            eq_args.extend_from_slice(extra);
            let space = run(&space_args);
            let equals = run(&eq_args);
            assert_eq!(space, equals, "{cli_name} {extra:?}");
            assert_eq!(space.0, Some(2), "{cli_name} {extra:?}: {}", space.2);
            assert_eq!(space.2.trim_end(), expected_err, "{cli_name} {extra:?}");
        }
    }
    // (c) `rustymetal hf-to-gguf --outtype=<t>` refuses all 4 iq1_* names with exit 1.
    for (cli_name, _) in iq1_types {
        let outtype = format!("--outtype={cli_name}");
        let (code, _, stderr) =
            run(&["hf-to-gguf", &outtype, "--input", missing, "--output", "unused.gguf"]);
        assert_eq!(code, Some(1), "{cli_name}: {stderr}");
        assert!(
            stderr.contains(&format!("--outtype must be f16, bf16 or f32, got \"{cli_name}\"")),
            "{cli_name}: {stderr}"
        );
    }
    // (d) Per-tensor override to iq1_s on a later tensor without --imatrix fails before
    // creating or overwriting output (`previous output` untouched, zero `.rxq-*.partial`).
    let dir = crate::tmp_path::TmpPath::dir("rustymetal-cli-iq1-prewrite", "dir");
    let src = dir.join("source.gguf");
    let out = dir.join("output.gguf");
    let out_new = dir.join("output-new.gguf");
    let md = [
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(1)),
        ("llama.context_length".into(), Value::U32(256)),
        ("llama.embedding_length".into(), Value::U32(256)),
        ("llama.attention.head_count".into(), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ];
    let vals = vec![0.25f32; 256 * 2];
    fs::write(
        &src,
        write_gguf(
            &md,
            &[
                ("blk.0.attn_q.weight", &[256, 2], &vals),
                ("blk.0.ffn_down.weight", &[256, 2], &vals),
            ],
        ),
    )
    .unwrap();
    fs::write(&out, b"previous output").unwrap();
    let src_str = src.to_str().unwrap();
    let out_str = out.to_str().unwrap();
    let out_new_str = out_new.to_str().unwrap();
    let (code, _, stderr) = run(&[
        "quantize", "--type", "q4_k_m", "--input", src_str, "--output", out_str,
        "--tensor-type", "ffn_down=iq1_s",
    ]);
    assert_eq!(code, Some(1), "iq1_s: {stderr}");
    assert!(
        stderr.contains("tensor \"blk.0.ffn_down.weight\": iq1_s: importance weights are required"),
        "iq1_s: {stderr}"
    );
    assert_eq!(fs::read(&out).unwrap(), b"previous output");
    let (code_new, _, stderr_new) = run(&[
        "quantize", "--type", "q4_k_m", "--input", src_str, "--output", out_new_str,
        "--tensor-type", "ffn_down=iq1_s",
    ]);
    assert_eq!(code_new, Some(1), "iq1_s new: {stderr_new}");
    assert!(!out_new.exists(), "iq1_s created output on pre-write failure");
    let partials: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".rxq-"))
        .collect();
    assert!(partials.is_empty(), "iq1_s left partial files: {partials:?}");
}
