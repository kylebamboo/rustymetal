//! Mode-specific quantize refusals using paths with no model weights.

use crate::{TmpPath, run_code};
use std::fs;

#[test]
fn quantize_inapplicable_options_refused_before_io() {
    let work = TmpPath::dir("quantize-mode-flags", "root");
    let input = work.join("dummy.gguf");
    let empty_overrides = work.join("empty.txt");
    let missing_overrides = work.join("missing.txt");
    let missing_imatrix = work.join("missing.dat");
    fs::write(&input, []).unwrap();
    fs::write(&empty_overrides, []).unwrap();

    // A directory is an invalid output. The input files also cannot reach a model or imatrix loader.
    let dir = work.to_str().unwrap();
    let gguf = input.to_str().unwrap();
    let imatrix = missing_imatrix.to_str().unwrap();
    let missing = missing_overrides.to_str().unwrap();
    let empty = empty_overrides.to_str().unwrap();
    let cases = [
        (
            dir,
            "f16",
            &["--tensor-type-file", missing, "--threads=4"][..],
            "--tensor-type-file",
            "float HF conversion",
        ),
        (
            dir,
            "bf16",
            &["--threads", "4", "--tensor-type-file", empty],
            "--threads",
            "float HF conversion",
        ),
        (
            dir,
            "f32",
            &["--tensor-type-file", empty],
            "--tensor-type-file",
            "float HF conversion",
        ),
        (
            gguf,
            "f16",
            &[
                "--ple-only",
                &format!("--tensor-type-file={empty}"),
                "--name=demo",
            ],
            "--tensor-type-file",
            "GGUF PLE split",
        ),
        (
            gguf,
            "bf16",
            &["--no-ple", "--pre=llama-bpe", "--tensor-type-file", missing],
            "--pre",
            "GGUF PLE split",
        ),
        (
            gguf,
            "q8_0",
            &["--tensor-type-file", missing, "--name=demo"],
            "--name",
            "GGUF input",
        ),
        (
            gguf,
            "q8_0",
            &[
                "--tensor-type-file",
                missing,
                "--pre",
                "llama-bpe",
                "--name=demo",
            ],
            "--pre",
            "GGUF input",
        ),
    ];
    for (input, ty, extra, flag, mode) in cases {
        let base = [
            "quantize",
            "--type",
            ty,
            "--input",
            input,
            "--output",
            dir,
            "--imatrix",
            imatrix,
        ];
        let args = [base.as_slice(), extra].concat();
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: {stderr}");
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
        assert_eq!(
            stderr,
            format!("quantize: {flag} is not supported for {mode}\n"),
            "{args:?}"
        );
    }
}

#[test]
fn quantize_ple_only_no_ops_refused_before_io() {
    let work = TmpPath::dir("quantize-ple-only-flags", "root");
    let input = work.join("dummy.gguf");
    let missing_overrides = work.join("missing.txt");
    let missing_imatrix = work.join("missing.dat");
    fs::write(&input, []).unwrap();
    let dir = work.to_str().unwrap();
    let gguf = input.to_str().unwrap();
    let cases = [
        (dir, "bf16", &["--pre", "llama-bpe"][..], "--pre"),
        (dir, "q8_0", &["--pre=llama-bpe"], "--pre"),
        (dir, "q8_0", &["--output-tensor-type", "bf16"], "--output-tensor-type"),
        (gguf, "q8_0", &["--output-tensor-type=bf16"], "--output-tensor-type"),
        (dir, "q8_0", &["--leave-output-tensor"], "--leave-output-tensor"),
        (gguf, "q8_0", &["--leave-output-tensor"], "--leave-output-tensor"),
    ];
    for (input, ty, extra, flag) in cases {
        let mut args = vec!["quantize", "--type", ty, "--input", input, "--output", dir, "--ple-only"];
        if ty == "q8_0" {
            args.extend(["--tensor-type-file", missing_overrides.to_str().unwrap()]);
        }
        args.extend(["--imatrix", missing_imatrix.to_str().unwrap()]);
        args.extend_from_slice(extra);
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: {stderr}");
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
        assert_eq!(stderr, format!("quantize: {flag} is not supported with --ple-only\n"), "{args:?}");
    }
}

#[test]
fn quantize_float_type_errors_precede_io() {
    let work = TmpPath::dir("quantize-float-type-errors", "root");
    let input = work.join("dummy.gguf");
    let missing_imatrix = work.join("missing.dat");
    fs::write(&input, []).unwrap();
    let dir = work.to_str().unwrap();
    let gguf = input.to_str().unwrap();
    let imatrix = missing_imatrix.to_str().unwrap();
    let cases = [
        (
            dir,
            &[][..],
            "quantize: --imatrix needs a quantised --type\n",
        ),
        (
            gguf,
            &["--ple-only"],
            "quantize: --imatrix needs a quantised --type\n",
        ),
        (
            gguf,
            &[],
            "quantize: --type f16/bf16/f32 converts a Hugging Face directory; a GGUF input needs a quantised type\n",
        ),
    ];
    for (input, extra, expected) in cases {
        let base = [
            "quantize",
            "--type=f16",
            "--input",
            input,
            "--output",
            dir,
            "--imatrix",
            imatrix,
        ];
        let args = [base.as_slice(), extra].concat();
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(1), "{args:?}: {stderr}");
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
        assert_eq!(stderr, expected, "{args:?}");
    }
}

#[test]
fn quantize_override_files_follow_cli_order() {
    let work = TmpPath::dir("quantize-override-order", "root");
    let dir = work.to_str().unwrap();
    let missing_file = work.join("missing-overrides.txt");
    let file_flag = format!("--tensor-type-file={}", missing_file.display());
    let inline_flag = "--tensor-type=malformed";
    for (extra, expected) in [
        (
            [file_flag.as_str(), inline_flag],
            missing_file.to_str().unwrap(),
        ),
        (
            [inline_flag, file_flag.as_str()],
            "malformed --tensor-type \"malformed\" (expected NAME=TYPE)",
        ),
    ] {
        let base = ["quantize", "--type=q8_0", "--input", dir, "--output", dir];
        let args = [base.as_slice(), &extra].concat();
        let (code, _, stderr) = run_code(&args);
        assert_eq!(code, Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(expected), "{args:?}: {stderr}");
    }
}

#[test]
fn quantize_missing_hf_dir_reports_missing_path_not_gguf_flag_error() {
    let work = TmpPath::dir("quantize-missing-dir", "root");
    let missing_dir = work.join("typo-hf-dir");
    let out = work.join("out.gguf");
    let (code, stdout, stderr) = run_code(&[
        "quantize",
        "--type",
        "q8_0",
        "--input",
        missing_dir.to_str().unwrap(),
        "--output",
        out.to_str().unwrap(),
        "--name",
        "demo",
    ]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stdout.is_empty(), "{stdout}");
    assert!(
        stderr.contains("typo-hf-dir") && !stderr.contains("not supported for GGUF input"),
        "{stderr}"
    );
}
