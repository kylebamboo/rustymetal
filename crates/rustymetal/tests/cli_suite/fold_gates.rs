use crate::{TmpPath, assert_refused, run_code, run_full};

#[test]
fn fold_gates_cli_refuses_conflicts_thresholds_and_unsupported_models() {
    let dir = TmpPath::dir("fold-gates-cli", "model");
    let input = dir.to_str().unwrap();
    let calib = dir.join("calibration.txt");
    let calib_path = calib.to_str().unwrap();
    std::fs::write(&calib, "ab").unwrap();
    let config = dir.join("config.json");
    std::fs::write(&config, r#"{"model_type":"gemma4_text"}"#).unwrap();
    let (code, _, err) = run_code(&["prune", "fold-gates", input, "--calib", calib_path]);
    assert_eq!(code, Some(2));
    assert_eq!(
        err.trim(),
        "prune fold-gates: --out is required unless --dry-run"
    );
    for flag in ["--max-kl", "--max-layer-kl"] {
        for value in ["0", "-0.1", "NaN", "inf"] {
            let (code, _, err) = run_code(&[
                "prune",
                "fold-gates",
                input,
                "--calib",
                calib_path,
                "--dry-run",
                flag,
                value,
            ]);
            assert_eq!(code, Some(2));
            assert_eq!(err.trim(), format!("{flag} must be finite and > 0"));
        }
    }
    let (code, _, err) = run_code(&[
        "prune",
        "fold-gates",
        input,
        "--calib",
        calib_path,
        "--out",
        input,
    ]);
    assert_eq!(code, Some(2));
    assert_eq!(
        err.trim(),
        format!("output {input} is one of the input files")
    );
    let (code, _, err) = run_code(&[
        "prune",
        "fold-gates",
        input,
        "--calib",
        calib_path,
        "--dry-run",
    ]);
    assert_eq!(code, Some(1));
    assert_eq!(
        err.trim(),
        "prune fold-gates: Gemma 4 PLE input_gate is context-modulated and cannot be folded"
    );
    std::fs::write(config, r#"{"model_type":"llama"}"#).unwrap();
    assert_refused(
        &[
            "prune",
            "fold-gates",
            input,
            "--calib",
            calib_path,
            "--dry-run",
        ],
        "prune fold-gates: unsupported architecture",
    );
    let (ok, help, err) = run_full(&["prune", "fold-gates", "--help"]);
    assert!(ok, "{err}");
    for flag in [
        "--out",
        "--calib",
        "--max-kl",
        "--max-layer-kl",
        "--max-layers",
        "--dry-run",
        "--dequant-ok",
    ] {
        assert!(help.contains(flag), "missing {flag} in fold-gates help");
    }
}
