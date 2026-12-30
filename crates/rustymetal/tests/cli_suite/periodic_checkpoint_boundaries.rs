use crate::{TmpPath, run_code};

#[test]
fn periodic_cli_rejects_nonintegers_and_interval_overflow_before_model_load() {
    let tmp = TmpPath::dir("periodic-numeric", "cli");
    let model = tmp.join("absent.gguf");
    let out = tmp.join("output");
    for command in ["lora-train", "dpo-train"] {
        for flag in ["--save-every", "--keep-last-checkpoints"] {
            for value in ["-1", "1.0", "18446744073709551616"] {
                let arg = format!("{flag}={value}");
                let (code, _, err) = run_code(&[
                    command,
                    &arg,
                    "--out",
                    out.to_str().unwrap(),
                    model.to_str().unwrap(),
                ]);
                assert_eq!(code, Some(2), "{command} {arg}: {err}");
                assert_eq!(
                    err.lines().next(),
                    Some(format!("expected a non-negative integer, got {value:?}").as_str()),
                    "{command} {arg}",
                );
                assert!(!out.exists(), "{command} {arg} created an output directory");
            }
        }
    }
}
