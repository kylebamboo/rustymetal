//! One full default spillcheck scan in the release suite on Apple silicon.

const LOCAL_SKIP: &str = "spillcheck ratchet: skipped on an unbaselined Metal profile";

fn check_status(code: Option<i32>, stderr: &[u8], required: bool) -> Result<Option<&'static str>, String> {
    match code {
        Some(0) => Ok(None),
        Some(77) if !required => Ok(Some(LOCAL_SKIP)),
        _ => Err(format!("spillcheck exited with {code:?}\n{}", String::from_utf8_lossy(stderr))),
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64", not(debug_assertions)))]
#[test]
fn default_t1_decode_spills_match_the_host_baseline() -> Result<(), String> {
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spillcheck");
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_spillcheck"))
        .arg("--ratchet")
        .arg(fixtures)
        .env("RUSTYMETAL_NO_PIPELINE_CACHE", "1")
        .output()
        .map_err(|error| format!("cannot run spillcheck: {error}"))?;
    let required = std::env::var("RUSTMLX_SPILL_RATCHET_REQUIRED").as_deref() == Ok("1");
    if let Some(message) = check_status(output.status.code(), &output.stderr, required)? {
        eprintln!("{message}");
    }
    Ok(())
}

#[test]
fn only_an_unbaselined_profile_can_skip_locally() {
    let diagnostic = b"spillcheck ratchet: no baseline for Test GPU / 0TEST / test-caps\n";
    assert_eq!(check_status(Some(77), diagnostic, false), Ok(Some(LOCAL_SKIP)));
    assert_eq!(
        check_status(Some(77), diagnostic, true),
        Err("spillcheck exited with Some(77)\nspillcheck ratchet: no baseline for Test GPU / 0TEST / test-caps\n".into())
    );
    for required in [false, true] {
        assert_eq!(check_status(Some(0), b"", required), Ok(None));
        for code in [Some(1), Some(2), None] {
            assert!(check_status(code, b"failure", required).is_err());
        }
    }
}
