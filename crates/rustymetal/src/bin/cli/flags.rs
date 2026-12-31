//! Shared CLI flag constants internal to the `rustymetal` binary.

/// Override local models directory (`--models-dir <DIR>` / `--models-dir=<DIR>`).
pub(crate) const MODELS_DIR: &str = "--models-dir";

/// Extract `<DIR>` from `--models-dir=<DIR>` when `arg` uses the inline `=` form.
pub(crate) fn strip_models_dir_eq(arg: &str) -> Option<&str> {
    arg.strip_prefix(MODELS_DIR)?.strip_prefix('=')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_dir_flag_and_inline_prefix_match_contract() {
        assert_eq!(MODELS_DIR, "--models-dir");
        assert_eq!(strip_models_dir_eq("--models-dir=/tmp/models"), Some("/tmp/models"));
        assert_eq!(strip_models_dir_eq("--models-dir="), Some(""));
        assert_eq!(strip_models_dir_eq("--models-dir"), None);
        assert_eq!(strip_models_dir_eq("--models-dir-extra=/tmp"), None);
    }
}
