//! Step-boundary cooperative GPU yield controller (`--yield-on-file`, `--min-hold-secs`, `exit 75`).
//!
//! Pure `std` (`+0` module edges / `+0` DAG paths): polls `<path>` (existing file or non-empty
//! directory) strictly at completed optimizer step boundaries once `elapsed >= min_hold_secs`
//! (default `300 s`, configurable down to `0` for unit tests), injected into trainer loops via
//! `&mut dyn FnMut(usize) -> bool`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Default minimum wall-clock hold time before honoring a cooperative yield signal (`300 s`).
pub const DEFAULT_MIN_HOLD_SECS: u64 = 300;
/// `EX_TEMPFAIL` exit code signaling a clean step-boundary yield ready for `--resume`.
pub const EXIT_TEMPFAIL: i32 = 75;

/// CLI configuration for step-boundary cooperative yielding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YieldConfig {
    pub yield_on_file: Option<PathBuf>,
    pub min_hold_secs: u64,
    pub min_hold_secs_set: bool,
}

impl Default for YieldConfig {
    fn default() -> Self {
        Self { yield_on_file: None, min_hold_secs: DEFAULT_MIN_HOLD_SECS, min_hold_secs_set: false }
    }
}

impl YieldConfig {
    pub fn is_enabled(&self) -> bool {
        self.yield_on_file.is_some()
    }

    /// Fail-closed pre-load validation: refuse orphan `--min-hold-secs` without `--yield-on-file`.
    pub fn validate_cli(&self, cmd: &str) -> crate::Result<()> {
        if self.min_hold_secs_set && self.yield_on_file.is_none() {
            return Err(crate::Error::InvalidArgument(format!(
                "{cmd}: --min-hold-secs requires --yield-on-file <path>"
            )));
        }
        Ok(())
    }
}

/// Runtime cooperative yield poller bound to a training invocation's start time and step horizon.
pub struct YieldController {
    path: Option<PathBuf>,
    min_hold: Duration,
    started_at: Instant,
    total_steps: usize,
}

impl YieldController {
    pub fn new(cfg: YieldConfig, total_steps: usize) -> Self {
        Self {
            path: cfg.yield_on_file,
            min_hold: Duration::from_secs(cfg.min_hold_secs),
            started_at: Instant::now(),
            total_steps,
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Returns `true` when `path` exists as a regular file (or symlink to one) or a non-empty directory.
    pub fn path_signals_yield(path: &Path) -> bool {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        if meta.is_dir() {
            std::fs::read_dir(path).ok().is_some_and(|mut it| it.next().is_some())
        } else {
            meta.is_file()
        }
    }

    /// Poll at a completed optimizer step boundary (`completed_steps` completed so far).
    /// Never triggers at or past `total_steps`, or before `min_hold` has elapsed.
    pub fn poll_step_boundary(&self, completed_steps: usize) -> bool {
        let Some(path) = self.path.as_deref() else {
            return false;
        };
        if completed_steps >= self.total_steps || self.started_at.elapsed() < self.min_hold {
            return false;
        }
        Self::path_signals_yield(path)
    }

    /// Build a step-boundary callback (`&mut dyn FnMut(usize) -> bool`) for trainer loops.
    pub fn step_callback(&self, end_step: usize) -> impl FnMut(usize) -> bool + '_ {
        move |completed_steps: usize| completed_steps < end_step && self.poll_step_boundary(completed_steps)
    }
}

/// Invoke an injected step-boundary yield callback (`&mut dyn FnMut(usize) -> bool`).
pub fn check_step_boundary(completed_steps: usize, on_step: &mut dyn FnMut(usize) -> bool) -> bool {
    on_step(completed_steps)
}

/// Pinned yield log line: `[yield] step={s}/{total} yielded cleanly on {path}`.
pub fn format_yield_log(completed_steps: usize, total_steps: usize, path: &Path) -> String {
    format!("[yield] step={completed_steps}/{total_steps} yielded cleanly on {}", path.display())
}

#[cfg(test)]
mod unix_tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn device_node_does_not_signal_yield() {
        use std::os::unix::fs::FileTypeExt;

        let path = Path::new("/dev/null");
        let meta = std::fs::metadata(path).unwrap_or_else(|err| panic!("{err}"));
        assert!(meta.file_type().is_char_device());
        assert!(!YieldController::path_signals_yield(path));
    }
}
