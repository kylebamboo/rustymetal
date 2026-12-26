//! Step-boundary cooperative GPU yield CLI wrapper (`--yield-on-file`, `--min-hold-secs`, `exit 75`).

pub use rustymetal::lora::yield_ctl::{
    EXIT_TEMPFAIL, YieldConfig, YieldController, check_step_boundary, format_yield_log,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yield_controller_file_dir_hold_and_horizon_guards() {
        let base = std::env::temp_dir().join(format!("rmx_yield_ctl_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let file = base.join("gate.want");
        let dir = base.join("gate_dir");
        std::fs::create_dir_all(&dir).unwrap();

        assert!(!YieldController::path_signals_yield(&file));
        assert!(!YieldController::path_signals_yield(&dir));

        std::fs::write(&file, b"want").unwrap();
        assert!(YieldController::path_signals_yield(&file));

        std::fs::write(dir.join("req"), b"1").unwrap();
        assert!(YieldController::path_signals_yield(&dir));

        let ctl = YieldController::new(YieldConfig { yield_on_file: Some(file.clone()), min_hold_secs: 0, min_hold_secs_set: true }, 12);
        let mut cb = ctl.step_callback(12);
        assert!(check_step_boundary(4, &mut cb));
        assert!(!check_step_boundary(12, &mut cb));

        let held = YieldController::new(YieldConfig { yield_on_file: Some(file.clone()), min_hold_secs: 3600, min_hold_secs_set: true }, 12);
        let mut held_cb = held.step_callback(12);
        assert!(!check_step_boundary(4, &mut held_cb));

        let orphan = YieldConfig { yield_on_file: None, min_hold_secs: 0, min_hold_secs_set: true };
        assert!(orphan.validate_cli("lora-train").is_err());
        assert!(YieldConfig::default().validate_cli("lora-train").is_ok());

        assert_eq!(
            format_yield_log(4, 12, &file),
            format!("[yield] step=4/12 yielded cleanly on {}", file.display())
        );
        let _ = std::fs::remove_dir_all(&base);
    }
}
