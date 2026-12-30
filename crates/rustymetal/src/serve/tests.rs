use super::ServeConfig;
use crate::{Device, Error, ExecMode, Result, T1Thresholds, T1ThresholdsGuard, active_t1_thresholds};

#[test]
fn single_model_t1_configuration_rejects_oob_and_scopes_bypasses() -> Result<()> {
    let mut cfg = ServeConfig {
        t1_thresholds: T1Thresholds { t1_gemm_min_m: 4, ..T1Thresholds::DEFAULT },
        ..Default::default()
    };
    assert!(matches!(
        cfg.validate(),
        Err(Error::InvalidArgument(msg)) if msg == "eval: T1 threshold t1_gemm_min_m=4 outside tested bounds [5..=16]"
    ));
    cfg.t1_thresholds.t1_gemm_min_m = 12;
    cfg.validate()?;
    let outer = T1Thresholds { t1_gemm_min_m: 16, ..T1Thresholds::DEFAULT };
    let _outer = T1ThresholdsGuard::new(outer)?;
    for (no_tune_profile, exec_mode, device, want) in [
        (false, ExecMode::Fast, Device::Gpu, cfg.t1_thresholds),
        (true, ExecMode::Fast, Device::Gpu, T1Thresholds::DEFAULT),
        (false, ExecMode::Exact, Device::Gpu, T1Thresholds::DEFAULT),
        (false, ExecMode::Fast, Device::Cpu, T1Thresholds::DEFAULT),
    ] {
        cfg.no_tune_profile = no_tune_profile;
        {
            let _guard = cfg.t1_guard(exec_mode, device)?;
            assert_eq!(active_t1_thresholds(), want);
        }
        assert_eq!(active_t1_thresholds(), outer);
    }
    Ok(())
}
