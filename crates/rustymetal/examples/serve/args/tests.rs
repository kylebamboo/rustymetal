#[test]
fn parse_args_loop_guard_defaults_bounds_and_requires() {
    use rustymetal::serve::loop_guard::{EffortLevel, LoopGuardFlags};

    assert!(LoopGuardFlags::default().resolve(false).unwrap().is_none());
    let default = LoopGuardFlags { enabled: true, ..Default::default() }
        .resolve(false).unwrap().unwrap();
    assert_eq!(default.close_ratio, 0.85);
    assert!(!default.effort_elasticity);
    assert_eq!(default.default_effort, None);
    for (text, ratio) in [("0.50", 0.50), ("0.95", 0.95)] {
        let config = LoopGuardFlags {
            enabled: true,
            close_ratio: Some(text.into()),
            elasticity: true,
            effort_default: Some("MeDiuM".into()),
        }.resolve(false).unwrap().unwrap();
        assert_eq!(config.close_ratio, ratio);
        assert!(config.effort_elasticity);
        assert_eq!(config.default_effort, Some(EffortLevel::Medium));
    }
    for (flags, diagnostic) in [
        (LoopGuardFlags { close_ratio: Some("0.85".into()), ..Default::default() },
            "--loop-guard-close-ratio requires --loop-guard"),
        (LoopGuardFlags { elasticity: true, ..Default::default() },
            "--effort-elasticity requires --loop-guard"),
        (LoopGuardFlags { enabled: true, effort_default: Some("low".into()), ..Default::default() },
            "--effort-default requires --effort-elasticity"),
    ] {
        assert_eq!(flags.resolve(false).unwrap_err(), diagnostic);
    }
    for bad in ["NaN", "inf", "-inf", "0.499", "0.951", "text"] {
        let flags = LoopGuardFlags { enabled: true, close_ratio: Some(bad.into()), ..Default::default() };
        assert_eq!(flags.resolve(false).unwrap_err(), "--loop-guard-close-ratio must be finite and in [0.50, 0.95]");
    }
}
