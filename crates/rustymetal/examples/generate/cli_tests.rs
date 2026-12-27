use super::{ParseFail, parse_args_inner};

fn args(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| (*s).to_string()).collect()
}

fn expect_usage(xs: &[&str]) -> Option<String> {
    match parse_args_inner(args(xs)) {
        Err(ParseFail::Usage(msg)) => msg,
        other => panic!("expected ParseFail::Usage for {xs:?}, got {:?}", other.map(|o| o.map(|a| (a.dir, a.prompt, a.max_new)))),
    }
}

#[test]
fn generate_model_flag_positional_compat_and_unknown_single_dash_rejection() {
    // 1. `-m` / `--model` (space-separated and `=PATH` forms) parse model + prompt + optional max-tokens.
    for (argv, want_max) in [
        (&["-m", "/tmp/m", "hi"][..], 64usize),
        (&["--model", "/tmp/m", "hi"][..], 64),
        (&["-m=/tmp/m", "hi", "32"][..], 32),
        (&["--model=/tmp/m", "hi", "16"][..], 16),
    ] {
        let Ok(Some(parsed)) = parse_args_inner(args(argv)) else {
            panic!("expected Ok(Some) for {argv:?}");
        };
        assert_eq!(parsed.dir, "/tmp/m", "{argv:?}");
        assert_eq!(parsed.prompt, "hi", "{argv:?}");
        assert_eq!(parsed.max_new, want_max, "{argv:?}");
    }

    // 2. Backward-compatible positional `<model> <prompt> [max-tokens]` and `-mm` / `-mm=PATH`.
    let Ok(Some(pos)) = parse_args_inner(args(&["-mm=/tmp/vis.gguf", "/tmp/m", "hi", "12"])) else {
        panic!("expected positional parse to succeed");
    };
    assert_eq!((pos.dir.as_str(), pos.prompt.as_str(), pos.max_new), ("/tmp/m", "hi", 12));
    assert_eq!(pos.mmproj, vec!["/tmp/vis.gguf".to_string()]);

    // 3. Bare `-` and tokens after `--` stay positional.
    let Ok(Some(bare_dash)) = parse_args_inner(args(&["-m", "/tmp/m", "-"])) else {
        panic!("expected bare `-` prompt to succeed");
    };
    assert_eq!((bare_dash.dir.as_str(), bare_dash.prompt.as_str()), ("/tmp/m", "-"));
    let Ok(Some(after_dd)) = parse_args_inner(args(&["-m", "/tmp/m", "--", "-z", "8"])) else {
        panic!("expected `-- -z 8` to succeed");
    };
    assert_eq!((after_dd.dir.as_str(), after_dd.prompt.as_str(), after_dd.max_new), ("/tmp/m", "-z", 8));

    // 4. Unknown single-dash and double-dash flags fail closed naming the flag (even as last arg).
    for (argv, flag) in [
        (&["-z", "/tmp/m", "hi"][..], "-z"),
        (&["-z"][..], "-z"),
        (&["/tmp/m", "hi", "-z"][..], "-z"),
        (&["-x=1", "/tmp/m", "hi"][..], "-x"),
        (&["--no-such-flag", "/tmp/m", "hi"][..], "--no-such-flag"),
    ] {
        let msg = expect_usage(argv);
        assert_eq!(msg.as_deref(), Some(format!("unknown flag {flag}").as_str()), "{argv:?}");
    }

    // 5. Duplicate model specifications and empty `-m=` / `--model=` fail closed.
    for dup in [
        &["-m", "/tmp/a", "/tmp/b", "hi"][..],
        &["-m", "/tmp/a", "/tmp/b", "hi", "64"][..],
        &["-m", "/tmp/a", "-m", "/tmp/b", "hi"][..],
        &["-m", "/tmp/a", "--model=/tmp/b", "hi"][..],
    ] {
        let msg = expect_usage(dup);
        assert!(
            msg.as_deref().is_some_and(|m| m.contains("duplicate model")),
            "expected duplicate model error for {dup:?}, got {msg:?}"
        );
    }
    assert_eq!(expect_usage(&["-m=", "hi"]).as_deref(), Some("-m needs a value"));
    assert_eq!(expect_usage(&["--model=", "hi"]).as_deref(), Some("--model needs a value"));
}

#[test]
fn generate_speculative_adapter_and_mem_budget_symmetry() {
    // 1. `-md`, `--draft-model`, `--model-draft`, `--draft-k`, `--draft-max`, `--lora`, `--adapter`, `--mem-budget`.
    for (argv, want_draft, want_k, want_ad, want_mib) in [
        (&["-md", "/tmp/d.gguf", "--draft-max", "6", "--lora", "/tmp/l", "--mem-budget", "48G", "/tmp/m", "hi"][..], "/tmp/d.gguf", 6usize, "/tmp/l", 49152u64),
        (&["--model-draft=/tmp/d2.gguf", "--draft-k=3", "--adapter=/tmp/a", "--mem-budget=512M", "/tmp/m", "hi"][..], "/tmp/d2.gguf", 3, "/tmp/a", 512),
        (&["-md=/tmp/d3.gguf", "--draft-max=7", "--lora=/tmp/l2", "--mem-budget-mib", "49152", "/tmp/m", "hi"][..], "/tmp/d3.gguf", 7, "/tmp/l2", 49152),
    ] {
        let Ok(Some(p)) = parse_args_inner(args(argv)) else { panic!("expected Ok(Some) for {argv:?}"); };
        assert_eq!(p.draft_model_path.as_deref(), Some(want_draft), "{argv:?}");
        assert_eq!(p.draft_k, want_k, "{argv:?}");
        assert_eq!(p.adapter.as_deref(), Some(want_ad), "{argv:?}");
        assert_eq!(p.offload.mem_budget_mib, Some(want_mib), "{argv:?}");
    }

    // 2. Explicit `--mtp K > 0` refuses `-md`/`--draft-model`/`--model-draft` and `--lora`; `--fuse-adapter` refuses `--lora`.
    for (argv, needle) in [
        (&["--mtp", "2", "-md", "/tmp/d.gguf", "/tmp/m", "hi"][..], "--mtp cannot be combined with --draft-model (choose one speculative decoder)"),
        (&["--mtp=1", "--model-draft=/tmp/d.gguf", "/tmp/m", "hi"][..], "--mtp cannot be combined with --draft-model (choose one speculative decoder)"),
        (&["--mtp", "2", "--lora", "/tmp/l", "/tmp/m", "hi"][..], "--mtp cannot be combined with --adapter"),
        (&["--fuse-adapter", "/tmp/a", "--lora", "/tmp/b", "/tmp/m", "hi"][..], "--fuse-adapter cannot be combined with --adapter"),
        (&["--mem-budget", "512K", "/tmp/m", "hi"][..], "--mem-budget: expected a byte size >= 1M (e.g. 512M, 48G), got \"512K\""),
    ] {
        let msg = expect_usage(argv);
        assert!(msg.as_deref().is_some_and(|m| m.contains(needle)), "{argv:?}: expected {needle:?}, got {msg:?}");
    }

    // 3. `--no-mtp`, `--mtp 0`, and `--mtp=0` remain valid with `-md` / `--lora`.
    for argv in [
        &["--no-mtp", "-md", "/tmp/d.gguf", "/tmp/m", "hi"][..],
        &["--mtp", "0", "-md", "/tmp/d.gguf", "/tmp/m", "hi"][..],
        &["--mtp=0", "--lora", "/tmp/l", "/tmp/m", "hi"][..],
    ] {
        assert!(matches!(parse_args_inner(args(argv)), Ok(Some(_))), "{argv:?}");
    }
}

#[test]
fn generate_autotune_recalibrate_no_autotune_and_sparse_delta_parsing() {
    use rustymetal::kvcache::DyadicDeltaMode;
    use rustymetal::serve::config::ExplicitServeOverrides;

    let Ok(Some(p)) = parse_args_inner(args(&[
        "--no-autotune", "--autotune", "--recalibrate",
        "--kv-sparse-delta=off", "--kv-sparse-top-k", "4", "--kv-quant=tq4",
        "/tmp/m", "hi",
    ])) else {
        panic!("expected valid autotune + sparse delta parse");
    };
    assert!(p.flags.iter().any(|f| f == "--no-autotune"));
    assert!(p.autotune && p.recalibrate);
    assert!(p.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT));
    assert!(p.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_SPARSE_TOP_K));
    assert!(p.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_SPARSE_DELTA));
    let ds = p.kv.dyadic_sparse.expect("dyadic_sparse");
    assert_eq!(ds.top_k, 4);
    assert_eq!(ds.delta_mode(), DyadicDeltaMode::Off);

    // `--kv-sparse-delta` requires `--kv-sparse-top-k` and rejects invalid values.
    assert_eq!(
        expect_usage(&["--kv-sparse-delta", "off", "/tmp/m", "hi"]).as_deref(),
        Some("--kv-sparse-delta requires --kv-sparse-top-k"),
    );
    assert_eq!(
        expect_usage(&["--kv-sparse-top-k", "4", "--kv-sparse-delta", "bad", "/tmp/m", "hi"]).as_deref(),
        Some("--kv-sparse-delta: expected off, diag, or phase-smooth"),
    );
}
