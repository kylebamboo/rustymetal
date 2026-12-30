use super::*;

#[test]
fn gguf_file_type_lookup_maps_presets_before_tensor_fallback() {
    assert_eq!(doctor::gguf_file_type_name(15), Some("Q4_K_M"));
    assert_eq!(doctor::gguf_file_type_name(17), Some("Q5_K_M"));
    assert_eq!(doctor::gguf_file_type_name(18), Some("Q6_K"));
    assert_eq!(doctor::gguf_file_type_name(0), Some("F32"));
    assert_eq!(doctor::gguf_file_type_name(36), Some("TQ1_0"));
    assert_eq!(doctor::gguf_file_type_name(37), Some("TQ2_0"));
    assert_eq!(doctor::gguf_file_type_name(38), Some("MXFP4_MOE"));
    assert_eq!(doctor::gguf_file_type_name(39), Some("NVFP4"));
    assert_eq!(doctor::gguf_file_type_name(40), Some("Q1_0"));
    assert_eq!(doctor::gguf_file_type_name(41), Some("Q2_0"));
    assert_eq!(doctor::gguf_file_type_name(999), None);
}

#[test]
fn resolve_gguf_quant_maps_q1_0_and_never_falls_back_unknown_file_type_to_f32() {
    use rustymetal::gguf::{GgmlType, Gguf, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};

    let dir = std::env::temp_dir().join(format!("rmx-bench-quant-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    for (ft, want) in [(40u32, "Q1_0"), (41u32, "Q2_0"), (999u32, "unknown(999)")] {
        let p = dir.join(format!("ft-{ft}.gguf"));
        let md = [
            ("general.architecture".to_string(), Value::String("llama".into())),
            ("general.file_type".into(), Value::U32(ft)),
        ];
        // First tensor is a 1D F32 norm (matching real low-bit GGUFs like qwen3.5-0.8b-q1_0.gguf).
        let spec = TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![4] };
        let mut w = GgufWriter::new(fs::File::create(&p).unwrap(), &md, vec![spec]).unwrap();
        w.write_tensor(&[0u8; 16]).unwrap();
        w.finish().unwrap();
        let g = Gguf::open_header_only(&p, Device::Cpu).unwrap();
        assert_eq!(doctor::resolve_gguf_quant(&g), want);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bench_parse_args_defaults_attn_auto_and_parses_overrides() {
    let d = parse_args(vec!["model.gguf".into()]);
    assert_eq!(d.attn, None);
    assert!(!d.exact && !d.cpu && !d.no_tune_profile && !d.autotune && !d.recalibrate);
    assert_eq!(parse_args(vec!["--attn=auto".into(), "m".into()]).attn, None);
    assert_eq!(parse_args(vec!["--attn".into(), "flash".into(), "m".into()]).attn, Some(AttnImpl::Flash));
    assert_eq!(parse_args(vec!["--attn=exact".into(), "m".into()]).attn, Some(AttnImpl::Exact));
    let ex = parse_args(vec!["--exact".into(), "m".into()]);
    assert!(ex.exact && ex.attn.is_none());
    let no_auto = parse_args(vec!["--no-autotune".into(), "m".into()]);
    assert!(no_auto.no_tune_profile);
    let recal = parse_args(vec!["--autotune".into(), "--recalibrate".into(), "m".into()]);
    assert!(recal.autotune && recal.recalibrate);
    let sparse = parse_args(vec![
        "--kv-sparse-delta=off".into(),
        "--kv-sparse-top-k".into(),
        "4".into(),
        "--kv-quant=tq4".into(),
        "m".into(),
    ]);
    assert!(sparse.kv_quant_explicit && sparse.kv_sparse_top_k_explicit && sparse.kv_sparse_delta_explicit);
    let ds = sparse.kv.dyadic_sparse.unwrap();
    assert_eq!(ds.top_k, 4);
    assert_eq!(ds.delta_mode(), rustymetal::kvcache::DyadicDeltaMode::Off);
}

#[test]
fn bench_tune_profile_applies_in_fast_and_skips_on_escape_hatches() {
    use crate::cli::tune::profile_io::{ServeKnobs, TuneProfileEntry, write_tune_profile_atomic};
    use rustymetal::gguf::GgmlType;
    use rustymetal::preflight::autotune::{ModelByteInventory, current_tune_profile_key};

    let dir = std::env::temp_dir().join(format!("rmx-bench-tune-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    // Minimal header-only GGUF so `ModelByteInventory::from_path` succeeds without weights.
    let model_path = dir.join("tiny.gguf");
    let md = [
        ("general.architecture".to_string(), rustymetal::gguf::Value::String("llama".into())),
        ("llama.block_count".into(), rustymetal::gguf::Value::U32(1)),
        ("llama.embedding_length".into(), rustymetal::gguf::Value::U32(64)),
        ("llama.attention.head_count".into(), rustymetal::gguf::Value::U32(2)),
        ("llama.attention.head_count_kv".into(), rustymetal::gguf::Value::U32(1)),
    ];
    let spec = rustymetal::gguf_write::TensorSpec {
        name: "token_embd.weight".into(),
        ty: GgmlType::F32,
        dims: vec![1],
    };
    let mut w = rustymetal::gguf_write::GgufWriter::new(fs::File::create(&model_path).unwrap(), &md, vec![spec]).unwrap();
    w.write_tensor(&1.0f32.to_le_bytes()).unwrap();
    w.finish().unwrap();

    let inv = ModelByteInventory::from_path(&model_path).unwrap();
    let custom = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
    let prof_path = dir.join("tune_profile.json");
    write_tune_profile_atomic(&prof_path, &TuneProfileEntry {
        key: current_tune_profile_key(&inv, ServeProfile::Auto),
        t1_thresholds: custom,
        serve_knobs: ServeKnobs::default(),
        updated_unix_secs: 1,
    }).unwrap();

    {
        let (_guard, got, warn) = apply_bench_tune_profile(Some(&prof_path), &model_path, ExecMode::Fast, false, false).unwrap();
        assert_eq!(got, custom);
        assert_eq!(rustymetal::active_t1_thresholds(), custom);
        assert!(warn.is_none());
    }
    // Dropping the guard must restore DEFAULT without mutating process-global state.
    assert_eq!(rustymetal::active_t1_thresholds(), T1Thresholds::DEFAULT);
    // Escape hatches (`--no-tune-profile`, `--exact`/`--t2`, `--cpu`) force DEFAULT.
    for (mode, cpu, no_prof) in [
        (ExecMode::Fast, false, true),
        (ExecMode::Exact, false, false),
        (ExecMode::Fast, true, false),
    ] {
        let (_guard, got, warn) = apply_bench_tune_profile(Some(&prof_path), &model_path, mode, cpu, no_prof).unwrap();
        assert_eq!(got, T1Thresholds::DEFAULT);
        assert_eq!(rustymetal::active_t1_thresholds(), T1Thresholds::DEFAULT);
        assert!(warn.is_none());
    }
    rustymetal::reset_active_t1_thresholds();
    let _ = fs::remove_dir_all(&dir);
}
