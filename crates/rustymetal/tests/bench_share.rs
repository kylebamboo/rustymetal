#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Cross-language canonical golden vectors, ScoreCard parity, `eval-v1` contract tests,
//! `status` loopback mock & `EPERM` tests, and CLI invariants for `consumer-dx-s2`.

#[path = "../src/bin/cli"]
#[allow(dead_code)]
mod cli {
    pub mod bench_share;
    pub mod config;
    pub mod curl;
    pub mod eval_gates;
    pub mod http_client;
    pub mod scorecard;
    pub mod status;
}

use cli::bench_share::{
    self, CanonVal, DEFAULT_SHARE_URL, EngineInfo, HardwareInfo, LbSubmission, MetricsInfo,
    ModelInfo, NON_TTY_SHARE_REFUSAL, PROVENANCE_COMMUNITY_CLI, SCHEMA_VERSION, ShareError,
};
use cli::eval_gates::{self, EVAL_SUITE_VERSION, EvalGateResult};
use cli::http_client::{self, HttpResponse};
use cli::scorecard::{self, FeelTier, QUICK_MODE_STAMINA_TUI, SCORECARD_VERSION, ScoreCardInput, WeightClass};
use cli::status::{self, METRICS_DISABLED_TUI};
use kernels::metal::host::HostError;
use rustymetal::ExecMode;
use rustymetal::json::{self, Json};
use rustymetal::serve::tools::{ParsedToolCall, ToolFamily};
use rustymetal::sha256::sha256_hex;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

// Verbatim cross-language golden vectors mirrored from `site/leaderboard/test_lb_server.py`.
const GOLDEN_EVAL_SHA256: &str =
    "21de8577af950ba77ceabb3cd36cc53da312b9452c1058e51177c95def8d09f6";
const GOLDEN_PAYLOAD_SHA256: &str =
    "ed369968dd603a2a1cf30ffdb1388f8c4e3cfaca616f24019944b185c58bbc9d";

const GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256: &str =
    "76703027f41373c27a00102020dbb57f6d926061f250fc70caf759cd2a44988f";
const GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256: &str =
    "50eb3d7b71bef0626f0dc8f975cf893baf98b1720c44668081a32b22cd6a8bc8";

fn golden_canonical_json() -> String {
    let g1 = "1".repeat(64);
    let g2 = "2".repeat(64);
    let g3 = "3".repeat(64);
    let g4 = "4".repeat(64);
    format!(
        "{{\"client_ts\":1766400000,\
         \"engine\":{{\"exec_mode\":\"fast\",\"git_sha\":\"d211413c4899a5d1a5f5622cfc66fba0b93eca5a\",\"kv_quant\":\"f16\",\"rustymetal_version\":\"0.4.0\",\"spec_mode\":\"none\"}},\
         \"eval\":{{\"eval_sha256\":\"{GOLDEN_EVAL_SHA256}\",\"gates\":[\
         {{\"elapsed_ms\":780.125,\"gate_id\":\"code\",\"output_sha256\":\"{g1}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":64}},\
         {{\"elapsed_ms\":390.000,\"gate_id\":\"math\",\"output_sha256\":\"{g2}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":31}},\
         {{\"elapsed_ms\":1205.500,\"gate_id\":\"niah\",\"output_sha256\":\"{g3}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":16}},\
         {{\"elapsed_ms\":512.375,\"gate_id\":\"tool_call\",\"output_sha256\":\"{g4}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":42}}],\
         \"passed\":4,\"suite_version\":\"eval-v1\",\"total\":4}},\
         \"hardware\":{{\"chip\":\"Apple M3 Ultra\",\"gpu_cores\":60,\"macos_version\":\"15.4\",\"model_id\":\"Mac15,14\",\"ram_gb\":96}},\
         \"metrics\":{{\"ctx_len\":8192,\"decode_long_tps\":68.250,\"decode_tps\":75.412,\"hot_ttft_ms\":14.500,\"llama_cpp_ratio\":0.975,\"peak_rss_mb\":5038.080,\"prefill_tps\":907.680,\"swap_mb\":0.000}},\
         \"model\":{{\"active_bytes\":5030000000,\"file_bytes\":5030000000,\"format\":\"gguf\",\"model_family\":\"qwen3\",\"model_name\":\"Qwen3-8B-Q4_K_M\",\"quant\":\"Q4_K_M\"}},\
         \"provenance_tier\":\"community_cli\",\"schema_version\":\"rustymetal-lb-v1\"}}"
    )
}

fn golden_null_and_failed_gate_canonical_json() -> String {
    let g1 = "1".repeat(64);
    let g2 = "2".repeat(64);
    let g3 = "3".repeat(64);
    let g4 = "4".repeat(64);
    format!(
        "{{\"client_ts\":1766400000,\
         \"engine\":{{\"exec_mode\":\"fast\",\"git_sha\":\"d211413c4899a5d1a5f5622cfc66fba0b93eca5a\",\"kv_quant\":\"f16\",\"rustymetal_version\":\"0.4.0\",\"spec_mode\":\"none\"}},\
         \"eval\":{{\"eval_sha256\":\"{GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256}\",\"gates\":[\
         {{\"elapsed_ms\":780.125,\"gate_id\":\"code\",\"output_sha256\":\"{g1}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":64}},\
         {{\"elapsed_ms\":390.000,\"gate_id\":\"math\",\"output_sha256\":\"{g2}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":31}},\
         {{\"elapsed_ms\":1205.500,\"gate_id\":\"niah\",\"output_sha256\":\"{g3}\",\"passed\":1,\"suite_version\":\"eval-v1\",\"tokens_generated\":16}},\
         {{\"elapsed_ms\":512.375,\"gate_id\":\"tool_call\",\"output_sha256\":\"{g4}\",\"passed\":0,\"suite_version\":\"eval-v1\",\"tokens_generated\":42}}],\
         \"passed\":3,\"suite_version\":\"eval-v1\",\"total\":4}},\
         \"hardware\":{{\"chip\":\"Apple M3 Ultra\",\"gpu_cores\":60,\"macos_version\":\"15.4\",\"model_id\":\"Mac15,14\",\"ram_gb\":96}},\
         \"metrics\":{{\"ctx_len\":8192,\"decode_long_tps\":null,\"decode_tps\":75.412,\"hot_ttft_ms\":null,\"llama_cpp_ratio\":null,\"peak_rss_mb\":5038.080,\"prefill_tps\":907.680,\"swap_mb\":0.000}},\
         \"model\":{{\"active_bytes\":5030000000,\"file_bytes\":5030000000,\"format\":\"gguf\",\"model_family\":\"qwen3\",\"model_name\":\"Qwen3-8B-Q4_K_M\",\"quant\":\"Q4_K_M\"}},\
         \"provenance_tier\":\"community_cli\",\"schema_version\":\"rustymetal-lb-v1\"}}"
    )
}

fn make_valid_submission() -> LbSubmission {
    LbSubmission {
        schema_version: SCHEMA_VERSION.into(),
        client_ts: 1_766_400_000,
        provenance_tier: PROVENANCE_COMMUNITY_CLI.into(),
        hardware: HardwareInfo {
            chip: "Apple M3 Ultra".into(),
            model_id: "Mac15,14".into(),
            ram_gb: 96,
            macos_version: "15.4".into(),
            gpu_cores: 60,
        },
        engine: EngineInfo {
            rustymetal_version: "0.4.0".into(),
            git_sha: "d211413c4899a5d1a5f5622cfc66fba0b93eca5a".into(),
            exec_mode: "fast".into(),
            kv_quant: "f16".into(),
            spec_mode: "none".into(),
        },
        model: ModelInfo {
            model_name: "Qwen3-8B-Q4_K_M".into(),
            model_family: "qwen3".into(),
            quant: "Q4_K_M".into(),
            format: "gguf".into(),
            file_bytes: 5_030_000_000,
            active_bytes: 5_030_000_000,
        },
        metrics: MetricsInfo {
            decode_tps: 75.412,
            decode_long_tps: Some(68.25),
            prefill_tps: 907.68,
            ctx_len: 8192,
            hot_ttft_ms: Some(14.5),
            peak_rss_mb: 5038.08,
            swap_mb: -0.0,
            llama_cpp_ratio: Some(0.975),
        },
        eval_suite_version: EVAL_SUITE_VERSION.into(),
        eval_gates: vec![
            EvalGateResult {
                gate_id: "code".into(),
                suite_version: EVAL_SUITE_VERSION.into(),
                passed: 1,
                tokens_generated: 64,
                elapsed_ms: 780.125,
                output_sha256: "1".repeat(64),
            },
            EvalGateResult {
                gate_id: "math".into(),
                suite_version: EVAL_SUITE_VERSION.into(),
                passed: 1,
                tokens_generated: 31,
                elapsed_ms: 390.0,
                output_sha256: "2".repeat(64),
            },
            EvalGateResult {
                gate_id: "niah".into(),
                suite_version: EVAL_SUITE_VERSION.into(),
                passed: 1,
                tokens_generated: 16,
                elapsed_ms: 1205.5,
                output_sha256: "3".repeat(64),
            },
            EvalGateResult {
                gate_id: "tool_call".into(),
                suite_version: EVAL_SUITE_VERSION.into(),
                passed: 1,
                tokens_generated: 42,
                elapsed_ms: 512.375,
                output_sha256: "4".repeat(64),
            },
        ],
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

// ---------------------------------------------------------------------------------------
// 1. Cross-language canonical golden vectors (`site/leaderboard/test_lb_server.py` parity)

#[test]
fn golden_canonical_negative_zero_and_tie_to_even_3dp() {
    assert_eq!(bench_share::fmt_f64_3dp(-0.0).unwrap(), "0.000");
    assert_eq!(bench_share::fmt_f64_3dp(-0.0004).unwrap(), "0.000");
    assert_eq!(bench_share::fmt_f64_3dp(-1e-12).unwrap(), "0.000");
    assert_eq!(bench_share::fmt_f64_3dp(-0.0006).unwrap(), "-0.001");

    // Exact IEEE-754 dyadic half-to-even ties matching Python `f"{v:.3f}"`
    assert_eq!(bench_share::fmt_f64_3dp(16.0).unwrap(), "16.000");
    assert_eq!(bench_share::fmt_f64_3dp(0.125).unwrap(), "0.125");
    assert_eq!(bench_share::fmt_f64_3dp(0.0625).unwrap(), "0.062");
    assert_eq!(bench_share::fmt_f64_3dp(0.1875).unwrap(), "0.188");
    assert_eq!(bench_share::fmt_f64_3dp(0.3125).unwrap(), "0.312");
    assert_eq!(bench_share::fmt_f64_3dp(0.4375).unwrap(), "0.438");
    assert_eq!(bench_share::fmt_f64_3dp(1.0005).unwrap(), "1.000");
    assert_eq!(bench_share::fmt_f64_3dp(0.0025).unwrap(), "0.003");

    let doc = CanonVal::Object(vec![
        ("z_quote".into(), CanonVal::Str("say \"hi\" \\ ok".into())),
        ("a_utf8".into(), CanonVal::Str("Apple M4 Max · テスト 🚀".into())),
        ("m_int".into(), CanonVal::Int(96)),
        (
            "b_flt".into(),
            CanonVal::Float3dp {
                val: 3.5,
                require_non_neg: false,
            },
        ),
    ]);
    assert_eq!(
        bench_share::serialize_canonical(&doc).unwrap(),
        r#"{"a_utf8":"Apple M4 Max · テスト 🚀","b_flt":3.500,"m_int":96,"z_quote":"say \"hi\" \\ ok"}"#
    );
}

#[test]
fn golden_full_and_null_failed_gate_vectors_match_python_verbatim() {
    let sub = make_valid_submission();
    bench_share::check_submission_pii(&sub).unwrap();
    let signed = bench_share::build_signed_submission(&sub).unwrap();

    assert_eq!(signed.eval_sha256, GOLDEN_EVAL_SHA256);
    assert_eq!(signed.canonical_preimage_json, golden_canonical_json());
    assert_eq!(
        sha256_hex(signed.canonical_preimage_json.as_bytes()),
        GOLDEN_PAYLOAD_SHA256
    );
    assert_eq!(signed.payload_sha256, GOLDEN_PAYLOAD_SHA256);
    assert!(!signed.wire_json.contains("scorecard"));
    assert!(!signed.wire_json.contains("offload_mode"));

    // Permuting gate order and changing elapsed_ms must keep `eval_sha256` identical.
    let mut shuffled_gates = sub.eval_gates.clone();
    shuffled_gates.reverse();
    for g in &mut shuffled_gates {
        g.elapsed_ms = 99_999.999;
    }
    assert_eq!(
        eval_gates::compute_eval_sha256(&shuffled_gates).unwrap(),
        GOLDEN_EVAL_SHA256
    );

    // Null optional metrics + failed tool_call gate + reversed input gates
    let mut sub2 = make_valid_submission();
    sub2.metrics.decode_long_tps = None;
    sub2.metrics.hot_ttft_ms = None;
    sub2.metrics.llama_cpp_ratio = None;
    sub2.eval_gates[3].passed = 0;
    sub2.eval_gates.reverse();
    let signed2 = bench_share::build_signed_submission(&sub2).unwrap();

    assert_eq!(signed2.eval_sha256, GOLDEN_NULL_AND_FAILED_GATE_EVAL_SHA256);
    assert_eq!(
        signed2.canonical_preimage_json,
        golden_null_and_failed_gate_canonical_json()
    );
    assert_eq!(
        signed2.payload_sha256,
        GOLDEN_NULL_AND_FAILED_GATE_PAYLOAD_SHA256
    );
}

// ---------------------------------------------------------------------------------------
// 2. Control-char, NaN/Inf/negative, PII, allowlist, and non-TTY refusals

#[test]
fn canonical_refuses_control_chars_and_non_finite_or_negative_metrics() {
    for ctrl in ['\0', '\n', '\r', '\t', '\x1f'] {
        let mut sub = make_valid_submission();
        sub.model.model_name = format!("Qwen3{ctrl}8B");
        let err = bench_share::build_signed_submission(&sub).unwrap_err();
        assert_eq!(err, "bench: field model.model_name contains a control character");
    }

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.001] {
        let mut sub = make_valid_submission();
        sub.metrics.decode_tps = bad;
        let err = bench_share::build_signed_submission(&sub).unwrap_err();
        assert_eq!(err, "bench: metric metrics.decode_tps must be finite and >= 0");
    }
}

#[test]
fn pii_self_check_blocks_paths_domains_and_ips() {
    let vectors = [
        ("/Users/alice/models/qwen.gguf", "path_or_user_char"),
        (r"C:\models\qwen.gguf", "path_or_user_char"),
        ("~/models/qwen.gguf", "path_or_user_char"),
        ("alice@example.com", "path_or_user_char"),
        ("models%2fqwen.gguf", "percent_encoded"),
        ("models%5cqwen.gguf", "percent_encoded"),
        ("%7ealice", "percent_encoded"),
        ("file:model.gguf", "drive_or_scheme"),
        ("D:model.gguf", "drive_or_scheme"),
        ("stu-studio.local", "local_domain"),
        ("mac.lan", "local_domain"),
        ("node.internal", "local_domain"),
        ("nas.home.arpa", "local_domain"),
        ("Users", "home_or_users_token"),
        ("my_users_dir", "home_or_users_token"),
        ("home", "home_or_users_token"),
        ("::1", "ip_address"),
        ("fe80::1%en0", "ip_address"),
        ("::ffff:127.0.0.1", "ip_address"),
        ("127.0.0.1", "ip_address"),
        ("[::1]:8080", "ip_address"),
    ];
    for (bad, expected_rule) in vectors {
        let mut sub = make_valid_submission();
        sub.model.model_name = bad.into();
        let err = bench_share::check_submission_pii(&sub).unwrap_err();
        assert_eq!(
            err,
            format!("bench: refused to share: PII rule \"{expected_rule}\" matched field \"model.model_name\""),
            "vector={bad:?}"
        );
    }

    // Verify every scanned string field across the submission (all 15 top-level fields + eval.gates[0].*)
    type FieldSetter = fn(&mut LbSubmission, &str);
    let field_setters: [(&str, FieldSetter); 18] = [
        ("schema_version", |s, v| s.schema_version = v.into()), ("provenance_tier", |s, v| s.provenance_tier = v.into()),
        ("hardware.chip", |s, v| s.hardware.chip = v.into()), ("hardware.model_id", |s, v| s.hardware.model_id = v.into()),
        ("hardware.macos_version", |s, v| s.hardware.macos_version = v.into()),
        ("engine.rustymetal_version", |s, v| s.engine.rustymetal_version = v.into()),
        ("engine.git_sha", |s, v| s.engine.git_sha = v.into()), ("engine.exec_mode", |s, v| s.engine.exec_mode = v.into()),
        ("engine.kv_quant", |s, v| s.engine.kv_quant = v.into()), ("engine.spec_mode", |s, v| s.engine.spec_mode = v.into()),
        ("model.model_name", |s, v| s.model.model_name = v.into()), ("model.model_family", |s, v| s.model.model_family = v.into()),
        ("model.quant", |s, v| s.model.quant = v.into()), ("model.format", |s, v| s.model.format = v.into()),
        ("eval.suite_version", |s, v| s.eval_suite_version = v.into()),
        ("eval.gates[0].gate_id", |s, v| s.eval_gates[0].gate_id = v.into()),
        ("eval.gates[0].suite_version", |s, v| s.eval_gates[0].suite_version = v.into()),
        ("eval.gates[0].output_sha256", |s, v| s.eval_gates[0].output_sha256 = v.into()),
    ];
    for (field, set_field) in field_setters {
        let mut sub = make_valid_submission();
        set_field(&mut sub, "/Users/alice/leak");
        let err = bench_share::check_submission_pii(&sub).unwrap_err();
        assert_eq!(err, format!("bench: refused to share: PII rule \"path_or_user_char\" matched field \"{field}\""), "field={field}");
    }
}

#[test]
fn non_tty_without_yes_refuses_and_share_allowlist_enforced() {
    assert_eq!(bench_share::check_share_confirmation(false, false), Err(ShareError::Usage(NON_TTY_SHARE_REFUSAL.into())));
    assert_eq!(bench_share::check_share_confirmation(false, true), Ok(true));
    assert_eq!(bench_share::check_share_confirmation(true, false), Ok(false));

    let args = bench_share::build_share_curl_args(DEFAULT_SHARE_URL).unwrap();
    assert_eq!(args[0], "-q");
    assert!(args.contains(&"POST".to_string()) && args.contains(&DEFAULT_SHARE_URL.to_string()));
    assert!(args.windows(2).any(|w| w == ["--max-filesize", "65536"]));
    assert!(args.windows(2).any(|w| w[0] == "--user-agent" && w[1].starts_with("rustymetal/")));

    for bad_url in [
        "https://evil.example/api/v1/leaderboard", "http://rustymetal.org/api/v1/leaderboard",
        "https://rustymetal.org@evil.example/api/v1/leaderboard", "https://rustymetal.org.evil.example/api/v1/leaderboard",
    ] {
        let bad = bench_share::build_share_curl_args(bad_url);
        assert!(matches!(bad, Err(ShareError::Usage(_))), "expected ShareError::Usage refusal for {bad_url:?}, got {bad:?}");
    }

    // Firewall / proxy / TLS / HTTP error guidance messages
    let dns = bench_share::classify_curl_share_error(Some(6), "curl: (6) Could not resolve host");
    assert!(dns.contains("firewall") && dns.contains("--dry-run"), "{dns}");
    let blocked = bench_share::classify_curl_share_error(Some(7), "curl: (7) Failed to connect");
    assert!(blocked.contains("Little Snitch") && blocked.contains("unaffected"), "{blocked}");
    let timeout = bench_share::classify_curl_share_error(Some(28), "curl: (28) Operation timed out");
    assert!(timeout.contains("timed out") && timeout.contains("firewall"), "{timeout}");
    let tls = bench_share::classify_curl_share_error(Some(60), "curl: (60) SSL certificate problem");
    assert!(tls.contains("TLS verification") && tls.contains("will not bypass"), "{tls}");
    assert!(bench_share::format_share_http_error(403, "Forbidden").contains("403"));
    assert!(bench_share::format_share_http_error(429, "rate_limited").contains("rate limit"));
    assert!(bench_share::format_share_http_error(503, "unavailable").contains("temporarily unavailable"));

    // Leading-dash model_name refused client-side (parity with server)
    let mut dash_sub = make_valid_submission();
    dash_sub.model.model_name = "-bad-model".into();
    assert!(bench_share::check_submission_pii(&dash_sub).is_err());
}

// ---------------------------------------------------------------------------------------
// 3. Consumer ScoreCard (Everyday / Pro / Ultra, full vs quick, FeelTier, bad telemetry)

#[test]
fn scorecard_weight_classes_full_vs_quick_and_js_parity() {
    // Decimal GB boundaries (`<= 6.2` Everyday, `<= 25.0` Pro, `> 25.0` Ultra)
    assert_eq!(WeightClass::from_file_bytes(6_200_000_000), WeightClass::Everyday);
    assert_eq!(WeightClass::from_file_bytes(6_200_000_001), WeightClass::Pro);
    assert_eq!(WeightClass::from_file_bytes(25_000_000_000), WeightClass::Pro);
    assert_eq!(WeightClass::from_file_bytes(25_000_000_001), WeightClass::Ultra);

    // Exact 1,000-point reference anchors in both Quick and Full modes across all 3 classes
    for (bytes, expected_class, pp, tg) in [
        (5_030_000_000u64, WeightClass::Everyday, 450.0, 45.0),
        (14_620_000_000u64, WeightClass::Pro, 250.0, 22.0),
        (52_210_000_000u64, WeightClass::Ultra, 140.0, 12.0),
    ] {
        let quick = scorecard::compute_scorecard(&ScoreCardInput {
            file_bytes: bytes,
            prefill_tps: pp,
            decode_tps: tg,
            decode_long_tps: None,
            ctx_len: 8192,
            swap_mb: 0.0,
            kv_quant: "none",
            spec_mode: "none",
            ssd_overflow: false,
        })
        .unwrap();
        assert_eq!(quick.weight_class, expected_class);
        assert_eq!(quick.score, 1000);
        assert!(quick.quick_mode);
        assert_eq!(quick.stamina_32k_pct, None);

        let full = scorecard::compute_scorecard(&ScoreCardInput {
            file_bytes: bytes,
            prefill_tps: pp,
            decode_tps: tg,
            decode_long_tps: Some(tg * 0.85),
            ctx_len: 32768,
            swap_mb: 0.5,
            kv_quant: "tq4",
            spec_mode: "mtp",
            ssd_overflow: true,
        })
        .unwrap();
        assert_eq!(full.weight_class, expected_class);
        assert_eq!(full.score, 1000);
        assert!(!full.quick_mode);
        assert!((full.stamina_32k_pct.unwrap() - 85.0).abs() < 1e-9);
        assert!(full.pills.contains(&"Turbo".to_string()));
        assert!(full.pills.contains(&"4× Memory Saver".to_string()));
        assert!(full.pills.contains(&"SSD Overflow".to_string()));
        assert!(full.pills.contains(&"0 MB SWAP".to_string()));
    }

    // Non-anchor golden JS parity check: Everyday Qwen3-8B (5.03 GB, pp=907.68, tg=75.412)
    // Quick: 1000 * exp(0.375 * ln(907.68/450) + 0.625 * ln(75.412/45)) = 1796.439 -> 1796
    let q_card = scorecard::compute_scorecard(&ScoreCardInput {
        file_bytes: 5_030_000_000,
        prefill_tps: 907.68,
        decode_tps: 75.412,
        decode_long_tps: Some(68.25),
        ctx_len: 8192, // < 32768 -> MUST stay quick mode even if decode_long_tps is Some
        swap_mb: 0.0,
        kv_quant: "none",
        spec_mode: "none",
        ssd_overflow: false,
    })
    .unwrap();
    assert!(q_card.quick_mode);
    assert_eq!(q_card.stamina_32k_pct, None);
    assert_eq!(q_card.score, 1796);

    let tui = scorecard::render_terminal(&q_card, "Qwen3-8B-Q4_K_M", false, true);
    assert!(tui.contains(QUICK_MODE_STAMINA_TUI), "{tui}");
    assert!(!tui.contains("\x1b["), "NO_COLOR output leaked ANSI: {tui}");

    let j = scorecard::to_json(&q_card);
    assert_eq!(j.get("scorecard_version").and_then(Json::as_str), Some(SCORECARD_VERSION));
    assert_eq!(j.get("quick_mode").and_then(Json::as_bool), Some(true));
    assert!(j.get("stamina_32k_pct").is_some_and(Json::is_null));

    // Full 32K parity check: same model at ctx 32768 with long=68.25 -> 1794.008 -> 1794
    let f_card = scorecard::compute_scorecard(&ScoreCardInput {
        file_bytes: 5_030_000_000,
        prefill_tps: 907.68,
        decode_tps: 75.412,
        decode_long_tps: Some(68.25),
        ctx_len: 32768,
        swap_mb: 0.0,
        kv_quant: "none",
        spec_mode: "none",
        ssd_overflow: false,
    })
    .unwrap();
    assert!(!f_card.quick_mode);
    assert_eq!(f_card.score, 1794);

    // Pro & Ultra non-anchor JS parity checks (pro_quick=2142, pro_full=2119, ultra=2000)
    let pro_q = scorecard::compute_scorecard(&ScoreCardInput {
        file_bytes: 15_000_000_000, prefill_tps: 600.0, decode_tps: 44.0,
        decode_long_tps: None, ctx_len: 8192, swap_mb: 0.0,
        kv_quant: "none", spec_mode: "none", ssd_overflow: false,
    }).unwrap();
    assert_eq!(pro_q.score, 2142);
    let pro_f = scorecard::compute_scorecard(&ScoreCardInput {
        file_bytes: 15_000_000_000, prefill_tps: 600.0, decode_tps: 44.0,
        decode_long_tps: Some(38.0), ctx_len: 32768, swap_mb: 0.0,
        kv_quant: "none", spec_mode: "none", ssd_overflow: false,
    }).unwrap();
    assert_eq!(pro_f.score, 2119);
    let ultra_f = scorecard::compute_scorecard(&ScoreCardInput {
        file_bytes: 40_000_000_000, prefill_tps: 280.0, decode_tps: 24.0,
        decode_long_tps: Some(20.4), ctx_len: 32768, swap_mb: 0.0,
        kv_quant: "none", spec_mode: "none", ssd_overflow: false,
    }).unwrap();
    assert_eq!(ultra_f.score, 2000);
}

#[test]
fn scorecard_feel_tier_boundaries_and_bad_telemetry_refusal() {
    // Instant: turn_sec < 2.5 && write_words_per_s >= 90.0
    assert_eq!(FeelTier::classify(2.49, 90.0), FeelTier::Instant);
    assert_eq!(FeelTier::classify(2.50, 90.0), FeelTier::Snappy);
    assert_eq!(FeelTier::classify(2.00, 89.99), FeelTier::Snappy);
    // Snappy: turn_sec <= 6.0 && write_words_per_s >= 35.0
    assert_eq!(FeelTier::classify(6.0, 35.0), FeelTier::Snappy);
    assert_eq!(FeelTier::classify(6.01, 35.0), FeelTier::Conversational);
    assert_eq!(FeelTier::classify(5.0, 34.99), FeelTier::Conversational);
    // Conversational: turn_sec <= 15.0 && write_words_per_s >= 15.0
    assert_eq!(FeelTier::classify(15.0, 15.0), FeelTier::Conversational);
    assert_eq!(FeelTier::classify(15.01, 15.0), FeelTier::Heavy);
    assert_eq!(FeelTier::classify(10.0, 14.99), FeelTier::Heavy);

    for (pp, tg) in [
        (0.0, 50.0),
        (-10.0, 50.0),
        (f64::NAN, 50.0),
        (500.0, 0.0),
        (500.0, f64::INFINITY),
    ] {
        let err = scorecard::compute_scorecard(&ScoreCardInput {
            file_bytes: 5_000_000_000,
            prefill_tps: pp,
            decode_tps: tg,
            decode_long_tps: None,
            ctx_len: 8192,
            swap_mb: 0.0,
            kv_quant: "none",
            spec_mode: "none",
            ssd_overflow: false,
        })
        .unwrap_err();
        assert_eq!(
            err,
            format!("bench: cannot compute scorecard: non-positive or non-finite throughput (pp={pp}, tg={tg})")
        );
    }
}

// ---------------------------------------------------------------------------------------
// 4. `eval-v1` Exact-only enforcement, NIAH overflow refusal, and sorted-key `tool_call`

#[test]
fn eval_v1_exact_guard_niah_overflow_and_tool_call_sorted_keys() {
    assert_eq!(
        eval_gates::ensure_exact_mode(ExecMode::Fast),
        Err("bench: eval-v1 requires ExecMode::Exact".into())
    );
    assert_eq!(eval_gates::ensure_exact_mode(ExecMode::Exact), Ok(()));

    assert_eq!(
        eval_gates::check_niah_context(4200, 4096),
        Err("bench: eval-v1 gate niah: prompt exceeds model context (4200 > 4096)".into())
    );
    assert_eq!(eval_gates::check_niah_context(4096, 4096), Ok(()));

    // Pinned neutral greedy sampling parameters
    let sp = eval_gates::neutral_greedy_sampler();
    assert_eq!(sp.temperature, 0.0);
    assert_eq!(sp.top_k, 0);
    assert_eq!(sp.top_p, 1.0);
    assert_eq!(sp.repeat_penalty, 1.0);
    assert_eq!(sp.min_p, 0.0);
    assert_eq!(sp.typical_p, 1.0);
    assert_eq!(sp.top_n_sigma, -1.0);
    assert_eq!(sp.xtc_probability, 0.0);
    assert_eq!(sp.mirostat, 0);

    // Gate evaluators
    assert!(eval_gates::evaluate_code_output(
        "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    ));
    assert!(!eval_gates::evaluate_code_output("def fib(n): return fib(n-1) + fib(n-2)"));
    assert!(eval_gates::evaluate_math_output("1000"));
    assert!(eval_gates::evaluate_math_output("The final answer is 1,000."));
    assert!(!eval_gates::evaluate_math_output("999"));
    assert!(eval_gates::evaluate_niah_output("7391-OMEGA"));
    assert!(!eval_gates::evaluate_niah_output("7391-ALPHA"));

    // Sorted-key JSON equality for `tool_call` (reversed keys MUST pass; wrong value MUST fail)
    let reversed = vec![ParsedToolCall {
        id: "call_1".into(),
        name: "get_weather".into(),
        arguments_json: r#"{"unit":"celsius","city":"Tokyo"}"#.into(),
    }];
    assert!(eval_gates::evaluate_tool_call_calls(&reversed));

    let qwen_xml_or_json =
        "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"unit\":\"celsius\",\"city\":\"Tokyo\"}}\n</tool_call>";
    assert!(eval_gates::evaluate_tool_call_output(
        qwen_xml_or_json,
        ToolFamily::QwenJson
    ));

    let wrong_unit = vec![ParsedToolCall {
        id: "call_1".into(),
        name: "get_weather".into(),
        arguments_json: r#"{"city":"Tokyo","unit":"fahrenheit"}"#.into(),
    }];
    assert!(!eval_gates::evaluate_tool_call_calls(&wrong_unit));
}

// ---------------------------------------------------------------------------------------
// 5. `status` loopback mock server (`/metrics` 501, Bearer auth, `EPERM` note, `NO_COLOR`)

type MockServeHandle = (u16, Arc<Mutex<Vec<String>>>, thread::JoinHandle<()>);

fn spawn_mock_serve(metrics_501: bool, expected_bearer: Option<&'static str>) -> Option<MockServeHandle> {
    let listener = match TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return None,
        Err(e) => panic!("bind loopback mock server: {e}"),
    };
    let port = listener.local_addr().unwrap().port();
    let seen_paths = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = Arc::clone(&seen_paths);

    let handle = thread::spawn(move || {
        // Expect 4 requests: /health, /props, /slots, /metrics
        for _ in 0..4 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let path = req
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("/")
                .to_string();
            seen_clone.lock().unwrap().push(path.clone());

            if let Some(tok) = expected_bearer {
                let want = format!("Authorization: Bearer {tok}");
                if !req.lines().any(|l| l.eq_ignore_ascii_case(&want)) {
                    let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}";
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }
            }

            let (status_line, ctype, body) = match path.as_str() {
                "/health" => ("200 OK", "application/json", r#"{"status":"ok"}"#),
                "/props" => (
                    "200 OK",
                    "application/json",
                    r#"{"default_generation_settings":{"n_ctx":32768},"total_slots":2,"model_alias":"qwen3-8b","exec_mode":"fast"}"#,
                ),
                "/slots" => (
                    "200 OK",
                    "application/json",
                    r#"[{"id":0,"is_processing":true,"id_task":7,"n_ctx":32768,"n_past":512,"n_decoded":42},{"id":1,"is_processing":false,"id_task":null,"n_ctx":32768,"n_past":0,"n_decoded":0}]"#,
                ),
                "/metrics" if metrics_501 => (
                    "501 Not Implemented",
                    "application/json",
                    r#"{"error":{"type":"not_supported_error","message":"metrics are disabled (start the server with --metrics)"}}"#,
                ),
                "/metrics" => (
                    "200 OK",
                    "text/plain; version=0.0.4",
                    "rustymetal:prompt_tokens_seconds 912.5\nrustymetal:predicted_tokens_seconds 74.2\nrustymetal:kv_cache_usage_ratio 0.25\nrustymetal:requests_completed_total 5\n",
                ),
                _ => ("404 Not Found", "application/json", "{}"),
            };
            let resp = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    Some((port, seen_paths, handle))
}

#[test]
fn status_handles_metrics_501_bearer_auth_and_eperm_footprint() {
    // 1. Deterministic EPERM probe test (always runs even if sandbox blocks loopback sockets)
    let (ru, note) =
        status::probe_pid_footprint_with(Some(4242), |_| Err(HostError::PermissionDenied));
    assert!(ru.is_none());
    assert_eq!(
        note.as_deref(),
        Some("status: note: process footprint unavailable for pid 4242 (EPERM)")
    );

    // 2. Deterministic poll_status_with covering /metrics 501 + EPERM note + NO_COLOR
    let snap_501 = status::poll_status_with(
        "127.0.0.1",
        8080,
        Some(4242),
        None,
        |path| {
            let (code, body) = match path {
                "/health" => (200, r#"{"status":"ok"}"#),
                "/props" => (
                    200,
                    r#"{"default_generation_settings":{"n_ctx":8192},"total_slots":1,"model_alias":"demo","exec_mode":"fast"}"#,
                ),
                "/slots" => (
                    200,
                    r#"[{"id":0,"is_processing":false,"id_task":null,"n_ctx":8192,"n_past":0,"n_decoded":0}]"#,
                ),
                "/metrics" => (501, r#"{"error":{"message":"disabled"}}"#),
                _ => (404, "{}"),
            };
            Ok(HttpResponse {
                status: code,
                headers: Vec::new(),
                body: body.into(),
            })
        },
        |_| Err(HostError::PermissionDenied),
    )
    .unwrap();
    assert!(snap_501.healthy);
    assert!(!snap_501.metrics_enabled);
    assert_eq!(
        snap_501.stderr_notes,
        vec!["status: note: process footprint unavailable for pid 4242 (EPERM)"]
    );
    let json_doc = json::parse(&status::render_json(&snap_501)).unwrap();
    assert_eq!(json_doc.get("metrics_enabled").and_then(Json::as_bool), Some(false));
    let txt = status::render_text(&snap_501, false);
    assert!(txt.contains(METRICS_DISABLED_TUI), "{txt}");
    assert!(!txt.contains("\x1b["), "NO_COLOR leaked ANSI: {txt}");

    // 3. Bearer header formatting check
    let req = http_client::format_get_request("127.0.0.1", 8080, "/health", Some("sk-test")).unwrap();
    assert!(req.contains("Authorization: Bearer sk-test\r\n"));

    // 4. Live loopback TCP mock server + end-to-end `rustymetal status` binary invocation
    if let Some((port, seen, handle)) = spawn_mock_serve(true, Some("sk-loopback")) {
        let out = Command::new(bin())
            .args([
                "status",
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "--api-key",
                "sk-loopback",
                "--json",
            ])
            .env("NO_COLOR", "1")
            .output()
            .unwrap();
        handle.join().unwrap();
        assert!(
            out.status.success(),
            "status failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        let parsed = json::parse(&stdout).unwrap();
        assert_eq!(parsed.get("healthy").and_then(Json::as_bool), Some(true));
        assert_eq!(parsed.get("metrics_enabled").and_then(Json::as_bool), Some(false));
        assert_eq!(parsed.get("model_alias").and_then(Json::as_str), Some("qwen3-8b"));
        assert_eq!(parsed.get("active_slots").and_then(Json::as_u64), Some(1));
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["/health", "/props", "/slots", "/metrics"]
        );
    }

    // 5. Live loopback mock with /metrics 200 (enabled)
    if let Some((port, _, handle)) = spawn_mock_serve(false, None) {
        let snap = status::poll_live("127.0.0.1", port, None, None).unwrap();
        handle.join().unwrap();
        assert!(snap.metrics_enabled);
        let m = snap.metrics.as_ref().unwrap();
        assert_eq!(m.prompt_tok_s, Some(912.5));
        assert_eq!(m.decode_tok_s, Some(74.2));
        assert_eq!(m.requests_completed, Some(5));
    }
}

// ---------------------------------------------------------------------------------------
// 6. CLI `--version`, `--help`, and `bench --share` fail-closed exit-code invariants

#[test]
fn cli_help_version_and_bench_share_non_tty_invariants() {
    let ver = Command::new(bin()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("rustymetal "));

    for args in [&["status", "--help"][..], &["bench", "--help"][..]] {
        let out = Command::new(bin()).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?} failed");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("usage:"), "{args:?} missing usage: {stdout}");
    }

    // `bench --share` without `--eval` -> exit 2
    let no_eval = Command::new(bin()).args(["bench", "--share", "dummy.gguf"]).output().unwrap();
    assert_eq!(no_eval.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&no_eval.stderr).contains("bench: --share requires --eval"));
    // `bench --eval --share` on non-TTY without `--yes` -> exit 2 with verbatim string
    let non_tty = Command::new(bin()).args(["bench", "--eval", "--share", "dummy.gguf"]).output().unwrap();
    assert_eq!(non_tty.status.code(), Some(2));
    assert_eq!(String::from_utf8_lossy(&non_tty.stderr).trim(), NON_TTY_SHARE_REFUSAL);
}
