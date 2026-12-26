//! Gate 0 (`inkling2-wsp-multirecord-and-mixed-hf`) paired JSONL, CLI flag, T0 multi-record
//! scoring, 5-bucket domain consistency filter, and end-to-end CLI proof suite.

use super::tmp_path::TmpPath;
use super::{Ink2FixtureOpts, synth_vals, write_ink2_gguf};
use rustymetal::gguf::Gguf;
use rustymetal::json::{self, Json};
use rustymetal::moe::Experts;
use rustymetal::wsp::miner::{
    LabeledContrastiveSpan, mine_labeled_contrastive_spans, parse_contrastive_spans_jsonl,
};
use rustymetal::wsp::{
    CANONICAL_DOMAIN_BUCKETS, ExpertTarget, MineConfig, MoePassSlotInput, MultiRecordColumnScorer,
    PassSlotInput, TensorTarget, WeightEditSession, detach_mapped_float_wsp_targets,
    locate_columns_differential_t0, maybe_cap_wsp_metal_pool, score_columns_multipass_raw_t0,
    score_moe_record_looped_t0, select_round_robin_bucket_indices, validate_domain_buckets,
};
use rustymetal::{Device, Dtype, Error};
use std::path::Path;
use std::process::{Command, Output};

fn run_wsp(args: &[&str]) -> Output {
    let mut full = vec!["wsp"];
    full.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(&full).output().unwrap()
}

#[test]
fn paired_jsonl_domain_buckets_flags_truncation_and_pool_cap() {
    let _exclusive = super::GLOBAL_COUNTERS_LOCK.write().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "paired-cli");
    let fake_model = dir.join("fake_model");
    let fm = fake_model.to_str().unwrap();

    // 1. All 5 pinned paired JSONL parser error strings verbatim (exit 2).
    let paired_cases: &[(&str, &str, &str)] = &[
        (
            "mix.jsonl",
            "{\"prompt_tokens\":[1,2],\"pos_tokens\":[1,2],\"neg_tokens\":[1,2],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            "cannot mix prompt_tokens with pos_tokens/neg_tokens",
        ),
        (
            "empty_pos.jsonl",
            "{\"pos_tokens\":[],\"neg_tokens\":[1,2],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            "pos_tokens and neg_tokens must be non-empty arrays of u32",
        ),
        (
            "missing_neg.jsonl",
            "{\"pos_tokens\":[1,2],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            "pos_tokens and neg_tokens must be non-empty arrays of u32",
        ),
        (
            "oob_pos_span.jsonl",
            "{\"pos_tokens\":[1,2],\"neg_tokens\":[1,2,3,4],\"neg_span\":[2,4],\"pos_span\":[0,3]}\n",
            "neg_span/pos_span must satisfy 0 <= start < end <= sequence len",
        ),
        (
            "bad_kl_anchor.jsonl",
            "{\"pos_tokens\":[1,2],\"neg_tokens\":[1,2,3,4],\"neg_span\":[2,4],\"pos_span\":[0,2],\"kl_anchor_pos\":2}\n",
            "kl_anchor_pos must be an integer < min(neg_tokens.len(), pos_tokens.len())",
        ),
        (
            "empty_bucket.jsonl",
            "{\"pos_tokens\":[1,2,3],\"neg_tokens\":[1,2,3],\"neg_span\":[1,3],\"pos_span\":[0,2],\"domain_bucket\":\"\"}\n",
            "domain_bucket must be a non-empty string",
        ),
    ];
    for &(fname, body, want_why) in paired_cases {
        let p = dir.join(fname);
        std::fs::write(&p, body).unwrap();
        let out = run_wsp(&["edit", "--model", fm, "--contrastive-spans", p.to_str().unwrap()]);
        assert_eq!(out.status.code(), Some(2), "{fname} expected exit 2");
        let want = format!("error: --contrastive-spans {} line 1: {want_why}\n", p.display());
        let got = String::from_utf8_lossy(&out.stderr);
        assert!(got.starts_with(&want), "{fname}:\nwant: {want:?}\ngot: {got:?}");
    }

    // Valid paired record parsing + helpers + `mine_labeled_contrastive_spans` pos_tokens validation.
    let valid_paired_str = "{\"pos_tokens\":[10,20,30],\"pos_span\":[1,3],\"neg_tokens\":[10,40,50,60],\"neg_span\":[1,4],\"kl_anchor_pos\":0,\"domain_bucket\":\"cli_devops\"}\n";
    let parsed =
        parse_contrastive_spans_jsonl(valid_paired_str, "--contrastive-spans", Path::new("p.jsonl"))
            .unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(parsed[0].is_paired());
    assert_eq!(parsed[0].neg_tokens(), &[10, 40, 50, 60]);
    assert_eq!(parsed[0].pos_tokens(), &[10, 20, 30]);
    assert_eq!(parsed[0].kl_anchor(), 0);
    assert_eq!(parsed[0].domain_bucket.as_deref(), Some("cli_devops"));
    let bad_mine_rec = LabeledContrastiveSpan {
        prompt_tokens: vec![1, 2, 3, 4],
        neg_span: (0, 2),
        pos_span: (0, 3),
        pos_tokens: Some(vec![1, 2]),
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    assert!(mine_labeled_contrastive_spans(&[bad_mine_rec], &MineConfig::default()).is_err());

    // 2. Domain bucket CLI validation refusals (unknown, mixed presence, missing canonical buckets).
    let unknown_b = dir.join("unknown_bucket.jsonl");
    std::fs::write(
        &unknown_b,
        "{\"prompt_tokens\":[1,2,3],\"neg_span\":[1,3],\"pos_span\":[0,2],\"domain_bucket\":\"bogus_domain\"}\n",
    )
    .unwrap();
    let r_unk =
        run_wsp(&["edit", "--model", fm, "--contrastive-spans", unknown_b.to_str().unwrap()]);
    assert_eq!(r_unk.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_unk.stderr).contains(
        "wsp edit: domain_bucket bogus_domain is not one of cli_devops, code_refactoring, multi_agent_coordination, osworld_gui, sql_api_data"
    ));

    let mixed_b = dir.join("mixed_bucket.jsonl");
    std::fs::write(
        &mixed_b,
        "{\"prompt_tokens\":[1,2,3],\"neg_span\":[1,3],\"pos_span\":[0,2],\"domain_bucket\":\"cli_devops\"}\n\
         {\"prompt_tokens\":[1,2,3],\"neg_span\":[1,3],\"pos_span\":[0,2]}\n",
    )
    .unwrap();
    let r_mix = run_wsp(&["edit", "--model", fm, "--contrastive-spans", mixed_b.to_str().unwrap()]);
    assert_eq!(r_mix.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_mix.stderr).contains(
        "wsp edit: domain_bucket must be set on every record or on none"
    ));

    let missing_b = dir.join("missing_bucket.jsonl");
    std::fs::write(
        &missing_b,
        "{\"prompt_tokens\":[1,2,3],\"neg_span\":[1,3],\"pos_span\":[0,2],\"domain_bucket\":\"cli_devops\"}\n\
         {\"prompt_tokens\":[1,2,3],\"neg_span\":[1,3],\"pos_span\":[0,2],\"domain_bucket\":\"code_refactoring\"}\n",
    )
    .unwrap();
    let r_miss =
        run_wsp(&["edit", "--model", fm, "--contrastive-spans", missing_b.to_str().unwrap()]);
    assert_eq!(r_miss.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_miss.stderr).contains(
        "wsp edit: domain consistency requires all 5 canonical buckets, missing multi_agent_coordination, osworld_gui, sql_api_data"
    ));

    // 3. `--layer`, `--min-domain-consistency`, `--budget` pre-load CLI refusals (exit 2).
    let plain = dir.join("plain.jsonl");
    std::fs::write(
        &plain,
        "{\"prompt_tokens\":[1,2,3,4],\"neg_span\":[2,4],\"pos_span\":[0,2]}\n",
    )
    .unwrap();
    let ps = plain.to_str().unwrap();

    for (args, needle) in [
        (
            vec!["edit", "--model", fm, "--contrastive-spans", ps, "--layer", "-1"],
            "--layer must be a non-negative integer, got \"-1\"",
        ),
        (
            vec!["edit", "--model", fm, "--contrastive-spans", ps, "--layer", "abc"],
            "--layer must be a non-negative integer, got \"abc\"",
        ),
        (
            vec![
                "edit",
                "--model",
                fm,
                "--contrastive-spans",
                ps,
                "--min-domain-consistency",
                "1.5",
            ],
            "--min-domain-consistency must be finite in [0.0, 1.0], got \"1.5\"",
        ),
        (
            vec![
                "edit",
                "--model",
                fm,
                "--contrastive-spans",
                ps,
                "--min-domain-consistency",
                "nan",
            ],
            "--min-domain-consistency must be finite in [0.0, 1.0], got \"nan\"",
        ),
        (
            vec![
                "edit",
                "--model",
                fm,
                "--contrastive-spans",
                ps,
                "--min-domain-consistency",
                "0.8",
            ],
            "--min-domain-consistency requires domain_bucket on contrastive records",
        ),
        (
            vec!["edit", "--model", fm, "--contrastive-spans", ps, "--budget", "9"],
            "--budget must be in 10..=2000, got \"9\"",
        ),
        (
            vec!["edit", "--model", fm, "--contrastive-spans", ps, "--budget", "2001"],
            "--budget must be in 10..=2000, got \"2001\"",
        ),
    ] {
        let out = run_wsp(&args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains(needle),
            "{args:?}: expected {needle:?}, got {:?}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // `auto-deloop` stays `{10, 25, 50}` (refuses `100`).
    let prompts_f = dir.join("p.txt");
    std::fs::write(&prompts_f, "hello\n").unwrap();
    let r_ad = run_wsp(&[
        "auto-deloop",
        "--model",
        fm,
        "--prompts",
        prompts_f.to_str().unwrap(),
        "--budget",
        "100",
    ]);
    assert_eq!(r_ad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r_ad.stderr).contains("--budget must be 10, 25, or 50"));

    // 4. Post-load `--layer` refusals on Inkling 2 GGUF (out of range -> exit 1; quantized MoE -> exit 1).
    let gguf_path = dir.join("ink2.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_moe_layers = vec![false, true, false, false, false, false];
    write_ink2_gguf(&gguf_path, &opts);
    let gs = gguf_path.to_str().unwrap();

    let r_oor =
        run_wsp(&["edit", "--model", gs, "--contrastive-spans", ps, "--layer", "6", "--cpu"]);
    assert_eq!(r_oor.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r_oor.stderr)
            .contains("--layer 6 out of range (model has 6 physical layers)")
    );

    let r_qmoe = run_wsp(&[
        "edit",
        "--model",
        gs,
        "--contrastive-spans",
        ps,
        "--target",
        "moe",
        "--layer",
        "0",
        "--cpu",
    ]);
    assert_eq!(r_qmoe.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&r_qmoe.stderr).contains(
        "--layer 0 has quantized or offloaded MoE down_proj (not float Experts::Dense)"
    ));

    // 5. Budget truncation with `< 5` contrastive records while `domain_bucket` is set -> Warn #14 + missing-buckets failure.
    let five_b = dir.join("five_buckets.jsonl");
    let mut five_lines = String::new();
    for (i, b) in CANONICAL_DOMAIN_BUCKETS.iter().enumerate() {
        let t0 = (i as u32) + 1;
        five_lines.push_str(&format!(
            "{{\"pos_tokens\":[{t0},2,3,4],\"pos_span\":[0,2],\"neg_tokens\":[{t0},5,6,7],\"neg_span\":[2,4],\"kl_anchor_pos\":0,\"domain_bucket\":\"{b}\"}}\n"
        ));
    }
    std::fs::write(&five_b, &five_lines).unwrap();
    let strict_out = dir.join("strict_out");
    let r_strict = run_wsp(&[
        "edit",
        "--model",
        gs,
        "--contrastive-spans",
        five_b.to_str().unwrap(),
        "--target",
        "attention",
        "--budget",
        "19",
        "--strict-budget",
        "--out",
        strict_out.to_str().unwrap(),
        "--cpu",
    ]);
    let strict_err = String::from_utf8_lossy(&r_strict.stderr);
    let coverage = "wsp edit: --budget 19 covers 4/5 pairs (needs --budget >= 21 for full coverage)";
    let upfront = format!("warning: {coverage}");
    assert_eq!(r_strict.status.code(), Some(1), "{strict_err}");
    assert!(strict_err.lines().any(|line| line == upfront), "{strict_err}");
    assert!(
        strict_err.lines().any(|line| !line.starts_with("warning: ") && line.contains(coverage)),
        "{strict_err}"
    );
    assert!(!strict_err.contains("capped contrastive probing"), "{strict_err}");
    assert!(!strict_out.join("edits.json").try_exists().unwrap());

    for (budget, kept) in [("10", 0), ("19", 4)] {
        let r_trunc_fail = run_wsp(&[
            "edit",
            "--model",
            gs,
            "--contrastive-spans",
            five_b.to_str().unwrap(),
            "--target",
            "attention",
            "--budget",
            budget,
            "--cpu",
        ]);
        assert_eq!(r_trunc_fail.status.code(), Some(1));
        let trunc_err = String::from_utf8_lossy(&r_trunc_fail.stderr);
        let upfront = format!("warning: wsp edit: --budget {budget} covers {kept}/5 pairs (needs --budget >= 21 for full coverage)");
        let capped = format!("warning: wsp edit: --budget {budget} capped contrastive probing to {kept}/5 records (pass --budget >= 21 for full sweep)");
        let missing = CANONICAL_DOMAIN_BUCKETS[kept..].join(", ");
        assert!(trunc_err.contains(&format!("{upfront}\n{capped}\n")), "got {trunc_err:?}");
        assert!(trunc_err.contains(&format!(
            "wsp edit: domain consistency requires all 5 canonical buckets, missing {missing}"
        )), "got {trunc_err:?}");
    }

    // Round-robin bucket selection picks 1 per bucket in UTF-8 order before taking second rounds.
    let rr_buckets: Vec<Option<&str>> = vec![
        Some("sql_api_data"),
        Some("sql_api_data"),
        Some("cli_devops"),
        Some("code_refactoring"),
        Some("multi_agent_coordination"),
        Some("osworld_gui"),
        Some("cli_devops"),
    ];
    let sel5 = select_round_robin_bucket_indices(&rr_buckets, 5).unwrap();
    assert_eq!(sel5, vec![0, 2, 3, 4, 5]);
    let sel5_b: Vec<Option<&str>> = sel5.iter().map(|&i| rr_buckets[i]).collect();
    assert!(validate_domain_buckets(&sel5_b).unwrap());

    // 6. Auto Metal pool cap helper (`< 20 GiB` -> 512 MiB + pinned warning; `>= 20 GiB` / CPU / `--low-mem` -> None).
    let prev_cap = rustymetal::alloc::max_cached_bytes();
    rustymetal::alloc::set_max_cached_bytes(4 << 30);
    assert!(maybe_cap_wsp_metal_pool(Some(10 << 30), Device::Cpu).is_none());
    assert!(maybe_cap_wsp_metal_pool(Some(20 << 30), Device::Gpu).is_none());
    let warn = maybe_cap_wsp_metal_pool(Some(12 << 30), Device::Gpu).unwrap();
    assert_eq!(
        warn,
        "warning: wsp: capping idle Metal buffer pool at 512 MiB (12.0 GiB wired headroom); pass --low-mem for 256 MiB"
    );
    assert_eq!(rustymetal::alloc::max_cached_bytes(), 512 << 20);
    // `--low-mem` (256 MiB) must NOT be raised to 512 MiB.
    rustymetal::alloc::set_max_cached_bytes(256 << 20);
    assert!(maybe_cap_wsp_metal_pool(Some(12 << 30), Device::Gpu).is_none());
    assert_eq!(rustymetal::alloc::max_cached_bytes(), 256 << 20);
    rustymetal::alloc::set_max_cached_bytes(prev_cap);
}

#[test]
fn locator_t0_multirecord_5bucket_collinearity_and_e2e_cli() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();

    // 1. 1-slot `score_columns_multipass_raw_t0` + `MultiRecordColumnScorer` (N=1) == `locate_columns_differential_t0` 0-ULP!
    let (d_model, d_ff) = (8usize, 6usize);
    let w = synth_vals(d_model * d_ff, 123, 0.7);
    let d_eff: Vec<f64> = (0..d_model).map(|i| (i as f64 + 1.0) * 0.13).collect();
    let neg: Vec<f64> = vec![1.1, -0.4, 2.3, 0.2, -1.5, 0.9];
    let pos: Vec<f64> = vec![0.3, 0.5, 0.1, 0.8, -0.2, 0.4];
    let ref_single =
        locate_columns_differential_t0(&w, d_model, d_ff, &d_eff, &neg, &pos, d_ff).unwrap();
    let raw_single = score_columns_multipass_raw_t0(
        &w,
        d_model,
        d_ff,
        &[PassSlotInput { slot_il: 10, d_eff: &d_eff, mean_act_neg: &neg, mean_act_pos: &pos }],
    )
    .unwrap();
    let mut sc1 = MultiRecordColumnScorer::new(d_ff, false);
    sc1.push_record(&raw_single, None).unwrap();
    let got_single = sc1.finish(None, d_ff).unwrap();
    assert_eq!(got_single.len(), ref_single.len());
    for ((c1, s1), (c2, s2)) in got_single.iter().zip(&ref_single) {
        assert_eq!(c1, c2);
        assert_eq!(
            s1.to_bits(),
            s2.to_bits(),
            "1-slot N=1 must match locate_columns_differential_t0 0-ULP"
        );
    }

    // Zero norm -> `+0.0`; non-finite norm -> fails closed.
    let zero_d = vec![0.0_f64; d_model];
    let zero_scores = score_columns_multipass_raw_t0(
        &w,
        d_model,
        d_ff,
        &[PassSlotInput { slot_il: 0, d_eff: &zero_d, mean_act_neg: &neg, mean_act_pos: &pos }],
    )
    .unwrap();
    assert!(zero_scores.iter().all(|&x| x.to_bits() == 0.0_f64.to_bits()));
    let mut nan_d = d_eff.clone();
    nan_d[2] = f64::NAN;
    assert!(
        score_columns_multipass_raw_t0(
            &w,
            d_model,
            d_ff,
            &[PassSlotInput { slot_il: 0, d_eff: &nan_d, mean_act_neg: &neg, mean_act_pos: &pos }],
        )
        .is_err()
    );

    // 2. 3-slot opposing signs cancel before filter.
    let w_id = vec![
        1.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let d_all = vec![1.0_f64; 4]; // norm=2 => proj=0.5
    let z4 = vec![0.0_f64; 4];
    let raw3 = score_columns_multipass_raw_t0(
        &w_id,
        4,
        4,
        &[
            PassSlotInput {
                slot_il: 40,
                d_eff: &d_all,
                mean_act_neg: &[-6.0, 4.0, -4.0, 1.0],
                mean_act_pos: &z4,
            },
            PassSlotInput {
                slot_il: 10,
                d_eff: &d_all,
                mean_act_neg: &[10.0, -2.0, 2.0, 1.0],
                mean_act_pos: &z4,
            },
            PassSlotInput {
                slot_il: 28,
                d_eff: &d_all,
                mean_act_neg: &[-6.0, 4.0, 2.0, 1.0],
                mean_act_pos: &z4,
            },
        ],
    )
    .unwrap();
    assert_eq!(raw3[0].to_bits(), (-1.0_f64).to_bits());
    assert_eq!(raw3[1].to_bits(), 3.0_f64.to_bits());
    assert_eq!(raw3[2].to_bits(), 0.0_f64.to_bits());
    assert_eq!(raw3[3].to_bits(), 1.5_f64.to_bits());

    // 3. N=2 and N=3 mean use ONE trailing `*(1.0 / (N as f64))` (exact `to_bits()` proof).
    let t0 = 0.1_f64;
    let t1 = 0.2_f64;
    let t2 = 0.3_f64;
    let mut sc2 = MultiRecordColumnScorer::new(1, false);
    sc2.push_record(&[t0], None).unwrap();
    sc2.push_record(&[t1], None).unwrap();
    let res2 = sc2.finish(None, 1).unwrap();
    assert_eq!(res2[0].1.to_bits(), ((t0 + t1) * (1.0_f64 / 2.0_f64)).to_bits());

    let mut sc3 = MultiRecordColumnScorer::new(1, false);
    sc3.push_record(&[t0], None).unwrap();
    sc3.push_record(&[t1], None).unwrap();
    sc3.push_record(&[t2], None).unwrap();
    let res3 = sc3.finish(None, 1).unwrap();
    let expected3 = ((t0 + t1) + t2) * (1.0_f64 / 3.0_f64);
    assert_eq!(res3[0].1.to_bits(), expected3.to_bits());

    // 4. 5-bucket sign filter at `0.80`: col 0 has 4-of-5 positive -> passes; col 1 has 3-of-5 -> fails;
    //    `min_c == 0.0` disables only fraction (col 1 passes) while still validating all 5 buckets exist.
    let mut sc5 = MultiRecordColumnScorer::new(2, true);
    let bucket_rows: &[(&str, [f64; 2])] = &[
        ("cli_devops", [2.0, 2.0]),
        ("code_refactoring", [2.0, 2.0]),
        ("multi_agent_coordination", [2.0, 2.0]),
        ("osworld_gui", [2.0, -0.5]),
        ("sql_api_data", [-0.5, -0.5]),
    ];
    for &(b, row) in bucket_rows {
        sc5.push_record(&row, Some(b)).unwrap();
    }
    let at_80 = sc5.finish(Some(0.80), 2).unwrap();
    assert_eq!(
        at_80.len(),
        1,
        "at 0.80 only 4-of-5 col 0 passes, 3-of-5 col 1 fails: {at_80:?}"
    );
    assert_eq!(at_80[0].0, 0);
    let at_0 = sc5.finish(Some(0.0), 2).unwrap();
    assert_eq!(at_0.len(), 2, "at min_c=0.0 both positive-mean cols pass");

    let mut sc_missing = MultiRecordColumnScorer::new(1, true);
    sc_missing.push_record(&[1.0], Some("cli_devops")).unwrap();
    assert!(sc_missing.finish(Some(0.0), 1).is_err(), "min_c=0.0 must still refuse missing buckets");

    // 5. `score_moe_record_looped_t0` uses `ExpertDown(e)` (not `SharedDown`) and aborts on collinearity!
    let dir = TmpPath::dir("wsp-ink2", "e2e-multi");
    let path = dir.join("ink2_moe.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_moe_layers = vec![false, true, true, false, false, false];
    write_ink2_gguf(&path, &opts);

    let mut model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let _ = detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    let d_raw: Vec<f64> = (0..opts.d).map(|i| ((i as f64) * 0.7 + 0.3).sin()).collect();
    let d_vec = rustymetal::wsp::normalize_f64(&d_raw).unwrap();
    let neg_m = vec![vec![1.0_f64; opts.im]; opts.n_exp];
    let pos_m = vec![vec![0.0_f64; opts.im]; opts.n_exp];
    let slot = [MoePassSlotInput {
        slot_il: 1,
        d_res: &d_vec,
        mean_act_neg: &neg_m,
        mean_act_pos: &pos_m,
    }];
    // Committing `d_vec` on `SharedDown` MUST NOT affect `ExpertDown(e)`!
    // Also verify `d_eff` invariance: `score_moe_record_looped_t0` pulls `d_vec` through
    // `effective_dir_f64` (`g[c] = 1 + f64(tap_last[c])`, `normalize_f64`, zero `/sqrt(K+1)`),
    // matching `score_columns_multipass_raw_t0` 0-ULP for every expert!
    sess.commit_direction(1, TensorTarget::SharedDown, &d_vec).unwrap();
    let (got_n_exp, got_im, moe_scores) =
        score_moe_record_looped_t0(&model, &sess, 1, ExpertTarget::MoeDown, &slot).unwrap();
    assert_eq!((got_n_exp, got_im), (opts.n_exp, opts.im));
    {
        let ink = model.inkling2.as_ref().unwrap();
        let d_proj = sess.project_candidate(1, TensorTarget::ExpertDown(0), &d_vec).unwrap();
        let tap_last = ink.layers[1]
            .ffn_post_conv
            .taps
            .last()
            .unwrap()
            .try_astype(Dtype::F32)
            .unwrap()
            .to_vec()
            .unwrap();
        let pulled = rustymetal::wsp::normalize_f64(
            &d_proj
                .iter()
                .zip(&tap_last)
                .map(|(&d, &t)| d * (1.0_f64 + f64::from(t)))
                .collect::<Vec<f64>>(),
        )
        .unwrap();
        let Experts::Dense { w } = &ink.layers[1].moe.down else { panic!() };
        let w_f32 = w.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let e_stride = opts.d * opts.im;
        for e in 0..opts.n_exp {
            let expected = score_columns_multipass_raw_t0(
                &w_f32[e * e_stride..(e + 1) * e_stride],
                opts.d,
                opts.im,
                &[PassSlotInput {
                    slot_il: 1,
                    d_eff: &pulled,
                    mean_act_neg: &neg_m[e],
                    mean_act_pos: &pos_m[e],
                }],
            )
            .unwrap();
            let got_bits: Vec<u64> =
                moe_scores[e * opts.im..(e + 1) * opts.im].iter().map(|x| x.to_bits()).collect();
            let exp_bits: Vec<u64> = expected.iter().map(|x| x.to_bits()).collect();
            assert_eq!(
                got_bits, exp_bits,
                "expert {e}: score_moe_record_looped_t0 must match effective_dir_f64 (g=1+tap_last) 0-ULP"
            );
        }
    }
    // Committing `d_vec` on `ExpertDown(0)` MUST abort collinearity (no silent fallback)!
    sess.commit_direction(1, TensorTarget::ExpertDown(0), &d_vec).unwrap();
    let col_err =
        score_moe_record_looped_t0(&model, &sess, 1, ExpertTarget::MoeDown, &slot).unwrap_err();
    assert!(
        matches!(col_err, Error::InvalidArgument(ref s) if s.contains("collinear with basis")),
        "collinear ExpertDown(0) must abort cleanly, got {col_err:?}"
    );

    // 6. End-to-end multi-record paired 5-bucket `wsp edit` CLI + `edits.json` metadata + collinear protect abort!
    let paired_5 = dir.join("paired_5.jsonl");
    let mut lines = String::new();
    for (i, b) in CANONICAL_DOMAIN_BUCKETS.iter().enumerate() {
        let a = (i as u32) * 2 + 1;
        lines.push_str(&format!(
            "{{\"pos_tokens\":[{a},2,3,4,5,6],\"pos_span\":[2,5],\"neg_tokens\":[{a},7,8,9,10,11],\"neg_span\":[2,5],\"kl_anchor_pos\":0,\"domain_bucket\":\"{b}\"}}\n"
        ));
    }
    std::fs::write(&paired_5, &lines).unwrap();
    let prot_f = dir.join("protect.jsonl");
    std::fs::write(
        &prot_f,
        "{\"pos_tokens\":[15,14,13,12,11,10],\"pos_span\":[0,3],\"neg_tokens\":[15,14,13,2,3,4],\"neg_span\":[3,6]}\n",
    )
    .unwrap();

    let looped_out = dir.join("looped_out");
    let r_looped = run_wsp(&[
        "edit",
        "--model",
        path.to_str().unwrap(),
        "--contrastive-spans",
        paired_5.to_str().unwrap(),
        "--target",
        "attention",
        "--layer",
        "2",
        "--out",
        looped_out.to_str().unwrap(),
        "--cpu",
    ]);
    let looped_err = String::from_utf8_lossy(&r_looped.stderr);
    assert_eq!(r_looped.status.code(), Some(1), "{looped_err}");
    assert!(
        looped_err.contains(
            "refusing --layer 2 inside 3x-looped core L2..L3; target unlooped coda L4..L5 or pass --allow-looped-layer"
        ),
        "{looped_err}"
    );
    assert!(!looped_out.join("edits.json").try_exists().unwrap());

    let out_e2e = dir.join("out_e2e");
    let r_e2e = run_wsp(&[
        "edit",
        "--model",
        path.to_str().unwrap(),
        "--contrastive-spans",
        paired_5.to_str().unwrap(),
        "--protect-spans",
        prot_f.to_str().unwrap(),
        "--target",
        "attention",
        "--layer",
        "2",
        "--allow-looped-layer",
        "--min-domain-consistency",
        "0.0",
        "--budget",
        "60",
        "--max-kl",
        "10.0",
        "--out",
        out_e2e.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(
        r_e2e.status.success(),
        "paired 5-bucket wsp edit failed:\nstderr: {}",
        String::from_utf8_lossy(&r_e2e.stderr)
    );
    assert!(String::from_utf8_lossy(&r_e2e.stderr).contains(
        "warning: wsp edit: --layer 2 is inside 3x-looped core L2..L3; recurrent amplification may occur"
    ));
    let doc = json::parse_bytes(&std::fs::read(out_e2e.join("edits.json")).unwrap()).unwrap();
    assert_eq!(doc.get("target_layer").and_then(Json::as_u64), Some(2));
    assert_eq!(doc.get("contrastive_records_used").and_then(Json::as_u64), Some(5));
    assert_eq!(doc.get("contrastive_records_total").and_then(Json::as_u64), Some(5));
    assert_eq!(doc.get("protect_records_used").and_then(Json::as_u64), Some(1));
    assert_eq!(doc.get("protect_records_total").and_then(Json::as_u64), Some(1));
    let buckets_json: Vec<&str> = doc
        .get("domain_buckets_evaluated")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(buckets_json, CANONICAL_DOMAIN_BUCKETS.to_vec());
    assert_eq!(doc.get("min_domain_consistency").and_then(Json::as_f64), Some(0.0));

    // Collinearity abort in CLI: identical `--protect-spans` and `--contrastive-spans` on non-core layer 1
    // makes `d_il == d_prot` -> MUST abort cleanly with collinearity error (zero silent fallback).
    let single_rec = dir.join("single.jsonl");
    std::fs::write(
        &single_rec,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n",
    )
    .unwrap();
    let r_col = run_wsp(&[
        "edit",
        "--model",
        path.to_str().unwrap(),
        "--contrastive-spans",
        single_rec.to_str().unwrap(),
        "--protect-spans",
        single_rec.to_str().unwrap(),
        "--target",
        "attention",
        "--layer",
        "1",
        "--budget",
        "25",
        "--cpu",
    ]);
    assert_eq!(r_col.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r_col.stderr).contains("collinear with basis"),
        "expected collinearity abort (no silent fallback), got {:?}",
        String::from_utf8_lossy(&r_col.stderr)
    );
}
