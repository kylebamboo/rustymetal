//! CLI proofs for Inkling 2 GGUF support, `--save-gguf`, conservative `--top-cols = 24` default,
//! cascade KL help note, target refusals (#18/#19/#20/#23), and `apply-edits` CoW replay.

use super::tmp_path::TmpPath;
use super::{Ink2FixtureOpts, write_ink2_gguf};
use rustymetal::gguf::Gguf;
use rustymetal::json;
use rustymetal::Device;
use std::process::{Command, Output};

fn run_wsp(args: &[&str]) -> Output {
    let mut full = vec!["wsp"];
    full.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(&full)
        .output()
        .unwrap()
}

#[test]
fn cli_inkling2_defaults_refusals_save_gguf_and_apply_edits() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "cli");
    let gguf_path = dir.join("ink2.gguf");
    write_ink2_gguf(&gguf_path, &Ink2FixtureOpts::small_mixed());
    let spans = dir.join("spans.jsonl");
    std::fs::write(
        &spans,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n",
    )
    .unwrap();
    let g_str = gguf_path.to_str().unwrap();
    let s_str = spans.to_str().unwrap();

    // 1. Help text contains Inkling 2 default top_cols=24 and cascade KL budget note (--max-kl <= 0.012).
    let help = run_wsp(&["--help"]);
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(help_txt.contains("24 on Inkling 2 --target attention"), "missing top_cols=24 note");
    assert!(help_txt.contains("--max-kl <= 0.012"), "missing cascade KL budget note");
    assert!(help_txt.contains("--save-gguf"), "missing --save-gguf option");

    // 2. `--target auto` on mixed-quant Inkling 2: prints warning #20, defaults top_cols to 24,
    //    writes edits.json + --save-gguf on accept, and apply-edits replays 0-ULP!
    let out_auto = dir.join("out_auto");
    let saved_gguf = dir.join("saved.gguf");
    let r_auto = run_wsp(&[
        "edit",
        "--model",
        g_str,
        "--contrastive-spans",
        s_str,
        "--max-kl",
        "10.0",
        "--out",
        out_auto.to_str().unwrap(),
        "--save-gguf",
        saved_gguf.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(
        r_auto.status.success(),
        "wsp edit on Inkling 2 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&r_auto.stdout),
        String::from_utf8_lossy(&r_auto.stderr)
    );
    let stderr_auto = String::from_utf8_lossy(&r_auto.stderr);
    assert!(
        stderr_auto.contains(
            "warning: wsp: --target auto skipping quantized MoE layers; targeting float attention o_proj"
        ),
        "expected pinned warning #20, got {stderr_auto:?}"
    );
    let doc_auto = json::parse_bytes(&std::fs::read(out_auto.join("edits.json")).unwrap()).unwrap();
    assert_eq!(
        doc_auto.get("top_cols").and_then(json::Json::as_u64),
        Some(24),
        "omitted --top-cols on Inkling 2 --target attention must default to 24"
    );

    // 3. Explicit `--top-cols 8` always wins over default 24.
    let out_exp = dir.join("out_exp");
    let r_exp = run_wsp(&[
        "edit",
        "--model",
        g_str,
        "--contrastive-spans",
        s_str,
        "--top-cols",
        "8",
        "--max-kl",
        "10.0",
        "--out",
        out_exp.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(r_exp.status.success());
    let doc_exp = json::parse_bytes(&std::fs::read(out_exp.join("edits.json")).unwrap()).unwrap();
    assert_eq!(doc_exp.get("top_cols").and_then(json::Json::as_u64), Some(8));

    // If edit was accepted, verify saved_gguf exists and `apply-edits` reproduces it 0-ULP!
    let accepted = doc_auto
        .get("guards")
        .and_then(|g| g.get("accepted"))
        .and_then(json::Json::as_bool)
        .unwrap_or(false);
    if accepted {
        assert!(saved_gguf.is_file(), "--save-gguf must write output on accept");
        let replayed = dir.join("replayed.gguf");
        let r_rep = run_wsp(&[
            "apply-edits",
            "--model",
            g_str,
            "--edits",
            out_auto.join("edits.json").to_str().unwrap(),
            "--out",
            replayed.to_str().unwrap(),
            "--cpu",
        ]);
        assert!(
            r_rep.status.success(),
            "apply-edits GGUF failed: {}",
            String::from_utf8_lossy(&r_rep.stderr)
        );
        let m1 = Gguf::open(&saved_gguf, Device::Cpu).unwrap().load_model().unwrap();
        let m2 = Gguf::open(&replayed, Device::Cpu).unwrap().load_model().unwrap();
        let toks = [1u32, 3, 5, 7, 9, 11];
        assert_eq!(
            m1.forward(&toks, &mut m1.new_cache(), false).unwrap().to_bits().unwrap(),
            m2.forward(&toks, &mut m2.new_cache(), false).unwrap().to_bits().unwrap(),
            "apply-edits GGUF replay must match --save-gguf 0-ULP"
        );
    }

    // 4. `--target moe` refused on quantized-MoE Inkling 2 (#18).
    let r_moe = run_wsp(&[
        "edit",
        "--model",
        g_str,
        "--contrastive-spans",
        s_str,
        "--target",
        "moe",
        "--cpu",
    ]);
    assert_eq!(r_moe.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r_moe.stderr).contains(
            "--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)"
        ),
        "expected #18, got {:?}",
        String::from_utf8_lossy(&r_moe.stderr)
    );

    // 5. `--target dense` refused on Inkling 2 (#19).
    let r_dense = run_wsp(&[
        "edit",
        "--model",
        g_str,
        "--contrastive-spans",
        s_str,
        "--target",
        "dense",
        "--cpu",
    ]);
    assert_eq!(r_dense.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r_dense.stderr)
            .contains("--target dense refused: Inkling 2 has no FeedForward::Dense layers"),
        "expected #19, got {:?}",
        String::from_utf8_lossy(&r_dense.stderr)
    );

    // 6. All-quantized GGUF refused (#23).
    let all_q_path = dir.join("all_quant.gguf");
    let mut all_q = Ink2FixtureOpts::small_mixed();
    all_q.quant_o_proj = true;
    write_ink2_gguf(&all_q_path, &all_q);
    let r_q = run_wsp(&[
        "edit",
        "--model",
        all_q_path.to_str().unwrap(),
        "--contrastive-spans",
        s_str,
        "--cpu",
    ]);
    assert_eq!(r_q.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&r_q.stderr).contains(
            "WSP requires at least one float F32/F16/BF16 target tensor; all-quantized GGUF models are not supported"
        ),
        "expected #23, got {:?}",
        String::from_utf8_lossy(&r_q.stderr)
    );
}
