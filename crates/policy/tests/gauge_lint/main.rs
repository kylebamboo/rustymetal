#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Gauge & architecture-gate source policy checks (`std`-only, zero GPU):
//! 1. Exhaustive `LlamaModel` specialized architecture field disposition across all 7 subsystem gates.
//! 2. Bidirectional lockstep between `Arch::Llama` entries in `gguf/config.rs::ARCH_NAMES` and
//!    the `let permuted = ...` RoPE un-permutation set in `lora/gguf.rs::load_gguf`.
//! 3. T0 host libm ban (`f64::exp`, `f64::ln`, `f32::exp`, `f32::ln`, `<f64>::exp`, `<f64>::ln`,
//!    `<f32>::exp`, `<f32>::ln`, `.exp()`, `.ln()`) in non-test production Rust under `src/wsp/`,
//!    `src/abliterate/`, and `src/abliterate.rs`.
//! 4. No `pre_mlp_states_at(` residual direction mining in `examples/wsp/`, and bounded
//!    `--norm-preserving` (relative floor multiplication + `NORM_PRESERVE_MAX_RATIO` cap) in
//!    `abliterate` & `wsp`.

mod checks;
mod lex;
mod self_tests;

use std::fs;
use std::path::{Path, PathBuf};

/// Tightly-pinned allowlist of non-arch `pub <field>: Option<...>` fields on `LlamaModel`
/// (amended to 7 entries to include `max_position_embeddings` and `pooling_type` from `68574e89`).
/// Every other `pub <field>: Option<...>` field is treated as a specialized architecture and must
/// appear as an explicit `.field` access in all 7 subsystem gates.
pub(crate) const NON_ARCH_OPTION_FIELDS: &[&str] = &[
    "lm_head",
    "adapter",
    "steer",
    "media",
    "sampling_arch",
    "max_position_embeddings",
    "pooling_type",
];

const ARCH_GATES: &[(&str, &str)] = &[
    ("crates/rustymetal/src/wsp/mutate.rs", "fn check_wsp_supported"),
    ("crates/rustymetal/src/imatrix/collect.rs", "fn validate_model"),
    ("crates/rustymetal/src/prune/width_ridge_pass.rs", "fn run_width_ridge_layers"),
    ("crates/rustymetal/src/steer/tap.rs", "fn check_tappable"),
    ("crates/rustymetal/src/lora/active.rs", "fn check_adapters_supported"),
    ("crates/rustymetal/src/kvcache/shift.rs", "fn context_shift_unsupported"),
    ("crates/rustymetal/src/abliterate/project.rs", "fn check_excise_supported"),
];

pub(crate) fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn files(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            if !p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                files(&p, ext, out);
            }
        } else if p.extension().is_some_and(|x| x == ext) {
            out.push(p);
        }
    }
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/")
}

#[test]
fn llama_model_arch_gates_are_exhaustive() {
    let r = root();
    let model_src = fs::read_to_string(r.join("crates/rustymetal/src/nn/model.rs")).unwrap();
    let (arch_fields, all_pub_options) = checks::extract_llama_model_arch_fields(&model_src).unwrap();
    for &non_arch in NON_ARCH_OPTION_FIELDS {
        assert!(
            all_pub_options.iter().any(|f| lex::bare_ident(f) == non_arch),
            "stale NON_ARCH_OPTION_FIELDS entry `{non_arch}`"
        );
    }
    assert!(
        arch_fields.len() >= 10
            && arch_fields.contains("gemma4")
            && arch_fields.contains("deepseek2")
            && arch_fields.contains("nemochonk"),
        "unexpected LlamaModel arch field set ({}): {arch_fields:?}",
        arch_fields.len()
    );
    let failures: Vec<String> = ARCH_GATES
        .iter()
        .filter_map(|&(p, sig)| {
            checks::check_arch_gate(p, sig, &fs::read_to_string(r.join(p)).unwrap(), &arch_fields).err()
        })
        .collect();
    assert!(failures.is_empty(), "incomplete LlamaModel arch gates:\n{}", failures.join("\n"));
}

#[test]
fn gguf_lora_rope_permuted_matches_arch_llama() {
    let r = root();
    let cfg = fs::read_to_string(r.join("crates/rustymetal/src/gguf/config.rs")).unwrap();
    let lora = fs::read_to_string(r.join("crates/rustymetal/src/lora/gguf.rs")).unwrap();
    checks::check_lora_rope_lockstep(&cfg, &lora).unwrap();
}

#[test]
fn t0_libm_ban_in_wsp_and_abliterate() {
    let r = root();
    let mut paths = Vec::new();
    files(&r.join("crates/rustymetal/src/wsp"), "rs", &mut paths);
    files(&r.join("crates/rustymetal/src/abliterate"), "rs", &mut paths);
    paths.push(r.join("crates/rustymetal/src/abliterate.rs"));
    paths.sort();
    let (mut scanned, mut hits) = (0usize, Vec::new());
    for p in paths {
        if !p.file_name().is_some_and(|n| n == "tests.rs" || n == "region_tests.rs") {
            scanned += 1;
            hits.extend(checks::find_libm_violations(&rel(&p), &fs::read_to_string(&p).unwrap()));
        }
    }
    assert!(scanned >= 5, "sanity check: scanned only {scanned} files");
    assert!(hits.is_empty(), "T0 libm ban violated:\n{}", hits.join("\n"));
}

#[test]
fn wsp_examples_direction_mining_and_bounded_norm_preserve() {
    let r = root();
    let mut ex_paths = Vec::new();
    files(&r.join("crates/rustymetal/examples/wsp"), "rs", &mut ex_paths);
    ex_paths.sort();
    let owned: Vec<(String, String)> = ex_paths
        .into_iter()
        .filter(|p| !p.file_name().is_some_and(|n| n == "tests.rs" || n == "region_tests.rs"))
        .map(|p| (rel(&p), fs::read_to_string(&p).unwrap()))
        .collect();
    let refs: Vec<(&str, &str)> = owned.iter().map(|(p, s)| (p.as_str(), s.as_str())).collect();
    checks::check_examples_direction_mining(&refs).unwrap();

    let proj = "crates/rustymetal/src/abliterate/project.rs";
    checks::check_rescale_norms_bounded(proj, &fs::read_to_string(r.join(proj)).unwrap()).unwrap();
    let ops = "crates/rustymetal/src/wsp/ops.rs";
    checks::check_compute_projected_col_bounded(ops, &fs::read_to_string(r.join(ops)).unwrap()).unwrap();
}
