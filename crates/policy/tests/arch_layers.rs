#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Architecture layer, choke-point, SCC, and downward-DAG path-budget gate (`policy::arch`).
//!
//! Live check uses `strict_stale = false` so parallel worktrees never collide when removing legacy
//! bridges or adding legal downward edges; `make arch-graph-check` runs `--check --strict`.

use policy::arch::{
    MODULE_LAYERS, RatchetKey, analyze_in_memory, analyze_workspace, downward_path_cap, format_ratchet,
    load_ratchet, load_workspace_snapshot, render_markdown, verify_against_ratchet,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    policy::workspace_root()
}

#[test]
fn workspace_obeys_architecture_layers_and_ratchet() {
    let root = root();
    let rep = analyze_workspace(&root).unwrap();
    let ratchet_text = fs::read_to_string(root.join("crates/policy/arch_ratchet.txt")).unwrap();
    let ratchet = load_ratchet(&ratchet_text).unwrap();

    // Non-vacuity checks: verify we actually scanned the live workspace.
    assert_eq!(rep.crate_edges.len(), 5, "expected 5 runtime crate edges: {:?}", rep.crate_edges);
    assert!(rep.module_edges.len() > 100, "expected >100 module edges, got {}", rep.module_edges.len());
    assert!(rep.downward_dag_paths > 1000, "expected >1000 downward DAG paths, got {}", rep.downward_dag_paths);
    assert!(rep.max_scc_size >= 1);

    let violations = verify_against_ratchet(&rep, &ratchet, false);
    assert!(
        violations.is_empty(),
        "architecture layer policy violations:\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn arch_gate_catches_all_traps_and_hard_rules() {
    let base = load_workspace_snapshot(&root()).unwrap();
    let base_rep = analyze_in_memory(&base);
    assert!(base_rep.hard_violations.is_empty(), "baseline hard violations: {:?}", base_rep.hard_violations);
    let base_ratchet = load_ratchet(&format_ratchet(&base_rep, 5)).unwrap();
    assert!(verify_against_ratchet(&base_rep, &base_ratchet, true).is_empty());

    // 1. Non-production test/build files (`*_tests.rs`, `tests_*.rs`, `tests.rs`, `region_tests.rs`, `build.rs`) are skipped.
    {
        let mut ws = base.clone();
        for p in [
            "crates/rustymetal/src/alloc/pin_extra_tests.rs",
            "crates/rustymetal/src/alloc/tests_extra.rs",
            "crates/rustymetal/src/alloc/tests.rs",
            "crates/rustymetal/src/alloc/region_tests.rs",
            "crates/rustymetal/src/alloc/build.rs",
        ] {
            ws.rust_files.insert(p.to_string(), "use crate::bin::Cli; use crate::serve::Server;".to_string());
        }
        let rep = analyze_in_memory(&ws);
        assert!(verify_against_ratchet(&rep, &base_ratchet, true).is_empty(), "non-prod files leaked edges");
    }

    // 2. UTF-8 safety + `#[cfg(test)]` / `#[cfg(all(test, ...))]` stripped while `#[cfg(not(test))]` is preserved.
    {
        let mut ws = base.clone();
        ws.rust_files.insert(
            "crates/rustymetal/src/nanbeige/utf8_probe.rs".to_string(),
            "// café 🚀 — non-ASCII\n\
             const LABEL: &str = \"λ→μ\";\n\
             #[cfg(test)]\n\
             mod tests { use crate::bin::Cli; }\n\
             #[cfg(all(target_os = \"macos\", test))]\n\
             fn only_test() { let _ = crate::bin::Cli; }\n"
                .to_string(),
        );
        let rep = analyze_in_memory(&ws);
        assert!(verify_against_ratchet(&rep, &base_ratchet, true).is_empty(), "cfg(test)/cfg(all(test,..)) leaked");

        ws.rust_files.insert(
            "crates/rustymetal/src/nanbeige/utf8_probe.rs".to_string(),
            "// café 🚀\n#[cfg(not(test))]\nfn prod_fn() { let _ = crate::bin::Cli; }\n".to_string(),
        );
        let rep2 = analyze_in_memory(&ws);
        assert!(
            rep2.hard_violations.iter().any(|v| v.contains("HTTP serving (M7) and CLI binaries (M8) may never be imported from lower layers") && v.contains("nanbeige")),
            "#[cfg(not(test))] item was wrongly stripped: {:?}",
            rep2.hard_violations
        );
    }

    // 3. `lib.rs` root facade firewall (`<= M1`): catches `pub use`, `pub(crate) use`, `pub(super) use`,
    //    `pub(in crate) use`, and private top-level `use` targeting `M2..M8`.
    for stmt in [
        "pub use gemma4::Model;",
        "pub(crate) use serve::Server;",
        "pub(super) use gguf::Gguf;",
        "pub(in crate) use crate::wsp::Session;",
        "use self::qwen4::Qwen4;",
        "use gemma4::Model;",
    ] {
        let mut ws = base.clone();
        ws.rust_files.get_mut("crates/rustymetal/src/lib.rs").unwrap().push_str(&format!("\n{stmt}\n"));
        let rep = analyze_in_memory(&ws);
        assert!(
            rep.hard_violations.iter().any(|v| v.contains("lib.rs facade firewall")),
            "lib.rs firewall missed `{stmt}`: {:?}",
            rep.hard_violations
        );
    }

    // 4. GPU-only `kernels_bypass` outside M1: host substrate allowlisted, GPU dispatch caught.
    {
        let mut ws = base.clone();
        ws.rust_files.insert(
            "crates/rustymetal/src/nanbeige/host_ok.rs".to_string(),
            "use kernels::metal::{Error, Result, sys, host, HostMem, ReadOnlyMap, Device, PAGE_SIZE};\n\
             const LIM: usize = kernels::MAX_ROW;\n"
                .to_string(),
        );
        let rep = analyze_in_memory(&ws);
        assert!(
            !rep.ratcheted.contains_key(&RatchetKey::KernelsBypass("nanbeige".to_string())),
            "host substrate falsely flagged as GPU kernels_bypass"
        );

        ws.rust_files.insert(
            "crates/rustymetal/src/nanbeige/gpu_bad.rs".to_string(),
            "use kernels::metal::MTLSize;\n".to_string(),
        );
        let rep2 = analyze_in_memory(&ws);
        assert!(
            rep2.ratcheted.contains_key(&RatchetKey::KernelsBypass("nanbeige".to_string())),
            "kernels::metal::MTLSize was not caught"
        );
        let v2 = verify_against_ratchet(&rep2, &base_ratchet, false);
        assert!(v2.iter().any(|m| m.contains("allow kernels_bypass nanbeige")), "expected unratcheted bypass: {v2:?}");
    }

    // 5. `M7 serve` and `M8 bin` isolation hard-blocked from lower layers (`serve -> bin`,
    //    `kvcache -> serve`), while downward `M8 bin -> M7 serve` remains permitted.
    {
        assert_eq!(
            MODULE_LAYERS.iter().find(|layer| layer.members.contains(&"serve")).map(|layer| layer.id),
            Some(7)
        );
        assert!(
            base_rep.module_edges.contains_key(&("bin".to_string(), "serve".to_string())),
            "expected live workspace to have downward bin -> serve edge"
        );
        let mut ws = base.clone();
        ws.rust_files.insert(
            "crates/rustymetal/src/serve/bad_bin.rs".to_string(),
            "use crate::bin::cli;\n".to_string(),
        );
        let rep = analyze_in_memory(&ws);
        assert!(
            rep.hard_violations.iter().any(|v| v.contains("HTTP serving (M7) and CLI binaries (M8) may never be imported from lower layers") && v.contains("serve") && v.contains("bin")),
            "serve -> bin was not hard-blocked: {:?}",
            rep.hard_violations
        );

        let mut ws_serve = base.clone();
        ws_serve.rust_files.insert(
            "crates/rustymetal/src/kvcache/bad_serve.rs".to_string(),
            "use crate::serve::Server;\n".to_string(),
        );
        let rep_serve = analyze_in_memory(&ws_serve);
        assert!(
            rep_serve.hard_violations.iter().any(|v| v == "M7/M8 isolation (crates/rustymetal/src/kvcache/bad_serve.rs:1): `kvcache` (M2) must not import `serve` (M7): HTTP serving (M7) and CLI binaries (M8) may never be imported from lower layers"),
            "M2 kvcache -> M7 serve was not hard-blocked: {:?}",
            rep_serve.hard_violations
        );
        assert!(
            !rep_serve.ratcheted.contains_key(&RatchetKey::Upward("kvcache".to_string(), "serve".to_string())),
            "M2 kvcache -> M7 serve must be a hard violation, not merely a ratcheted bridge"
        );
    }

    // 6. Crate spine & choke-points hard-blocked (`capi -> kernels`, `rustymetal -> metal`, `metal -> reference`),
    //    while `[dev-dependencies]` is ignored for production graphs.
    {
        let mut ws = base.clone();
        ws.rust_files.insert("crates/capi/src/leak.rs".to_string(), "use kernels::THREADGROUP;\n".to_string());
        let rep = analyze_in_memory(&ws);
        assert!(rep.hard_violations.iter().any(|v| v.contains("capi choke-point")));

        let mut ws2 = base.clone();
        let rm_toml = ws2.cargo_tomls.get_mut("crates/rustymetal/Cargo.toml").unwrap();
        *rm_toml = rm_toml.replace("[dependencies]", "[dependencies]\nmetal = { path = \"../metal\" }");
        let rep2 = analyze_in_memory(&ws2);
        assert!(rep2.hard_violations.iter().any(|v| v.contains("metal choke-point")));

        let mut ws2b = base.clone();
        ws2b.rust_files.insert("crates/rustymetal/src/alloc/bad_metal.rs".to_string(), "use metal::Device;\n".to_string());
        let rep2b = analyze_in_memory(&ws2b);
        assert!(rep2b.hard_violations.iter().any(|v| v.contains("metal choke-point")));

        let mut ws3 = base.clone();
        let m_toml = ws3.cargo_tomls.get_mut("crates/metal/Cargo.toml").unwrap();
        *m_toml = m_toml.replace("[dependencies]", "[dependencies]\nreference = { path = \"../reference\" }");
        let rep3 = analyze_in_memory(&ws3);
        assert!(rep3.hard_violations.iter().any(|v| v.contains("crate spine")));

        let mut ws4 = base.clone();
        ws4.cargo_tomls
            .get_mut("crates/metal/Cargo.toml")
            .unwrap()
            .push_str("\n[dev-dependencies]\nreference = { path = \"../reference\" }\n");
        let rep4 = analyze_in_memory(&ws4);
        assert!(rep4.hard_violations.is_empty(), "[dev-dependencies] should not trigger prod spine: {:?}", rep4.hard_violations);

        let mut ws5 = base.clone();
        ws5.cargo_tomls
            .get_mut("crates/capi/Cargo.toml")
            .unwrap()
            .push_str("\n[dependencies.kernels]\npath = \"../kernels\"\n");
        let rep5 = analyze_in_memory(&ws5);
        assert!(rep5.hard_violations.iter().any(|v| v.contains("capi choke-point")));
    }

    // 7. Isolated M4 peer leak + 1:1 module registry check.
    {
        let mut ws = base.clone();
        ws.rust_files.insert("crates/rustymetal/src/nanbeige/peer.rs".to_string(), "use crate::gemma4::Foo;\n".to_string());
        let rep = analyze_in_memory(&ws);
        let v = verify_against_ratchet(&rep, &base_ratchet, false);
        assert!(v.iter().any(|m| m.contains("allow peer nanbeige -> gemma4")), "M4 peer leak missed: {v:?}");

        let mut ws2 = base.clone();
        ws2.rust_files.get_mut("crates/rustymetal/src/lib.rs").unwrap().push_str("\nmod mystery_unregistered;\n");
        let rep2 = analyze_in_memory(&ws2);
        assert!(rep2.hard_violations.iter().any(|m| m.contains("unregistered module `mystery_unregistered`")));
    }

    // 8. Stale ratchet detection (`strict_stale = false` passes; `strict_stale = true` fails) + slack cap math.
    {
        let mut stale_ratchet = base_ratchet.clone();
        stale_ratchet.allowed.insert(RatchetKey::Peer("nanbeige".to_string(), "gemma4".to_string()));
        stale_ratchet.max_scc_size += 1;
        assert!(verify_against_ratchet(&base_rep, &stale_ratchet, false).is_empty());
        let strict_v = verify_against_ratchet(&base_rep, &stale_ratchet, true);
        assert!(strict_v.iter().any(|m| m.contains("stale ratchet entry")));
        assert!(strict_v.iter().any(|m| m.contains("max_scc_size shrank")));

        assert_eq!(downward_path_cap(8643, 5), 9100);
        assert_eq!(downward_path_cap(0, 5), 0);
        let _ = downward_path_cap(u128::MAX, usize::MAX); // saturates without panic

        let md = render_markdown(&base_rep, &base_ratchet);
        assert!(md.lines().take(3).any(|l| l.contains("@generated")));
    }
}

#[test]
fn arch_graph_cli_validates_flags_and_error_paths() {
    let bin = env!("CARGO_BIN_EXE_arch_graph");
    let help = Command::new(bin).arg("--help").output().unwrap();
    assert!(help.status.success(), "expected --help exit 0: {:?}", help);

    for bad_args in [
        &["--no-such-flag"][..],
        &["--slack-pct"][..],
        &["--slack-pct", "notanumber"][..],
        &["--slack-pct=99999999999999999999999999999999999999"][..],
        &["--check", "--write"][..],
        &["--check", "--bless-ratchet"][..],
        &["--strict"][..],
    ] {
        let out = Command::new(bin).args(bad_args).output().unwrap();
        assert!(!out.status.success(), "expected non-zero exit for {bad_args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("arch_graph:"),
            "expected actionable stderr diagnostic for {bad_args:?}, got: {stderr:?}"
        );
    }
}
