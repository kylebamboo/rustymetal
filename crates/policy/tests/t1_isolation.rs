//! Mechanical isolation policy between Tier T1 fast shaders (`crates/kernels/src/msl/fast/`)
//! and Tier T2 bit-exact shaders (`crates/kernels/src/msl/*.metal`).
//!
//! Guarantees that no T1 construct (`simdgroup_matrix`, `fp contract(on)`, `math_mode(fast)`,
//! `mpp::tensor_ops`) can ever leak into T2 shaders, `full_source()`, or `generated_source()`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    policy::workspace_root()
}

fn collect_metal(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut paths: Vec<_> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_metal(&p, out);
        } else if p.extension().is_some_and(|e| e == "metal") {
            out.push(p);
        }
    }
}

#[test]
fn t1_t2_msl_isolation() {
    let root = root();
    let msl_dir = root.join("crates/kernels/src/msl");
    let mut all_msl = Vec::new();
    collect_metal(&msl_dir, &mut all_msl);

    let mut violations = Vec::new();
    let banned_in_t2 = [
        "simdgroup_matrix",
        "simdgroup_multiply_accumulate",
        "simdgroup_load",
        "simdgroup_store",
        "fp contract(on)",
        "math_mode(fast)",
        "mpp::tensor_ops",
        "metal_tensor",
        "MetalPerformancePrimitives",
        "tensor_inline",
        "matmul2d_descriptor",
    ];

    for f in &all_msl {
        let is_fast = f.components().any(|c| c.as_os_str() == "fast");
        if is_fast {
            continue;
        }
        let text = fs::read_to_string(f).unwrap();
        let mut in_block = false;
        for (i, line) in text.lines().enumerate() {
            let mut code = String::with_capacity(line.len());
            let bytes = line.as_bytes();
            let mut j = 0;
            while j < bytes.len() {
                if in_block {
                    if j + 1 < bytes.len() && bytes[j] == b'*' && bytes[j + 1] == b'/' {
                        in_block = false;
                        j += 2;
                    } else {
                        j += 1;
                    }
                } else if j + 1 < bytes.len() && bytes[j] == b'/' && bytes[j + 1] == b'/' {
                    break;
                } else if j + 1 < bytes.len() && bytes[j] == b'/' && bytes[j + 1] == b'*' {
                    in_block = true;
                    j += 2;
                } else {
                    code.push(bytes[j] as char);
                    j += 1;
                }
            }
            for pat in banned_in_t2 {
                if code.contains(pat) {
                    let rel = f.strip_prefix(&root).unwrap_or(f).display();
                    violations.push(format!("{rel}:{}: T1 construct `{pat}` forbidden in T2 shader", i + 1));
                }
            }
        }
    }

    // Verify `msl/fast/prelude_t1.metal` exists and carries T1 pragmas.
    let fast_prelude = fs::read_to_string(msl_dir.join("fast/prelude_t1.metal")).unwrap();
    for want in [
        "#include <metal_simdgroup_matrix>",
        "#pragma METAL fp math_mode(fast)",
        "#pragma METAL fp contract(on)",
    ] {
        if !fast_prelude.contains(want) {
            violations.push(format!("msl/fast/prelude_t1.metal missing `{want}`"));
        }
    }

    // Verify `msl/fast/prelude_m5_tensor_t1.metal` exists and carries Metal 4.0 tensor-ops headers + safe math.
    let m5_prelude = fs::read_to_string(msl_dir.join("fast/prelude_m5_tensor_t1.metal")).unwrap();
    for want in [
        "#include <metal_tensor>",
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>",
        "#pragma METAL fp math_mode(safe)",
    ] {
        if !m5_prelude.contains(want) {
            violations.push(format!("msl/fast/prelude_m5_tensor_t1.metal missing `{want}`"));
        }
    }
    if m5_prelude.contains("math_mode(fast)") || m5_prelude.contains("fp contract(on)") {
        violations.push("msl/fast/prelude_m5_tensor_t1.metal must use math_mode(safe), never math_mode(fast)".into());
    }

    // Verify T2 `SOURCES` and `PRELUDE` in `crates/kernels/src/domains.rs` never include any `msl/fast/` or M5 file,
    // and `Domain::FastM5Tensor` is classified as both `is_fast` and `is_metal4`.
    let domains_rs = fs::read_to_string(root.join("crates/kernels/src/domains.rs")).unwrap();
    let mut saw_t2_sources = false;
    let mut in_t2_sources = false;
    for (i, line) in domains_rs.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("pub const PRELUDE:") && trimmed.contains("msl/fast/") {
            violations.push(format!(
                "crates/kernels/src/domains.rs:{}: T2 PRELUDE must never include msl/fast/",
                i + 1
            ));
        }
        if trimmed.starts_with("pub const SOURCES:") {
            saw_t2_sources = true;
            in_t2_sources = true;
        } else if in_t2_sources && trimmed == "];" {
            in_t2_sources = false;
        } else if in_t2_sources
            && (trimmed.contains("msl/fast/") || trimmed.contains("m5_") || trimmed.contains("prelude_m5_tensor"))
        {
            violations.push(format!(
                "crates/kernels/src/domains.rs:{}: T2 SOURCES must never include msl/fast/ or M5 tensor shaders",
                i + 1
            ));
        }
    }
    for want in [
        "FastM5Tensor",
        "prelude_m5_tensor_t1.metal",
        "fn is_metal4(",
        "\"t1_m5_\"",
    ] {
        if !domains_rs.contains(want) {
            violations.push(format!("crates/kernels/src/domains.rs missing `{want}`"));
        }
    }

    // Verify `fast_m5_tensor` is never referenced from T2 Exact GPU dispatch (`eval/matmul.rs`,
    // `eval/quant.rs`, `eval/gpu.rs`), so `ExecMode::Exact` cannot dispatch M5 tensor kernels even
    // when `RUSTYMETAL_FORCE_M5_TENSOR=1` is set.
    for exact_file in [
        "crates/rustymetal/src/eval/matmul.rs",
        "crates/rustymetal/src/eval/quant.rs",
        "crates/rustymetal/src/eval/gpu.rs",
    ] {
        let text = fs::read_to_string(root.join(exact_file)).unwrap();
        if text.contains("fast_m5_tensor") || text.contains("t1_m5_") {
            violations.push(format!(
                "{exact_file}: T2 Exact dispatch must never reference `fast_m5_tensor` or `t1_m5_*`"
            ));
        }
    }

    // Verify `kernels/src/lib.rs` `full_source()` and `generated_source()` only read `PRELUDE` and `SOURCES`.
    let kernels_lib = fs::read_to_string(root.join("crates/kernels/src/lib.rs")).unwrap();
    if kernels_lib.contains("FAST_M5_PRELUDE") {
        violations.push("crates/kernels/src/lib.rs must never pull FAST_M5_PRELUDE into full_source/generated_source".into());
    }
    assert!(
        saw_t2_sources,
        "crates/kernels/src/domains.rs: expected `pub const SOURCES:` block"
    );
    assert!(
        !in_t2_sources,
        "crates/kernels/src/domains.rs: unterminated `pub const SOURCES:` block"
    );

    assert!(
        violations.is_empty(),
        "T1/T2 MSL isolation policy violations:\n  {}",
        violations.join("\n  ")
    );
}
