#![forbid(unsafe_code)]
//! Build script for `rustymetal-capi`.
//!
//! On macOS (`target_os = "macos"`), hardens the `cdylib` (`librustymetal_capi.dylib`):
//! 1. Sets a versioned Mach-O install name (`@rpath/librustymetal_capi.0.dylib`).
//! 2. Parses `include/rustymetal.h` (stripping C comments) to collect every declared `rx_*`
//!    function, writes a deterministic Mach-O exported-symbols list (`<OUT_DIR>/exports.txt`
//!    with leading `_`), and passes `-Wl,-exported_symbols_list,<OUT_DIR>/exports.txt` so no
//!    Rust std or internal symbols leak into host applications.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=include/rustymetal.h");
    println!("cargo:rerun-if-changed=build.rs");

    if let Err(err) = run() {
        eprintln!("rustymetal-capi build.rs error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return Ok(());
    }

    let manifest_dir = env::var("CARGO_MANIFEST_DIR")
        .map_err(|e| format!("CARGO_MANIFEST_DIR not set: {e}"))?;
    let out_dir =
        env::var("OUT_DIR").map_err(|e| format!("OUT_DIR not set: {e}"))?;

    let header_path = PathBuf::from(&manifest_dir).join("include/rustymetal.h");
    let header_src = fs::read_to_string(&header_path)
        .map_err(|e| format!("failed to read {}: {e}", header_path.display()))?;

    let stripped = strip_c_comments(&header_src);
    let symbols = extract_rx_symbols(&stripped);
    if symbols.is_empty() {
        return Err(format!(
            "no rx_* function declarations found in {}",
            header_path.display()
        ));
    }

    let mut export_lines = String::new();
    for sym in &symbols {
        export_lines.push('_');
        export_lines.push_str(sym);
        export_lines.push('\n');
    }

    let exports_path = PathBuf::from(&out_dir).join("exports.txt");
    fs::write(&exports_path, export_lines)
        .map_err(|e| format!("failed to write {}: {e}", exports_path.display()))?;

    let exports_str = exports_path.to_str().ok_or_else(|| {
        format!(
            "OUT_DIR export list path is not valid UTF-8: {}",
            exports_path.display()
        )
    })?;
    if exports_str.contains(',') || exports_str.contains('\n') || exports_str.contains('\r') {
        return Err(format!(
            "unsupported character (comma or newline) in exports list path: {exports_str}"
        ));
    }

    println!(
        "cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/librustymetal_capi.0.dylib"
    );
    println!(
        "cargo:rustc-cdylib-link-arg=-Wl,-exported_symbols_list,{exports_str}"
    );
    Ok(())
}

/// Strip C `/* ... */` block comments and `// ...` line comments while preserving string and
/// character literals so comment tokens inside literals are not misinterpreted.
fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out.push(b' ');
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push(b'\n');
                }
                i += 1;
            }
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b;
            out.push(quote);
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                out.push(c);
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    out.push(bytes[i]);
                    i += 1;
                } else if c == quote {
                    break;
                }
            }
            continue;
        }
        out.push(b);
        i += 1;
    }

    String::from_utf8_lossy(&out).into_owned()
}

fn is_c_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_rx_symbol_byte(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'
}

/// Extract every deduplicated, sorted `rx_[a-z0-9_]+(` function identifier from comment-stripped
/// C header source.
fn extract_rx_symbols(clean: &str) -> BTreeSet<String> {
    let bytes = clean.as_bytes();
    let mut symbols = BTreeSet::new();
    let mut i = 0;

    while i + 3 < bytes.len() {
        let at_word_start = i == 0 || !is_c_ident_byte(bytes[i - 1]);
        if at_word_start && bytes[i..].starts_with(b"rx_") {
            let mut j = i + 3;
            while j < bytes.len() && is_rx_symbol_byte(bytes[j]) {
                j += 1;
            }
            let at_word_end = j == bytes.len() || !is_c_ident_byte(bytes[j]);
            if j > i + 3 && at_word_end {
                let mut k = j;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'(' {
                    symbols.insert(clean[i..j].to_string());
                    i = k + 1;
                    continue;
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }

    symbols
}
