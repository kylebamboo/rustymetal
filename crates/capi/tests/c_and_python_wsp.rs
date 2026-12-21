#![allow(clippy::unwrap_used, clippy::expect_used)]
//! End-to-end C11 (`-Wall -Wextra -Werror`) and Python `ctypes` ABI tests for WSP
//! (`rx_wsp_session_handle`, `WeightEditSession`), plus symbol-table check asserting ZERO
//! gradient / backward / VJP / optimizer exports in `librustymetal_capi`.

mod common;
#[path = "../../rustymetal/tests/support/tmp_path.rs"]
mod tmp_path;

use common::{compile_c, find_or_build_cdylib};
use rustymetal::{Array, Device, safetensors};
use std::path::{Path, PathBuf};
use std::process::Command;
use tmp_path::TmpPath;

fn write_synth_dense(dir: &Path) {
    let (v, d, h, hkv, hd, f) = (16usize, 16usize, 2usize, 1usize, 8usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut s = 0x5753_5043_4150_4901u64;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap()));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    add("model.layers.0.self_attn.q_proj.weight".into(), &[h * hd, d], 0.25, 0.0);
    add("model.layers.0.self_attn.k_proj.weight".into(), &[hkv * hd, d], 0.25, 0.0);
    add("model.layers.0.self_attn.v_proj.weight".into(), &[hkv * hd, d], 0.25, 0.0);
    add("model.layers.0.self_attn.o_proj.weight".into(), &[d, h * hd], 0.25, 0.0);
    add("model.layers.0.self_attn.q_norm.weight".into(), &[hd], 0.1, 1.0);
    add("model.layers.0.self_attn.k_norm.weight".into(), &[hd], 0.1, 1.0);
    add("model.layers.0.mlp.gate_proj.weight".into(), &[f, d], 0.25, 0.0);
    add("model.layers.0.mlp.up_proj.weight".into(), &[f, d], 0.25, 0.0);
    add("model.layers.0.mlp.down_proj.weight".into(), &[d, f], 0.25, 0.0);
    add("model.layers.0.input_layernorm.weight".into(), &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight".into(), &[d], 0.1, 1.0);
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn c11_and_python_wsp_session_abi_and_zero_grad_exports() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let dylib_dir = dylib.parent().unwrap();
    let work = TmpPath::dir("rustymetal-capi-wsp-abi", "work");
    let model_dir = work.join("model");
    write_synth_dense(&model_dir);

    // 1. Verify zero exported gradient / backward / VJP / optimizer symbols in the cdylib.
    let nm = Command::new("nm").args(["-gU"]).arg(&dylib).output().unwrap();
    assert!(nm.status.success(), "nm -gU failed");
    let syms = String::from_utf8_lossy(&nm.stdout);
    for line in syms.lines() {
        if let Some(sym) = line.split_whitespace().last() {
            let trimmed = sym.trim_start_matches('_');
            if trimmed.starts_with("rx_") {
                for banned in ["grad", "backward", "vjp", "optim", "adam"] {
                    assert!(
                        !trimmed.contains(banned),
                        "forbidden gradient/optimizer symbol exported from capi: {trimmed}"
                    );
                }
            }
        }
    }

    // 2. Compile and run strict C11 (-Wall -Wextra -Werror) consumer.
    let c_src = manifest_dir.join("tests/c/wsp_session.c");
    let c_bin = compile_c(&manifest_dir, dylib_dir, &c_src, &work.join("wsp_session"));
    let c_run = Command::new(&c_bin).arg(&model_dir).output().unwrap();
    assert!(
        c_run.status.success(),
        "C11 wsp_session failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&c_run.stdout),
        String::from_utf8_lossy(&c_run.stderr)
    );

    // 3. Run Python ctypes consumer.
    let py_run = Command::new("python3")
        .arg("-B")
        .arg(manifest_dir.join("tests/py/wsp_session.py"))
        .arg(&model_dir)
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    assert!(
        py_run.status.success(),
        "Python wsp_session failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_run.stdout),
        String::from_utf8_lossy(&py_run.stderr)
    );
}
