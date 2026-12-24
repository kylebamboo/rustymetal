//! WSP mutation and argument boundaries through the installed C11 header.

use super::wsp::{write_synth_dense, write_synth_gemma4_bf16};
use crate::common::{compile_c, find_or_build_cdylib};
use crate::tmp_path::TmpPath;
use rustymetal::Device;
use rustymetal::json::{Json, parse};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use std::path::Path;
use std::process::Command;

fn run(bin: &Path, args: &[&Path]) {
    let output = Command::new(bin).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "C11 WSP boundaries failed ({:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn wsp_c11_admission_cache_lifecycle_and_mapped_weight_boundaries() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(manifest);
    let dir = TmpPath::dir("rx-wsp-abi", "work");
    let dense = dir.join("dense");
    let gemma = dir.join("gemma4");
    write_synth_dense(&dense);
    write_synth_gemma4_bf16(&gemma);

    // The C driver uses GPU in this hardware suite. Confirm that its dense fixture really
    // exercises file-backed targets before relying on the session behavior as a detach check.
    let raw = LlamaModel::load(&dense, Device::Gpu).unwrap();
    let FeedForward::Dense(mlp) = &raw.layers[0].mlp else {
        panic!("expected dense MLP");
    };
    let Linear::Dense { w, .. } = &mlp.down else {
        panic!("expected float down projection");
    };
    assert!(
        w.is_mapped_weight(),
        "fixture must have a file-mapped edit target"
    );
    drop(raw);

    let weights = dense.join("model.safetensors");
    let before = std::fs::read(&weights).unwrap();
    let empty = dir.join("empty.json");
    let edited = dir.join("edited.json");
    let routed = dir.join("routed.json");
    let bin = compile_c(
        manifest,
        dylib.parent().unwrap(),
        &manifest.join("tests/abi/wsp_abi_boundaries.c"),
        &dir.join("wsp_abi_boundaries"),
    );
    run(&bin, &[&dense, &gemma, &empty, &edited, &routed]);

    // Replay a valid edit followed by an out-of-range edit on the same mapped target.
    // The driver checks the *existing* cache and a successful retry on the same model.
    let Json::Object(mut state) = parse(&std::fs::read_to_string(&edited).unwrap()).unwrap() else {
        panic!("expected a session state object");
    };
    let (_, Json::Array(ops)) = state.iter_mut().find(|(name, _)| name == "ops").unwrap() else {
        panic!("expected an ops array");
    };
    assert_eq!(ops.len(), 1);
    let Json::Object(mut bad_op) = ops[0].clone() else {
        panic!("expected an edit object");
    };
    bad_op
        .iter_mut()
        .find(|(name, _)| name == "cols")
        .unwrap()
        .1 = parse("[24]").unwrap();
    ops.push(Json::Object(bad_op));
    let bad = dir.join("bad.json");
    std::fs::write(&bad, Json::Object(state).to_json()).unwrap();
    run(&bin, &[&dense, &bad, &edited]);

    assert_eq!(
        std::fs::read(weights).unwrap(),
        before,
        "ABI edits must leave the checkpoint intact"
    );
}
