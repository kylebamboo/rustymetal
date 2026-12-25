//! Boundary cases exercised by strict C11 clients linked to the built public library.

use super::core_abi::write_nomic_bert;
use crate::common::{compile_c, find_or_build_cdylib, lcg_vec, write_phi4_and_lora};
use crate::tmp_path::TmpPath;
use rustymetal::Device;
use rustymetal::gguf::Gguf;
use rustymetal::lora::LoraAdapter;
use std::path::Path;
use std::process::Command;

fn run_c11(name: &str, work: &Path, args: &[&Path]) {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(manifest);
    let binary = compile_c(
        manifest,
        dylib.parent().unwrap(),
        &manifest.join("tests/abi").join(format!("{name}.c")),
        &work.join(name),
    );
    let output = Command::new(binary).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{name} failed ({:?})\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn c11_sampler_layout_validation_and_buffer_boundaries() {
    let work = TmpPath::dir("rx-generate-boundaries", "work");
    let model = work.join("phi4.gguf");
    write_phi4_and_lora(&model, &work.join("adapter.gguf"), 0x5341_4d50_4c45_4421);
    run_c11("generate_boundaries", &work, &[&model]);
}

#[test]
fn c11_handle_lifetime_cache_epochs_and_model_input_boundaries() {
    let work = TmpPath::dir("rx-model-boundaries", "work");
    let (model, adapter, peft, bert) = (
        work.join("phi4.gguf"),
        work.join("adapter.gguf"),
        work.join("peft"),
        work.join("nomic_bert.gguf"),
    );
    write_phi4_and_lora(&model, &adapter, 0x5341_4d50_4c45_4421);
    let mut state = 0x4341_5049_5445_5354;
    write_nomic_bert(&bert, |n, scale| lcg_vec(&mut state, n, scale));

    let base = Gguf::open(&model, Device::Cpu).unwrap().load_model().unwrap();
    LoraAdapter::load_gguf(&adapter, &base).unwrap().save_peft(&peft).unwrap();
    run_c11(
        "core_models_boundaries",
        &work,
        &[
            &model,
            &adapter,
            &peft.join("adapter_model.safetensors"),
            &peft.join("adapter_config.json"),
            &bert,
        ],
    );
}
