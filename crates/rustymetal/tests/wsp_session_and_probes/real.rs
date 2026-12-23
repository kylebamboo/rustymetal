#![allow(clippy::unwrap_used, clippy::expect_used)] // ignored real-checkpoint smoke tests
//! Real-checkpoint `#[ignore]` WSP validation tests (`RUSTYMETAL_QWEN35_DIR`,
//! `RUSTYMETAL_GEMMA4_26B_DIR`, `RUSTYMETAL_GEMMA4_31B_DIR`).

use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::{
    ColumnTarget, EditOp, Gemma4Variant, LoopConfig, MineConfig, Rollout, WeightEditSession,
    check_kl_guard_t0, check_wsp_supported, detect_loop, gemma4_model_turn_prefix,
    locate_down_proj_columns, mine_contrastive_spans,
};
use rustymetal::{Device, Dtype, alloc};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn default_qwen35_dir() -> PathBuf {
    if let Ok(p) = std::env::var("RUSTYMETAL_QWEN35_DIR") {
        return PathBuf::from(p);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join("models/Qwen3.5-0.8B")
}

#[test]
#[ignore = "real checkpoint smoke test on ~/models/Qwen3.5-0.8B (or RUSTYMETAL_QWEN35_DIR)"]
fn wsp_real_qwen35_0_8b_smoke_determinism_rollback_and_gpu_eq_cpu() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let dir = default_qwen35_dir();
    if !dir.join("config.json").is_file() {
        eprintln!("skipping: {} not present", dir.display());
        return;
    }

    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let mut mg = LlamaModel::load(&dir, Device::Gpu).unwrap();
    let mut mc = LlamaModel::load(&dir, Device::Cpu).unwrap();
    check_wsp_supported(&mg).unwrap();

    let prompt = tok.encode("Explain why infinite loops happen in software.", true).unwrap();
    let r1 = mg.generate_greedy(&prompt, 64, &[], |_| {}).unwrap();
    let r2 = mg.generate_greedy(&prompt, 64, &[], |_| {}).unwrap();
    assert_eq!(r1, r2, "greedy rollout must be deterministic");

    let rep1 = detect_loop(&r1, Some(64), &LoopConfig::default()).unwrap();
    let rollouts = vec![Rollout {
        tokens: r1,
        text: String::new(),
        report: rep1,
    }];
    let m1 = mine_contrastive_spans(&rollouts, &MineConfig { include_clean_prefixes: true, ..MineConfig::default() });
    let m2 = mine_contrastive_spans(&rollouts, &MineConfig { include_clean_prefixes: true, ..MineConfig::default() });
    assert_eq!(format!("{m1:?}"), format!("{m2:?}"));

    let base_gpu = mg.forward(&prompt, &mut mg.new_cache(), true).unwrap();
    let base_gpu_bits = base_gpu.to_bits().unwrap();
    let base_f32 = base_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();

    let mut sg = WeightEditSession::new(&mg).unwrap();
    let mut sc = WeightEditSession::new(&mc).unwrap();
    let d_res = vec![1.0_f64; mg.config.hidden_size];
    let top = locate_down_proj_columns(&mg, 3, ColumnTarget::DenseMlp, &d_res, None, None, 8).unwrap();
    assert!(!top.is_empty());
    let cols: Vec<usize> = top.iter().map(|c| c.col).collect();
    let op = EditOp::ProjectColumns {
        layer: 3,
        target: ColumnTarget::DenseMlp,
        cols,
        dir_f32: vec![1.0_f32; mg.config.hidden_size],
        alpha: 1.0,
        norm_preserving: false,
    };

    sg.snapshot();
    sc.snapshot();
    sg.apply(&mut mg, &op).unwrap();
    sc.apply(&mut mc, &op).unwrap();
    assert!(sg.weights_edited_pct() < 1.0, "surgical edit must be << 1%");

    let edit_gpu = mg.forward(&prompt, &mut mg.new_cache(), true).unwrap();
    let edit_cpu = mc.forward(&prompt, &mut mc.new_cache(), true).unwrap();
    assert_eq!(edit_gpu.to_bits().unwrap(), edit_cpu.to_bits().unwrap(), "post-edit GPU != CPU");
    let edit_f32 = edit_gpu.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let kl = check_kl_guard_t0(&base_f32, &edit_f32, 10.0).unwrap();
    assert!(kl.kl.is_finite());

    assert!(sg.rollback(&mut mg).unwrap());
    assert!(sc.rollback(&mut mc).unwrap());
    let rb_bits = mg.forward(&prompt, &mut mg.new_cache(), true).unwrap().to_bits().unwrap();
    assert_eq!(rb_bits, base_gpu_bits, "rollback must restore 0-ULP baseline logits");
}

#[test]
#[ignore = "real 96 GB BF16 smoke test when RUSTYMETAL_GEMMA4_26B_DIR or RUSTYMETAL_GEMMA4_31B_DIR is set"]
fn wsp_real_gemma4_96gb_smoke_chunked_probes_and_rollback() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = serial();
    let maybe_dir = std::env::var("RUSTYMETAL_GEMMA4_26B_DIR")
        .or_else(|_| std::env::var("RUSTYMETAL_GEMMA4_31B_DIR"))
        .ok()
        .map(PathBuf::from);
    let Some(dir) = maybe_dir else {
        eprintln!("skipping: neither RUSTYMETAL_GEMMA4_26B_DIR nor RUSTYMETAL_GEMMA4_31B_DIR is set");
        return;
    };
    if !dir.join("config.json").is_file() {
        eprintln!("skipping: {} not present", dir.display());
        return;
    }

    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let mut model = LlamaModel::load(&dir, Device::Gpu).unwrap();
    check_wsp_supported(&model).unwrap();

    // Preserve full empty thought block on disabled-thinking teacher forcing.
    let prefix = gemma4_model_turn_prefix(Gemma4Variant::MoE26BA4B, false);
    assert_eq!(prefix, "<|turn>model\n<|channel>thought\n<channel|>");
    let prompt = tok.encode(&format!("<|turn>user\nHello<turn|>\n{prefix}"), false).unwrap();

    let base_bits = model.forward(&prompt, &mut model.new_cache(), true).unwrap().to_bits().unwrap();
    let owned_before = alloc::owned_bytes();
    let mut session = WeightEditSession::new(&model).unwrap();
    session.snapshot();
    let d = model.config.hidden_size;
    session
        .apply(
            &mut model,
            &EditOp::ProjectColumns {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0, 1],
                dir_f32: vec![1.0_f32; d],
                alpha: 1.0,
                norm_preserving: false,
            },
        )
        .unwrap();
    let owned_delta = (alloc::owned_bytes() - owned_before).max(0);
    assert!(owned_delta < 16 * 1024 * 1024, "unexpected large copy: {owned_delta} bytes");
    assert!(session.rollback(&mut model).unwrap());
    let rb_bits = model.forward(&prompt, &mut model.new_cache(), true).unwrap().to_bits().unwrap();
    assert_eq!(rb_bits, base_bits, "Gemma 4 rollback must restore 0-ULP baseline logits");
}
