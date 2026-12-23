//! G11: `--dora` RMSNorm-followed projection detection, pinned warning prefix,
//! `--dora-skip-normed` save/load/merge round-trip, and CLI flag refusals.

use super::tmp_path::TmpPath;
use super::{build_dense_model, g4st};
use rustymetal::llama4::{Llama4Config, Llama4Extra};
use rustymetal::lora::{
    LoraAdapter, LoraConfig, Module, check_ia3_cli_flags, dora_normed_warning,
    dora_rmsnorm_followed_targets, is_rmsnorm_followed,
};
use rustymetal::muse::{MuseConfig, MuseExtra, MuseLayerExtra, POST_NORM_EPS};
use rustymetal::nn::{LlamaModel, RmsNorm};
use rustymetal::{Array, Device};
use std::process::Command;

#[test]
fn g11_dora_rmsnorm_followed_detection_warning_and_skip_normed() {
    // 1. Plain Llama (no q_norm/k_norm): no warning.
    let (_, _, m_llama) = build_dense_model(110, 1, false, false, true, Device::Cpu);
    let dora_all = LoraConfig { r: 2, alpha: 4.0, use_dora: true, ..LoraConfig::all_linear() };
    assert!(dora_rmsnorm_followed_targets(&m_llama, &dora_all).is_empty());
    assert!(dora_normed_warning(&m_llama, &dora_all).is_none());

    // 2. Qwen3 (`q_norm` / `k_norm`): detects q_proj & k_proj; `--dora-skip-normed` skips Q/K only.
    let (_, _, mut m_qwen3) = build_dense_model(111, 2, true, false, true, Device::Cpu);
    assert_eq!(dora_rmsnorm_followed_targets(&m_qwen3, &dora_all), vec!["q_proj", "k_proj"]);
    let warn = dora_normed_warning(&m_qwen3, &dora_all).unwrap();
    assert!(warn.starts_with("warning: --dora targets RMSNorm-followed projections ("), "got: {warn}");
    assert!(warn.contains("q_proj, k_proj") && warn.contains("--dora-skip-normed"), "got: {warn}");

    let skip_cfg = LoraConfig { dora_skip_normed: true, ..dora_all.clone() };
    assert!(dora_normed_warning(&m_qwen3, &skip_cfg).is_none());
    let ad_q3 = LoraAdapter::new(&m_qwen3, skip_cfg).unwrap();
    for i in 0..2 {
        assert!(ad_q3.get(i, Module::Q).unwrap().magnitude().is_none());
        assert!(ad_q3.get(i, Module::K).unwrap().magnitude().is_none());
        for m in [Module::V, Module::O, Module::Gate, Module::Up, Module::Down] {
            assert!(ad_q3.get(i, m).unwrap().magnitude().is_some(), "expected DoRA on {m:?}");
        }
    }
    let save_dir = TmpPath::dir("rustymetal-g11", "qwen3-skip");
    ad_q3.save(&save_dir).unwrap();
    let loaded = LoraAdapter::load(&save_dir, &m_qwen3).unwrap();
    assert!(loaded.config.dora_skip_normed);
    assert!(loaded.get(0, Module::Q).unwrap().magnitude().is_none());
    assert!(loaded.get(0, Module::V).unwrap().magnitude().is_some());
    loaded.merge_into(&mut m_qwen3, None).unwrap();

    // 3. Gemma 4: Q, K, V, O, Down are RMSNorm-followed; Gate, Up retain DoRA.
    let g4_dir = TmpPath::dir("rustymetal-g11", "gemma4");
    g4st::write_single(&g4_dir, &g4st::config_json(), &g4st::tensors());
    let m_g4 = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    assert_eq!(
        dora_rmsnorm_followed_targets(&m_g4, &dora_all),
        vec!["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"]
    );
    let ad_g4 = LoraAdapter::new(&m_g4, LoraConfig { dora_skip_normed: true, ..dora_all.clone() }).unwrap();
    for m in [Module::Q, Module::K, Module::V, Module::O, Module::Down] {
        if let Some(l) = ad_g4.get(0, m) {
            assert!(l.magnitude().is_none(), "Gemma 4 {m:?} should skip DoRA");
        }
    }
    assert!(ad_g4.get(0, Module::Gate).unwrap().magnitude().is_some());
    assert!(ad_g4.get(0, Module::Up).unwrap().magnitude().is_some());

    // 4. Muse: Q/K (`q_norm`/`k_norm`) + O/Down (`post_attn_norm`/`post_ffn_norm`) skipped; V/Gate/Up retain DoRA.
    let (_, _, mut m_muse) = build_dense_model(112, 1, true, false, true, Device::Cpu);
    let d = m_muse.config.hidden_size;
    let unit_norm = RmsNorm::new(Array::from_slice(&vec![1.0; d], &[d], Device::Cpu).unwrap(), POST_NORM_EPS);
    m_muse.muse = Some(Box::new(MuseExtra {
        config: MuseConfig {
            sliding_window: 0,
            is_swa: vec![false],
            rope_freq_base_swa: 10000.0,
            post_norm_eps: POST_NORM_EPS,
            logit_scale: None,
            final_logit_softcapping: 0.0,
        },
        layers: vec![MuseLayerExtra { attn_gate: None, post_attn_norm: unit_norm.clone(), post_ffn_norm: unit_norm }],
    }));
    assert_eq!(
        dora_rmsnorm_followed_targets(&m_muse, &dora_all),
        vec!["q_proj", "k_proj", "o_proj", "down_proj"]
    );
    let ad_muse = LoraAdapter::new(&m_muse, LoraConfig { dora_skip_normed: true, ..dora_all.clone() }).unwrap();
    for m in [Module::Q, Module::K, Module::O, Module::Down] {
        assert!(ad_muse.get(0, m).unwrap().magnitude().is_none(), "Muse {m:?} should skip DoRA");
    }
    for m in [Module::V, Module::Gate, Module::Up] {
        assert!(ad_muse.get(0, m).unwrap().magnitude().is_some(), "Muse {m:?} should keep DoRA");
    }

    // 5. Llama 4 (`use_qk_norm = true`, `no_rope_layer_step = 2` on 2 layers):
    //    layer 0 (RoPE) skips Q/K; layer 1 (NoPE) keeps DoRA on Q/K.
    let (_, _, mut m_l4) = build_dense_model(113, 2, false, false, true, Device::Cpu);
    m_l4.llama4 = Some(Box::new(Llama4Extra {
        config: Llama4Config {
            no_rope_layer_step: 2,
            attn_chunk_size: 0,
            use_qk_norm: true,
            attn_temp_floor_scale: 8192,
            attn_temp_scale: 0.1,
        },
        rope_freqs: None,
    }));
    assert!(is_rmsnorm_followed(&m_l4, 0, Module::Q));
    assert!(is_rmsnorm_followed(&m_l4, 0, Module::K));
    assert!(!is_rmsnorm_followed(&m_l4, 1, Module::Q));
    assert!(!is_rmsnorm_followed(&m_l4, 1, Module::K));
    assert_eq!(dora_rmsnorm_followed_targets(&m_l4, &dora_all), vec!["q_proj", "k_proj"]);
    let ad_l4 = LoraAdapter::new(&m_l4, LoraConfig { dora_skip_normed: true, ..dora_all }).unwrap();
    assert!(ad_l4.get(0, Module::Q).unwrap().magnitude().is_none());
    assert!(ad_l4.get(0, Module::K).unwrap().magnitude().is_none());
    assert!(ad_l4.get(1, Module::Q).unwrap().magnitude().is_some());
    assert!(ad_l4.get(1, Module::K).unwrap().magnitude().is_some());
    assert!(ad_l4.get(0, Module::V).unwrap().magnitude().is_some());

    // 6. CLI flag checks: `--ia3 --dora-skip-normed` refused, and `--dora-skip-normed` without `--dora` refused.
    assert!(check_ia3_cli_flags(true, ["--ia3", "--dora-skip-normed"]).is_err());
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    for sub in ["lora-train", "dpo-train"] {
        let out = Command::new(bin)
            .args([sub, "--dora-skip-normed", "--out", "/tmp/unused", "/tmp/missing-model"])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{sub} accepted --dora-skip-normed without --dora");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("--dora-skip-normed requires --dora"), "{sub} stderr: {stderr}");
    }
}
