//! Negative self-mutation unit tests proving each `gauge_lint` check rejects real regressions.

use std::collections::BTreeSet;
use std::fs;

use crate::checks::{
    check_arch_gate, check_compute_projected_col_bounded, check_examples_direction_mining,
    check_lora_rope_lockstep, check_rescale_norms_bounded, extract_llama_model_arch_fields,
    find_libm_violations,
};
use crate::root;

#[test]
fn self_test_check1_rejects_missing_arch_field_raw_ident_and_escapes() {
    let mock_model = r#"
        pub struct LlamaModel {
            pub lm_head: Option<Linear>,
            pub max_position_embeddings: Option<usize>,
            pub pooling_type: Option<u32>,
            pub(crate) source_dir: Option<PathBuf>,
            pub (crate) spaced_vis: Option<usize>,
            pub gemma4: Option<Box<Gemma4Extra>>,
            pub deepseek2: Option<Box<DeepSeek2Extra>>,
            pub nemochonk: Option<Box<NemoChonkExtra>>,
            pub r#gen: Option<Box<GenExtra>>,
        }
    "#;
    let (fields, _) = extract_llama_model_arch_fields(mock_model).unwrap();
    assert_eq!(
        fields,
        BTreeSet::from(["deepseek2".into(), "gemma4".into(), "nemochonk".into(), "r#gen".into()])
    );

    let missing_plain = r#"
        fn mock_gate(model: &LlamaModel) -> Result<()> {
            // model.nemochonk in comment; "model.nemochonk" in string; prefix collision
            let _msg = "model.nemochonk";
            let _prefix = &model.nemochonk_other;
            if model.gemma4.is_some() || model.deepseek2.is_some() || model.r#gen.is_some() { return Err(e); }
            Ok(())
        }
    "#;
    let err = check_arch_gate("mock/gate.rs", "fn mock_gate", missing_plain, &fields).unwrap_err();
    assert!(err.contains("mock/gate.rs") && err.contains("fn mock_gate") && err.contains(".nemochonk"), "{err}");

    let missing_raw = r#"
        fn mock_gate(model: &LlamaModel) -> Result<()> {
            // model.r#gen in comment; "model.r#gen" in string; prefix collision
            let _msg = "model.r#gen";
            let _prefix = &model.r#gen_other;
            let _s = (&model.gemma4, &model.deepseek2, &model.nemochonk);
            Ok(())
        }
    "#;
    let err_raw = check_arch_gate("mock/gate.rs", "fn mock_gate", missing_raw, &fields).unwrap_err();
    assert!(err_raw.contains("mock/gate.rs") && err_raw.contains("fn mock_gate") && err_raw.contains(".r#gen"), "{err_raw}");

    let ok_gate = "fn mock_gate(model: &LlamaModel) { let _s = (&model.gemma4, &model.deepseek2, &model.nemochonk, &model.r#gen); }";
    check_arch_gate("mock/gate.rs", "fn mock_gate", ok_gate, &fields).unwrap();

    // Unparsed `pub` field must fail closed instead of being silently skipped.
    let bad_pub = "pub struct LlamaModel { pub 123bad: Option<u32>, pub gemma4: Option<u32>, }";
    assert!(extract_llama_model_arch_fields(bad_pub).is_err());
}

#[test]
fn self_test_check2_rejects_mismatched_arch_llama_including_trailing_comma() {
    let cfg = r#"const ARCH_NAMES: [(&str, Arch); 4] = [("llama", Arch::Llama), ("mistral3", Arch::Llama), ("ministral3", Arch::Llama), ("qwen3", Arch::Qwen3)];"#;
    let cfg_trailing = r#"const ARCH_NAMES: [(&str, Arch); 4] = [
        ("llama", Arch::Llama,),
        ("mistral3", Arch::Llama),
        ("ministral3", Arch::Llama,),
        ("qwen3", Arch::Qwen3,),
    ];"#;
    let missing = r#"impl L { pub fn load_gguf() { let permuted = matches!(meta_str("general.architecture").as_deref(), Some("llama" | "mistral3")); } }"#;
    let extra = r#"impl L { pub fn load_gguf() { let permuted = matches!(meta_str("general.architecture").as_deref(), Some("llama" | "mistral3" | "ministral3" | "ghost_arch")); } }"#;
    let ok = r#"impl L { pub fn load_gguf() { let permuted = matches!(meta_str("general.architecture").as_deref(), Some("llama" | "mistral3" | "ministral3")); } }"#;

    assert!(check_lora_rope_lockstep(cfg, missing).unwrap_err().contains("ministral3"));
    assert!(check_lora_rope_lockstep(cfg_trailing, missing).unwrap_err().contains("ministral3"));
    assert!(check_lora_rope_lockstep(cfg, extra).unwrap_err().contains("ghost_arch"));
    check_lora_rope_lockstep(cfg, ok).unwrap();
    check_lora_rope_lockstep(cfg_trailing, ok).unwrap();

    // Real-file mutation: trailing comma on `("ministral3", Arch::Llama,)` + removing it from LoRA.
    let r = root();
    let real_cfg = fs::read_to_string(r.join("crates/rustymetal/src/gguf/config.rs")).unwrap();
    let real_lora = fs::read_to_string(r.join("crates/rustymetal/src/lora/gguf.rs")).unwrap();
    assert!(real_cfg.contains(r#"("ministral3", Arch::Llama)"#));
    let real_cfg_trailing =
        real_cfg.replacen(r#"("ministral3", Arch::Llama)"#, r#"("ministral3", Arch::Llama,)"#, 1);
    assert!(real_lora.contains(r#"| "ministral3""#));
    let real_lora_missing = real_lora.replacen(r#"| "ministral3""#, "", 1);
    check_lora_rope_lockstep(&real_cfg_trailing, &real_lora).unwrap();
    assert!(check_lora_rope_lockstep(&real_cfg_trailing, &real_lora_missing).unwrap_err().contains("ministral3"));
}

#[test]
fn self_test_check3_rejects_libm_including_angle_qualified_and_ignores_clean_forms() {
    let clean = r##"
        // x.exp(), f64::ln(y), <f64>::ln(y)
        /* nested /* f32::exp(z) <f32>::exp(z) */ y.ln() */
        fn ok(x: f64, a: &Array) {
            let _ = ("x.exp() f64::ln(y) <f64>::ln(y) .ln()", r#"x.ln() f32::ln(z)"#);
            let _ = <f64>::from(1.0_f32) + f64::from(2.0_f32);
            let _ = reference::rope::exp_f64(x) + reference::rope::ln_f64(x);
            let _ = (a.try_exp(), a.try_ln());
        }
        #[cfg(test)]
        mod tests { fn t() { let _ = 1.0_f64.exp() + f64::ln(2.0) + <f64>::ln(3.0); } }
    "##;
    assert!(find_libm_violations("mock.rs", clean).is_empty());
    for bad in [
        "fn f(x: f64) -> f64 { x.exp() }",
        "fn f(x: f64) -> f64 { x.\nexp() }",
        "fn f(x: f64) -> f64 { x.ln() }",
        "fn f(x: f64) -> f64 { f64::exp(x) }",
        "fn f(x: f64) -> f64 { f64::ln(x) }",
        "fn f(x: f32) -> f32 { f32::exp(x) }",
        "fn f(x: f32) -> f32 { f32::ln(x) }",
        "fn f(x: f64) -> f64 { <f64>::ln(x) }",
        "fn f(x: f64) -> f64 { < f64 > :: exp(x) }",
        "fn f(x: f32) -> f32 { <f32>::ln(x) }",
        "fn f(x: f32) -> f32 { <\nf32\n>::\nexp(x) }",
        "fn f(x: f64) -> f64 { <core::primitive::f64>::ln(x) }",
    ] {
        let hits = find_libm_violations("mock.rs", bad);
        assert_eq!(hits.len(), 1, "expected exactly 1 hit for `{bad}`, got {hits:?}");
    }
}

#[test]
fn self_test_check4_rejects_pre_mlp_mining_and_floor_or_cap_removal_mutations() {
    let ok_ex = "fn run() { /* pre_mlp_states_at( */ let _ = \"pre_mlp_states_at(\"; let _ = model.hidden_states_at(&t, &[0]); }";
    check_examples_direction_mining(&[("examples/wsp/ok.rs", ok_ex)]).unwrap();

    let bad_ex = "fn run() { let _ = model.hidden_states_at(&t, &[0]); let _ = model.pre_mlp_states_at(&t, &[0]); }";
    let err = check_examples_direction_mining(&[("examples/wsp/bad.rs", bad_ex)]).unwrap_err();
    assert!(err.contains("examples/wsp/bad.rs") && err.contains("pre_mlp_states_at"), "{err}");

    // Exact production mutation 1: removing relative floor multiplication in `abliterate/project.rs::rescale_norms`.
    let r = root();
    let real_proj = fs::read_to_string(r.join("crates/rustymetal/src/abliterate/project.rs")).unwrap();
    let old_proj_floor = "norm_orig.try_binary(&rel_floor, BinaryOp::Mul)?.try_maximum(&eps)?";
    assert!(real_proj.contains(old_proj_floor), "expected real rescale_norms floor line");
    let mutated_proj_floor = real_proj.replacen(old_proj_floor, "rel_floor.try_maximum(&eps)?", 1);
    let err_proj = check_rescale_norms_bounded("project.rs", &mutated_proj_floor).unwrap_err();
    assert!(err_proj.contains("rescale_norms") && err_proj.contains("NORM_PRESERVE_REL_FLOOR"), "{err_proj}");

    // Unbound cap mutation in `rescale_norms`: `NORM_PRESERVE_MAX_RATIO` exists, `.try_minimum` uses `&one`.
    let old_proj_cap = ".try_minimum(&max_ratio)?";
    assert!(real_proj.contains(old_proj_cap), "expected real rescale_norms cap line");
    let mutated_proj_cap = real_proj.replacen(old_proj_cap, ".try_minimum(&one)?", 1);
    let err_proj_cap = check_rescale_norms_bounded("project.rs", &mutated_proj_cap).unwrap_err();
    assert!(err_proj_cap.contains("rescale_norms") && err_proj_cap.contains("NORM_PRESERVE_MAX_RATIO"), "{err_proj_cap}");

    // Exact production mutation 2: removing relative floor multiplication in `wsp/ops.rs::compute_projected_col`.
    let real_ops = fs::read_to_string(r.join("crates/rustymetal/src/wsp/ops.rs")).unwrap();
    let old_ops_floor = "n_new >= mul(collinearity_floor, n_old)";
    assert!(real_ops.contains(old_ops_floor), "expected real compute_projected_col floor line");
    let mutated_ops_floor = real_ops.replacen(old_ops_floor, "n_new >= collinearity_floor", 1);
    let err_ops = check_compute_projected_col_bounded("ops.rs", &mutated_ops_floor).unwrap_err();
    assert!(err_ops.contains("compute_projected_col") && err_ops.contains("collinearity_floor"), "{err_ops}");

    // Unbound cap mutation in `compute_projected_col`: `NORM_PRESERVE_MAX_RATIO` unused while `.min(1.0)` runs.
    let old_ops_cap = ".min(NORM_PRESERVE_MAX_RATIO)";
    assert!(real_ops.contains(old_ops_cap), "expected real compute_projected_col cap line");
    let mutated_ops_cap = real_ops.replacen(old_ops_cap, ".min(1.0); let _ = NORM_PRESERVE_MAX_RATIO", 1);
    let err_ops_cap = check_compute_projected_col_bounded("ops.rs", &mutated_ops_cap).unwrap_err();
    assert!(err_ops_cap.contains("compute_projected_col") && err_ops_cap.contains("NORM_PRESERVE_MAX_RATIO"), "{err_ops_cap}");
}
