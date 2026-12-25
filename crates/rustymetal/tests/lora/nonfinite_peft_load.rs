//! Regression and boundary tests for `fix-lora-load-nonfinite-weights`:
//! PEFT LoRA / DoRA / `modules_to_save` (dense, packed `switch_mlp`, unstacked `experts.N`),
//! PEFT IA³, and GGUF LoRA (`lora_a`, `lora_b`, `adapter.lora.alpha`) refuse non-finite values
//! fail-closed on CPU and GPU while preserving live attached adapters and bit-exact finite loads.

use super::gguf_writer::{self, Md, T};
use super::{
    Array, Config, Device, Dtype, Error, Kind, LlamaModel, LoraAdapter, LoraConfig, Module, Rng,
    SMALL, TOKENS, TmpPath, V, Weights, bits, build, json, logits, safetensors,
};
use rustymetal::gguf::GgmlType;
use rustymetal::lora::Ia3Config;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

const CONFIG: &str = "adapter_config.json";
const WEIGHTS: &str = "adapter_model.safetensors";
const Q_A: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
const Q_B: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";
const Q_MAG: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector";
const NORM0: &str = "base_model.model.model.layers.0.input_layernorm.weight";
const K_IA3: &str = "base_model.model.model.layers.0.self_attn.k_proj.ia3_l";
const NONFINITE: [f32; 3] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];

fn assert_format_nonfinite<T>(res: rustymetal::Result<T>, label_substr: &str, ctx: &str) {
    let err = res.err().unwrap_or_else(|| panic!("{ctx}: expected non-finite refusal"));
    let msg = err.to_string();
    assert!(
        matches!(err, Error::Format(_)) && msg.contains("non-finite") && msg.contains(label_substr),
        "{ctx}: expected Error::Format containing \"non-finite\" and {label_substr:?}, got {err:?}"
    );
}

fn assert_format_contains<T>(res: rustymetal::Result<T>, substr: &str, ctx: &str) {
    let err = res.err().unwrap_or_else(|| panic!("{ctx}: expected Format refusal"));
    let msg = err.to_string();
    assert!(
        matches!(err, Error::Format(_)) && msg.contains(substr),
        "{ctx}: expected Error::Format containing {substr:?}, got {err:?}"
    );
}

fn arr_with(len: usize, shape: &[usize], idx: usize, val: f32, dt: Dtype, dev: Device) -> Array {
    let mut v = vec![0.25f32; len];
    v[idx] = val;
    let a = Array::from_slice(&v, shape, dev).unwrap();
    if dt == Dtype::F32 { a } else { a.astype(dt) }
}

fn param_bits(m: &LlamaModel) -> Vec<Vec<u32>> {
    m.adapter.as_ref().unwrap().params().iter().map(bits).collect()
}

fn save_st(dir: &Path, tensors: &[(&str, &Array)]) {
    safetensors::save(dir.join(WEIGHTS), tensors, &[("format", "pt")]).unwrap();
}

fn tiny_moe_model(dev: Device) -> LlamaModel {
    let (d, f, ne) = (32usize, 64usize, 2usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen2MoeForCausalLM"],"model_type":"qwen2_moe","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":{f},"moe_intermediate_size":{f},"shared_expert_intermediate_size":{f},"num_experts":{ne},"num_experts_per_tok":2,"norm_topk_prob":true,"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":true,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(717);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&v, shape, dev).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[V, d], 0.5, 0.0);
    for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        put(format!("model.layers.0.self_attn.{n}.weight"), &[d, d], 0.15, 0.0);
    }
    put("model.layers.0.input_layernorm.weight".into(), &[d], 0.1, 1.0);
    put("model.layers.0.post_attention_layernorm.weight".into(), &[d], 0.1, 1.0);
    put("model.layers.0.mlp.gate.weight".into(), &[ne, d], 0.2, 0.0);
    put("model.layers.0.mlp.switch_mlp.gate_proj.weight".into(), &[ne, f, d], 0.15, 0.0);
    put("model.layers.0.mlp.switch_mlp.up_proj.weight".into(), &[ne, f, d], 0.15, 0.0);
    put("model.layers.0.mlp.switch_mlp.down_proj.weight".into(), &[ne, d, f], 0.15, 0.0);
    put("model.layers.0.mlp.shared_expert.gate_proj.weight".into(), &[f, d], 0.15, 0.0);
    put("model.layers.0.mlp.shared_expert.up_proj.weight".into(), &[f, d], 0.15, 0.0);
    put("model.layers.0.mlp.shared_expert.down_proj.weight".into(), &[d, f], 0.15, 0.0);
    put("model.layers.0.mlp.shared_expert_gate.weight".into(), &[1, d], 0.15, 0.0);
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

/// Folded red reproducer from `rmx/repro-peft-nonfinite-weights` (`c7f162c325da`), extended
/// across `lora_A`, `lora_B`, `F32`/`F16`/`BF16`, and CPU + GPU devices.
#[test]
fn peft_load_refuses_nonfinite_lora_weights() {
    let out = SMALL.h * SMALL.hd;
    for dev in [Device::Cpu, Device::Gpu] {
        let model = build(Kind::DenseF32, dev);
        let dir = TmpPath::dir("peft-load", &format!("nonfinite-lora-{dev:?}"));
        fs::write(
            dir.join(CONFIG),
            br#"{"peft_type":"LORA","r":1,"lora_alpha":1,"target_modules":["q_proj"],"layers_to_transform":[0]}"#,
        )
        .unwrap();

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let good_a = arr_with(SMALL.d, &[1, SMALL.d], 0, 0.25, dt, dev);
            let good_b = arr_with(out, &[out, 1], 0, 0.5, dt, dev);
            save_st(&dir, &[(Q_A, &good_a), (Q_B, &good_b)]);
            let loaded = LoraAdapter::load(&dir, &model)
                .unwrap_or_else(|e| panic!("finite control {dev:?} {dt:?} failed: {e}"));
            let q = loaded.get(0, Module::Q).unwrap();
            assert_eq!(bits(&q.a), bits(&good_a.astype(Dtype::F32)), "{dev:?} {dt:?}: A bits drifted");
            assert_eq!(bits(&q.b), bits(&good_b.astype(Dtype::F32)), "{dev:?} {dt:?}: B bits drifted");

            for val in NONFINITE {
                let bad_a = arr_with(SMALL.d, &[1, SMALL.d], SMALL.d - 1, val, dt, dev);
                save_st(&dir, &[(Q_A, &bad_a), (Q_B, &good_b)]);
                assert_format_nonfinite(
                    LoraAdapter::load(&dir, &model),
                    "q_proj.lora_A.weight",
                    &format!("lora_A {val} {dt:?} {dev:?}"),
                );

                let bad_b = arr_with(out, &[out, 1], out / 2, val, dt, dev);
                save_st(&dir, &[(Q_A, &good_a), (Q_B, &bad_b)]);
                assert_format_nonfinite(
                    LoraAdapter::load(&dir, &model),
                    "q_proj.lora_B.weight",
                    &format!("lora_B {val} {dt:?} {dev:?}"),
                );
            }
        }
    }
}

/// PEFT DoRA (`lora_magnitude_vector`) and `modules_to_save` refuse non-finite `F32`/`F16`/`BF16`
/// tensors on CPU and GPU, and `LoraAdapter::load_into` preserves any live attached adapter
/// (including installed `modules_to_save` base weights) and logits bit-for-bit on refusal.
#[test]
fn peft_dora_and_modules_to_save_refuse_nonfinite_and_preserve_live_model() {
    let out = SMALL.h * SMALL.hd;
    for dev in [Device::Cpu, Device::Gpu] {
        let mut model = build(Kind::DenseF32, dev);
        let base_logits = logits(&model, &TOKENS);
        let live_cfg = LoraConfig::default().with_norms();
        LoraAdapter::new(&model, live_cfg).unwrap().install_into(&mut model).unwrap();
        let mut live_ad = model.adapter.take().unwrap();
        let mut r = Rng::new(551);
        let live_p: Vec<Array> = live_ad
            .params()
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                if i % 2 == 1 || p.ndim() == 1 {
                    let v: Vec<f32> = (0..p.size())
                        .map(|_| if p.ndim() == 1 { 1.0 + r.uniform(-0.15, 0.15) } else { r.uniform(-0.1, 0.1) })
                        .collect();
                    Array::from_slice(&v, p.shape(), dev).unwrap()
                } else {
                    p
                }
            })
            .collect();
        live_ad.set_params_into(live_p, &mut model).unwrap();
        model.adapter = Some(live_ad);
        let live_logits = logits(&model, &TOKENS);
        assert_ne!(live_logits, base_logits, "live control adapter must alter logits");
        let live_params = param_bits(&model);
        let live_norm0 = bits(&model.layers[0].input_norm.weight);

        let dir = TmpPath::dir("peft-load", &format!("nonfinite-dora-mts-{dev:?}"));
        fs::write(
            dir.join(CONFIG),
            br#"{"peft_type":"LORA","r":1,"lora_alpha":2,"use_dora":true,"target_modules":["q_proj"],"layers_to_transform":[0],"modules_to_save":["model.layers.0.input_layernorm"]}"#,
        )
        .unwrap();

        let good_a = arr_with(SMALL.d, &[1, SMALL.d], 0, 0.25, Dtype::F32, dev);
        let good_b = arr_with(out, &[out, 1], 0, 0.125, Dtype::F32, dev);
        let good_mag = arr_with(out, &[out], 0, 1.0, Dtype::F32, dev);
        let good_norm = arr_with(SMALL.d, &[SMALL.d], 0, 1.0, Dtype::F32, dev);

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            for val in NONFINITE {
                let bad_mag = arr_with(out, &[out], 3, val, dt, dev);
                save_st(&dir, &[(Q_A, &good_a), (Q_B, &good_b), (Q_MAG, &bad_mag), (NORM0, &good_norm)]);
                assert_format_nonfinite(
                    LoraAdapter::load_into(&dir, &mut model),
                    "q_proj.lora_magnitude_vector",
                    &format!("dora mag {val} {dt:?} {dev:?}"),
                );
                assert_eq!(param_bits(&model), live_params, "params drifted after DoRA refusal");
                assert_eq!(bits(&model.layers[0].input_norm.weight), live_norm0, "norm0 drifted");
                assert_eq!(logits(&model, &TOKENS), live_logits, "logits drifted after DoRA refusal");

                let bad_norm = arr_with(SMALL.d, &[SMALL.d], 5, val, dt, dev);
                save_st(&dir, &[(Q_A, &good_a), (Q_B, &good_b), (Q_MAG, &good_mag), (NORM0, &bad_norm)]);
                assert_format_nonfinite(
                    LoraAdapter::load_into(&dir, &mut model),
                    "layers.0.input_layernorm.weight",
                    &format!("modules_to_save {val} {dt:?} {dev:?}"),
                );
                assert_eq!(param_bits(&model), live_params, "params drifted after saved refusal");
                assert_eq!(bits(&model.layers[0].input_norm.weight), live_norm0, "norm0 drifted");
                assert_eq!(logits(&model, &TOKENS), live_logits, "logits drifted after saved refusal");
            }
        }

        // Finite control succeeds and installs cleanly.
        save_st(&dir, &[(Q_A, &good_a), (Q_B, &good_b), (Q_MAG, &good_mag), (NORM0, &good_norm)]);
        LoraAdapter::load_into(&dir, &mut model).expect("finite DoRA + modules_to_save should load");
        assert_eq!(bits(&model.layers[0].input_norm.weight), bits(&good_norm));
    }
}

/// PEFT IA³ refuses non-finite `ia3_l` and `modules_to_save` (`NaN`, `±Inf`, `F32`/`F16`/`BF16`)
/// on CPU and GPU while preserving any live attached adapter and logits bit-for-bit on refusal.
#[test]
fn peft_ia3_refuses_nonfinite_and_preserves_live_model() {
    let k_out = SMALL.hkv * SMALL.hd;
    for dev in [Device::Cpu, Device::Gpu] {
        let mut model = build(Kind::DenseF32, dev);
        let base_logits = logits(&model, &TOKENS);
        let live_cfg = Ia3Config {
            target_modules: rustymetal::lora::Targets::Modules(vec!["k_proj".into()]),
            feedforward_modules: vec![],
            ..Ia3Config::default()
        };
        let mut live_ad = LoraAdapter::new_ia3(&model, live_cfg).unwrap();
        let scaled = Array::from_slice(&vec![1.5f32; k_out], &[k_out, 1], dev).unwrap();
        live_ad.set_params(vec![scaled.clone(), scaled]).unwrap();
        live_ad.install_into(&mut model).unwrap();
        let live_logits = logits(&model, &TOKENS);
        assert_ne!(live_logits, base_logits, "live IA3 control must alter logits");
        let live_params = param_bits(&model);

        let dir = TmpPath::dir("peft-load", &format!("nonfinite-ia3-{dev:?}"));
        fs::write(
            dir.join(CONFIG),
            br#"{"peft_type":"IA3","target_modules":["k_proj"],"feedforward_modules":[],"layers_to_transform":[0],"modules_to_save":["model.layers.0.input_layernorm"]}"#,
        )
        .unwrap();
        let good_l = arr_with(k_out, &[k_out, 1], 0, 1.0, Dtype::F32, dev);
        let good_norm = arr_with(SMALL.d, &[SMALL.d], 0, 1.0, Dtype::F32, dev);

        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            for val in NONFINITE {
                let bad_l = arr_with(k_out, &[k_out, 1], k_out - 1, val, dt, dev);
                save_st(&dir, &[(K_IA3, &bad_l), (NORM0, &good_norm)]);
                assert_format_nonfinite(
                    LoraAdapter::load_into(&dir, &mut model),
                    "k_proj.ia3_l",
                    &format!("ia3_l {val} {dt:?} {dev:?}"),
                );
                assert_eq!(param_bits(&model), live_params, "IA3 params drifted");
                assert_eq!(logits(&model, &TOKENS), live_logits, "IA3 logits drifted");

                let bad_norm = arr_with(SMALL.d, &[SMALL.d], 2, val, dt, dev);
                save_st(&dir, &[(K_IA3, &good_l), (NORM0, &bad_norm)]);
                assert_format_nonfinite(
                    LoraAdapter::load_into(&dir, &mut model),
                    "layers.0.input_layernorm.weight",
                    &format!("ia3 saved {val} {dt:?} {dev:?}"),
                );
                assert_eq!(param_bits(&model), live_params, "IA3 params drifted after saved refusal");
                assert_eq!(logits(&model, &TOKENS), live_logits, "IA3 logits drifted after saved refusal");
            }
        }

        // Finite IA3 control succeeds bit-identically.
        save_st(&dir, &[(K_IA3, &good_l), (NORM0, &good_norm)]);
        LoraAdapter::load_into(&dir, &mut model).expect("finite IA3 control should load");
        assert_eq!(bits(&model.adapter.as_ref().unwrap().params()[0]), bits(&good_l));
    }
}

/// MoE packed `switch_mlp` and unstacked per-expert `experts.N` paths refuse non-finite values
/// across both LoRA/DoRA (`io.rs`) and IA³ (`ia3.rs`).
#[test]
fn moe_switch_mlp_and_per_expert_refuse_nonfinite() {
    let dev = Device::Cpu;
    let model = tiny_moe_model(dev);
    let f = 64usize;

    // 1. Packed switch_mlp DoRA (corrupt lora_A and lora_magnitude_vector)
    let packed_dir = TmpPath::dir("peft-load", "nonfinite-moe-packed");
    let cfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        use_dora: true,
        target_modules: rustymetal::lora::Targets::Modules(vec!["switch_mlp.gate_proj".into()]),
        ..LoraConfig::default()
    };
    LoraAdapter::new(&model, cfg).unwrap().save(&packed_dir).unwrap();
    LoraAdapter::load(&packed_dir, &model).expect("finite packed MoE DoRA should load");

    let st = safetensors::SafeTensors::open(packed_dir.join(WEIGHTS), dev).unwrap();
    let base_tensors: Vec<(String, Array)> = st.names().map(|n| (n.to_string(), st.get(n).unwrap())).collect();
    for suffix in ["lora_A.weight", "lora_magnitude_vector"] {
        let mut mutated = base_tensors.clone();
        let entry = mutated.iter_mut().find(|(n, _)| n.ends_with(suffix)).unwrap();
        let shape = entry.1.shape().to_vec();
        entry.1 = arr_with(entry.1.size(), &shape, entry.1.size() - 1, f32::NAN, Dtype::F32, dev);
        let refs: Vec<(&str, &Array)> = mutated.iter().map(|(n, a)| (n.as_str(), a)).collect();
        save_st(&packed_dir, &refs);
        assert_format_nonfinite(
            LoraAdapter::load(&packed_dir, &model),
            suffix,
            &format!("packed MoE {suffix}"),
        );
    }

    // 2. Unstacked per-expert PEFT LoRA (corrupt expert 1 lora_B)
    let peft_dir = TmpPath::dir("peft-load", "nonfinite-moe-peft-experts");
    let cfg_lora = LoraConfig {
        r: 2,
        alpha: 4.0,
        target_modules: rustymetal::lora::Targets::Modules(vec!["switch_mlp.gate_proj".into()]),
        ..LoraConfig::default()
    };
    LoraAdapter::new(&model, cfg_lora).unwrap().save_peft(&peft_dir).unwrap();
    LoraAdapter::load(&peft_dir, &model).expect("finite unstacked MoE LoRA should load");
    let st2 = safetensors::SafeTensors::open(peft_dir.join(WEIGHTS), dev).unwrap();
    let mut exp_tensors: Vec<(String, Array)> = st2.names().map(|n| (n.to_string(), st2.get(n).unwrap())).collect();
    let b1 = exp_tensors.iter_mut().find(|(n, _)| n.contains("experts.1.gate_proj.lora_B.weight")).unwrap();
    b1.1 = arr_with(f * 2, &[f, 2], 7, f32::NEG_INFINITY, Dtype::F32, dev);
    let refs2: Vec<(&str, &Array)> = exp_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    save_st(&peft_dir, &refs2);
    assert_format_nonfinite(
        LoraAdapter::load(&peft_dir, &model),
        "switch_mlp.gate_proj.lora_B.weight",
        "unstacked MoE expert 1 lora_B",
    );

    // 3. MoE IA³ unstacked per-expert (corrupt expert 1 ia3_l)
    let ia3_dir = TmpPath::dir("peft-load", "nonfinite-moe-ia3");
    let ia3_cfg = Ia3Config {
        target_modules: rustymetal::lora::Targets::Modules(vec!["switch_mlp.gate_proj".into()]),
        feedforward_modules: vec![],
        ..Ia3Config::default()
    };
    LoraAdapter::new_ia3(&model, ia3_cfg).unwrap().save_peft(&ia3_dir).unwrap();
    LoraAdapter::load(&ia3_dir, &model).expect("finite unstacked MoE IA3 should load");
    let st3 = safetensors::SafeTensors::open(ia3_dir.join(WEIGHTS), dev).unwrap();
    let mut ia3_tensors: Vec<(String, Array)> = st3.names().map(|n| (n.to_string(), st3.get(n).unwrap())).collect();
    let e1 = ia3_tensors.iter_mut().find(|(n, _)| n.contains("experts.1.gate_proj.ia3_l")).unwrap();
    e1.1 = arr_with(f, &[f, 1], 11, f32::INFINITY, Dtype::F32, dev);
    let refs3: Vec<(&str, &Array)> = ia3_tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    save_st(&ia3_dir, &refs3);
    assert_format_nonfinite(
        LoraAdapter::load(&ia3_dir, &model),
        "switch_mlp.gate_proj.ia3_l",
        "unstacked MoE expert 1 ia3_l",
    );
}

/// Mixed-layout MoE IA³ checkpoints containing both packed `switch_mlp` and complete `experts.N`
/// `ia3_l` tensors must still refuse a non-finite packed tensor (leaving any live model state
/// bit-identical on `load_into`) while preserving per-expert precedence for all-finite mixed files.
#[test]
fn moe_ia3_mixed_layout_validates_overwritten_packed_tensor() {
    let (f, ne) = (64usize, 2usize);
    let packed_name = "base_model.model.model.layers.0.mlp.switch_mlp.gate_proj.ia3_l";
    let exp0_name = "base_model.model.model.layers.0.mlp.experts.0.gate_proj.ia3_l";
    let exp1_name = "base_model.model.model.layers.0.mlp.experts.1.gate_proj.ia3_l";

    for dev in [Device::Cpu, Device::Gpu] {
        let mut model = tiny_moe_model(dev);
        let base_logits = logits(&model, &TOKENS);
        let live_cfg = Ia3Config {
            target_modules: rustymetal::lora::Targets::Modules(vec!["switch_mlp.gate_proj".into()]),
            feedforward_modules: vec![],
            ..Ia3Config::default()
        };
        let mut live_ad = LoraAdapter::new_ia3(&model, live_cfg).unwrap();
        let live_w = Array::from_slice(&vec![1.75f32; ne * f], &[ne, f, 1], dev).unwrap();
        live_ad.set_params(vec![live_w]).unwrap();
        live_ad.install_into(&mut model).unwrap();
        let live_logits = logits(&model, &TOKENS);
        assert_ne!(live_logits, base_logits, "live MoE IA3 control must alter logits");
        let live_params = param_bits(&model);

        let dir = TmpPath::dir("peft-load", &format!("nonfinite-moe-ia3-mixed-{dev:?}"));
        fs::write(
            dir.join(CONFIG),
            br#"{"peft_type":"IA3","target_modules":["switch_mlp.gate_proj"],"feedforward_modules":[]}"#,
        )
        .unwrap();

        let exp0 = Array::from_slice(&vec![0.5f32; f], &[f, 1], dev).unwrap();
        let exp1 = Array::from_slice(&vec![0.75f32; f], &[f, 1], dev).unwrap();

        for val in NONFINITE {
            let bad_packed = arr_with(ne * f, &[ne, f, 1], f + 5, val, Dtype::F32, dev);
            save_st(&dir, &[(packed_name, &bad_packed), (exp0_name, &exp0), (exp1_name, &exp1)]);
            assert_format_nonfinite(
                LoraAdapter::load_into(&dir, &mut model),
                "switch_mlp.gate_proj.ia3_l",
                &format!("mixed MoE IA3 packed {val} {dev:?}"),
            );
            assert_eq!(param_bits(&model), live_params, "MoE IA3 params drifted after mixed refusal");
            assert_eq!(logits(&model, &TOKENS), live_logits, "MoE IA3 logits drifted after mixed refusal");
        }

        // Finite mixed-layout control succeeds and preserves per-expert precedence (0-ULP).
        let finite_packed = Array::from_slice(&vec![2.0f32; ne * f], &[ne, f, 1], dev).unwrap();
        save_st(&dir, &[(packed_name, &finite_packed), (exp0_name, &exp0), (exp1_name, &exp1)]);
        LoraAdapter::load_into(&dir, &mut model).expect("finite mixed-layout MoE IA3 should load");
        let mut expected_bits = vec![0.5f32.to_bits(); f];
        expected_bits.extend(vec![0.75f32.to_bits(); f]);
        assert_eq!(
            bits(&model.adapter.as_ref().unwrap().params()[0]),
            expected_bits,
            "finite mixed-layout MoE IA3 must preserve per-expert precedence"
        );
    }
}

fn gguf_tensor_f32(name: &str, dims: [u64; 2], idx: usize, val: f32) -> T {
    let n = (dims[0] * dims[1]) as usize;
    let mut vals = vec![0.25f32; n];
    vals[idx] = val;
    let data: Vec<u8> = vals.into_iter().flat_map(f32::to_le_bytes).collect();
    T { name: name.to_string(), ty: GgmlType::F32, dims: dims.to_vec(), data }
}

fn gguf_tensor_f16(name: &str, dims: [u64; 2], idx: usize, val: f32) -> T {
    let n = (dims[0] * dims[1]) as usize;
    let mut data = Vec::with_capacity(n * 2);
    for i in 0..n {
        let v = if i == idx { val } else { 0.25f32 };
        let bits = Dtype::F16.store(v) as u16;
        data.extend(bits.to_le_bytes());
    }
    T { name: name.to_string(), ty: GgmlType::F16, dims: dims.to_vec(), data }
}

/// GGUF LoRA refuses non-finite `lora_a`/`lora_b` (F32 & F16, CPU & GPU) and invalid
/// `adapter.lora.alpha` (`NaN`, `±Inf`, negative, overflow, subnormal), while preserving finite
/// controls and `alpha = None / 0.0 / -0.0 -> 1.0f32` (0-ULP).
#[test]
fn gguf_lora_refuses_nonfinite_weights_and_invalid_alpha() {
    let out = SMALL.h * SMALL.hd;
    let a_dims = [SMALL.d as u64, 2];
    let b_dims = [2, out as u64];
    let a_name = "blk.0.attn_q.weight.lora_a";
    let b_name = "blk.0.attn_q.weight.lora_b";

    for dev in [Device::Cpu, Device::Gpu] {
        let model = build(Kind::DenseF32, dev);
        let file = TmpPath::new("gguf-lora-nonfinite", &format!("adapter-{dev:?}.gguf"));
        let load = |alpha: Option<Md>, tensors: &[T]| {
            let mut md = vec![
                ("general.type", Md::Str("adapter".into())),
                ("adapter.type", Md::Str("lora".into())),
            ];
            if let Some(a) = alpha {
                md.push(("adapter.lora.alpha", a));
            }
            fs::write(&file, gguf_writer::build(&md, tensors, 32)).unwrap();
            LoraAdapter::load_gguf(&file, &model)
        };

        // Finite controls and None / ±0.0 -> 1.0f32 (0-ULP)
        for (alpha, want_scale) in [
            (None, 1.0f32),
            (Some(Md::F32(0.0)), 1.0f32),
            (Some(Md::F32(-0.0)), 1.0f32),
            (Some(Md::F64(0.0)), 1.0f32),
            (Some(Md::F32(3.0)), 1.5f32),
        ] {
            let ad = load(alpha, &[
                gguf_tensor_f32(a_name, a_dims, 0, 0.25),
                gguf_tensor_f32(b_name, b_dims, 0, 0.25),
            ])
            .expect("finite GGUF control should load");
            let q = ad.get(0, Module::Q).unwrap();
            assert_eq!(q.scale.to_bits(), want_scale.to_bits());
            assert_eq!(bits(&q.a), vec![0.25f32.to_bits(); 2 * SMALL.d]);
            assert_eq!(bits(&q.b), vec![0.25f32.to_bits(); 2 * out]);
        }

        // Invalid adapter.lora.alpha: NaN, +Inf, -Inf, negative, overflow, underflow/subnormal
        for (label, bad_alpha, expected) in [
            ("f32 NaN", Md::F32(f32::NAN), "non-finite"),
            ("f32 +Inf", Md::F32(f32::INFINITY), "non-finite"),
            ("f32 -Inf", Md::F32(f32::NEG_INFINITY), "non-finite"),
            ("f64 NaN", Md::F64(f64::NAN), "non-finite"),
            ("f64 +Inf", Md::F64(f64::INFINITY), "non-finite"),
            ("f64 -Inf", Md::F64(f64::NEG_INFINITY), "non-finite"),
            ("f32 negative", Md::F32(-1.0), "adapter.lora.alpha"),
            ("f64 negative", Md::F64(-0.5), "adapter.lora.alpha"),
            ("f64 overflow", Md::F64(1e100), "positive normal f32"),
            ("f64 subnormal", Md::F64(1e-40), "positive normal f32"),
            ("f32 min_pos / 2 subnormal", Md::F32(f32::MIN_POSITIVE), "positive normal f32"),
        ] {
            assert_format_contains(
                load(Some(bad_alpha), &[
                    gguf_tensor_f32(a_name, a_dims, 0, 0.25),
                    gguf_tensor_f32(b_name, b_dims, 0, 0.25),
                ]),
                expected,
                &format!("gguf alpha {label} {dev:?}"),
            );
        }

        // Non-finite lora_a and lora_b (F32 and F16)
        for val in NONFINITE {
            assert_format_nonfinite(
                load(Some(Md::F32(4.0)), &[
                    gguf_tensor_f32(a_name, a_dims, 13, val),
                    gguf_tensor_f32(b_name, b_dims, 0, 0.25),
                ]),
                "q_proj.lora_a",
                &format!("gguf f32 lora_a {val} {dev:?}"),
            );
            assert_format_nonfinite(
                load(Some(Md::F32(4.0)), &[
                    gguf_tensor_f32(a_name, a_dims, 0, 0.25),
                    gguf_tensor_f32(b_name, b_dims, 17, val),
                ]),
                "q_proj.lora_b",
                &format!("gguf f32 lora_b {val} {dev:?}"),
            );
            assert_format_nonfinite(
                load(Some(Md::F32(4.0)), &[
                    gguf_tensor_f16(a_name, a_dims, 5, val),
                    gguf_tensor_f16(b_name, b_dims, 0, 0.25),
                ]),
                "q_proj.lora_a",
                &format!("gguf f16 lora_a {val} {dev:?}"),
            );
            assert_format_nonfinite(
                load(Some(Md::F32(4.0)), &[
                    gguf_tensor_f16(a_name, a_dims, 0, 0.25),
                    gguf_tensor_f16(b_name, b_dims, 9, val),
                ]),
                "q_proj.lora_b",
                &format!("gguf f16 lora_b {val} {dev:?}"),
            );
        }
    }
}
