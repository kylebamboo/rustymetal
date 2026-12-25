//! Tier 0 adapter I/O, tapped forward, and checkpoint boundaries.

use super::tier0_unlocks::{
    assert_checkpoint_parity, gguf_f32_bytes, perturb_adapter, rand_vec, write_gguf_file,
};
use super::{
    Array, Device, Error, LlamaModel, LoraAdapter, LoraConfig, Module, Rng, Targets, TmpPath,
    base_cache, bits,
};
use rustymetal::abliterate::check_rank1_lora_supported;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::lora::{CONFIG_FILE, Ia3Config, TrainShape, completion_mask, estimate_memory_for};
use rustymetal::nn::ArchId;
use rustymetal::{ExecMode, MatmulImpl, Result};
use std::fs;
use std::path::{Path, PathBuf};

const TOKENS: [u32; 7] = [3, 11, 27, 5, 19, 8, 22];

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load(path: &Path) -> LlamaModel {
    Gguf::open(path, Device::Cpu).unwrap().load_model().unwrap()
}

fn refusal<T>(result: Result<T>, diagnostic: &str) {
    let err = result
        .err()
        .expect("invalid adapter/training input was accepted");
    assert!(
        matches!(
            &err,
            Error::Format(_) | Error::InvalidArgument(_) | Error::Unsupported(_)
        ) && err.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {err:?}",
    );
}

fn param_bits(model: &LlamaModel) -> Vec<Vec<u32>> {
    model
        .adapter
        .as_ref()
        .unwrap()
        .params()
        .iter()
        .map(bits)
        .collect()
}

fn hidden_bits(model: &LlamaModel) -> Vec<u32> {
    bits(&model.hidden_states(&TOKENS).unwrap())
}

fn q_config() -> LoraConfig {
    LoraConfig {
        r: 2,
        alpha: 4.0,
        seed: 0xCA25,
        target_modules: Targets::Modules(vec!["q_proj".into()]),
        layers_to_transform: Some(vec![0]),
        ..LoraConfig::default()
    }
}

#[test]
fn minicpm_peft_rank_and_targets_cannot_replace_a_live_gated_adapter() {
    let dir = TmpPath::dir("tier0-minicpm-peft", "adapter");
    let path = fixture("minicpm5_tiny/model.gguf");
    let mut model = load(&path);
    assert_eq!(model.arch_id(), ArchId::MiniCpm5);
    let bare = hidden_bits(&model);
    LoraAdapter::new(&model, q_config())
        .unwrap()
        .install_into(&mut model)
        .unwrap();
    perturb_adapter(&mut model, 17, 0.125);

    let before = hidden_bits(&model);
    assert_ne!(before, bare);
    let params = param_bits(&model);
    let live = model.adapter.as_ref().unwrap();
    let width = model.config.num_heads * model.config.head_dim;
    assert_eq!(live.get(0, Module::Q).unwrap().b.shape(), &[2 * width, 2]);
    live.save(&dir).unwrap();
    let config_path = dir.join(CONFIG_FILE);
    let original = rustymetal::json::parse(&fs::read_to_string(&config_path).unwrap())
        .unwrap()
        .to_json();
    for (from, to, diagnostic) in [
        (r#""r":2"#, r#""r":3"#, "(r = 3)"),
        (r#""q_proj""#, r#""k_proj""#, "not in target_modules"),
        (
            r#""lora_alpha":4"#,
            r#""lora_alpha":1e100"#,
            "positive normal f32",
        ),
    ] {
        let damaged = original.replace(from, to);
        assert_ne!(damaged, original, "fixture did not contain {from}");
        fs::write(&config_path, damaged).unwrap();
        refusal(LoraAdapter::load_into(&dir, &mut model), diagnostic);
        assert_eq!(param_bits(&model), params);
        assert_eq!(hidden_bits(&model), before);
    }
    fs::write(config_path, original).unwrap();
    LoraAdapter::load_into(&dir, &mut model).unwrap();
    assert_eq!(param_bits(&model), params);
    assert_eq!(hidden_bits(&model), before);
    let adapter = model.adapter.as_ref().unwrap().clone();
    refusal(
        adapter.merge_into(&mut model, None),
        "MiniCPM 5 GGUF gated-attention",
    );
    assert_eq!(hidden_bits(&model), before);
}

#[test]
fn minicpm_lora_gguf_requires_full_query_width_and_complete_payload() {
    let root = TmpPath::dir("tier0-gguf-lora", "models");
    let path = root.join("adapter.gguf");
    let mut model = load(&fixture("minicpm5_tiny/model.gguf"));
    let d = model.config.hidden_size;
    let q = model.config.num_heads * model.config.head_dim;
    let md = [
        (
            "general.architecture".into(),
            Value::String("minicpm5_moe".into()),
        ),
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("lora".into())),
        ("adapter.lora.alpha".into(), Value::F32(4.0)),
    ];
    let a_name = "blk.0.attn_q.weight.lora_a";
    let b_name = "blk.0.attn_q.weight.lora_b";
    let pair = |out| {
        [
            (
                a_name.into(),
                GgmlType::F32,
                vec![2, d],
                gguf_f32_bytes(&vec![0.125; 2 * d]),
            ),
            (
                b_name.into(),
                GgmlType::F32,
                vec![out, 2],
                gguf_f32_bytes(&vec![0.25; out * 2]),
            ),
        ]
    };
    write_gguf_file(&path, &md, &pair(q));
    refusal(LoraAdapter::load_gguf(&path, &model), "do not fit");
    write_gguf_file(&path, &md, &pair(2 * q));
    let bytes = fs::read(&path).unwrap();
    let gguf = Gguf::open(&path, Device::Cpu).unwrap();
    let header = gguf.header();
    let b = header.tensors.iter().find(|t| t.name == b_name).unwrap();
    let b_end = header.data_start + b.offset + b.nbytes;
    drop(gguf);
    for cut in [7, b_end - 1] {
        fs::write(&path, &bytes[..cut]).unwrap();
        refusal(
            LoraAdapter::load_gguf(&path, &model),
            if cut == 7 {
                "version: needs 4 bytes"
            } else {
                b_name
            },
        );
    }
    fs::write(&path, bytes).unwrap();
    let adapter = LoraAdapter::load_gguf(&path, &model).unwrap();
    let query = adapter.get(0, Module::Q).unwrap();
    assert_eq!(query.b.shape(), &[2 * q, 2]);
    assert_eq!(query.scale.to_bits(), 2.0_f32.to_bits());
    let saved = root.join("peft");
    adapter.save_peft(&saved).unwrap();
    let bare = hidden_bits(&model);
    LoraAdapter::load_into(&saved, &mut model).unwrap();
    assert_ne!(hidden_bits(&model), bare);
    assert_eq!(
        param_bits(&model),
        adapter.params().iter().map(bits).collect::<Vec<_>>()
    );
}

// Two small MoE GGUFs with the same dense geometry and distinct layer layouts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Layout {
    Llama4,
    GptOss,
    GptOssQ8,
}

fn write_moe_fixture(path: &Path, layout: Layout) {
    let llama = layout == Layout::Llama4;
    let arch = if llama { "llama4" } else { "gpt-oss" };
    let (d, heads, kv, hd, v, e, f) = (32, 4, 2, 8, 48, 4, 32);
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(
                (0..v).map(|i| format!("t{i}")).collect(),
            )),
        ),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        ),
        (format!("{arch}.rope.freq_base"), Value::F32(150_000.0)),
    ];
    for (field, value) in [
        ("block_count", 2),
        ("context_length", 128),
        ("embedding_length", d),
        ("vocab_size", v),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", hd),
        ("attention.value_length", hd),
        ("attention.sliding_window", 4),
        ("expert_count", e),
        ("expert_used_count", 2),
        ("feed_forward_length", f),
        ("expert_feed_forward_length", f),
    ] {
        md.push((format!("{arch}.{field}"), Value::U32(value as u32)));
    }
    if llama {
        md.extend([
            ("llama4.interleave_moe_layer_step".into(), Value::U32(2)),
            ("llama4.rope.dimension_count".into(), Value::U32(hd as u32)),
            (
                "llama4.attention.temperature_floor_scale".into(),
                Value::U32(4),
            ),
            ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ]);
    }
    let mut rng = Rng::new(0xD35A_9903);
    let mut tensors = Vec::new();
    let mut push = |name: String, shape: &[usize], center| {
        let vals = rand_vec(&mut rng, shape.iter().product(), 0.22, center);
        tensors.push((name, GgmlType::F32, shape.to_vec(), gguf_f32_bytes(&vals)));
    };
    push("token_embd.weight".into(), &[v, d], 0.0);
    push("output_norm.weight".into(), &[d], 1.0);
    push("output.weight".into(), &[v, d], 0.0);
    for i in 0..2 {
        let p = |name| format!("blk.{i}.{name}");
        push(p("attn_norm.weight"), &[d], 1.0);
        for (name, out) in [
            ("attn_q", d),
            ("attn_k", kv * hd),
            ("attn_v", kv * hd),
            ("attn_output", d),
        ] {
            push(format!("blk.{i}.{name}.weight"), &[out, d], 0.0);
            if !llama {
                push(format!("blk.{i}.{name}.bias"), &[out], 0.0);
            }
        }
        if llama {
            push(p("ffn_norm.weight"), &[d], 1.0);
        } else {
            push(p("post_attention_norm.weight"), &[d], 1.0);
            push(p("attn_sinks.weight"), &[heads], 0.3);
            push(p("ffn_gate_inp.bias"), &[e], 0.0);
        }
        if !llama || i == 1 {
            push(p("ffn_gate_inp.weight"), &[e, d], 0.0);
        }
        for (part, input, output) in [("gate", d, f), ("up", d, f), ("down", f, d)] {
            if llama && i == 0 {
                push(format!("blk.{i}.ffn_{part}.weight"), &[output, input], 0.0);
            } else {
                push(
                    format!("blk.{i}.ffn_{part}_exps.weight"),
                    &[e, output, input],
                    0.0,
                );
                if llama {
                    push(
                        format!("blk.{i}.ffn_{part}_shexp.weight"),
                        &[output, input],
                        0.0,
                    );
                } else {
                    push(format!("blk.{i}.ffn_{part}_exps.bias"), &[e, output], 0.0);
                }
            }
        }
    }
    if layout == Layout::GptOssQ8 {
        for (name, ty, _, data) in &mut tensors {
            if name.ends_with("_exps.weight") {
                let (words, remainder) = data.as_chunks::<4>();
                assert!(remainder.is_empty(), "F32 tensor {name} has a partial word");
                let vals: Vec<_> = words.iter().copied().map(f32::from_le_bytes).collect();
                *data =
                    reference::gguf_quant::quantize(reference::gguf::GgufFormat::Q8_0, &vals, None)
                        .unwrap();
                *ty = GgmlType::Q8_0;
            }
        }
    }
    write_gguf_file(path, &md, &tensors);
}

#[test]
fn mixed_moe_peft_load_install_and_inspect_refuse_mismatched_layouts() {
    let root = TmpPath::dir("tier0-mixed-moe", "models");
    let llama = root.join("llama.gguf");
    let oss = root.join("oss.gguf");
    write_moe_fixture(&llama, Layout::Llama4);
    write_moe_fixture(&oss, Layout::GptOss);
    let source = load(&oss);
    let mut dest = load(&llama);
    assert_eq!(
        (source.arch_id(), dest.arch_id()),
        (ArchId::GptOss, ArchId::Llama4)
    );
    let config = LoraConfig {
        target_modules: Targets::Modules(vec!["switch_mlp.down_proj".into()]),
        layers_to_transform: Some(vec![0]),
        ..q_config()
    };
    let foreign = LoraAdapter::new(&source, config.clone()).unwrap();
    let export = root.join("foreign");
    foreign.save(&export).unwrap();
    let shape = TrainShape {
        seq_len: 7,
        batch: 2,
        is_dpo: false,
    };
    let estimate = estimate_memory_for(&source, &config, 1, shape).unwrap();
    assert_eq!(estimate.lora_param_elements, 4 * 2 * (32 + 32));
    refusal(
        estimate_memory_for(&dest, &config, 1, shape),
        "configuration adapts no layer",
    );
    LoraAdapter::new(&dest, q_config())
        .unwrap()
        .install_into(&mut dest)
        .unwrap();
    perturb_adapter(&mut dest, 18, 0.125);
    let params = param_bits(&dest);
    let logits = hidden_bits(&dest);
    refusal(
        foreign.install_into(&mut dest),
        "adapter A [4, 2, 32], B [4, 32, 2] do not fit A [2, 32], B [32, 2]",
    );
    refusal(
        LoraAdapter::load_into(&export, &mut dest),
        "configuration adapts no layer",
    );
    refusal(LoraAdapter::merge_attached(&mut dest, None), "Llama 4 GGUF");
    assert_eq!(param_bits(&dest), params);
    assert_eq!(hidden_bits(&dest), logits);

    // A checkpoint interval beyond the stack must behave like a single full checkpoint.
    let mask = completion_mask(1, TOKENS.len());
    let full = dest.layers.len();
    assert_checkpoint_parity(
        &mut dest,
        &TOKENS,
        &mask,
        &[full, full + 1],
        "Llama 4 PEFT interval clamp",
    );
}

#[test]
fn gpt_oss_active_ia3_exact_taps_preserve_order_and_invalid_tap_keeps_cache() {
    let root = TmpPath::dir("tier0-oss-tap", "models");
    let path = root.join("oss.gguf");
    write_moe_fixture(&path, Layout::GptOss);
    let mut model = load(&path);
    let tokens = &TOKENS[..5];
    let bare = bits(&model.hidden_states(tokens).unwrap());
    let config = Ia3Config {
        target_modules: Targets::Modules(vec!["o_proj".into()]),
        feedforward_modules: vec!["o_proj".into()],
        ..Ia3Config::default()
    };
    LoraAdapter::new_ia3(&model, config)
        .unwrap()
        .install_into(&mut model)
        .unwrap();
    perturb_adapter(&mut model, 19, 0.25);

    let expected = model.hidden_states_at_exact(tokens, &[0, 1]).unwrap();
    assert_ne!(bits(&expected[1]), bare);
    model.exec_mode = ExecMode::Fast;
    model.matmul_impl = MatmulImpl::Fast;
    let reordered = model.hidden_states_at_exact(tokens, &[1, 0, 1]).unwrap();
    assert_eq!(
        reordered.iter().map(bits).collect::<Vec<_>>(),
        [bits(&expected[1]), bits(&expected[0]), bits(&expected[1])]
    );
    refusal(
        model.hidden_states_at_exact(tokens, &[2]),
        "layer 2 out of range",
    );
    refusal(
        check_rank1_lora_supported(&model),
        "not supported on gpt-oss",
    );

    model.exec_mode = ExecMode::Exact;
    let mut tapped = base_cache(&model);
    let mut control = base_cache(&model);
    let _ = model.forward(&tokens[..3], &mut tapped, false).unwrap();
    let _ = model.forward(&tokens[..3], &mut control, false).unwrap();
    refusal(
        model.forward_tapped(&tokens[3..], &mut tapped, false, 2),
        "tap_layer 2 out of range",
    );
    assert_eq!(tapped.len(), 3);
    let (actual, residual) = model
        .forward_tapped(&tokens[3..], &mut tapped, true, 0)
        .unwrap();
    let logits = model.forward(&tokens[3..], &mut control, true).unwrap();
    assert_eq!(bits(&actual), bits(&logits));
    assert_eq!(
        bits(&residual),
        bits(&expected[0].try_slice(0, 4, 5).unwrap())
    );
    assert_eq!(tapped.len(), 5);
    let (next_tapped, next_control) = (
        model.forward(&[TOKENS[5]], &mut tapped, true).unwrap(),
        model.forward(&[TOKENS[5]], &mut control, true).unwrap(),
    );
    assert_eq!(bits(&next_tapped), bits(&next_control));
}

#[test]
fn nanbeige_asymmetric_dpo_batch_matches_checkpoint_crossing_loop_boundary() {
    let path = fixture("nanbeige_tiny/model.gguf");
    let mut model = load(&path);
    assert_eq!(model.arch_id(), ArchId::Nanbeige);
    assert!(model.config.num_layers > model.layers.len());
    let config = LoraConfig {
        dropout: 0.25,
        ..q_config()
    };
    let start = |interval| {
        let mut m = load(&path);
        m.checkpoint_every = interval;
        LoraAdapter::new(&m, config.clone())
            .unwrap()
            .install_into(&mut m)
            .unwrap();
        perturb_adapter(&mut m, 20, 0.125);
        let trainer = DpoTrainer::new(&m, DpoConfig::dpo(0.1), 0.01, 0.0).unwrap();
        (m, trainer)
    };
    let batch = PreferenceBatch::new(
        vec![
            PreferencePair::new(2, vec![3, 11, 27, 5, 19], vec![3, 11, 21]).unwrap(),
            PreferencePair::new(1, vec![6, 14], vec![6, 12, 2, 7, 10, 9]).unwrap(),
        ],
        0,
    )
    .unwrap();
    let (mut bare, mut baseline) = start(0);
    let (mut checkpointed, mut checkpoint) = start(model.layers.len() + 1);
    let initial = param_bits(&bare);
    let a = baseline.step_batch(&mut bare, &batch).unwrap();
    let b = checkpoint.step_batch(&mut checkpointed, &batch).unwrap();
    assert!(a.grad_norm > 0.0);
    assert_ne!(param_bits(&bare), initial);
    assert_eq!(
        (a.loss.to_bits(), a.grad_norm.to_bits()),
        (b.loss.to_bits(), b.grad_norm.to_bits())
    );
    assert_eq!(param_bits(&bare), param_bits(&checkpointed));

    refusal(check_rank1_lora_supported(&model), "looped shared layers");
    LoraAdapter::new(&model, config)
        .unwrap()
        .install_into(&mut model)
        .unwrap();
    let before = param_bits(&model);
    let refs = |values: &[f32]| Array::from_slice(values, &[values.len()], Device::Cpu).unwrap();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        refusal(
            DpoTrainer::new(&model, DpoConfig::dpo(0.1), 0.01, 0.0)
                .unwrap()
                .with_ref_cache(refs(&[1.0, bad]), refs(&[1.0, 2.0])),
            "non-finite value",
        );
    }
    let mut cached = DpoTrainer::new(&model, DpoConfig::dpo(0.1), 0.01, 0.0)
        .unwrap()
        .with_ref_cache(refs(&[1.0, 2.0]), refs(&[2.0, 3.0]))
        .unwrap();
    refusal(
        cached.step_batch(&mut model, &batch),
        "use step_batch_indexed",
    );
    assert_eq!(param_bits(&model), before);
}

#[test]
fn minicpm_dora_bad_late_norm_preserves_earlier_module_parameters() {
    let model = load(&fixture("minicpm5_tiny/model.gguf"));
    let mut adapter = LoraAdapter::new(
        &model,
        LoraConfig {
            use_dora: true,
            target_modules: Targets::Modules(vec!["q_proj".into(), "o_proj".into()]),
            ..q_config()
        },
    )
    .unwrap();
    let fixed = adapter.params();
    assert_eq!(fixed.len(), 6);
    let before: Vec<_> = fixed.iter().map(bits).collect();
    let constant =
        |a: &Array, v| Array::from_slice(&vec![v; a.size()], a.shape(), Device::Cpu).unwrap();
    for bad in [f32::NAN, f32::INFINITY] {
        let mut update = fixed.clone();
        update[1] = constant(&fixed[1], 0.125);
        update[4] = constant(&fixed[4], bad);
        refusal(adapter.set_params(update), "expected finite >= 0");
        assert_eq!(
            adapter.params().iter().map(bits).collect::<Vec<_>>(),
            before
        );
    }
    let mut good = fixed.clone();
    good[1] = constant(&fixed[1], 0.125);
    good[4] = constant(&fixed[4], -0.125);
    adapter.set_params(good.clone()).unwrap();
    assert_eq!(
        adapter.params().iter().map(bits).collect::<Vec<_>>(),
        good.iter().map(bits).collect::<Vec<_>>()
    );
}

#[test]
fn rank1_export_checks_width_and_direction_before_creating_adapter() {
    use rustymetal::abliterate::{
        DirectionBundle, DirectionConfig, DirectionFit, LayerDirection, Rank1LoraConfig,
        to_rank1_lora,
    };

    let model = load(&fixture("minicpm5_tiny/model.gguf"));
    let d = model.config.hidden_size;
    let cfg = Rank1LoraConfig::default_for(model.layers.len());
    let mut dir = vec![0.0; d];
    dir[0] = 1.0;
    let mut bundle = DirectionBundle {
        hidden_size: d,
        layers: vec![LayerDirection {
            layer: 0,
            fit: DirectionFit {
                d,
                rank: 1,
                n_harmful: 2,
                n_harmless: 2,
                config: DirectionConfig::default(),
                dir: dir.clone(),
                basis: dir,
                raw_norm: 1.0,
                harmless_cosine: 0.0,
                cohens_d: 1.0,
                mean_proj_harmful: 1.0,
                mean_proj_harmless: 0.0,
            },
        }],
    };
    let baseline = hidden_bits(&model);
    refusal(
        to_rank1_lora(
            &model,
            &bundle,
            &Rank1LoraConfig {
                alpha: f32::NAN,
                ..cfg
            },
        ),
        "alpha must be finite",
    );
    bundle.hidden_size += 1;
    refusal(to_rank1_lora(&model, &bundle, &cfg), "!= model hidden_size");
    bundle.hidden_size = d;
    bundle.layers[0].fit.basis[0] = f64::INFINITY;
    refusal(
        to_rank1_lora(&model, &bundle, &cfg),
        "direction contains non-finite values",
    );
    bundle.layers[0].fit.basis[0] = 1.0;
    let adapter = to_rank1_lora(&model, &bundle, &cfg).unwrap();
    let o = adapter.get(0, Module::O).unwrap();
    assert_eq!(o.b.shape(), &[d, 1]);
    let mut expected = vec![(-0.0_f32).to_bits(); d];
    expected[0] = (-1.0_f32).to_bits();
    assert_eq!(bits(&o.b), expected);
    assert_eq!(hidden_bits(&model), baseline);
}

#[test]
fn gpt_oss_routed_down_adapter_disables_only_its_t1_fusion() {
    let root = TmpPath::dir("tier0-oss-fusion", "models");
    let path = root.join("oss-q8.gguf");
    write_moe_fixture(&path, Layout::GptOssQ8);
    let mut model = Gguf::open(&path, Device::Gpu)
        .unwrap()
        .load_model()
        .unwrap();
    let tokens = &TOKENS[..2];
    model.exec_mode = ExecMode::Fast;
    model.matmul_impl = MatmulImpl::Fast;
    let counts = |model: &LlamaModel| {
        let hidden = model.hidden_states(tokens).unwrap();
        let stats = rustymetal::graph_stats(&[&hidden]);
        let count = |name| {
            stats
                .iter()
                .find(|(op, _)| op == name)
                .map_or(0, |(_, n)| *n)
        };
        (
            count("FastGatherGgufSwiGluOai"),
            count("FastGatherGgufMatmulBias"),
        )
    };
    assert_eq!(counts(&model), (2, 2));
    let config = LoraConfig {
        target_modules: Targets::Modules(vec!["switch_mlp.down_proj".into()]),
        ..q_config()
    };
    LoraAdapter::new(&model, config)
        .unwrap()
        .install_into(&mut model)
        .unwrap();
    perturb_adapter(&mut model, 21, 0.125);
    assert_eq!(counts(&model), (2, 1));
    model.exec_mode = ExecMode::Exact;
    assert_eq!(counts(&model), (0, 0));
}
