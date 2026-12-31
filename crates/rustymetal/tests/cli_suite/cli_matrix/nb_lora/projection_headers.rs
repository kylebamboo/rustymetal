use super::*;
use rustymetal::steer::bank::GGUF_NOTE;
use rustymetal::{Array, Device, safetensors};

pub(super) fn check(root: &Path, gguf_bank: &Path, out: &Path) {
    let hf = root.join("fused-phi");
    write_model(&hf, false);
    let config = fixture::MODEL_CONFIG
        .replace("Qwen3ForCausalLM", "Phi3ForCausalLM")
        .replace("\"qwen3\"", "\"phi3\"")
        .replace("\"num_key_value_heads\":2", "\"num_key_value_heads\":1");
    fs::write(hf.join("config.json"), &config).unwrap();
    let fused = Array::from_slice(&vec![0.0; D * D * 2], &[D * 2, D], Device::Cpu).unwrap();
    let mut tensors = Vec::new();
    for layer in 0..2 {
        for part in ["self_attn.qkv_proj", "mlp.gate_up_proj"] {
            tensors.push((format!("model.layers.{layer}.{part}.weight"), &fused));
        }
    }
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(name, a)| (name.as_str(), *a))
        .collect();
    safetensors::save(hf.join("model.safetensors"), &tensors, &[]).unwrap();
    let hf_bank = root.join("fused-bank.safetensors");
    make_bank(&hf_bank, &hf, &[(0, &[0, 1])], 4, false);

    let data = root.join("gguf-data.jsonl");
    fs::write(&data, "{\"prompt\":\"a\",\"response\":\"bcdef\"}\n").unwrap();
    let preflight = |target, model, bank| {
        [
            "lora-train",
            "--cpu",
            "--raw",
            "--preflight-only",
            "--null-basis",
            bank,
            "--targets",
            target,
            model,
            "--data",
            s(&data),
        ]
    };
    success(&preflight(TARGETS, s(&hf), s(&hf_bank)));
    check_packed_phi(root, &config, &data);

    let phi = root.join("phi.gguf");
    write_gguf(&phi, "phi3", false, false);
    assert!(!success(&preflight(TARGETS, s(&phi), s(gguf_bank))).contains(GGUF_NOTE));

    let gguf = root.join("headers.gguf");
    write_gguf(&gguf, "llama", true, false);
    let args = preflight("q_proj", s(&gguf), s(gguf_bank));
    assert!(!success(&args).contains(GGUF_NOTE));
    let mut merged = args.to_vec();
    merged.extend(["--save-merged", s(out)]);
    refused(
        &merged,
        "lora-train",
        "--save-merged requires a dense safetensors model directory",
    );

    let mut live = args.to_vec();
    live.remove(3);
    live.extend(["--out", s(out), "--steps=1", "--skip-preflight"]);
    assert!(success(&live).contains(GGUF_NOTE));

    let hadamard = root.join("hadamard.gguf");
    write_gguf(&hadamard, "llama", false, true);
    refused(
        &preflight("q_proj", s(&hadamard), s(gguf_bank)),
        "lora-train",
        "GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented",
    );
}

fn check_packed_phi(root: &Path, config: &str, data: &Path) {
    let parts = ["self_attn.qkv_proj", "mlp.gate_up_proj"];
    for (label, prefix) in [("plain", "model"), ("wrapped", "model.language_model")] {
        let model = root.join(format!("packed-phi-{label}"));
        write_model(&model, false);
        let mut overrides = String::new();
        for layer in 0..2 {
            for part in parts {
                overrides.push_str(&format!(
                    r#","{prefix}.layers.{layer}.{part}":{{"group_size":32,"bits":4}}"#
                ));
            }
        }
        // Use 4-bit overrides with an 8-bit global default to test per-module lookup.
        let config = config.trim_end_matches('}');
        let config = if label == "wrapped" {
            config.replace("Phi3ForCausalLM", "Phi3ForConditionalGeneration")
        } else {
            config.to_owned()
        };
        fs::write(
            model.join("config.json"),
            format!(r#"{config},"quantization":{{"group_size":32,"bits":8{overrides}}}}}"#),
        )
        .unwrap();
        let bank = root.join(format!("packed-bank-{label}.safetensors"));
        for (packed_width, scale_shape) in [
            (4, [D * 2, 1]),
            (8, [D * 2, 1]),
            (4, [D * 2, 2]),
            (4, [D, 1]),
        ] {
            let rows = D * 2;
            let w = Array::from_indices(
                &vec![0; rows * packed_width],
                &[rows, packed_width],
                Device::Cpu,
            )
            .unwrap();
            let scale = Array::from_slice(
                &vec![0.25; scale_shape.iter().product()],
                &scale_shape,
                Device::Cpu,
            )
            .unwrap();
            let bias = Array::from_slice(&vec![0.0; rows], &[rows, 1], Device::Cpu).unwrap();
            let mut tensors = Vec::new();
            for layer in 0..2 {
                for part in parts {
                    for (suffix, array) in [("weight", &w), ("scales", &scale), ("biases", &bias)] {
                        tensors.push((format!("{prefix}.layers.{layer}.{part}.{suffix}"), array));
                    }
                }
            }
            let tensors: Vec<_> = tensors
                .iter()
                .map(|(name, a)| (name.as_str(), *a))
                .collect();
            safetensors::save(model.join("model.safetensors"), &tensors, &[]).unwrap();
            make_bank(&bank, &model, &[(0, &[0, 1])], 4, false);
            let args = [
                "lora-train",
                "--cpu",
                "--raw",
                "--preflight-only",
                "--null-basis",
                s(&bank),
                "--targets",
                TARGETS,
                s(&model),
                "--data",
                s(data),
            ];
            if packed_width == 4 && scale_shape == [rows, 1] {
                success(&args);
            } else {
                refused(
                    &args,
                    "lora-train",
                    "target model.layers.0.self_attn.q_proj has no matching null-basis entry (residual-input trunk layers only in Slice 1)",
                );
            }
        }
    }
}

fn write_gguf(path: &Path, arch: &str, full: bool, hadamard: bool) {
    use rustymetal::gguf::{ArrayValue, GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    let mut metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        ),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(
                (33u8..97)
                    .map(|i| char::from(i).to_string())
                    .enumerate()
                    .map(|(i, tok)| {
                        if i < 26 {
                            char::from(b'a' + i as u8).to_string()
                        } else {
                            format!("tok{tok}")
                        }
                    })
                    .collect(),
            )),
        ),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(Vec::new())),
        ),
    ];
    for (k, v) in [
        ("block_count", 2),
        ("embedding_length", 32),
        ("feed_forward_length", 32),
        ("attention.head_count", 2),
    ] {
        metadata.push((format!("{arch}.{k}"), Value::U32(v)));
    }
    metadata.push((format!("{arch}.attention.head_count_kv"), Value::U32(1)));
    if hadamard {
        metadata.push(("prism.hadamard.version".into(), Value::U32(1)));
    }
    let mut specs = Vec::new();
    let mut put = |name: String, dims: &[usize]| {
        specs.push(TensorSpec {
            name,
            ty: GgmlType::F32,
            dims: dims.to_vec(),
        });
    };
    for i in 0..2 {
        if arch == "phi3" {
            put(format!("blk.{i}.attn_qkv.weight"), &[D, D * 2]);
            put(format!("blk.{i}.ffn_up.weight"), &[D, D * 2]);
        } else {
            put(format!("blk.{i}.attn_q.weight"), &[D, D]);
        }
        if full {
            for part in ["attn_k", "attn_v"] {
                put(format!("blk.{i}.{part}.weight"), &[D, D / 2]);
            }
            for part in ["attn_output", "ffn_gate", "ffn_up", "ffn_down"] {
                put(format!("blk.{i}.{part}.weight"), &[D, D]);
            }
            for part in ["attn_norm", "ffn_norm"] {
                put(format!("blk.{i}.{part}.weight"), &[D]);
            }
        }
    }
    if full {
        put("token_embd.weight".into(), &[D, 64]);
        put("output_norm.weight".into(), &[D]);
    }
    let counts: Vec<usize> = specs.iter().map(|s| s.dims.iter().product()).collect();
    let mut writer = GgufWriter::new(fs::File::create(path).unwrap(), &metadata, specs).unwrap();
    for n in counts {
        let values = vec![0.25_f32; n];
        let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
        writer.write_tensor(&bytes).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn nb_lora_header_rejects_hadamard_metadata() {
    let root = TmpPath::dir("nb_lora_hadamard", "header");
    let gguf = root.join("hadamard.gguf");
    write_gguf(&gguf, "llama", false, true);
    let plan = rustymetal::gguf::GgufHeaderPlan::read(&gguf, &Default::default()).unwrap();
    let err = rustymetal::lora::null_basis::NullBasisHeaders::from_gguf(&plan)
        .err()
        .unwrap();
    assert!(err.to_string().contains("Hadamard-folded weights"));
}

#[test]
fn nb_lora_stacked_projection_ignores_nvfp4_companions() {
    use rustymetal::gguf::{ArrayValue, GgmlType, GgufHeaderPlan, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    use rustymetal::lora::LoraConfig;
    use rustymetal::lora::null_basis::{NullBasisHeaders, NullBasisMode, NullBasisPlan};
    use rustymetal::steer::bank::BankSnapshot;

    let root = TmpPath::dir("nb_lora_nvfp4", "header");
    let gguf = root.join("hybrid.gguf");
    let mut metadata: Vec<_> = [
        ("block_count", 1),
        ("embedding_length", 64),
        ("feed_forward_length", 64),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("vocab_size", 64),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 16),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("ssm.inner_size", 32),
    ]
    .into_iter()
    .map(|(k, v)| (format!("qwen35.{k}"), Value::U32(v)))
    .collect();
    metadata.extend([
        (
            "general.architecture".into(),
            Value::String("qwen35".into()),
        ),
        (
            "qwen35.attention.recurrent_layers".into(),
            Value::Array(ArrayValue::Bool(vec![true])),
        ),
        (
            "qwen35.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-6),
        ),
    ]);
    let spec = |name: &str, ty, dims: &[usize]| TensorSpec {
        name: name.into(),
        ty,
        dims: dims.to_vec(),
    };
    let specs = vec![
        spec("blk.0.ssm_a", GgmlType::F32, &[2]),
        spec("blk.0.attn_qkv_gate.weight", GgmlType::NVFP4, &[64, 96]),
        spec("blk.0.attn_qkv_gate.scale", GgmlType::F32, &[1]),
        spec("blk.0.attn_qkv_gate.input_scale", GgmlType::F32, &[1]),
        spec("blk.0.ssm_beta_alpha.bias", GgmlType::F32, &[4]),
    ];
    let lengths: Vec<_> = specs.iter().map(|t| t.nbytes().unwrap()).collect();
    let mut writer = GgufWriter::new(fs::File::create(&gguf).unwrap(), &metadata, specs).unwrap();
    for len in lengths {
        writer.write_tensor(&vec![0; len]).unwrap();
    }
    writer.finish().unwrap();

    let plan = GgufHeaderPlan::read(&gguf, &Default::default()).unwrap();
    let headers = NullBasisHeaders::from_gguf(&plan).unwrap();
    let mut column = [0.0; 64];
    column[48] = 1.0;
    let col = Array::from_slice(&column, &[64, 1], Device::Cpu).unwrap();
    let bank = root.join("bank.safetensors");
    safetensors::save(
        &bank,
        &[("subspace.0.layer.0.U", &col)],
        &[
            ("rustymetal.format", "rmx-subspace-bank-v1"),
            ("w0_sha256", &"0".repeat(64)),
            ("hidden_size", "64"),
            ("hook_point", "trunk_layers"),
            (
                "subspaces",
                r#"[{"id":0,"name":"stack","rank":1,"layers":[0],"ortho_err_f64":0.0}]"#,
            ),
        ],
    )
    .unwrap();
    let bank = BankSnapshot::open(&bank, None, 64, 1).unwrap();
    let config = LoraConfig {
        target_modules: LoraConfig::parse_targets("in_proj_qkv,in_proj_z").unwrap(),
        ..LoraConfig::default()
    };
    let plan =
        NullBasisPlan::from_headers(&headers, &config, &bank, 0, NullBasisMode::Direct).unwrap();
    assert_eq!(plan.trainable_elements(), (config.r * (2 + 64 + 32)) as u64);
}
