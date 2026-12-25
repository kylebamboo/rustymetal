use super::{
    Array, Device, Error, Kind, L, LoraAdapter, LoraConfig, Module, SMALL, TOKENS, TmpPath, bits,
    build, logits, randomise_b, safetensors,
};
use std::fs;

use super::gguf_writer::{self, Md, T};

const CONFIG: &str = "adapter_config.json";
const WEIGHTS: &str = "adapter_model.safetensors";
const Q_A: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
const Q_B: &str = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";
const Q_ONLY: &str = r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":["q_proj"],"layers_to_transform":[0]}"#;

fn refusal<T>(result: rustymetal::Result<T>, expected: &str) {
    let error = result.err().expect("invalid adapter was accepted");
    assert!(
        matches!(
            &error,
            Error::Format(_) | Error::InvalidArgument(_) | Error::Unsupported(_) | Error::Io(_)
        ) && error.to_string().contains(expected),
        "expected {expected:?}, got {error:?}"
    );
}

#[test]
fn peft_config_is_checked_before_opening_weights() {
    let model = build(Kind::DenseF32, Device::Cpu);
    let dir = TmpPath::dir("peft-load", "config");
    refusal(LoraAdapter::load(&dir, &model), CONFIG);
    fs::write(dir.join(CONFIG), b"{").unwrap();
    assert!(matches!(
        LoraAdapter::load(&dir, &model),
        Err(Error::Format(_))
    ));
    for (field, value, expected) in [
        (r#""r":2"#, r#""r":0"#, "positive normal f32"),
        (
            r#""r":2"#,
            r#""r":18446744073709551616"#,
            "r must be a non-negative integer",
        ),
        (
            r#""lora_alpha":4"#,
            r#""lora_alpha":1e999"#,
            "lora_alpha must be a number",
        ),
        (
            r#""lora_alpha":4"#,
            r#""lora_alpha":1e100"#,
            "positive normal f32",
        ),
        (r#""LORA""#, r#""LOHA""#, "peft_type"),
        (r#"["q_proj"]"#, "[]", "target_modules"),
        (
            r#"["q_proj"]"#,
            r#"["unknown_proj"]"#,
            "matches no projection",
        ),
    ] {
        fs::write(dir.join(CONFIG), Q_ONLY.replace(field, value)).unwrap();
        refusal(LoraAdapter::load(&dir, &model), expected);
    }

    fs::write(
        dir.join(CONFIG),
        br#"{"peft_type":"IA3","target_modules":["k_proj"],"feedforward_modules":["down_proj"]}"#,
    )
    .unwrap();
    refusal(LoraAdapter::load(&dir, &model), "subset of target_modules");
    fs::write(dir.join(CONFIG), Q_ONLY).unwrap();
    refusal(LoraAdapter::load(&dir, &model), WEIGHTS);
}

#[test]
fn peft_load_into_refusals_preserve_attached_adapter_bits() {
    let mut model = build(Kind::DenseF32, Device::Cpu);
    let base = logits(&model, &TOKENS);
    model.adapter = Some(LoraAdapter::new(&model, LoraConfig::default()).unwrap());
    randomise_b(&mut model, 991, 0.125);
    let live = logits(&model, &TOKENS);
    assert_ne!(base, live, "control adapter must change logits");
    let parameter_bits = |model: &rustymetal::nn::LlamaModel| {
        model
            .adapter
            .as_ref()
            .unwrap()
            .params()
            .iter()
            .map(bits)
            .collect::<Vec<_>>()
    };
    let live_params = parameter_bits(&model);
    let dir = TmpPath::dir("peft-load", "weights");
    fs::write(dir.join(CONFIG), Q_ONLY).unwrap();
    let check = |model: &mut rustymetal::nn::LlamaModel, reason: &str| {
        refusal(LoraAdapter::load_into(&dir, model), reason);
        assert_eq!(
            parameter_bits(model),
            live_params,
            "adapter drift after {reason}"
        );
        assert_eq!(logits(model, &TOKENS), live, "model drift after {reason}");
    };

    check(&mut model, WEIGHTS);
    fs::write(dir.join(WEIGHTS), [0u8; 4]).unwrap();
    check(&mut model, "safetensors");

    let a_len = 2 * SMALL.d;
    let a = Array::from_slice(&vec![0.25; a_len], &[2, SMALL.d], Device::Cpu).unwrap();
    let b = Array::from_slice(
        &vec![0.0; SMALL.h * SMALL.hd * 2],
        &[SMALL.h * SMALL.hd, 2],
        Device::Cpu,
    )
    .unwrap();
    let wrong_dtype = Array::from_indices(&vec![1; a_len], &[2, SMALL.d], Device::Cpu).unwrap();
    let wrong_rank = a.try_reshape(&[1, a_len]).unwrap();
    for (a, reason) in [(&wrong_rank, "expected [2, 64]"), (&wrong_dtype, "dtype")] {
        safetensors::save(dir.join(WEIGHTS), &[(Q_A, a), (Q_B, &b)], &[]).unwrap();
        check(&mut model, reason);
    }
    safetensors::save(dir.join(WEIGHTS), &[(Q_A, &a)], &[]).unwrap();
    check(&mut model, "lora_B.weight");

    safetensors::save(dir.join(WEIGHTS), &[(Q_A, &a), (Q_B, &b)], &[]).unwrap();
    fs::write(
        dir.join(CONFIG),
        Q_ONLY.replace(r#""r":2"#, r#""r":2,"use_dora":true"#),
    )
    .unwrap();
    check(&mut model, "lora_magnitude_vector");
    fs::write(dir.join(CONFIG), Q_ONLY).unwrap();
    LoraAdapter::load_into(&dir, &mut model).unwrap();
    assert_eq!(parameter_bits(&model), vec![bits(&a), bits(&b)]);
    assert_eq!(logits(&model, &TOKENS), base);
}

fn gguf_q(layer: usize, suffix: &str, dims: [u64; 2]) -> T {
    T {
        name: format!("blk.{layer}.attn_q.weight.lora_{suffix}"),
        ty: rustymetal::gguf::GgmlType::F32,
        dims: dims.to_vec(),
        data: 0.25f32.to_le_bytes().repeat((dims[0] * dims[1]) as usize),
    }
}

#[test]
fn gguf_lora_validates_type_pairs_and_projection_geometry() {
    let model = build(Kind::DenseF32, Device::Cpu);
    let file = TmpPath::new("gguf-lora-load", "adapter.gguf");
    let a = || gguf_q(0, "a", [SMALL.d as u64, 2]);
    let b = || gguf_q(0, "b", [2, (SMALL.h * SMALL.hd) as u64]);
    let load = |kind: &str, alpha: Option<f32>, tensors: &[T]| {
        let mut md = vec![
            ("general.type", Md::Str(kind.into())),
            ("adapter.type", Md::Str("lora".into())),
        ];
        if let Some(alpha) = alpha {
            md.push(("adapter.lora.alpha", Md::F32(alpha)));
        }
        fs::write(&file, gguf_writer::build(&md, tensors, 32)).unwrap();
        LoraAdapter::load_gguf(&file, &model)
    };
    refusal(
        load("model", Some(3.0), &[a(), b()]),
        "general.type = adapter",
    );
    refusal(load("adapter", Some(3.0), &[a()]), "must both be present");
    refusal(load("adapter", Some(3.0), &[b()]), "must both be present");
    refusal(
        load(
            "adapter",
            Some(3.0),
            &[gguf_q(L, "a", [SMALL.d as u64, 2]), b()],
        ),
        "does not match a dense projection",
    );
    refusal(
        load(
            "adapter",
            Some(3.0),
            &[a(), gguf_q(0, "b", [3, (SMALL.h * SMALL.hd) as u64])],
        ),
        "do not fit",
    );

    // llama.cpp adapters use unit scale when alpha is absent or zero.
    for (alpha, expected) in [(None, 1.0f32), (Some(0.0), 1.0), (Some(3.0), 1.5)] {
        let adapter = load("adapter", alpha, &[a(), b()]).unwrap();
        let q = adapter.get(0, Module::Q).unwrap();
        assert_eq!(q.scale.to_bits(), expected.to_bits());
        assert_eq!(bits(&q.a), vec![0.25f32.to_bits(); 2 * SMALL.d]);
        assert_eq!(bits(&q.b), vec![0.25f32.to_bits(); 2 * SMALL.h * SMALL.hd]);
    }
}
