//! GGUF adapter admission and fail-closed dense merge through the public LoRA APIs.

use super::{Kind, TmpPath, build, gguf_writer, logits};
use gguf_writer::{Md, T};
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::{
    Ia3Config, LoraAdapter, LoraConfig, Module, Targets, base_arrays, estimate_memory, parse_merge_dtype,
};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::{Array, Device, Dtype, Error, Result, safetensors};
use std::fs;
use std::path::Path;

const TOKENS: &[u32] = &[1, 4, 2, 3];
const META: [(&str, &str); 2] = [("general.type", "adapter"), ("adapter.type", "lora")];
const A: &str = "blk.0.attn_output.weight.lora_a";
const B: &str = "blk.0.attn_output.weight.lora_b";

#[derive(Clone, Copy)]
enum Failure {
    Format,
    Invalid,
    Unsupported,
}

fn refusal<T>(result: Result<T>, kind: Failure, diagnostic: &str) {
    match (result, kind) {
        (Err(Error::Format(msg)), Failure::Format)
        | (Err(Error::InvalidArgument(msg)), Failure::Invalid)
        | (Err(Error::Unsupported(msg)), Failure::Unsupported) => {
            assert!(msg.contains(diagnostic), "wanted {diagnostic:?}, got {msg}")
        }
        (Err(error), _) => panic!("wanted {diagnostic:?}, got {error}"),
        (Ok(_), _) => panic!("wanted refusal containing {diagnostic:?}"),
    }
}

fn metadata() -> Vec<(&'static str, Md)> {
    META.into_iter().map(|(k, v)| (k, Md::Str(v.into()))).collect()
}

fn f32_tensor(name: &str, dims: &[usize], value: f32) -> T {
    let data = std::iter::repeat_n(value.to_le_bytes(), dims.iter().product())
        .flatten()
        .collect();
    T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: dims.iter().map(|&d| d as u64).collect(),
        data,
    }
}

fn pair(model: &LlamaModel, rank: usize) -> [T; 2] {
    let (input, output) = Module::O.dims_for_model(model, 0);
    [
        f32_tensor(A, &[input, rank], 0.125),
        f32_tensor(B, &[rank, output], 0.25),
    ]
}

fn load(path: &Path, model: &LlamaModel, metadata: &[(&str, Md)], tensors: &[T]) -> Result<LoraAdapter> {
    fs::write(path, gguf_writer::build(metadata, tensors, 32)).unwrap();
    LoraAdapter::load_gguf(path, model)
}

#[test]
fn gguf_lora_requires_adapter_header_and_both_factor_sides() -> Result<()> {
    let model = build(Kind::DenseF32, Device::Cpu);
    let path = TmpPath::new("gguf-adapter-boundaries", "adapter.gguf");
    let factors = pair(&model, 2);
    for bad in [
        vec![],
        vec![("adapter.type", Md::Str("lora".into()))],
        vec![("general.type", Md::Str("adapter".into()))],
        vec![
            ("general.type", Md::Str("model".into())),
            ("adapter.type", Md::Str("lora".into())),
        ],
        vec![
            ("general.type", Md::Str("adapter".into())),
            ("adapter.type", Md::U32(1)),
        ],
    ] {
        refusal(
            load(&path, &model, &bad, &factors),
            Failure::Format,
            "not a GGUF LoRA adapter",
        );
    }
    let duplicate = [
        ("general.type", Md::Str("adapter".into())),
        ("general.type", Md::Str("adapter".into())),
    ];
    refusal(
        load(&path, &model, &duplicate, &factors),
        Failure::Format,
        "duplicate metadata key",
    );
    let meta = metadata();
    for single in [&factors[..1], &factors[1..]] {
        refusal(
            load(&path, &model, &meta, single),
            Failure::Format,
            "lora_a and lora_b must both be present",
        );
    }
    refusal(
        load(&path, &model, &meta, &[]),
        Failure::Format,
        "no LoRA tensors",
    );
    let [a1, _] = pair(&model, 2);
    let [a2, _] = pair(&model, 2);
    let duplicate_side = [a1, a2];
    refusal(
        load(&path, &model, &meta, &duplicate_side),
        Failure::Format,
        "duplicate tensor name",
    );
    let raw = gguf_writer::build(&meta, &factors, 32);
    fs::write(&path, &raw[..raw.len() - 1]).unwrap();
    refusal(
        LoraAdapter::load_gguf(&path, &model),
        Failure::Format,
        "outside the data section",
    );
    assert!(load(&path, &model, &meta, &factors)?.get(0, Module::O).is_some());
    Ok(())
}

#[test]
fn gguf_lora_refuses_expert_packing_malformed_names_and_nonfloat_tensors() -> Result<()> {
    let model = build(Kind::DenseF32, Device::Cpu);
    let path = TmpPath::new("gguf-adapter-boundaries", "layout.gguf");
    let meta = metadata();
    for part in [
        "ffn_gate_exps",
        "ffn_up_exps",
        "ffn_down_exps",
        "ffn_gate_inp_shexp",
    ] {
        let tensor = f32_tensor(&format!("blk.0.{part}.weight.lora_a"), &[1, 1], 0.5);
        refusal(load(&path, &model, &meta, &[tensor]), Failure::Unsupported, part);
    }
    for name in [
        "blk.00.attn_output.weight.lora_a",
        "blk.-1.attn_output.weight.lora_a",
        "blk.18446744073709551616.attn_output.weight.lora_a",
    ] {
        refusal(
            load(&path, &model, &meta, &[f32_tensor(name, &[1, 1], 0.5)]),
            Failure::Format,
            "unsupported LoRA tensor",
        );
    }
    let extra = f32_tensor("blk.0.attn_output.weight.lora_c", &[1, 1], 0.5);
    refusal(
        load(&path, &model, &meta, &[extra]),
        Failure::Format,
        "unexpected tensor",
    );

    let (input, output) = Module::O.dims_for_model(&model, 0);
    let q = T {
        name: A.into(),
        ty: GgmlType::Q8_0,
        dims: vec![input as u64, 2],
        data: vec![0; input / 32 * 34 * 2],
    };
    refusal(
        load(&path, &model, &meta, &[q, f32_tensor(B, &[2, output], 0.25)]),
        Failure::Unsupported,
        "only F32, F16 and BF16",
    );
    Ok(())
}

#[test]
fn gguf_lora_checks_model_layer_bounds_zero_rank_and_rank_disagreement() {
    let model = build(Kind::DenseF32, Device::Cpu);
    let path = TmpPath::new("gguf-adapter-boundaries", "shape.gguf");
    let meta = metadata();
    let (input, output) = Module::O.dims_for_model(&model, 0);
    for (a, b) in [
        ([input, 0], [0, output]),
        ([input, 2], [3, output]),
        ([input - 1, 2], [2, output]),
        ([input, 2], [2, output + 1]),
    ] {
        refusal(
            load(
                &path,
                &model,
                &meta,
                &[f32_tensor(A, &a, 0.125), f32_tensor(B, &b, 0.25)],
            ),
            Failure::Format,
            "do not fit",
        );
    }
    let mut factors = pair(&model, 2);
    let n = model.config.num_layers;
    factors[0].name = format!("blk.{n}.attn_output.weight.lora_a");
    refusal(
        load(&path, &model, &meta, &factors),
        Failure::Format,
        "does not match a dense projection",
    );
}

#[test]
fn gguf_lora_padded_rank_one_and_alpha_type_edges_preserve_scale_and_bits() -> Result<()> {
    let model = build(Kind::DenseF32, Device::Cpu);
    let path = TmpPath::new("gguf-adapter-boundaries", "padded.gguf");
    let (input, output) = Module::O.dims_for_model(&model, 0);
    let specs = vec![
        TensorSpec {
            name: A.into(),
            ty: GgmlType::BF16,
            dims: vec![input, 1],
        },
        TensorSpec {
            name: B.into(),
            ty: GgmlType::BF16,
            dims: vec![1, output],
        },
    ];
    for (alpha, expected) in [
        (Value::U32(7), 1.0_f32),
        (Value::String("7".into()), 1.0),
        (Value::F64(f64::from(f32::MIN_POSITIVE)), f32::MIN_POSITIVE),
        (Value::F32(3.0), 3.0),
    ] {
        let md = [
            ("general.type".into(), Value::String("adapter".into())),
            ("adapter.type".into(), Value::String("lora".into())),
            ("adapter.lora.alpha".into(), alpha),
        ];
        let mut writer = GgufWriter::new_padded(Vec::new(), &md, specs.clone())?;
        writer.write_tensor(&0x8000_u16.to_le_bytes().repeat(input))?;
        writer.write_tensor(&0x3e80_u16.to_le_bytes().repeat(output))?;
        fs::write(&path, writer.finish()?).unwrap();
        let ad = LoraAdapter::load_gguf(&path, &model)?;
        let o = ad.get(0, Module::O).unwrap();
        assert_eq!(o.a.shape(), [1, input]);
        assert_eq!(o.b.shape(), [output, 1]);
        assert_eq!(o.a.to_bits()?, vec![(-0.0_f32).to_bits(); input]);
        assert_eq!(o.b.to_bits()?, vec![0.25_f32.to_bits(); output]);
        assert_eq!(o.scale.to_bits(), expected.to_bits());
    }
    let mut factors = pair(&model, 2);
    let mut meta = metadata();
    meta.push(("adapter.lora.alpha", Md::F64(f64::from(f32::MIN_POSITIVE))));
    refusal(
        load(&path, &model, &meta, &factors),
        Failure::Format,
        "scale must be a positive normal",
    );
    meta.pop();
    factors[1].ty = GgmlType::BF16;
    factors[1].data = 0x3e80_u16.to_le_bytes().repeat(output * 2);
    factors[1].data[2..4].copy_from_slice(&0x7fc1_u16.to_le_bytes());
    refusal(
        load(&path, &model, &meta, &factors),
        Failure::Format,
        "o_proj.lora_b",
    );
    Ok(())
}

fn weights(model: &LlamaModel) -> Result<Vec<Vec<u32>>> {
    base_arrays(model).iter().map(Array::to_bits).collect()
}

fn adapter_bits(ad: &LoraAdapter) -> Result<Vec<Vec<u32>>> {
    ad.params().iter().map(Array::to_bits).collect()
}

fn down_config() -> LoraConfig {
    LoraConfig {
        r: 2,
        alpha: 2.0,
        target_modules: Targets::Modules(vec!["down_proj".into()]),
        layers_to_transform: Some(vec![0]),
        ..Default::default()
    }
}

#[test]
fn merge_dtype_parser_accepts_dense_aliases_and_refuses_unsupported_precision() -> Result<()> {
    for (name, dtype) in [
        (" bfloat16 ", Dtype::BF16),
        ("BF16", Dtype::BF16),
        ("Fp16", Dtype::F16),
        ("float16", Dtype::F16),
        (" fp32\t", Dtype::F32),
    ] {
        assert_eq!(parse_merge_dtype(name)?, dtype);
    }
    for name in ["", "f64", "q8_0", "u32", "bf 16", "fp8", "none"] {
        refusal(parse_merge_dtype(name), Failure::Invalid, "invalid merge dtype");
    }
    Ok(())
}

#[test]
fn quantised_merges_preserve_base_weights_and_live_adapter() -> Result<()> {
    for kind in [Kind::GgufQ8, Kind::Mlx4] {
        let mut model = build(kind, Device::Cpu);
        let cfg = down_config();
        let competing = LoraAdapter::new(&model, cfg.clone())?;
        let estimate = estimate_memory(&model, &cfg, 1)?;
        let (input, output) = Module::Down.dims_for_model(&model, 0);
        assert!(estimate.is_qlora, "{kind:?}");
        assert_eq!(estimate.lora_param_elements, 2 * (input + output));
        assert_eq!(estimate.base_weight_bytes, model.base_weight_bytes() as u64);
        let mut live = LoraAdapter::new(&model, cfg)?;
        let mut params = live.params();
        params[1] = Array::from_slice(&vec![0.125; params[1].size()], params[1].shape(), Device::Cpu)?;
        live.set_params(params)?;
        let before_params = adapter_bits(&live)?;
        live.install_into(&mut model)?;
        let before_weights = weights(&model)?;
        let before_logits = logits(&model, TOKENS);
        refusal(
            competing.merge_into(&mut model, Some(Dtype::F16)),
            Failure::Unsupported,
            "requires a non-quantised dense",
        );
        refusal(
            LoraAdapter::merge_attached(&mut model, None),
            Failure::Unsupported,
            "requires a non-quantised dense",
        );
        assert_eq!(weights(&model)?, before_weights);
        assert_eq!(adapter_bits(model.adapter.as_ref().unwrap())?, before_params);
        assert_eq!(logits(&model, TOKENS), before_logits);
    }
    Ok(())
}

#[test]
fn competing_saved_weights_and_invalid_target_dtype_leave_the_installed_adapter_intact() -> Result<()> {
    let mut model = build(Kind::DenseF32, Device::Cpu);
    let original = weights(&model)?;
    let base_logits = logits(&model, TOKENS);
    let competing = LoraAdapter::new(&model, down_config())?;
    let cfg = LoraConfig {
        modules_to_save: vec!["model.norm".into()],
        ..down_config()
    };
    LoraAdapter::new(&model, cfg)?.install_into(&mut model)?;
    let mut live = model.adapter.take().unwrap();
    let mut params = live.params();
    let p = params.last_mut().unwrap();
    *p = Array::from_slice(&vec![2.0; p.size()], p.shape(), Device::Cpu)?;
    live.set_params_into(params, &mut model)?;
    model.adapter = Some(live);
    let before = weights(&model)?;
    let before_params = adapter_bits(model.adapter.as_ref().unwrap())?;
    let served = logits(&model, TOKENS);
    assert_ne!(served, base_logits);
    refusal(
        competing.merge_into(&mut model, Some(Dtype::BF16)),
        Failure::Invalid,
        "installed modules_to_save weights from another adapter",
    );
    refusal(
        LoraAdapter::merge_attached(&mut model, Some(Dtype::U32)),
        Failure::Unsupported,
        "target_dtype must be a float dtype",
    );
    assert_eq!(weights(&model)?, before);
    assert_eq!(adapter_bits(model.adapter.as_ref().unwrap())?, before_params);
    assert_eq!(logits(&model, TOKENS), served);
    assert!(LoraAdapter::detach_from(&mut model)?.is_some());
    assert_eq!(weights(&model)?, original);
    assert_eq!(logits(&model, TOKENS), base_logits);
    Ok(())
}

fn down_weight(model: &LlamaModel) -> &Array {
    let FeedForward::Dense(mlp) = &model.layers[0].mlp else {
        panic!("expected dense MLP")
    };
    let Linear::Dense { w, .. } = &mlp.down else {
        panic!("expected dense down projection")
    };
    w
}

fn set_down_weight(model: &mut LlamaModel, w: Array) {
    let FeedForward::Dense(mlp) = &mut model.layers[0].mlp else {
        panic!("expected dense MLP")
    };
    mlp.down = Linear::Dense { w, bias: None };
}

#[test]
fn dora_zero_rows_use_a_safe_denominator_and_nonfinite_norms_fail_before_install() -> Result<()> {
    let mut model = build(Kind::DenseF32, Device::Cpu);
    let dims = down_weight(&model).shape().to_vec();
    let [out, input] = dims[..] else {
        panic!("down projection must be 2-D")
    };
    let cfg = LoraConfig {
        use_dora: true,
        ..down_config()
    };
    for alpha in [0.0, f64::MIN_POSITIVE, f64::MAX] {
        refusal(
            LoraAdapter::new(&model, LoraConfig { alpha, ..cfg.clone() }),
            Failure::Invalid,
            "scale must be a positive normal f32",
        );
    }
    let mut rows = vec![0.0; out * input];
    rows[0] = f32::MAX;
    set_down_weight(&mut model, Array::from_slice(&rows, &dims, Device::Cpu)?);
    let before = weights(&model)?;
    refusal(
        LoraAdapter::new(&model, cfg.clone()),
        Failure::Invalid,
        "expected finite >= 0",
    );
    assert_eq!(weights(&model)?, before);
    assert!(model.adapter.is_none());

    rows[..2].copy_from_slice(&[3.0, 4.0]);
    set_down_weight(&mut model, Array::from_slice(&rows, &dims, Device::Cpu)?);
    let mut ad = LoraAdapter::new(&model, cfg)?;
    let layer = ad.get(0, Module::Down).unwrap();
    let mut initial_mag = vec![0; out];
    initial_mag[0] = 5.0_f32.to_bits();
    assert_eq!(layer.magnitude().unwrap().to_bits()?, initial_mag);
    let mut denom = vec![1.0_f32.to_bits(); out];
    denom[0] = initial_mag[0];
    assert_eq!(layer.dora_norm().unwrap().to_bits()?, denom);
    let mut params = ad.params();
    let mut mags = vec![2.0; out];
    mags[0] = 10.0;
    params[2] = Array::from_slice(&mags, &[out], Device::Cpu)?;
    ad.set_params(params)?;
    ad.install_into(&mut model)?;
    let live_logits = logits(&model, TOKENS);
    LoraAdapter::merge_attached(&mut model, None)?;
    rows[..2].copy_from_slice(&[6.0, 8.0]);
    assert_eq!(
        down_weight(&model).to_bits()?,
        rows.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    );
    assert_eq!(logits(&model, TOKENS), live_logits);
    assert!(model.adapter.is_none());
    Ok(())
}

fn assert_dora_merge_refuses_nonfinite_norm(value: f32, norm: &str) -> Result<()> {
    let mut model = build(Kind::DenseF32, Device::Cpu);
    let cfg = LoraConfig {
        use_dora: true,
        ..down_config()
    };
    let ad = LoraAdapter::new(&model, cfg)?;
    ad.clone().install_into(&mut model)?;
    let before_params = adapter_bits(model.adapter.as_ref().unwrap())?;
    let shape = down_weight(&model).shape().to_vec();
    let row = 1;
    let mut rows = down_weight(&model).to_vec()?;
    rows[row * shape[1]] = value;
    set_down_weight(&mut model, Array::from_slice(&rows, &shape, Device::Cpu)?);
    let before_weights = weights(&model)?;
    let diagnostic = format!(
        "DoRA weight row L2 norm ||W + s * B @ A||_2 at row {row} (shape {:?}) is {norm} (expected finite >= 0)",
        &shape[..1]
    );
    for attached in [false, true] {
        let result = if attached {
            LoraAdapter::merge_attached(&mut model, Some(Dtype::BF16))
        } else {
            ad.merge_into(&mut model, Some(Dtype::BF16))
        };
        match result {
            Err(Error::InvalidArgument(msg)) => assert_eq!(msg, diagnostic),
            other => panic!("expected DoRA norm refusal, got {other:?}"),
        }
        assert_eq!(weights(&model)?, before_weights);
        assert_eq!(adapter_bits(model.adapter.as_ref().unwrap())?, before_params);
    }
    Ok(())
}

#[test]
fn dora_dense_merge_refuses_finite_row_with_overflowing_norm() -> Result<()> {
    assert_dora_merge_refuses_nonfinite_norm(f32::MAX, "inf")
}

#[test]
fn dora_dense_merge_refuses_nan_in_merged_row() -> Result<()> {
    assert_dora_merge_refuses_nonfinite_norm(f32::NAN, "NaN")
}

#[test]
fn dora_dense_merge_uses_unit_denominator_for_zero_raw_norm() -> Result<()> {
    let mut model = build(Kind::DenseF32, Device::Cpu);
    let shape = down_weight(&model).shape().to_vec();
    let [out, input] = shape[..] else {
        panic!("down projection must be 2-D")
    };
    let mut rows = vec![0.0; out * input];
    rows[..2].copy_from_slice(&[3.0, 4.0]);
    rows[input] = -2.0;
    // The square underflows to zero, so this nonzero entry exposes the exact divisor.
    rows[2 * input] = f32::MIN_POSITIVE;
    set_down_weight(&mut model, Array::from_slice(&rows, &shape, Device::Cpu)?);
    let cfg = LoraConfig {
        use_dora: true,
        ..down_config()
    };
    let rank = cfg.r;
    let mut ad = LoraAdapter::new(&model, cfg)?;
    let mut a = vec![0.0; rank * input];
    let mut b = vec![0.0; out * rank];
    a[0] = 1.0;
    b[rank] = 2.0; // Cancels the only nonzero entry in the second row.
    let mut magnitude = vec![0.0; out];
    magnitude[..3].copy_from_slice(&[10.0, 2.0, 2.0]);
    ad.set_params(vec![
        Array::from_slice(&a, &[rank, input], Device::Cpu)?,
        Array::from_slice(&b, &[out, rank], Device::Cpu)?,
        Array::from_slice(&magnitude, &[out], Device::Cpu)?,
    ])?;
    ad.install_into(&mut model)?;
    LoraAdapter::merge_attached(&mut model, None)?;
    rows[..2].copy_from_slice(&[6.0, 8.0]);
    rows[input] = 0.0;
    rows[2 * input] = 2.0 * f32::MIN_POSITIVE;
    assert_eq!(
        down_weight(&model).to_bits()?,
        rows.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    );
    assert!(model.adapter.is_none());
    Ok(())
}

#[test]
fn ia3_enforces_vector_orientation_and_zero_input_scale_merges_to_signed_zero() -> Result<()> {
    let mut model = build(Kind::DenseF32, Device::Cpu);
    let input = down_weight(&model).shape()[1];
    let original = down_weight(&model).to_bits()?;
    let cfg = Ia3Config {
        target_modules: Targets::Modules(vec!["down_proj".into()]),
        feedforward_modules: vec!["down_proj".into()],
        layers_to_transform: Some(vec![0]),
        init_ia3_weights: false,
        ..Default::default()
    };
    let invalid_target = Ia3Config {
        feedforward_modules: vec!["o_proj".into()],
        ..cfg.clone()
    };
    refusal(
        LoraAdapter::new_ia3(&model, invalid_target),
        Failure::Invalid,
        "must be a subset",
    );
    let shared = Ia3Config {
        target_modules: Targets::Modules(vec!["q_proj".into()]),
        feedforward_modules: vec!["q_proj".into()],
        ..cfg.clone()
    };
    refusal(
        LoraAdapter::new_ia3(&model, shared),
        Failure::Unsupported,
        "does not support input-shared projection",
    );

    let live = LoraAdapter::new_ia3(&model, cfg.clone())?;
    let before_params = adapter_bits(&live)?;
    let layer = live.get(0, Module::Down).unwrap();
    assert!(layer.is_ia3_feedforward());
    let vector = layer.ia3_vector().unwrap();
    assert_eq!(vector.shape(), [1, input]);
    assert_eq!(vector.to_bits()?, vec![0; input]);
    live.install_into(&mut model)?;
    let before = weights(&model)?;
    let before_logits = logits(&model, TOKENS);
    let dir = TmpPath::dir("gguf-adapter-boundaries", "ia3");
    fs::write(dir.join("adapter_config.json"), cfg.to_json()?).unwrap();
    let name = "base_model.model.model.layers.0.mlp.down_proj.ia3_l";
    for (shape, value, diagnostic) in [
        ([input, 1], 1.0, "has shape"),
        ([1, input], f32::INFINITY, "non-finite"),
    ] {
        let data = Array::from_slice(&vec![value; input], &shape, Device::Cpu)?;
        safetensors::save(dir.join("adapter_model.safetensors"), &[(name, &data)], &[])?;
        refusal(
            LoraAdapter::load_into(&dir, &mut model),
            Failure::Format,
            diagnostic,
        );
        assert_eq!(weights(&model)?, before);
        assert_eq!(adapter_bits(model.adapter.as_ref().unwrap())?, before_params);
        assert_eq!(logits(&model, TOKENS), before_logits);
    }
    LoraAdapter::merge_attached(&mut model, None)?;
    let expected = original
        .into_iter()
        .map(|raw| raw & 0x8000_0000)
        .collect::<Vec<_>>();
    assert_eq!(down_weight(&model).to_bits()?, expected);
    assert_eq!(logits(&model, TOKENS), before_logits);
    Ok(())
}
