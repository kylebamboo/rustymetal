use super::muse_glimmer::{SynthMuseOpts, write_synth_muse_gguf};
use super::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{Linear, LlamaModel};
use rustymetal::prune::fold_gates::{FoldOptions, fold_gates_path};
use rustymetal::prune::ratchet::{KlLimits, Ratchet};
use rustymetal::prune::safetensors_stream::{
    StreamMixedEntry, StreamPayloadSource, StreamReader, write_safetensors_mixed_shard,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Error, ExecMode};
use std::collections::BTreeMap;
use std::path::Path;

const CORPUS: &str = "abcdabcd";

fn calibration(dir: &Path) -> std::path::PathBuf {
    let path = dir.join("calibration.txt");
    std::fs::write(&path, CORPUS).unwrap();
    path
}

fn copy_with_calibratable_gates(source: &Path, dest: &Path, constant: bool) {
    let g = Gguf::open(source, Device::Cpu).unwrap();
    let vocab = g.info("token_embd.weight").unwrap().dims[1];
    let tokens = (0..vocab)
        .map(|i| match i {
            0..=3 => ((b'a' + i as u8) as char).to_string(),
            _ => format!("<unused{i}>"),
        })
        .collect();
    let mut meta = g.header().metadata.clone();
    meta.retain(|(k, _)| !k.starts_with("tokenizer.") && k != "general.alignment");
    meta.extend([
        ("general.alignment".into(), Value::U32(64)),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(tokens)),
        ),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(Vec::new())),
        ),
    ]);
    rewrite_gguf(&g, dest, &meta, None, |name, raw| {
        if constant && name.ends_with(".attn_gate.weight") {
            raw.fill(0);
        }
    });
}

fn rewrite_gguf(
    g: &Gguf,
    dest: &Path,
    meta: &[(String, Value)],
    omit: Option<&str>,
    edit: impl Fn(&str, &mut [u8]),
) {
    let tensors = || g.tensors().iter().filter(|t| Some(t.name.as_str()) != omit);
    let specs = tensors()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
        })
        .collect();
    let mut writer = GgufWriter::new(std::fs::File::create(dest).unwrap(), meta, specs).unwrap();
    for t in tensors() {
        let mut raw = g.raw_bytes(&t.name).unwrap();
        edit(&t.name, &mut raw);
        writer.write_tensor(&raw).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn fold_gates_distinct_channel_gains_preserve_directional_slope_and_reload_bits() {
    const WIDTH: usize = 32;
    const HEAD_DIM: usize = 8;
    const GATE_LOGITS: [f32; 4] = [0.0, -1.098_612_3, -1.945_910_2, 32.0];
    const GAINS: [f32; 4] = [0.5, 0.25, 0.125, 1.0];
    let gate_index = |channel: usize| (channel + channel / HEAD_DIM) % GAINS.len();
    let dir = TmpPath::dir("fold-gates-distinct", "work");
    let source = dir.join("source.gguf");
    let calibrated = dir.join("calibrated.gguf");
    let input = dir.join("input.gguf");
    let calib = calibration(&dir);
    write_synth_muse_gguf(&source, &SynthMuseOpts::dense());
    copy_with_calibratable_gates(&source, &calibrated, true);
    let g = Gguf::open(&calibrated, Device::Cpu).unwrap();
    let mut meta = g.header().metadata.clone();
    let (_, eps) = meta
        .iter_mut()
        .find(|(key, _)| key == "muse-glimmer.attention.layer_norm_rms_epsilon")
        .unwrap();
    // The layer-zero norm inputs have unit mean square, so 1 + eps rounds to 1.
    *eps = Value::F32(1.0 / 67_108_864.0);
    let weights: Vec<f32> = (0..WIDTH * WIDTH)
        .map(|i| ((3 * (i / WIDTH) + i % WIDTH) % 17 + 1) as f32 / 32.0)
        .collect();
    rewrite_gguf(&g, &input, &meta, None, |name, raw| {
        for (i, cell) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let row = i / WIDTH;
            let col = i % WIDTH;
            let value = match name {
                // Vary embeddings by token while keeping channel zero at +1.
                "token_embd.weight" if col != 0 && (row + col).is_multiple_of(3) => -1.0,
                "token_embd.weight" | "blk.0.attn_norm.weight" => 1.0,
                "blk.0.attn_gate.weight" if col == 0 => GATE_LOGITS[gate_index(row)],
                "blk.0.attn_gate.weight" => 0.0,
                "blk.0.attn_output.weight" => weights[i],
                _ => return,
            };
            cell.copy_from_slice(&value.to_le_bytes());
        }
    });
    let expected: Vec<u8> = weights
        .iter()
        .enumerate()
        .flat_map(|(i, w)| (w * GAINS[gate_index(i % WIDTH)]).to_le_bytes())
        .collect();
    let gate_logits: Vec<f32> = (0..WIDTH).map(|c| GATE_LOGITS[gate_index(c)]).collect();
    // A centered difference of W(g .* x) with a signed dyadic perturbation.
    let h = 1.0 / 16.0;
    let x = [0.25; WIDTH];
    let direction: Vec<f32> = (0..WIDTH).map(|c| (c as f32 - 16.0) / 32.0).collect();
    let projected = |step: f32| {
        let sample: Vec<_> = x
            .iter()
            .zip(&direction)
            .map(|(x, d)| x + step * d)
            .collect();
        let gated =
            reference::muse::attn_gate_row(&sample, &gate_logits, reference::dtype::Dtype::F32);
        weights
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .map(|row| row.iter().zip(&gated).map(|(w, v)| w * v).sum::<f32>())
            .collect::<Vec<_>>()
    };
    let plus = projected(h);
    let minus = projected(-h);
    let slope: Vec<_> = plus
        .iter()
        .zip(minus)
        .map(|(p, m)| (p - m) / (2.0 * h))
        .collect();
    let tokens = Tokenizer::from_gguf(&Gguf::open(&input, Device::Cpu).unwrap())
        .unwrap()
        .encode(CORPUS, false)
        .unwrap();
    for device in [Device::Cpu, Device::Gpu] {
        let out = dir.join(format!("{device:?}.gguf"));
        let report = fold_gates_path(
            &input,
            Some(&out),
            &calib,
            device,
            FoldOptions {
                max_layers: Some(1),
                ..FoldOptions::default()
            },
        )
        .unwrap();
        assert_eq!(report.len(), 1);
        assert_eq!(report[0].layer, 0);
        assert!(report[0].kl.accepted);
        assert_eq!(report[0].variance.to_bits(), 0.0_f64.to_bits());
        assert_eq!(report[0].kl.delta.to_bits(), 0.0_f64.to_bits());
        let written = Gguf::open(&out, device).unwrap();
        assert!(written.info("blk.0.attn_gate.weight").is_none());
        assert_eq!(
            written.raw_bytes("blk.0.attn_output.weight").unwrap(),
            expected
        );
        let before = Gguf::open(&input, device).unwrap().load_model().unwrap();
        let after = written.load_model().unwrap();
        let d = Array::from_slice(&direction, &[1, WIDTH], device).unwrap();
        let folded_slope = after.layers[0]
            .attn()
            .unwrap()
            .o
            .forward(&d)
            .unwrap()
            .to_vec()
            .unwrap();
        assert_eq!(slope, folded_slope);
        assert_checkpoint_parity(&before, &after, &tokens);
    }
    no_staging_files(&dir);
}

#[test]
fn fold_gates_gguf_rejects_malformed_or_contradictory_flags() {
    let dir = TmpPath::dir("fold-gates-flags", "work");
    let source = dir.join("source.gguf");
    write_synth_muse_gguf(&source, &SynthMuseOpts::dense());
    let g = Gguf::open(&source, Device::Cpu).unwrap();
    let key = "muse-glimmer.attention.attn_gate_folded";
    let gate = "blk.0.attn_gate.weight";
    for (i, (value, omit, expected)) in [
        (
            Value::Array(ArrayValue::I32(vec![0; 4])),
            None,
            Error::Format(format!("{key}: expected 4 booleans")),
        ),
        (
            Value::Array(ArrayValue::Bool(vec![false; 3])),
            None,
            Error::Format(format!("{key}: expected 4 booleans")),
        ),
        (
            Value::Array(ArrayValue::Bool(vec![true, false, false, false])),
            None,
            Error::Format(format!("{key}: folded layer 0 still contains {gate}")),
        ),
        (
            Value::Array(ArrayValue::Bool(vec![false; 4])),
            Some(gate),
            Error::InvalidArgument(format!("no tensor named {gate:?}")),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut meta = g.header().metadata.clone();
        meta.push((key.into(), value));
        let malformed = dir.join(format!("malformed-{i}.gguf"));
        rewrite_gguf(&g, &malformed, &meta, omit, |_, _| {});
        let result = Gguf::open(malformed, Device::Cpu).and_then(|g| g.load_model());
        assert_eq!(result.err(), Some(expected));
    }
}

fn logits(model: &LlamaModel, tokens: &[u32]) -> Vec<f32> {
    model
        .exact_logits_from_hidden(&model.hidden_states(tokens).unwrap())
        .unwrap()
        .to_vec()
        .unwrap()
}

fn assert_checkpoint_parity(before: &LlamaModel, after: &LlamaModel, tokens: &[u32]) {
    let expected = logits(before, tokens);
    let actual = logits(after, tokens);
    assert!(reference::check::max_abs_diff(&expected, &actual) < 1e-6);
    assert_eq!(
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
}

fn no_staging_files(dir: &Path) {
    assert!(
        std::fs::read_dir(dir).unwrap().all(|f| !f
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rx"))
    );
}

#[test]
fn fold_gates_muse_and_minicpm_zero_variance_0ulp() {
    let dir = TmpPath::dir("fold-gates-gguf", "work");
    let muse = dir.join("muse.gguf");
    write_synth_muse_gguf(&muse, &SynthMuseOpts::dense());
    let mini =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/minicpm5_tiny/model.gguf");
    let calib = calibration(&dir);
    for (fixture, arch) in [(muse, "muse-glimmer"), (mini, "minicpm5_moe")] {
        let input = dir.join(format!("{arch}.gguf"));
        let partial = dir.join(format!("{arch}-partial.gguf"));
        let output = dir.join(format!("{arch}-full.gguf"));
        copy_with_calibratable_gates(&fixture, &input, true);
        let base = Gguf::open(&input, Device::Cpu).unwrap();
        let tokens = Tokenizer::from_gguf(&base)
            .unwrap()
            .encode(CORPUS, false)
            .unwrap();
        assert_eq!(tokens, [0, 1, 2, 3, 0, 1, 2, 3]);
        let before = base.load_model().unwrap();
        let report = fold_gates_path(
            &input,
            Some(&partial),
            &calib,
            Device::Cpu,
            FoldOptions {
                max_layers: Some(1),
                ..FoldOptions::default()
            },
        )
        .unwrap();
        assert_eq!(report.len(), 1);
        assert_eq!(report[0].layer, 0);
        assert!(report[0].kl.accepted);
        assert_eq!(report[0].variance.to_bits(), 0.0_f64.to_bits());
        assert_eq!(report[0].kl.delta.to_bits(), 0.0_f64.to_bits());
        let mixed = Gguf::open(&partial, Device::Cpu).unwrap();
        assert_eq!(mixed.get("general.alignment"), Some(&Value::U32(64)));
        assert!(mixed.info("blk.0.attn_gate.weight").is_none());
        assert!(mixed.info("blk.1.attn_gate.weight").is_some());
        assert_eq!(
            base.raw_bytes("blk.1.attn_gate.weight").unwrap(),
            mixed.raw_bytes("blk.1.attn_gate.weight").unwrap()
        );
        assert_checkpoint_parity(&before, &mixed.load_model().unwrap(), &tokens);
        let rest = fold_gates_path(
            &partial,
            Some(&output),
            &calib,
            Device::Cpu,
            FoldOptions::default(),
        )
        .unwrap();
        assert_eq!(rest.len(), before.layers.len() - 1);
        assert!(
            rest.iter()
                .all(|trial| trial.kl.accepted && trial.kl.cumulative == 0.0)
        );
        let written = Gguf::open(&output, Device::Cpu).unwrap();
        let flags = written
            .get(&format!("{arch}.attention.attn_gate_folded"))
            .unwrap();
        assert_eq!(
            flags,
            &Value::Array(ArrayValue::Bool(vec![true; before.layers.len()]))
        );
        assert!(
            written
                .tensors()
                .iter()
                .all(|t| !t.name.ends_with(".attn_gate.weight"))
        );
        assert_checkpoint_parity(&before, &written.load_model().unwrap(), &tokens);
    }
    no_staging_files(&dir);
}

#[test]
fn fold_gates_high_variance_rolls_back_and_preserves_gguf_bytes() {
    let dir = TmpPath::dir("fold-gates-rollback", "work");
    let source = dir.join("source.gguf");
    let input = dir.join("input.gguf");
    let out = dir.join("out.gguf");
    write_synth_muse_gguf(&source, &SynthMuseOpts::dense());
    copy_with_calibratable_gates(&source, &input, false);
    let calib = calibration(&dir);
    for limits in [
        KlLimits {
            cumulative: 1.0,
            per_layer: 1e-12,
        },
        KlLimits {
            cumulative: 1e-12,
            per_layer: 1.0,
        },
    ] {
        let report = fold_gates_path(
            &input,
            Some(&out),
            &calib,
            Device::Cpu,
            FoldOptions {
                limits,
                ..FoldOptions::default()
            },
        )
        .unwrap();
        assert_eq!(report.len(), 4);
        assert!(
            report
                .iter()
                .all(|trial| !trial.kl.accepted && trial.kl.delta > 1e-12 && trial.variance > 0.0)
        );
        assert!(report.windows(2).all(|w| w[0].variance <= w[1].variance));
        assert_eq!(std::fs::read(&input).unwrap(), std::fs::read(&out).unwrap());
    }
    no_staging_files(&dir);
}

#[test]
fn fold_gates_quantized_output_requires_opt_in_and_writes_float() {
    let dir = TmpPath::dir("fold-gates-quant", "work");
    let source = dir.join("source.gguf");
    let input = dir.join("input.gguf");
    let out = dir.join("out.gguf");
    write_synth_muse_gguf(&source, &SynthMuseOpts::default());
    copy_with_calibratable_gates(&source, &input, true);
    let calib = calibration(&dir);
    let err = fold_gates_path(
        &input,
        Some(&out),
        &calib,
        Device::Cpu,
        FoldOptions::default(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        Error::Unsupported(
            "prune fold-gates: layer 0 has quantized o_proj; pass --dequant-ok to fold it".into()
        )
    );
    assert!(!out.exists());
    let report = fold_gates_path(
        &input,
        Some(&out),
        &calib,
        Device::Cpu,
        FoldOptions {
            dequant_ok: true,
            max_layers: Some(1),
            ..FoldOptions::default()
        },
    )
    .unwrap();
    assert!(report[0].kl.accepted);
    let g = Gguf::open(&out, Device::Cpu).unwrap();
    assert_eq!(
        g.info("blk.0.attn_output.weight").unwrap().ty,
        GgmlType::F32
    );
    assert_eq!(
        g.info("blk.1.attn_output.weight").unwrap().ty,
        GgmlType::Q8_0
    );
    assert!(g.load_model().is_ok());
    no_staging_files(&dir);
}

fn tiny_qwen35(dir: &Path, malformed_aux: bool) {
    std::fs::create_dir(dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{
        "model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":3,
        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
        "intermediate_size":8,"vocab_size":4,"rms_norm_eps":1e-6,"tie_word_embeddings":true,
        "attn_output_gate":true,"layer_types":["linear_attention","full_attention","full_attention"],
        "linear_conv_kernel_dim":2,"linear_key_head_dim":4,"linear_num_key_heads":1,
        "linear_num_value_heads":1,"linear_value_head_dim":4,
        "rope_parameters":{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":1.0}
    }"#).unwrap();
    std::fs::write(dir.join("tokenizer.json"), r#"{
        "version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]},
        "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},
        "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"added_tokens":[]
    }"#).unwrap();

    let mut rng = reference::rng::Rng::new(11);
    let mut data = [BTreeMap::new(), BTreeMap::new()];
    let mut add = |shard: usize, name: &str, shape: &[usize]| {
        let width = shape.last().copied().unwrap();
        let bytes: Vec<u8> = (0..shape.iter().product())
            .flat_map(|i| {
                let random = rng.uniform(-0.25, 0.25);
                let gate_half = name.ends_with(".q_proj.weight") && (i / width) % 8 >= 4;
                let value = if gate_half { 0.0_f32 } else { random };
                value.to_le_bytes()
            })
            .collect();
        data[shard].insert(name.to_string(), (shape.to_vec(), bytes));
    };
    add(0, "model.embed_tokens.weight", &[4, 8]);
    add(0, "model.norm.weight", &[8]);
    for i in 0..3 {
        let p = format!("model.layers.{i}");
        let shard = usize::from(i != 0);
        for (tail, dims) in [
            ("input_layernorm.weight", &[8][..]),
            ("post_attention_layernorm.weight", &[8][..]),
            ("mlp.gate_proj.weight", &[8, 8]),
            ("mlp.up_proj.weight", &[8, 8]),
            ("mlp.down_proj.weight", &[8, 8]),
        ] {
            add(shard, &format!("{p}.{tail}"), dims);
        }
        const LINEAR: &[(&str, &[usize])] = &[
            ("linear_attn.in_proj_qkv.weight", &[12, 8]),
            ("linear_attn.in_proj_z.weight", &[4, 8]),
            ("linear_attn.in_proj_b.weight", &[1, 8]),
            ("linear_attn.in_proj_a.weight", &[1, 8]),
            ("linear_attn.conv1d.weight", &[12, 1, 2]),
            ("linear_attn.dt_bias", &[1]),
            ("linear_attn.A_log", &[1]),
            ("linear_attn.norm.weight", &[4]),
            ("linear_attn.out_proj.weight", &[8, 4]),
        ];
        const FULL: &[(&str, &[usize])] = &[
            ("self_attn.q_proj.weight", &[16, 8]),
            ("self_attn.k_proj.weight", &[4, 8]),
            ("self_attn.v_proj.weight", &[4, 8]),
            ("self_attn.o_proj.weight", &[8, 8]),
        ];
        let mixer = if i == 0 { LINEAR } else { FULL };
        for (tail, dims) in mixer {
            add(shard, &format!("{p}.{tail}"), dims);
        }
    }
    if malformed_aux {
        // Without scales this stray auxiliary tensor is ignored by inference. A fold
        // must either slice it consistently or fail before publishing the directory.
        add(1, "model.layers.1.self_attn.q_proj.biases", &[1]);
    }
    let mut weight_map = Vec::new();
    for (i, data) in data.iter().enumerate() {
        let name = format!("model-0000{}-of-00002.safetensors", i + 1);
        let entries: Vec<_> = data
            .iter()
            .map(|(n, (shape, bytes))| {
                weight_map.push(format!(r#""{n}":"{name}""#));
                StreamMixedEntry {
                    out_name: n.clone(),
                    dtype: "F32".into(),
                    shape: shape.clone(),
                    source: StreamPayloadSource::OwnedBytes(bytes),
                }
            })
            .collect();
        write_safetensors_mixed_shard(&dir.join(name), &[], &entries, &[], None, &mut 0).unwrap();
    }
    let index = format!(
        r#"{{"metadata":{{"revision":"test"}},"weight_map":{{{}}}}}"#,
        weight_map.join(",")
    );
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
}

#[test]
fn fold_gates_hf_sharded_qwen35_reloads_with_per_layer_gate_state() {
    for index in ["indexed", "unindexed", "stale"] {
        assert_hf_fold_reload(index);
    }
}

fn assert_hf_fold_reload(index_kind: &str) {
    let dir = TmpPath::dir("fold-gates-hf", "work");
    let input = dir.join("source");
    let out = dir.join("out");
    tiny_qwen35(&input, false);
    let input_index = input.join("model.safetensors.index.json");
    match index_kind {
        "indexed" => {}
        "unindexed" => std::fs::remove_file(&input_index).unwrap(),
        "stale" => std::fs::write(
            &input_index,
            r#"{"weight_map":{"ghost.weight":"missing.safetensors"}}"#,
        )
        .unwrap(),
        _ => unreachable!(),
    }
    let calib = calibration(&dir);
    let tokens = Tokenizer::from_file(input.join("tokenizer.json"))
        .unwrap()
        .encode(CORPUS, false)
        .unwrap();
    let base = LlamaModel::load(&input, Device::Cpu).unwrap();
    let options = FoldOptions {
        max_layers: Some(1),
        ..FoldOptions::default()
    };
    let shard = input.join("model-00002-of-00002.safetensors");
    let err = fold_gates_path(&input, Some(&shard), &calib, Device::Cpu, options).unwrap_err();
    assert_eq!(
        err,
        Error::InvalidArgument(format!(
            "output {} is one of the input files",
            shard.display()
        ))
    );
    let dry = fold_gates_path(
        &input,
        Some(&out),
        &calib,
        Device::Cpu,
        FoldOptions {
            dry_run: true,
            ..options
        },
    )
    .unwrap();
    assert!(!out.exists());
    let report = fold_gates_path(&input, Some(&out), &calib, Device::Cpu, options).unwrap();
    assert_eq!(dry.len(), 1);
    assert_eq!(report.len(), 1);
    assert!(report[0].kl.accepted && report[0].layer == 1 && report[0].kl.delta == 0.0);
    let hf_index = out.join("model.safetensors.index.json");
    let st = StreamReader::open(out.join("model-00002-of-00002.safetensors")).unwrap();
    assert_eq!(
        st.info("model.layers.1.self_attn.q_proj.weight")
            .unwrap()
            .shape,
        [8, 8]
    );
    assert_eq!(
        st.info("model.layers.2.self_attn.q_proj.weight")
            .unwrap()
            .shape,
        [16, 8]
    );
    let index = rustymetal::json::parse_bytes(&std::fs::read(hf_index).unwrap()).unwrap();
    let meta = index.get("metadata").unwrap();
    assert_eq!(
        meta.get("revision").and_then(|v| v.as_str()),
        (index_kind == "indexed").then_some("test")
    );
    let map = index.get("weight_map").unwrap();
    assert_eq!(map.as_object().unwrap().len(), 34);
    let mut total = 0;
    for shard in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ] {
        let reader = StreamReader::open(out.join(shard)).unwrap();
        for tensor in reader.tensors() {
            assert_eq!(map.get(&tensor.name).unwrap().as_str(), Some(shard));
            total += tensor.byte_len() as u64;
        }
    }
    assert_eq!(meta.get("total_size").unwrap().as_u64(), Some(total));
    let reloaded = LlamaModel::load(&out, Device::Cpu).unwrap();
    assert!(!reloaded.layers[1].attn().unwrap().output_gate);
    assert!(reloaded.layers[2].attn().unwrap().output_gate);
    assert_checkpoint_parity(&base, &reloaded, &tokens);
    no_staging_files(&dir);
}

#[test]
fn fold_gates_ratchet_rejects_large_offset_kl_under_each_default_limit() {
    let dir = TmpPath::dir("fold-gates-ratchet-offset", "work");
    let input = dir.join("source");
    tiny_qwen35(&input, false);
    let mut model = LlamaModel::load(input, Device::Cpu).unwrap();
    let high = 18_014_398_509_481_984.0_f32; // 2^54
    let baseline = [high, 0.0];
    let edited = [high, high];
    let head = |bias: &[f32; 2]| Linear::Dense {
        w: Array::from_slice(&[0.0; 16], &[2, 8], Device::Cpu).unwrap(),
        bias: Some(Array::from_slice(bias, &[2], Device::Cpu).unwrap()),
    };
    let tokens = [vec![0, 1]];
    let ln2 = std::f64::consts::LN_2.to_bits();
    let defaults = KlLimits::default();
    for limits in [
        defaults,
        KlLimits {
            per_layer: defaults.per_layer,
            cumulative: 1.0,
        },
        KlLimits {
            per_layer: 1.0,
            cumulative: defaults.cumulative,
        },
    ] {
        model.lm_head = Some(head(&baseline));
        assert_eq!(logits(&model, &tokens[0]), baseline.repeat(2));
        let mut ratchet = Ratchet::new(&model, &tokens, limits).unwrap();
        let trial = ratchet
            .try_layer(
                &mut model,
                |m| Ok(m.lm_head.replace(head(&edited))),
                |m, previous| m.lm_head = previous,
            )
            .unwrap();
        assert_eq!(trial.cumulative.to_bits(), ln2);
        assert_eq!(trial.delta.to_bits(), ln2);
        assert!(!trial.accepted);
        assert_eq!(logits(&model, &tokens[0]), baseline.repeat(2));
    }
    model.lm_head = Some(head(&edited));
    assert_eq!(logits(&model, &tokens[0]), edited.repeat(2));
    let mut ratchet = Ratchet::new(&model, &tokens, defaults).unwrap();
    let identity = ratchet
        .try_layer(&mut model, |_| Ok(()), |_, ()| panic!("identity must pass"))
        .unwrap();
    assert!(identity.accepted);
    assert_eq!(identity.cumulative.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn fold_gates_hf_write_failure_discards_staged_shards() {
    let dir = TmpPath::dir("fold-gates-hf-failure", "work");
    let input = dir.join("source");
    let output = dir.join("out");
    tiny_qwen35(&input, true);
    let calib = calibration(&dir);
    let err = fold_gates_path(
        &input,
        Some(&output),
        &calib,
        Device::Cpu,
        FoldOptions::default(),
    )
    .unwrap_err();
    assert_eq!(err, Error::Format(
        "prune fold-gates: model.layers.1.self_attn.q_proj.biases has unexpected query/gate shape [1]".into()
    ));
    assert!(!output.exists());
    let baseline = StreamReader::open(input.join("model-00002-of-00002.safetensors")).unwrap();
    assert_eq!(
        baseline
            .info("model.layers.1.self_attn.q_proj.weight")
            .unwrap()
            .shape,
        [16, 8]
    );
    no_staging_files(&dir);
}

#[test]
fn fold_gates_ratchet_restores_on_exact_mode_failure() {
    let dir = TmpPath::dir("fold-gates-ratchet", "work");
    let input = dir.join("source");
    tiny_qwen35(&input, false);
    let mut model = LlamaModel::load(input, Device::Cpu).unwrap();
    let canary = [vec![0, 1, 2, 3]];
    let mut ratchet = Ratchet::new(&model, &canary, KlLimits::default()).unwrap();
    let change = ratchet.try_layer(
        &mut model,
        |m| Ok(std::mem::replace(&mut m.exec_mode, ExecMode::Fast)),
        |m, mode| m.exec_mode = mode,
    );
    assert_eq!(
        change.unwrap_err(),
        Error::InvalidArgument(
            "prune ratchet requires Exact execution, attention and matmul".into()
        )
    );
    assert_eq!(model.exec_mode, ExecMode::Exact);
    let trial = ratchet
        .try_layer(&mut model, |_| Ok(()), |_, ()| panic!("identity must pass"))
        .unwrap();
    assert!(trial.accepted);
    assert_eq!(trial.delta.to_bits(), 0.0_f64.to_bits());
}
