use super::muse_glimmer::{SynthMuseOpts, write_synth_muse_gguf};
use super::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::LlamaModel;
use rustymetal::prune::fold_gates::{FoldOptions, fold_gates_path};
use rustymetal::prune::ratchet::{KlLimits, Ratchet};
use rustymetal::prune::safetensors_stream::{
    StreamMixedEntry, StreamPayloadSource, StreamReader, write_safetensors_mixed_shard,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Error, ExecMode};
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
    let specs = g
        .tensors()
        .iter()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
        })
        .collect();
    let mut writer = GgufWriter::new(std::fs::File::create(dest).unwrap(), &meta, specs).unwrap();
    for t in g.tensors() {
        let mut raw = g.raw_bytes(&t.name).unwrap();
        if constant && t.name.ends_with(".attn_gate.weight") {
            raw.fill(0);
        }
        writer.write_tensor(&raw).unwrap();
    }
    writer.finish().unwrap();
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
    let dir = TmpPath::dir("fold-gates-hf", "work");
    let input = dir.join("source");
    let out = dir.join("out");
    tiny_qwen35(&input, false);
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
    assert_eq!(
        index
            .get("metadata")
            .unwrap()
            .get("revision")
            .unwrap()
            .as_str(),
        Some("test")
    );
    assert_eq!(
        index.get("weight_map").unwrap().as_object().unwrap().len(),
        34
    );
    let reloaded = LlamaModel::load(&out, Device::Cpu).unwrap();
    assert!(!reloaded.layers[1].attn().unwrap().output_gate);
    assert!(reloaded.layers[2].attn().unwrap().output_gate);
    assert_checkpoint_parity(&base, &reloaded, &tokens);
    no_staging_files(&dir);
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
