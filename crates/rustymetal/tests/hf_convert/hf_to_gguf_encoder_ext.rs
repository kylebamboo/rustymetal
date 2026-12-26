//! EuroBERT and Jina-BERT v2 conversion round trips and refusal cases.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use rustymetal::bert::GeluKind;

const ENCODER_DTYPES: [(Dtype, GgmlType); 3] = [
    (Dtype::F32, GgmlType::F32),
    (Dtype::BF16, GgmlType::BF16),
    (Dtype::F16, GgmlType::F16),
];

fn eurobert_tensors(prefix: &str, vocab: usize, dt: Dtype) -> Vec<(String, Array)> {
    [
        ("embed_tokens.weight", &[vocab, D][..], 0.0),
        ("norm.weight", &[D], 1.0),
        ("layers.0.input_layernorm.weight", &[D], 1.0),
        ("layers.0.post_attention_layernorm.weight", &[D], 1.0),
        ("layers.0.self_attn.q_proj.weight", &[H * HD, D], 0.0),
        ("layers.0.self_attn.k_proj.weight", &[HKV * HD, D], 0.0),
        ("layers.0.self_attn.v_proj.weight", &[HKV * HD, D], 0.0),
        ("layers.0.self_attn.o_proj.weight", &[D, H * HD], 0.0),
        ("layers.0.mlp.gate_proj.weight", &[FF, D], 0.0),
        ("layers.0.mlp.up_proj.weight", &[FF, D], 0.0),
        ("layers.0.mlp.down_proj.weight", &[D, FF], 0.0),
        ("rotary_emb.inv_freq", &[HD / 2], 0.0),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (name, shape, center))| {
        (
            format!("{prefix}{name}"),
            arr(shape, i as u64, 0.2, center, dt),
        )
    })
    .collect()
}

fn jina_tensors(prefix: &str, token_types: bool, dt: Dtype) -> Vec<(String, Array)> {
    [
        ("embeddings.word_embeddings.weight", &[V, D][..], 0.0),
        ("embeddings.token_type_embeddings.weight", &[2, D], 0.0),
        ("embeddings.LayerNorm.gamma", &[D], 1.0),
        ("embeddings.LayerNorm.beta", &[D], 0.0),
        ("encoder.layer.0.attention.self.query.weight", &[D, D], 0.0),
        ("encoder.layer.0.attention.self.query.bias", &[D], 0.0),
        ("encoder.layer.0.attention.self.key.weight", &[D, D], 0.0),
        ("encoder.layer.0.attention.self.value.weight", &[D, D], 0.0),
        (
            "encoder.layer.0.attention.output.dense.weight",
            &[D, D],
            0.0,
        ),
        (
            "encoder.layer.0.attention.output.LayerNorm.weight",
            &[D],
            1.0,
        ),
        ("encoder.layer.0.attention.output.LayerNorm.bias", &[D], 0.0),
        ("encoder.layer.0.mlp.gated_layers.weight", &[2 * FF, D], 0.0),
        ("encoder.layer.0.mlp.wo.weight", &[D, FF], 0.0),
        ("encoder.layer.0.mlp.layernorm.weight", &[D], 1.0),
        ("encoder.layer.0.mlp.layernorm.bias", &[D], 0.0),
        ("pooler.dense.weight", &[D, D], 0.0),
        ("pooler.dense.bias", &[D], 0.0),
        ("embeddings.position_ids", &[1, 32], 0.0),
    ]
    .into_iter()
    .enumerate()
    .filter(|(_, (name, _, _))| token_types || *name != "embeddings.token_type_embeddings.weight")
    .map(|(i, (name, shape, center))| {
        (
            format!("{prefix}{name}"),
            arr(shape, i as u64, 0.2, center, dt),
        )
    })
    .collect()
}

fn check_bert_round_trip(dir: &Path, out: &Path, pool: Pooling, dim: usize, tanh_override: bool) {
    for dev in [Device::Cpu, Device::Gpu] {
        let mut hf = BertModel::load(dir, dev).unwrap();
        if tanh_override {
            assert_eq!(hf.config.gelu, GeluKind::Erf);
            hf = hf.with_gelu(GeluKind::Tanh);
        }
        let mut gg = BertModel::from_gguf(&Gguf::open(out, dev).unwrap()).unwrap();
        hf.exec_mode = ExecMode::Exact;
        gg.exec_mode = ExecMode::Exact;
        assert_eq!(hf.config.default_pooling, pool);
        assert_eq!(gg.config.default_pooling, pool);
        assert!(hf.config.normalize_by_default && gg.config.normalize_by_default);
        assert_eq!(hf.embedding_dim(), dim);
        assert_eq!(gg.embedding_dim(), dim);

        let short = [2, 5, 3];
        let long = [2, 7, 11, 6, 8, 3];
        let ctx = |op| format!("{op} {dev:?} {pool:?}");
        assert_bits_eq(
            &hf.forward(&long).unwrap(),
            &gg.forward(&long).unwrap(),
            &ctx("forward"),
        );
        assert_bits_eq(
            &hf.embed(&long, None, true).unwrap(),
            &gg.embed(&long, None, true).unwrap(),
            &ctx("embed"),
        );
        assert_bits_eq(
            &hf.embed_batch(&[&short, &long], 0, None, true).unwrap(),
            &gg.embed_batch(&[&short, &long], 0, None, true).unwrap(),
            &ctx("ragged embed_batch"),
        );
    }
}

#[test]
fn eurobert_round_trip_zero_ulp() {
    let vocab = 704;
    for ((dt, ot), (arch, prefix, rope_config, theta)) in ENCODER_DTYPES.into_iter().zip([
        (r#""architectures":["EuroBertModel"],"#, "", "", 250_000.0),
        (
            r#""architectures":["EuroBertForMaskedLM"],"#,
            "model.",
            r#","rope_theta":1000.0,"rope_scaling":{"rope_type":"default"}"#,
            1000.0,
        ),
        ("", "model.", "", 250_000.0),
    ]) {
        let dir = tmp("eurobert-roundtrip");
        let cfg = format!(
            r#"{{{arch}"model_type":"eurobert","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{FF},"vocab_size":{vocab},"max_position_embeddings":32,"hidden_act":"silu","pad_token_id":0{rope_config}}}"#
        );
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        let tensors = eurobert_tensors(prefix, vocab, dt);
        save_tensors(&dir.join("model.safetensors"), &tensors);
        write_bpe_tok(
            &dir,
            r#"{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"<|endoftext|>","type_id":0}},{"Sequence":{"id":"A","type_id":0}},{"SpecialToken":{"id":"<|im_end|>","type_id":0}}],"special_tokens":{"<|endoftext|>":{"ids":[0]},"<|im_end|>":{"ids":[2]}}}"#,
        );
        attach_st_layout(&dir, r#"{"pooling_mode_lasttoken":true}"#, dt);
        let out = dir.join("out.gguf");
        assert_eq!(
            hf_arch(&json::parse(&cfg).unwrap()).unwrap(),
            HfArch::EuroBert
        );
        assert_eq!(lossless_outtype(&dir).unwrap(), ot);
        let mut opts = ConvertOptions::new(ot);
        opts.pre_tokenizer = Some("qwen2".into());
        convert_hf_dir(&dir, &out, &opts).unwrap();
        let g = Gguf::open(&out, Device::Cpu).unwrap();
        assert_eq!(
            g.get("general.architecture").and_then(Value::as_str),
            Some("eurobert")
        );
        assert_eq!(
            g.get("eurobert.attention.layer_norm_rms_epsilon"),
            Some(&Value::F32(1e-6))
        );
        assert!(g.get("eurobert.attention.layer_norm_epsilon").is_none());
        assert_eq!(
            g.get("eurobert.rope.dimension_count"),
            Some(&Value::U32(HD as u32))
        );
        assert_eq!(g.get("eurobert.rope.freq_base"), Some(&Value::F32(theta)));
        assert_eq!(
            g.get("eurobert.rope.scaling.type").and_then(Value::as_str),
            Some("none")
        );
        assert_eq!(
            g.get("eurobert.attention.causal"),
            Some(&Value::Bool(false))
        );
        assert_eq!(
            g.get("tokenizer.ggml.padding_token_id"),
            Some(&Value::U32(0))
        );
        assert!(g.get("tokenizer.ggml.token_type_count").is_none());
        assert!(g.info("token_types.weight").is_none());
        assert_eq!(g.info("blk.0.attn_k.weight").unwrap().dims, [D, HKV * HD]);
        assert_eq!(g.info("dense_2.weight").unwrap().ty, ot);
        assert_eq!(g.info("dense_2.bias").unwrap().ty, GgmlType::F32);
        for (hf, gg) in [
            ("norm.weight", "output_norm.weight"),
            ("layers.0.input_layernorm.weight", "blk.0.attn_norm.weight"),
            (
                "layers.0.post_attention_layernorm.weight",
                "blk.0.ffn_norm.weight",
            ),
        ] {
            let source = &tensors
                .iter()
                .find(|(name, _)| *name == format!("{prefix}{hf}"))
                .unwrap()
                .1;
            assert_eq!(g.info(gg).unwrap().ty, GgmlType::F32);
            assert_bits_eq(source, &g.array(gg).unwrap(), gg);
        }
        check_tok_eq(&dir, &g, "Hello world!");
        check_bert_round_trip(&dir, &out, Pooling::Last, 12, false);
    }
}

#[test]
fn jina_bert_v2_round_trip_zero_ulp() {
    for ((dt, ot), (arch, mt, prefix, act, token_types)) in ENCODER_DTYPES
        .into_iter()
        .chain([(Dtype::F16, GgmlType::F16)])
        .zip([
            (
                r#""architectures":["JinaBertForMaskedLM"],"#,
                "bert",
                "bert.",
                "gelu_pytorch_tanh",
                true,
            ),
            (
                r#""architectures":["BertModel"],"#,
                "jina_bert",
                "",
                "gelu_pytorch_tanh",
                false,
            ),
            ("", "jina-bert-v2", "bert.", "gelu_pytorch_tanh", true),
            ("", "bert", "bert.", "gelu", true),
        ])
    {
        let dir = tmp("jina-roundtrip");
        let cfg = format!(
            r#"{{{arch}"model_type":"{mt}","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"intermediate_size":{FF},"vocab_size":{V},"max_position_embeddings":32,"position_embedding_type":"alibi","feed_forward_type":"geglu","hidden_act":"{act}"}}"#
        );
        std::fs::write(dir.join("config.json"), &cfg).unwrap();
        let tensors = jina_tensors(prefix, token_types, dt);
        save_tensors(&dir.join("model.safetensors"), &tensors);
        write_wordpiece_tok(&dir);
        let tok_path = dir.join("tokenizer.json");
        let tok_json = std::fs::read_to_string(&tok_path).unwrap();
        std::fs::write(
            tok_path,
            tok_json.replace(r#""strip_accents":true"#, r#""strip_accents":null"#),
        )
        .unwrap();
        attach_st_layout(&dir, r#"{"pooling_mode_mean_tokens":true}"#, dt);
        std::fs::write(
            dir.join("modules.json"),
            r#"[{"type":"sentence_transformers.models.Transformer","path":""},{"type":"sentence_transformers.models.Pooling","path":"1_Pooling"},{"type":"sentence_transformers.models.Dense","path":"2_Dense"}]"#,
        )
        .unwrap();
        let out = dir.join("out.gguf");
        assert_eq!(
            hf_arch(&json::parse(&cfg).unwrap()).unwrap(),
            HfArch::JinaBertV2
        );
        assert_eq!(lossless_outtype(&dir).unwrap(), ot);
        convert_hf_dir(&dir, &out, &ConvertOptions::new(ot)).unwrap();
        let g = Gguf::open(&out, Device::Cpu).unwrap();
        assert_eq!(
            g.get("general.architecture").and_then(Value::as_str),
            Some("jina-bert-v2")
        );
        assert_eq!(
            g.get("jina-bert-v2.attention.layer_norm_epsilon"),
            Some(&Value::F32(1e-12))
        );
        assert_eq!(
            g.get("tokenizer.ggml.padding_token_id"),
            Some(&Value::U32(0))
        );
        assert!(g.get("jina-bert-v2.rope.freq_base").is_none());
        assert!(g.get("jina-bert-v2.rope.dimension_count").is_none());
        assert_eq!(
            g.get("jina-bert-v2.attention.causal"),
            Some(&Value::Bool(false))
        );
        assert_eq!(
            g.get("tokenizer.ggml.token_type_count"),
            token_types.then_some(&Value::U32(2))
        );
        assert_eq!(g.info("token_types.weight").is_some(), token_types);
        assert_eq!(g.info("blk.0.ffn_up.weight").unwrap().dims, [D, 2 * FF]);
        assert!(g.info("blk.0.ffn_gate.weight").is_none());
        assert!(g.tensors().iter().all(|t| !t.name.contains("pooler")));
        assert_eq!(g.info("dense_2.weight").unwrap().ty, ot);
        assert!(g.info("dense_3.weight").is_none());
        for (hf, gg) in [
            ("embeddings.LayerNorm.gamma", "token_embd_norm.weight"),
            ("embeddings.LayerNorm.beta", "token_embd_norm.bias"),
            (
                "encoder.layer.0.attention.self.query.bias",
                "blk.0.attn_q.bias",
            ),
        ] {
            let source = &tensors
                .iter()
                .find(|(name, _)| *name == format!("{prefix}{hf}"))
                .unwrap()
                .1;
            assert_eq!(g.info(gg).unwrap().ty, GgmlType::F32);
            assert_bits_eq(source, &g.array(gg).unwrap(), gg);
        }
        check_tok_eq(&dir, &g, "Héllo, unable rusting!");
        check_bert_round_trip(&dir, &out, Pooling::Mean, 24, act == "gelu");
    }
}

fn check_refusal(dir: &Path, ty: GgmlType, format_error: bool, expected: &str) {
    let out = dir.join("existing.gguf");
    std::fs::write(&out, b"keep-me").unwrap();
    let err = convert_hf_dir(dir, &out, &ConvertOptions::new(ty)).unwrap_err();
    match (format_error, err) {
        (true, Error::Format(s)) | (false, Error::Unsupported(s)) => {
            assert_eq!(s, format!("HF conversion: {expected}"));
        }
        (_, err) => panic!("wrong error variant for {expected}: {err}"),
    }
    assert_eq!(std::fs::read(&out).unwrap(), b"keep-me");
}

#[test]
fn eurobert_and_jina_config_refusals_preserve_output() {
    let dir = tmp("ext-encoder-bad-config");
    save_tensors(
        &dir.join("model.safetensors"),
        &eurobert_tensors("", V, Dtype::F32),
    );
    let cfg_path = dir.join("config.json");
    let config = format!(
        r#""hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"vocab_size":{V}"#
    );
    for (extra, format_error, expected) in [
        (
            r#""architectures":["ModernBertModel"],"model_type":"modernbert""#,
            false,
            r#"encoder architecture "ModernBertModel" has no GGUF target"#,
        ),
        (
            r#""model_type":"neobert""#,
            false,
            r#"encoder model_type "neobert" has no GGUF target"#,
        ),
        (
            r#""architectures":["EuroBertForSequenceClassification"],"model_type":"eurobert""#,
            false,
            r#"reranker / sequence-classification architecture "EuroBertForSequenceClassification""#,
        ),
        (
            r#""model_type":"jina_bert","sbert_ce_default_activation_function":"Sigmoid""#,
            false,
            "cross-encoder reranker checkpoints",
        ),
        (
            r#""architectures":["BertModel"],"model_type":"eurobert""#,
            false,
            r#"encoder architecture "BertModel" has no GGUF target"#,
        ),
        (
            r#""architectures":["EuroBertModel"],"model_type":"bert""#,
            false,
            r#"encoder architecture "EuroBertModel" has no GGUF target"#,
        ),
        (
            r#""architectures":["JinaBertModel"],"model_type":"roberta""#,
            false,
            r#"encoder architecture "JinaBertModel" has no GGUF target"#,
        ),
        (
            r#""model_type":"eurobert","rope_scaling":{"type":"linear","factor":2}"#,
            false,
            r#"rope_scaling {"type":"linear","factor":2} (RoPE scaling is not converted)"#,
        ),
        (
            r#""model_type":"eurobert","rope_parameters":{"rope_type":"yarn"}"#,
            false,
            r#"rope_parameters {"rope_type":"yarn"} (RoPE scaling is not converted)"#,
        ),
        (
            r#""model_type":"eurobert","head_dim":3"#,
            true,
            "odd head_dim",
        ),
        (
            r#""model_type":"eurobert","hidden_act":"gelu""#,
            false,
            r#"eurobert hidden_act "gelu""#,
        ),
        (
            r#""model_type":"jina-bert-v2","position_embedding_type":"relative_key""#,
            false,
            "non-absolute encoder position_embedding_type",
        ),
        (
            r#""model_type":"jina_bert","position_embedding_type":"absolute""#,
            false,
            r#"jina-bert-v2 requires position_embedding_type "alibi" (got "absolute")"#,
        ),
        (
            r#""model_type":"jina-bert-v2","feed_forward_type":"relu""#,
            false,
            r#"encoder feed_forward_type "relu" is not supported"#,
        ),
        (
            r#""model_type":"jina-bert-v2","hidden_act":"relu""#,
            false,
            r#"encoder hidden_act "relu""#,
        ),
    ] {
        std::fs::write(&cfg_path, format!("{{{config},{extra}}}")).unwrap();
        check_refusal(&dir, GgmlType::F32, format_error, expected);
    }
    for key in [
        "quantization",
        "quantization_config",
        "text_config",
        "vision_config",
        "audio_config",
    ] {
        std::fs::write(
            &cfg_path,
            format!(r#"{{{config},"model_type":"eurobert","{key}":{{}}}}"#),
        )
        .unwrap();
        check_refusal(
            &dir,
            GgmlType::F32,
            false,
            "multimodal or quantised checkpoints",
        );
    }
}

#[test]
fn eurobert_and_jina_tensor_refusals_preserve_output() {
    for (arch, tensors, bad_names) in [
        (
            "eurobert",
            eurobert_tensors("", V, Dtype::F32),
            &[
                "lm_head.weight",
                "layers.0.input_layernorm.bias",
                "norm.bias",
                "embeddings.position_embeddings.weight",
                "embeddings.token_type_embeddings.weight",
            ][..],
        ),
        (
            "jina-bert-v2",
            jina_tensors("bert.", true, Dtype::F32),
            &[
                "bert.embeddings.position_embeddings.weight",
                "bert.encoder.layer.0.attention.self.qkv.weight",
                "bert.encoder.layer.0.mlp.gated_layers_gate.weight",
                "cls.predictions.decoder.weight",
                "cls.weight",
            ][..],
        ),
    ] {
        let dir = tmp("ext-encoder-bad-tensor");
        let cfg = format!(
            r#"{{"model_type":"{arch}","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"num_key_value_heads":{},"intermediate_size":{FF},"vocab_size":{V}}}"#,
            if arch == "eurobert" { HKV } else { H },
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        let weights = dir.join("model.safetensors");
        for bad_name in bad_names {
            let mut modified = tensors.clone();
            modified.push(((*bad_name).into(), arr(&[D], 5, 0.1, 0.0, Dtype::F32)));
            save_tensors(&weights, &modified);
            check_refusal(
                &dir,
                GgmlType::F32,
                false,
                &format!("tensor {bad_name:?} has no GGUF counterpart for {arch}"),
            );
        }
        if arch == "jina-bert-v2" {
            let name = "bert.encoder.layer.0.mlp.gated_layers.weight";
            let mut modified = tensors.clone();
            modified.iter_mut().find(|(n, _)| n == name).unwrap().1 =
                arr(&[FF, D], 7, 0.2, 0.0, Dtype::F32);
            save_tensors(&weights, &modified);
            let expected = format!(
                "tensor {name:?} has shape {:?}, expected {:?}",
                [FF, D],
                [2 * FF, D]
            );
            check_refusal(&dir, GgmlType::F32, true, &expected);
            modified.retain(|(n, _)| n != name);
            save_tensors(&weights, &modified);
            check_refusal(
                &dir,
                GgmlType::F32,
                true,
                "no tensor maps to blk.0.ffn_up.weight",
            );
        }
    }
}

#[test]
fn eurobert_dense_and_narrowing_refusals_preserve_output() {
    let dir = tmp("ext-encoder-bad-dense");
    std::fs::write(
        dir.join("config.json"),
        format!(r#"{{"model_type":"eurobert","hidden_size":{D},"num_hidden_layers":1,"num_attention_heads":{H},"num_key_value_heads":{HKV},"intermediate_size":{FF},"vocab_size":{V}}}"#),
    )
    .unwrap();
    let mut tensors = eurobert_tensors("", V, Dtype::F32);
    let weights = dir.join("model.safetensors");
    save_tensors(&weights, &tensors);
    write_wordpiece_tok(&dir);
    attach_st_layout(&dir, r#"{"pooling_mode_lasttoken":true}"#, Dtype::F32);
    let dense_cfg = dir.join("2_Dense/config.json");
    std::fs::write(
        &dense_cfg,
        r#"{"activation_function":"torch.nn.modules.activation.Tanh"}"#,
    )
    .unwrap();
    check_refusal(
        &dir,
        GgmlType::F32,
        false,
        r#"Dense activation_function "torch.nn.modules.activation.Tanh""#,
    );
    std::fs::write(&dense_cfg, r#"{"activation_function":"torch.nn.Identity"}"#).unwrap();
    for (bad, ty, expected) in [
        (
            f32::NAN,
            GgmlType::F32,
            r#"tensor "embed_tokens.weight" has a non-finite value at 3"#,
        ),
        (
            70_000.0,
            GgmlType::F16,
            r#"tensor "embed_tokens.weight" element 3 (7e4) overflows F16"#,
        ),
    ] {
        let mut values = vec![0.0; V * D];
        values[3] = bad;
        tensors[0].1 = Array::from_slice(&values, &[V, D], Device::Cpu).unwrap();
        save_tensors(&weights, &tensors);
        check_refusal(&dir, ty, false, expected);
    }
}
