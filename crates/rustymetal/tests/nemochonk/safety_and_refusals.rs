//! Fail-closed loader refusals (verbatim pinned strings), all 7 fail-closed runtime sites, and
//! true KV + DSA + GDP-3 memory accounting (`12.0/18.0 KiB/tok`, `27.0/56.25 MiB`).

use crate::{TinyNcSpec, build_tiny_nemochonk_gguf, inner_msg};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value, parse_header};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, KvUse, PagedKvPool};
use rustymetal::nemochonk::{
    DEFAULT_RELU_CLAMP, NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaConfig, NemoChonkExtra,
    NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkMoeConfig,
};
use rustymetal::nn::{Config, LlamaModel};
use rustymetal::Device;

fn load_err(bytes: &[u8]) -> String {
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-refusal", "gguf");
    std::fs::write(&tmp, bytes).unwrap();
    match Gguf::open(&tmp, Device::Cpu).and_then(|g| g.load_model()) {
        Ok(_) => panic!("expected load failure"),
        Err(e) => inner_msg(e),
    }
}

fn load_inline(bytes: &[u8], skip_mtp: bool) -> rustymetal::Result<LlamaModel> {
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-inline-boundary", "gguf");
    std::fs::write(&tmp, bytes).unwrap();
    Gguf::open(&tmp, Device::Cpu)?.load_model_with(GgufLoadOptions { skip_mtp, ..Default::default() })
}

fn assert_inline_refusal(bytes: &[u8], skip_mtp: bool, expected: &str) {
    let err = load_inline(bytes, skip_mtp).err().expect("expected inline MTP load refusal");
    assert_eq!(inner_msg(err), expected, "skip_mtp={skip_mtp}");
}

fn f32_tensors(bytes: &[u8]) -> Vec<(TensorSpec, &[u8])> {
    let header = parse_header(bytes).unwrap();
    header.tensors.into_iter().map(|t| {
        assert_eq!(t.ty, GgmlType::F32);
        let start = header.data_start + t.offset;
        (TensorSpec { name: t.name, ty: t.ty, dims: t.dims }, &bytes[start..start + t.nbytes])
    }).collect()
}

fn write_f32_gguf(metadata: &[(String, Value)], tensors: &[(TensorSpec, &[u8])]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut writer = GgufWriter::new(&mut bytes, metadata, tensors.iter().map(|(t, _)| t.clone()).collect()).unwrap();
    for (tensor, payload) in tensors {
        writer.write_tensor(&payload[..tensor.nbytes().unwrap()]).unwrap();
    }
    writer.finish().unwrap();
    bytes
}

#[test]
fn inline_mtp_reap_expert_counts_and_bias_are_checked_only_when_loading_the_head() {
    let spec = TinyNcSpec { mtp_n_exp: Some(3), ..Default::default() };
    let metadata = [("nemochonk.mtp.expert_count", Value::U32(3))];
    let valid = build_tiny_nemochonk_gguf(&spec, &metadata, |_, _| {}, &[]);
    let inferred = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    for bytes in [&valid, &inferred] {
        let model = load_inline(bytes, false).unwrap();
        let extra = model.nemochonk.as_deref().unwrap();
        assert_eq!(extra.config.moe.num_experts, spec.n_exp);
        assert_eq!(extra.mtp.as_deref().unwrap().moe.exp_probs_b.shape(), [3]);
    }

    let trunk = build_tiny_nemochonk_gguf(&TinyNcSpec { include_mtp: false, ..spec }, &[], |_, _| {}, &[]);
    let baseline = load_inline(&trunk, false).unwrap();
    let prompt = [1, 4, 7];
    let expected_logits = baseline.forward(&prompt, &mut baseline.new_cache(), true).unwrap().to_bits().unwrap();
    let assert_skip = |bytes: &[u8]| {
        let skipped = load_inline(bytes, true).unwrap();
        assert!(skipped.mtp_head().is_none());
        assert_eq!(skipped.config.num_layers, baseline.config.num_layers);
        assert_eq!(skipped.weight_bytes(), baseline.weight_bytes());
        let logits = skipped.forward(&prompt, &mut skipped.new_cache(), true).unwrap();
        assert_eq!(logits.to_bits().unwrap(), expected_logits, "skip_mtp altered trunk logits");
    };
    assert_skip(&valid);

    let header = parse_header(&valid).unwrap();
    for (suffix, count) in [
        ("ffn_up_exps.weight", 2),
        ("ffn_down_exps.weight", 2),
        ("ffn_gate_inp.weight", 2),
        ("exp_probs_b.bias", 2),
    ] {
        let name = format!("blk.5.{suffix}");
        let mut tensors = f32_tensors(&valid);
        let dims = &mut tensors.iter_mut().find(|(t, _)| t.name == name).unwrap().0.dims;
        *dims.last_mut().unwrap() = count;
        let expected = if suffix == "ffn_up_exps.weight" {
            "nemochonk: MTP block 5 expert count mismatch (nemochonk.mtp.expert_count=3, ffn_up_exps=2)".into()
        } else {
            format!("nemochonk: MTP block 5 inconsistent expert count in {name:?} (dims {dims:?}, expected 3)")
        };
        let bytes = write_f32_gguf(&header.metadata, &tensors);
        assert_inline_refusal(&bytes, false, &expected);
        assert_skip(&bytes);
    }

    let wrong_md = build_tiny_nemochonk_gguf(
        &spec, &[("nemochonk.mtp.expert_count", Value::U32(spec.n_exp as u32))], |_, _| {}, &[],
    );
    assert_inline_refusal(&wrong_md, false, &format!(
        "nemochonk: MTP block 5 expert count mismatch (nemochonk.mtp.expert_count={}, ffn_up_exps=3)", spec.n_exp,
    ));
    assert_skip(&wrong_md);

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bytes = build_tiny_nemochonk_gguf(&spec, &metadata, |name, data| {
            if name == "blk.5.exp_probs_b.bias" {
                *data.last_mut().unwrap() = bad;
            }
        }, &[]);
        assert_inline_refusal(&bytes, false, "nemochonk: block 5 exp_probs_b contains non-finite weight");
        assert_skip(&bytes);
    }

    let bad_trunk = build_tiny_nemochonk_gguf(&spec, &metadata, |name, data| {
        if name == "blk.2.exp_probs_b.bias" {
            data[0] = f32::NAN;
        }
    }, &[]);
    for skip_mtp in [false, true] {
        assert_inline_refusal(&bad_trunk, skip_mtp, "nemochonk: block 2 exp_probs_b contains non-finite weight");
    }
}

#[test]
fn inline_mtp_metadata_and_tensor_inventory_refuse_even_with_skip_mtp() {
    let spec = TinyNcSpec::default();
    let per_layer = |values| Value::Array(ArrayValue::U32(values));
    let sparse_moe = "nemochonk: MTP block 5 must be Sparse-MQA + MoE";
    let ff_exp = spec.ff_exp as u32;
    for (metadata, expected) in [
        (vec![("nemochonk.nextn_predict_layers", Value::U32(2))],
         "nemochonk: unsupported nextn_predict_layers 2 (expected 0 or 1)"),
        (vec![("nemochonk.attention.head_count_kv", per_layer(vec![0, 0, 2, 0, 2, 1]))], sparse_moe),
        (vec![("nemochonk.attention.head_count_kv", per_layer(vec![0, 0, 1, 0, 1, 2]))], sparse_moe),
        (vec![("nemochonk.attention.head_count_kv", per_layer(vec![0; 6]))], sparse_moe),
        (vec![
            ("nemochonk.feed_forward_length", per_layer(vec![0, spec.ff_dense as u32, 0, 0, 0, spec.ff_dense as u32])),
            ("nemochonk.expert_feed_forward_length", per_layer(vec![0, 0, ff_exp, 0, ff_exp, 0])),
        ], sparse_moe),
    ] {
        let bytes = build_tiny_nemochonk_gguf(&spec, &metadata, |_, _| {}, &[]);
        for skip_mtp in [false, true] {
            assert_inline_refusal(&bytes, skip_mtp, expected);
        }
    }

    for (suffix, dims, expected) in [
        ("ffn_gate_exps.weight", vec![spec.latent, spec.ff_exp, spec.n_exp],
         "nemochonk: block 5 unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"),
        ("hc_attn_mix.weight", vec![3, 3],
         "GGUF tensor \"blk.5.hc_attn_mix.weight\" has no counterpart in nemochonk"),
        ("hc_moe_read.weight", vec![3],
         "GGUF tensor \"blk.5.hc_moe_read.weight\" has no counterpart in nemochonk"),
    ] {
        let payload = vec![0.0; dims.iter().product()];
        let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[
            (&format!("blk.5.{suffix}"), dims, GgmlType::F32, payload),
        ]);
        for skip_mtp in [false, true] {
            assert_inline_refusal(&bytes, skip_mtp, expected);
        }
    }
}

#[test]
fn inline_mtp_supplies_attention_geometry_for_an_all_gdp_trunk() {
    let spec = TinyNcSpec::default();
    let donor = build_tiny_nemochonk_gguf(&spec, &[
        ("nemochonk.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 0, 0, 0, 0, 1]))),
        ("nemochonk.attention.head_count", Value::Array(ArrayValue::U32(vec![0, 0, 0, 0, 0, spec.h_mqa as u32]))),
    ], |_, _| {}, &[]);
    let trunk = build_tiny_nemochonk_gguf(
        &TinyNcSpec { hkv_mqa: 0, include_mtp: false, ..spec }, &[], |_, _| {}, &[],
    );
    let mut tensors = f32_tensors(&trunk);
    tensors.extend(f32_tensors(&donor).into_iter().filter(|(t, _)| t.name.starts_with("blk.5.")));
    let bytes = write_f32_gguf(&parse_header(&donor).unwrap().metadata, &tensors);
    let model = load_inline(&bytes, false).unwrap();
    let extra = model.nemochonk.as_deref().unwrap();
    assert_eq!(extra.config.blocks.len(), 5);
    assert!(extra.config.blocks.iter().all(|b| b.is_gdp));
    assert_eq!((model.config.num_heads, model.config.num_kv_heads), (spec.h_mqa, 1));
    assert!(model.mtp_head().is_some());
}

#[test]
fn nemochonk_loader_refusals_pinned_strings() {
    let spec = TinyNcSpec::default();

    // 1. Invalid FFN schedule (both dense and MoE non-zero in block 0).
    let bad_sched = build_tiny_nemochonk_gguf(
        &spec,
        &[
            ("nemochonk.feed_forward_length", Value::Array(ArrayValue::U32(vec![32, 32, 0, 0, 0, 0]))),
            ("nemochonk.expert_feed_forward_length", Value::Array(ArrayValue::U32(vec![32, 0, 32, 0, 32, 32]))),
        ],
        |_, _| {},
        &[],
    );
    let e = load_err(&bad_sched);
    assert!(e.starts_with("nemochonk: block 0 invalid FFN schedule:"), "{e}");

    // 2. Non-finite hc_attn_mix, A_log (ssm_a), dt_bias.
    let nan_mix = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |name, d| {
            if name == "blk.0.hc_attn_mix.weight" {
                d[0] = f32::NAN;
            }
        },
        &[],
    );
    assert_eq!(load_err(&nan_mix), "nemochonk: block 0 hc_attn_mix contains non-finite weight");

    let nan_a = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |name, d| {
            if name == "blk.0.ssm_a.weight" {
                d[0] = f32::INFINITY;
            }
        },
        &[],
    );
    assert_eq!(load_err(&nan_a), "nemochonk: block 0 A_log contains non-finite weight");

    let nan_dt = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |name, d| {
            if name == "blk.0.ssm_dt.bias" {
                d[0] = f32::NEG_INFINITY;
            }
        },
        &[],
    );
    assert_eq!(load_err(&nan_dt), "nemochonk: block 0 dt_bias contains non-finite weight");

    // 3. Unexpected ffn_gate_exps.weight on 2-matrix MoE block.
    let gate_exps = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |_, _| {},
        &[(
            "blk.2.ffn_gate_exps.weight",
            vec![spec.latent, spec.ff_exp, spec.n_exp],
            GgmlType::F32,
            vec![0.0; spec.n_exp * spec.ff_exp * spec.latent],
        )],
    );
    assert_eq!(
        load_err(&gate_exps),
        "nemochonk: block 2 unexpected ffn_gate_exps.weight (2-matrix up/down MoE only)"
    );

    // 4. Unsupported router_bias_space ("logit").
    let logit_router = build_tiny_nemochonk_gguf(
        &spec,
        &[("nemochonk.router_bias_space", Value::String("logit".into()))],
        |_, _| {},
        &[],
    );
    assert_eq!(
        load_err(&logit_router),
        "nemochonk: router_bias_space \"logit\" unsupported; only \"score\" is implemented"
    );

    // 5. GDP num_groups != num_heads.
    let bad_groups = build_tiny_nemochonk_gguf(
        &spec,
        &[("nemochonk.ssm.group_count", Value::U32(4))],
        |_, _| {},
        &[],
    );
    assert_eq!(load_err(&bad_groups), "nemochonk: gdp num_groups 4 must equal num_heads 2");

    // 6. Non-zero off-diagonal entry in hc_attn_mix.
    let off_diag = build_tiny_nemochonk_gguf(
        &spec,
        &[],
        |name, d| {
            if name == "blk.0.hc_attn_mix.weight" {
                d[1] = 0.05; // (0, 1)
            }
        },
        &[],
    );
    assert_eq!(load_err(&off_diag), "nemochonk: hc_attn_mix has non-zero off-diagonal entry at (0,1)");

    // 7. Hadamard-folded weights (`prism.hadamard.version`).
    let hadamard = build_tiny_nemochonk_gguf(
        &spec,
        &[("prism.hadamard.version", Value::U32(1))],
        |_, _| {},
        &[],
    );
    assert_eq!(
        load_err(&hadamard),
        "GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented"
    );
    // 8. GDP projection dim not divisible by 3 * num_heads refused verbatim.
    let bad_gdp_div = build_tiny_nemochonk_gguf(
        &spec,
        &[
            ("nemochonk.ssm.time_step_rank", Value::U32(5)),
            ("nemochonk.ssm.group_count", Value::U32(5)),
            ("nemochonk.ssm.inner_size", Value::U32(5 * spec.gdp_dv as u32)),
        ],
        |_, _| {},
        &[],
    );
    let err = load_err(&bad_gdp_div);
    assert!(
        err.contains("nemochonk: GDP projection \"blk.0.attn_k.weight\" dim")
            && err.contains("is not divisible by 3 * 5"),
        "{err}"
    );

    // 9. Unsupported expert_gating_func (!= 2 / SIGMOID) fails closed with Error::Format.
    let bad_gating = build_tiny_nemochonk_gguf(
        &spec,
        &[("nemochonk.expert_gating_func", Value::U32(1))],
        |_, _| {},
        &[],
    );
    let g_err = load_err(&bad_gating);
    assert_eq!(g_err, "nemochonk: unsupported expert_gating_func 1 (expected 2 / SIGMOID)");
}

#[test]
fn nemochonk_7_fail_closed_sites_and_memory_accounting() {
    let spec = TinyNcSpec::default();
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-guards", "gguf");
    std::fs::write(&tmp, &bytes).unwrap();
    let mut model = Gguf::open(&tmp, Device::Cpu).unwrap().load_model().unwrap();

    // Site 1: --kv-window / --kv-quant refused verbatim.
    let win_err = inner_msg(
        model
            .new_cache_with(KvCacheConfig { window: Some(16), ..Default::default() })
            .err()
            .unwrap(),
    );
    assert_eq!(
        win_err,
        "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides"
    );
    let q_err = inner_msg(
        model
            .new_cache_with(KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() })
            .err()
            .unwrap(),
    );
    assert_eq!(
        q_err,
        "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides"
    );

    // Fail-closed steering/tapping, WSP, and abliteration excise gates.
    assert!(matches!(model.steerable_layers(), Err(rustymetal::Error::Unsupported(_))));
    assert!(matches!(model.hidden_states_at(&[1], &[0]), Err(rustymetal::Error::Unsupported(_))));
    assert!(matches!(rustymetal::wsp::check_wsp_supported(&model), Err(rustymetal::Error::Unsupported(_))));
    assert!(matches!(
        rustymetal::abliterate::check_excise_supported(
            &model,
            &rustymetal::abliterate::ExciseConfig::dense_default(model.config.num_layers),
        ),
        Err(rustymetal::Error::Unsupported(_))
    ));

    // Site 2: PagedKvPool refused.
    let pool_err = PagedKvPool::check_eligible(&model, &KvCacheConfig::default()).unwrap_err();
    assert!(
        matches!(pool_err, rustymetal::Error::Unsupported(ref m) if m.contains("paged_kv: model has recurrent state")),
        "expected Unsupported paged_kv recurrent-state refusal, got {pool_err:?}"
    );

    // Site 3 & 4 & 6: forward populates recurrent linear state -> has_recurrent_state() true,
    // and stateless checkpoint slicing/forgetting cannot bypass recurrent state.
    let mut cache = model.new_cache();
    let _ = model.forward(&[1, 2, 3, 4], &mut cache, true).unwrap();
    assert!(cache.has_recurrent_state());
    let trunc_err = cache.truncate_stateless(2).unwrap_err();
    assert!(
        matches!(trunc_err, rustymetal::Error::Unsupported(ref m) if m.contains("truncate_stateless requires a pure-attention cache without recurrent state")),
        "expected Unsupported truncate_stateless refusal, got {trunc_err:?}"
    );

    // Site 5: check_draft_arch refuses NemoChonk as target or draft.
    let draft_err = rustymetal::serve::check_draft_arch(&model, &model, KvCacheConfig::default()).unwrap_err();
    assert!(
        matches!(draft_err, rustymetal::Error::Unsupported(ref m) if m.contains("--draft-model needs an attention-only target")),
        "expected Unsupported check_draft_arch refusal, got {draft_err:?}"
    );

    // Site 7 (Slice 3): valid Pixtral mmproj attaches cleanly; NeoX rotary mismatch fails closed.
    let mm_path = build_tiny_pixtral_mmproj(spec.d, None);
    let tok = rustymetal::tokenizer::Tokenizer::from_json(
        &rustymetal::json::parse(r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"[IMG]":1,"[IMG_END]":2},"merges":[]}}"#).unwrap(),
    )
    .unwrap();
    let bad_mm = build_tiny_pixtral_mmproj(spec.d, Some(("clip.vision.rope_type", Value::String("neox".into()))));
    let vis_err = inner_msg(
        rustymetal::vision::attach(&mut model, &tok, &bad_mm, rustymetal::ExecMode::Exact, (None, None))
            .err()
            .unwrap(),
    );
    assert_eq!(vis_err, "mmproj: pixtral rotary pair layout mismatch for nemochonk");
    let store = rustymetal::vision::attach(&mut model, &tok, &mm_path, rustymetal::ExecMode::Exact, (None, None)).unwrap();
    assert!(store.has_vision() && model.media.is_some());

    // True memory accounting: Nano (8 MQA + 32 GDP) = 12.0 KiB/tok & >= 27.0 MiB GDP;
    // Flash (12 MQA + 40 GDP) = 18.0 KiB/tok & >= 56.25 MiB GDP.
    reconfigure_for_accounting(&mut model, 40, 8, 24, 4, 3072);
    let est_nano = model.kv_estimate(1, 1024, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert_eq!(est_nano.bytes_per_token, 12_288, "Nano must be exactly 12.0 KiB/tok (8 KiB KV + 4 KiB FP32 DSA, 0 B pool)");
    let est_nano_1 = model.kv_estimate(1, 1, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert!(est_nano_1.bytes >= 27 * 1024 * 1024, "Nano GDP-3 + 3-row conv must be >= 27 MiB, got {}", est_nano_1.bytes);

    reconfigure_for_accounting(&mut model, 52, 12, 40, 8, 5632);
    let est_flash = model.kv_estimate(1, 1024, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert_eq!(est_flash.bytes_per_token, 18_432, "Flash must be exactly 18.0 KiB/tok (12 KiB KV + 6 KiB FP32 DSA, 0 B pool)");
    let est_flash_1 = model.kv_estimate(1, 1, &KvCacheConfig::default(), KvUse::PromptThenDecode);
    assert!(est_flash_1.bytes >= 56 * 1024 * 1024, "Flash GDP-3 + 3-row conv must be >= 56 MiB, got {}", est_flash_1.bytes);
}

fn reconfigure_for_accounting(model: &mut LlamaModel, n_blocks: usize, n_attn: usize, gdp_h: usize, dsa_h: usize, d: usize) {
    let mut blocks = Vec::with_capacity(n_blocks);
    for i in 0..n_blocks {
        blocks.push(NemoChonkBlockSpec { is_gdp: i >= n_attn, ffn: Some(NemoChonkFfnKind::Moe(4096)) });
    }
    let nc = NemoChonkConfig {
        num_streams: 3,
        blocks,
        gdp: NemoChonkGdpConfig {
            num_groups: gdp_h, num_heads: gdp_h, k_head_dim: 128, v_head_dim: 64, conv_kernel: 4, num_householder: 3, decay_min: None,
        },
        dsa: NemoChonkDsaConfig { num_heads: dsa_h, head_dim: 128, top_k: 2048, norm_eps: 1e-6 },
        moe: NemoChonkMoeConfig {
            num_experts: 512, num_experts_per_tok: 10, latent_size: 768, shared_experts: 1,
            norm_topk_prob: true, routed_scale: 3.16, router_bias_space: "score".into(), relu_clamp: DEFAULT_RELU_CLAMP,
        },
        unemb_logits_in_fp32: true,
    };
    model.config = Config {
        hidden_size: d, num_layers: n_blocks, num_heads: 16, num_kv_heads: 1, head_dim: 256,
        intermediate_size: 4096, vocab_size: 262_144, rms_norm_eps: 1e-5, rope_theta: 10000.0,
        rope_scaling: rustymetal::rope::Scaling::None, tie_word_embeddings: Some(false),
        quantization: None, moe: None, hybrid: None, language_model_prefix: false,
        layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    model.nemochonk = Some(Box::new(NemoChonkExtra { config: nc, head_read: [0.33; 3], layers: Vec::new(), mtp: None }));
}

fn build_tiny_pixtral_mmproj(proj_dim: usize, extra_md: Option<(&str, Value)>) -> crate::tmp_path::TmpPath {
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-pixtral", "gguf");
    let (v_d, v_ff, ps) = (16usize, 32usize, 4usize);
    let mut md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.projector_type".into(), Value::String("pixtral".into())),
        ("clip.vision.patch_size".into(), Value::U32(ps as u32)),
        ("clip.vision.embedding_length".into(), Value::U32(v_d as u32)),
        ("clip.vision.feed_forward_length".into(), Value::U32(v_ff as u32)),
        ("clip.vision.projection_dim".into(), Value::U32(proj_dim as u32)),
        ("clip.vision.block_count".into(), Value::U32(1)),
        ("clip.vision.attention.head_count".into(), Value::U32(2)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-5)),
        ("clip.vision.spatial_merge_size".into(), Value::U32(2)),
        ("clip.vision.image_mean".into(), Value::Array(ArrayValue::F32(vec![0.5, 0.5, 0.5]))),
        ("clip.vision.image_std".into(), Value::Array(ArrayValue::F32(vec![0.5, 0.5, 0.5]))),
    ];
    if let Some((k, v)) = extra_md {
        md.push((k.into(), v));
    }
    let mut specs = Vec::new();
    let mut payloads = Vec::new();
    let mut add = |name: &str, dims: Vec<usize>, val: f32| {
        let n: usize = dims.iter().product();
        payloads.push(vec![val; n].into_iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        specs.push(TensorSpec { name: name.into(), ty: GgmlType::F32, dims });
    };
    add("v.patch_embd.weight", vec![ps, ps, 3, v_d], 0.01);
    add("v.pre_ln.weight", vec![v_d], 1.0);
    add("v.blk.0.ln1.weight", vec![v_d], 1.0);
    add("v.blk.0.attn_q.weight", vec![v_d, v_d], 0.01);
    add("v.blk.0.attn_k.weight", vec![v_d, v_d], 0.01);
    add("v.blk.0.attn_v.weight", vec![v_d, v_d], 0.01);
    add("v.blk.0.attn_out.weight", vec![v_d, v_d], 0.01);
    add("v.blk.0.ln2.weight", vec![v_d], 1.0);
    add("v.blk.0.ffn_gate.weight", vec![v_d, v_ff], 0.01);
    add("v.blk.0.ffn_up.weight", vec![v_d, v_ff], 0.01);
    add("v.blk.0.ffn_down.weight", vec![v_ff, v_d], 0.01);
    add("mm.input_norm.weight", vec![v_d], 1.0);
    add("mm.patch_merger.weight", vec![4 * v_d, v_d], 0.01);
    add("mm.1.weight", vec![v_d, proj_dim], 0.01);
    add("mm.2.weight", vec![proj_dim, proj_dim], 0.01);
    add("v.token_embd.img_break", vec![proj_dim], 0.05);

    let mut bytes = Vec::new();
    let mut w = GgufWriter::new(&mut bytes, &md, specs).unwrap();
    for p in &payloads {
        w.write_tensor(p).unwrap();
    }
    w.finish().unwrap();
    std::fs::write(&tmp, &bytes).unwrap();
    tmp
}
