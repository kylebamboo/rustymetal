#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Regression tests for `prune-reap` container/MTP fail-closed invariants (Fix Packet `4f78046e`):
//! 1. Stripped-`nextn` GGUF (`nextn_predict_layers > 0`) `reap-collect` -> `reap-slice` round-trip
//!    + `--top-k` fallback `{arch}.expert_feed_forward_length` materialization.
//! 2. Unloaded trailing MoE MTP GGUF upfront `Error::Unsupported` refusal on `reap-collect`.
//! 3. Loaded MoE MTP `--ctx <= D_mtp` / short-calibration `Error::InvalidArgument` refusal
//!    + concurrent non-collecting thread isolation (`is_active()` TLS check).
//! 4. Legacy split-expert Mixtral GGUF (`blk.{b}.ffn_{gate,up,down}.{e}.weight`) & trailing
//!    `b >= block_count` GGUF MoE `E2.10` fail-closed refusals.
//! 5. HF trailing `b >= num_hidden_layers` MoE & unknown `mlp.gate.*` / `block_sparse_moe.gate.*`
//!    router companion `E2.10` refusals + Mixtral `num_experts_per_tok` insertion on `--top-k`.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use reference::rng::Rng;
use rustymetal::deepseek2::{
    DeepSeek2Config, DeepSeek2Extra, DeepSeek2MtpBlock, DeepSeek2MtpHead, MlaBlock, MlaQueryProj,
};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::json;
use rustymetal::moe::{Experts, SparseMoe, V3RoutingConfig};
use rustymetal::nn::{Config, FeedForward, Linear, LlamaModel, Weights};
use rustymetal::prune::reap::{
    REAP_SCHEMA, ReapArtifact, ReapBlock, ReapCriterion, ReapCriterionMeta, ReapModelMeta,
    TokenWeight,
};
use rustymetal::prune::reap_collect::{ReapCollectOptions, collect_reap_model, collect_reap_path};
use rustymetal::prune::reap_slice::{ReapSliceOptions, reap_slice_path};
use rustymetal::{Array, Device, Error};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tmp_path::TmpPath;

fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn slice_opts(keep_experts: usize, top_k: Option<usize>) -> ReapSliceOptions {
    ReapSliceOptions {
        keep_experts,
        criterion: ReapCriterion::ReapMean,
        top_k,
        allow_unnormalized_softmax: false,
        on_tensor: None,
    }
}

fn base_reap(arch: &str, bc: usize, e: usize, k: usize, blocks: Vec<Option<ReapBlock>>) -> ReapArtifact {
    ReapArtifact {
        schema: REAP_SCHEMA.into(),
        model: ReapModelMeta {
            arch: arch.into(),
            block_count: bc,
            expert_count: e,
            expert_used_count: k,
            hidden_size: 16,
        },
        total_tokens: 8,
        criterion_meta: ReapCriterionMeta {
            renormalize_router_weights: true,
            gemma4_single_scale: false,
            inkling2_loop_pass_norm: false,
            nemotron_h_latent_norm: false,
            token_weight: TokenWeight::None,
        },
        blocks,
    }
}

fn write_gguf(path: &Path, meta: &[(String, Value)], tensors: &[(String, GgmlType, Vec<usize>, Vec<u8>)]) {
    let specs = tensors
        .iter()
        .map(|(n, ty, d, _)| TensorSpec { name: n.clone(), ty: *ty, dims: d.clone() })
        .collect();
    let mut w = GgufWriter::new(Vec::new(), meta, specs).unwrap();
    for (_, _, _, data) in tensors {
        w.write_tensor(data).unwrap();
    }
    std::fs::write(path, w.finish().unwrap()).unwrap();
}

fn write_st(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut h = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut off = 0usize;
    for (name, dt, shape, bytes) in entries {
        let end = off + bytes.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        h.push(',');
        json::write_string(name, &mut h);
        h.push_str(&format!(
            ":{{\"dtype\":{dt:?},\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            sh.join(",")
        ));
        off = end;
    }
    h.push('}');
    let mut hb = h.into_bytes();
    hb.resize(hb.len().div_ceil(8) * 8, b' ');
    let mut out = (hb.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hb);
    for (_, _, _, b) in entries {
        out.extend_from_slice(b);
    }
    std::fs::write(path, out).unwrap();
}

fn build_tiny_qwen3_moe_hf(dir: &Path, ne: usize, tk: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let (v, d, hd, im) = (704usize, 16usize, 8usize, 8usize);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":16,"moe_intermediate_size":{im},"num_experts":{ne},"num_experts_per_tok":{tk},"norm_topk_prob":true,"mlp_only_layers":[0],"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0}}"#
        ),
    )
    .unwrap();
    let fix = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut tok = json::parse_bytes(&std::fs::read(fix.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let json::Json::Object(o) = &mut tok
        && let Some((_, json::Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(json::Json::as_str) != Some("é"));
    }
    std::fs::write(dir.join("tokenizer.json"), tok.to_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token":"<|im_end|>"}"#).unwrap();

    let mut rng = Rng::new(2026);
    let mut mk = |sh: &[usize], sc: f32, b: f32| -> Vec<u8> {
        f32b(&(0..sh.iter().product::<usize>()).map(|_| b + rng.uniform(-sc, sc)).collect::<Vec<_>>())
    };
    let mut entries: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), "F32", vec![v, d], mk(&[v, d], 0.2, 0.0)),
        ("model.norm.weight".into(), "F32", vec![d], mk(&[d], 0.05, 1.0)),
    ];
    for l in 0..2 {
        for (n, sh, sc, b) in [
            ("input_layernorm.weight", vec![d], 0.05, 1.0),
            ("post_attention_layernorm.weight", vec![d], 0.05, 1.0),
            ("self_attn.q_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.k_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.v_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.o_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.q_norm.weight", vec![hd], 0.05, 1.0),
            ("self_attn.k_norm.weight", vec![hd], 0.05, 1.0),
        ] {
            entries.push((format!("model.layers.{l}.{n}"), "F32", sh.clone(), mk(&sh, sc, b)));
        }
    }
    for (p, sh) in [("gate_proj", vec![16, d]), ("up_proj", vec![16, d]), ("down_proj", vec![d, 16])] {
        entries.push((format!("model.layers.0.mlp.{p}.weight"), "F32", sh.clone(), mk(&sh, 0.2, 0.0)));
    }
    entries.push(("model.layers.1.mlp.gate.weight".into(), "F32", vec![ne, d], mk(&[ne, d], 0.4, 0.0)));
    for e in 0..ne {
        for (p, sh) in [("gate_proj", vec![im, d]), ("up_proj", vec![im, d]), ("down_proj", vec![d, im])] {
            entries.push((format!("model.layers.1.mlp.experts.{e}.{p}.weight"), "F32", sh.clone(), mk(&sh, 0.2, 0.0)));
        }
    }
    let raw: Vec<(&str, &str, &[usize], &[u8])> =
        entries.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
    write_st(&dir.join("model.safetensors"), &raw);
}

#[test]
fn gguf_stripped_nextn_round_trip_and_unloaded_moe_mtp_refusal() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-reap-edge-mtp", "root");
    let hf_dir = work.join("qwen3-moe-hf");
    build_tiny_qwen3_moe_hf(&hf_dir, 4, 2);
    let base_gguf = work.join("base.gguf");
    let mut conv_opts = ConvertOptions::new(GgmlType::F32);
    conv_opts.pre_tokenizer = Some("qwen2".into());
    convert_hf_dir(&hf_dir, &base_gguf, &conv_opts).unwrap();

    let g_base = Gguf::open_with_buffer_limit(&base_gguf, Device::Cpu, 0).unwrap();
    let base_tensors: Vec<(String, GgmlType, Vec<usize>, Vec<u8>)> = g_base
        .tensors()
        .iter()
        .map(|t| (t.name.clone(), t.ty, t.dims.clone(), g_base.raw_bytes(&t.name).unwrap()))
        .collect();

    // (1a) Stripped-nextn GGUF (block_count = 3, nextn_predict_layers = 1, trailing blk.2 has no MoE
    // tensors; omit expert_feed_forward_length while setting feed_forward_length = 8 * 2 = 16 so
    // `--top-k 1` also verifies Should-fix #7 materializing expert_feed_forward_length = 8).
    let mut stripped_meta = Vec::new();
    for (k, v) in &g_base.header().metadata {
        if k == "qwen3moe.block_count" {
            stripped_meta.push((k.clone(), Value::U32(3)));
        } else if k == "qwen3moe.feed_forward_length" {
            stripped_meta.push((k.clone(), Value::U32(16)));
        } else if k != "qwen3moe.expert_feed_forward_length" {
            stripped_meta.push((k.clone(), v.clone()));
        }
    }
    stripped_meta.push(("qwen3moe.nextn_predict_layers".into(), Value::U32(1)));
    let mut stripped_tensors = base_tensors.clone();
    let trailing_norm = f32b(&[1.0_f32; 16]);
    stripped_tensors.push(("blk.2.attn_norm.weight".into(), GgmlType::F32, vec![16], trailing_norm.clone()));
    let stripped_gguf = work.join("stripped-nextn.gguf");
    write_gguf(&stripped_gguf, &stripped_meta, &stripped_tensors);

    let calib = work.join("calib.txt");
    std::fs::write(&calib, "Hello world from stripped nextn calibration!").unwrap();
    let reap_json = work.join("stripped.reap.json");
    let art = collect_reap_path(&stripped_gguf, &calib, &reap_json, Device::Cpu, &ReapCollectOptions::default()).unwrap();
    assert_eq!(art.model.block_count, 3);
    assert_eq!(art.blocks.len(), 3);
    assert!(art.blocks[0].is_none() && art.blocks[1].is_some() && art.blocks[2].is_none());

    let sliced_gguf = work.join("stripped-sliced.gguf");
    let rep = reap_slice_path(&stripped_gguf, &reap_json, &sliced_gguf, &slice_opts(2, Some(1))).unwrap();
    assert_eq!((rep.kept_experts, rep.eff_top_k, rep.moe_blocks_sliced), (2, 1, 1));
    let g_sliced = Gguf::open(&sliced_gguf, Device::Cpu).unwrap();
    assert_eq!(g_sliced.get("qwen3moe.block_count"), Some(&Value::U32(3)));
    assert_eq!(g_sliced.get("qwen3moe.nextn_predict_layers"), Some(&Value::U32(1)));
    assert_eq!(g_sliced.get("qwen3moe.expert_count"), Some(&Value::U32(2)));
    assert_eq!(g_sliced.get("qwen3moe.expert_used_count"), Some(&Value::U32(1)));
    assert_eq!(g_sliced.get("qwen3moe.expert_feed_forward_length"), Some(&Value::U32(8)));
    assert_eq!(g_sliced.raw_bytes("blk.2.attn_norm.weight").unwrap(), trailing_norm);
    let reloaded = g_sliced.load_model().unwrap();
    assert_eq!(reloaded.moe_geometry(), (2, 1));
    assert_eq!(reloaded.forward(&[3, 4, 5], &mut reloaded.new_cache(), true).unwrap().shape(), [1, 704]);

    // (1b) Unloaded trailing MoE MTP GGUF fails closed upfront with Error::Unsupported without writing output.
    let mut unloaded_moe_tensors = base_tensors;
    unloaded_moe_tensors.push(("blk.2.ffn_gate_inp.weight".into(), GgmlType::F32, vec![16, 4], vec![0u8; 256]));
    unloaded_moe_tensors.push(("blk.2.ffn_down_exps.weight".into(), GgmlType::F32, vec![8, 16, 4], vec![0u8; 2048]));
    let unloaded_gguf = work.join("unloaded-moe-mtp.gguf");
    write_gguf(&unloaded_gguf, &stripped_meta, &unloaded_moe_tensors);

    let bad_out = work.join("never-written.reap.json");
    match collect_reap_path(&unloaded_gguf, &calib, &bad_out, Device::Cpu, &ReapCollectOptions::default()) {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("blk.2.ffn_gate_inp.weight"), "{msg}"),
        other => panic!("expected Error::Unsupported on unloaded MoE MTP block, got {other:?}"),
    }
    assert!(!bad_out.exists());
}

#[test]
fn loaded_moe_mtp_refuses_ctx_1_and_short_tokens_and_isolates_concurrent_threads() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (d, hd, e, k, im, v) = (8usize, 4usize, 4usize, 2usize, 4usize, 16usize);
    let mk_arr = |seed: u64, sh: &[usize]| -> Array {
        let mut r = Rng::new(seed);
        let vals: Vec<f32> = (0..sh.iter().product::<usize>()).map(|_| r.uniform(-0.25, 0.25)).collect();
        Array::from_slice(&vals, sh, Device::Cpu).unwrap()
    };
    let mk_lin = |s: u64, o: usize, i: usize| Linear::Dense { w: mk_arr(s, &[o, i]), bias: None };
    let mk_exps = |s: u64, no: usize, ni: usize| Experts::Dense { w: mk_arr(s, &[e, no, ni]) };
    let cfg = Config {
        hidden_size: d, num_layers: 0, num_heads: 2, num_kv_heads: 2, head_dim: hd, intermediate_size: im,
        vocab_size: v, rms_norm_eps: 1e-6, rope_theta: 10000.0, rope_scaling: rustymetal::rope::Scaling::None,
        tie_word_embeddings: Some(true), quantization: None, moe: None, hybrid: None, language_model_prefix: false,
        layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    let build_ds = || {
        let map = HashMap::from([
            ("model.embed_tokens.weight".into(), mk_arr(1, &[v, d])),
            ("model.norm.weight".into(), Array::from_slice(&vec![1.0; d], &[d], Device::Cpu).unwrap()),
        ]);
        let mut m = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(map), Device::Cpu).unwrap();
        m.config.num_layers = 1;
        let mk_norm = |dim: usize, base: &LlamaModel| {
            let mut n = base.norm.clone();
            n.weight = Array::from_slice(&vec![1.0; dim], &[dim], Device::Cpu).unwrap();
            n
        };
        let mk_mla = |s: u64, base: &LlamaModel| {
            let smoe = SparseMoe {
                router: mk_lin(s, e, d), gate: mk_exps(s + 1, im, d), up: mk_exps(s + 2, im, d),
                down: mk_exps(s + 3, d, im), top_k: k, norm_topk_prob: true, sigmoid_pre_input: false,
                v3_routing: V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 2, topk_group: 1 },
                exp_probs_b: None, shared: None,
            };
            MlaBlock {
                input_norm: mk_norm(d, base), q_proj: MlaQueryProj::Direct(mk_lin(s + 4, 8, d)),
                kv_a: mk_lin(s + 5, 6, d), kv_a_norm: mk_norm(4, base), w_uk: mk_arr(s + 6, &[2, 2, 4]),
                w_uv: mk_arr(s + 7, &[2, 4, 2]), o_proj: mk_lin(s + 8, d, 4), post_attn_norm: mk_norm(d, base),
                mlp: FeedForward::Moe(Box::new(smoe)),
            }
        };
        let l0 = mk_mla(10, &m);
        let mtp0 = DeepSeek2MtpBlock {
            enorm: mk_norm(d, &m), hnorm: mk_norm(d, &m), eh_proj: mk_lin(20, d, 2 * d),
            block: mk_mla(21, &m), head_norm: None, head_proj: None,
        };
        m.deepseek2 = Some(Box::new(DeepSeek2Extra {
            config: DeepSeek2Config {
                q_lora_rank: None, kv_lora_rank: 4, qk_nope_head_dim: 2, qk_rope_head_dim: 2,
                v_head_dim: 2, num_heads: 2, attn_scale: 0.5, rope_traditional: true, mistral4: false,
                exact_moe_down: false,
            },
            layers: vec![l0],
            mtp: Some(Box::new(DeepSeek2MtpHead { blocks: vec![mtp0] })),
        }));
        m
    };

    let ds_m = build_ds();
    // --ctx 1 on MoE MTP depth 1 -> InvalidArgument
    assert!(matches!(
        collect_reap_model(&ds_m, &[3, 5, 7, 9], &ReapCollectOptions { ctx: 1, ..Default::default() }),
        Err(Error::InvalidArgument(ref msg)) if msg.contains("MoE MTP depth 1")
    ));
    // usable.len() == 1 (<= D_mtp) -> InvalidArgument
    assert!(matches!(
        collect_reap_model(&ds_m, &[3], &ReapCollectOptions::default()),
        Err(Error::InvalidArgument(ref msg)) if msg.contains("MoE MTP depth 1")
    ));
    assert!(matches!(
        collect_reap_model(&ds_m, &[3, 5, 7], &ReapCollectOptions { max_tokens: Some(1), ..Default::default() }),
        Err(Error::InvalidArgument(ref msg)) if msg.contains("MoE MTP depth 1")
    ));

    // --ctx 2 with 2 tokens succeeds and records token_passes > 0 on every MoE block; concurrent
    // non-collecting threads stay isolated from the collecting thread's TLS session.
    let baseline = collect_reap_model(&ds_m, &[3, 5], &ReapCollectOptions { ctx: 2, ..Default::default() }).unwrap();
    assert_eq!(baseline.blocks[0].as_ref().unwrap().token_passes, 2);
    assert_eq!(baseline.blocks[1].as_ref().unwrap().token_passes, 1);

    let ds_other = build_ds();
    let expected_hidden = ds_other.hidden_states(&[3, 5]).unwrap().to_bits().unwrap();
    std::thread::scope(|s| {
        let t1 = s.spawn(|| {
            for _ in 0..8 {
                let art = collect_reap_model(&ds_m, &[3, 5], &ReapCollectOptions { ctx: 2, ..Default::default() }).unwrap();
                assert_eq!(art, baseline);
            }
        });
        let t2 = s.spawn(|| {
            for _ in 0..16 {
                assert_eq!(ds_other.hidden_states(&[3, 5]).unwrap().to_bits().unwrap(), expected_hidden);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();
    });
}

#[test]
fn gguf_legacy_split_expert_mixtral_and_trailing_moe_fail_closed_e2_10() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-reap-edge-gguf-e210", "root");
    let reap_p = work.join("mixtral.reap.json");
    let reap = base_reap(
        "llama",
        1,
        4,
        2,
        vec![Some(ReapBlock { token_passes: 4, fire: vec![1; 4], wsum: vec![9.0, 2.0, 8.0, 1.0] })],
    );
    std::fs::write(&reap_p, reap.to_json_bytes().unwrap()).unwrap();

    // (3a) Legacy split-expert Mixtral GGUF (`blk.0.ffn_gate.0.weight`, etc.) fails closed with verbatim E2.10.
    let mix_meta = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(1)),
        ("llama.expert_count".into(), Value::U32(4)),
        ("llama.expert_used_count".into(), Value::U32(2)),
    ];
    let mut mix_tensors = vec![("blk.0.ffn_gate_inp.weight".into(), GgmlType::F32, vec![16, 4], vec![0u8; 256])];
    for e in 0..4 {
        for p in ["ffn_gate", "ffn_up", "ffn_down"] {
            mix_tensors.push((format!("blk.0.{p}.{e}.weight"), GgmlType::F32, vec![32, 16], vec![0u8; 2048]));
        }
    }
    let mix_gguf = work.join("mixtral-split.gguf");
    write_gguf(&mix_gguf, &mix_meta, &mix_tensors);
    let mix_out = work.join("mixtral-out.gguf");
    assert_eq!(
        reap_slice_path(&mix_gguf, &reap_p, &mix_out, &slice_opts(2, Some(2))).unwrap_err(),
        Error::Unsupported(
            "reap-slice: unrecognized expert tensor \"blk.0.ffn_gate.0.weight\" (dims=[32, 16], type=F32); refusing to copy unsliced".into()
        )
    );
    assert!(!mix_out.exists());

    // (3b) Trailing `b >= spec.block_count`: dense `blk.1.ffn_gate.weight` copies verbatim (not misclassified
    // as split-expert), whereas routed MoE `blk.1.ffn_gate_inp.weight` or `blk.1.ffn_down_exps.weight` fails closed with E2.10.
    let dense_tail_gguf = work.join("trailing-dense.gguf");
    write_gguf(
        &dense_tail_gguf,
        &mix_meta,
        &[
            ("blk.0.ffn_gate_inp.weight".into(), GgmlType::F32, vec![16, 4], vec![1u8; 256]),
            ("blk.0.ffn_down_exps.weight".into(), GgmlType::F32, vec![16, 8, 4], vec![2u8; 2048]),
            ("blk.1.ffn_gate.weight".into(), GgmlType::F32, vec![32, 16], vec![0x33u8; 2048]),
        ],
    );
    let dense_tail_out = work.join("trailing-dense-out.gguf");
    reap_slice_path(&dense_tail_gguf, &reap_p, &dense_tail_out, &slice_opts(2, Some(2))).unwrap();
    let g_ok = Gguf::open_with_buffer_limit(&dense_tail_out, Device::Cpu, 0).unwrap();
    assert_eq!(g_ok.raw_bytes("blk.1.ffn_gate.weight").unwrap(), vec![0x33u8; 2048]);

    let moe_tail_gguf = work.join("trailing-moe.gguf");
    write_gguf(
        &moe_tail_gguf,
        &mix_meta,
        &[
            ("blk.0.ffn_gate_inp.weight".into(), GgmlType::F32, vec![16, 4], vec![1u8; 256]),
            ("blk.0.ffn_down_exps.weight".into(), GgmlType::F32, vec![16, 8, 4], vec![2u8; 2048]),
            ("blk.1.ffn_gate_inp.weight".into(), GgmlType::F32, vec![16, 4], vec![3u8; 256]),
        ],
    );
    assert_eq!(
        reap_slice_path(&moe_tail_gguf, &reap_p, &work.join("no-tail.gguf"), &slice_opts(2, Some(2))).unwrap_err(),
        Error::Unsupported(
            "reap-slice: unrecognized expert tensor \"blk.1.ffn_gate_inp.weight\" (dims=[16, 4], type=F32); refusing to copy unsliced".into()
        )
    );
}

#[test]
fn hf_trailing_moe_and_router_companion_fail_closed_e2_10_and_mixtral_topk_config() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-reap-edge-hf-e210", "root");
    let reap_p = work.join("hf.reap.json");
    let reap = base_reap(
        "qwen3_moe",
        1,
        4,
        2,
        vec![Some(ReapBlock { token_passes: 4, fire: vec![1; 4], wsum: vec![7.0, 1.0, 8.0, 2.0] })],
    );
    std::fs::write(&reap_p, reap.to_json_bytes().unwrap()).unwrap();
    let cfg_1l = r#"{"model_type":"qwen3_moe","num_hidden_layers":1,"num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":true}"#;

    // (4a) Trailing `b >= num_hidden_layers` MoE tensors fail closed with verbatim E2.10 (both router/fused and ModuleList).
    for (tag, extra_name, extra_shape, extra_bytes) in [
        ("tail-router", "model.layers.1.mlp.gate.weight", &[4usize, 16][..], vec![0u8; 256]),
        ("tail-mlist", "model.layers.1.mlp.experts.0.gate_proj.weight", &[8usize, 16][..], vec![0u8; 512]),
        ("gate-scale", "model.layers.0.mlp.gate.weight_scale_inv", &[1usize, 1][..], vec![0u8; 4]),
        ("bsm-scale", "model.layers.0.block_sparse_moe.gate.weight_scale_inv", &[1usize, 1][..], vec![0u8; 4]),
    ] {
        let d = work.join(tag);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), cfg_1l).unwrap();
        write_st(
            &d.join("model.safetensors"),
            &[
                ("model.layers.0.mlp.gate.weight", "F32", &[4, 16], &[0u8; 256]),
                ("model.layers.0.mlp.experts.gate_up_proj", "F32", &[4, 16, 16], &[0u8; 4096]),
                ("model.layers.0.mlp.experts.down_proj", "F32", &[4, 16, 8], &[0u8; 2048]),
                (extra_name, "F32", extra_shape, &extra_bytes),
            ],
        );
        let out_d = work.join(format!("{tag}-out"));
        assert_eq!(
            reap_slice_path(&d, &reap_p, &out_d, &slice_opts(2, Some(2))).unwrap_err(),
            Error::Unsupported(format!(
                "reap-slice: unrecognized expert tensor {extra_name:?} (dims={extra_shape:?}, type=F32); refusing to copy unsliced"
            ))
        );
        assert!(!out_d.exists());
    }

    // (4b) Mixtral HF config omitting `num_experts_per_tok` (defaulting to 2) materializes
    // `"num_experts_per_tok": 1` when sliced with `--top-k 1`, while keeping non-MoE trailing tensors intact.
    let mix_dir = work.join("mixtral-hf");
    std::fs::create_dir_all(&mix_dir).unwrap();
    std::fs::write(
        mix_dir.join("config.json"),
        r#"{"model_type":"mixtral","num_hidden_layers":1,"num_local_experts":4}"#,
    )
    .unwrap();
    write_st(
        &mix_dir.join("model.safetensors"),
        &[
            ("model.layers.0.block_sparse_moe.gate.weight", "F32", &[4, 16], &[1u8; 256]),
            ("model.layers.0.block_sparse_moe.switch_mlp.gate_proj.weight", "F32", &[4, 8, 16], &[2u8; 2048]),
            ("model.layers.0.block_sparse_moe.switch_mlp.up_proj.weight", "F32", &[4, 8, 16], &[3u8; 2048]),
            ("model.layers.0.block_sparse_moe.switch_mlp.down_proj.weight", "F32", &[4, 16, 8], &[4u8; 2048]),
            ("model.layers.1.eh_proj.weight", "F32", &[16, 16], &[0x55u8; 1024]),
        ],
    );
    let mix_out = work.join("mixtral-hf-k2");
    reap_slice_path(&mix_dir, &reap_p, &mix_out, &slice_opts(2, Some(1))).unwrap();
    let out_cfg = json::parse_bytes(&std::fs::read(mix_out.join("config.json")).unwrap()).unwrap();
    assert_eq!(out_cfg.get("num_local_experts").and_then(json::Json::as_u64), Some(2));
    assert_eq!(out_cfg.get("num_experts_per_tok").and_then(json::Json::as_u64), Some(1));
}

#[test]
fn nemochonk_reap_copies_gguf_mtp_and_stamps_its_own_expert_count() {
    let dir = TmpPath::dir("reap-edge", "nc-gguf");
    let src = dir.join("in.gguf");
    let dst = dir.join("out.gguf");
    let md = [
        ("general.architecture".into(), Value::String("nemochonk".into())),
        ("nemochonk.block_count".into(), Value::U32(2)),
        ("nemochonk.nextn_predict_layers".into(), Value::U32(1)),
        ("nemochonk.expert_count".into(), Value::U32(4)),
        ("nemochonk.expert_used_count".into(), Value::U32(1)),
    ];
    let trunk = f32b(&(0..16).map(|i| i as f32).collect::<Vec<_>>());
    let draft: Vec<u8> = (0..6 * 17 * 2).map(|i| i as u8).collect();
    let tensors = [
        ("blk.0.ffn_up_exps.weight".into(), GgmlType::F32, vec![2, 2, 4], trunk.clone()),
        ("blk.0.ffn_latent_down.weight".into(), GgmlType::F32, vec![2, 2], trunk[..16].to_vec()),
        ("blk.1.ffn_up_exps.weight".into(), GgmlType::MXFP4, vec![32, 2, 6], draft.clone()),
        ("blk.1.nextn.eh_proj.weight".into(), GgmlType::F32, vec![2, 2], trunk[..16].to_vec()),
        ("blk.1.nextn.ffn_gate_inp.weight".into(), GgmlType::F32, vec![2, 6], trunk[..48].to_vec()),
        ("blk.1.exp_probs_b.bias".into(), GgmlType::F32, vec![6], trunk[..24].to_vec()),
    ];
    write_gguf(&src, &md, &tensors);
    let mut block = ReapBlock::new_zeroed(4);
    block.token_passes = 8;
    block.fire = vec![2; 4];
    block.wsum = vec![1.0, 4.0, 2.0, 3.0];
    let mut reap = base_reap("nemochonk", 1, 4, 1, vec![Some(block)]);
    reap.criterion_meta.nemotron_h_latent_norm = true;
    let reap_path = TmpPath::new("reap-edge", "reap.json");
    std::fs::write(&reap_path, reap.to_json_bytes().unwrap()).unwrap();
    reap_slice_path(&src, &reap_path, &dst, &slice_opts(2, None)).unwrap();
    let out = Gguf::open(&dst, Device::Cpu).unwrap();
    assert_eq!(out.get("nemochonk.expert_count"), Some(&Value::U32(2)));
    assert_eq!(out.get("nemochonk.mtp.expert_count"), Some(&Value::U32(6)));
    assert_eq!(out.get("nemochonk.nextn_predict_layers"), Some(&Value::U32(1)));
    assert_eq!(out.info("blk.1.ffn_up_exps.weight").unwrap().dims, [32, 2, 6]);
    assert_eq!(out.raw_bytes("blk.1.ffn_up_exps.weight").unwrap(), draft);
    assert_eq!(out.raw_bytes("blk.1.nextn.eh_proj.weight").unwrap(), trunk[..16]);
    assert_eq!(out.raw_bytes("blk.0.ffn_up_exps.weight").unwrap(), [trunk[16..32].to_vec(), trunk[48..64].to_vec()].concat());
    let bad = dir.join("bad.gguf");
    let mut bad_md = md.to_vec();
    bad_md.push(("nemochonk.mtp.expert_count".into(), Value::U32(5)));
    write_gguf(&bad, &bad_md, &tensors);
    let before = std::fs::read(&dst).unwrap();
    assert_eq!(
        reap_slice_path(&bad, &reap_path, &dst, &slice_opts(2, None)).unwrap_err(),
        Error::Format("reap-slice: inconsistent NemoChonk MTP expert count in \"blk.1.ffn_up_exps.weight\"".into()),
    );
    assert_eq!(std::fs::read(&dst).unwrap(), before);
    for i in [4, 5] {
        let mut mismatched = tensors.clone();
        let (name, _, shape, bytes) = &mut mismatched[i];
        *shape.last_mut().unwrap() = 4;
        bytes.truncate(shape.iter().product::<usize>() * 4);
        let diagnostic = format!("reap-slice: inconsistent NemoChonk MTP expert count in {name:?}");
        write_gguf(&bad, &md, &mismatched);
        assert_eq!(reap_slice_path(&bad, &reap_path, &dst, &slice_opts(2, None)).unwrap_err(), Error::Format(diagnostic));
        assert_eq!(std::fs::read(&dst).unwrap(), before);
    }
}

#[test]
fn nemochonk_reap_preserves_hf_mtp_after_flat_trunk_layers() {
    let src = TmpPath::dir("reap-edge", "nc-hf");
    let dst = TmpPath::new("reap-edge", "nc-hf-out");
    std::fs::write(src.join("config.json"), r#"{"model_type":"nemotron_shortcut","num_hidden_layers":2,"hybrid_layer_pattern":"M*E","moe":{"num_experts":4,"num_experts_per_tok":1}}"#).unwrap();
    let router = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let draft_router = f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let draft = f32b(&[21.0, -15.0]);
    let trunk = f32b(&[4.0, 3.0]);
    write_st(&src.join("model.safetensors"), &[
        ("layers.2.gate.weight", "F32", &[4, 1], &router),
        ("layers.2.gate.qscale_weight", "F32", &[4, 1], &router),
        ("layers.2.routed_expert_down_proj.weight", "F32", &[2, 1], &trunk),
        ("layers.2.experts.3.w1.weight", "F32", &[2, 1], &trunk),
        ("layers.3.gate.weight", "F32", &[6, 1], &draft_router),
        ("layers.3.experts.5.w1.weight", "F32", &[2, 1], &draft),
    ]);
    let reap_path = write_nemochonk_hf_reap();
    reap_slice_path(&src, &reap_path, &dst, &slice_opts(2, None)).unwrap();
    let sh = rustymetal::safetensors::SafeTensors::open(dst.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(sh.info("layers.2.gate.qscale_weight").unwrap().shape, [2, 1]);
    assert_eq!(sh.raw_bytes("layers.2.gate.qscale_weight").unwrap(), f32b(&[2.0, 4.0]));
    assert_eq!(sh.raw_bytes("layers.2.experts.1.w1.weight").unwrap(), trunk);
    assert_eq!(sh.raw_bytes("layers.3.experts.5.w1.weight").unwrap(), draft);
    assert_eq!(sh.raw_bytes("layers.3.gate.weight").unwrap(), draft_router);
    let cfg = json::parse_bytes(&std::fs::read(dst.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg.get("moe").unwrap().get("num_experts").unwrap().as_u64(), Some(2));
    assert_eq!(cfg.get("nemochonk.mtp.expert_count").unwrap().as_u64(), Some(6));
}

fn write_nemochonk_hf_reap() -> TmpPath {
    let mut block = ReapBlock::new_zeroed(4);
    block.token_passes = 8;
    block.fire = vec![2; 4];
    block.wsum = vec![1.0, 4.0, 2.0, 3.0];
    let mut reap = base_reap("nemochonk", 2, 4, 1, vec![None, Some(block)]);
    reap.criterion_meta.nemotron_h_latent_norm = true;
    let reap_path = TmpPath::new("reap-edge", "reap.json");
    std::fs::write(&reap_path, reap.to_json_bytes().unwrap()).unwrap();
    reap_path
}

#[test]
fn nemochonk_reap_refuses_invalid_hf_trunk_gate_companions() {
    let dir = TmpPath::dir("reap-edge", "nc-hf-gate");
    let dst = dir.join("out");
    let reap = write_nemochonk_hf_reap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"nemochonk","num_hidden_layers":2,"num_experts":4,"num_experts_per_tok":1}"#).unwrap();
    for (name, dims) in [
        ("layers.1.gate.weight_scale_inv", &[4, 1][..]),
        ("layers.1.gate.bias", &[4][..]),
        ("layers.1.gate.qscale_weight", &[][..]),
        ("layers.1.gate.qscale_weight", &[1][..]),
        ("layers.1.gate.qscale_weight", &[3, 1][..]),
    ] {
        write_st(&dir.join("model.safetensors"), &[
            ("layers.1.gate.weight", "F32", &[4, 1], &[0; 16]),
            ("layers.1.routed_expert_down_proj.weight", "F32", &[2, 1], &[0; 8]),
            (name, "F32", dims, &vec![0; 4 * dims.iter().product::<usize>()]),
        ]);
        assert_eq!(
            reap_slice_path(&dir, &reap, &dst, &slice_opts(2, None)).unwrap_err(),
            Error::Unsupported(format!(
                "reap-slice: unrecognized expert tensor {name:?} (dims={dims:?}, type=F32); refusing to copy unsliced"
            )),
        );
        assert!(!dst.exists());
    }
}

#[test]
fn nemochonk_reap_preserves_named_hf_mtp_and_checks_counts() {
    let dir = TmpPath::dir("reap-edge", "nc-hf-named-mtp");
    let reap = write_nemochonk_hf_reap();
    let config = |extra: &str| {
        std::fs::write(dir.join("config.json"), format!(
            r#"{{"model_type":"nemochonk","num_hidden_layers":2,"hybrid_layer_pattern":"M*E","num_experts":4,"num_experts_per_tok":1{extra}}}"#
        )).unwrap();
    };
    let router = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let draft_router = f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let draft = f32b(&[21.0, -15.0]);
    let vision = f32b(&[1.0]);
    let tensors = [
        ("model.layers.1.gate.weight", "F32", &[4, 1][..], router.as_slice()),
        ("model.layers.1.gate.qscale_weight", "F32", &[4][..], router.as_slice()),
        ("model.layers.1.routed_expert_down_proj.weight", "F32", &[2, 1][..], draft.as_slice()),
        ("mtp_layers.0.gate.weight", "F32", &[6, 1][..], draft_router.as_slice()),
        ("model.mtp_layers.0.experts.5.w1.weight", "F32", &[2, 1][..], draft.as_slice()),
        ("language_model.mtp_layers.0.router_biases", "F32", &[6][..], draft_router.as_slice()),
        ("vision_encoder.layers.22.gate.bias", "F32", &[1][..], vision.as_slice()),
    ];
    config("");
    let shard = dir.join("model.safetensors");
    write_st(&shard, &tensors);
    let dst = dir.join("out");
    reap_slice_path(&dir, &reap, &dst, &slice_opts(2, None)).unwrap();
    let sh = rustymetal::safetensors::SafeTensors::open(dst.join("model.safetensors"), Device::Cpu).unwrap();
    assert_eq!(sh.info("model.layers.1.gate.qscale_weight").unwrap().shape, [2]);
    assert_eq!(sh.raw_bytes("model.layers.1.gate.qscale_weight").unwrap(), f32b(&[2.0, 4.0]));
    for (name, _, shape, bytes) in &tensors[3..] {
        assert_eq!(sh.info(name).unwrap().shape, *shape);
        assert_eq!(sh.raw_bytes(name).unwrap(), *bytes);
    }
    let cfg = json::parse_bytes(&std::fs::read(dst.join("config.json")).unwrap()).unwrap();
    assert_eq!(cfg.get("nemochonk.mtp.expert_count").unwrap().as_u64(), Some(6));

    let refused = dir.join("refused");
    let check_error = |name| {
        assert_eq!(
            reap_slice_path(&dir, &reap, &refused, &slice_opts(2, None)).unwrap_err(),
            Error::Format(format!("reap-slice: inconsistent NemoChonk MTP expert count in {name:?}")),
        );
        assert!(!refused.exists());
    };
    config(r#","nemochonk.mtp.expert_count":5"#);
    check_error("mtp_layers.0.gate.weight");
    config("");
    let mut mismatched = tensors;
    mismatched[5] = ("language_model.mtp_layers.0.router_biases", "F32", &[4], &router);
    write_st(&shard, &mismatched);
    check_error("language_model.mtp_layers.0.router_biases");
}
