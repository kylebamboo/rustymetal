#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 2 (`prune-reap`) contract suite (`docs/FP_CONTRACT_PRUNE.md`).

#[path = "support/tmp_path.rs"]
mod tmp_path;

use kernels::metal::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE};
use reference::rng::Rng;
use rustymetal::deepseek2::{
    DeepSeek2Config, DeepSeek2Extra, DeepSeek2MtpBlock, DeepSeek2MtpHead, MlaBlock, MlaQueryProj,
};
use rustymetal::gemma4::{Gemma4Config, Gemma4Extra, Gemma4LayerExtra, Gemma4MoeBranch};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value, parse_header};
use rustymetal::gguf_write::{GgufWriter, TensorSpec, request_interrupt};
use rustymetal::hf_to_gguf::TensorHook;
use rustymetal::inkling2::{
    Inkling2AttnKind, Inkling2Config, Inkling2Controller, Inkling2Extra, Inkling2Layer,
    Inkling2LoopConfig, Inkling2LoopLayer, Inkling2Moe, ShortConvWeight,
};
use rustymetal::json;
use rustymetal::moe::{Experts, SparseMoe, V3RoutingConfig};
use rustymetal::nemotron_h::{NemotronHConfig, NemotronHExtra, NhBlock, NhKind, NhMixer, NhMoe};
use rustymetal::nn::{
    Attention, Block, Config, FeedForward, Linear, LlamaModel, Mixer, Mlp, Projections, Weights,
};
use rustymetal::preflight::PeakMemTracer;
use rustymetal::prune::reap::{
    MAX_REAP_JSON_BYTES, REAP_SCHEMA, ReapArtifact, ReapBlock, ReapCriterion, ReapCriterionMeta,
    ReapModelMeta, ReapModelSpec, TokenWeight,
};
use rustymetal::prune::reap_collect::{
    ReapCollectOptions, ReapNormMode, accumulate_reap_step_t0, collect_reap_model,
    collect_reap_path, filter_valid_calibration_tokens,
};
use rustymetal::prune::reap_slice::{
    IMATRIX_INVALIDATION_WARNING, ReapSliceOptions, reap_slice_path, refuse_shared_expert_slice,
};
use rustymetal::prune::safetensors_stream::StreamReader;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Error, ExecMode};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::{Arc, Mutex};
use tmp_path::TmpPath;

static GLOBAL_LOCK: Mutex<()> = Mutex::new(());

fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn slice_opts(keep_experts: usize, top_k: Option<usize>) -> ReapSliceOptions {
    ReapSliceOptions { keep_experts, criterion: ReapCriterion::ReapMean, top_k, allow_unnormalized_softmax: false, on_tensor: None }
}

fn write_gguf(path: &Path, meta: &[(&str, Value)], tensors: &[(&str, GgmlType, &[usize], &[u8])]) {
    let md: Vec<(String, Value)> = meta.iter().map(|(k, v)| ((*k).into(), v.clone())).collect();
    let specs = tensors
        .iter()
        .map(|(n, ty, d, _)| TensorSpec { name: (*n).into(), ty: *ty, dims: d.to_vec() })
        .collect();
    let mut w = GgufWriter::new(Vec::new(), &md, specs).unwrap();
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
        h.push_str(&format!(":{{\"dtype\":{dt:?},\"shape\":[{}],\"data_offsets\":[{off},{end}]}}", sh.join(",")));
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

fn base_reap(arch: &str, bc: usize, e: usize, k: usize, blocks: Vec<Option<ReapBlock>>) -> ReapArtifact {
    ReapArtifact {
        schema: REAP_SCHEMA.into(),
        model: ReapModelMeta { arch: arch.into(), block_count: bc, expert_count: e, expert_used_count: k, hidden_size: 16 },
        total_tokens: 8,
        criterion_meta: ReapCriterionMeta {
            renormalize_router_weights: true,
            gemma4_single_scale: arch == "gemma4",
            inkling2_loop_pass_norm: arch == "inkling2_loop",
            nemotron_h_latent_norm: false,
            token_weight: TokenWeight::None,
        },
        blocks,
    }
}

#[test]
fn reap_t0_accumulator_hex_goldens_left_association_and_e2_15() {
    let (w0, s0) = (0.3_f32, -0.7_f32);
    let (c_hit, norm_hit) = (1..500u32)
        .map(|st| {
            let c = f32::from_bits(0x3fb3_3333 + st * 17);
            (c, reference::ops::sqrt_f64(1.0 + f64::from(c) * f64::from(c)))
        })
        .find(|&(_, nm)| ((f64::from(w0) * f64::from(s0.abs())) * nm).to_bits() != (f64::from(w0) * (f64::from(s0.abs()) * nm)).to_bits())
        .unwrap();
    let mut blk = ReapBlock::new_zeroed(2);
    accumulate_reap_step_t0(&mut blk, 0, 0, 1, 1, 2, 2, &[1], &[w0], &[1.0, c_hit], Some(&[1.0, s0]), ReapNormMode::None).unwrap();
    let want_left = ((f64::from(w0) * f64::from(s0.abs())) * norm_hit).to_bits();
    let wrong_right = (f64::from(w0) * (f64::from(s0.abs()) * norm_hit)).to_bits();
    assert_ne!(want_left, wrong_right);
    assert_eq!(blk.wsum[1].to_bits(), want_left);

    let mut b_plain = ReapBlock::new_zeroed(3);
    let idx = [2u32, 0, 0, 1];
    let w = [0.625_f32, 0.375, 0.25, 0.75];
    let y = [3.0_f32, 4.0, -0.5, 1.25, -2.5, 0.75, 0.1, 0.2, 0.3, -1.5, 0.5, 2.25];
    let scales = [1.5_f32, -0.5, 2.0];
    accumulate_reap_step_t0(&mut b_plain, 4, 100, 2, 2, 3, 3, &idx, &w, &y, Some(&scales), ReapNormMode::None).unwrap();
    assert_eq!((b_plain.token_passes, b_plain.fire.as_slice()), (2, &[2, 1, 1][..]));
    assert_eq!(
        b_plain.wsum.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        vec![0x3ffc_4a66_90e3_ff3f, 0x3ff0_8000_0000_0000, 0x4019_1feb_9f2b_f46c]
    );

    let (mut ba, mut bb) = (ReapBlock::new_zeroed(1), ReapBlock::new_zeroed(1));
    accumulate_reap_step_t0(&mut ba, 0, 0, 1, 1, 4, 1, &[0], &[0.3], &[1.0e8, 1.0, 1.0, 1.0], None, ReapNormMode::None).unwrap();
    accumulate_reap_step_t0(&mut bb, 0, 0, 1, 1, 4, 1, &[0], &[0.3], &[1.0, 1.0, 1.0, 1.0e8], None, ReapNormMode::None).unwrap();
    assert_ne!(ba.wsum[0].to_bits(), bb.wsum[0].to_bits());

    let aux = [3.0_f32, 4.0, 0.5, -0.5];
    let (mut b_pass, mut b_post) = (ReapBlock::new_zeroed(3), ReapBlock::new_zeroed(3));
    accumulate_reap_step_t0(&mut b_pass, 1, 0, 2, 2, 3, 3, &idx, &w, &y, None, ReapNormMode::Inkling2PassNorm { h_pre_norm: &aux, d_hidden: 2 }).unwrap();
    accumulate_reap_step_t0(&mut b_post, 1, 0, 2, 2, 3, 3, &idx, &w, &y, None, ReapNormMode::PostNorm { y_combined: &aux, d_hidden: 2 }).unwrap();
    assert_eq!(b_pass.wsum[0].to_bits(), 0x3fd6_5b7e_2c24_d034);
    assert_eq!(b_post.wsum[0].to_bits(), 0x3fdf_9e3d_3029_5d30);

    let snap = b_plain.clone();
    let mut bad_y = y;
    bad_y[9] = f32::NAN;
    assert_eq!(
        accumulate_reap_step_t0(&mut b_plain, 7, 50, 2, 2, 3, 3, &idx, &w, &bad_y, None, ReapNormMode::None).unwrap_err(),
        Error::Format("reap-collect: non-finite value (NaN) in expert_output at block 7 (expert 1, token 51); aborting without writing output".into())
    );
    assert_eq!(b_plain, snap);
}

#[test]
fn reap_schema_deepseek2_size() {
    let (bc, e) = (61usize, 256usize);
    let mut rng = Rng::new(0x5eed_2026);
    let blocks = (0..bc)
        .map(|b| {
            (b >= 3).then(|| ReapBlock {
                token_passes: 32768,
                fire: (0..e).map(|i| ((b * 31 + i * 7) % 4096) as u64).collect(),
                wsum: (0..e).map(|i| if i == 0 { f64::from_bits(1) } else { f64::from(rng.uniform(0.0, 1000.0)) + (i as f64) * 1e-13 }).collect(),
            })
        })
        .collect();
    let art = base_reap("deepseek2", bc, e, 8, blocks);
    let bytes = art.to_json_bytes().unwrap();
    assert!(bytes.len() < 450_000 && bytes.len() <= MAX_REAP_JSON_BYTES, "len={}", bytes.len());
    let parsed = ReapArtifact::from_json_bytes(&bytes, None).unwrap();
    for (a, b) in art.blocks.iter().flatten().zip(parsed.blocks.iter().flatten()) {
        assert_eq!((a.token_passes, &a.fire), (b.token_passes, &b.fire));
        for (x, y) in a.wsum.iter().zip(&b.wsum) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    let huge = base_reap(
        "deepseek2",
        80,
        768,
        8,
        (0..80)
            .map(|b| Some(ReapBlock {
                token_passes: 1,
                fire: vec![123_456_789; 768],
                wsum: (0..768).map(|i| 1.234_567_890_123_456_7e-100 + (b * 768 + i) as f64 * 1e-105).collect(),
            }))
            .collect(),
    );
    match huge.to_json_bytes() {
        Err(Error::Format(m)) => assert!(m.starts_with("reap-collect: REAP artifact is ") && m.ends_with(" bytes, over the 1048576-byte limit"), "{m}"),
        other => panic!("expected E2.13, got {:?}", other.err()),
    }
}

#[test]
fn reap_reader_and_selection_refusals_e2_1_to_e2_9_e2_14_e2_16_and_grouped_ties() {
    let spec = ReapModelSpec {
        block_count: 2, expert_count: 8, expert_used_count: 4, block_is_moe: vec![false, true],
        n_group: 2, topk_group: 1, supports_grouped_selection: true,
        is_gemma4: false, is_inkling2_loop: false, is_nemotron_h_latent: false,
    };
    let blk = ReapBlock {
        token_passes: 10,
        fire: vec![0, 2, 10, 2, 1, 5, 5, 4],
        wsum: vec![0.0, 10.0, 20.0, 10.0, 9.0, 15.0, 15.0, 4.0],
    };
    let art = base_reap("deepseek2", 2, 8, 4, vec![None, Some(blk)]);
    assert_eq!(art.select_experts(&spec, 4, Some(2), ReapCriterion::ReapMean).unwrap().keep_per_block[1].as_deref(), Some(&[1, 3, 4, 5][..]));
    assert_eq!(art.select_experts(&spec, 4, Some(2), ReapCriterion::ReapMass).unwrap().keep_per_block[1].as_deref(), Some(&[1, 2, 5, 6][..]));

    let mut bad = spec.clone();
    bad.block_count = 3;
    bad.block_is_moe.push(true);
    assert_eq!(art.validate_for_model(&bad).unwrap_err(), Error::Format("reap-slice: REAP block_count 2 != model 3".into()));
    let mut bad = spec.clone();
    bad.expert_count = 16;
    assert_eq!(art.validate_for_model(&bad).unwrap_err(), Error::Format("reap-slice: REAP expert_count 8 != model 16".into()));
    let mut bad = spec.clone();
    bad.block_is_moe = vec![true, true];
    assert_eq!(art.validate_for_model(&bad).unwrap_err(), Error::Format("reap-slice: block 0 is null in REAP file but model block is MoE".into()));
    let mut bad = spec.clone();
    bad.block_is_moe = vec![false, false];
    assert_eq!(art.validate_for_model(&bad).unwrap_err(), Error::Format("reap-slice: block 1 is present in REAP file but model block is dense".into()));

    let mut g4_spec = spec.clone();
    g4_spec.is_gemma4 = true;
    assert_eq!(art.validate_for_model(&g4_spec).unwrap_err(), Error::Format("reap-slice: criterion_meta.gemma4_single_scale is false, model requires true".into()));
    let mut bad_renorm = art.clone();
    bad_renorm.criterion_meta.renormalize_router_weights = false;
    assert_eq!(bad_renorm.validate_for_model(&spec).unwrap_err(), Error::Format("reap-slice: criterion_meta.renormalize_router_weights is false, model requires true".into()));

    for (k_keep, tk, msg) in [
        (0, Some(1), "reap-slice: --keep-experts 0 is outside 1..=8"),
        (9, Some(1), "reap-slice: --keep-experts 9 is outside 1..=8"),
        (3, Some(1), "reap-slice: --keep-experts 3 is not a multiple of moe n_group 2"),
        (4, None, "reap-slice: --top-k 4 is outside 1..=2"),
        (4, Some(0), "reap-slice: --top-k 0 is outside 1..=2"),
    ] {
        assert_eq!(art.select_experts(&spec, k_keep, tk, ReapCriterion::ReapMean).unwrap_err(), Error::InvalidArgument(msg.into()));
    }

    let mut nan_art = art;
    nan_art.blocks[1].as_mut().unwrap().wsum[6] = f64::INFINITY;
    assert_eq!(
        nan_art.select_experts(&spec, 4, Some(2), ReapCriterion::ReapMean).unwrap_err(),
        Error::Format("reap-slice: criterion score is non-finite for block 1 expert 6".into())
    );
}

fn build_tiny_qwen3_moe_hf(dir: &Path, ne: usize, tk: usize, fused_v5: bool, multishard: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let (v, d, hd, im, sh_im) = (704usize, 16usize, 8usize, 8usize, 8usize);
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3MoeForCausalLM"],"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":16,"moe_intermediate_size":{im},"shared_expert_intermediate_size":{sh_im},"num_experts":{ne},"num_experts_per_tok":{tk},"norm_topk_prob":false,"mlp_only_layers":[0],"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0}}"#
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

    let mut rng = Rng::new(777);
    let mut mk = |sh: &[usize], sc: f32, b: f32| -> Vec<u8> {
        f32b(&(0..sh.iter().product::<usize>()).map(|_| b + rng.uniform(-sc, sc)).collect::<Vec<_>>())
    };
    let mut s1 = vec![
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
            s1.push((format!("model.layers.{l}.{n}"), "F32", sh.clone(), mk(&sh, sc, b)));
        }
    }
    for (p, sh) in [("gate_proj", vec![16, d]), ("up_proj", vec![16, d]), ("down_proj", vec![d, 16])] {
        s1.push((format!("model.layers.0.mlp.{p}.weight"), "F32", sh.clone(), mk(&sh, 0.2, 0.0)));
    }
    s1.push(("model.layers.1.mlp.gate.weight".into(), "F32", vec![ne, d], mk(&[ne, d], 0.5, 0.0)));
    for (p, sh) in [("gate_proj", vec![sh_im, d]), ("up_proj", vec![sh_im, d]), ("down_proj", vec![d, sh_im])] {
        s1.push((format!("model.layers.1.mlp.shared_expert.{p}.weight"), "F32", sh.clone(), mk(&sh, 0.2, 0.0)));
    }
    s1.push(("model.layers.1.mlp.shared_expert_gate.weight".into(), "F32", vec![1, d], mk(&[1, d], 0.2, 0.0)));

    let mut s2: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
    if fused_v5 {
        s2.push(("model.layers.1.mlp.experts.gate_up_proj".into(), "F32", vec![ne, 2 * im, d], mk(&[ne, 2 * im, d], 0.3, 0.0)));
        s2.push(("model.layers.1.mlp.experts.down_proj".into(), "F32", vec![ne, d, im], mk(&[ne, d, im], 0.3, 0.0)));
    } else {
        for e in 0..ne {
            let sc = 0.1 + 0.15 * (e as f32);
            for (p, sh) in [("gate_proj", vec![im, d]), ("up_proj", vec![im, d]), ("down_proj", vec![d, im])] {
                s2.push((format!("model.layers.1.mlp.experts.{e}.{p}.weight"), "F32", sh.clone(), mk(&sh, sc, 0.0)));
            }
        }
    }

    if multishard {
        let r1: Vec<(&str, &str, &[usize], &[u8])> = s1.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        let r2: Vec<(&str, &str, &[usize], &[u8])> = s2.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        write_st(&dir.join("model-00001-of-00002.safetensors"), &r1);
        write_st(&dir.join("model-00002-of-00002.safetensors"), &r2);
        let wm: Vec<String> = s1.iter().map(|(n, ..)| format!("{n:?}:\"model-00001-of-00002.safetensors\""))
            .chain(s2.iter().map(|(n, ..)| format!("{n:?}:\"model-00002-of-00002.safetensors\"")))
            .collect();
        std::fs::write(dir.join("model.safetensors.index.json"), format!(r#"{{"metadata":{{"total_size":1024}},"weight_map":{{{}}}}}"#, wm.join(","))).unwrap();
    } else {
        s1.extend(s2);
        let r: Vec<(&str, &str, &[usize], &[u8])> = s1.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        write_st(&dir.join("model.safetensors"), &r);
    }
}

#[test]
fn reap_collect_cpu_gpu_zero_ulp_bos_filter_unpadded_tail_e2_17_and_hf_slice() {
    let _guard = GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-reap-e2e-hf", "root");
    let hf_dir = work.join("qwen3-moe-mlist");
    build_tiny_qwen3_moe_hf(&hf_dir, 4, 2, false, true);

    let mut fast_model = LlamaModel::load(&hf_dir, Device::Cpu).unwrap();
    fast_model.exec_mode = ExecMode::Fast;
    assert_eq!(
        collect_reap_model(&fast_model, &[10, 11, 12], &ReapCollectOptions::default()).unwrap_err(),
        Error::Unsupported("reap-collect: ExecMode::Fast is outside the T2 contract; use the default Exact mode".into())
    );

    let tok = Tokenizer::from_file(hf_dir.join("tokenizer.json")).unwrap();
    let calib = work.join("calib.txt");
    let sample = "<|im_end|>Hello world from REAP pruning!<|im_end|>";
    std::fs::write(&calib, sample).unwrap();
    let raw_ids = tok.encode(sample, false).unwrap();
    let filtered = filter_valid_calibration_tokens(&tok, &raw_ids, &[0, 1, 2]);
    assert!(!filtered.is_empty() && filtered.len() < raw_ids.len() && filtered.iter().all(|&id| !tok.is_special_token(id) && id > 2));

    for tw in [TokenWeight::None, TokenWeight::PostNorm] {
        let opts = ReapCollectOptions { ctx: 3, max_tokens: Some(5), token_weight: tw, arch_override: None };
        let (oc, og) = (work.join(format!("c-{}.json", tw.as_str())), work.join(format!("g-{}.json", tw.as_str())));
        let ac = collect_reap_path(&hf_dir, &calib, &oc, Device::Cpu, &opts).unwrap();
        let ag = collect_reap_path(&hf_dir, &calib, &og, Device::Gpu, &opts).unwrap();
        assert_eq!(std::fs::read(&oc).unwrap(), std::fs::read(&og).unwrap());
        assert_eq!((ac.total_tokens, ac.blocks[0].is_none(), ac.blocks[1].as_ref().unwrap().token_passes), (5, true, 5));
        assert_eq!(ac, ag);
    }

    let m_cpu = LlamaModel::load(&hf_dir, Device::Cpu).unwrap();
    let base_bits = m_cpu.hidden_states(&filtered[..4]).unwrap().to_bits().unwrap();
    let _ = collect_reap_model(&m_cpu, &filtered[..4], &ReapCollectOptions::default()).unwrap();
    assert_eq!(base_bits, m_cpu.hidden_states(&filtered[..4]).unwrap().to_bits().unwrap());

    let reap_json = work.join("c-none.json");
    let sliced_hf = work.join("qwen3-moe-sliced");
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let cli = Command::new(bin)
        .args(["prune", "reap-slice", "--input", hf_dir.to_str().unwrap(), "--reap", reap_json.to_str().unwrap(), "--output", sliced_hf.to_str().unwrap(), "--keep-experts", "2", "--top-k", "1", "--allow-unnormalized-softmax"])
        .output()
        .unwrap();
    assert!(cli.status.success(), "{}", String::from_utf8_lossy(&cli.stderr));
    assert!(String::from_utf8_lossy(&cli.stderr).contains(IMATRIX_INVALIDATION_WARNING));

    let scfg = json::parse_bytes(&std::fs::read(sliced_hf.join("config.json")).unwrap()).unwrap();
    assert_eq!((scfg.get("num_experts").and_then(json::Json::as_u64), scfg.get("num_experts_per_tok").and_then(json::Json::as_u64)), (Some(2), Some(1)));
    let shard2 = StreamReader::open(sliced_hf.join("model-00002-of-00002.safetensors")).unwrap();
    assert!(shard2.info("model.layers.1.mlp.experts.0.gate_proj.weight").is_some());
    assert!(shard2.info("model.layers.1.mlp.experts.1.down_proj.weight").is_some());
    assert!(shard2.info("model.layers.1.mlp.experts.2.gate_proj.weight").is_none());
    let loaded = LlamaModel::load(&sliced_hf, Device::Cpu).unwrap();
    assert_eq!(loaded.forward(&[3, 4, 5], &mut loaded.new_cache(), true).unwrap().shape(), [1, 704]);

    let v5_dir = work.join("qwen3-moe-v5");
    build_tiny_qwen3_moe_hf(&v5_dir, 4, 2, true, false);
    let v5_out = work.join("qwen3-moe-v5-sliced");
    let rep = reap_slice_path(&v5_dir, &reap_json, &v5_out, &ReapSliceOptions { allow_unnormalized_softmax: true, ..slice_opts(2, Some(2)) }).unwrap();
    assert_eq!((rep.kept_experts, rep.sliced_tensors, rep.dropped_tensors), (2, 3, 0));
    assert_eq!(LlamaModel::load(&v5_out, Device::Cpu).unwrap().moe_geometry(), (2, 2));
}

#[test]
fn reap_slice_gguf_gemma4_inkling2_nemotron_gpt_oss_mtp_16k_align_and_e2_10_to_e2_12() {
    let work = TmpPath::dir("prune-reap-gguf", "root");
    let g4_in = work.join("gemma4.gguf");
    let mk_q4 = |tag: u8| -> Vec<u8> { (0..4u8).flat_map(|e| vec![tag.wrapping_add(e * 11); 72]).collect() };
    let (g_exps, u_exps, d_exps) = (mk_q4(0x10), mk_q4(0x20), mk_q4(0x30));
    let router_w = f32b(&(0..128).map(|i| i as f32 * 0.01).collect::<Vec<_>>());
    let router_in_sc = f32b(&(0..32).map(|i| 1.0 + i as f32 * 0.1).collect::<Vec<_>>());
    let down_sc = f32b(&[0.25, -0.5, 0.75, -1.25]);
    write_gguf(
        &g4_in,
        &[
            ("general.architecture", Value::String("gemma4".into())),
            ("general.alignment", Value::U32(16384)),
            ("gemma4.block_count", Value::U32(1)),
            ("gemma4.expert_count", Value::U32(4)),
            ("gemma4.expert_used_count", Value::U32(2)),
        ],
        &[
            ("token_embd.weight", GgmlType::F32, &[32, 8], &vec![0x42; 1024]),
            ("blk.0.ffn_gate_inp.weight", GgmlType::F32, &[32, 4], &router_w),
            ("blk.0.ffn_gate_inp.scale", GgmlType::F32, &[32], &router_in_sc),
            ("blk.0.ffn_gate_exps.weight", GgmlType::Q4_0, &[32, 4, 4], &g_exps),
            ("blk.0.ffn_up_exps.weight", GgmlType::Q4_0, &[32, 4, 4], &u_exps),
            ("blk.0.ffn_down_exps.weight", GgmlType::Q4_0, &[32, 4, 4], &d_exps),
            ("blk.0.ffn_down_exps.scale", GgmlType::F32, &[4], &down_sc),
        ],
    );
    let g4_reap = base_reap("gemma4", 1, 4, 2, vec![Some(ReapBlock { token_passes: 4, fire: vec![1, 4, 1, 4], wsum: vec![1.0, 40.0, 2.0, 28.0] })]);
    let g4_reap_p = work.join("g4.reap.json");
    std::fs::write(&g4_reap_p, g4_reap.to_json_bytes().unwrap()).unwrap();

    let g4_orig = std::fs::read(&g4_in).unwrap();
    assert_eq!(
        reap_slice_path(&g4_in, &g4_reap_p, &g4_in, &slice_opts(2, None)).unwrap_err(),
        Error::InvalidArgument(format!("output {} is one of the input files", g4_in.display()))
    );
    assert_eq!(std::fs::read(&g4_in).unwrap(), g4_orig);

    let g4_out = work.join("gemma4-k2.gguf");
    reap_slice_path(&g4_in, &g4_reap_p, &g4_out, &slice_opts(2, Some(1))).unwrap();
    let hdr = parse_header(&std::fs::read(&g4_out).unwrap()).unwrap();
    assert_eq!((hdr.alignment, hdr.data_start % 16384), (16384, 0));
    assert!(hdr.tensors.iter().all(|t| t.offset % 16384 == 0));
    let gs = Gguf::open_with_buffer_limit(&g4_out, Device::Cpu, 0).unwrap();
    assert_eq!((gs.get("gemma4.expert_count"), gs.get("gemma4.expert_used_count")), (Some(&Value::U32(2)), Some(&Value::U32(1))));
    assert_eq!(gs.raw_bytes("blk.0.ffn_gate_inp.scale").unwrap(), router_in_sc);
    assert_eq!(gs.raw_bytes("blk.0.ffn_down_exps.scale").unwrap(), f32b(&[-0.5, -1.25]));
    assert_eq!(gs.raw_bytes("blk.0.ffn_gate_exps.weight").unwrap(), [g_exps[72..144].to_vec(), g_exps[216..288].to_vec()].concat());

    let ds_in = work.join("ds-mtp.gguf");
    let exp_f = f32b(&(0..32).map(|i| i as f32).collect::<Vec<_>>());
    let b2d = f32b(&(0..8).map(|i| 100.0 + i as f32).collect::<Vec<_>>());
    let b1d = f32b(&[10.0, 20.0, 30.0, 40.0]);
    let (shexp_w, latent_w) = (vec![0x77u8; 32], vec![0x88u8; 32]);
    write_gguf(
        &ds_in,
        &[
            ("general.architecture", Value::String("deepseek2".into())),
            ("deepseek2.block_count", Value::U32(3)),
            ("deepseek2.nextn_predict_layers", Value::U32(1)),
            ("deepseek2.expert_count", Value::U32(4)),
            ("deepseek2.expert_used_count", Value::Array(ArrayValue::U32(vec![0, 2, 2]))),
            ("deepseek2.expert_group_count", Value::U32(2)),
            ("deepseek2.expert_group_used_count", Value::U32(1)),
            ("deepseek2.expert_gating_func", Value::U32(2)),
            ("deepseek2.expert_weights_norm", Value::Bool(true)),
        ],
        &[
            ("blk.0.ffn_up.weight", GgmlType::F32, &[4, 2], &[0x11; 32]),
            ("blk.1.ffn_gate_inp.weight", GgmlType::F32, &[4, 4], &f32b(&[1.0; 16])),
            ("blk.1.ffn_gate_inp.bias", GgmlType::F32, &[4], &b1d),
            ("blk.1.exp_probs_b.bias", GgmlType::F32, &[4], &b1d),
            ("blk.1.ffn_gate_up_exps.weight", GgmlType::F32, &[4, 2, 4], &exp_f),
            ("blk.1.ffn_down_exps.weight", GgmlType::F32, &[2, 4, 4], &exp_f),
            ("blk.1.ffn_down_exps.bias", GgmlType::F32, &[2, 4], &b2d),
            ("blk.1.ffn_gate_shexp.weight", GgmlType::F32, &[4, 2], &shexp_w),
            ("blk.1.ffn_gate_inp_shexp.weight", GgmlType::F32, &[4], &[0x99; 16]),
            ("blk.1.ffn_latent_down.weight", GgmlType::F32, &[4, 2], &latent_w),
            ("blk.2.nextn.eh_proj.weight", GgmlType::F32, &[4, 2], &[0x22; 32]),
            ("blk.2.ffn_gate_inp.weight", GgmlType::F32, &[4, 4], &f32b(&[2.0; 16])),
            ("blk.2.ffn_down_exps.weight", GgmlType::F32, &[2, 4, 4], &exp_f),
        ],
    );
    let ds_reap = base_reap(
        "deepseek2",
        3,
        4,
        2,
        vec![
            None,
            Some(ReapBlock { token_passes: 4, fire: vec![1; 4], wsum: vec![9.0, 1.0, 2.0, 8.0] }),
            Some(ReapBlock { token_passes: 3, fire: vec![1; 4], wsum: vec![1.0, 7.0, 6.0, 2.0] }),
        ],
    );
    let ds_rp = work.join("ds.reap.json");
    std::fs::write(&ds_rp, ds_reap.to_json_bytes().unwrap()).unwrap();
    let ds_out = work.join("ds-k2.gguf");
    reap_slice_path(&ds_in, &ds_rp, &ds_out, &slice_opts(2, Some(1))).unwrap();
    let g_ds = Gguf::open_with_buffer_limit(&ds_out, Device::Cpu, 0).unwrap();
    assert_eq!((g_ds.get("deepseek2.nextn_predict_layers"), g_ds.get("deepseek2.block_count")), (Some(&Value::U32(1)), Some(&Value::U32(3))));
    assert_eq!(g_ds.get("deepseek2.expert_used_count"), Some(&Value::Array(ArrayValue::U32(vec![0, 1, 1]))));
    assert_eq!(g_ds.raw_bytes("blk.1.ffn_gate_inp.bias").unwrap(), f32b(&[10.0, 40.0]));
    assert_eq!(g_ds.raw_bytes("blk.1.ffn_down_exps.bias").unwrap(), f32b(&[100.0, 101.0, 106.0, 107.0]));
    assert_eq!((g_ds.raw_bytes("blk.1.ffn_gate_shexp.weight").unwrap(), g_ds.raw_bytes("blk.1.ffn_latent_down.weight").unwrap()), (shexp_w, latent_w));
    assert_eq!(g_ds.info("blk.2.ffn_down_exps.weight").unwrap().dims, [2, 4, 2]);

    let g4_noop = work.join("gemma4-k4.gguf");
    reap_slice_path(&g4_in, &g4_reap_p, &g4_noop, &slice_opts(4, Some(2))).unwrap();
    assert_eq!(std::fs::read(&g4_noop).unwrap(), g4_orig);

    assert_eq!(
        refuse_shared_expert_slice::<()>("blk.0.ffn_gate_shexp.weight").unwrap_err(),
        Error::Unsupported("reap-slice: refusing to slice shared-expert tensor \"blk.0.ffn_gate_shexp.weight\"".into())
    );
    let one_rp = work.join("one.reap.json");
    std::fs::write(&one_rp, base_reap("qwen3moe", 1, 2, 1, vec![Some(ReapBlock { token_passes: 2, fire: vec![1, 1], wsum: vec![2.0, 1.0] })]).to_json_bytes().unwrap()).unwrap();
    let md1 = [("general.architecture", Value::String("qwen3moe".into())), ("qwen3moe.block_count", Value::U32(1)), ("qwen3moe.expert_count", Value::U32(2)), ("qwen3moe.expert_used_count", Value::U32(1))];

    let e210 = work.join("e210.gguf");
    write_gguf(&e210, &md1, &[("blk.0.ffn_weird_exps.weight", GgmlType::F32, &[4, 2, 2], &[0u8; 64])]);
    assert_eq!(
        reap_slice_path(&e210, &one_rp, &work.join("no10.gguf"), &slice_opts(1, None)).unwrap_err(),
        Error::Unsupported("reap-slice: unrecognized expert tensor \"blk.0.ffn_weird_exps.weight\" (dims=[4, 2, 2], type=F32); refusing to copy unsliced".into())
    );
    let e211 = work.join("e211.gguf");
    write_gguf(&e211, &md1, &[("blk.0.ffn_gate_inp.weight", GgmlType::F32, &[4, 2], &[0u8; 32]), ("blk.0.ffn_gate_shexp.weight", GgmlType::F32, &[4, 2, 2], &[0u8; 64])]);
    assert_eq!(
        reap_slice_path(&e211, &one_rp, &work.join("no11.gguf"), &slice_opts(1, None)).unwrap_err(),
        Error::Unsupported("reap-slice: refusing to slice shared-expert tensor \"blk.0.ffn_gate_shexp.weight\"".into())
    );
    let e212 = work.join("e212.gguf");
    write_gguf(&e212, &md1, &[("blk.0.ffn_gate_inp.weight", GgmlType::F32, &[64, 2], &[0u8; 512]), ("blk.0.ffn_down_exps.weight", GgmlType::NVFP4, &[64, 2, 2], &[0u8; 144]), ("blk.0.ffn_down_exps.scale", GgmlType::F32, &[2], &[0u8; 8])]);
    assert_eq!(
        reap_slice_path(&e212, &one_rp, &work.join("no12.gguf"), &slice_opts(1, None)).unwrap_err(),
        Error::Unsupported("reap-slice: \"blk.0.ffn_down_exps.weight\" is NVFP4 with a .scale companion (ambiguous); no GEMM-free slicing path".into())
    );
}

#[test]
fn reap_collect_special_arches_gemma4_inkling2_loop_nemotron_latent_and_deepseek2_mtp() {
    let _guard = GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (d, hd, e, k, im, v) = (8usize, 4usize, 4usize, 2usize, 4usize, 16usize);
    let mk_arr = |seed: u64, sh: &[usize], dev: Device| -> Array {
        let mut r = Rng::new(seed);
        let vals: Vec<f32> = (0..sh.iter().product::<usize>()).map(|_| r.uniform(-0.25, 0.25)).collect();
        Array::from_slice(&vals, sh, dev).unwrap()
    };
    let mk_lin = |s: u64, o: usize, i: usize, dev: Device| Linear::Dense { w: mk_arr(s, &[o, i], dev), bias: None };
    let mk_exps = |s: u64, no: usize, ni: usize, dev: Device| Experts::Dense { w: mk_arr(s, &[e, no, ni], dev) };
    let cfg = Config {
        hidden_size: d, num_layers: 0, num_heads: 2, num_kv_heads: 2, head_dim: hd, intermediate_size: im,
        vocab_size: v, rms_norm_eps: 1e-6, rope_theta: 10000.0, rope_scaling: rustymetal::rope::Scaling::None,
        tie_word_embeddings: Some(true), quantization: None, moe: None, hybrid: None, language_model_prefix: false,
        layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    let shell = |dev: Device| {
        let map = std::collections::HashMap::from([
            ("model.embed_tokens.weight".into(), mk_arr(1, &[v, d], dev)),
            ("model.norm.weight".into(), Array::from_slice(&vec![1.0; d], &[d], dev).unwrap()),
        ]);
        let mut m = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(map), dev).unwrap();
        m.config.num_layers = 1;
        m
    };
    let mk_norm = |dim: usize, dev: Device| {
        let mut n = shell(dev).norm;
        n.weight = Array::from_slice(&vec![1.0; dim], &[dim], dev).unwrap();
        n
    };
    let toks = [3u32, 5, 7, 9];

    let build_g4 = |dev: Device| {
        let mut m = shell(dev);
        let qkv = Projections::new(vec![mk_lin(2, d, d, dev), mk_lin(3, d, d, dev)]).unwrap();
        let mlp = Mlp { gate_up: Projections::new(vec![mk_lin(4, im, d, dev), mk_lin(5, im, d, dev)]).unwrap(), down: mk_lin(6, d, im, dev) };
        m.layers.push(Block {
            input_norm: mk_norm(d, dev),
            mixer: Mixer::Attention(Attention { qkv, o: mk_lin(7, d, d, dev), q_norm: Some(mk_norm(hd, dev)), k_norm: Some(mk_norm(hd, dev)), output_gate: false }),
            post_attn_norm: mk_norm(d, dev), mlp: FeedForward::Dense(mlp),
        });
        let moe = Gemma4MoeBranch {
            router: mk_lin(8, e, d, dev), router_scale: Array::from_slice(&vec![1.0; d], &[d], dev).unwrap(),
            gate_exps: mk_exps(9, im, d, dev), up_exps: mk_exps(10, im, d, dev), down_exps: mk_exps(11, d, im, dev),
            down_exps_scale: Some(Array::from_slice(&[-0.5, 1.25, -2.0, 0.75], &[e], dev).unwrap()),
            down_exps_scale_src_dtype: rustymetal::Dtype::F32,
            pre_ffw_norm_2: mk_norm(d, dev), post_ffw_norm_1: mk_norm(d, dev), post_ffw_norm_2: mk_norm(d, dev),
        };
        let g4_cfg = Gemma4Config {
            sliding_window: 0, is_swa: vec![false], head_dim_global: hd, head_dim_swa: hd, num_kv_heads_per_layer: vec![2],
            rope_freq_base_global: 10000.0, rope_freq_base_swa: 10000.0, final_logit_softcapping: 0.0,
            num_experts: e, num_experts_per_tok: k, expert_intermediate_size: im,
            hidden_size_per_layer_input: 0, vocab_size_per_layer_input: 0, num_kv_shared_layers: 0, use_double_wide_mlp: false,
        };
        let topology = rustymetal::gemma4::resolve_gemma4_layer_topology(&g4_cfg, 1, im, &[]).unwrap();
        m.gemma4 = Some(Box::new(Gemma4Extra {
            config: g4_cfg, topology, ple: None, rope_freqs_global: None,
            layers: vec![Gemma4LayerExtra { head_dim: hd, num_kv_heads: 2, has_v_proj: false, mlp_intermediate: im, post_attn_norm: mk_norm(d, dev), post_ffn_norm: mk_norm(d, dev), layer_output_scale: None, moe: Some(moe), ple: None }],
        }));
        m
    };
    let (g4_c, g4_g) = (collect_reap_model(&build_g4(Device::Cpu), &toks, &ReapCollectOptions::default()).unwrap(), collect_reap_model(&build_g4(Device::Gpu), &toks, &ReapCollectOptions::default()).unwrap());
    assert!(g4_c.criterion_meta.gemma4_single_scale && g4_c.to_json_bytes().unwrap() == g4_g.to_json_bytes().unwrap());

    let build_nh = |dev: Device| {
        let mut m = shell(dev);
        let nh_moe = NhMoe {
            router: mk_lin(20, e, d, dev), exp_probs_b: Array::from_slice(&[0.1, -0.1, 0.05, 0.0], &[e], dev).unwrap(),
            up: mk_exps(21, im, 4, dev), down: mk_exps(22, 4, im, dev), shared_up: mk_lin(23, im, d, dev),
            shared_down: mk_lin(24, d, im, dev), latent: Some((mk_lin(25, 4, d, dev), mk_lin(26, d, 4, dev))),
            top_k: k, norm_topk_prob: false, scale: 1.0,
        };
        m.nemotron_h = Some(Box::new(NemotronHExtra {
            config: NemotronHConfig { mamba: None, lfm2: None, kinds: vec![NhKind::Moe], ff: vec![im], num_experts: e, num_experts_per_tok: k, norm_topk_prob: false, routed_scale: 1.0 },
            layers: vec![NhBlock { norm: mk_norm(d, dev), mixer: NhMixer::Moe(Box::new(nh_moe)) }],
        }));
        m
    };
    let (nh_c, nh_g) = (collect_reap_model(&build_nh(Device::Cpu), &toks, &ReapCollectOptions::default()).unwrap(), collect_reap_model(&build_nh(Device::Gpu), &toks, &ReapCollectOptions::default()).unwrap());
    assert!(nh_c.criterion_meta.nemotron_h_latent_norm && nh_c.to_json_bytes().unwrap() == nh_g.to_json_bytes().unwrap());

    let build_ink = |dev: Device| {
        let mut m = shell(dev);
        let sc_w = |ch: usize| ShortConvWeight::from_weight(&mk_arr(30 + ch as u64, &[ch, 4], dev)).unwrap();
        let ctrl = |s: u64| Inkling2Controller { down: mk_lin(s, 2, 2 * d, dev), gain_forget: Projections::new(vec![mk_lin(s + 1, d, 2, dev), mk_lin(s + 2, d, 2, dev)]).unwrap() };
        let layer = Inkling2Layer {
            kind: Inkling2AttnKind::Swa { norm: mk_norm(d, dev) },
            q_rel_sink_gate: Projections::new(vec![mk_lin(31, d, d, dev), mk_lin(32, 8, d, dev), mk_lin(33, 2, d, dev), mk_lin(34, d, d, dev)]).unwrap(),
            k_proj: mk_lin(35, d, d, dev), v_proj: mk_lin(36, d, d, dev), o_proj: mk_lin(37, d, d, dev),
            q_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(), rel_clip: Array::from_slice(&[1.0, 1.0], &[2, 1], dev).unwrap(),
            rel_bias_padded: mk_arr(38, &[5, 4], dev), k_conv: sc_w(d), v_conv: sc_w(d), attn_post_conv: sc_w(d), ffn_post_conv: sc_w(d),
            attn_res_query: None, ffn_res_query: mk_arr(39, &[1, d], dev), ffn_norm: mk_norm(d, dev),
            moe: Inkling2Moe { router: mk_lin(40, e, d, dev), exp_probs_b: None, gate_up: mk_exps(41, 2 * im, d, dev), down: mk_exps(42, d, im, dev), top_k: k, intermediate_size: im, situ_beta: 1.0, situ_linear_beta: 0.5, route_scale: 1.0 },
        };
        m.inkling2 = Some(Box::new(Inkling2Extra {
            config: Inkling2Config {
                vocab_size_unpadded: v, is_swa: vec![true], sliding_window: 4, relative_length: 4, relative_extent: 4,
                qk_clip: 8.0, relative_clip: 8.0, log_scale_floor: 4, log_scale_alpha: 0.1, shortconv_l_cache: 4,
                attn_res_block_size: 1, situ_beta: 1.0, situ_linear_beta: 0.5, route_scale: 1.0, final_logit_softcapping: 0.0,
                loop_cfg: Some(Inkling2LoopConfig { core_start: 0, core_end: 1, num_passes: 3, gate_rank: 2 }),
            },
            tok_norm: mk_norm(d, dev), unit_d: Array::from_slice(&vec![1.0; d], &[d], dev).unwrap(),
            unit_hd: Array::from_slice(&vec![1.0; hd], &[hd], dev).unwrap(), output_res_query: mk_arr(43, &[1, d], dev),
            layers: vec![layer], loop_layers: vec![Inkling2LoopLayer { msg_query: mk_arr(44, &[4, d], dev), ctrls: [ctrl(50), ctrl(53), ctrl(56), ctrl(59)] }],
        }));
        m
    };
    let ink_m = build_ink(Device::Cpu);
    assert!(collect_reap_model(&ink_m, &toks, &ReapCollectOptions { token_weight: TokenWeight::PostNorm, ..Default::default() }).is_err());
    let (ink_c, ink_g) = (collect_reap_model(&ink_m, &toks, &ReapCollectOptions::default()).unwrap(), collect_reap_model(&build_ink(Device::Gpu), &toks, &ReapCollectOptions::default()).unwrap());
    assert!(ink_c.criterion_meta.inkling2_loop_pass_norm && ink_c.blocks[0].as_ref().unwrap().token_passes == 12);
    assert_eq!(ink_c.to_json_bytes().unwrap(), ink_g.to_json_bytes().unwrap());

    let build_ds = |dev: Device| {
        let mut m = shell(dev);
        let mk_mla = |s: u64| {
            let smoe = SparseMoe {
                router: mk_lin(s, e, d, dev), gate: mk_exps(s + 1, im, d, dev), up: mk_exps(s + 2, im, d, dev),
                down: mk_exps(s + 3, d, im, dev), top_k: k, norm_topk_prob: true, sigmoid_pre_input: false,
                v3_routing: V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.0, n_group: 2, topk_group: 1 },
                exp_probs_b: None, shared: None,
            };
            MlaBlock {
                input_norm: mk_norm(d, dev), q_proj: MlaQueryProj::Direct(mk_lin(s + 4, 8, d, dev)),
                kv_a: mk_lin(s + 5, 6, d, dev), kv_a_norm: mk_norm(4, dev), w_uk: mk_arr(s + 6, &[2, 2, 4], dev),
                w_uv: mk_arr(s + 7, &[2, 4, 2], dev), o_proj: mk_lin(s + 8, d, 4, dev), post_attn_norm: mk_norm(d, dev),
                mlp: FeedForward::Moe(Box::new(smoe)),
            }
        };
        m.deepseek2 = Some(Box::new(DeepSeek2Extra {
            config: DeepSeek2Config { q_lora_rank: None, kv_lora_rank: 4, qk_nope_head_dim: 2, qk_rope_head_dim: 2, v_head_dim: 2, num_heads: 2, attn_scale: 0.5, rope_traditional: true, mistral4: false, exact_moe_down: false },
            layers: vec![mk_mla(70)],
            mtp: Some(Box::new(DeepSeek2MtpHead { blocks: vec![DeepSeek2MtpBlock { enorm: mk_norm(d, dev), hnorm: mk_norm(d, dev), eh_proj: mk_lin(80, d, 2 * d, dev), block: mk_mla(81), head_norm: None, head_proj: None }] })),
        }));
        m
    };
    let (ds_c, ds_g) = (collect_reap_model(&build_ds(Device::Cpu), &toks, &ReapCollectOptions::default()).unwrap(), collect_reap_model(&build_ds(Device::Gpu), &toks, &ReapCollectOptions::default()).unwrap());
    assert_eq!((ds_c.model.block_count, ds_c.blocks[0].as_ref().unwrap().token_passes, ds_c.blocks[1].as_ref().unwrap().token_passes), (2, 4, 3));
    assert_eq!(ds_c.to_json_bytes().unwrap(), ds_g.to_json_bytes().unwrap());
}

#[test]
fn reap_slice_peak_mem_tracer_zero_metal_rss_hostmem_and_interrupt_atomicity() {
    if std::env::var_os("RUSTYMETAL_REAP_MEM_ISOLATED").is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .env("RUSTYMETAL_REAP_MEM_ISOLATED", "1")
            .args(["--exact", "reap_slice_peak_mem_tracer_zero_metal_rss_hostmem_and_interrupt_atomicity", "--nocapture"])
            .output()
            .unwrap();
        assert!(out.status.success(), "stdout:\n{}\nstderr:\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    } else {
        let _guard = GLOBAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = rustymetal::alloc::max_cached_bytes();
        rustymetal::alloc::set_max_cached_bytes(0);

        let root = TmpPath::dir("prune-reap-mem", "root");
        let exp_blob = vec![0x5au8; 4 << 20];
        let gguf_in = root.join("large-moe.gguf");
        write_gguf(
            &gguf_in,
            &[
                ("general.architecture", Value::String("qwen3moe".into())),
                ("general.alignment", Value::U32(16384)),
                ("qwen3moe.block_count", Value::U32(1)),
                ("qwen3moe.expert_count", Value::U32(4)),
                ("qwen3moe.expert_used_count", Value::U32(2)),
            ],
            &[
                ("blk.0.ffn_gate_inp.weight", GgmlType::F32, &[256, 4], &[0x11; 4096]),
                ("blk.0.ffn_gate_exps.weight", GgmlType::F32, &[1024, 256, 4], &exp_blob),
                ("blk.0.ffn_up_exps.weight", GgmlType::F32, &[1024, 256, 4], &exp_blob),
                ("blk.0.ffn_down_exps.weight", GgmlType::F32, &[256, 1024, 4], &exp_blob),
            ],
        );
        let reap_p = root.join("large.reap.json");
        std::fs::write(&reap_p, base_reap("qwen3moe", 1, 4, 2, vec![Some(ReapBlock { token_passes: 16, fire: vec![4; 4], wsum: vec![1.0, 9.0, 2.0, 8.0] })]).to_json_bytes().unwrap()).unwrap();

        let (live_before, mapped_before) = (HOSTMEM_LIVE.load(SeqCst), HOSTMEM_MAPPED_LIVE.load(SeqCst));
        let rss_before = kernels::metal::sys::resident_size().unwrap_or(0);
        let metal_base = kernels::metal::Device::system_default().map_or(0, |d| d.current_allocated_size());
        let tracer = PeakMemTracer::start();

        let rep = reap_slice_path(&gguf_in, &reap_p, &root.join("large-sliced.gguf"), &slice_opts(2, Some(2))).unwrap();

        let trace = tracer.finish();
        let rss_delta = kernels::metal::sys::resident_size().unwrap_or(0).saturating_sub(rss_before);
        assert_eq!(trace.peak_metal_alloc_bytes.saturating_sub(metal_base), 0, "{trace:?}");
        assert_eq!((rustymetal::alloc::peak_bytes(), rustymetal::alloc::live_bytes()), (0, 0));
        assert!((rep.released_bytes as f64) >= 0.95 * (rep.streamed_bytes as f64));
        assert!(rss_delta <= 64 * (1 << 20), "RSS delta {rss_delta}");
        assert_eq!((HOSTMEM_LIVE.load(SeqCst), HOSTMEM_MAPPED_LIVE.load(SeqCst)), (live_before, mapped_before));

        let existing = root.join("existing-target.gguf");
        std::fs::write(&existing, b"keep-existing-gguf-bytes").unwrap();
        let int_opts = ReapSliceOptions { keep_experts: 2, criterion: ReapCriterion::ReapMean, top_k: Some(2), allow_unnormalized_softmax: false, on_tensor: Some(TensorHook(Arc::new(|idx| if idx == 2 { request_interrupt(); }))) };
        assert_eq!(reap_slice_path(&gguf_in, &reap_p, &existing, &int_opts).unwrap_err(), Error::Interrupted);
        assert_eq!(std::fs::read(&existing).unwrap(), b"keep-existing-gguf-bytes");
        let files: Vec<String> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert!(!files.iter().any(|f| f.ends_with(".partial")), "leftover .partial: {files:?}");
        rustymetal::alloc::set_max_cached_bytes(prev_cap);
    }
}
