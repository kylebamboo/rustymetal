//! Deterministic regression tests for `wsp-kv-axioms-fresh-w0-router-guard`:
//! 1. Fresh 2-group MoE `--kv-axioms` edit (`w0 == None`): stock `W0` router baselines are
//!    captured before group 0 mutates weights so group 1 passes step router drift vs `W_{k-1}`
//!    while violating cumulative router drift vs stock `W0` and rolls back cleanly.
//! 2. Fresh 2-group `--kv-axioms` edit: step KL, NLL drift, and corpus PPL baselines advance to
//!    `W1` after group 0 commits while cumulative `W0` KL, NLL drift, and PPL remain anchored to
//!    stock `W0` (0-ULP independent T0 verification), plus rollback on cumulative KL breach.
//! 3. Single-group fresh `--kv-axioms` preserves zero-extra-forward behavior (`forwards_used == 3`).
//! 4. Budget exhaustion during pre-group-0 `W0` router capture (zero edits) and post-group-0 step
//!    baseline refresh (group 0 kept, group 1 skipped) exits cleanly.

use super::TmpDir;
use reference::dtype::Dtype;
use rustymetal::json::{self, Json};
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{
    DEFAULT_MAX_NLL_DRIFT, DEFAULT_MAX_PPL_REL_CHANGE, RouterDriftConfig, apply_wsp_patch_file,
    base_nll_drift_from_slices_t0, check_ppl_guard_t0, kl_divergence_logits_t0,
    moe_router_drift_t0,
};
use rustymetal::{Array, Device, safetensors};
use std::path::Path;
use std::process::{Command, Output};

fn run_wsp(args: &[&str]) -> Output {
    let mut full = vec!["wsp"];
    full.extend_from_slice(args);
    Command::new(env!("CARGO_BIN_EXE_rustymetal")).args(&full).output().unwrap()
}

fn read_json(path: &Path) -> Json {
    json::parse_bytes(&std::fs::read(path).unwrap()).unwrap()
}

fn guard_f64(doc: &Json, key: &str) -> f64 {
    doc.get("guards").unwrap().get(key).unwrap().as_f64().unwrap()
}

fn guard_bool(doc: &Json, key: &str) -> bool {
    doc.get("guards").unwrap().get(key).unwrap().as_bool().unwrap()
}

fn write_tiny_tokenizer(dir: &Path, vocab: usize) {
    let mut vocab_entries = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let tok = if i == 0 {
            "<|endoftext|>".to_string()
        } else if i <= 26 {
            ((b'a' + (i as u8 - 1)) as char).to_string()
        } else {
            format!("t{i}")
        };
        vocab_entries.push(format!("\"{tok}\":{i}"));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
}

fn write_dense_bf16(dir: &Path, num_layers: usize, d: usize, f: usize, seed: u64) {
    let (v, h, hkv) = (32usize, 2usize, 1usize);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{num_layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn write_moe_bf16(
    dir: &Path,
    num_layers: usize,
    d: usize,
    f_exp: usize,
    num_e: usize,
    top_k: usize,
    seed: u64,
) {
    let (v, h, hkv) = (32usize, 2usize, 1usize);
    let hd = d / h;
    let cfg = format!(
        r#"{{"model_type":"qwen3_moe","hidden_size":{d},"num_hidden_layers":{num_layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f_exp},"moe_intermediate_size":{f_exp},
        "num_experts":{num_e},"num_experts_per_tok":{top_k},"decoder_sparse_step":1,"norm_topk_prob":true,
        "vocab_size":{v},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..num_layers {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate.weight"), &[num_e, d], 0.4, 0.0);
        add(format!("{lp}.mlp.experts.gate_up_proj"), &[num_e, 2 * f_exp, d], 0.25, 0.0);
        add(format!("{lp}.mlp.experts.down_proj"), &[num_e, d, f_exp], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn moe_down_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    let FeedForward::Moe(moe) = &m.layers[layer].mlp else { panic!("expected MoE layer") };
    let Experts::Dense { w } = &moe.down else { panic!("expected dense MoE experts") };
    w.to_bits().unwrap()
}

fn moe_gate_f32(m: &LlamaModel, layer: usize) -> Vec<f32> {
    let FeedForward::Moe(moe) = &m.layers[layer].mlp else { panic!("expected MoE layer") };
    let Linear::Dense { w, .. } = &moe.router else { panic!("expected dense MoE router") };
    w.try_astype(Dtype::F32).unwrap().to_vec().unwrap()
}

fn router_sparse_at(model: &LlamaModel, prompt: &[u32], layer: usize, key_pos: usize) -> Vec<Vec<(u16, f32)>> {
    let taps = model.mlp_activations_at(prompt, &[layer], Some(&[key_pos]), 1).unwrap();
    let MlpActivationKind::Moe { idx, weights, .. } = &taps[0].kind else {
        panic!("expected MoE activation tap")
    };
    let &[t, k] = weights.shape() else { panic!("expected [T, K] router weights") };
    let idx_u32 = idx.to_bits().unwrap();
    let w_f32 = weights.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    (0..t)
        .map(|tok| (0..k).map(|s| (idx_u32[tok * k + s] as u16, w_f32[tok * k + s])).collect())
        .collect()
}

fn row_nll_t0(row: &[f32], tgt: usize) -> f64 {
    let mut mx = f64::NEG_INFINITY;
    for &x in row {
        let xf = f64::from(x);
        assert!(xf.is_finite(), "non-finite logit {xf}");
        if xf > mx {
            mx = xf;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in row {
        sum_exp += reference::rope::exp_f64(f64::from(x) - mx);
    }
    mx + reference::rope::ln_f64(sum_exp) - f64::from(row[tgt])
}

fn eval_kl_nlls_t0(model: &LlamaModel, seq: &[u32], kl_pos: usize) -> (Vec<f32>, Vec<f64>) {
    let logits_arr = model.forward(seq, &mut model.new_cache(), false).unwrap();
    let &[t, v] = logits_arr.shape() else { panic!("expected [T, V] logits") };
    assert_eq!(t, seq.len());
    let flat = logits_arr.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let idx = kl_pos.min(t - 1);
    let kl_row = flat[idx * v..(idx + 1) * v].to_vec();
    let nlls: Vec<f64> = (0..t - 1)
        .map(|p| row_nll_t0(&flat[p * v..(p + 1) * v], seq[p + 1] as usize))
        .collect();
    (kl_row, nlls)
}

fn eval_mean_nll_t0(model: &LlamaModel, tokens: &[u32]) -> f64 {
    let (_, nlls) = eval_kl_nlls_t0(model, tokens, 0);
    let mut sum = 0.0_f64;
    for &x in &nlls {
        sum += x;
    }
    sum / (nlls.len() as f64)
}

fn v_delta_hex_vec(vals: &[f64]) -> String {
    vals.iter().map(|v| format!("\"{:016x}\"", v.to_bits())).collect::<Vec<_>>().join(",")
}

#[test]
fn fresh_multigroup_moe_kv_axioms_rolls_back_group1_on_cum_w0_router_drift() {
    let tmp = TmpDir::new("kv-w0-router");
    let moe_dir = tmp.0.join("moe_model");
    let d = 16usize;
    let num_e = 4usize;
    write_moe_bf16(&moe_dir, 2, d, 16, num_e, 2, 0x5753_5057_7701);

    let corpus = tmp.0.join("cov_corpus.txt");
    std::fs::write(&corpus, "abcdefghijklmnoabcdefghijklmnoabcdefghijklmno").unwrap();
    let cov_path = tmp.0.join("moe.cov");
    let bc = run_wsp(&[
        "build-cov",
        "--cpu",
        "--model",
        moe_dir.to_str().unwrap(),
        "--target",
        "moe",
        "--corpus",
        corpus.to_str().unwrap(),
        "--save-cov",
        cov_path.to_str().unwrap(),
    ]);
    assert!(bc.status.success(), "build-cov moe failed: {}", String::from_utf8_lossy(&bc.stderr));

    let prompt: [u32; 6] = [1, 3, 5, 7, 9, 11];
    let key_pos = 4usize;
    let w0 = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    let r0_w0 = router_sparse_at(&w0, &prompt, 0, key_pos);
    let r1_w0 = router_sparse_at(&w0, &prompt, 1, key_pos);
    let e0 = r0_w0[0][0].0 as usize;
    let e1_keep = r1_w0[0][0].0 as usize;
    let e1_drop = r1_w0[0][1].0 as usize;
    let e1_boost = (0..num_e).find(|&e| e != e1_keep && e != e1_drop).unwrap();

    // Construct a deterministic layer-0 v_delta aligned with layer-1 router gate rows so group 0
    // shifts layer-1 routing across RouterDriftConfig::default() while keeping `e1_keep` routed.
    let gate1 = moe_gate_f32(&w0, 1);
    let g_row = |e: usize| &gate1[e * d..(e + 1) * d];
    let v_delta_l0: Vec<f64> = (0..d)
        .map(|i| {
            10.0 * (f64::from(g_row(e1_keep)[i]) + f64::from(g_row(e1_boost)[i])
                - 2.0 * f64::from(g_row(e1_drop)[i]))
        })
        .collect();
    let v_delta_l1 = vec![0.05_f64; d];

    let ax_path = tmp.0.join("moe_2g.jsonl");
    let ax_jsonl = format!(
        concat!(
            "{{\"layer\":0,\"expert\":{e0},\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,",
            "\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{vd0}]}}\n",
            "{{\"layer\":1,\"expert\":{e1},\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,",
            "\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{vd1}]}}\n"
        ),
        e0 = e0,
        e1 = e1_keep,
        vd0 = v_delta_hex_vec(&v_delta_l0),
        vd1 = v_delta_hex_vec(&v_delta_l1),
    );
    std::fs::write(&ax_path, &ax_jsonl).unwrap();

    // Fresh invocation (no --session-state, no --wsp-patch) with wide KL ceilings to isolate the
    // MoE router guard: group 0 commits; group 1 passes step router vs W1 but breaches W0 router!
    let out_dir = tmp.0.join("moe_out");
    let ed = run_wsp(&[
        "edit",
        "--cpu",
        "--model",
        moe_dir.to_str().unwrap(),
        "--kv-axioms",
        ax_path.to_str().unwrap(),
        "--load-cov",
        cov_path.to_str().unwrap(),
        "--top-cols",
        "16",
        "--max-kl",
        "100.0",
        "--max-cum-kl",
        "100.0",
        "--budget",
        "40",
        "--out",
        out_dir.to_str().unwrap(),
    ]);
    assert!(ed.status.success(), "fresh 2-group moe edit failed: {}", String::from_utf8_lossy(&ed.stderr));
    let doc = read_json(&out_dir.join("edits.json"));
    assert!(guard_bool(&doc, "accepted"), "group 0 must commit: {}", doc.to_json());
    assert!(
        guard_bool(&doc, "router_passed"),
        "group 1 must pass step router drift vs W1: {}",
        doc.to_json()
    );
    assert!(
        !guard_bool(&doc, "cum_w0_router_passed"),
        "group 1 must fail cumulative router drift vs stock W0: {}",
        doc.to_json()
    );
    let ops = doc.get("ops").unwrap().as_array().unwrap();
    assert_eq!(ops.len(), 1, "group 1 must be rolled back, leaving only group 0 op: {}", doc.to_json());
    assert_eq!(ops[0].get("layer").and_then(Json::as_u64), Some(0));

    // Independently replay edits.json onto stock W0 -> W1 and confirm layer 1 is bit-identical to
    // W0 while layer 1's router distribution indeed violates RouterDriftConfig::default() vs W0.
    let mut w1 = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    rustymetal::wsp::patch::apply_wsp_patch_file_with_routed_experts(
        &mut w1,
        &moe_dir,
        &out_dir.join("edits.json"),
        true,
    )
    .unwrap();
    assert_ne!(moe_down_bits(&w1, 0), moe_down_bits(&w0, 0), "group 0 must mutate layer 0");
    assert_eq!(moe_down_bits(&w1, 1), moe_down_bits(&w0, 1), "rolled-back group 1 must match W0 0-ULP");
    let r1_w1 = router_sparse_at(&w1, &prompt, 1, key_pos);
    assert!(
        r1_w1[0].iter().any(|&(id, _)| id as usize == e1_keep),
        "e1_keep must remain routed under W1 so group 1 reaches the router guard"
    );
    let drift_w0_w1 = moe_router_drift_t0(&r1_w0, &r1_w1).unwrap();
    assert!(
        !drift_w0_w1.passes(&RouterDriftConfig::default()).unwrap(),
        "expected W0->W1 layer-1 router drift to breach default guard: {drift_w0_w1:?}"
    );

    // Budget exhaustion specifically during pre-group-0 stock W0 router capture exits cleanly with
    // zero edits: 6 distinct prompts complete KL/NLL capture (6 fwds < budget 15), then 12
    // distinct (layer, prompt, key_pos) router taps exhaust the remaining 9 fwds before group 0.
    // Without pre-group-0 W0 router capture, group 0 (`(0, e0_min)` on P0) would commit in 14 <= 15.
    let e0_a = r0_w0[0][0].0 as usize;
    let e0_b = r0_w0[0][1].0 as usize;
    let (e0_min, e0_max) = (e0_a.min(e0_b), e0_a.max(e0_b));
    let vd_small = v_delta_hex_vec(&v_delta_l1);
    let prompts_6: [&str; 6] = [
        "[1,3,5,7,9,11]",
        "[1,2,3,4,5,6]",
        "[1,2,4,4,5,6]",
        "[1,2,5,4,5,6]",
        "[1,2,6,4,5,6]",
        "[1,2,7,4,5,6]",
    ];
    let mut exhaust_lines = String::new();
    let mut push_ax = |layer: usize, exp: usize, toks: &str| {
        exhaust_lines.push_str(&format!(
            "{{\"layer\":{layer},\"expert\":{exp},\"prompt_tokens\":{toks},\"key_pos\":4,\"target_prompt_tokens\":{toks},\"target_pos\":4,\"v_delta_f64_bits_hex\":[{vd_small}]}}\n"
        ));
    };
    push_ax(0, e0_min, prompts_6[0]);
    for &p in &prompts_6[1..] {
        push_ax(0, e0_max, p);
    }
    for &p in &prompts_6 {
        push_ax(1, e1_keep, p);
    }
    let exhaust_ax = tmp.0.join("moe_exhaust.jsonl");
    std::fs::write(&exhaust_ax, exhaust_lines).unwrap();
    let exhaust_out = tmp.0.join("moe_exhaust_out");
    let ex = run_wsp(&[
        "edit",
        "--cpu",
        "--model",
        moe_dir.to_str().unwrap(),
        "--kv-axioms",
        exhaust_ax.to_str().unwrap(),
        "--load-cov",
        cov_path.to_str().unwrap(),
        "--top-cols",
        "16",
        "--max-kl",
        "100.0",
        "--budget",
        "15",
        "--out",
        exhaust_out.to_str().unwrap(),
    ]);
    assert!(ex.status.success(), "router-capture budget exhaustion must exit 0: {}", String::from_utf8_lossy(&ex.stderr));
    let ex_doc = read_json(&exhaust_out.join("edits.json"));
    assert!(!guard_bool(&ex_doc, "accepted"), "budget exhaustion must apply zero edits");
    assert_eq!(ex_doc.get("ops").unwrap().as_array().unwrap().len(), 0);
    assert_eq!(ex_doc.get("forwards_used").and_then(Json::as_u64), Some(15));
}

#[test]
fn fresh_multigroup_kv_axioms_advances_step_baselines_while_pinning_w0_and_single_group_exact() {
    let tmp = TmpDir::new("kv-w0-step-refresh");
    let dense_dir = tmp.0.join("dense_model");
    let d = 16usize;
    write_dense_bf16(&dense_dir, 2, d, 24, 0x5753_5057_7702);

    let corpus = tmp.0.join("corpus.txt");
    std::fs::write(&corpus, "abcdefghijklmnoabcdefghijklmnoabcdefghijklmno").unwrap();
    let cov_path = tmp.0.join("dense.cov");
    let bc = run_wsp(&[
        "build-cov",
        "--cpu",
        "--model",
        dense_dir.to_str().unwrap(),
        "--corpus",
        corpus.to_str().unwrap(),
        "--save-cov",
        cov_path.to_str().unwrap(),
    ]);
    assert!(bc.status.success(), "build-cov dense failed: {}", String::from_utf8_lossy(&bc.stderr));

    let prompt: [u32; 6] = [1, 3, 5, 7, 9, 11];
    let key_pos = 4usize;
    let vd0 = v_delta_hex_vec(&vec![0.08_f64; d]);
    let vd1 = v_delta_hex_vec(&vec![0.04_f64; d]);
    let ax_g0_line = format!(
        "{{\"layer\":0,\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{vd0}]}}\n"
    );
    let ax_g1_line = format!(
        "{{\"layer\":1,\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{vd1}]}}\n"
    );

    // 1. Single-group fresh run incurs zero extra W0/refresh forwards (`forwards_used == 3`).
    let ax_1g = tmp.0.join("ax_1g.jsonl");
    std::fs::write(&ax_1g, &ax_g0_line).unwrap();
    let out_1g = tmp.0.join("out_1g");
    let r1g = run_wsp(&[
        "edit",
        "--cpu",
        "--model",
        dense_dir.to_str().unwrap(),
        "--kv-axioms",
        ax_1g.to_str().unwrap(),
        "--load-cov",
        cov_path.to_str().unwrap(),
        "--top-cols",
        "12",
        "--max-kl",
        "10.0",
        "--budget",
        "25",
        "--out",
        out_1g.to_str().unwrap(),
    ]);
    assert!(r1g.status.success(), "single-group kv edit failed: {}", String::from_utf8_lossy(&r1g.stderr));
    let doc_1g = read_json(&out_1g.join("edits.json"));
    assert!(guard_bool(&doc_1g, "accepted"));
    assert_eq!(doc_1g.get("forwards_used").and_then(Json::as_u64), Some(3));
    assert_eq!(guard_f64(&doc_1g, "kl").to_bits(), guard_f64(&doc_1g, "cum_w0_kl").to_bits());

    // 2. Fresh 2-group run with corpus: step KL, NLL drift, and PPL baselines advance to W1 after
    //    group 0 commits, while cumulative W0 KL, NLL drift, and PPL stay pinned to stock W0.
    let ax_2g = tmp.0.join("ax_2g.jsonl");
    std::fs::write(&ax_2g, format!("{ax_g0_line}{ax_g1_line}")).unwrap();
    let out_2g = tmp.0.join("out_2g");
    let r2g = run_wsp(&[
        "edit",
        "--cpu",
        "--model",
        dense_dir.to_str().unwrap(),
        "--kv-axioms",
        ax_2g.to_str().unwrap(),
        "--load-cov",
        cov_path.to_str().unwrap(),
        "--corpus",
        corpus.to_str().unwrap(),
        "--top-cols",
        "12",
        "--max-kl",
        "10.0",
        "--max-cum-kl",
        "10.0",
        "--budget",
        "40",
        "--out",
        out_2g.to_str().unwrap(),
    ]);
    assert!(r2g.status.success(), "fresh 2-group dense edit failed: {}", String::from_utf8_lossy(&r2g.stderr));
    let doc_2g = read_json(&out_2g.join("edits.json"));
    assert!(guard_bool(&doc_2g, "accepted"), "both groups must commit: {}", doc_2g.to_json());
    assert_eq!(doc_2g.get("ops").unwrap().as_array().unwrap().len(), 2);

    // Independent T0 0-ULP verification against W0, W1 (group 0 only), and W2 (groups 0 + 1).
    let tok = rustymetal::tokenizer::Tokenizer::from_file(dense_dir.join("tokenizer.json")).unwrap();
    let corpus_ids = tok.encode(&std::fs::read_to_string(&corpus).unwrap(), false).unwrap();
    let w0 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let (w0_logits, w0_nlls) = eval_kl_nlls_t0(&w0, &prompt, key_pos);
    let w0_ppl = eval_mean_nll_t0(&w0, &corpus_ids);

    let mut w1 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut w1, &dense_dir, &out_1g.join("edits.json")).unwrap();
    let (w1_logits, w1_nlls) = eval_kl_nlls_t0(&w1, &prompt, key_pos);
    let w1_ppl = eval_mean_nll_t0(&w1, &corpus_ids);

    let mut w2 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut w2, &dense_dir, &out_2g.join("edits.json")).unwrap();
    let (w2_logits, w2_nlls) = eval_kl_nlls_t0(&w2, &prompt, key_pos);
    let w2_ppl = eval_mean_nll_t0(&w2, &corpus_ids);

    let want_step_kl = kl_divergence_logits_t0(&w1_logits, &w2_logits).unwrap();
    let want_cum_kl = kl_divergence_logits_t0(&w0_logits, &w2_logits).unwrap();
    let kl_w0_w1 = kl_divergence_logits_t0(&w0_logits, &w1_logits).unwrap();
    assert_eq!(
        guard_f64(&doc_2g, "kl").to_bits(),
        want_step_kl.to_bits(),
        "step KL must compare W1 || W2 (0-ULP)"
    );
    assert_eq!(
        guard_f64(&doc_2g, "cum_w0_kl").to_bits(),
        want_cum_kl.to_bits(),
        "cum_w0_kl must stay anchored to stock W0 || W2 (0-ULP)"
    );
    assert_ne!(
        want_step_kl.to_bits(),
        want_cum_kl.to_bits(),
        "step KL(W1||W2) and cumulative KL(W0||W2) must be distinct"
    );

    let mid = w0_nlls.len() / 2;
    let want_step_nll = base_nll_drift_from_slices_t0(
        &w1_nlls[..mid],
        &w1_nlls[mid..],
        &w2_nlls[..mid],
        &w2_nlls[mid..],
        DEFAULT_MAX_NLL_DRIFT,
    )
    .unwrap()
    .dd_nll;
    let want_cum_nll = base_nll_drift_from_slices_t0(
        &w0_nlls[..mid],
        &w0_nlls[mid..],
        &w2_nlls[..mid],
        &w2_nlls[mid..],
        DEFAULT_MAX_NLL_DRIFT,
    )
    .unwrap()
    .dd_nll;
    assert_eq!(
        guard_f64(&doc_2g, "base_nll_drift").to_bits(),
        want_step_nll.to_bits(),
        "step NLL drift must advance to W1 (0-ULP)"
    );
    assert_eq!(
        guard_f64(&doc_2g, "cum_w0_nll_drift").to_bits(),
        want_cum_nll.to_bits(),
        "cum_w0_nll_drift must stay anchored to W0 (0-ULP)"
    );
    assert_ne!(want_step_nll.to_bits(), want_cum_nll.to_bits());

    let want_step_ppl = check_ppl_guard_t0(w1_ppl, w2_ppl, DEFAULT_MAX_PPL_REL_CHANGE).unwrap().rel_change;
    let want_cum_ppl = check_ppl_guard_t0(w0_ppl, w2_ppl, DEFAULT_MAX_PPL_REL_CHANGE).unwrap().rel_change;
    assert_eq!(
        guard_f64(&doc_2g, "ppl_rel").to_bits(),
        want_step_ppl.to_bits(),
        "step ppl_rel must advance to W1 (0-ULP)"
    );
    assert_eq!(
        guard_f64(&doc_2g, "cum_w0_ppl_rel").to_bits(),
        want_cum_ppl.to_bits(),
        "cum_w0_ppl_rel must stay anchored to W0 (0-ULP)"
    );
    assert_ne!(want_step_ppl.to_bits(), want_cum_ppl.to_bits());

    // 3. Tight --max-cum-kl between max(KL(W0||W1), KL(W1||W2)) and KL(W0||W2): group 0 commits,
    //    group 1 passes step KL vs W1 but fails cumulative KL vs W0 and rolls back cleanly.
    let floor_kl = kl_w0_w1.max(want_step_kl);
    assert!(
        want_cum_kl > floor_kl,
        "expected cum KL ({want_cum_kl}) > max(kl_w0_w1={kl_w0_w1}, step_kl={want_step_kl})"
    );
    let cum_cap = 0.5 * (floor_kl + want_cum_kl);
    let step_cap = floor_kl * 2.0 + 1e-4;
    let out_rej = tmp.0.join("out_2g_cum_rej");
    let r_rej = run_wsp(&[
        "edit",
        "--cpu",
        "--model",
        dense_dir.to_str().unwrap(),
        "--kv-axioms",
        ax_2g.to_str().unwrap(),
        "--load-cov",
        cov_path.to_str().unwrap(),
        "--top-cols",
        "12",
        "--max-kl",
        &format!("{step_cap:.12}"),
        "--max-cum-kl",
        &format!("{cum_cap:.12}"),
        "--budget",
        "40",
        "--out",
        out_rej.to_str().unwrap(),
    ]);
    assert!(r_rej.status.success(), "cum-KL rollback run failed: {}", String::from_utf8_lossy(&r_rej.stderr));
    let doc_rej = read_json(&out_rej.join("edits.json"));
    assert!(guard_bool(&doc_rej, "accepted"), "group 0 must remain committed");
    let rej_ops = doc_rej.get("ops").unwrap().as_array().unwrap();
    assert_eq!(rej_ops.len(), 1, "group 1 must roll back");
    assert_eq!(rej_ops[0].get("layer").and_then(Json::as_u64), Some(0), "group 0 must be the committed op");
    assert_eq!(guard_f64(&doc_rej, "kl").to_bits(), want_step_kl.to_bits());
    assert_eq!(guard_f64(&doc_rej, "cum_w0_kl").to_bits(), want_cum_kl.to_bits());
    assert!(guard_f64(&doc_rej, "kl") <= step_cap);
    assert!(guard_f64(&doc_rej, "cum_w0_kl") > cum_cap);

    // 4. Budget exhaustion during post-group-0 step baseline refresh exits cleanly:
    //    4 distinct prompts (3 in group 0, 1 in group 1) with --budget 13:
    //    initial KL (4) + group 0 taps (3) + group 0 post-edit KL (4) = 11 -> group 0 commits,
    //    then refresh needs 4 (11 + 4 > 13) -> skips group 1 cleanly.
    let refresh_ax = tmp.0.join("refresh_exhaust.jsonl");
    let mut rlines = String::new();
    for (idx, layer) in [(0u32, 0usize), (1, 0), (2, 0), (3, 1)] {
        rlines.push_str(&format!(
            "{{\"layer\":{layer},\"prompt_tokens\":[1,2,{tok},4,5,6],\"key_pos\":4,\"target_prompt_tokens\":[1,2,{tok},4,5,6],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{vd}]}}\n",
            tok = 3 + idx,
            vd = if layer == 0 { &vd0 } else { &vd1 },
        ));
    }
    std::fs::write(&refresh_ax, rlines).unwrap();
    let out_ref_ex = tmp.0.join("out_refresh_exhaust");
    let r_ref = run_wsp(&[
        "edit",
        "--cpu",
        "--model",
        dense_dir.to_str().unwrap(),
        "--kv-axioms",
        refresh_ax.to_str().unwrap(),
        "--load-cov",
        cov_path.to_str().unwrap(),
        "--top-cols",
        "12",
        "--max-kl",
        "10.0",
        "--max-cum-kl",
        "10.0",
        "--budget",
        "13",
        "--out",
        out_ref_ex.to_str().unwrap(),
    ]);
    assert!(r_ref.status.success(), "refresh budget exhaustion must exit 0: {}", String::from_utf8_lossy(&r_ref.stderr));
    let doc_ref = read_json(&out_ref_ex.join("edits.json"));
    assert!(guard_bool(&doc_ref, "accepted"), "group 0 must stay committed");
    assert_eq!(doc_ref.get("ops").unwrap().as_array().unwrap().len(), 1, "group 1 must be skipped cleanly");
    assert_eq!(doc_ref.get("forwards_used").and_then(Json::as_u64), Some(11));
}

#[test]
fn resumed_multigroup_kv_axioms_advances_step_kl_while_keeping_prior_w0_anchored() {
    let tmp = TmpDir::new("kv-w0-resumed-2g");
    let dense_dir = tmp.0.join("dense_3l");
    let d = 16usize;
    write_dense_bf16(&dense_dir, 3, d, 24, 0x5753_5057_7703);

    let corpus = tmp.0.join("cov_corpus.txt");
    std::fs::write(&corpus, "abcdefghijklmnoabcdefghijklmnoabcdefghijklmno").unwrap();
    let cov_path = tmp.0.join("dense3.cov");
    let bc = run_wsp(&[
        "build-cov",
        "--cpu",
        "--model",
        dense_dir.to_str().unwrap(),
        "--corpus",
        corpus.to_str().unwrap(),
        "--save-cov",
        cov_path.to_str().unwrap(),
    ]);
    assert!(bc.status.success(), "build-cov 3-layer failed: {}", String::from_utf8_lossy(&bc.stderr));

    let prompt: [u32; 6] = [1, 3, 5, 7, 9, 11];
    let key_pos = 4usize;
    let mk_line = |layer: usize, val: f64| {
        format!(
            "{{\"layer\":{layer},\"prompt_tokens\":[1,3,5,7,9,11],\"key_pos\":4,\"target_prompt_tokens\":[1,3,5,7,9,11],\"target_pos\":4,\"v_delta_f64_bits_hex\":[{}]}}\n",
            v_delta_hex_vec(&vec![val; d]),
        )
    };

    // Invocation 1: commit layer 0 into --session-state (W0 -> W1).
    let ax_s1 = tmp.0.join("ax_s1.jsonl");
    std::fs::write(&ax_s1, mk_line(0, 0.12)).unwrap();
    let state_path = tmp.0.join("sess.json");
    let out_s1 = tmp.0.join("out_s1");
    let r1 = run_wsp(&[
        "edit", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--kv-axioms", ax_s1.to_str().unwrap(), "--load-cov", cov_path.to_str().unwrap(),
        "--top-cols", "12", "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "30",
        "--session-state", state_path.to_str().unwrap(), "--out", out_s1.to_str().unwrap(),
    ]);
    assert!(r1.status.success(), "invocation 1 failed: {}", String::from_utf8_lossy(&r1.stderr));
    assert!(guard_bool(&read_json(&out_s1.join("edits.json")), "accepted"));

    // Reference W2: resume W1 and apply only layer 1 (group 0 of invocation 2).
    let state_w2 = tmp.0.join("sess_w2.json");
    std::fs::copy(&state_path, &state_w2).unwrap();
    let ax_l1 = tmp.0.join("ax_l1.jsonl");
    std::fs::write(&ax_l1, mk_line(1, 0.09)).unwrap();
    let out_w2 = tmp.0.join("out_w2");
    let r_w2 = run_wsp(&[
        "edit", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--kv-axioms", ax_l1.to_str().unwrap(), "--load-cov", cov_path.to_str().unwrap(),
        "--top-cols", "12", "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "30",
        "--session-state", state_w2.to_str().unwrap(), "--out", out_w2.to_str().unwrap(),
    ]);
    assert!(r_w2.status.success(), "w2 ref failed: {}", String::from_utf8_lossy(&r_w2.stderr));

    // Invocation 2 (w0.is_some() && groups.len() == 2): resume W1 with layers 1 & 2 (W1 -> W2 -> W3).
    let ax_s2 = tmp.0.join("ax_s2.jsonl");
    std::fs::write(&ax_s2, format!("{}{}", mk_line(1, 0.09), mk_line(2, 0.05))).unwrap();
    let out_s2 = tmp.0.join("out_s2");
    let r2 = run_wsp(&[
        "edit", "--cpu", "--model", dense_dir.to_str().unwrap(),
        "--kv-axioms", ax_s2.to_str().unwrap(), "--load-cov", cov_path.to_str().unwrap(),
        "--top-cols", "12", "--max-kl", "10.0", "--max-cum-kl", "10.0", "--budget", "40",
        "--session-state", state_path.to_str().unwrap(), "--out", out_s2.to_str().unwrap(),
    ]);
    assert!(r2.status.success(), "resumed 2-group edit failed: {}", String::from_utf8_lossy(&r2.stderr));
    let doc_s2 = read_json(&out_s2.join("edits.json"));
    assert!(guard_bool(&doc_s2, "accepted"));
    assert_eq!(doc_s2.get("ops").unwrap().as_array().unwrap().len(), 3);

    // Independent 0-ULP verification: step KL == KL(W2 || W3) != KL(W1 || W3), cum KL == KL(W0 || W3).
    let w0 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let (w0_logits, _) = eval_kl_nlls_t0(&w0, &prompt, key_pos);
    let mut w1 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut w1, &dense_dir, &out_s1.join("edits.json")).unwrap();
    let (w1_logits, _) = eval_kl_nlls_t0(&w1, &prompt, key_pos);
    let mut w2 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut w2, &dense_dir, &out_w2.join("edits.json")).unwrap();
    let (w2_logits, _) = eval_kl_nlls_t0(&w2, &prompt, key_pos);
    let mut w3 = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    apply_wsp_patch_file(&mut w3, &dense_dir, &out_s2.join("edits.json")).unwrap();
    let (w3_logits, _) = eval_kl_nlls_t0(&w3, &prompt, key_pos);

    let kl_w2_w3 = kl_divergence_logits_t0(&w2_logits, &w3_logits).unwrap();
    let kl_w1_w3 = kl_divergence_logits_t0(&w1_logits, &w3_logits).unwrap();
    let kl_w0_w3 = kl_divergence_logits_t0(&w0_logits, &w3_logits).unwrap();
    assert_eq!(guard_f64(&doc_s2, "kl").to_bits(), kl_w2_w3.to_bits(), "resumed step KL must advance to W2 (0-ULP)");
    assert_ne!(kl_w2_w3.to_bits(), kl_w1_w3.to_bits(), "W2->W3 must differ from invocation-start W1->W3");
    assert_eq!(guard_f64(&doc_s2, "cum_w0_kl").to_bits(), kl_w0_w3.to_bits(), "resumed cum_w0_kl must stay anchored to W0 (0-ULP)");
}
