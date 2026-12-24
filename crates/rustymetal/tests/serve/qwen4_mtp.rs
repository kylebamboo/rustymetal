#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `rustymetal serve` with a Qwen4 MTP head at `B >= 2`: the batched adaptive draft depth backs
//! off when the (synthetic, mostly rejected) drafts fail and re-probes after
//! `MTP_REPROBE_INTERVAL` undrafted tokens, while every output equals serving without MTP.

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Header, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::serve::{ServeConfig, ShutdownHandle, SpecConfig, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::Device;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

const V: usize = 264;

fn byte_char(b: u8) -> char {
    let direct = |c: u8| (33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174;
    if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap() }
}

fn tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }
    fn norm(&mut self, n: usize) -> Vec<f32> {
        self.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect()
    }
}

/// A 4-layer `qwen4exp` (3 Gated DeltaNet + 1 QSA attention layer, MoE, PLE, 4-stream
/// hyper-connections) with one MTP block, vocabulary [`V`]; the output head favours `a..z`.
fn write_qwen4_mtp_gguf(path: &Path) {
    let (d, layers, mtp) = (64usize, 4usize, 1usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k) = (1usize, 3usize, 1usize, 32usize, 4usize);
    let mut r = Rng(0x5157_454e_3402);
    let mut ts: Vec<(String, GgmlType, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut put = |name: String, v: Vec<f32>, shape: &[usize], ty: GgmlType| {
        let data = match ty {
            GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
            GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
            t => rustymetal::gguf_quantize::encode(t, &v, *shape.last().unwrap(), 1, None).unwrap(),
        };
        ts.push((name, ty, shape.iter().rev().copied().collect(), data));
    };
    let mut head = r.vec(V * d, 0.05);
    for row in 97..=122 {
        for (c, x) in head[row * d..(row + 1) * d].iter_mut().zip(r.vec(d, 0.8)) {
            *c = 0.15 + x;
        }
    }
    put("token_embd.weight".into(), r.vec(V * d, 0.5), &[V, d], GgmlType::Q8_0);
    put("output.weight".into(), head, &[V, d], GgmlType::Q8_0);
    put("output_hc_norm.weight".into(), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
    put("output_hc_down.weight".into(), r.vec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K);
    put("output_hc_up.weight".into(), r.vec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0);
    put("per_layer_token_embd.weight".into(), r.vec(128 * ple_hd, 0.5), &[128, ple_hd], GgmlType::Q8_0);
    for i in 0..layers + mtp {
        let (is_mtp, p) = (i >= layers, format!("blk.{i}"));
        let is_lin = !is_mtp && i != 3;
        for s in ["attn", "ffn"] {
            put(format!("{p}.hc_{s}_norm.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.hc_{s}_down_inject.weight"), r.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K);
            put(format!("{p}.hc_{s}_up.weight"), r.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0);
        }
        if is_lin {
            put(format!("{p}.attn_qkv_gate.weight"), r.vec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0);
            put(format!("{p}.ssm_beta_alpha.weight"), r.vec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0);
            put(format!("{p}.ssm_conv1d.weight"), r.vec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32);
            put(format!("{p}.ssm_dt.bias"), r.vec(hv, 0.2), &[hv], GgmlType::F32);
            put(format!("{p}.ssm_a"), (0..hv).map(|j| -0.5 - 0.1 * j as f32).collect(), &[hv], GgmlType::F32);
            put(format!("{p}.ssm_norm.weight"), r.norm(dv), &[dv], GgmlType::F32);
            put(format!("{p}.ssm_out.weight"), r.vec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0);
        } else {
            put(format!("{p}.attn_q.weight"), r.vec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0);
            put(format!("{p}.attn_k.weight"), r.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0);
            put(format!("{p}.attn_v.weight"), r.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0);
            put(format!("{p}.attn_output.weight"), r.vec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0);
            put(format!("{p}.attn_q_norm.weight"), r.norm(hd), &[hd], GgmlType::F32);
            put(format!("{p}.attn_k_norm.weight"), r.norm(hd), &[hd], GgmlType::F32);
            put(format!("{p}.indexer.q_proj.weight"), r.vec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16);
            put(format!("{p}.indexer.k_proj.weight"), r.vec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16);
            put(format!("{p}.indexer.q_norm.weight"), r.norm(idx_d), &[idx_d], GgmlType::F32);
            put(format!("{p}.indexer.k_norm.weight"), r.norm(idx_d), &[idx_d], GgmlType::F32);
        }
        if i == ple_layer {
            put(format!("{p}.ple_key.weight"), r.vec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16);
            put(format!("{p}.ple_value.weight"), r.vec(d * d, 0.3), &[d, d], GgmlType::BF16);
            put(format!("{p}.ple_norm_key.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.ple_norm_query.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.ple_norm_conv.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.ple_conv1d.weight"), r.vec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16);
        }
        put(format!("{p}.ffn_gate_inp.weight"), r.vec(ne * d, 0.3), &[ne, d], GgmlType::F32);
        put(format!("{p}.ffn_gate_exps.weight"), r.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_up_exps.weight"), r.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_down_exps.weight"), r.vec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0);
        put(format!("{p}.ffn_gate_inp_shexp.weight"), r.vec(d, 0.3), &[d], GgmlType::F32);
        put(format!("{p}.ffn_gate_shexp.weight"), r.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_up_shexp.weight"), r.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_down_shexp.weight"), r.vec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0);
        if is_mtp {
            put(format!("{p}.nextn.eh_proj.weight"), r.vec(d * 2 * d, 0.2), &[d, 2 * d], GgmlType::Q8_0);
            put(format!("{p}.nextn.enorm.weight"), r.norm(d), &[d], GgmlType::F32);
            put(format!("{p}.nextn.hnorm.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.nextn.hc_head_norm.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.nextn.hc_head_down.weight"), r.vec(lr * hc_dim, 0.25), &[lr, hc_dim], GgmlType::Q8_0);
            put(format!("{p}.nextn.hc_head_up.weight"), r.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0);
        }
    }
    let u = |x: usize| Value::U32(x as u32);
    let k = |s: &str| format!("qwen4exp.{s}");
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        (k("block_count"), u(layers + mtp)),
        (k("nextn_predict_layers"), u(mtp)),
        (k("embedding_length"), u(d)),
        (k("vocab_size"), u(V)),
        (k("attention.head_count"), u(h)),
        (k("attention.head_count_kv"), u(hkv)),
        (k("attention.key_length"), u(hd)),
        (k("attention.value_length"), u(hd)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), u(rotary)),
        (k("rope.freq_base"), Value::F32(10_000_000.0)),
        (k("rope.dimension_sections"), Value::Array(ArrayValue::U32(vec![3, 3, 2, 0]))),
        (k("attention.recurrent_layers"), Value::Array(ArrayValue::Bool(vec![true, true, true, false, false]))),
        (k("ssm.conv_kernel"), u(kc)),
        (k("ssm.state_size"), u(dk)),
        (k("ssm.group_count"), u(hk)),
        (k("ssm.time_step_rank"), u(hv)),
        (k("ssm.inner_size"), u(hv * dv)),
        (k("expert_count"), u(ne)),
        (k("expert_used_count"), u(top_e)),
        (k("expert_feed_forward_length"), u(exp_ff)),
        (k("expert_shared_feed_forward_length"), u(exp_ff)),
        (k("expert_weights_norm"), Value::Bool(true)),
        (k("hyper_connection.count"), u(hc)),
        (k("hyper_connection.low_rank"), u(lr)),
        (k("attention.indexer.head_count"), u(idx_h)),
        (k("attention.indexer.key_length"), u(idx_d)),
        (k("attention.indexer.top_k"), u(idx_topk)),
        (k("attention.compress_ratios"), Value::Array(ArrayValue::U32(vec![0, 0, 0, kpool as u32, kpool as u32]))),
        (k("ple.layers"), Value::Array(ArrayValue::U32(vec![ple_layer as u32]))),
        (k("ple.ngram_size"), u(ngram)),
        (k("ple.heads_per_ngram"), u(h_per)),
        (k("ple.conv_kernel"), u(ple_k)),
        (k("ple.eos_token_id"), u(257)),
        (k("embedding_length_per_layer_input"), u(ple_hd)),
        (k("ple.layer_multipliers"), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        (k("ple.head_offsets"), Value::Array(ArrayValue::U64(vec![0, 64]))),
        (k("ple.head_vocab_sizes"), Value::Array(ArrayValue::U64(vec![64, 64]))),
    ];
    let specs = ts.iter().map(|(n, ty, dims, _)| TensorSpec { name: n.clone(), ty: *ty, dims: dims.clone() }).collect();
    let mut w = GgufWriter::new(std::io::BufWriter::new(std::fs::File::create(path).unwrap()), &md, specs).unwrap();
    for (_, _, _, data) in &ts {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

/// A fresh fixture per test (bind the guard: dropping it deletes the file).
fn model_file() -> TmpPath {
    let p = TmpPath::new("rustymetal-serve-qwen4-mtp", "model.gguf");
    write_qwen4_mtp_gguf(&p);
    p
}

fn spawn(path: &Path, mtp: bool) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let path: PathBuf = path.to_path_buf();
    let jh = std::thread::spawn(move || {
        let model = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        assert!(model.qwen4.as_ref().unwrap().mtp.is_some(), "fixture must load its MTP head");
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 2,
            ctx_size: 512,
            alias: "q4-mtp".into(),
            reasoning_split: false,
            metrics: true,
            mtp_draft_k: if mtp { None } else { Some(0) },
            // MTP is the only drafter, so the draft counter measures MTP.
            spec: SpecConfig { ngram: Some(false), ..SpecConfig::default() },
            ..ServeConfig::default()
        };
        let (_, res) = serve_with_listener(listener, &model, &tokenizer(), cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    assert!(head.contains(" 200 "), "{head}\n{payload}");
    payload.to_string()
}

fn complete(addr: SocketAddr, prompt: &str, max_tokens: usize) -> String {
    let body = format!(
        "{{\"prompt\":{},\"max_tokens\":{max_tokens},\"temperature\":0,\"cache_prompt\":false}}",
        rustymetal::serve::chat::json_quote(prompt)
    );
    let j = json::parse(&http(addr, "POST", "/v1/completions", &body)).unwrap();
    j.get("choices").unwrap().as_array().unwrap()[0].get("text").unwrap().as_str().unwrap().to_string()
}

fn metric(m: &str, name: &str) -> u64 {
    let line = m.lines().find(|l| l.starts_with(&format!("rustymetal:{name} "))).unwrap_or_else(|| panic!("no {name}:\n{m}"));
    line.rsplit(' ').next().unwrap().parse().unwrap()
}

fn drafted(addr: SocketAddr, completed: u64) -> u64 {
    for _ in 0..500 {
        let m = http(addr, "GET", "/metrics", "");
        if metric(&m, "requests_completed_total") >= completed {
            return metric(&m, "n_draft_total");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("{completed} completed requests never showed up in /metrics");
}

const PROMPTS: [&str; 2] = ["the quick brown fox jumps", "over the lazy dog again and"];

/// Two concurrent greedy requests (`max_tokens` each): outputs and the MTP draft count.
fn run_pair(path: &Path, mtp: bool, max_tokens: usize) -> (Vec<String>, u64) {
    let (h, jh) = spawn(path, mtp);
    let addr = h.local_addr();
    let outs: Vec<String> = std::thread::scope(|s| {
        let hs: Vec<_> = PROMPTS.iter().map(|p| s.spawn(move || complete(addr, p, max_tokens))).collect();
        hs.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let d = drafted(addr, 2);
    h.shutdown();
    jh.join().unwrap();
    (outs, d)
}

/// The synthetic MTP head's drafts are rejected, so both batched slots back off after the
/// 16-verify EWMA warmup and re-probe with one token every `MTP_REPROBE_INTERVAL` (32) undrafted
/// tokens; the outputs equal plain greedy decoding either way.
#[test]
fn batched_mtp_backs_off_then_reprobes_and_matches_plain_decoding() {
    let max_tokens = 300;
    let model = model_file();
    let (plain, d0) = run_pair(&model, false, max_tokens);
    assert_eq!(d0, 0);
    let (with_mtp, drafted) = run_pair(&model, true, max_tokens);
    assert_eq!(with_mtp, plain, "batched MTP changed the greedy outputs");
    assert!(drafted >= 2 * 16 * 3 + 2 * 5, "backed-off batched slots never completed warmup + reprobe: {drafted} draft tokens");
    assert!(drafted < 2 * 200, "backed-off batched slots never backed off after warmup: {drafted} draft tokens");
}

/// Two short-context non-grammar batched slots configured at `K=3` must honor EWMA's 16-verify
/// warmup (NOT drop to `K=0` after 4 rejected verifies) while matching plain decoding bit-exact.
#[test]
fn batched_mtp_ewma_honors_16_step_warmup_on_dual_slot_serve() {
    let max_tokens = 24;
    let model = model_file();
    let (plain, d0) = run_pair(&model, false, max_tokens);
    assert_eq!(d0, 0);
    let (with_mtp, drafted) = run_pair(&model, true, max_tokens);
    assert_eq!(with_mtp, plain, "batched EWMA warmup changed greedy outputs");
    // Legacy 4-step non-grammar limiter capped 2 rejecting slots at ~2*4*2 = 16 draft tokens.
    // EWMA's 16-verify warmup at cap=3 proposes ~2*16*3 = 96 draft tokens.
    assert!(
        drafted >= 2 * 12 * 3,
        "batched EWMA warmup must stay active past 4 rejected verifies (got {drafted} draft tokens)"
    );
}

/// Dual-slot Qwen4 `PrunedDraftHead`:
/// 1. Direct `propose_draft_batch_with_head` with a subset excluding `a..z` (`97..=122`) changes
///    the greedy slot's draft argmax to a remapped subset token (matching single-slot bit-exact),
///    while keeping both a sampled (`allow_pruned = false`) sibling and an active
///    `DraftMaskPlan::Multiple` grammar sibling on full logits.
/// 2. End-to-end dual-slot `serve_with_listener` (`slots: 2`, `PrunedDraftHeadMode::Blocks256`)
///    keeps target emissions identical to `Off` across concurrent greedy + sampled and greedy +
///    grammar pairs.
#[test]
fn batched_qwen4_pruned_head_remaps_greedy_bypasses_sampled_and_grammar_and_matches_target() {
    use rustymetal::grammar::{GrammarActivation, GrammarSession, VocabByteTrie, compile_gbnf};
    use rustymetal::kvcache::KvCacheConfig;
    use rustymetal::mtp::{
        PrunedDraftHead, PrunedDraftHeadMode, encode_rmvf, pruned_head_tokenizer_sha256,
    };

    let model_path = model_file();
    let tok = tokenizer();
    let model = Gguf::open(&model_path, Device::Gpu).unwrap().load_model().unwrap();
    let mtp = model.qwen4.as_ref().unwrap().mtp.as_ref().unwrap();
    // Subset excludes `a..z` (`97..=122`, which `output.weight` boosts) so pruning measurably
    // changes the greedy draft argmax.
    let subset: Vec<u32> = (10u32..74).collect();
    let tbl_path = TmpPath::new("q4_pruned_rmvf", "bin");
    std::fs::write(&tbl_path, encode_rmvf(V as u32, pruned_head_tokenizer_sha256(&tok), &subset)).unwrap();
    let (pruned_opt, warn) = PrunedDraftHead::load_for_model(
        PrunedDraftHeadMode::Blocks256,
        Some(&tbl_path),
        None,
        &model,
        &tok,
    )
    .unwrap();
    assert!(warn.is_none());
    let pruned = pruned_opt.expect("Qwen4 MTP model must gather PrunedDraftHead");

    // Seed two distinct `[1, 1, Hc=4, D=64]` residual states and MTP KV caches.
    let mut rng = Rng(0x7177_3450_5255);
    let hc0 = rustymetal::Array::from_slice(&rng.vec(4 * 64, 0.5), &[1, 1, 4, 64], Device::Gpu).unwrap();
    let hc1 = rustymetal::Array::from_slice(&rng.vec(4 * 64, 0.5), &[1, 1, 4, 64], Device::Gpu).unwrap();
    let mut base_st0 = rustymetal::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    let mut base_st1 = rustymetal::qwen4::Qwen4MtpState::new(KvCacheConfig::default());
    mtp.populate_state_only(&model, &hc0, &[97], &mut base_st0).unwrap();
    mtp.populate_state_only(&model, &hc1, &[98], &mut base_st1).unwrap();
    let mut seed_roots = base_st0.arrays();
    seed_roots.extend(base_st1.arrays());
    rustymetal::eval(&seed_roots).unwrap();
    let anchors = [97u32, 98u32];
    let ks = [2usize, 2usize];
    let stops = [257u32];

    // Full-vocab baseline for both slots.
    let (mut f0, mut f1) = (base_st0.clone(), base_st1.clone());
    let full_batch = mtp
        .propose_draft_batch(
            &model,
            &[&hc0, &hc1],
            &anchors,
            &mut [&mut f0, &mut f1],
            &stops,
            &ks,
            vec![None, None],
        )
        .unwrap();
    assert!(!full_batch[0].is_empty() && !full_batch[1].is_empty());
    assert!(
        !subset.contains(&full_batch[0][0]),
        "fixture full-vocab draft argmax ({}) must lie outside subset so pruning changes it",
        full_batch[0][0]
    );

    // Single-slot pruned reference for slot 0.
    let mut seq_p0 = base_st0.clone();
    let seq_pruned_0 = mtp
        .propose_draft_with_sampling_and_head(
            &model,
            &hc0,
            anchors[0],
            &mut seq_p0,
            &stops,
            ks[0],
            None,
            None,
            0.0,
            Some(&pruned),
        )
        .unwrap();
    assert!(!seq_pruned_0.is_empty());
    assert!(subset.contains(&seq_pruned_0[0]), "pruned draft must come from subset");
    assert_ne!(seq_pruned_0[0], full_batch[0][0], "pruned subset must change greedy draft argmax");

    // Case 1: Dual-slot [greedy (pruned), sampled (allow_pruned = false -> full head)].
    let (mut s0, mut s1) = (base_st0.clone(), base_st1.clone());
    let mixed_sampled = mtp
        .propose_draft_batch_with_head(
            &model,
            &[&hc0, &hc1],
            &anchors,
            &mut [&mut s0, &mut s1],
            &stops,
            &ks,
            vec![None, None],
            Some(&pruned),
            &[true, false],
        )
        .unwrap();
    assert_eq!(mixed_sampled[0], seq_pruned_0, "greedy batched Qwen4 slot must use PrunedDraftHead");
    assert_eq!(mixed_sampled[1], full_batch[1], "sampled sibling must bypass PrunedDraftHead to full head");

    // Case 2: Dual-slot [greedy (pruned), active Multiple grammar ("a"|"b"|"c" -> full head)].
    let trie = VocabByteTrie::build(&tok, &stops, V).unwrap();
    let gbnf = compile_gbnf(r#"root ::= ("a" | "b" | "c")+"#).unwrap();
    let mut gs_seq = GrammarSession::new(&gbnf, GrammarActivation::OnAnswerStart, true, V).unwrap();
    let mut seq_g1 = base_st1.clone();
    let seq_gram_1 = {
        let mut pr = gs_seq.draft_probe();
        mtp.propose_draft_with_sampling_and_head(
            &model,
            &hc1,
            anchors[1],
            &mut seq_g1,
            &stops,
            ks[1],
            Some((&mut pr, &trie)),
            None,
            0.0,
            Some(&pruned),
        )
        .unwrap()
    };
    assert!(!seq_gram_1.is_empty());
    assert!(
        seq_gram_1.iter().all(|t| matches!(t, 97..=99)),
        "active Multiple grammar must select from full head (a|b|c), got {seq_gram_1:?}"
    );
    let mut gs_bat = GrammarSession::new(&gbnf, GrammarActivation::OnAnswerStart, true, V).unwrap();
    let (mut g0, mut g1) = (base_st0.clone(), base_st1.clone());
    let mixed_gram = {
        let mut pr = gs_bat.draft_probe();
        mtp.propose_draft_batch_with_head(
            &model,
            &[&hc0, &hc1],
            &anchors,
            &mut [&mut g0, &mut g1],
            &stops,
            &ks,
            vec![None, Some((&mut pr, &trie))],
            Some(&pruned),
            &[true, true],
        )
        .unwrap()
    };
    assert_eq!(mixed_gram[0], seq_pruned_0, "greedy sibling must still use PrunedDraftHead alongside grammar slot");
    assert_eq!(mixed_gram[1], seq_gram_1, "active Multiple grammar sibling must bypass PrunedDraftHead");

    // Case 3: Single-eligible-slot batch (`b == 1`) also respects `allow_pruned_per_slot`.
    let mut b1_p = base_st0.clone();
    let d_b1_p = mtp
        .propose_draft_batch_with_head(
            &model,
            &[&hc0],
            &[anchors[0]],
            &mut [&mut b1_p],
            &stops,
            &[ks[0]],
            vec![None],
            Some(&pruned),
            &[true],
        )
        .unwrap();
    assert_eq!(d_b1_p[0], seq_pruned_0, "b==1 propose_draft_batch_with_head must honor pruned_head");
    let mut b1_f = base_st0.clone();
    let d_b1_f = mtp
        .propose_draft_batch_with_head(
            &model,
            &[&hc0],
            &[anchors[0]],
            &mut [&mut b1_f],
            &stops,
            &[ks[0]],
            vec![None],
            Some(&pruned),
            &[false],
        )
        .unwrap();
    assert_eq!(d_b1_f[0], full_batch[0], "b==1 propose_draft_batch_with_head must honor allow_pruned=false");

    // Case 4: Full dual-slot `serve_with_listener` HTTP parity (`Blocks256` vs `Off`).
    let run_serve = |mode: PrunedDraftHeadMode, tbl: Option<PathBuf>| -> (String, String, String, String, u64) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let path_c = model_path.to_path_buf();
        let jh = std::thread::spawn(move || {
            let m = Gguf::open(&path_c, Device::Gpu).unwrap().load_model().unwrap();
            let cfg = ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                slots: 2,
                ctx_size: 512,
                alias: "q4-pruned".into(),
                reasoning_split: false,
                metrics: true,
                mtp_draft_k: Some(3),
                spec: SpecConfig { ngram: Some(false), ..SpecConfig::default() },
                pruned_draft_head: mode,
                pruned_draft_head_table: tbl,
                ..ServeConfig::default()
            };
            let (_, res) = serve_with_listener(listener, &m, &tokenizer(), cfg, Some(tx)).unwrap();
            res.unwrap();
        });
        let h = rx.recv().unwrap();
        let addr = h.local_addr();
        let post = |body: String| -> String {
            let j = json::parse(&http(addr, "POST", "/v1/completions", &body)).unwrap();
            j.get("choices").unwrap().as_array().unwrap()[0].get("text").unwrap().as_str().unwrap().to_string()
        };
        let (g_out, s_out) = std::thread::scope(|sc| {
            let b0 = format!(
                "{{\"prompt\":{},\"max_tokens\":10,\"temperature\":0,\"cache_prompt\":false}}",
                rustymetal::serve::chat::json_quote(PROMPTS[0])
            );
            let b1 = format!(
                "{{\"prompt\":{},\"max_tokens\":10,\"temperature\":0.8,\"top_k\":40,\"seed\":7,\"cache_prompt\":false}}",
                rustymetal::serve::chat::json_quote(PROMPTS[1])
            );
            let h0 = sc.spawn(move || post(b0));
            let h1 = sc.spawn(move || post(b1));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let (g2_out, gram_out) = std::thread::scope(|sc| {
            let b0 = format!(
                "{{\"prompt\":{},\"max_tokens\":10,\"temperature\":0,\"cache_prompt\":false}}",
                rustymetal::serve::chat::json_quote(PROMPTS[0])
            );
            let b1 = format!(
                "{{\"prompt\":{},\"max_tokens\":10,\"temperature\":0,\"grammar\":\"root ::= (\\\"a\\\" | \\\"b\\\" | \\\"c\\\")+\",\"cache_prompt\":false}}",
                rustymetal::serve::chat::json_quote(PROMPTS[1])
            );
            let h0 = sc.spawn(move || post(b0));
            let h1 = sc.spawn(move || post(b1));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let d = drafted(addr, 4);
        h.shutdown();
        jh.join().unwrap();
        (g_out, s_out, g2_out, gram_out, d)
    };

    let off = run_serve(PrunedDraftHeadMode::Off, None);
    let pruned_res = run_serve(PrunedDraftHeadMode::Blocks256, Some(tbl_path.to_path_buf()));
    assert_eq!(pruned_res.0, off.0, "dual-slot greedy emission changed under PrunedDraftHead");
    assert_eq!(pruned_res.1, off.1, "dual-slot sampled sibling emission changed under PrunedDraftHead");
    assert_eq!(pruned_res.2, off.2, "dual-slot greedy emission alongside grammar changed under PrunedDraftHead");
    assert_eq!(pruned_res.3, off.3, "dual-slot grammar sibling emission changed under PrunedDraftHead");
    assert!(pruned_res.4 > 0, "batched Qwen4 serve with PrunedDraftHead must propose drafts");
}

/// High-concurrency serving (`slots = 17`: 16-slot batch chunk + 1 leftover singleton routed
/// through `route_to_fallback -> step_slot -> mtp_verify_step`) must thread live concurrency
/// `active_slots` into both the batched path and the fallback `mtp_verify_step` path so
/// `ewma_depth_cap(..., active_slots >= 9) == 0` caps drafting instead of hardcoding `1`.
#[test]
fn fallback_mtp_serve_threads_live_concurrency_cap() {
    let model_path = model_file();
    let run_concurrent = |slots: usize, n_reqs: usize, mtp: bool| -> (Vec<String>, u64) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let path_c = model_path.to_path_buf();
        let jh = std::thread::spawn(move || {
            let m = Gguf::open(&path_c, Device::Gpu).unwrap().load_model().unwrap();
            let cfg = ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                slots,
                ctx_size: 256,
                prefill_chunk: 4,
                alias: "q4-conc".into(),
                reasoning_split: false,
                metrics: true,
                mtp_draft_k: if mtp { Some(3) } else { Some(0) },
                spec: SpecConfig { ngram: Some(false), ..SpecConfig::default() },
                ..ServeConfig::default()
            };
            let (_, res) = serve_with_listener(listener, &m, &tokenizer(), cfg, Some(tx)).unwrap();
            res.unwrap();
        });
        let h = rx.recv().unwrap();
        let addr = h.local_addr();
        let prompt = "the quick brown fox jumps over the lazy dog again";
        let outs: Vec<String> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..n_reqs)
                .map(|_| sc.spawn(move || complete(addr, prompt, 10)))
                .collect();
            hs.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let d = drafted(addr, n_reqs as u64);
        h.shutdown();
        jh.join().unwrap();
        (outs, d)
    };

    let (plain_1, _) = run_concurrent(1, 1, false);
    let (mtp_1, d1) = run_concurrent(1, 1, true);
    assert_eq!(mtp_1, plain_1);
    assert!(d1 >= 20, "single slot must draft at K=3 (got {d1})");

    // 17 concurrent slots (`MAX_DECODE_BATCH = 16` + 1 leftover singleton routed to fallback
    // `step_slot -> mtp_verify_step`): live concurrency (`>= 9`) caps EWMA depth to `0` while
    // slots overlap, keeping total drafts far below `17 * d1` and matching plain greedy outputs.
    let (mtp_17, d17) = run_concurrent(17, 17, true);
    for out in &mtp_17 {
        assert_eq!(out, &plain_1[0], "17-slot concurrent MTP changed greedy output");
    }
    assert!(
        d17 < 8 * d1,
        "live concurrency cap must throttle 17-slot batch + fallback singleton (1-slot={d1}, 17-slot={d17})"
    );
}

/// `generate --image --mtp`: the MTP prefill chunks never split an image (here a 6-token image
/// crossing the 4-token chunk boundary), and MTP decoding stays lossless against plain decoding.
#[test]
fn mtp_prefill_keeps_an_image_whole_across_the_chunk_boundary() {
    use rustymetal::kvcache::KvCacheConfig;
    use rustymetal::vision::media::MediaStore;
    let file = model_file();
    let mut model = Gguf::open(&file, Device::Gpu).unwrap().load_model().unwrap();
    let store = std::sync::Arc::new(MediaStore::new(258, 1 << 24));
    let rows: Vec<f32> = (0..6 * 64).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 0.6).collect();
    let embeds = rustymetal::Array::from_slice(&rows, &[6, 64], Device::Gpu).unwrap();
    let img = store.get_or_encode([7; 32], || Ok(rustymetal::vision::ImageEmbedding { embeds, nx: 3, ny: 2 })).unwrap().token_ids();
    model.media = Some(store);
    let prompt = [vec![97u32, 98, 99], img, vec![100, 101]].concat(); // image at 3..9, chunks of 4
    let kv = KvCacheConfig { prefill_chunk: Some(4), ..Default::default() };
    let sp = rustymetal::random::SamplerChainParams::default();
    let mut c_base = model.new_cache_with(kv).unwrap();
    let mut ss_base = rustymetal::random::SamplerState::new(&sp, Default::default(), &prompt);
    let base = model
        .generate_with_sampler_in(&mut c_base, &prompt, 6, &[], &sp, &mut ss_base, rustymetal::random::Key::new(1), |_| {})
        .unwrap();
    let mtp = model.qwen4.as_ref().unwrap().mtp.as_ref().unwrap();
    let mut c = model.new_cache_with(kv).unwrap();
    let mut ms = rustymetal::qwen4::Qwen4MtpState::new(kv);
    let mut ss = rustymetal::random::SamplerState::new(&sp, Default::default(), &prompt);
    let (toks, _, _) = mtp
        .generate_with_sampler_in(&model, &mut c, &mut ms, &prompt, 6, &[], &sp, &mut ss, rustymetal::random::Key::new(1), rustymetal::qwen4::QWEN4_MTP_DEFAULT_K, |_| {})
        .unwrap();
    assert_eq!(toks, base, "MTP with an image must match plain decoding");
}
