//! Regression tests for call-local `force_exact` propagation through all four architecture
//! delegates of `LlamaModel::hidden_states_at_exact` and `LlamaModel::pre_mlp_states_at`
//! (Llama 4, gpt-oss, Muse-Glimmer, Gemma 4):
//! - Positive control: ordinary `hidden_states_at` under `ExecMode::Fast` emits affected Fast ops.
//! - Forced Exact: `hidden_states_at_exact` (and `pre_mlp_states_at` where supported) on the same
//!   `ExecMode::Fast` model emits 0 `Fast*` ops and matches `ExecMode::Exact` + `MatmulImpl::Exact`
//!   0-ULP bit-exact.
//! - Preserves cached `forward` / `forward_tapped` logit & decode parity and existing refusals.

use super::{GPU_LOCK, TmpPath, rand_f32};
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, GgufFormat, MatmulImpl, graph_stats};
use std::path::Path;

fn op_count(stats: &[(String, usize)], name: &str) -> usize {
    stats.iter().find(|(n, _)| n == name).map_or(0, |(_, c)| *c)
}

fn fast_ops(stats: &[(String, usize)]) -> Vec<(String, usize)> {
    stats.iter().filter(|(n, _)| n.starts_with("Fast")).cloned().collect()
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn q8_bytes(vals: &[f32]) -> Vec<u8> {
    reference::gguf_quant::quantize(GgufFormat::Q8_0, vals, None).unwrap()
}

fn rand_vals(rng: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + rng.uniform(-scale, scale)).collect()
}

fn write_gguf(path: &Path, md: &[(String, Value)], entries: &[(TensorSpec, Vec<u8>)]) {
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, md, specs).unwrap();
    for (_, bytes) in entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

fn push_f32(
    entries: &mut Vec<(TensorSpec, Vec<u8>)>,
    rng: &mut Rng,
    name: String,
    dims: Vec<usize>,
    scale: f32,
    center: f32,
) {
    let n: usize = dims.iter().product();
    let bytes = f32_bytes(&rand_vals(rng, n, scale, center));
    entries.push((TensorSpec { name, ty: GgmlType::F32, dims }, bytes));
}

fn push_q8(
    entries: &mut Vec<(TensorSpec, Vec<u8>)>,
    rng: &mut Rng,
    name: String,
    dims: Vec<usize>,
    scale: f32,
) {
    let n: usize = dims.iter().product();
    let bytes = q8_bytes(&rand_vals(rng, n, scale, 0.0));
    entries.push((TensorSpec { name, ty: GgmlType::Q8_0, dims }, bytes));
}

fn perturb_adapter(model: &mut LlamaModel, seed: u64, scale: f32) {
    let dev = model.device;
    let ad = model.adapter.as_mut().unwrap();
    let params: Vec<Array> = ad
        .params()
        .into_iter()
        .enumerate()
        .map(|(idx, p)| {
            let v = rand_f32(p.size(), seed + idx as u64, scale);
            Array::from_slice(&v, p.shape(), dev).unwrap().astype(p.dtype())
        })
        .collect();
    ad.set_params(params).unwrap();
}

fn assert_cached_forward_tapped_parity(m: &LlamaModel, prefill: &[u32], next: &[u32], tap_layer: usize, label: &str) {
    let mut c_ord = m.new_cache();
    let mut c_tap = m.new_cache();
    let l_ord = m.forward(prefill, &mut c_ord, false).unwrap();
    let (l_tap, _) = m.forward_tapped(prefill, &mut c_tap, false, tap_layer).unwrap();
    assert_eq!(l_tap.to_bits().unwrap(), l_ord.to_bits().unwrap(), "{label}: forward_tapped prefill logits");
    let d_ord = m.forward(next, &mut c_ord, true).unwrap();
    let d_tap = m.forward(next, &mut c_tap, true).unwrap();
    assert_eq!(d_tap.to_bits().unwrap(), d_ord.to_bits().unwrap(), "{label}: post-tap cached decode");
}

fn assert_cached_forward_unchanged(m: &LlamaModel, prefill: &[u32], next: &[u32], before_l: &[u32], before_d: &[u32], label: &str) {
    let mut c = m.new_cache();
    let l = m.forward(prefill, &mut c, false).unwrap().to_bits().unwrap();
    let d = m.forward(next, &mut c, true).unwrap().to_bits().unwrap();
    assert_eq!(l, before_l, "{label}: cached prefill logits changed after exact tap");
    assert_eq!(d, before_d, "{label}: cached decode logits changed after exact tap");
}

fn capture_cached_forward(m: &LlamaModel, prefill: &[u32], next: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut c = m.new_cache();
    let l = m.forward(prefill, &mut c, false).unwrap().to_bits().unwrap();
    let d = m.forward(next, &mut c, true).unwrap().to_bits().unwrap();
    (l, d)
}

fn assert_taps_exact_bit_identical(
    fast_taps: &[Array],
    exact_taps: &[Array],
    label: &str,
) {
    assert_eq!(fast_taps.len(), exact_taps.len(), "{label}: tap count mismatch");
    for (idx, (got, want)) in fast_taps.iter().zip(exact_taps).enumerate() {
        let stats = graph_stats(&[got]);
        let leaked = fast_ops(&stats);
        assert!(leaked.is_empty(), "{label}[{idx}] leaked Fast ops: {leaked:?} (all={stats:?})");
        assert_eq!(
            got.to_bits().unwrap(),
            want.to_bits().unwrap(),
            "{label}[{idx}] must be 0-ULP bit-exact vs ExecMode::Exact + MatmulImpl::Exact"
        );
    }
}

// ================================================================================================
// 1. Llama 4: chunked iRoPE boundary + dense/MoE FFN + pre_mlp_states_at + adapted FFN + refusal
// ================================================================================================

fn build_synth_llama4_q8(path: &Path) {
    // 3 layers: layer 0 dense Q8_0 MLP, layer 1 MoE Q8_0 MLP, layer 2 dense Q8_0 MLP (so pre_mlp
    // capture at layer 2 exercises both a preceding dense FFN and a preceding MoE FFN); head_dim = 64
    // & chunk = 16 so T = 20 spans an iRoPE chunk boundary ([0..16), [16..20)) and triggers T1
    // FastFlashAttention on chunk 0.
    let (d, h, hkv, hd, v) = (64usize, 2, 1, 64, 48);
    let (ne, top_e, exp_ff, dense_ff, chunk) = (4usize, 2, 32, 64, 16);
    let mut rng = Rng::new(0x4c34_7a91);
    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), u(3)),
        ("llama4.embedding_length".into(), u(d)),
        ("llama4.vocab_size".into(), u(v)),
        ("llama4.attention.head_count".into(), u(h)),
        ("llama4.attention.head_count_kv".into(), u(hkv)),
        ("llama4.attention.key_length".into(), u(hd)),
        ("llama4.attention.value_length".into(), u(hd)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), u(chunk)),
        ("llama4.attention.temperature_floor_scale".into(), u(chunk)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), u(hd)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), u(ne)),
        ("llama4.expert_used_count".into(), u(top_e)),
        ("llama4.expert_feed_forward_length".into(), u(exp_ff)),
        ("llama4.feed_forward_length".into(), u(dense_ff)),
        ("llama4.interleave_moe_layer_step".into(), u(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut ts = Vec::new();
    push_q8(&mut ts, &mut rng, "token_embd.weight".into(), vec![d, v], 0.4);
    push_f32(&mut ts, &mut rng, "output_norm.weight".into(), vec![d], 0.2, 1.0);
    push_q8(&mut ts, &mut rng, "output.weight".into(), vec![d, v], 0.3);
    for i in 0..3 {
        let p = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut ts, &mut rng, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        push_q8(&mut ts, &mut rng, p("attn_q.weight"), vec![d, h * hd], 0.25);
        push_q8(&mut ts, &mut rng, p("attn_k.weight"), vec![d, hkv * hd], 0.25);
        push_q8(&mut ts, &mut rng, p("attn_v.weight"), vec![d, hkv * hd], 0.25);
        push_q8(&mut ts, &mut rng, p("attn_output.weight"), vec![h * hd, d], 0.25);
        push_f32(&mut ts, &mut rng, p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        if i == 1 {
            push_f32(&mut ts, &mut rng, p("ffn_gate_inp.weight"), vec![d, ne], 0.3, 0.0);
            push_q8(&mut ts, &mut rng, p("ffn_gate_exps.weight"), vec![d, exp_ff, ne], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_up_exps.weight"), vec![d, exp_ff, ne], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_down_exps.weight"), vec![exp_ff, d, ne], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_gate_shexp.weight"), vec![d, exp_ff], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_up_shexp.weight"), vec![d, exp_ff], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_down_shexp.weight"), vec![exp_ff, d], 0.25);
        } else {
            push_q8(&mut ts, &mut rng, p("ffn_gate.weight"), vec![d, dense_ff], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_up.weight"), vec![d, dense_ff], 0.25);
            push_q8(&mut ts, &mut rng, p("ffn_down.weight"), vec![dense_ff, d], 0.25);
        }
    }
    write_gguf(path, &md, &ts);
}

#[test]
fn llama4_exact_tap_forces_exact_across_chunk_boundary_and_pre_mlp() {
    let _g = GPU_LOCK.read().unwrap();
    let dir = TmpPath::dir("rmx_exact_tap", "llama4");
    let gguf = dir.join("llama4_q8.gguf");
    build_synth_llama4_q8(&gguf);

    let mut mf = Gguf::open(&gguf, Device::Gpu).unwrap().load_model().unwrap();
    let mut me = Gguf::open(&gguf, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = ExecMode::Fast;
    me.exec_mode = ExecMode::Exact;
    me.matmul_impl = MatmulImpl::Exact;

    let toks: Vec<u32> = (0..20u32).map(|i| (i * 7 + 3) % 48).collect();
    let layers = [0usize, 1usize, 2usize];

    // Positive control: ordinary hidden_states_at under ExecMode::Fast emits FastFlashAttention + FastGguf*
    let ord_taps = mf.hidden_states_at(&toks, &layers).unwrap();
    let ord_stats = graph_stats(&[&ord_taps[2]]);
    assert!(op_count(&ord_stats, "FastFlashAttention") > 0, "Llama 4 positive control missing FastFlashAttention: {ord_stats:?}");
    assert!(op_count(&ord_stats, "FastGgufMatmul") > 0, "Llama 4 positive control missing FastGgufMatmul: {ord_stats:?}");
    assert!(
        op_count(&ord_stats, "FastGgufAct") > 0 || op_count(&ord_stats, "FastGatherGgufMatmul") > 0,
        "Llama 4 positive control missing Fast FFN op: {ord_stats:?}"
    );

    // Forced Exact post-block (vs ordinary hidden_states_at on Exact oracle) and pre-MLP taps
    // (layer 2 pre-MLP exercises both preceding dense layer 0 FFN and preceding MoE layer 1 FFN)
    let (pre_l, pre_d) = capture_cached_forward(&mf, &toks[..18], &toks[18..19]);
    let got_exact = mf.hidden_states_at_exact(&toks, &layers).unwrap();
    let want_exact = me.hidden_states_at(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_exact, &want_exact, "llama4 base hidden_states_at_exact");
    assert_cached_forward_unchanged(&mf, &toks[..18], &toks[18..19], &pre_l, &pre_d, "llama4 base");

    // Also verify ExecMode::Exact + MatmulImpl::Fast obeys force_exact
    me.matmul_impl = MatmulImpl::Fast;
    let got_mm_fast = me.hidden_states_at_exact(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_mm_fast, &want_exact, "llama4 Exact+MatmulFast hidden_states_at_exact");
    me.matmul_impl = MatmulImpl::Exact;

    let got_pre = mf.pre_mlp_states_at(&toks, &layers).unwrap();
    let want_pre = me.pre_mlp_states_at(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_pre, &want_pre, "llama4 base pre_mlp_states_at");

    // With active LoRA on attention + dense/MoE FFN: adapted FFN must also obey call-local force_exact
    let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 41, ..LoraConfig::all_linear() };
    mf.adapter = Some(LoraAdapter::new(&mf, lcfg.clone()).unwrap());
    me.adapter = Some(LoraAdapter::new(&me, lcfg).unwrap());
    perturb_adapter(&mut mf, 410, 0.15);
    perturb_adapter(&mut me, 410, 0.15);
    let got_exact_lora = mf.hidden_states_at_exact(&toks, &layers).unwrap();
    let want_exact_lora = me.hidden_states_at(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_exact_lora, &want_exact_lora, "llama4 lora hidden_states_at_exact");
    let got_pre_lora = mf.pre_mlp_states_at(&toks, &layers).unwrap();
    let want_pre_lora = me.pre_mlp_states_at(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_pre_lora, &want_pre_lora, "llama4 lora pre_mlp_states_at");

    // Cached forward / forward_tapped parity preserved under Fast mode
    assert_cached_forward_tapped_parity(&mf, &toks[..18], &toks[18..19], 2, "llama4");

    // Existing chunked iRoPE AttnImpl::Flash refusal preserved verbatim
    mf.attn_impl = AttnImpl::Flash;
    match mf.hidden_states_at_exact(&toks, &layers) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, "Llama 4 chunked iRoPE does not support AttnImpl::Flash"),
        other => panic!("expected chunked iRoPE Flash refusal, got {:?}", other.err()),
    }
}

// ================================================================================================
// 2. gpt-oss: Fast GPU sink-attention (T <= 4 and T >= 16) + Q8_0 experts
// ================================================================================================

fn build_synth_gpt_oss_q8(path: &Path) {
    let (d, h, hkv, hd, l, v, e, k, f, w) = (32usize, 4, 2, 8, 2, 40, 4, 2, 32, 3);
    let mut rng = Rng::new(0x6770_7499);
    let u = |x: usize| Value::U32(x as u32);
    let md = vec![
        ("general.architecture".into(), Value::String("gpt-oss".into())),
        ("gpt-oss.block_count".into(), u(l)),
        ("gpt-oss.context_length".into(), u(128)),
        ("gpt-oss.embedding_length".into(), u(d)),
        ("gpt-oss.feed_forward_length".into(), u(f)),
        ("gpt-oss.expert_feed_forward_length".into(), u(f)),
        ("gpt-oss.attention.head_count".into(), u(h)),
        ("gpt-oss.attention.head_count_kv".into(), u(hkv)),
        ("gpt-oss.attention.key_length".into(), u(hd)),
        ("gpt-oss.attention.value_length".into(), u(hd)),
        ("gpt-oss.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("gpt-oss.attention.sliding_window".into(), u(w)),
        ("gpt-oss.rope.freq_base".into(), Value::F32(150_000.0)),
        ("gpt-oss.expert_count".into(), u(e)),
        ("gpt-oss.expert_used_count".into(), u(k)),
        ("gpt-oss.vocab_size".into(), u(v)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut ts = Vec::new();
    push_f32(&mut ts, &mut rng, "token_embd.weight".into(), vec![d, v], 0.6, 0.0);
    push_f32(&mut ts, &mut rng, "output_norm.weight".into(), vec![d], 0.2, 1.0);
    push_f32(&mut ts, &mut rng, "output.weight".into(), vec![d, v], 0.3, 0.0);
    for i in 0..l {
        let p = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut ts, &mut rng, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut ts, &mut rng, p("attn_q.weight"), vec![d, h * hd], 0.3, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_q.bias"), vec![h * hd], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_k.weight"), vec![d, hkv * hd], 0.3, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_k.bias"), vec![hkv * hd], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_v.weight"), vec![d, hkv * hd], 0.3, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_v.bias"), vec![hkv * hd], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_output.weight"), vec![h * hd, d], 0.25, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_output.bias"), vec![d], 0.2, 0.0);
        push_f32(&mut ts, &mut rng, p("attn_sinks.weight"), vec![h], 1.2, 0.4);
        push_f32(&mut ts, &mut rng, p("post_attention_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut ts, &mut rng, p("ffn_gate_inp.weight"), vec![d, e], 0.4, 0.0);
        push_f32(&mut ts, &mut rng, p("ffn_gate_inp.bias"), vec![e], 0.3, 0.0);
        push_q8(&mut ts, &mut rng, p("ffn_gate_exps.weight"), vec![d, f, e], 1.2);
        push_f32(&mut ts, &mut rng, p("ffn_gate_exps.bias"), vec![f, e], 0.25, 0.0);
        push_q8(&mut ts, &mut rng, p("ffn_up_exps.weight"), vec![d, f, e], 1.2);
        push_f32(&mut ts, &mut rng, p("ffn_up_exps.bias"), vec![f, e], 0.25, 0.0);
        push_q8(&mut ts, &mut rng, p("ffn_down_exps.weight"), vec![f, d, e], 0.3);
        push_f32(&mut ts, &mut rng, p("ffn_down_exps.bias"), vec![d, e], 0.25, 0.0);
    }
    write_gguf(path, &md, &ts);
}

#[test]
fn gpt_oss_exact_tap_forces_exact_sink_attention_and_q8_experts() {
    let _g = GPU_LOCK.read().unwrap();
    let dir = TmpPath::dir("rmx_exact_tap", "gpt_oss");
    let gguf = dir.join("gpt_oss_q8.gguf");
    build_synth_gpt_oss_q8(&gguf);

    let mut mf = Gguf::open(&gguf, Device::Gpu).unwrap().load_model().unwrap();
    let mut me = Gguf::open(&gguf, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = ExecMode::Fast;
    me.exec_mode = ExecMode::Exact;
    me.matmul_impl = MatmulImpl::Exact;

    let layers = [0usize, 1usize];
    // (a) T = 2 (<= 4): decode split-K FastRelSinkAttention + fused Q8_0 MoE experts
    let short_toks = [3u32, 11];
    let ord_short = mf.hidden_states_at(&short_toks, &layers).unwrap();
    let ord_short_stats = graph_stats(&[&ord_short[1]]);
    assert!(op_count(&ord_short_stats, "FastRelSinkAttention") > 0, "gpt-oss T=2 positive control missing FastRelSinkAttention: {ord_short_stats:?}");
    assert!(op_count(&ord_short_stats, "FastGatherGgufSwiGluOai") > 0, "gpt-oss T=2 positive control missing FastGatherGgufSwiGluOai: {ord_short_stats:?}");
    assert!(op_count(&ord_short_stats, "FastGatherGgufMatmulBias") > 0, "gpt-oss T=2 positive control missing FastGatherGgufMatmulBias: {ord_short_stats:?}");

    let got_short = mf.hidden_states_at_exact(&short_toks, &layers).unwrap();
    let want_short = me.hidden_states_at(&short_toks, &layers).unwrap();
    assert_eq!(op_count(&graph_stats(&[&got_short[1]]), "RelSinkAttention"), 2);
    assert_taps_exact_bit_identical(&got_short, &want_short, "gpt-oss T=2 hidden_states_at_exact");
    me.matmul_impl = MatmulImpl::Fast;
    let got_mm_fast = me.hidden_states_at_exact(&short_toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_mm_fast, &want_short, "gpt-oss Exact+MatmulFast hidden_states_at_exact");
    me.matmul_impl = MatmulImpl::Exact;

    // (b) T = 16 (>= 16): prefill FastRelSinkAttention + FastMatmul
    let long_toks: Vec<u32> = (0..16u32).map(|i| (i * 5 + 3) % 40).collect();
    let ord_long = mf.hidden_states_at(&long_toks, &layers).unwrap();
    let ord_long_stats = graph_stats(&[&ord_long[1]]);
    assert!(op_count(&ord_long_stats, "FastRelSinkAttention") > 0, "gpt-oss T=16 positive control missing FastRelSinkAttention: {ord_long_stats:?}");
    assert!(op_count(&ord_long_stats, "FastMatmul") > 0, "gpt-oss T=16 positive control missing FastMatmul: {ord_long_stats:?}");

    let got_long = mf.hidden_states_at_exact(&long_toks, &layers).unwrap();
    let want_long = me.hidden_states_at(&long_toks, &layers).unwrap();
    assert_eq!(op_count(&graph_stats(&[&got_long[1]]), "RelSinkAttention"), 2);
    assert_taps_exact_bit_identical(&got_long, &want_long, "gpt-oss T=16 hidden_states_at_exact");

    // Cached forward / forward_tapped parity & pre_mlp_states_at refusal preserved
    assert_cached_forward_tapped_parity(&mf, &long_toks[..6], &long_toks[6..7], 1, "gpt-oss");
    match mf.pre_mlp_states_at(&short_toks, &[0]) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, "pre-MLP residual taps (MoE routing probes) are not supported on gpt-oss models"),
        other => panic!("expected gpt-oss pre_mlp refusal, got {:?}", other.err()),
    }
}

// ================================================================================================
// 3. Muse-Glimmer: GPU intra-layer FastNormAddNorm + Q8_0 matmul/FFN + adapted FFN
// ================================================================================================

fn build_synth_muse_q8(path: &Path) {
    let arch = "muse-glimmer";
    let (d, im, h, hkv, hd, swa_w, n_layers, vocab) = (32usize, 64, 4, 2, 8, 3, 2, 48);
    let mut rng = Rng::new(0x6d75_7365);
    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-muse-exact-tap".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![true, false]))),
        (k("logit_scale"), Value::F32(0.196_116_13)),
        (k("final_logit_softcapping"), Value::F32(20.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..vocab).map(|i| format!("t{i}")).collect()))),
    ];
    let mut ts = Vec::new();
    push_q8(&mut ts, &mut rng, "token_embd.weight".into(), vec![d, vocab], 0.7);
    push_f32(&mut ts, &mut rng, "output_norm.weight".into(), vec![d], 0.2, 1.0);
    push_q8(&mut ts, &mut rng, "output.weight".into(), vec![d, vocab], 0.7);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        push_f32(&mut ts, &mut rng, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        push_q8(&mut ts, &mut rng, p("attn_q.weight"), vec![d, h * hd], 0.5);
        push_q8(&mut ts, &mut rng, p("attn_k.weight"), vec![d, hkv * hd], 0.5);
        push_q8(&mut ts, &mut rng, p("attn_v.weight"), vec![d, hkv * hd], 0.5);
        push_q8(&mut ts, &mut rng, p("attn_output.weight"), vec![h * hd, d], 0.5);
        push_f32(&mut ts, &mut rng, p("attn_q_norm.weight"), vec![hd], 0.2, 1.0);
        push_f32(&mut ts, &mut rng, p("attn_k_norm.weight"), vec![hd], 0.2, 1.0);
        push_q8(&mut ts, &mut rng, p("attn_gate.weight"), vec![d, h * hd], 0.6);
        push_f32(&mut ts, &mut rng, p("post_attention_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut ts, &mut rng, p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        push_q8(&mut ts, &mut rng, p("ffn_gate.weight"), vec![d, im], 0.5);
        push_q8(&mut ts, &mut rng, p("ffn_up.weight"), vec![d, im], 0.5);
        push_q8(&mut ts, &mut rng, p("ffn_down.weight"), vec![im, d], 0.5);
        push_f32(&mut ts, &mut rng, p("post_ffw_norm.weight"), vec![d], 0.2, 1.0);
    }
    write_gguf(path, &md, &ts);
}

#[test]
fn muse_glimmer_exact_tap_forces_exact_norm_pair_and_ffn() {
    let _g = GPU_LOCK.read().unwrap();
    let dir = TmpPath::dir("rmx_exact_tap", "muse");
    let gguf = dir.join("muse_q8.gguf");
    build_synth_muse_q8(&gguf);

    let mut mf = Gguf::open(&gguf, Device::Gpu).unwrap().load_model().unwrap();
    let mut me = Gguf::open(&gguf, Device::Gpu).unwrap().load_model().unwrap();
    mf.exec_mode = ExecMode::Fast;
    me.exec_mode = ExecMode::Exact;
    me.matmul_impl = MatmulImpl::Exact;

    let toks = [3u32, 17, 29, 5];
    let layers = [0usize, 1usize];
    let (pre_l, pre_d) = capture_cached_forward(&mf, &toks[..3], &toks[3..4]);

    // Positive control: ordinary hidden_states_at emits intra-layer FastNormAddNorm + FastGguf*
    let ord = mf.hidden_states_at(&toks, &layers).unwrap();
    let ord_stats = graph_stats(&[&ord[1]]);
    assert!(op_count(&ord_stats, "FastNormAddNorm") > 0, "Muse positive control missing FastNormAddNorm: {ord_stats:?}");
    assert!(op_count(&ord_stats, "FastGgufMatmul") > 0, "Muse positive control missing FastGgufMatmul: {ord_stats:?}");
    assert!(op_count(&ord_stats, "FastGgufAct") > 0, "Muse positive control missing FastGgufAct: {ord_stats:?}");

    // Forced Exact (both ExecMode::Fast and ExecMode::Exact + MatmulImpl::Fast) vs ordinary Exact oracle
    let got = mf.hidden_states_at_exact(&toks, &layers).unwrap();
    let want = me.hidden_states_at(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got, &want, "muse base hidden_states_at_exact");
    assert_cached_forward_unchanged(&mf, &toks[..3], &toks[3..4], &pre_l, &pre_d, "muse base");
    me.matmul_impl = MatmulImpl::Fast;
    let got_mm_fast = me.hidden_states_at_exact(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_mm_fast, &want, "muse Exact+MatmulFast hidden_states_at_exact");
    me.matmul_impl = MatmulImpl::Exact;

    // With active LoRA adapter on attention + FFN
    let lcfg = LoraConfig { r: 2, alpha: 4.0, seed: 53, ..LoraConfig::all_linear() };
    mf.adapter = Some(LoraAdapter::new(&mf, lcfg.clone()).unwrap());
    me.adapter = Some(LoraAdapter::new(&me, lcfg).unwrap());
    perturb_adapter(&mut mf, 530, 0.15);
    perturb_adapter(&mut me, 530, 0.15);
    let (pre_lora_l, pre_lora_d) = capture_cached_forward(&mf, &toks[..3], &toks[3..4]);
    let got_lora = mf.hidden_states_at_exact(&toks, &layers).unwrap();
    let want_lora = me.hidden_states_at(&toks, &layers).unwrap();
    assert_taps_exact_bit_identical(&got_lora, &want_lora, "muse lora hidden_states_at_exact");
    assert_cached_forward_unchanged(&mf, &toks[..3], &toks[3..4], &pre_lora_l, &pre_lora_d, "muse lora");

    // Cached forward / forward_tapped parity (0-ULP in Exact; in Fast, tap disables closing
    // cross-layer norm chain so verify T1-close logits + unmutated Fast forward) & pre_mlp refusal
    assert_cached_forward_tapped_parity(&me, &toks[..3], &toks[3..4], 1, "muse exact");
    {
        let mut c_ord = mf.new_cache();
        let mut c_tap = mf.new_cache();
        let l_ord = mf.forward(&toks[..3], &mut c_ord, false).unwrap().to_vec().unwrap();
        let (l_tap_arr, _) = mf.forward_tapped(&toks[..3], &mut c_tap, false, 1).unwrap();
        let l_tap = l_tap_arr.to_vec().unwrap();
        let max_diff = reference::check::max_abs_diff(&l_ord, &l_tap);
        assert!(max_diff.is_finite() && max_diff < 1e-4, "muse Fast forward_tapped vs forward max_diff={max_diff}");
    }
    match mf.pre_mlp_states_at(&toks, &[0]) {
        Err(Error::Unsupported(msg)) => assert_eq!(msg, "pre-MLP residual taps (MoE routing probes) are not supported on Muse models"),
        other => panic!("expected Muse pre_mlp refusal, got {:?}", other.err()),
    }
}

// ================================================================================================
// 4. Gemma 4: parallel MoE/norms + PLE/KV-sharing for hidden_states_at_exact & pre_mlp_states_at
// ================================================================================================

fn write_synth_gemma4_moe_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv_s, hkv_g, hd_s, hd_g, f, i_moe, e, top_k, v, l) = (32usize, 4, 2, 1, 8, 16, 32, 16, 4, 2, 48, 2);
    let cfg = format!(
        r#"{{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":{l},"num_attention_heads":{h},"num_key_value_heads":{hkv_s},"head_dim":{hd_s},"global_head_dim":{hd_g},"num_global_key_value_heads":{hkv_g},"attention_k_eq_v":true,"intermediate_size":{f},"moe_intermediate_size":{i_moe},"num_experts":{e},"top_k_experts":{top_k},"enable_moe_block":true,"vocab_size":{v},"rms_norm_eps":1e-06,"sliding_window":4,"tie_word_embeddings":false,"hidden_activation":"gelu_pytorch_tanh","final_logit_softcapping":30.0,"layer_types":["sliding_attention","full_attention"],"rope_parameters":{{"sliding_attention":{{"rope_type":"default","rope_theta":10000.0}},"full_attention":{{"rope_type":"proportional","rope_theta":1000000.0,"partial_rotary_factor":0.25}}}}}}}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let p = "model.language_model.";
    let mut rng = Rng::new(0x6734_0001);
    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        let vals = rand_vals(&mut rng, shape.iter().product(), scale, center);
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        ts.push((name, if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }));
    };
    let (bf, f32_) = (Dtype::BF16, Dtype::F32);
    add(format!("{p}embed_tokens.weight"), &[v, d], 0.4, 0.0, bf);
    for i in 0..l {
        let lp = format!("{p}layers.{i}");
        let (hd, hkv, has_v) = if i == 0 { (hd_s, hkv_s, true) } else { (hd_g, hkv_g, false) };
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.15, 0.0, bf);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.15, 0.0, bf);
        if has_v {
            add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.15, 0.0, bf);
        }
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.15, 0.0, bf);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.2, 1.0, bf);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.2, 1.0, bf);
        for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            add(format!("{lp}.{nm}.weight"), &[d], 0.2, 1.0, bf);
        }
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.15, 0.0, bf);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.15, 0.0, bf);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.15, 0.0, bf);
        add(format!("{lp}.layer_scalar"), &[1], 0.1, 1.0, f32_);
        add(format!("{lp}.router.proj.weight"), &[e, d], 0.4, 0.0, f32_);
        add(format!("{lp}.router.scale"), &[d], 0.1, 1.0, f32_);
        add(format!("{lp}.router.per_expert_scale"), &[e], 0.1, 1.0, f32_);
        add(format!("{lp}.experts.gate_up_proj"), &[e, 2 * i_moe, d], 0.15, 0.0, bf);
        add(format!("{lp}.experts.down_proj"), &[e, d, i_moe], 0.15, 0.0, bf);
        add(format!("{lp}.pre_feedforward_layernorm_2.weight"), &[d], 0.2, 1.0, bf);
        add(format!("{lp}.post_feedforward_layernorm_1.weight"), &[d], 0.2, 1.0, bf);
        add(format!("{lp}.post_feedforward_layernorm_2.weight"), &[d], 0.2, 1.0, bf);
    }
    add(format!("{p}norm.weight"), &[d], 0.2, 1.0, bf);
    add("lm_head.weight".into(), &[v, d], 0.15, 0.0, bf);
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustymetal::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn write_synth_gemma4_ple_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let (d, h, hkv, hd_s, hd_g, f_base, v, nl, shared, d_ple) = (32usize, 4, 2, 8, 16, 32, 32, 4, 2, 8);
    let cfg = format!(
        r#"{{"architectures":["Gemma4ForConditionalGeneration"],"model_type":"gemma4","text_config":{{"model_type":"gemma4_text","hidden_size":{d},"num_hidden_layers":{nl},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd_s},"global_head_dim":{hd_g},"num_global_key_value_heads":null,"attention_k_eq_v":false,"intermediate_size":{f_base},"enable_moe_block":false,"vocab_size":{v},"hidden_size_per_layer_input":{d_ple},"vocab_size_per_layer_input":{v},"num_kv_shared_layers":{shared},"use_double_wide_mlp":true,"rms_norm_eps":1e-06,"sliding_window":3,"tie_word_embeddings":true,"hidden_activation":"gelu_pytorch_tanh","final_logit_softcapping":30.0,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"]}}}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let p = "model.language_model.";
    let mut rng = Rng::new(0x6734_0002);
    let mut ts: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        let vals = rand_vals(&mut rng, shape.iter().product(), scale, center);
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        ts.push((name, if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }));
    };
    let bf = Dtype::BF16;
    add(format!("{p}embed_tokens.weight"), &[v, d], 0.15, 0.0, bf);
    add(format!("{p}embed_tokens_per_layer.weight"), &[v, nl * d_ple], 0.15, 0.0, bf);
    add(format!("{p}per_layer_model_projection.weight"), &[nl * d_ple, d], 0.12, 0.0, bf);
    add(format!("{p}per_layer_projection_norm.weight"), &[d_ple], 0.1, 1.0, bf);
    for i in 0..nl {
        let lp = format!("{p}layers.{i}");
        let (hd, fi) = (if i % 2 == 0 { hd_s } else { hd_g }, if i < 2 { f_base } else { 2 * f_base });
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.12, 0.0, bf);
        if i < 2 {
            add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.12, 0.0, bf);
            add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.12, 0.0, bf);
            add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0, bf);
        }
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.12, 0.0, bf);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0, bf);
        for nm in ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"] {
            add(format!("{lp}.{nm}.weight"), &[d], 0.1, 1.0, bf);
        }
        add(format!("{lp}.mlp.gate_proj.weight"), &[fi, d], 0.12, 0.0, bf);
        add(format!("{lp}.mlp.up_proj.weight"), &[fi, d], 0.12, 0.0, bf);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, fi], 0.12, 0.0, bf);
        add(format!("{lp}.layer_scalar"), &[1], 0.0, 0.9, Dtype::F32);
        add(format!("{lp}.per_layer_input_gate.weight"), &[d_ple, d], 0.1, 0.0, bf);
        add(format!("{lp}.per_layer_projection.weight"), &[d, d_ple], 0.1, 0.0, bf);
        add(format!("{lp}.post_per_layer_input_norm.weight"), &[d], 0.1, 1.0, bf);
    }
    add(format!("{p}norm.weight"), &[d], 0.1, 1.0, bf);
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustymetal::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn gemma4_exact_tap_forces_exact_moe_norms_and_ple() {
    let _g = GPU_LOCK.read().unwrap();
    let root = TmpPath::dir("rmx_exact_tap", "gemma4");

    // Part A: Parallel Dense + MoE (FastGemma4PostAttnNorms, FastQkvRmsNormRope, FastMoeRouteSoftmax, FastGemma4CombinePostFfnNorms, FastMatmul)
    let moe_dir = root.join("moe");
    write_synth_gemma4_moe_dir(&moe_dir);
    let mut mf = LlamaModel::load(&moe_dir, Device::Gpu).unwrap();
    let mut me = LlamaModel::load(&moe_dir, Device::Gpu).unwrap();
    mf.exec_mode = ExecMode::Fast;
    me.exec_mode = ExecMode::Exact;
    me.matmul_impl = MatmulImpl::Exact;

    let toks = [3u32, 17, 29, 5];
    let moe_layers = [0usize, 1usize];
    let ord_moe = mf.hidden_states_at(&toks, &moe_layers).unwrap();
    let ord_moe_stats = graph_stats(&[&ord_moe[1]]);
    assert!(op_count(&ord_moe_stats, "FastGemma4PostAttnNorms") > 0, "Gemma4 MoE positive control missing FastGemma4PostAttnNorms: {ord_moe_stats:?}");
    assert!(op_count(&ord_moe_stats, "FastQkvRmsNormRope") > 0, "Gemma4 MoE positive control missing FastQkvRmsNormRope: {ord_moe_stats:?}");
    assert!(op_count(&ord_moe_stats, "FastMoeRouteSoftmax") > 0, "Gemma4 MoE positive control missing FastMoeRouteSoftmax: {ord_moe_stats:?}");
    assert!(op_count(&ord_moe_stats, "FastMatmul") > 0, "Gemma4 MoE positive control missing FastMatmul: {ord_moe_stats:?}");

    let got_moe_exact = mf.hidden_states_at_exact(&toks, &moe_layers).unwrap();
    let want_moe_exact = me.hidden_states_at(&toks, &moe_layers).unwrap();
    assert_taps_exact_bit_identical(&got_moe_exact, &want_moe_exact, "gemma4 moe hidden_states_at_exact");

    let got_moe_pre = mf.pre_mlp_states_at(&toks, &moe_layers).unwrap();
    let want_moe_pre = me.pre_mlp_states_at(&toks, &moe_layers).unwrap();
    assert_taps_exact_bit_identical(&got_moe_pre, &want_moe_pre, "gemma4 moe pre_mlp_states_at");

    assert_cached_forward_tapped_parity(&mf, &toks[..3], &toks[3..4], 1, "gemma4 moe");

    // Part B: PLE + KV-sharing (Stage A + B PLE matmuls, FastNormAddNorm, FastQkvRmsNormRope, shared-KV layers)
    let ple_dir = root.join("ple");
    write_synth_gemma4_ple_dir(&ple_dir);
    let mut pf = LlamaModel::load(&ple_dir, Device::Gpu).unwrap();
    let mut pe = LlamaModel::load(&ple_dir, Device::Gpu).unwrap();
    pf.exec_mode = ExecMode::Fast;
    pe.exec_mode = ExecMode::Exact;
    pe.matmul_impl = MatmulImpl::Exact;

    let ple_layers = [0usize, 2usize, 3usize];
    let ord_ple = pf.hidden_states_at(&toks, &ple_layers).unwrap();
    let ord_ple_stats = graph_stats(&[&ord_ple[2]]);
    assert!(op_count(&ord_ple_stats, "FastMatmul") > 0, "Gemma4 PLE positive control missing FastMatmul: {ord_ple_stats:?}");
    assert!(op_count(&ord_ple_stats, "FastNormAddNorm") > 0, "Gemma4 PLE positive control missing FastNormAddNorm: {ord_ple_stats:?}");
    assert!(op_count(&ord_ple_stats, "FastQkvRmsNormRope") > 0, "Gemma4 PLE positive control missing FastQkvRmsNormRope: {ord_ple_stats:?}");

    let got_ple_exact = pf.hidden_states_at_exact(&toks, &ple_layers).unwrap();
    let want_ple_exact = pe.hidden_states_at(&toks, &ple_layers).unwrap();
    assert_taps_exact_bit_identical(&got_ple_exact, &want_ple_exact, "gemma4 ple hidden_states_at_exact");
    pe.matmul_impl = MatmulImpl::Fast;
    let got_ple_mm_fast = pe.hidden_states_at_exact(&toks, &ple_layers).unwrap();
    assert_taps_exact_bit_identical(&got_ple_mm_fast, &want_ple_exact, "gemma4 ple Exact+MatmulFast hidden_states_at_exact");
    pe.matmul_impl = MatmulImpl::Exact;

    let got_ple_pre = pf.pre_mlp_states_at(&toks, &ple_layers).unwrap();
    let want_ple_pre = pe.pre_mlp_states_at(&toks, &ple_layers).unwrap();
    assert_taps_exact_bit_identical(&got_ple_pre, &want_ple_pre, "gemma4 ple pre_mlp_states_at");

    assert_cached_forward_tapped_parity(&pf, &toks[..3], &toks[3..4], 3, "gemma4 ple");
}
