//! End-to-end Tier T2 `0-ULP` GPU == CPU, KDA speculative rewind, and lossless MTP equivalence
//! tests for `Glm5Next` (`glm5next`: 3:1 KDA + DSA + 4-stream mHC + KPool indexer).

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
use tmp_path::TmpPath;

use reference::rng::Rng;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustymetal::{Array, Device, ExecMode, Result};

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rand_f32(r: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + r.uniform(-scale, scale)).collect()
}

fn build_synthetic_glm5_mtp_gguf(
    mtp_layers: usize,
    include_mtp_tensors: bool,
    multi_stream_hnorm: bool,
) -> Result<Vec<u8>> {
    let mut r = Rng::new(if multi_stream_hnorm { 505 } else { 606 });
    let arch_name = "glm5next";
    let (vocab, d, h) = (64usize, 64usize, 4usize);
    let (d_c, d_nope, d_r, d_v, q_rank) = (32usize, 16usize, 16usize, 16usize, 32usize);
    let (hk, hv, dk, dv, conv_k, f_rank, g_rank) = (2usize, 4usize, 32usize, 16usize, 4usize, 16usize, 16usize);
    let (idx_h, idx_d, idx_topk, idx_kpool) = (2usize, 16usize, 8usize, 4usize);
    let (hc_mult, n_layers) = (4usize, 4usize);
    let total_blocks = n_layers + mtp_layers;
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (96usize, 4usize, 2usize, 48usize, 48usize);

    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch_name.into())),
        (format!("{arch_name}.block_count"), Value::U32(total_blocks as u32)),
        (format!("{arch_name}.nextn_predict_layers"), Value::U32(mtp_layers as u32)),
        (format!("{arch_name}.embedding_length"), Value::U32(d as u32)),
        (format!("{arch_name}.attention.head_count"), Value::U32(h as u32)),
        (format!("{arch_name}.attention.head_count_kv"), Value::U32(1)),
        (format!("{arch_name}.attention.key_length"), Value::U32((d_nope + d_r) as u32)),
        (format!("{arch_name}.attention.value_length"), Value::U32(d_v as u32)),
        (format!("{arch_name}.attention.kv_lora_rank"), Value::U32(d_c as u32)),
        (format!("{arch_name}.attention.q_lora_rank"), Value::U32(q_rank as u32)),
        (format!("{arch_name}.rope.dimension_count"), Value::U32(d_r as u32)),
        (format!("{arch_name}.rope.freq_base"), Value::F32(10000.0)),
        (format!("{arch_name}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (format!("{arch_name}.full_attention_interval"), Value::U32(4)),
        (format!("{arch_name}.hc_mult"), Value::U32(hc_mult as u32)),
        (format!("{arch_name}.mhc.sinkhorn_iters"), Value::U32(20)),
        (format!("{arch_name}.attention.index_head_count"), Value::U32(idx_h as u32)),
        (format!("{arch_name}.attention.index_head_dim"), Value::U32(idx_d as u32)),
        (format!("{arch_name}.attention.index_topk"), Value::U32(idx_topk as u32)),
        (format!("{arch_name}.attention.index_kpool"), Value::U32(idx_kpool as u32)),
        (format!("{arch_name}.attention.index_kpool_always_select_tail"), Value::Bool(true)),
        (format!("{arch_name}.attention.index_share_for_mtp_iteration"), Value::Bool(true)),
        (format!("{arch_name}.kda.num_k_heads"), Value::U32(hk as u32)),
        (format!("{arch_name}.kda.num_v_heads"), Value::U32(hv as u32)),
        (format!("{arch_name}.kda.head_k_dim"), Value::U32(dk as u32)),
        (format!("{arch_name}.kda.head_v_dim"), Value::U32(dv as u32)),
        (format!("{arch_name}.kda.conv_kernel"), Value::U32(conv_k as u32)),
        (format!("{arch_name}.feed_forward_length"), Value::U32(ff_dense as u32)),
        (format!("{arch_name}.leading_dense_block_count"), Value::U32(3)),
        (format!("{arch_name}.expert_count"), Value::U32(e as u32)),
        (format!("{arch_name}.expert_used_count"), Value::U32(k_used as u32)),
        (format!("{arch_name}.expert_feed_forward_length"), Value::U32(ff_moe as u32)),
        (format!("{arch_name}.expert_shared_feed_forward_length"), Value::U32(ff_sh as u32)),
        (format!("{arch_name}.expert_weights_norm"), Value::Bool(true)),
        (format!("{arch_name}.expert_gating_func"), Value::U32(2)),
        (format!("{arch_name}.expert_weights_scale"), Value::F32(1.5)),
    ];

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let data = rand_f32(&mut r, n, scale, center);
        let mut dims = shape.to_vec();
        dims.reverse();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        blobs.push(f32_bytes(&data));
    };

    add("token_embd.weight".into(), &[vocab, d], 0.3, 0.0);
    add("output_norm.weight".into(), &[d], 0.1, 1.0);
    add("output.weight".into(), &[vocab, d], 0.2, 0.0);

    let mhc_dim = 2 * hc_mult + hc_mult * hc_mult;
    let c_tot = 2 * hk * dk + hv * dv;
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        for sub in ["attn_mhc", "ffn_mhc"] {
            add(format!("{p}.{sub}_proj.weight"), &[mhc_dim, d], 0.05, 0.0);
            add(format!("{p}.{sub}_pre.bias"), &[hc_mult], 0.1, 0.0);
            add(format!("{p}.{sub}_post.bias"), &[hc_mult], 0.1, 0.0);
            add(format!("{p}.{sub}_res.bias"), &[hc_mult, hc_mult], 0.2, 0.0);
        }
        if i < 3 {
            add(format!("{p}.kda_qkv.weight"), &[c_tot, d], 0.15, 0.0);
            add(format!("{p}.kda_conv1d.weight"), &[c_tot, conv_k], 0.15, 0.0);
            add(format!("{p}.kda_f_a.weight"), &[f_rank, d], 0.15, 0.0);
            add(format!("{p}.kda_f_b.weight"), &[hv * dk, f_rank], 0.15, 0.0);
            add(format!("{p}.kda_a_log"), &[hv], 0.2, -0.5);
            add(format!("{p}.kda_dt_bias"), &[hv * dk], 0.1, 0.0);
            add(format!("{p}.kda_beta.weight"), &[hv, d], 0.15, 0.0);
            add(format!("{p}.kda_g_a.weight"), &[g_rank, d], 0.15, 0.0);
            add(format!("{p}.kda_g_b.weight"), &[hv * dv, g_rank], 0.15, 0.0);
            add(format!("{p}.kda_norm.weight"), &[dv], 0.1, 1.0);
            add(format!("{p}.kda_out.weight"), &[d, hv * dv], 0.15, 0.0);
            add(format!("{p}.ffn_gate.weight"), &[ff_dense, d], 0.15, 0.0);
            add(format!("{p}.ffn_up.weight"), &[ff_dense, d], 0.15, 0.0);
            add(format!("{p}.ffn_down.weight"), &[d, ff_dense], 0.15, 0.0);
        } else {
            add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.15, 0.0);
            add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
            add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.15, 0.0);
            add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.15, 0.0);
            add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
            add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.15, 0.0);
            add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.15, 0.0);
            add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.15, 0.0);
            add(format!("{p}.indexer_q.weight"), &[idx_h * idx_d, d], 0.15, 0.0);
            add(format!("{p}.indexer_k.weight"), &[idx_d, d], 0.15, 0.0);
            add(format!("{p}.indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
            add(format!("{p}.indexer_weights.weight"), &[idx_h, d], 0.15, 0.0);
            add(format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.2, 0.0);
            add(format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            add(format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.15, 0.0);
            add(format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.15, 0.0);
        }
    }

    if include_mtp_tensors {
        for m in 0..mtp_layers {
            let p = format!("blk.{}", n_layers + m);
            add(format!("{p}.nextn.enorm.weight"), &[d], 0.1, 1.0);
            if multi_stream_hnorm {
                add(format!("{p}.nextn.hnorm.weight"), &[hc_mult, d], 0.1, 1.0);
            } else {
                add(format!("{p}.nextn.hnorm.weight"), &[d], 0.1, 1.0);
            }
            add(format!("{p}.nextn.eh_proj.weight"), &[d, 2 * d], 0.15, 0.0);
            add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
            add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
            add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.15, 0.0);
            add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
            add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.15, 0.0);
            add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.15, 0.0);
            add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
            add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.15, 0.0);
            add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.15, 0.0);
            add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.15, 0.0);
            add(format!("{p}.indexer_q.weight"), &[idx_h * idx_d, d], 0.15, 0.0);
            add(format!("{p}.indexer_k.weight"), &[idx_d, d], 0.15, 0.0);
            add(format!("{p}.indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
            add(format!("{p}.indexer_weights.weight"), &[idx_h, d], 0.15, 0.0);
            add(format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.2, 0.0);
            add(format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            add(format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            add(format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.15, 0.0);
            add(format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            add(format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.15, 0.0);
        }
    }

    let mut out = Vec::new();
    let mut w = GgufWriter::new(&mut out, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(out)
}

fn write_temp_gguf(tag: &str, bytes: &[u8]) -> Result<TmpPath> {
    let p = TmpPath::new("rustymetal_test", &format!("{tag}.gguf"));
    std::fs::write(&p, bytes).map_err(|e| rustymetal::Error::Io(format!("write temp gguf: {e}")))?;
    Ok(p)
}

#[test]
fn glm5_kda_speculative_rewind_is_0ulp_exact() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5_mtp_gguf(1, true, false)?;
    let path = write_temp_gguf("glm5_kda_rewind", &bytes)?;
    let model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);

    let prompt = [2u32, 7, 13, 21, 34];
    let verify_batch = [9u32, 18, 27, 36];
    let probe_tok = [45u32];

    for accepted in 0..=2usize {
        let mut c_spec = model.new_cache_with(KvCacheConfig::default())?;
        let _ = model.forward(&prompt, &mut c_spec, true)?.to_bits()?;
        let base_len = c_spec.len();
        let _ = c_spec.forward_speculative(&model, &verify_batch)?.to_bits()?;
        c_spec.truncate_speculative(base_len + 1 + accepted)?;
        let l_spec = model.forward(&probe_tok, &mut c_spec, true)?.to_bits()?;

        let mut c_ref = model.new_cache_with(KvCacheConfig::default())?;
        let _ = model.forward(&prompt, &mut c_ref, true)?.to_bits()?;
        for &tok in &verify_batch[..=accepted] {
            let _ = model.forward(&[tok], &mut c_ref, true)?.to_bits()?;
        }
        let l_ref = model.forward(&probe_tok, &mut c_ref, true)?.to_bits()?;

        assert_eq!(
            l_spec, l_ref,
            "Glm5Next KDA truncate_speculative(accepted={accepted}) diverged from step-by-step"
        );
    }
    Ok(())
}

#[test]
fn glm5_mtp_lossless_and_gpu_cpu_bit_exact() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for multi_stream in [false, true] {
        let bytes = build_synthetic_glm5_mtp_gguf(1, true, multi_stream)?;
        let path = write_temp_gguf(&format!("glm5_mtp_ms_{multi_stream}"), &bytes)?;
        let cpu_model = Gguf::open(&path, Device::Cpu)?.load_model()?;
        let gpu_model = Gguf::open(&path, Device::Gpu)?.load_model()?;
        let _ = std::fs::remove_file(&path);

        let prompt = [4u32, 11, 19, 28, 37];
        let max_new = 10usize;
        let params = SamplerChainParams { temperature: 0.0, ..Default::default() };

        let mut base_cache = cpu_model.new_cache_with(KvCacheConfig::default())?;
        let mut base_state = SamplerState::new(&params, DryBreakers::default(), &prompt);
        let baseline = cpu_model.generate_with_sampler_in(
            &mut base_cache,
            &prompt,
            max_new,
            &[],
            &params,
            &mut base_state,
            Key::new(42),
            &mut |_| {},
        )?;

        for draft_k in [1usize, 2, 3] {
            for (dev_label, model) in [("CPU", &cpu_model), ("GPU", &gpu_model)] {
                let mtp = model.mtp_head().expect("Glm5Next MTP head should load");
                let mut cache = model.new_cache_with(KvCacheConfig::default())?;
                let mut mtp_state = mtp.new_state(KvCacheConfig::default())?;
                let mut sstate = SamplerState::new(&params, DryBreakers::default(), &prompt);
                let (toks, _acc, prop) = mtp.generate_with_sampler_in(
                    model,
                    &mut cache,
                    &mut mtp_state,
                    &prompt,
                    max_new,
                    &[],
                    &params,
                    &mut sstate,
                    Key::new(42),
                    draft_k,
                    &mut |_| {},
                )?;
                assert!(prop > 0, "{dev_label} ms={multi_stream} K={draft_k}: expected proposals");
                assert_eq!(
                    toks, baseline,
                    "{dev_label} ms={multi_stream} K={draft_k} diverged from --no-mtp baseline"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn glm5_stripped_mtp_tensors_degrade_gracefully() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5_mtp_gguf(1, false, false)?;
    let path = write_temp_gguf("glm5_mtp_stripped", &bytes)?;
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    assert!(model.mtp_head().is_none());
    Ok(())
}

/// Two sequential MTP blocks with `index_share_for_mtp_iteration`: every block keeps exactly
/// `len - m` rows and its own indexer keys, so drafting never mixes top-k indices across blocks
/// (which failed `dsa_sparse_mla` on shapes) and stays lossless under greedy and coupled sampling.
#[test]
fn glm5_multi_block_mtp_lossless_with_index_share() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5_mtp_gguf(2, true, false)?;
    let path = write_temp_gguf("glm5_mtp_2blk", &bytes)?;
    let cpu_model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let gpu_model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    let prompt = [4u32, 11, 19, 28, 37, 5, 5, 40];
    let max_new = 16usize;
    for (temp, top_k, top_p) in [(0.0f32, 0usize, 1.0f32), (0.8, 24, 0.95)] {
        let params = SamplerChainParams { temperature: temp, top_k, top_p, ..Default::default() };
        let mut base_cache = cpu_model.new_cache_with(KvCacheConfig::default())?;
        let mut base_state = SamplerState::new(&params, DryBreakers::default(), &prompt);
        let baseline = cpu_model.generate_with_sampler_in(
            &mut base_cache, &prompt, max_new, &[], &params, &mut base_state, Key::new(42), &mut |_| {},
        )?;
        for draft_k in [1usize, 2, 3] {
            for (dev_label, model) in [("CPU", &cpu_model), ("GPU", &gpu_model)] {
                let mtp = model.mtp_head().expect("Glm5Next MTP head should load");
                let mut cache = model.new_cache_with(KvCacheConfig::default())?;
                let mut mtp_state = mtp.new_state(KvCacheConfig::default())?;
                let mut sstate = SamplerState::new(&params, DryBreakers::default(), &prompt);
                let (toks, _acc, prop) = mtp.generate_with_sampler_in(
                    model, &mut cache, &mut mtp_state, &prompt, max_new, &[], &params, &mut sstate, Key::new(42), draft_k,
                    &mut |_| {},
                )?;
                assert!(prop > 0, "{dev_label} temp={temp} K={draft_k}: expected proposals");
                assert_eq!(toks, baseline, "{dev_label} temp={temp} K={draft_k} diverged from the plain baseline");
                let lens = mtp_state.block_lens();
                assert_eq!(lens[1] + 1, lens[0], "{dev_label}: block 1 must hold len - 1 rows, got {lens:?}");
            }
        }
    }
    Ok(())
}

/// With a single-stream `hnorm`, MTP reads the stream mean after the final `output_norm`:
/// projecting the captured hidden through the LM head reproduces the model's logits.
#[test]
fn glm5_mtp_reads_the_post_norm_hidden_state() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5_mtp_gguf(1, true, false)?;
    let path = write_temp_gguf("glm5_mtp_post_norm", &bytes)?;
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    let prompt = [4u32, 11, 19, 28, 37];
    let mut cache = model.new_cache_with(KvCacheConfig::default())?;
    cache.set_mtp_capture(true);
    let logits = model.forward(&prompt, &mut cache, false)?;
    let h = cache.take_mtp_hidden().expect("captured hidden");
    let d = *h.shape().last().expect("hidden rank");
    let head = model.lm_head.as_ref().expect("synthetic model has an output head");
    let re = head.forward_with(&h.try_reshape(&[prompt.len(), d])?, model.effective_matmul())?;
    let (a, b) = (logits.try_astype(rustymetal::Dtype::F32)?.to_vec()?, re.try_astype(rustymetal::Dtype::F32)?.to_vec()?);
    let max_diff = reference::check::max_abs_diff(&a, &b);
    assert!(max_diff < 1e-4, "LM head of the captured hidden differs from the logits by {max_diff}");
    Ok(())
}

const FAST_PRIMS: [&str; 5] = [
    "FastMlaAttention",
    "FastMhcPreMix",
    "FastMhcSinkhornPost",
    "FastKda",
    "FastFlashAttention",
];

fn assert_exact(roots: &[&Array]) {
    let stats = rustymetal::graph_stats(roots);
    for name in FAST_PRIMS {
        assert!(!stats.iter().any(|(n, _)| n.contains(name)), "exact batch dispatched {name}: {stats:?}");
    }
}

fn same(tag: &str, a: &Array, b: &Array) -> Result<()> {
    assert_eq!(a.shape(), b.shape(), "{tag} shape");
    assert_eq!(a.to_bits()?, b.to_bits()?, "{tag}");
    Ok(())
}

fn prefix(a: &Array, axis: isize, n: usize) -> Result<Vec<u32>> {
    let ax = usize::try_from(axis).unwrap_or(0);
    let len = a.shape()[ax];
    assert!(len >= n, "store axis {axis} has {len} rows, need {n}");
    if len == n { a.to_bits() } else { a.try_slice(axis, 0, n)?.try_contiguous()?.to_bits() }
}

fn caches_full(tag: &str, a: &rustymetal::kvcache::KvCache, b: &rustymetal::kvcache::KvCache) -> Result<()> {
    assert_eq!(a.len(), b.len(), "{tag} len");
    for i in 0..8 {
        match (a.mla_store(i), b.mla_store(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => same(&format!("{tag} mla {i}"), x, y)?,
            _ => panic!("{tag} mla layer {i} presence"),
        }
        match (a.linear_state(i), b.linear_state(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                same(&format!("{tag} conv {i}"), &x.conv, &y.conv)?;
                same(&format!("{tag} s {i}"), &x.s, &y.s)?;
            }
            _ => panic!("{tag} linear layer {i} presence"),
        }
        let (ak, ap) = a.index_stores(i);
        let (bk, bp) = b.index_stores(i);
        match (ak, bk) {
            (None, None) => {}
            (Some(x), Some(y)) => same(&format!("{tag} idxk {i}"), x, y)?,
            _ => panic!("{tag} idx key layer {i} presence"),
        }
        match (ap, bp) {
            (None, None) => {}
            (Some(x), Some(y)) => same(&format!("{tag} idxpool {i}"), x, y)?,
            _ => panic!("{tag} idx pool layer {i} presence"),
        }
    }
    Ok(())
}

fn caches_kept(tag: &str, a: &rustymetal::kvcache::KvCache, b: &rustymetal::kvcache::KvCache) -> Result<()> {
    assert_eq!(a.len(), b.len(), "{tag} len");
    let n = a.len();
    for i in 0..8 {
        match (a.mla_store(i), b.mla_store(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => assert_eq!(prefix(x, 2, n)?, prefix(y, 2, n)?, "{tag} mla {i}"),
            _ => panic!("{tag} mla layer {i} presence"),
        }
        match (a.linear_state(i), b.linear_state(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                same(&format!("{tag} conv {i}"), &x.conv, &y.conv)?;
                same(&format!("{tag} s {i}"), &x.s, &y.s)?;
            }
            _ => panic!("{tag} linear layer {i} presence"),
        }
        let (ak, bk) = (a.index_stores(i).0, b.index_stores(i).0);
        match (ak, bk) {
            (None, None) => {}
            (Some(x), Some(y)) => assert_eq!(prefix(x, 1, n)?, prefix(y, 1, n)?, "{tag} idxk {i}"),
            _ => panic!("{tag} idx key layer {i} presence"),
        }
    }
    Ok(())
}

fn prefill(model: &rustymetal::nn::LlamaModel, prompts: &[&[u32]]) -> Result<Vec<rustymetal::kvcache::KvCache>> {
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        let mut cache = model.new_cache_with(KvCacheConfig::default())?;
        let rows = model.forward(p, &mut cache, true)?;
        let _ = rows.to_bits()?;
        cache.set_mtp_capture(true);
        out.push(cache);
    }
    Ok(out)
}

/// B = 3, distinct offsets, ragged lengths, both `capture_spec_steps` settings, mixed
/// `all_rows_per_slot`. Exact mode must not build a Fast MLA / mHC / KDA / flash prim.
/// Rejection restores KDA state and the committed MLA / indexer prefix.
/// Batch and single-slot stay on the same device.
fn glm5_parity(model: &mut rustymetal::nn::LlamaModel) -> Result<()> {
    let dev = model.device;
    model.exec_mode = ExecMode::Exact;
    assert!(model.supports_batch_decode());

    let prompts: [&[u32]; 3] = [&[3, 11, 25, 7, 42], &[8, 9], &[4, 6, 8, 10, 12, 14, 16, 18]];
    let verify: [&[u32]; 3] = [&[9, 18, 27], &[3], &[11, 22, 33, 44]];
    let probe = [7u32];

    let mixed = [false, true, false];
    let mut batch = prefill(model, &prompts)?;
    let mut single = prefill(model, &prompts)?;
    let logits = {
        let mut refs: Vec<&mut rustymetal::kvcache::KvCache> = batch.iter_mut().collect();
        model.forward_batch_tokens_selected(&verify, &mut refs, false, &mixed)?
    };
    let mut singles = Vec::new();
    for (s, toks) in verify.iter().enumerate() {
        singles.push(model.forward(toks, &mut single[s], !mixed[s])?);
    }
    let mut hrefs = Vec::new();
    let mut hbatch = Vec::new();
    for (cache, src) in batch.iter_mut().zip(&mut single) {
        hbatch.push(cache.take_mtp_hidden());
        hrefs.push(src.take_mtp_hidden());
    }
    let mut roots: Vec<&Array> = vec![&logits];
    for h in hbatch.iter().flatten() {
        roots.push(h);
    }
    assert_exact(&roots);
    let mut row = 0usize;
    for (s, toks) in verify.iter().enumerate() {
        let n = if mixed[s] || toks.len() == 1 { toks.len() } else { 1 };
        same(&format!("{dev:?} mixed logits {s}"), &logits.try_slice(0, row, row + n)?, &singles[s])?;
        row += n;
        match (&hbatch[s], &hrefs[s]) {
            (Some(a), Some(b)) => same(&format!("{dev:?} mixed hidden {s}"), a, b)?,
            (None, None) => panic!("{dev:?} mixed hidden {s} missing"),
            _ => panic!("{dev:?} mixed hidden {s} presence"),
        }
        caches_full(&format!("{dev:?} mixed cache {s}"), &batch[s], &single[s])?;
    }

    let all = [true, true, true];
    let mut batch = prefill(model, &prompts)?;
    let bases: Vec<usize> = batch.iter().map(|c| c.len()).collect();
    let mut single = prefill(model, &prompts)?;
    let logits = {
        let mut refs: Vec<&mut rustymetal::kvcache::KvCache> = batch.iter_mut().collect();
        model.forward_batch_tokens_selected(&verify, &mut refs, true, &all)?
    };
    let mut singles = Vec::new();
    for (s, toks) in verify.iter().enumerate() {
        singles.push(single[s].forward_speculative(model, toks)?);
    }
    let mut hrefs = Vec::new();
    let mut hbatch = Vec::new();
    for (cache, src) in batch.iter_mut().zip(&mut single) {
        hbatch.push(cache.take_mtp_hidden());
        hrefs.push(src.take_mtp_hidden());
    }
    let mut roots: Vec<&Array> = vec![&logits];
    for h in hbatch.iter().flatten() {
        roots.push(h);
    }
    assert_exact(&roots);
    let mut row = 0usize;
    for (s, toks) in verify.iter().enumerate() {
        same(&format!("{dev:?} spec logits {s}"), &logits.try_slice(0, row, row + toks.len())?, &singles[s])?;
        row += toks.len();
        match (&hbatch[s], &hrefs[s]) {
            (Some(a), Some(b)) => same(&format!("{dev:?} spec hidden {s}"), a, b)?,
            _ => panic!("{dev:?} spec hidden {s} presence"),
        }
        caches_full(&format!("{dev:?} spec cache {s}"), &batch[s], &single[s])?;
    }

    let keeps = [bases[0] + 1, bases[1] + 1, bases[2] + 2];
    batch[0].truncate_speculative_no_eval(keeps[0])?;
    batch[2].truncate_speculative_no_eval(keeps[2])?;
    let kept: [&[u32]; 3] = [&verify[0][..1], verify[1], &verify[2][..2]];
    let mut stepped = prefill(model, &prompts)?;
    for (s, toks) in kept.iter().enumerate() {
        for &tok in *toks {
            let row = model.forward(&[tok], &mut stepped[s], true)?;
            let _ = row.to_bits()?;
        }
        caches_kept(&format!("{dev:?} rewind {s}"), &batch[s], &stepped[s])?;
        let pb = model.forward(&probe, &mut batch[s], true)?;
        let ps = model.forward(&probe, &mut stepped[s], true)?;
        same(&format!("{dev:?} probe {s}"), &pb, &ps)?;
    }
    Ok(())
}

/// Same synthetic file on CPU and GPU. Each device compares its own batch to its own single-slot forwards.
#[test]
fn glm5_ragged_batch_matches_single_slot_exact() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5_mtp_gguf(1, true, false)?;
    let path = write_temp_gguf("glm5_mtp_batch", &bytes)?;
    let mut cpu = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let mut gpu = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    glm5_parity(&mut cpu)?;
    glm5_parity(&mut gpu)?;
    Ok(())
}

/// Multi-stream `hnorm` captures the raw `[1, m, hc, D]` streams, one slice per slot.
fn glm5_multistream(model: &mut rustymetal::nn::LlamaModel) -> Result<()> {
    let dev = model.device;
    model.exec_mode = ExecMode::Exact;
    let prompts: [&[u32]; 2] = [&[3, 11, 25], &[8, 9, 4, 6]];
    let verify: [&[u32]; 2] = [&[9, 18], &[11, 22, 33]];
    let mut batch = prefill(model, &prompts)?;
    let flags = [true, true];
    let logits = {
        let mut refs: Vec<&mut rustymetal::kvcache::KvCache> = batch.iter_mut().collect();
        model.forward_batch_tokens_selected(&verify, &mut refs, true, &flags)?
    };
    let mut hidden = Vec::new();
    for cache in &mut batch {
        hidden.push(cache.take_mtp_hidden());
    }
    let mut roots: Vec<&Array> = vec![&logits];
    for h in hidden.iter().flatten() {
        roots.push(h);
    }
    assert_exact(&roots);
    for (s, toks) in verify.iter().enumerate() {
        let h = hidden[s].as_ref().unwrap_or_else(|| panic!("{dev:?} multistream hidden {s} missing"));
        assert_eq!(h.shape(), &[1, toks.len(), 4, 64], "{dev:?} multistream hidden {s}");
    }
    Ok(())
}

/// Same synthetic file on CPU and GPU.
#[test]
fn glm5_ragged_batch_multistream_hidden_shape() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = build_synthetic_glm5_mtp_gguf(1, true, true)?;
    let path = write_temp_gguf("glm5_mtp_batch_ms", &bytes)?;
    let mut cpu = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let mut gpu = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    glm5_multistream(&mut cpu)?;
    glm5_multistream(&mut gpu)?;
    Ok(())
}
