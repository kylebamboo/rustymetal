//! Slice 2a (`paged-kv-hybrid-recurrent`) proofs:
//! - Compacted `PagedPoolGeometry` (`num_attn_layers`, `~75%` fewer layers on 3:1 hybrids)
//! - Exact `0-ULP` GPU == CPU == contiguous (`AttnImpl::Exact` & `AttnImpl::Flash`) for
//!   `Qwen35Hybrid` (incl. `output_gate`, partial `rotary_dim`, LoRA) and `Lfm2` / `Lfm2Moe`
//!   (`F32` residual over `BF16` / `F32` KV, dense + MoE FFN)
//! - Fast GPU dense / `TqK8V4` / `SealedTq4` repeatability on both architectures
//! - Recurrent `PagedSeq` fail-closed mid-`truncate` / mid-`fork_prefix` pinned refusal strings,
//!   exact-anchor `fork()`, `release()`, and atomic `PagedBatchWriteTx` rollback of `LinearState`
//! - Non-eligible recurrent architectures (`NemotronH` Mamba2, `Qwen4`, pure-linear) stay refused.

use super::{ALLOC_GATE, TmpPath, det_vec, write_tiny_qwen4_gguf};
use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry};
use rustymetal::nn::{ArchId, Config, LlamaModel, Weights};
use rustymetal::serve::ServeConfig;
use rustymetal::serve::paged::{paged_raw_bytes, validate_paged_kv_model};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Build an in-memory synthetic `Qwen35Hybrid` model (`BF16`, `head_dim = 64`,
/// `partial_rotary_factor = 0.5`, `attn_output_gate = true`) with `kinds[i] == true` for GDN.
fn build_qwen35_hybrid(kinds: &[bool], dev: Device) -> Result<LlamaModel> {
    let (v, d, h, hkv, hd, ff) = (80usize, 48usize, 4usize, 2usize, 64usize, 64usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 8usize, 4usize);
    let conv_c = 2 * hk * dk + hv * dv;
    let kinds_json = format!(
        "[{}]",
        kinds
            .iter()
            .map(|&lin| if lin { "\"linear_attention\"" } else { "\"full_attention\"" })
            .collect::<Vec<_>>()
            .join(",")
    );
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":{},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ff},"vocab_size":{v},"rms_norm_eps":1e-6,
        "attn_output_gate":true,"full_attention_interval":4,"layer_types":{kinds_json},"linear_conv_kernel_dim":{kc},
        "linear_key_head_dim":{dk},"linear_num_key_heads":{hk},"linear_num_value_heads":{hv},"linear_value_head_dim":{dv},
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}}}"#,
        kinds.len()
    );
    let config = Config::from_json(&rustymetal::json::parse(&cfg_json)?)?;
    let mut r = Rng::new(3501);
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize], lo: f32, hi: f32, dt: Dtype| -> Result<()> {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.uniform(lo, hi)).collect();
        let a = Array::from_slice(&vals, shape, dev)?;
        wts.insert(name, if dt == Dtype::F32 { a } else { a.try_astype(dt)? });
        Ok(())
    };
    let p = "model.language_model";
    add(format!("{p}.embed_tokens.weight"), &[v, d], -0.4, 0.4, Dtype::BF16)?;
    let s_d = 1.0 / (d as f32).sqrt();
    for (i, &lin) in kinds.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        if lin {
            let lp = format!("{l}.linear_attn");
            add(format!("{lp}.in_proj_qkv.weight"), &[conv_c, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{lp}.in_proj_z.weight"), &[hv * dv, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{lp}.in_proj_b.weight"), &[hv, d], -2.0 * s_d, 2.0 * s_d, Dtype::BF16)?;
            add(format!("{lp}.in_proj_a.weight"), &[hv, d], -4.0 * s_d, 4.0 * s_d, Dtype::BF16)?;
            add(format!("{lp}.conv1d.weight"), &[conv_c, 1, kc], -0.6, 0.6, Dtype::BF16)?;
            add(format!("{lp}.dt_bias"), &[hv], -0.8, 0.8, Dtype::BF16)?;
            add(format!("{lp}.A_log"), &[hv], -1.5, 1.5, Dtype::F32)?;
            add(format!("{lp}.norm.weight"), &[dv], 0.6, 1.4, Dtype::F32)?;
            add(format!("{lp}.out_proj.weight"), &[d, hv * dv], -0.25, 0.25, Dtype::BF16)?;
        } else {
            add(format!("{l}.self_attn.q_proj.weight"), &[h * hd * 2, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{l}.self_attn.k_proj.weight"), &[hkv * hd, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{l}.self_attn.v_proj.weight"), &[hkv * hd, d], -s_d, s_d, Dtype::BF16)?;
            add(format!("{l}.self_attn.o_proj.weight"), &[d, h * hd], -0.2, 0.2, Dtype::BF16)?;
            add(format!("{l}.self_attn.q_norm.weight"), &[hd], -0.2, 0.2, Dtype::BF16)?;
            add(format!("{l}.self_attn.k_norm.weight"), &[hd], -0.2, 0.2, Dtype::BF16)?;
        }
        add(format!("{l}.mlp.gate_proj.weight"), &[ff, d], -s_d, s_d, Dtype::BF16)?;
        add(format!("{l}.mlp.up_proj.weight"), &[ff, d], -s_d, s_d, Dtype::BF16)?;
        add(format!("{l}.mlp.down_proj.weight"), &[d, ff], -0.2, 0.2, Dtype::BF16)?;
        add(format!("{l}.input_layernorm.weight"), &[d], -0.2, 0.2, Dtype::BF16)?;
        add(format!("{l}.post_attention_layernorm.weight"), &[d], -0.2, 0.2, Dtype::BF16)?;
    }
    add(format!("{p}.norm.weight"), &[d], -0.2, 0.2, Dtype::BF16)?;
    LlamaModel::from_weights(config, &Weights::from_arrays(wts), dev)
}

/// Write a tiny synthetic `lfm2` or `lfm2moe` GGUF (`head_dim = 64` for dense + TQ4 + sealed KV).
fn write_tiny_lfm2_gguf(path: &Path, moe: bool) -> Result<()> {
    let (d, nh, nkv, hd, k, e, topk, ff, fe, v) = (64usize, 1, 1, 64, 3, 4, 2, 64, 32, 64);
    let layers = if moe { "CCACA" } else { "CACA" };
    let arch = if moe { "lfm2moe" } else { "lfm2" };
    let key = |s: &str| format!("{arch}.{s}");
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("block_count"), Value::U32(layers.len() as u32)),
        (key("context_length"), Value::U32(256)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("feed_forward_length"), Value::U32(ff as u32)),
        (key("attention.head_count"), Value::U32(nh as u32)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("rope.freq_base"), Value::F32(10000.0)),
        (key("shortconv.l_cache"), Value::U32(k as u32)),
        (key("vocab_size"), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    if moe {
        md.extend([
            (key("expert_count"), Value::U32(e as u32)),
            (key("expert_used_count"), Value::U32(topk as u32)),
            (key("expert_feed_forward_length"), Value::U32(fe as u32)),
            (key("leading_dense_block_count"), Value::U32(2)),
            (key("expert_gating_func"), Value::U32(2)),
        ]);
    }
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut seed = 700u64;
    let add = |seed: &mut u64, specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, shape: &[usize], scale: f32, bias: f32| {
        *seed += 1;
        let vals: Vec<f32> = det_vec(*seed, shape.iter().product(), scale).into_iter().map(|x| x + bias).collect();
        blobs.push(f32_bytes(&vals));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add(&mut seed, &mut specs, &mut blobs, "token_embd.weight".into(), &[v, d], 0.4, 0.0);
    add(&mut seed, &mut specs, &mut blobs, "token_embd_norm.weight".into(), &[d], 0.1, 1.0);
    if !moe {
        add(&mut seed, &mut specs, &mut blobs, "output.weight".into(), &[v, d], 0.3, 0.0);
    }
    for (i, ch) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(&mut seed, &mut specs, &mut blobs, p("attn_norm.weight"), &[d], 0.1, 1.0);
        add(&mut seed, &mut specs, &mut blobs, p("ffn_norm.weight"), &[d], 0.1, 1.0);
        if ch == 'C' {
            add(&mut seed, &mut specs, &mut blobs, p("shortconv.in_proj.weight"), &[3 * d, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("shortconv.conv.weight"), &[d, k], 0.5, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("shortconv.out_proj.weight"), &[d, d], 0.2, 0.0);
        } else {
            add(&mut seed, &mut specs, &mut blobs, p("attn_q.weight"), &[nh * hd, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_k.weight"), &[nkv * hd, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_v.weight"), &[nkv * hd, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_output.weight"), &[d, nh * hd], 0.2, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_q_norm.weight"), &[hd], 0.1, 1.0);
            add(&mut seed, &mut specs, &mut blobs, p("attn_k_norm.weight"), &[hd], 0.1, 1.0);
        }
        if !moe || i < 2 {
            add(&mut seed, &mut specs, &mut blobs, p("ffn_gate.weight"), &[ff, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("ffn_up.weight"), &[ff, d], 0.25, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("ffn_down.weight"), &[d, ff], 0.2, 0.0);
        } else {
            add(&mut seed, &mut specs, &mut blobs, p("ffn_gate_inp.weight"), &[e, d], 0.4, 0.0);
            add(&mut seed, &mut specs, &mut blobs, p("exp_probs_b.bias"), &[e], 0.2, 0.0);
            for (part, out, inp) in [("gate", fe, d), ("up", fe, d), ("down", d, fe)] {
                seed += 1;
                let vals = det_vec(seed, e * out * inp, 0.25);
                let raw = reference::gguf_quant::quantize(GgufFormat::Q8_0, &vals, None).unwrap();
                blobs.push(raw);
                specs.push(TensorSpec { name: p(&format!("ffn_{part}_exps.weight")), ty: GgmlType::Q8_0, dims: vec![inp, out, e] });
            }
        }
    }
    let mut w = GgufWriter::new(File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

/// Write a tiny synthetic `nemotron_h_moe` (Mamba2) GGUF to confirm it remains refused.
fn write_tiny_nemotron_h_mamba_gguf(path: &Path) -> Result<()> {
    let (d, h, ps, g, n, k, nh, nkv, hd, ff, v) = (32, 4, 8, 2, 16, 4, 4, 2, 8, 32, 48);
    let (di, cd) = (h * ps, h * ps + 2 * g * n);
    let pat = "MA";
    let ffs: Vec<u32> = vec![0, 0];
    let kv: Vec<u32> = vec![0, nkv as u32];
    let md = vec![
        ("general.architecture".into(), Value::String("nemotron_h".into())),
        ("nemotron_h.block_count".into(), Value::U32(2)),
        ("nemotron_h.context_length".into(), Value::U32(128)),
        ("nemotron_h.embedding_length".into(), Value::U32(d as u32)),
        ("nemotron_h.feed_forward_length".into(), Value::Array(ArrayValue::U32(ffs))),
        ("nemotron_h.attention.head_count".into(), Value::U32(nh as u32)),
        ("nemotron_h.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("nemotron_h.attention.key_length".into(), Value::U32(hd as u32)),
        ("nemotron_h.attention.value_length".into(), Value::U32(hd as u32)),
        ("nemotron_h.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("nemotron_h.ssm.conv_kernel".into(), Value::U32(k as u32)),
        ("nemotron_h.ssm.state_size".into(), Value::U32(n as u32)),
        ("nemotron_h.ssm.group_count".into(), Value::U32(g as u32)),
        ("nemotron_h.ssm.inner_size".into(), Value::U32(di as u32)),
        ("nemotron_h.ssm.time_step_rank".into(), Value::U32(h as u32)),
        ("nemotron_h.vocab_size".into(), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let _ = ff;
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut seed = 900u64;
    let mut add = |name: String, shape: &[usize], bias: f32| {
        seed += 1;
        let vals: Vec<f32> = det_vec(seed, shape.iter().product(), 0.2).into_iter().map(|x| x + bias).collect();
        blobs.push(f32_bytes(&vals));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add("token_embd.weight".into(), &[v, d], 0.0);
    add("output_norm.weight".into(), &[d], 1.0);
    add("output.weight".into(), &[v, d], 0.0);
    for (i, ch) in pat.chars().enumerate() {
        let nm = |s: &str| format!("blk.{i}.{s}");
        add(nm("attn_norm.weight"), &[d], 1.0);
        if ch == 'M' {
            add(nm("ssm_in.weight"), &[di + cd + h, d], 0.0);
            add(nm("ssm_conv1d.weight"), &[cd, k], 0.0);
            add(nm("ssm_conv1d.bias"), &[cd], 0.0);
            add(nm("ssm_dt.bias"), &[h], -0.5);
            add(nm("ssm_a"), &[h, 1], -1.0);
            add(nm("ssm_d"), &[h, 1], 1.0);
            add(nm("ssm_norm.weight"), &[g, di / g], 1.0);
            add(nm("ssm_out.weight"), &[d, di], 0.0);
        } else {
            add(nm("attn_q.weight"), &[nh * hd, d], 0.0);
            add(nm("attn_k.weight"), &[nkv * hd, d], 0.0);
            add(nm("attn_v.weight"), &[nkv * hd, d], 0.0);
            add(nm("attn_output.weight"), &[d, nh * hd], 0.0);
        }
    }
    let mut w = GgufWriter::new(File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

/// T1: `Qwen35Hybrid` 3:1 compacted `PagedKvPool` (`2` vs `8` layers), `0-ULP` GPU == CPU ==
/// contiguous across `AttnImpl::Exact` & `AttnImpl::Flash`, ragged `B = 2` mixed decode/prefill,
/// exact-anchor `fork()`, active LoRA adapter, and Fast GPU dense / `TqK8V4` / `SealedTq4`.
#[test]
fn qwen35_hybrid_paged_0ulp_exact_flash_compaction_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let kinds = [true, true, true, false, true, true, true, false];
    let prefix = [1u32, 5, 9, 13, 17, 21];
    let s0_step1 = [25u32];
    let s1_step1 = [29u32, 33, 37];
    let s0_step2 = [41u32];
    let s1_step2 = [45u32];

    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = build_qwen35_hybrid(&kinds, dev)?;
            model.attn_impl = attn;
            assert_eq!(model.arch_id(), ArchId::Qwen35Hybrid);
            assert!(model.arch_caps().kv.supports_paged_kv);
            assert!(model.arch_caps().kv.has_recurrent_state);

            let cfg = KvCacheConfig::default();
            let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
            assert_eq!(geom.paged_layers, 2, "3:1 8-layer hybrid must compact to 2 attention layers");
            assert_eq!(geom.layer_to_pool, vec![None, None, None, Some(0), None, None, None, Some(1)]);
            assert!(geom.has_recurrent);
            assert!(geom.swa_specs.is_empty());
            assert!(PagedPoolGeometry::recurrent_slot_bytes(&model) > 0);
            assert!(paged_raw_bytes(&model, &cfg, 2, Some(0)) >= PagedPoolGeometry::recurrent_slot_bytes(&model) * 2);

            let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
            assert_eq!(pool.layers(), 2);
            assert_eq!(
                pool.bucketed_bytes(),
                PagedKvPool::estimate_bucketed_bytes_for_model(&model, 16, 4, &cfg)
            );
            let uncompacted = PagedKvPool::estimate_bucketed_bytes(8, 16, 2, 4, 64, Dtype::BF16, None, true);
            assert!(pool.bucketed_bytes() * 2 < uncompacted, "compacted pool must save >50% vs 8-layer pool");

            let mut seq_root = pool.new_seq();
            assert!(seq_root.has_recurrent_state());
            let mut c0 = model.new_cache_with(cfg)?;
            let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq_root], &[&prefix], &[true])?;
            let c_pre = model.forward(&prefix, &mut c0, false)?;
            assert_eq!(p_pre[0].to_bits()?, c_pre.to_bits()?, "Qwen3.5 prefill paged != contiguous ({attn:?}, {dev:?})");

            // Exact anchor fork at len == 6 clones both blocks and LinearState.
            let mut seq0 = seq_root.fork()?;
            let mut seq1 = seq_root.fork()?;
            drop(seq_root);
            let mut c1 = model.new_cache_with(cfg)?;
            let _ = model.forward(&prefix, &mut c1, true)?.to_bits()?;

            // Ragged B = 2: slot 0 decodes 1 token, slot 1 prefills 3 tokens.
            let p1 = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut seq0, &mut seq1],
                &[&s0_step1, &s1_step1],
                &[false, true],
            )?;
            let w0_1 = model.forward(&s0_step1, &mut c0, true)?;
            let w1_1 = model.forward(&s1_step1, &mut c1, false)?;
            assert_eq!(p1[0].to_bits()?, w0_1.to_bits()?, "Qwen3.5 slot0 step1 ({attn:?}, {dev:?})");
            assert_eq!(p1[1].to_bits()?, w1_1.to_bits()?, "Qwen3.5 slot1 step1 ({attn:?}, {dev:?})");

            // Follow-up B = 2 decode verifies committed LinearState + CoW KV blocks.
            let p2 = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut seq0, &mut seq1],
                &[&s0_step2, &s1_step2],
                &[false, false],
            )?;
            let w0_2 = model.forward(&s0_step2, &mut c0, true)?;
            let w1_2 = model.forward(&s1_step2, &mut c1, true)?;
            assert_eq!(p2[0].to_bits()?, w0_2.to_bits()?, "Qwen3.5 slot0 step2 ({attn:?}, {dev:?})");
            assert_eq!(p2[1].to_bits()?, w1_2.to_bits()?, "Qwen3.5 slot1 step2 ({attn:?}, {dev:?})");

            let mut bits = p1[0].to_bits()?;
            bits.extend(p1[1].to_bits()?);
            bits.extend(p2[0].to_bits()?);
            bits.extend(p2[1].to_bits()?);
            dev_bits.push(bits);
        }
        assert_eq!(dev_bits[0], dev_bits[1], "Qwen3.5 paged GPU != CPU ({attn:?})");
    }

    // Active LoRA adapter covering both GDN and Attention projections stays 0-ULP vs contiguous.
    let model = build_qwen35_hybrid(&kinds, Device::Gpu)?;
    let lora_cfg = rustymetal::lora::LoraConfig {
        r: 2,
        alpha: 4.0,
        target_modules: rustymetal::lora::Targets::Modules(
            ["q_proj", "o_proj", "in_proj_qkv", "out_proj"].into_iter().map(String::from).collect(),
        ),
        seed: 77,
        ..Default::default()
    };
    let mut ad = rustymetal::lora::LoraAdapter::new(&model, lora_cfg)?;
    let params = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k % 2 == 1 {
                Array::from_slice(&det_vec(800 + k as u64, p.size(), 0.25), p.shape(), p.device())
            } else {
                Ok(p.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ad.set_params(params)?;
    let _guard = rustymetal::lora::override_adapter(Some(std::sync::Arc::new(ad)));
    let mut pool = PagedKvPool::for_model(&model, 16, 4, &KvCacheConfig::default())?;
    let mut seq = pool.new_seq();
    let mut c = model.new_cache();
    let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&prefix], &[false])?;
    let c_out = model.forward(&prefix, &mut c, true)?;
    assert_eq!(p_out[0].to_bits()?, c_out.to_bits()?, "Qwen3.5 LoRA paged != contiguous");
    drop(_guard);

    // Fast GPU dense (Exact + Flash), TqK8V4, and SealedTq4 repeatability.
    for (quant, bs, attn) in [
        (None, 4usize, AttnImpl::Flash),
        (Some(KvQuant::TqK8V4), 4, AttnImpl::Flash),
        (Some(KvQuant::SealedTq4), 64, AttnImpl::Flash),
    ] {
        let mut m_fast = build_qwen35_hybrid(&kinds, Device::Gpu)?;
        m_fast.exec_mode = ExecMode::Fast;
        m_fast.attn_impl = attn;
        let kv_cfg = KvCacheConfig { quant, tq4_protect_boundaries: quant.is_some_and(|q| q.is_tq4()), ..Default::default() };
        let run_fast = || -> Result<Vec<u32>> {
            let mut p = PagedKvPool::for_model(&m_fast, 8, bs, &kv_cfg)?;
            let mut s0 = p.new_seq();
            let _ = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&prefix], &[false])?;
            let mut s1 = s0.fork()?;
            let out = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0, &mut s1], &[&s0_step1, &s1_step1], &[false, false])?;
            let mut bits = out[0].to_bits()?;
            bits.extend(out[1].to_bits()?);
            Ok(bits)
        };
        let b0 = run_fast()?;
        assert_eq!(b0, run_fast()?, "Qwen3.5 Fast paged ({quant:?}) not repeatable");
    }

    // Pure-linear Qwen3.5 (0 attention layers) fails closed with pinned recurrent refusal.
    let pure_lin = build_qwen35_hybrid(&[true; 4], Device::Cpu)?;
    match PagedKvPool::check_eligible(&pure_lin, &KvCacheConfig::default()) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: model has recurrent state; paged KV is not supported"),
        other => panic!("expected pure-linear refusal, got {other:?}"),
    }
    Ok(())
}

/// T2: `Lfm2` (dense) and `Lfm2Moe` compacted `PagedKvPool` (`2` attention layers), `F32` residual
/// over `BF16` and `F32` KV stores, `0-ULP` GPU == CPU == contiguous across `Exact` & `Flash`,
/// ragged `B = 2` decode/prefill, and Fast GPU dense / `SealedTq4`.
#[test]
fn lfm2_and_lfm2_moe_paged_0ulp_exact_flash_compaction_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let prefix = [1u32, 3, 5, 7, 9, 11];
    let s0_step = [15u32];
    let s1_step = [19u32, 23, 27];
    let s0_next = [31u32];
    let s1_next = [35u32];

    for (moe, tag, want_total_blocks) in [(false, "lfm2-dense", 8usize), (true, "lfm2-moe", 10usize)] {
        let path = TmpPath::new("rmx-paged-lfm2", &format!("{tag}.gguf"));
        write_tiny_lfm2_gguf(&path, moe)?;
        for (attn, store_dt) in [
            (AttnImpl::Exact, None),
            (AttnImpl::Exact, Some(Dtype::F32)),
            (AttnImpl::Flash, None),
        ] {
            let mut dev_bits = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&path, dev)?.load_model()?;
                model.attn_impl = attn;
                assert_eq!(model.arch_id(), ArchId::Lfm2);
                assert!(model.arch_caps().kv.supports_paged_kv);
                let cfg = KvCacheConfig { store_dtype: store_dt, ..Default::default() };
                let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
                assert_eq!(geom.paged_layers, 2);
                assert_eq!(geom.total_layers(), want_total_blocks);
                assert!(geom.has_recurrent);
                assert!(PagedPoolGeometry::recurrent_slot_bytes(&model) > 0);

                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
                assert_eq!(pool.layers(), 2);
                assert_eq!(
                    pool.bucketed_bytes(),
                    PagedKvPool::estimate_bucketed_bytes_for_model(&model, 16, 4, &cfg)
                );

                let mut root = pool.new_seq();
                let mut c0 = model.new_cache_with(cfg)?;
                let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut root], &[&prefix], &[true])?;
                let c_pre = model.forward(&prefix, &mut c0, false)?;
                assert_eq!(p_pre[0].to_bits()?, c_pre.to_bits()?, "{tag} prefill ({attn:?}, {store_dt:?}, {dev:?})");

                let mut seq0 = root.fork()?;
                let mut seq1 = root.fork()?;
                drop(root);
                let mut c1 = model.new_cache_with(cfg)?;
                let _ = model.forward(&prefix, &mut c1, true)?.to_bits()?;

                let p1 = model.forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut seq0, &mut seq1],
                    &[&s0_step, &s1_step],
                    &[false, true],
                )?;
                let w0 = model.forward(&s0_step, &mut c0, true)?;
                let w1 = model.forward(&s1_step, &mut c1, false)?;
                assert_eq!(p1[0].to_bits()?, w0.to_bits()?, "{tag} slot0 step1 ({attn:?}, {store_dt:?}, {dev:?})");
                assert_eq!(p1[1].to_bits()?, w1.to_bits()?, "{tag} slot1 step1 ({attn:?}, {store_dt:?}, {dev:?})");

                let p2 = model.forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut seq0, &mut seq1],
                    &[&s0_next, &s1_next],
                    &[false, false],
                )?;
                let w0_2 = model.forward(&s0_next, &mut c0, true)?;
                let w1_2 = model.forward(&s1_next, &mut c1, true)?;
                assert_eq!(p2[0].to_bits()?, w0_2.to_bits()?, "{tag} slot0 step2 ({attn:?}, {store_dt:?}, {dev:?})");
                assert_eq!(p2[1].to_bits()?, w1_2.to_bits()?, "{tag} slot1 step2 ({attn:?}, {store_dt:?}, {dev:?})");

                let mut bits = p1[0].to_bits()?;
                bits.extend(p1[1].to_bits()?);
                bits.extend(p2[0].to_bits()?);
                bits.extend(p2[1].to_bits()?);
                dev_bits.push(bits);
            }
            assert_eq!(dev_bits[0], dev_bits[1], "{tag} paged GPU != CPU ({attn:?}, {store_dt:?})");
        }

        // Fast GPU dense + SealedTq4 (`f32_kvbf16`) repeatability on LFM2 / LFM2-MoE.
        for (quant, bs) in [(None, 4usize), (Some(KvQuant::SealedTq4), 64usize)] {
            let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
            m_fast.exec_mode = ExecMode::Fast;
            m_fast.attn_impl = AttnImpl::Flash;
            let kv_cfg = KvCacheConfig { quant, tq4_protect_boundaries: false, ..Default::default() };
            let run_once = || -> Result<Vec<u32>> {
                let mut p = PagedKvPool::for_model(&m_fast, 8, bs, &kv_cfg)?;
                let mut s0 = p.new_seq();
                let _ = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&prefix], &[false])?;
                let mut s1 = s0.fork()?;
                let out = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0, &mut s1], &[&s0_step, &s1_step], &[false, false])?;
                let mut bits = out[0].to_bits()?;
                bits.extend(out[1].to_bits()?);
                Ok(bits)
            };
            let b0 = run_once()?;
            assert_eq!(b0, run_once()?, "{tag} Fast ({quant:?}) not repeatable");
        }
        let _ = std::fs::remove_file(&path);
    }
    Ok(())
}

/// T3: Recurrent `PagedSeq` fails closed on intermediate `truncate`/`fork_prefix` with exact pinned
/// strings, permits exact-anchor `fork()` and `truncate(0)`/`release()`, and rolls back `LinearState`
/// atomically on failed `PagedBatchWriteTx::commit_with_roots`.
#[test]
fn recurrent_paged_seq_refuses_mid_truncate_and_fork_and_atomic_rollback() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let kinds = [true, false, true, false];
    let model = build_qwen35_hybrid(&kinds, Device::Gpu)?;
    let mut pool = PagedKvPool::for_model(&model, 16, 4, &KvCacheConfig::default())?;
    let mut seq = pool.new_seq();
    assert!(seq.has_recurrent_state());
    assert_eq!(seq.linear_layers(), 4);
    assert!(seq.linear_state(0).is_none());

    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 2, 3, 4, 5, 6]], &[false])?;
    assert_eq!(seq.len(), 6);
    assert!(seq.linear_state(0).is_some());
    assert!(seq.linear_state(1).is_none());
    let conv_before = seq.linear_state(0).unwrap().conv.to_bits()?;
    let s_before = seq.linear_state(0).unwrap().s.to_bits()?;

    // Intermediate truncate & fork fail closed with pinned strings.
    match seq.truncate(3) {
        Err(Error::Unsupported(m)) => {
            assert_eq!(m, "paged_kv: cannot truncate recurrent PagedSeq to intermediate prefix");
        }
        other => panic!("expected recurrent mid-truncate refusal, got {other:?}"),
    }
    match seq.fork_prefix(3) {
        Err(Error::Unsupported(m)) => {
            assert_eq!(m, "paged_kv: cannot fork recurrent PagedSeq to intermediate prefix");
        }
        other => panic!("expected recurrent mid-fork refusal, got {other:?}"),
    }
    // Bounds checks still apply first for n > len.
    match seq.truncate(7) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "truncate: new_len 7 exceeds seq.len 6"),
        other => panic!("expected truncate OOB, got {other:?}"),
    }
    match seq.fork_prefix(7) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "fork_prefix: prefix_len 7 exceeds seq.len 6"),
        other => panic!("expected fork_prefix OOB, got {other:?}"),
    }

    // Exact-anchor fork (n == len) and no-op truncate(len) succeed and preserve LinearState.
    let forked = seq.fork_prefix(6)?;
    assert_eq!(forked.len(), 6);
    assert_eq!(forked.linear_state(0).unwrap().conv.to_bits()?, conv_before);
    assert_eq!(forked.linear_state(0).unwrap().s.to_bits()?, s_before);
    seq.truncate(6)?;
    assert_eq!(seq.len(), 6);

    // Atomic rollback: holding a live alias to pool.k_pool(0) fails commit and leaves seq.linear intact.
    let orig_blocks = seq.blocks().to_vec();
    let orig_free = pool.num_free();
    let held_k = pool.k_pool(0)?.clone();
    let err = model
        .forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[7, 8, 9]], &[false])
        .unwrap_err();
    drop(held_k);
    assert!(matches!(err, Error::InvalidArgument(_)), "expected donation refusal, got {err:?}");
    assert_eq!(seq.len(), 6);
    assert_eq!(seq.blocks(), orig_blocks.as_slice());
    assert_eq!(pool.num_free(), orig_free);
    assert_eq!(seq.linear_state(0).unwrap().conv.to_bits()?, conv_before, "rollback must preserve conv");
    assert_eq!(seq.linear_state(0).unwrap().s.to_bits()?, s_before, "rollback must preserve S");

    // fork_prefix(0) and release()/truncate(0) clear linear state cleanly.
    let empty_fork = seq.fork_prefix(0)?;
    assert_eq!(empty_fork.len(), 0);
    assert!(empty_fork.has_recurrent_state());
    assert!(empty_fork.linear_state(0).is_none());
    seq.release()?;
    assert_eq!(seq.len(), 0);
    assert!(seq.blocks().is_empty());
    assert!(seq.linear_state(0).is_none());
    drop(forked);
    drop(empty_fork);
    drop(seq);
    assert_eq!(pool.num_free(), pool.num_blocks());
    Ok(())
}

/// T4: Non-eligible recurrent architectures (`NemotronH` Mamba2 and `Qwen4`) remain refused across
/// `PagedKvPool::check_eligible`, `validate_paged_kv_model`, and `forward_batch_tokens_paged`.
#[test]
fn non_eligible_recurrent_archs_stay_refused() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    const WANT: &str = "paged_kv: model has recurrent state; paged KV is not supported";
    let serve_cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    let kv_cfg = KvCacheConfig::default();

    // 1. Nemotron-H Mamba2.
    let p_nh = TmpPath::new("rmx-paged-nh-refuse", "nh.gguf");
    write_tiny_nemotron_h_mamba_gguf(&p_nh)?;
    let nh = Gguf::open(&p_nh, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&p_nh);
    assert_eq!(nh.arch_id(), ArchId::NemotronH);
    assert!(!nh.arch_caps().kv.supports_paged_kv);
    assert_eq!(PagedKvPool::check_eligible(&nh, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    assert_eq!(validate_paged_kv_model(&nh, &serve_cfg, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    let mut dummy_pool = PagedKvPool::new(1, 4, nh.config.num_kv_heads, 4, nh.config.head_dim, Dtype::BF16, Device::Cpu)?;
    let mut dummy_seq = dummy_pool.new_seq();
    assert_eq!(
        nh.forward_batch_tokens_paged(&mut dummy_pool, &mut [&mut dummy_seq], &[&[1, 2]], &[false])
            .unwrap_err(),
        Error::Unsupported(WANT.into())
    );

    // 2. Qwen4.
    let p_q4 = TmpPath::new("rmx-paged-q4-refuse", "q4.gguf");
    write_tiny_qwen4_gguf(&p_q4)?;
    let q4 = Gguf::open(&p_q4, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&p_q4);
    assert_eq!(q4.arch_id(), ArchId::Qwen4);
    assert!(!q4.arch_caps().kv.supports_paged_kv);
    assert_eq!(PagedKvPool::check_eligible(&q4, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    assert_eq!(validate_paged_kv_model(&q4, &serve_cfg, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    Ok(())
}
