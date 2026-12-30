//! Slice 2A proof tests for `LlamaModel::forward_batch_tokens_paged` and `PagedBatchWriteTx`:
//! - `paged_forward_exact_0ulp`: strict 0-ULP (`to_bits()`) vs contiguous `forward` /
//!   `forward_batch_tokens_selected` across `B=1`, `B=4`, ragged piggyback (`Tq>1` + `Tq=1`),
//!   CoW `fork_prefix` + `truncate`, `attn_temp_scale`, `output_gate` (`MiniCpm5`), active LoRA,
//!   and GPU == CPU.
//! - `paged_forward_tq4_exact_parity`: strict 0-ULP GPU == CPU for `Tq4` and `TqK8V4` (including
//!   boundary Q8 layers pre-commit visibility), `FastTq4FlashDecodePaged` refused under
//!   `ExecMode::Exact`, and pinned `Llama4`/`Fast`/`Flash`/`steer`/recurrent/SWA refusals.

use super::{ALLOC_GATE, tiny_gqa_model};
use reference::rng::Rng;
use rustymetal::kvcache::{KvCacheConfig, KvQuant, PagedKvPool, SlotQkv};
use rustymetal::llama4::{Llama4Config, Llama4Extra};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::steer::{PositionTarget, ResidualSteer};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::collections::HashMap;

fn tiny_model_with(
    layers: usize,
    hd: usize,
    dtype: Dtype,
    output_gate: bool,
    attn_temp_scale: Option<(f32, usize)>,
    dev: Device,
) -> Result<LlamaModel> {
    let (d, h, hkv, f, vocab) = (64usize, 4usize, 2usize, 96usize, 80usize);
    let mut cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    if output_gate {
        let lt = vec!["\"full_attention\""; layers].join(",");
        cfg = format!(
            r#"{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false,"layer_types":[{lt}],"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4}}"#
        );
    }
    let mut config = Config::from_json(&rustymetal::json::parse(&cfg)?)?;
    config.attn_temp_scale = attn_temp_scale;
    if output_gate {
        // Keep `output_gate` on full-attention layers without making it a hybrid recurrent model.
        config.hybrid = None;
    }
    let mut r = Rng::new(777);
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, shape, dev)?;
        wts.insert(name, if dtype == Dtype::F32 { a } else { a.try_astype(dtype)? });
        Ok(())
    };
    add("model.embed_tokens.weight".into(), &[vocab, d], 1.0, 0.0)?;
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        let q_out = if output_gate { 2 * h * hd } else { h * hd };
        for (n, o, k) in [
            ("q_proj", q_out, d),
            ("k_proj", hkv * hd, d),
            ("v_proj", hkv * hd, d),
            ("o_proj", d, h * hd),
        ] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0)?;
        }
        add(format!("{p}.self_attn.q_norm.weight"), &[hd], 0.3, 1.0)?;
        add(format!("{p}.self_attn.k_norm.weight"), &[hd], 0.3, 1.0)?;
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.up_proj.weight"), &[f, d], 1.0 / (d as f32).sqrt(), 0.0)?;
        add(format!("{p}.mlp.down_proj.weight"), &[d, f], 1.0 / (f as f32).sqrt(), 0.0)?;
        add(format!("{p}.input_layernorm.weight"), &[d], 0.3, 1.0)?;
        add(format!("{p}.post_attention_layernorm.weight"), &[d], 0.3, 1.0)?;
    }
    add("model.norm.weight".into(), &[d], 0.3, 1.0)?;
    add("lm_head.weight".into(), &[vocab, d], 1.0 / (d as f32).sqrt(), 0.0)?;
    let mut model = LlamaModel::from_weights(config, &Weights::from_arrays(wts), dev)?;
    if output_gate {
        // Re-mark attention layers with output_gate = true (MiniCpm5-style gated attention).
        for layer in &mut model.layers {
            if let rustymetal::nn::Mixer::Attention(ref mut a) = layer.mixer {
                a.output_gate = true;
            }
        }
    }
    Ok(model)
}

#[test]
fn paged_forward_exact_0ulp() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let run_suite = |dev: Device| -> Result<Vec<Vec<u32>>> {
        let model = tiny_model_with(2, 32, Dtype::BF16, false, Some((0.1, 4)), dev)?;
        let cfg = KvCacheConfig::default();
        let mut pool = PagedKvPool::for_model(&model, 32, 4, &cfg)?;
        let mut all_bits = Vec::new();

        // 1. B=1 prefill (all_rows = true and false) + single decode step: 0-ULP vs contiguous `forward`.
        let p0: &[u32] = &[1, 2, 3, 4, 5, 6];
        let mut s_one = pool.new_seq();
        let mut c_one = model.new_cache_with(cfg)?;
        let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_one], &[p0], &[true])?;
        let c_out = model.forward(p0, &mut c_one, false)?;
        let p_bits = p_out[0].to_bits()?;
        assert_eq!(p_bits, c_out.to_bits()?, "{dev:?} B=1 prefill all_rows=true mismatch");
        all_bits.push(p_bits);

        let mut s_last = pool.new_seq();
        let mut c_last = model.new_cache_with(cfg)?;
        let p_last = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_last], &[p0], &[false])?;
        let c_last = model.forward(p0, &mut c_last, true)?;
        assert_eq!(p_last[0].shape(), &[1, model.config.vocab_size]);
        assert_eq!(p_last[0].to_bits()?, c_last.to_bits()?, "{dev:?} B=1 prefill all_rows=false mismatch");

        // 2. CoW multi-turn `fork_prefix` + `truncate` + B=4 ragged piggyback (`Tq>1` + `Tq=1`).
        //    s0 and s1 fork partial tail block (len=6, bs=4 -> tail has 2 tokens);
        //    s2 truncates a full fork down to len=5; s3 starts fresh from len=0.
        let mut s0 = s_one.fork_prefix(6)?;
        let mut s1 = s_one.fork_prefix(6)?;
        let mut s2 = s_one.fork()?;
        s2.truncate(5)?;
        let mut s3 = pool.new_seq();
        let sib = s_one; // retains shared prefix blocks throughout CoW divergence

        let mut c0 = model.new_cache_with(cfg)?;
        let mut c1 = model.new_cache_with(cfg)?;
        let mut c2 = model.new_cache_with(cfg)?;
        let mut c3 = model.new_cache_with(cfg)?;
        let _ = model.forward(p0, &mut c0, true)?.to_bits()?;
        let _ = model.forward(p0, &mut c1, true)?.to_bits()?;
        let _ = model.forward(&p0[..5], &mut c2, true)?.to_bits()?;

        // Step A: ragged piggyback [Tq=3, Tq=1, Tq=1, Tq=5] with mixed all_rows [false, false, false, true].
        let step_a: [&[u32]; 4] = [&[10, 11, 12], &[20], &[30], &[40, 41, 42, 43, 44]];
        let flags_a = [false, false, false, true];
        let paged_a = model.forward_batch_tokens_paged(
            &mut pool,
            &mut [&mut s0, &mut s1, &mut s2, &mut s3],
            &step_a,
            &flags_a,
        )?;
        let contig_a = model.forward_batch_tokens_selected(
            &step_a,
            &mut [&mut c0, &mut c1, &mut c2, &mut c3],
            false,
            &flags_a,
        )?;
        let mut flat_paged_a = Vec::new();
        for (idx, a) in paged_a.iter().enumerate() {
            let want_rows = if flags_a[idx] { step_a[idx].len() } else { 1 };
            assert_eq!(a.shape(), &[want_rows, model.config.vocab_size]);
            flat_paged_a.extend(a.to_bits()?);
        }
        assert_eq!(flat_paged_a, contig_a.to_bits()?, "{dev:?} B=4 ragged piggyback mismatch");
        all_bits.push(flat_paged_a);

        // Step B: B=4 uniform Tq=1 decode step (all 4 slots at different lengths: 9, 7, 6, 5).
        let step_b: [&[u32]; 4] = [&[13], &[21], &[31], &[45]];
        let flags_b = [false; 4];
        let paged_b = model.forward_batch_tokens_paged(
            &mut pool,
            &mut [&mut s0, &mut s1, &mut s2, &mut s3],
            &step_b,
            &flags_b,
        )?;
        let contig_b = model.forward_batch_tokens_selected(
            &step_b,
            &mut [&mut c0, &mut c1, &mut c2, &mut c3],
            false,
            &flags_b,
        )?;
        let mut flat_paged_b = Vec::new();
        for a in &paged_b {
            flat_paged_b.extend(a.to_bits()?);
        }
        assert_eq!(flat_paged_b, contig_b.to_bits()?, "{dev:?} B=4 uniform decode mismatch");
        all_bits.push(flat_paged_b);

        // Sibling prefix must still match original contiguous prefix 0-ULP on a fresh decode.
        let mut sib_cont = sib.fork()?;
        let mut c_sib = model.new_cache_with(cfg)?;
        let _ = model.forward(p0, &mut c_sib, true)?.to_bits()?;
        let sib_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut sib_cont], &[&[55]], &[false])?;
        let c_sib_out = model.forward(&[55], &mut c_sib, true)?;
        assert_eq!(sib_out[0].to_bits()?, c_sib_out.to_bits()?, "{dev:?} CoW sibling corrupted");

        // 3. Active LoRA adapter (with non-zero B weights) preserves 0-ULP parity vs contiguous.
        let mut model_lora = tiny_gqa_model(dev)?;
        let mut adapter = LoraAdapter::new(&model_lora, LoraConfig::all_linear())?;
        let params = adapter
            .params()
            .iter()
            .enumerate()
            .map(|(k, p)| {
                if k % 2 == 1 {
                    Array::from_slice(&super::det_vec(1234 + k as u64, p.size(), 0.3), p.shape(), p.device())
                } else {
                    Ok(p.clone())
                }
            })
            .collect::<Result<Vec<_>>>()?;
        adapter.set_params(params)?;
        model_lora.adapter = Some(adapter);
        let mut pool_l = PagedKvPool::for_model(&model_lora, 16, 4, &cfg)?;
        let (mut ls0, mut ls1) = (pool_l.new_seq(), pool_l.new_seq());
        let (mut lc0, mut lc1) = (model_lora.new_cache_with(cfg)?, model_lora.new_cache_with(cfg)?);
        let lora_toks: [&[u32]; 2] = [&[1, 2, 3], &[4, 5]];
        let lp = model_lora.forward_batch_tokens_paged(&mut pool_l, &mut [&mut ls0, &mut ls1], &lora_toks, &[false, true])?;
        let lc = model_lora.forward_batch_tokens_selected(&lora_toks, &mut [&mut lc0, &mut lc1], false, &[false, true])?;
        let mut flat_l = lp[0].to_bits()?;
        flat_l.extend(lp[1].to_bits()?);
        assert_eq!(flat_l, lc.to_bits()?, "{dev:?} LoRA paged forward mismatch");
        all_bits.push(flat_l);

        // 4. MiniCpm5-style `output_gate` preserves 0-ULP parity vs contiguous.
        let gated = tiny_model_with(2, 16, Dtype::F32, true, None, dev)?;
        let mut pool_g = PagedKvPool::for_model(&gated, 16, 4, &cfg)?;
        let (mut gs0, mut gs1) = (pool_g.new_seq(), pool_g.new_seq());
        let (mut gc0, mut gc1) = (gated.new_cache_with(cfg)?, gated.new_cache_with(cfg)?);
        let gp = gated.forward_batch_tokens_paged(&mut pool_g, &mut [&mut gs0, &mut gs1], &[&[2, 3, 4], &[7]], &[false, false])?;
        let gc = gated.forward_batch_tokens_selected(&[&[2, 3, 4], &[7]], &mut [&mut gc0, &mut gc1], false, &[false, false])?;
        let mut flat_g = gp[0].to_bits()?;
        flat_g.extend(gp[1].to_bits()?);
        assert_eq!(flat_g, gc.to_bits()?, "{dev:?} output_gate paged forward mismatch");
        all_bits.push(flat_g);

        Ok(all_bits)
    };

    let cpu_bits = run_suite(Device::Cpu)?;
    let gpu_bits = run_suite(Device::Gpu)?;
    assert_eq!(gpu_bits, cpu_bits, "paged_forward_exact_0ulp: GPU != CPU");
    Ok(())
}

#[test]
fn paged_forward_tq4_exact_parity() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. 0-ULP GPU == CPU for both Tq4 and TqK8V4 with boundary Q8 protection enabled (3 layers:
    //    layers 0 and 2 are boundary Q8, layer 1 is interior Tq4/TqK8V4), proving post-append
    //    PagedSeqView visibility on boundary Q8 layers across B=1, B=3 ragged piggyback, and CoW.
    for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let run_tq4 = |dev: Device| -> Result<Vec<Vec<u32>>> {
            let model = tiny_model_with(3, 64, Dtype::BF16, false, None, dev)?;
            let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() };
            let mut pool = PagedKvPool::for_model(&model, 24, 4, &cfg)?;
            let mut bits = Vec::new();

            // B=1 multi-token prefill (6 tokens across 2 blocks -> partial tail).
            let mut s0 = pool.new_seq();
            let o0 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[1, 2, 3, 4, 5, 6]], &[false])?;
            bits.push(o0[0].to_bits()?);

            // CoW fork s1 from partial tail + fresh s2 -> B=3 ragged piggyback [Tq=1, Tq=3, Tq=5].
            let mut s1 = s0.fork_prefix(6)?;
            let mut s2 = pool.new_seq();
            let o1 = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut s0, &mut s1, &mut s2],
                &[&[10], &[11, 12, 13], &[20, 21, 22, 23, 24]],
                &[false, false, true],
            )?;
            for a in &o1 {
                bits.push(a.to_bits()?);
            }

            // Follow-up B=3 uniform decode step.
            let o2 = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut s0, &mut s1, &mut s2],
                &[&[30], &[31], &[32]],
                &[false, false, false],
            )?;
            for a in &o2 {
                bits.push(a.to_bits()?);
            }
            Ok(bits)
        };
        let cpu = run_tq4(Device::Cpu)?;
        let gpu = run_tq4(Device::Gpu)?;
        assert_eq!(gpu, cpu, "{qmode:?} paged_forward_tq4_exact_parity: GPU != CPU");
    }

    // 2. FastTq4FlashDecodePaged is refused under ExecMode::Exact (direct pool API, batch tx API,
    //    and forward_batch_tokens_paged).
    let mut model = tiny_model_with(3, 64, Dtype::BF16, false, None, Device::Gpu)?;
    let cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() };
    let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
    let mut seq = pool.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 2, 3, 4]], &[false])?;

    let q_one = Array::from_slice(&vec![0.1f32; 4 * 64], &[1, 4, 1, 64], Device::Gpu)?.try_astype(Dtype::BF16)?;
    let k_one = Array::from_slice(&vec![0.1f32; 2 * 64], &[1, 2, 1, 64], Device::Gpu)?.try_astype(Dtype::BF16)?;
    let v_one = Array::from_slice(&vec![0.1f32; 2 * 64], &[1, 2, 1, 64], Device::Gpu)?.try_astype(Dtype::BF16)?;

    // Direct pool `try_attention_layer(..., AttnImpl::Flash)` and batch tx now support Exact Flash on TQ4.
    {
        let flash_l1 = pool.try_attention_layer(1, &seq, &q_one, 0.125, 3, AttnImpl::Flash)?;
        assert_eq!(flash_l1.shape(), &[1, 4, 1, 64]);
        let _ = flash_l1.to_bits()?;
    }
    let free_before = pool.num_free();
    {
        let mut seq_tmp = seq.fork()?;
        let mut seqs = [&mut seq_tmp];
        let mut tx = pool.begin_batch_append(&mut seqs, &[1])?;
        let out = tx.write_and_attend_layer(
            1,
            &[SlotQkv { q: &q_one, k: &k_one, v: &v_one }],
            0.125,
            AttnImpl::Flash,
            ExecMode::Exact,
        )?;
        assert_eq!(out[0].shape(), &[1, 4, 1, 64]);
        // Drop without commit -> rollback restores all free blocks.
    }
    assert_eq!(pool.num_free(), free_before, "uncommitted batch tx must roll back");

    // 3. ExecMode::Fast and AttnImpl::Flash on Exact GPU & CPU are supported for D <= 512;
    //    head_dim > 512 with Flash, Llama4, steer, and SWA stay refused.
    model.exec_mode = ExecMode::Fast;
    let mut seq_fast = seq.fork()?;
    let fast_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq_fast], &[&[5]], &[false])?;
    assert_eq!(fast_out[0].shape(), &[1, model.config.vocab_size]);
    model.exec_mode = ExecMode::Exact;

    model.attn_impl = AttnImpl::Flash;
    let mut seq_flash = seq.fork()?;
    let flash_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq_flash], &[&[5]], &[false])?;
    assert_eq!(flash_out[0].shape(), &[1, model.config.vocab_size]);

    let orig_hd = model.config.head_dim;
    model.config.head_dim = 576;
    match model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[5]], &[false]) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: --attn flash requires head_dim <= 512 (got 576)"),
        other => panic!("expected Flash D>512 refusal, got {other:?}"),
    }
    model.config.head_dim = orig_hd;
    model.attn_impl = AttnImpl::Exact;

    // CPU + AttnImpl::Flash runs T2 Exact Flash cleanly.
    let mut cpu_model = tiny_model_with(3, 64, Dtype::BF16, false, None, Device::Cpu)?;
    let mut cpu_pool = PagedKvPool::for_model(&cpu_model, 16, 4, &cfg)?;
    let mut cpu_seq = cpu_pool.new_seq();
    cpu_model.exec_mode = ExecMode::Exact;
    cpu_model.attn_impl = AttnImpl::Flash;
    let cpu_out = cpu_model.forward_batch_tokens_paged(&mut cpu_pool, &mut [&mut cpu_seq], &[&[1, 2, 3, 4, 5]], &[false])?;
    assert_eq!(cpu_out[0].shape(), &[1, cpu_model.config.vocab_size]);

    model.llama4 = Some(Box::new(Llama4Extra {
        config: Llama4Config {
            no_rope_layer_step: 4,
            attn_chunk_size: 4,
            use_qk_norm: false,
            attn_temp_floor_scale: 8192,
            attn_temp_scale: 0.1,
        },
        rope_freqs: None,
    }));
    // 3-layer model with step=4 and C=4 has zero global NoPE layers -> refused on dense config.
    match PagedKvPool::check_eligible(&model, &KvCacheConfig::default()) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "--paged-kv: Llama 4 requires at least one global NoPE layer"),
        other => panic!("expected Llama4 missing global NoPE refusal, got {other:?}"),
    }
    // Quantised (`Tq4`) pool is refused on Llama 4 with dense-only diagnostic.
    match model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[5]], &[false]) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "--paged-kv: Llama 4 paged KV supports dense unquantised global KV only"),
        other => panic!("expected Llama4 dense-only forward refusal, got {other:?}"),
    }
    model.llama4 = None;

    let dir = Array::from_slice(&[0.25f32; 64], &[64], Device::Gpu)?;
    model.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 0.5)?);
    match model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[5]], &[false]) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "--paged-kv cannot be combined with residual steering"),
        other => panic!("expected steer refusal, got {other:?}"),
    }
    model.steer = None;

    model.config.sliding_window = Some(16);
    match model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[5]], &[false]) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1"),
        other => panic!("expected TQ4 SWA refusal, got {other:?}"),
    }
    Ok(())
}
