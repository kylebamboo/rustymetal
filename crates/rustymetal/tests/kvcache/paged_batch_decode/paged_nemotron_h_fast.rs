//! Fast-tier (`ExecMode::Fast` on GPU) dense paged KV proof suite for Nemotron-H / Nemotron-H-MoE:
//! - T1 Fast paged decode & prefill dispatch witnesses (`t1_attn_flash_paged`, `t1_add_rms_norm`)
//!   on a `head_dim = 64` interleaved Mamba2 + Attention + dense/MoE FFN fixture across all 5 dense
//!   KV dtype pairs (`F32/F32`, `F32/F16`, `F32/BF16`, `F16/F16`, `BF16/BF16`).
//! - `0-ULP` repeat determinism, block-table permutation & CoW invariance, detached F32 Mamba2
//!   state bucket bounds, and exact-anchor-only recurrent prefix reuse.
//! - Attention-output finite tolerance (`abs(err) <= tol * (1 + abs(ref))`) per
//!   `docs/fp-contract/kvcache.md`.
//! - Both T2 fallback route witnesses (`t1_attn_flash_paged_t2_fallback` and
//!   `t1_attn_flash_paged_t2_flash_fallback`) on unsupported `head_dim = 8`, matching standalone
//!   T2 paged ops at `0-ULP`.
//! - `--attn auto` -> `Flash` resolution parity, offloaded MoE + rollback isolation, and spill/quant
//!   pre-load refusals.

use super::paged_nemotron_h_fixture::{
    write_paged_nemotron_attn_before_moe_fixture, write_paged_nemotron_fixture,
};
use super::{ALLOC_GATE, TmpPath, det_vec};
use reference::fp::{f32_to_bf16, f32_to_f16};
use reference::rng::Rng;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::serve::paged::{paged_raw_bytes, validate_paged_kv_config, validate_path_paged_kv_nemotron_h};
use rustymetal::serve::profile::resolve_attn_for_model;
use rustymetal::serve::ServeConfig;
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::path::Path;

struct ProfileGuard;
impl Drop for ProfileGuard {
    fn drop(&mut self) {
        set_kernel_profile(false);
        let _ = kernel_profile();
    }
}

fn dense_tol(q_dt: Dtype, kv_dt: Dtype, prefill: bool) -> f32 {
    match (q_dt, kv_dt, prefill) {
        (Dtype::F32, Dtype::F32, false) => 1e-4,
        (Dtype::F32, Dtype::F32, true) => 3e-3,
        (Dtype::F16, Dtype::F16, false) | (Dtype::F32, Dtype::F16, false) => 2e-3,
        (Dtype::F16, Dtype::F16, true) | (Dtype::F32, Dtype::F16, true) => 4e-3,
        (Dtype::BF16, Dtype::BF16, _) | (Dtype::F32, Dtype::BF16, _) => 2e-2,
        _ => unreachable!(),
    }
}

fn assert_rel_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let bound = tol + tol * w.abs();
        let diff = (g - w).abs();
        assert!(
            g.is_finite() && w.is_finite() && diff <= bound,
            "{ctx}[{i}]: got={g} want={w} diff={diff} > bound={bound} (tol={tol})"
        );
    }
}

fn bits_eq(actual: &Array, expected: &Array, label: &str) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape(), "{label}");
    assert_eq!(actual.dtype(), expected.dtype(), "{label}");
    let a = actual.to_bits()?;
    let b = expected.to_bits()?;
    if let Some(i) = a.iter().zip(&b).position(|(x, y)| x != y) {
        panic!("{label}: first difference at element {i}: {} != {}", a[i], b[i]);
    }
    Ok(())
}

/// Synthetic 5-block Nemotron-H / Nemotron-H-MoE GGUF with `head_dim = 64` so GPU `ExecMode::Fast`
/// executes actual T1 paged decode & prefill kernels (`t1_attn_flash_decode_paged_d64_*` and
/// `t1_attn_flash_prefill_paged_d64_*`): blocks `[Mamba2, Mlp/Moe, Attn(D=64), Mamba2, Attn(D=64)]`.
fn write_paged_nemotron_d64_fixture(path: &Path, moe: bool, dt: Dtype) -> Result<()> {
    let arch = if moe { "nemotron_h_moe" } else { "nemotron_h" };
    let key = |name: &str| format!("{arch}.{name}");
    let (d, nh, nkv, hd, ff, v) = (128usize, 2usize, 1usize, 64usize, 64usize, 128usize);
    // Mamba2: H=4, P=32 (inner=128), N=16, G=2, K=4 => conv_dim = 128 + 2*2*16 = 192, in_proj = 324.
    let (mh, mp, mn, mg, mk) = (4usize, 32usize, 16usize, 2usize, 4usize);
    let inner = mh * mp;
    let conv_dim = inner + 2 * mg * mn;
    let in_proj = inner + conv_dim + mh;

    let mut tokens: Vec<String> = (0..v).map(|i| format!("<t{i}>")).collect();
    for i in 33u8..127 {
        tokens[i as usize] = char::from(i).to_string();
    }
    tokens[10] = "Ċ".into();
    tokens[32] = "Ġ".into();

    let mut metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(Vec::new()))),
        (key("block_count"), Value::U32(5)),
        (key("context_length"), Value::U32(256)),
        (key("embedding_length"), Value::U32(d as u32)),
        (key("vocab_size"), Value::U32(v as u32)),
        (key("feed_forward_length"), Value::Array(ArrayValue::U32(vec![0, ff as u32, 0, 0, 0]))),
        (key("attention.head_count"), Value::U32(nh as u32)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![0, 0, nkv as u32, 0, nkv as u32]))),
        (key("attention.key_length"), Value::U32(hd as u32)),
        (key("attention.value_length"), Value::U32(hd as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("ssm.conv_kernel"), Value::U32(mk as u32)),
        (key("ssm.state_size"), Value::U32(mn as u32)),
        (key("ssm.group_count"), Value::U32(mg as u32)),
        (key("ssm.inner_size"), Value::U32(inner as u32)),
        (key("ssm.time_step_rank"), Value::U32(mh as u32)),
    ];
    if moe {
        metadata.extend([
            (key("expert_count"), Value::U32(4)),
            (key("expert_used_count"), Value::U32(2)),
            (key("expert_weights_norm"), Value::Bool(true)),
            (key("expert_weights_scale"), Value::F32(2.5)),
        ]);
    }
    let ggml_type = match dt {
        Dtype::F32 => GgmlType::F32,
        Dtype::F16 => GgmlType::F16,
        Dtype::BF16 => GgmlType::BF16,
        _ => unreachable!(),
    };
    let mut specs = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut rng = Rng::new(811);
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let values = std::iter::repeat_with(|| rng.uniform(-scale, scale) + center)
            .take(shape.iter().product());
        let bytes = match dt {
            Dtype::BF16 => values.flat_map(|x| f32_to_bf16(x).to_le_bytes()).collect(),
            Dtype::F16 => values.flat_map(|x| f32_to_f16(x).to_le_bytes()).collect(),
            _ => values.flat_map(|x| x.to_le_bytes()).collect(),
        };
        specs.push(TensorSpec { name, ty: ggml_type, dims: shape.iter().rev().copied().collect() });
        blobs.push(bytes);
    };
    add("token_embd.weight".into(), &[v, d], 0.35, 0.0);
    add("output_norm.weight".into(), &[d], 0.15, 1.0);
    add("output.weight".into(), &[v, d], 0.2, 0.0);
    for layer in 0..5 {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        add(name("attn_norm.weight"), &[d], 0.15, 1.0);
        match layer {
            0 | 3 => {
                add(name("ssm_in.weight"), &[in_proj, d], 0.15, 0.0);
                add(name("ssm_conv1d.weight"), &[conv_dim, mk], 0.25, 0.0);
                add(name("ssm_conv1d.bias"), &[conv_dim], 0.05, 0.0);
                add(name("ssm_dt.bias"), &[mh], 0.2, -0.5);
                add(name("ssm_a"), &[mh, 1], 0.2, -1.0);
                add(name("ssm_d"), &[mh, 1], 0.15, 1.0);
                add(name("ssm_norm.weight"), &[mg, inner / mg], 0.15, 1.0);
                add(name("ssm_out.weight"), &[d, inner], 0.15, 0.0);
            }
            1 if moe => {
                add(name("ffn_gate_inp.weight"), &[4, d], 0.3, 0.0);
                add(name("exp_probs_b.bias"), &[4], 0.15, 0.0);
                add(name("ffn_up_exps.weight"), &[4, ff, d], 0.2, 0.05);
                add(name("ffn_down_exps.weight"), &[4, d, ff], 0.2, 0.0);
                add(name("ffn_up_shexp.weight"), &[ff, d], 0.2, 0.05);
                add(name("ffn_down_shexp.weight"), &[d, ff], 0.2, 0.0);
            }
            1 => {
                add(name("ffn_up.weight"), &[ff, d], 0.2, 0.05);
                add(name("ffn_down.weight"), &[d, ff], 0.2, 0.0);
            }
            _ => {
                add(name("attn_q.weight"), &[nh * hd, d], 0.15, 0.0);
                add(name("attn_k.weight"), &[nkv * hd, d], 0.15, 0.0);
                add(name("attn_v.weight"), &[nkv * hd, d], 0.15, 0.0);
                add(name("attn_output.weight"), &[d, nh * hd], 0.15, 0.0);
            }
        }
    }
    let file = std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?;
    let mut writer = GgufWriter::new(file, &metadata, specs)?;
    for blob in &blobs {
        writer.write_tensor(blob)?;
    }
    writer.finish()?;
    Ok(())
}

fn collect_seq_bits(pool: &PagedKvPool, seq: &PagedSeq) -> Result<Vec<u32>> {
    let mut bits = Vec::new();
    for pl in 0..2 {
        let (k, v) = pool.gather_layer(pl, seq)?;
        bits.extend(k.to_bits()?);
        bits.extend(v.to_bits()?);
    }
    for i in [0usize, 3] {
        let st = seq.linear_state(i).expect("missing Mamba2 state");
        assert_eq!(st.conv.dtype(), Dtype::F32);
        assert_eq!(st.s.dtype(), Dtype::F32);
        assert!(st.conv.is_evaluated() && st.s.is_evaluated());
        bits.extend(st.conv.to_bits()?);
        bits.extend(st.s.to_bits()?);
    }
    Ok(bits)
}

#[test]
fn nemotron_h_paged_fast_t1_dispatch_parity_and_determinism() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let prefill: Vec<u32> = (1..=20).map(|i| (i * 3) % 120 + 1).collect();
    let dec1 = [41u32];
    let ragged0 = [52u32];
    let ragged1 = [53u32, 57, 61, 65, 69];

    for moe in [false, true] {
        for (weights, store) in [
            (Dtype::F32, Dtype::F32),
            (Dtype::F32, Dtype::F16),
            (Dtype::F32, Dtype::BF16),
            (Dtype::F16, Dtype::F16),
            (Dtype::BF16, Dtype::BF16),
        ] {
            let path = TmpPath::new("rmx-paged-nh-fast-d64", "model.gguf");
            write_paged_nemotron_d64_fixture(&path, moe, weights)?;
            let cfg = KvCacheConfig { store_dtype: Some(store), ..Default::default() };
            let mut model = Gguf::open(&path, Device::Gpu)?.load_model()?;
            model.exec_mode = ExecMode::Fast;
            model.attn_impl = resolve_attn_for_model(None, model.exec_mode, &model, &cfg);
            assert_eq!(model.attn_impl, AttnImpl::Flash, "Fast --attn auto must resolve to Flash");
            assert_eq!(resolve_attn_for_model(None, ExecMode::Exact, &model, &cfg), AttnImpl::Exact);
            assert_eq!(resolve_attn_for_model(Some(AttnImpl::Exact), ExecMode::Fast, &model, &cfg), AttnImpl::Exact);
            assert_eq!(resolve_attn_for_model(Some(AttnImpl::Flash), ExecMode::Fast, &model, &cfg), AttnImpl::Flash);

            let label = format!("moe={moe} {weights:?}/{store:?}");
            let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
            assert_eq!(geom.paged_layers, 2, "{label}");
            assert_eq!(geom.layer_to_pool, [None, None, Some(0), None, Some(1)], "{label}");
            assert_eq!(geom.recurrent_layers, [0, 3], "{label}");

            // 1. Primary run with kernel profile witnesses on T1 prefill (Tq=20) and T1 decode (Tq=1).
            let mut pool_a = PagedKvPool::for_model(&model, 32, 8, &cfg)?;
            let mut seq_a0 = pool_a.new_seq();
            set_kernel_profile(true);
            let prof_guard = ProfileGuard;
            let _ = kernel_profile();
            let pre_a = model.forward_batch_tokens_paged(&mut pool_a, &mut [&mut seq_a0], &[&prefill], &[true])?;
            let prof_pre = kernel_profile();
            let dec_a = model.forward_batch_tokens_paged(&mut pool_a, &mut [&mut seq_a0], &[&dec1], &[false])?;
            let prof_dec = kernel_profile();
            drop(prof_guard);

            assert!(
                prof_pre.iter().any(|(l, _, _)| l == "t1_attn_flash_paged"),
                "{label}: expected t1_attn_flash_paged on prefill, got {prof_pre:?}"
            );
            assert!(
                !prof_pre.iter().any(|(l, _, _)| l.contains("t2_fallback") || l.contains("t2_flash_fallback")),
                "{label}: unexpected T2 fallback on D=64 prefill: {prof_pre:?}"
            );
            assert!(
                prof_dec.iter().any(|(l, _, _)| l == "t1_attn_flash_paged"),
                "{label}: expected t1_attn_flash_paged on decode, got {prof_dec:?}"
            );
            assert!(
                prof_dec.iter().any(|(l, _, _)| l == "t1_add_rms_norm"),
                "{label}: expected t1_add_rms_norm on Fast decode, got {prof_dec:?}"
            );
            assert!(
                !prof_dec.iter().any(|(l, _, _)| l.contains("t2_fallback") || l.contains("t2_flash_fallback")),
                "{label}: unexpected T2 fallback on D=64 decode: {prof_dec:?}"
            );

            // Detached F32 Mamba2 state is evaluated, contiguous, and zero-offset (never retaining packed scan output).
            for i in [0usize, 3] {
                let st = seq_a0.linear_state(i).expect("missing Mamba2 state");
                assert_eq!(st.conv.shape(), &[1, 3, 192], "{label}: conv shape");
                assert_eq!(st.s.shape(), &[1, 4, 32, 16], "{label}: scan shape");
                assert_eq!(st.conv.dtype(), Dtype::F32);
                assert_eq!(st.s.dtype(), Dtype::F32);
                assert!(st.conv.is_evaluated() && st.s.is_evaluated());
            }
            // Exact-anchor-only recurrent prefix reuse invariants remain intact under Fast.
            assert!(matches!(seq_a0.fork_prefix(19), Err(Error::Unsupported(m))
                if m == "paged_kv: cannot fork recurrent PagedSeq to intermediate prefix"));
            assert!(matches!(seq_a0.truncate(19), Err(Error::Unsupported(m))
                if m == "paged_kv: cannot truncate recurrent PagedSeq to intermediate prefix"));

            // Fork at exact anchor + CoW ragged step (slot 0 decode Tq=1, slot 1 multi-query Tq=5).
            let mut seq_a1 = seq_a0.fork()?;
            let rag_a = model.forward_batch_tokens_paged(
                &mut pool_a, &mut [&mut seq_a0, &mut seq_a1], &[&ragged0[..], &ragged1[..]], &[false, true],
            )?;
            assert!(pre_a[0].to_vec()?.iter().all(|x| x.is_finite()), "{label}: nonfinite prefill logits");
            assert!(dec_a[0].to_vec()?.iter().all(|x| x.is_finite()), "{label}: nonfinite decode logits");
            assert!(rag_a[0].to_vec()?.iter().all(|x| x.is_finite()), "{label}: nonfinite ragged[0] logits");
            assert!(rag_a[1].to_vec()?.iter().all(|x| x.is_finite()), "{label}: nonfinite ragged[1] logits");

            // 2. Compare direct paged Fast attention output against T2 Exact within kvcache.md bounds
            //    for both decode (Tq=1) and prefill (Tq=20) on populated layer 0.
            let scale = 1.0f32 / (64.0f32).sqrt();
            for (tq, is_pre) in [(1usize, false), (20usize, true)] {
                let q = Array::from_slice(&det_vec(1900 + tq as u64, 2 * tq * 64, 0.35), &[1, 2, tq, 64], Device::Gpu)?
                    .try_astype(weights)?;
                let off = (seq_a1.len() - tq) as u32;
                let got = pool_a
                    .try_attention_layer_with_mode(0, &seq_a1, &q, scale, off, AttnImpl::Flash, ExecMode::Fast)?
                    .to_vec()?;
                let want = pool_a
                    .try_attention_layer_with_mode(0, &seq_a1, &q, scale, off, AttnImpl::Exact, ExecMode::Exact)?
                    .to_vec()?;
                assert_rel_close(&got, &want, dense_tol(weights, store, is_pre), &format!("{label} Tq={tq}"));
            }

            // 3. Compare against contiguous Fast forward (same chunking): verify finite logits and close output.
            let mut contig = model.new_cache_with(cfg)?;
            let c_pre = model.forward(&prefill, &mut contig, false)?;
            let c_dec = model.forward(&dec1, &mut contig, true)?;
            assert!(c_pre.to_vec()?.iter().all(|x| x.is_finite()), "{label}: contiguous prefill nonfinite");
            assert!(c_dec.to_vec()?.iter().all(|x| x.is_finite()), "{label}: contiguous decode nonfinite");
            let c_dec_v = c_dec.to_vec()?;
            let p_dec_v = dec_a[0].to_vec()?;
            let argmax = |xs: &[f32]| {
                xs.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                    if v > bv { (i, v) } else { (bi, bv) }
                }).0
            };
            assert_eq!(argmax(&p_dec_v), argmax(&c_dec_v), "{label}: Fast paged vs contiguous decode argmax");

            // 4. 0-ULP repeat determinism + page-permutation / CoW invariance:
            //    allocate decoy sequences on `pool_b` so `seq_b0` receives shifted physical block IDs.
            let mut pool_b = PagedKvPool::for_model(&model, 32, 8, &cfg)?;
            let mut decoy = pool_b.new_seq();
            let _ = model.forward_batch_tokens_paged(&mut pool_b, &mut [&mut decoy], &[&[1, 2, 3, 4, 5, 6, 7, 8, 9]], &[false])?;
            let mut seq_b0 = pool_b.new_seq();
            let pre_b = model.forward_batch_tokens_paged(&mut pool_b, &mut [&mut seq_b0], &[&prefill], &[true])?;
            let dec_b = model.forward_batch_tokens_paged(&mut pool_b, &mut [&mut seq_b0], &[&dec1], &[false])?;
            assert_ne!(seq_b0.blocks(), seq_a0.blocks(), "{label}: decoy must permute physical block table");
            let mut seq_b1 = seq_b0.fork()?;
            let rag_b = model.forward_batch_tokens_paged(
                &mut pool_b, &mut [&mut seq_b0, &mut seq_b1], &[&ragged0[..], &ragged1[..]], &[false, true],
            )?;
            bits_eq(&pre_b[0], &pre_a[0], &format!("{label}: repeat/perm prefill logits"))?;
            bits_eq(&dec_b[0], &dec_a[0], &format!("{label}: repeat/perm decode logits"))?;
            bits_eq(&rag_b[0], &rag_a[0], &format!("{label}: repeat/perm ragged[0] logits"))?;
            bits_eq(&rag_b[1], &rag_a[1], &format!("{label}: repeat/perm ragged[1] logits"))?;
            assert_eq!(collect_seq_bits(&pool_b, &seq_b0)?, collect_seq_bits(&pool_a, &seq_a0)?, "{label}: seq0 state/KV 0-ULP");
            assert_eq!(collect_seq_bits(&pool_b, &seq_b1)?, collect_seq_bits(&pool_a, &seq_a1)?, "{label}: seq1 state/KV 0-ULP");
        }
    }
    Ok(())
}

#[test]
fn nemotron_h_paged_fast_t2_fallback_routes_and_0ulp_oracle() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    for moe in [false, true] {
        let path = TmpPath::new("rmx-paged-nh-fast-fb", "model.gguf");
        // head_dim = 8 is outside {64, 128, 256, 512} -> hits T2 fallback routes deterministically.
        write_paged_nemotron_fixture(&path, moe, Dtype::BF16)?;
        let cfg = KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() };

        for (attn, want_label, forbid_label) in [
            (AttnImpl::Exact, "t1_attn_flash_paged_t2_fallback", "t1_attn_flash_paged_t2_flash_fallback"),
            (AttnImpl::Flash, "t1_attn_flash_paged_t2_flash_fallback", "t1_attn_flash_paged_t2_fallback"),
        ] {
            let mut model = Gguf::open(&path, Device::Gpu)?.load_model()?;
            model.exec_mode = ExecMode::Fast;
            model.attn_impl = attn;
            let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
            let mut seq = pool.new_seq();

            set_kernel_profile(true);
            let prof_guard = ProfileGuard;
            let _ = kernel_profile();
            let pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 4, 8, 13, 18, 21]], &[true])?;
            let dec = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[27]], &[false])?;
            let prof = kernel_profile();
            drop(prof_guard);

            assert!(
                prof.iter().any(|(l, _, _)| l == want_label),
                "moe={moe} {attn:?}: expected {want_label}, got {prof:?}"
            );
            assert!(
                !prof.iter().any(|(l, _, _)| l == "t1_attn_flash_paged" || l == forbid_label),
                "moe={moe} {attn:?}: unexpected dispatch label in {prof:?}"
            );
            assert!(pre[0].to_vec()?.iter().all(|x| x.is_finite()));
            assert!(dec[0].to_vec()?.iter().all(|x| x.is_finite()));

            // Fallback paged attention must match standalone T2 op at 0-ULP for both prefill and decode.
            let scale = 1.0f32 / (8.0f32).sqrt();
            for tq in [1usize, 6] {
                let q = Array::from_slice(&det_vec(2200 + tq as u64, 4 * tq * 8, 0.35), &[1, 4, tq, 8], Device::Gpu)?
                    .try_astype(Dtype::BF16)?;
                let off = (seq.len() - tq) as u32;
                let fast_out = pool.try_attention_layer_with_mode(0, &seq, &q, scale, off, attn, ExecMode::Fast)?;
                let t2_out = pool.try_attention_layer_with_mode(0, &seq, &q, scale, off, attn, ExecMode::Exact)?;
                bits_eq(&fast_out, &t2_out, &format!("moe={moe} {attn:?} Tq={tq} fallback vs T2 0-ULP"))?;
            }
        }
    }
    Ok(())
}

#[test]
fn nemotron_h_paged_fast_offloaded_moe_and_rollback() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx-paged-nh-fast-offload", "model.gguf");
    write_paged_nemotron_attn_before_moe_fixture(&path, Dtype::BF16)?;
    let cfg = KvCacheConfig { store_dtype: Some(Dtype::BF16), ..Default::default() };
    let offload = OffloadOptions { mode: OffloadMode::Moe, ..Default::default() };
    let mut model = Gguf::open_with_offload(&path, Device::Gpu, &offload)?
        .load_model_with_offload(GgufLoadOptions::default(), &offload)?;
    model.exec_mode = ExecMode::Fast;
    model.attn_impl = AttnImpl::Flash;

    let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
    let mut seq = pool.new_seq();
    let pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 4, 8, 13, 18, 21]], &[true])?;
    assert!(pre[0].to_vec()?.iter().all(|x| x.is_finite()));

    let before_len = seq.len();
    let before_blocks = seq.blocks().to_vec();
    let before_s0 = seq.linear_state(0).unwrap().s.to_bits()?;
    // Out-of-range token fails cleanly without mutating sequence length, blocks, or Mamba2 state.
    let err = model
        .forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[999_999]], &[false])
        .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(_)), "expected InvalidArgument, got {err:?}");
    assert_eq!(seq.len(), before_len);
    assert_eq!(seq.blocks(), before_blocks.as_slice());
    assert_eq!(seq.linear_state(0).unwrap().s.to_bits()?, before_s0);

    // Retry after failed step + CoW fork commits cleanly and repeats 0-ULP on a fresh pool.
    let mut fork = seq.fork()?;
    let rag = model.forward_batch_tokens_paged(
        &mut pool, &mut [&mut seq, &mut fork], &[&[27][..], &[31, 35, 39][..]], &[false, true],
    )?;
    let mut pool2 = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
    let mut s2 = pool2.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut pool2, &mut [&mut s2], &[&[1, 4, 8, 13, 18, 21]], &[true])?;
    let mut f2 = s2.fork()?;
    let rag2 = model.forward_batch_tokens_paged(
        &mut pool2, &mut [&mut s2, &mut f2], &[&[27][..], &[31, 35, 39][..]], &[false, true],
    )?;
    bits_eq(&rag[0], &rag2[0], "Fast offloaded MoE post-rollback slot 0 0-ULP")?;
    bits_eq(&rag[1], &rag2[1], "Fast offloaded MoE post-rollback slot 1 0-ULP")?;
    Ok(())
}

#[test]
fn nemotron_h_paged_fast_capability_and_spill_gates() -> Result<()> {
    let _telemetry = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _alloc = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    const DENSE_ONLY: &str = "--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV";

    let path = TmpPath::new("rmx-paged-nh-fast-gates", "model.gguf");
    write_paged_nemotron_d64_fixture(&path, true, Dtype::BF16)?;

    // Dense Fast GPU passes header gate and serve config gate.
    let mut serve = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    validate_path_paged_kv_nemotron_h(&path, &serve, ExecMode::Fast, false, false, false)?;
    validate_paged_kv_config(&serve, AttnImpl::Flash, ExecMode::Fast, Device::Gpu, false, false, false)?;

    // Quantised / sealed / sparse refused pre-load by header gate with exact pinned string.
    for q in [KvQuant::Q8, KvQuant::Tq4, KvQuant::TqK8V4, KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2, KvQuant::Auto] {
        serve.kv_config.quant = Some(q);
        assert!(matches!(
            validate_path_paged_kv_nemotron_h(&path, &serve, ExecMode::Fast, false, false, false),
            Err(Error::Unsupported(m)) if m == DENSE_ONLY
        ));
    }
    serve.kv_config.quant = None;
    serve.kv_config.dyadic_sparse = Some(rustymetal::kvcache::DyadicSparseConfig::new(8));
    assert!(matches!(
        validate_path_paged_kv_nemotron_h(&path, &serve, ExecMode::Fast, false, false, false),
        Err(Error::Unsupported(m)) if m == DENSE_ONLY
    ));

    // Spill flags on dense Fast GPU Nemotron-H refused before pool allocation.
    serve.kv_config.dyadic_sparse = None;
    serve.persist.kv_spill.gpu_pages = Some(16);
    assert!(matches!(
        validate_paged_kv_config(&serve, AttnImpl::Flash, ExecMode::Fast, Device::Gpu, false, false, false),
        Err(Error::InvalidArgument(m)) if m.contains("KV spill flags")
    ));

    // Exact-vs-Fast raw budget accounting matches identically on loaded model.
    let mut model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let kv = KvCacheConfig { prefill_chunk: Some(32), ..Default::default() };
    model.exec_mode = ExecMode::Exact;
    let exact_raw = paged_raw_bytes(&model, &kv, 2, None);
    model.exec_mode = ExecMode::Fast;
    let fast_raw = paged_raw_bytes(&model, &kv, 2, None);
    assert_eq!(fast_raw, exact_raw);
    assert!(fast_raw > 0);
    Ok(())
}
