//! Integration parity tests for Slice 0 (`prefill-s0-batch-decode-last-slice`):
//! - `B == 1` `capture_spec_steps = true` slices hidden rows before `norm + lm_head` while
//!   preserving recurrent/PLE `spec_steps`, `qwen4_last_res_hc`, and O(1) `truncate_speculative`.
//! - `B > 1` `!generic_gqa_batch()` fallback (`lfm2`, steered GQA) slices hidden rows per slot
//!   before `norm + lm_head` across `[false, false]` and mixed `[true, false]` / `[false, true]`
//!   while keeping `[true, true]` untouched and preserving all pinned error strings.

use super::{ALLOC_GATE, TmpPath, det_vec, tiny_gqa_model, write_tiny_qwen4_gguf};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::steer::{PositionTarget, ResidualSteer};
use rustymetal::{Array, Device, Error, ExecMode, Result};
use std::path::Path;

/// Extract the expected selected rows from a full `[sum(m_s), vocab]` logits tensor.
fn slice_expected(full: &Array, slot_tokens: &[&[u32]], all_rows: &[bool]) -> Result<Array> {
    let mut parts = Vec::with_capacity(slot_tokens.len());
    let mut cur = 0usize;
    for (&toks, &keep_all) in slot_tokens.iter().zip(all_rows) {
        let m = toks.len();
        if keep_all || m == 1 {
            parts.push(full.try_slice(0, cur, cur + m)?);
        } else {
            parts.push(full.try_slice(0, cur + m - 1, cur + m)?);
        }
        cur += m;
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)
}

/// Write a tiny synthetic dense `lfm2` GGUF (`C A C A` layers, `D=32, V=64`) that routes through
/// the `!generic_gqa_batch()` per-slot fallback in `forward_batch_tokens_selected`.
fn write_tiny_lfm2_gguf(path: &Path) -> Result<()> {
    let (d, nh, nkv, hd, k_conv, ff, v) = (32usize, 4usize, 2usize, 8usize, 3usize, 48usize, 64usize);
    let layers = "CACA";
    let k = |s: &str| format!("lfm2.{s}");
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("lfm2".into())),
        (k("block_count"), Value::U32(layers.len() as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(ff as u32)),
        (k("attention.head_count"), Value::U32(nh as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(10000.0)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("vocab_size"), Value::U32(v as u32)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 0x4c46_4d32_0001u64;
    let mut push = |name: String, shape: &[usize], scale: f32, offset: f32| {
        seed += 1;
        let vals: Vec<f32> = det_vec(seed, shape.iter().product(), scale).into_iter().map(|x| x + offset).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        entries.push((TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() }, bytes));
    };
    push("token_embd.weight".into(), &[v, d], 0.5, 0.0);
    push("token_embd_norm.weight".into(), &[d], 0.2, 1.0);
    push("output.weight".into(), &[v, d], 0.4, 0.0);
    for (i, ch) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        push(p("attn_norm.weight"), &[d], 0.2, 1.0);
        push(p("ffn_norm.weight"), &[d], 0.2, 1.0);
        if ch == 'C' {
            push(p("shortconv.in_proj.weight"), &[3 * d, d], 0.35, 0.0);
            push(p("shortconv.conv.weight"), &[d, k_conv], 0.5, 0.0);
            push(p("shortconv.out_proj.weight"), &[d, d], 0.3, 0.0);
        } else {
            push(p("attn_q.weight"), &[nh * hd, d], 0.35, 0.0);
            push(p("attn_k.weight"), &[nkv * hd, d], 0.35, 0.0);
            push(p("attn_v.weight"), &[nkv * hd, d], 0.35, 0.0);
            push(p("attn_output.weight"), &[d, nh * hd], 0.3, 0.0);
            push(p("attn_q_norm.weight"), &[hd], 0.2, 1.0);
            push(p("attn_k_norm.weight"), &[hd], 0.2, 1.0);
        }
        push(p("ffn_gate.weight"), &[ff, d], 0.35, 0.0);
        push(p("ffn_up.weight"), &[ff, d], 0.35, 0.0);
        push(p("ffn_down.weight"), &[d, ff], 0.35, 0.0);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?;
    let mut w = GgufWriter::new(file, &md, specs)?;
    for (_, bytes) in &entries {
        w.write_tensor(bytes)?;
    }
    w.finish()?;
    Ok(())
}

/// `B == 1` with `capture_spec_steps = true` on hybrid Qwen4 (GDN + QSA + MoE + PLE):
/// - `all_rows_per_slot = [false]` produces `0-ULP` identical last-row logits to full
///   `forward_batch_tokens(..., true)` + slice on GPU and CPU.
/// - `qwen4_last_res_hc` still captures all `T` rows (`0-ULP` identical) for MTP drafting.
/// - `truncate_speculative` O(1) recurrent + PLE rewind after `last_only = true` matches
///   full-sequence rewind `0-ULP` on follow-up steps.
/// - `all_rows_per_slot = [true]` keeps all `T` rows untouched (`0-ULP`).
/// - `ExecMode::Fast` on GPU matches `forward_batch_tokens(..., true)` within `T1` tolerance.
#[test]
fn b1_qwen4_speculative_last_slice_and_truncate_0ulp_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rustymetal-qwen4", "b1-spec-last-slice.gguf");
    write_tiny_qwen4_gguf(&path)?;

    let prompt: &[u32] = &[2, 3, 7, 11, 13];
    let step1: &[u32] = &[15, 21, 3, 27];
    let step2: &[u32] = &[22, 24];

    for dev in [Device::Gpu, Device::Cpu] {
        let model = Gguf::open(&path, dev)?.load_model()?;
        let mut c_full = model.new_cache();
        let mut c_sel = model.new_cache();
        let mut c_all = model.new_cache();
        for ca in [&mut c_full, &mut c_sel, &mut c_all] {
            let _ = model.forward(prompt, ca, true)?.to_bits()?;
            rustymetal::qwen4::set_capture_res_hc_for_tests(ca, true);
        }
        let base_len = c_sel.len();

        let full = model.forward_batch_tokens(&[step1], &mut [&mut c_full], true)?;
        let sel = model.forward_batch_tokens_selected(&[step1], &mut [&mut c_sel], true, &[false])?;
        let all = model.forward_batch_tokens_selected(&[step1], &mut [&mut c_all], true, &[true])?;

        assert_eq!(sel.shape(), &[1, 64]);
        assert_eq!(all.shape(), &[step1.len(), 64]);
        assert_eq!(sel.to_bits()?, full.try_slice(0, step1.len() - 1, step1.len())?.to_bits()?, "B==1 spec last_only != full last row on {dev:?}");
        assert_eq!(all.to_bits()?, full.to_bits()?, "B==1 spec all_rows=[true] != full on {dev:?}");

        let hc_full = rustymetal::qwen4::take_last_res_hc_for_tests(&mut c_full)
            .ok_or_else(|| Error::Internal("missing full qwen4_last_res_hc".into()))?;
        let hc_sel = rustymetal::qwen4::take_last_res_hc_for_tests(&mut c_sel)
            .ok_or_else(|| Error::Internal("missing selected qwen4_last_res_hc".into()))?;
        assert_eq!(hc_sel.shape(), hc_full.shape());
        assert_eq!(hc_sel.to_bits()?, hc_full.to_bits()?, "B==1 spec res_hc mismatch on {dev:?}");

        // O(1) speculative rewind after `last_only = true` must restore identical GDN + PLE state.
        c_full.truncate_speculative(base_len + 2)?;
        c_sel.truncate_speculative(base_len + 2)?;
        let next_full = model.forward_batch_tokens(&[step2], &mut [&mut c_full], true)?;
        let next_sel = model.forward_batch_tokens_selected(&[step2], &mut [&mut c_sel], true, &[false])?;
        assert_eq!(next_sel.shape(), &[1, 64]);
        assert_eq!(
            next_sel.to_bits()?,
            next_full.try_slice(0, step2.len() - 1, step2.len())?.to_bits()?,
            "B==1 post-truncate_speculative mismatch on {dev:?}"
        );
    }

    // ExecMode::Fast on GPU: `last_only = true` matches full `forward_batch_tokens` + slice
    // before and after `truncate_speculative` within T1 tolerance.
    let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
    m_fast.exec_mode = ExecMode::Fast;
    let mut cf_full = m_fast.new_cache();
    let mut cf_sel = m_fast.new_cache();
    let _ = m_fast.forward(prompt, &mut cf_full, true)?.to_bits()?;
    let _ = m_fast.forward(prompt, &mut cf_sel, true)?.to_bits()?;
    let base_len = cf_sel.len();
    let lf_full = m_fast.forward_batch_tokens(&[step1], &mut [&mut cf_full], true)?.try_slice(0, step1.len() - 1, step1.len())?.to_vec()?;
    let lf_sel = m_fast.forward_batch_tokens_selected(&[step1], &mut [&mut cf_sel], true, &[false])?.to_vec()?;
    let max_d1 = reference::check::max_abs_diff(&lf_full, &lf_sel);
    assert!(max_d1 < 1e-2, "Qwen4 B==1 Fast spec last_only max_d={max_d1}");

    cf_full.truncate_speculative(base_len + 2)?;
    cf_sel.truncate_speculative(base_len + 2)?;
    let nf_full = m_fast.forward_batch_tokens(&[step2], &mut [&mut cf_full], true)?.try_slice(0, step2.len() - 1, step2.len())?.to_vec()?;
    let nf_sel = m_fast.forward_batch_tokens_selected(&[step2], &mut [&mut cf_sel], true, &[false])?.to_vec()?;
    let max_d2 = reference::check::max_abs_diff(&nf_full, &nf_sel);
    assert!(max_d2 < 1e-2, "Qwen4 B==1 Fast post-truncate max_d={max_d2}");
    Ok(())
}

/// `B > 1` on `!generic_gqa_batch()` (steered GQA) across both `capture_spec_steps = false`
/// and `capture_spec_steps = true` (including `truncate_speculative` rewind), `[false, false]`,
/// mixed `[true, false]` / `[false, true]`, `[true, true]`, and `B = 3` with an `m == 1` slot:
/// `0-ULP` on GPU & CPU under `ExecMode::Exact` and `T1` parity under `ExecMode::Fast`.
#[test]
fn b_gt_1_steered_gqa_fallback_last_slice_0ulp_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let prompts: [&[u32]; 3] = [&[1, 5], &[2, 3, 7, 11], &[4, 6, 8]];
    let spans2: [&[u32]; 2] = [&[10, 12, 14, 16], &[20, 22, 24]];
    let spans3: [&[u32]; 3] = [&[30, 32, 34], &[40], &[50, 52, 54, 56]];

    for dev in [Device::Gpu, Device::Cpu] {
        let mut model = tiny_gqa_model(dev)?;
        let dir = Array::from_slice(&det_vec(901, 64, 0.2), &[64], dev)?;
        model.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 0.5)?);
        assert!(!model.supports_batch_decode(), "steering must route through !generic_gqa_batch()");

        for capture in [false, true] {
            for flags in [[false, false], [true, false], [false, true], [true, true]] {
                let mut cf = [model.new_cache(), model.new_cache()];
                let mut cs = [model.new_cache(), model.new_cache()];
                for s in 0..2 {
                    let _ = model.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
                    let _ = model.forward(prompts[s], &mut cs[s], true)?.to_bits()?;
                }
                let base0 = cs[0].len();
                let mut rf: Vec<_> = cf.iter_mut().collect();
                let mut rs: Vec<_> = cs.iter_mut().collect();
                let full = model.forward_batch_tokens(&spans2, &mut rf, capture)?;
                let got = model.forward_batch_tokens_selected(&spans2, &mut rs, capture, &flags)?;
                let want = slice_expected(&full, &spans2, &flags)?;
                assert_eq!(got.shape(), want.shape(), "shape mismatch capture={capture} flags={flags:?} dev={dev:?}");
                assert_eq!(got.to_bits()?, want.to_bits()?, "0-ULP mismatch capture={capture} flags={flags:?} dev={dev:?}");

                if capture && flags == [false, false] {
                    cf[0].truncate_speculative(base0 + 2)?;
                    cs[0].truncate_speculative(base0 + 2)?;
                    let follow: [&[u32]; 2] = [&[61, 63], &[71]];
                    let mut rf2: Vec<_> = cf.iter_mut().collect();
                    let mut rs2: Vec<_> = cs.iter_mut().collect();
                    let f2 = model.forward_batch_tokens(&follow, &mut rf2, true)?;
                    let g2 = model.forward_batch_tokens_selected(&follow, &mut rs2, true, &[false, false])?;
                    let w2 = slice_expected(&f2, &follow, &[false, false])?;
                    assert_eq!(g2.to_bits()?, w2.to_bits()?, "post-truncate mismatch on {dev:?}");
                }
            }
        }

        // B = 3 ragged [3, 1, 4] with mixed [false, false, true].
        let flags3 = [false, false, true];
        let mut cf = [model.new_cache(), model.new_cache(), model.new_cache()];
        let mut cs = [model.new_cache(), model.new_cache(), model.new_cache()];
        for s in 0..3 {
            let _ = model.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
            let _ = model.forward(prompts[s], &mut cs[s], true)?.to_bits()?;
        }
        let mut rf: Vec<_> = cf.iter_mut().collect();
        let mut rs: Vec<_> = cs.iter_mut().collect();
        let full3 = model.forward_batch_tokens(&spans3, &mut rf, false)?;
        let got3 = model.forward_batch_tokens_selected(&spans3, &mut rs, false, &flags3)?;
        let want3 = slice_expected(&full3, &spans3, &flags3)?;
        assert_eq!(got3.shape(), &[6, 80]);
        assert_eq!(got3.to_bits()?, want3.to_bits()?, "B=3 mixed 0-ULP mismatch on {dev:?}");
    }

    // ExecMode::Fast on GPU.
    let mut m_fast = tiny_gqa_model(Device::Gpu)?;
    let dir = Array::from_slice(&det_vec(901, 64, 0.2), &[64], Device::Gpu)?;
    m_fast.steer = Some(ResidualSteer::add_direction(0, PositionTarget::All, dir, 0.5)?);
    m_fast.exec_mode = ExecMode::Fast;
    for flags in [[false, false], [true, false]] {
        let mut cf = [m_fast.new_cache(), m_fast.new_cache()];
        let mut cs = [m_fast.new_cache(), m_fast.new_cache()];
        for s in 0..2 {
            let _ = m_fast.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
            let _ = m_fast.forward(prompts[s], &mut cs[s], true)?.to_bits()?;
        }
        let mut rf: Vec<_> = cf.iter_mut().collect();
        let mut rs: Vec<_> = cs.iter_mut().collect();
        let full = m_fast.forward_batch_tokens(&spans2, &mut rf, false)?;
        let want = slice_expected(&full, &spans2, &flags)?.to_vec()?;
        let got = m_fast.forward_batch_tokens_selected(&spans2, &mut rs, false, &flags)?.to_vec()?;
        let max_d = reference::check::max_abs_diff(&want, &got);
        assert!(max_d < 1e-2, "steered Fast flags={flags:?} max_d={max_d}");
    }
    Ok(())
}

/// `B > 1` on non-`generic_gqa_batch` `lfm2` (`self.nemotron_h.is_some()`):
/// - `all_rows_per_slot = [false, false]`, `[true, false]`, `[false, true]`, `[true, true]`
///   match `forward_batch_tokens` + slice `0-ULP` on GPU & CPU (`Exact`) and within `T1`
///   tolerance on GPU (`Fast`).
/// - `capture_spec_steps = true` (`B == 1` and `B == 2`) preserves the verbatim pinned
///   `Error::Unsupported` refusal and leaves caches untouched.
#[test]
fn b_gt_1_lfm2_fallback_last_slice_0ulp_fast_and_spec_refusal() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rustymetal-lfm2", "batch-last-slice.gguf");
    write_tiny_lfm2_gguf(&path)?;

    let prompts: [&[u32]; 2] = [&[1, 5], &[2, 3, 7, 11]];
    let spans: [&[u32]; 2] = [&[10, 12, 14, 16], &[20, 22, 24]];

    for dev in [Device::Gpu, Device::Cpu] {
        let model = Gguf::open(&path, dev)?.load_model()?;
        assert!(!model.supports_batch_decode(), "LFM2 must use !generic_gqa_batch() fallback");

        for flags in [[false, false], [true, false], [false, true], [true, true]] {
            let mut cf = [model.new_cache(), model.new_cache()];
            let mut cs = [model.new_cache(), model.new_cache()];
            for s in 0..2 {
                let _ = model.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
                let _ = model.forward(prompts[s], &mut cs[s], true)?.to_bits()?;
            }
            let mut rf: Vec<_> = cf.iter_mut().collect();
            let mut rs: Vec<_> = cs.iter_mut().collect();
            let full = model.forward_batch_tokens(&spans, &mut rf, false)?;
            let got = model.forward_batch_tokens_selected(&spans, &mut rs, false, &flags)?;
            let want = slice_expected(&full, &spans, &flags)?;
            assert_eq!(got.shape(), want.shape(), "LFM2 shape mismatch flags={flags:?} on {dev:?}");
            assert_eq!(got.to_bits()?, want.to_bits()?, "LFM2 0-ULP mismatch flags={flags:?} on {dev:?}");
        }

        // Pinned speculative refusal on B == 1 and B == 2, leaving caches untouched.
        let mut c0 = model.new_cache();
        let mut c1 = model.new_cache();
        let _ = model.forward(prompts[0], &mut c0, true)?.to_bits()?;
        let _ = model.forward(prompts[1], &mut c1, true)?.to_bits()?;
        let (len0, len1) = (c0.len(), c1.len());
        let expected_err = "speculative verification is not supported on LFM2 models (no per-step recurrent state snapshots)";

        let err1 = match model.forward_batch_tokens_selected(&[spans[0]], &mut [&mut c0], true, &[false]) {
            Err(Error::Unsupported(msg)) => msg,
            other => return Err(Error::Internal(format!("expected Unsupported on B==1, got {other:?}"))),
        };
        assert_eq!(err1, expected_err);
        assert_eq!(c0.len(), len0);

        let err2 = match model.forward_batch_tokens_selected(&spans, &mut [&mut c0, &mut c1], true, &[false, false]) {
            Err(Error::Unsupported(msg)) => msg,
            other => return Err(Error::Internal(format!("expected Unsupported on B==2, got {other:?}"))),
        };
        assert_eq!(err2, expected_err);
        assert_eq!((c0.len(), c1.len()), (len0, len1));
    }

    // ExecMode::Fast on GPU.
    let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
    m_fast.exec_mode = ExecMode::Fast;
    for flags in [[false, false], [true, false]] {
        let mut cf = [m_fast.new_cache(), m_fast.new_cache()];
        let mut cs = [m_fast.new_cache(), m_fast.new_cache()];
        for s in 0..2 {
            let _ = m_fast.forward(prompts[s], &mut cf[s], true)?.to_bits()?;
            let _ = m_fast.forward(prompts[s], &mut cs[s], true)?.to_bits()?;
        }
        let mut rf: Vec<_> = cf.iter_mut().collect();
        let mut rs: Vec<_> = cs.iter_mut().collect();
        let full = m_fast.forward_batch_tokens(&spans, &mut rf, false)?;
        let want = slice_expected(&full, &spans, &flags)?.to_vec()?;
        let got = m_fast.forward_batch_tokens_selected(&spans, &mut rs, false, &flags)?.to_vec()?;
        let max_d = reference::check::max_abs_diff(&want, &got);
        assert!(max_d < 1e-2, "LFM2 Fast flags={flags:?} max_d={max_d}");
    }
    Ok(())
}
