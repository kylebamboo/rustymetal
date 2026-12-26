use super::super::super::{KvCache, KvCacheConfig, KvPlane, KvQuant};
use super::{ERR_SEALED_REWIND, ERR_SEALED_VERIFY, SEALED_VERIFY_MAX_ROWS};
use crate::nn::{Config, LlamaModel, Weights};
use crate::{Array, Device, Dtype, Error, ExecMode, Result};
use reference::tq4::{SEAL_ROWS, SINK_ROWS};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

fn sealed_modes() -> [KvQuant; 3] {
    [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2]
}

fn sealed_cursor(c: &KvCache) -> (usize, usize) {
    let Some((KvPlane::Sealed(k), _)) = &c.layers[0] else {
        panic!("missing sealed plane");
    };
    (k.sealed_len, k.tail_len)
}

fn tiny_sealed_model(dev: Device) -> Result<LlamaModel> {
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 1usize, 1usize, 64usize, 128usize, 96usize, 1usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":10000.0,"tie_word_embeddings":false}}"#
    );
    let config = Config::from_json(&crate::json::parse(&cfg)?)?;
    let mut seed = 0x5EED_5EA1_ED00_0001u64;
    let mut next = || -> f32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as f32 / u64::MAX as f32) * 2.0 - 1.0) * 0.2
    };
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize], center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + next()).collect();
        wts.insert(name, Array::from_slice(&v, shape, dev)?.try_astype(Dtype::BF16)?);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), &[vocab, d], 0.0)?;
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        add(format!("{p}.input_layernorm.weight"), &[d], 1.0)?;
        add(format!("{p}.self_attn.q_proj.weight"), &[h * hd, d], 0.0)?;
        add(format!("{p}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.0)?;
        add(format!("{p}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.0)?;
        add(format!("{p}.self_attn.o_proj.weight"), &[d, h * hd], 0.0)?;
        add(format!("{p}.self_attn.q_norm.weight"), &[hd], 1.0)?;
        add(format!("{p}.self_attn.k_norm.weight"), &[hd], 1.0)?;
        add(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0)?;
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d], 0.0)?;
        add(format!("{p}.mlp.up_proj.weight"), &[f, d], 0.0)?;
        add(format!("{p}.mlp.down_proj.weight"), &[d, f], 0.0)?;
    }
    add("model.norm.weight".into(), &[d], 1.0)?;
    add("lm_head.weight".into(), &[vocab, d], 0.0)?;
    let mut model = LlamaModel::from_weights(config, &Weights::from_parts(wts, HashMap::new()), dev)?;
    model.exec_mode = ExecMode::Exact;
    Ok(model)
}

fn new_sealed_cache(model: &LlamaModel, mode: KvQuant) -> Result<KvCache> {
    model.new_cache_with(KvCacheConfig {
        quant: Some(mode),
        ..Default::default()
    })
}

fn prefill_tokens(len: usize, base: u32) -> Vec<u32> {
    (0..len).map(|i| (base + (i as u32 * 7)) % 96).collect()
}

fn unspeculated_steps(model: &LlamaModel, cache: &mut KvCache, toks: &[u32]) -> Result<Vec<u32>> {
    let mut all_bits = Vec::new();
    for &t in toks {
        let row = model.forward(&[t], cache, true)?;
        let mut roots = cache.arrays();
        roots.push(&row);
        crate::eval(&roots)?;
        all_bits.extend(row.to_bits()?);
    }
    Ok(all_bits)
}

#[test]
fn sealed_batch_verify_boundary_reject_and_accept_zero_ulp() -> Result<()> {
    let model = tiny_sealed_model(Device::Cpu)?;
    let prefix_len = SINK_ROWS + SEAL_ROWS + 55; // 135 => logical_tail_len == 55
    let prefix0 = prefill_tokens(prefix_len, 3);
    let prefix1 = prefill_tokens(prefix_len, 19);
    // 1 sampled + 10 draft tokens = 11 rows; 55 + 11 = 66 >= 64 crosses seal boundary.
    let verify0: Vec<u32> = (0..11).map(|i| (11 + i * 3) % 96).collect();
    let verify1: Vec<u32> = (0..11).map(|i| (29 + i * 5) % 96).collect();
    let next0 = 41u32;
    let next1 = 53u32;

    for mode in sealed_modes() {
        // Non-vacuity: unguarded forward across the 64-token seal boundary eagerly seals and fails rewind.
        let mut unguarded = new_sealed_cache(&model, mode)?;
        let p = model.forward(&prefix0, &mut unguarded, true)?;
        let mut roots = unguarded.arrays();
        roots.push(&p);
        crate::eval(&roots)?;
        assert_eq!(sealed_cursor(&unguarded), (SEAL_ROWS, 55));
        let u = model.forward(&verify0, &mut unguarded, false)?;
        let mut roots = unguarded.arrays();
        roots.push(&u);
        crate::eval(&roots)?;
        assert!(
            matches!(unguarded.truncate_stateless(prefix_len + 1), Err(Error::Unsupported(ref msg)) if msg == ERR_SEALED_REWIND),
            "unguarded verify across 64-token boundary must fail with ERR_SEALED_REWIND for {mode:?}"
        );

        // Guarded batched speculative verify: slot 0 rejects at stop_idx=0, slot 1 accepts all 10.
        let mut c0 = new_sealed_cache(&model, mode)?;
        let mut c1 = new_sealed_cache(&model, mode)?;
        let mut spec1 = new_sealed_cache(&model, mode)?;
        let mut ref0 = new_sealed_cache(&model, mode)?;
        let mut ref1 = new_sealed_cache(&model, mode)?;
        for (c, pfx) in [
            (&mut c0, &prefix0),
            (&mut c1, &prefix1),
            (&mut spec1, &prefix1),
            (&mut ref0, &prefix0),
            (&mut ref1, &prefix1),
        ] {
            let out = model.forward(pfx, c, true)?;
            let mut roots = c.arrays();
            roots.push(&out);
            crate::eval(&roots)?;
        }

        let slices = [verify0.as_slice(), verify1.as_slice()];
        let verify_rows = [verify0.len(), verify1.len()];
        let logits = {
            let mut caches = [&mut c0, &mut c1];
            KvCache::try_with_sealed_verify_batch(&mut caches, &verify_rows, |caches| {
                assert!(caches[0].in_spec_verify && caches[1].in_spec_verify);
                model.forward_batch_tokens_selected(&slices, caches, true, &[true, true])
            })?
        };
        assert!(!c0.in_spec_verify && !c1.in_spec_verify);
        let mut roots = c0.arrays();
        roots.extend(c1.arrays());
        roots.push(&logits);
        crate::eval(&roots)?;

        // Slot 0 rejects at stop_idx = 0 -> keep = 135 + 1 = 136 (no ERR_SEALED_REWIND).
        assert_eq!(sealed_cursor(&c0), (SEAL_ROWS, 66));
        c0.truncate_speculative_no_eval(prefix_len + 1)?;
        crate::eval(&c0.arrays())?;
        assert_eq!(c0.len(), prefix_len + 1);
        assert_eq!(sealed_cursor(&c0), (SEAL_ROWS, 56));

        // Slot 1 accepts all 10 drafts.
        c1.clear_speculative();
        assert_eq!(c1.len(), prefix_len + 11);
        assert_eq!(sealed_cursor(&c1), (SEAL_ROWS, 66));

        // 0-ULP parity on slot 0 (verify row 0 + subsequent token after rewind vs unspeculated).
        let ref0_row0 = unspeculated_steps(&model, &mut ref0, &verify0[..1])?;
        assert_eq!(logits.try_slice(0, 0, 1)?.to_bits()?, ref0_row0, "{mode:?} slot0 row0");
        let c0_next = unspeculated_steps(&model, &mut c0, &[next0])?;
        let ref0_next = unspeculated_steps(&model, &mut ref0, &[next0])?;
        assert_eq!(c0_next, ref0_next, "{mode:?} slot0 post-rewind next token");

        // 0-ULP parity on slot 1:
        // - all 11 rows match single-slot `forward_speculative` bit-for-bit;
        // - rows 0..8 (before the 64-token seal boundary at len=144) match unspeculated 1-token decode;
        // - post-accept next token (once committed block 80..144 seals) matches unspeculated 0-ULP.
        let spec1_all = spec1.forward_speculative(&model, &verify1)?;
        let mut roots = spec1.arrays();
        roots.push(&spec1_all);
        crate::eval(&roots)?;
        assert_eq!(logits.try_slice(0, 11, 22)?.to_bits()?, spec1_all.to_bits()?, "{mode:?} slot1 vs single-slot spec");

        let ref1_pre_seal = unspeculated_steps(&model, &mut ref1, &verify1[..8])?;
        assert_eq!(logits.try_slice(0, 11, 19)?.to_bits()?, ref1_pre_seal, "{mode:?} slot1 pre-seal rows");
        let _ = unspeculated_steps(&model, &mut ref1, &verify1[8..])?;
        let c1_next = unspeculated_steps(&model, &mut c1, &[next1])?;
        let ref1_next = unspeculated_steps(&model, &mut ref1, &[next1])?;
        assert_eq!(c1_next, ref1_next, "{mode:?} slot1 post-accept next token");
        assert_eq!(sealed_cursor(&c1), (2 * SEAL_ROWS, 3));
    }
    Ok(())
}

#[test]
fn sealed_batch_verify_consecutive_steps_cross_64_committed_tokens() -> Result<()> {
    let model = tiny_sealed_model(Device::Cpu)?;
    let prefix_len = SINK_ROWS + SEAL_ROWS + 55; // 135 => tail_len = 55
    let prefix = prefill_tokens(prefix_len, 5);
    let step1: Vec<u32> = (0..11).map(|i| (7 + i * 2) % 96).collect();
    let step2: Vec<u32> = (0..11).map(|i| (33 + i * 3) % 96).collect();
    let tail_tok = 77u32;

    for mode in sealed_modes() {
        let mut c = new_sealed_cache(&model, mode)?;
        let mut r = new_sealed_cache(&model, mode)?;
        for cache in [&mut c, &mut r] {
            let out = model.forward(&prefix, cache, true)?;
            let mut roots = cache.arrays();
            roots.push(&out);
            crate::eval(&roots)?;
        }

        // Step 1: verify 11 rows, accept 9 drafts (keep = 135 + 1 + 9 = 145 => tail_len = 65 >= 64).
        let out1 = {
            let mut caches = [&mut c];
            KvCache::try_with_sealed_verify_batch(&mut caches, &[step1.len()], |caches| {
                model.forward_batch_tokens_selected(&[step1.as_slice()], caches, true, &[true])
            })?
        };
        assert!(!c.in_spec_verify);
        let mut roots = c.arrays();
        roots.push(&out1);
        crate::eval(&roots)?;
        c.truncate_speculative_no_eval(prefix_len + 10)?;
        crate::eval(&c.arrays())?;
        assert_eq!(c.len(), prefix_len + 10);
        assert_eq!(sealed_cursor(&c), (SEAL_ROWS, 65));

        // Step 2: immediately verify another 11 rows; enter_sealed_verify must seal the committed
        // 64-token prefix before buffering the next draft.
        let out2 = {
            let mut caches = [&mut c];
            KvCache::try_with_sealed_verify_batch(&mut caches, &[step2.len()], |caches| {
                assert!(caches[0].in_spec_verify);
                assert_eq!(sealed_cursor(caches[0]), (2 * SEAL_ROWS, 1));
                model.forward_batch_tokens_selected(&[step2.as_slice()], caches, true, &[true])
            })?
        };
        assert!(!c.in_spec_verify);
        let mut roots = c.arrays();
        roots.push(&out2);
        crate::eval(&roots)?;
        // Reject step 2 at stop_idx = 0 (keep = 145 + 1 = 146).
        c.truncate_speculative_no_eval(prefix_len + 11)?;
        crate::eval(&c.arrays())?;
        assert_eq!(sealed_cursor(&c), (2 * SEAL_ROWS, 2));

        // 0-ULP comparison against unspeculated single-token decode:
        // - step1 pre-seal rows (0..8) match unspeculated 0-ULP;
        // - step2 row 0 (immediately after `enter_sealed_verify` normalizes the committed 64-row block)
        //   and post-rewind `tail_tok` match unspeculated 0-ULP, proving bit-exact seal normalization.
        let ref_step1_pre = unspeculated_steps(&model, &mut r, &step1[..8])?;
        assert_eq!(out1.try_slice(0, 0, 8)?.to_bits()?, ref_step1_pre, "{mode:?} step1 pre-seal");
        let _ = unspeculated_steps(&model, &mut r, &step1[8..10])?;
        let ref_step2_row0 = unspeculated_steps(&model, &mut r, &step2[..1])?;
        assert_eq!(out2.try_slice(0, 0, 1)?.to_bits()?, ref_step2_row0, "{mode:?} step2 row0");
        let c_tail = unspeculated_steps(&model, &mut c, &[tail_tok])?;
        let r_tail = unspeculated_steps(&model, &mut r, &[tail_tok])?;
        assert_eq!(c_tail, r_tail, "{mode:?} post-consecutive-step token");
    }
    Ok(())
}

#[test]
fn sealed_verify_cleanup_on_error_unwind_and_draft_cap() -> Result<()> {
    let model = tiny_sealed_model(Device::Cpu)?;
    for mode in sealed_modes() {
        let c = new_sealed_cache(&model, mode)?;
        assert_eq!(c.max_sealed_verify_draft(), Some(SEALED_VERIFY_MAX_ROWS - 1));
        assert_eq!(c.max_sealed_verify_draft(), Some(15));
    }
    for unsealed in [None, Some(KvQuant::Q8), Some(KvQuant::Q4), Some(KvQuant::Tq4)] {
        let c = KvCache::new(1, KvCacheConfig { quant: unsealed, ..Default::default() });
        assert_eq!(c.max_sealed_verify_draft(), None);
    }

    let mut c0 = new_sealed_cache(&model, KvQuant::SealedTq4)?;
    let mut c1 = new_sealed_cache(&model, KvQuant::TqK4V2)?;

    // Single-cache rows > 16 fails with verbatim ERR_SEALED_VERIFY and leaves in_spec_verify = false.
    let err = c0.with_sealed_verify(17, |_| Ok(()));
    assert!(matches!(err, Err(Error::Unsupported(ref s)) if s == ERR_SEALED_VERIFY));
    assert!(!c0.in_spec_verify);

    // Single-cache error cleanup.
    let err: Result<()> = c0.with_sealed_verify(4, |c| {
        assert!(c.in_spec_verify);
        Err(Error::Internal("simulated verify error".into()))
    });
    assert!(err.is_err());
    assert!(!c0.in_spec_verify);

    // Single-cache panic/unwind cleanup.
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = c0.with_sealed_verify(4, |c| -> Result<()> {
            assert!(c.in_spec_verify);
            panic!("simulated verify panic");
        });
    }));
    assert!(panicked.is_err());
    assert!(!c0.in_spec_verify);

    // Batch length mismatch error.
    let mismatch = {
        let mut caches = [&mut c0, &mut c1];
        KvCache::try_with_sealed_verify_batch(&mut caches, &[4], |_| Ok(()))
    };
    assert!(matches!(mismatch, Err(Error::InvalidArgument(_))));
    assert!(!c0.in_spec_verify && !c1.in_spec_verify);

    // Batch rows > 16 on second slot fails cleanly with verbatim ERR_SEALED_VERIFY and resets both.
    let too_many = {
        let mut caches = [&mut c0, &mut c1];
        KvCache::try_with_sealed_verify_batch(&mut caches, &[11, 17], |_| Ok(()))
    };
    assert!(matches!(too_many, Err(Error::Unsupported(ref s)) if s == ERR_SEALED_VERIFY));
    assert!(!c0.in_spec_verify && !c1.in_spec_verify);

    // Batch closure error resets in_spec_verify on every slot; verify_rows == 0 slot stays unarmed.
    let batch_err: Result<()> = {
        let mut caches = [&mut c0, &mut c1];
        KvCache::try_with_sealed_verify_batch(&mut caches, &[8, 0], |caches| {
            assert!(caches[0].in_spec_verify);
            assert!(!caches[1].in_spec_verify);
            Err(Error::Internal("simulated batch error".into()))
        })
    };
    assert!(batch_err.is_err());
    assert!(!c0.in_spec_verify && !c1.in_spec_verify);

    // Batch closure panic/unwind resets in_spec_verify on every slot.
    let batch_panic = catch_unwind(AssertUnwindSafe(|| {
        let mut caches = [&mut c0, &mut c1];
        let _ = KvCache::try_with_sealed_verify_batch(&mut caches, &[8, 12], |caches| -> Result<()> {
            assert!(caches[0].in_spec_verify && caches[1].in_spec_verify);
            panic!("simulated batch panic");
        });
    }));
    assert!(batch_panic.is_err());
    assert!(!c0.in_spec_verify && !c1.in_spec_verify);

    // Unsealed batch fast-path: skips sealed-verify guards and never arms `in_spec_verify`.
    let mut u0 = KvCache::new(1, KvCacheConfig::default());
    let mut u1 = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() });
    let ran = {
        let mut caches = [&mut u0, &mut u1];
        KvCache::try_with_sealed_verify_batch(&mut caches, &[20, 0], |caches| {
            assert!(!caches[0].in_spec_verify && !caches[1].in_spec_verify);
            Ok(true)
        })?
    };
    assert!(ran && !u0.in_spec_verify && !u1.in_spec_verify);

    Ok(())
}

#[test]
fn sealed_batch_mixed_spec_and_long_non_spec_slot_zero_ulp() -> Result<()> {
    let model = tiny_sealed_model(Device::Cpu)?;
    let prefix_len = SINK_ROWS + SEAL_ROWS + 55;
    let prefix0 = prefill_tokens(prefix_len, 11);
    let prefix1 = prefill_tokens(prefix_len, 23);
    let spec_toks: Vec<u32> = (0..11).map(|i| (5 + i * 4) % 96).collect();
    // Non-speculative forced run > 16 tokens on sibling slot must NOT trip ERR_SEALED_VERIFY.
    let forced_toks: Vec<u32> = (0..21).map(|i| (17 + i * 3) % 96).collect();

    let mut c0 = new_sealed_cache(&model, KvQuant::SealedTq4)?;
    let mut c1 = new_sealed_cache(&model, KvQuant::SealedTq4)?;
    let mut r0 = new_sealed_cache(&model, KvQuant::SealedTq4)?;
    let mut r1 = new_sealed_cache(&model, KvQuant::SealedTq4)?;
    for (c, p) in [(&mut c0, &prefix0), (&mut c1, &prefix1), (&mut r0, &prefix0), (&mut r1, &prefix1)] {
        let out = model.forward(p, c, true)?;
        let mut roots = c.arrays();
        roots.push(&out);
        crate::eval(&roots)?;
    }

    let out = {
        let mut caches = [&mut c0, &mut c1];
        KvCache::try_with_sealed_verify_batch(&mut caches, &[spec_toks.len(), 0], |caches| {
            assert!(caches[0].in_spec_verify && !caches[1].in_spec_verify);
            model.forward_batch_tokens_selected(
                &[spec_toks.as_slice(), forced_toks.as_slice()],
                caches,
                true,
                &[true, false],
            )
        })?
    };
    assert!(!c0.in_spec_verify && !c1.in_spec_verify);
    let mut roots = c0.arrays();
    roots.extend(c1.arrays());
    roots.push(&out);
    crate::eval(&roots)?;
    assert_eq!(out.shape(), &[12, 96]);

    c0.truncate_speculative_no_eval(prefix_len + 1)?;
    crate::eval(&c0.arrays())?;
    let r0_row0 = unspeculated_steps(&model, &mut r0, &spec_toks[..1])?;
    assert_eq!(out.try_slice(0, 0, 1)?.to_bits()?, r0_row0);

    let r1_last = model.forward(&forced_toks, &mut r1, true)?;
    let mut roots = r1.arrays();
    roots.push(&r1_last);
    crate::eval(&roots)?;
    assert_eq!(out.try_slice(0, 11, 12)?.to_bits()?, r1_last.to_bits()?);
    assert_eq!(sealed_cursor(&c1), sealed_cursor(&r1));

    // B == 1 regression: direct single-slot call (or 1-slot adapter group in multi-adapter
    // `serve` chunks) with `capture_spec_steps = true` and `all_rows = [false]` must skip
    // `with_sealed_verify` so `> 16`-token forced runs succeed with 0-ULP parity and normal sealing.
    let mut c_single = new_sealed_cache(&model, KvQuant::SealedTq4)?;
    let p_single = model.forward(&prefix1, &mut c_single, true)?;
    let mut roots = c_single.arrays();
    roots.push(&p_single);
    crate::eval(&roots)?;
    let out_single = model.forward_batch_tokens_selected(
        &[forced_toks.as_slice()],
        &mut [&mut c_single],
        true,
        &[false],
    )?;
    assert!(!c_single.in_spec_verify);
    let mut roots = c_single.arrays();
    roots.push(&out_single);
    crate::eval(&roots)?;
    assert_eq!(out_single.shape(), &[1, 96]);
    assert_eq!(out_single.to_bits()?, r1_last.to_bits()?);
    assert_eq!(sealed_cursor(&c_single), sealed_cursor(&r1));
    assert_eq!(sealed_cursor(&c_single), (2 * SEAL_ROWS, 12));
    Ok(())
}
