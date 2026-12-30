use super::*;
use crate::inkling2::{WspProbeTarget, wsp_probe};
use std::cell::Cell;

/// T4 (unit): Independent WSP (`probe_exact`) & REAP (`reap_collect::is_active()`) eligibility
/// guards with ALL other checkpoint eligibility conditions true (`checkpoint::enabled == true`,
/// `cache.is_none()`), verifying positive control (`active_custom_vjp_count > 0`) vs zero chunk
/// registration (`active_custom_vjp_count == 0`), exact 1x probe taps (no skip, no double-tap),
/// and 0-ULP loss + gradient match vs `ck = 0`.
#[test]
fn inkling2_grad_checkpoint_t4_probe_guards_under_eligible_tracing() -> Result<()> {
    let mut m = build_synth_loop_model(Device::Cpu, 6, 2, 4)?;
    let tokens = [1u32, 5, 9, 13, 17, 21];
    let primals = m.adapter.as_ref().ok_or_else(|| Error::Internal("adapter".into()))?.params();
    let n_slots = m.inkling2.as_deref().ok_or_else(|| Error::Internal("ink".into()))?.config.cache_slots();

    let run_traced = |model: &LlamaModel| -> Result<(Vec<u32>, Vec<u32>, usize)> {
        let chunks = Cell::new(0usize);
        let (loss, gs) = crate::grad::value_and_grad(
            |_| {
                let ink = model.inkling2.as_deref().ok_or_else(|| Error::Internal("ink".into()))?;
                let h = forward_hidden(model, ink, &tokens, 1, None)?;
                chunks.set(crate::grad::active_custom_vjp_count());
                let sq = h.try_binary(&h, BinaryOp::Mul)?;
                sq.try_sum(-1)?.try_sum(-1)
            },
            &primals,
        )?;
        Ok((loss.to_bits()?, grad_bits(&gs)?, chunks.get()))
    };

    // Positive control: with neither probe active, `ck = 1` registers custom VJP chunks.
    m.checkpoint_every = 1;
    let (_, _, baseline_chunks) = run_traced(&m)?;
    assert!(
        baseline_chunks > 0,
        "positive control: eligible traced forward must register checkpoint chunks"
    );

    // 1. WSP probe predicate (`!probe_exact`) with all other eligibility conditions true.
    for target in [WspProbeTarget::Attention, WspProbeTarget::Moe] {
        m.checkpoint_every = 0;
        let ((l0, g0, c0), seen0) = wsp_probe::with_test_probe_slots(
            &m,
            &tokens,
            &[1, 3],
            target,
            || run_traced(&m),
        )?;
        assert_eq!(c0, 0);
        assert_eq!(seen0.len(), n_slots);
        assert!(seen0.iter().all(|&s| s), "ck=0 WSP must visit every slot");

        m.checkpoint_every = 1;
        let ((l1, g1, c1), seen1) = wsp_probe::with_test_probe_slots(
            &m,
            &tokens,
            &[1, 3],
            target,
            || {
                let chunks = Cell::new(0usize);
                let (loss, gs) = crate::grad::value_and_grad(
                    |_| {
                        assert!(crate::checkpoint::enabled(&m), "all other checkpoint conditions must hold");
                        assert!(wsp_probe::is_active());
                        assert!(!crate::prune::reap_collect::is_active());
                        let ink = m.inkling2.as_deref().ok_or_else(|| Error::Internal("ink".into()))?;
                        let h = forward_hidden(&m, ink, &tokens, 1, None)?;
                        chunks.set(crate::grad::active_custom_vjp_count());
                        let sq = h.try_binary(&h, BinaryOp::Mul)?;
                        sq.try_sum(-1)?.try_sum(-1)
                    },
                    &primals,
                )?;
                Ok((loss.to_bits()?, grad_bits(&gs)?, chunks.get()))
            },
        )?;
        assert_eq!(c1, 0, "WSP probe active must suppress checkpoint chunk registration ({target:?})");
        assert_eq!(seen1, seen0, "WSP probe must visit every slot once (never skip or double-tap)");
        assert_eq!(l1, l0, "WSP active under tracing: ck=1 loss != ck=0");
        assert_eq!(g1, g0, "WSP active under tracing: ck=1 grads != ck=0");
    }

    // 2. REAP collect predicate (`!reap_collect::is_active()`) with all other eligibility conditions true.
    m.checkpoint_every = 0;
    let ((rl0, rg0, rc0), rblocks0) = crate::prune::reap_collect::with_test_session(&m, || run_traced(&m))?;
    assert_eq!(rc0, 0);

    m.checkpoint_every = 1;
    let ((rl1, rg1, rc1), rblocks1) = crate::prune::reap_collect::with_test_session(&m, || {
        let chunks = Cell::new(0usize);
        let (loss, gs) = crate::grad::value_and_grad(
            |_| {
                assert!(crate::checkpoint::enabled(&m), "all other checkpoint conditions must hold");
                assert!(crate::prune::reap_collect::is_active());
                assert!(!wsp_probe::is_active());
                let ink = m.inkling2.as_deref().ok_or_else(|| Error::Internal("ink".into()))?;
                let h = forward_hidden(&m, ink, &tokens, 1, None)?;
                chunks.set(crate::grad::active_custom_vjp_count());
                let sq = h.try_binary(&h, BinaryOp::Mul)?;
                sq.try_sum(-1)?.try_sum(-1)
            },
            &primals,
        )?;
        Ok((loss.to_bits()?, grad_bits(&gs)?, chunks.get()))
    })?;
    assert_eq!(rc1, 0, "REAP active must suppress checkpoint chunk registration");
    assert_eq!(rl1, rl0, "REAP active under tracing: ck=1 loss != ck=0");
    assert_eq!(rg1, rg0, "REAP active under tracing: ck=1 grads != ck=0");
    assert_eq!(rblocks1.len(), rblocks0.len());
    for (i, (b1, b0)) in rblocks1.iter().zip(&rblocks0).enumerate() {
        let (b1, b0) = (
            b1.as_ref().ok_or_else(|| Error::Internal("missing reap block".into()))?,
            b0.as_ref().ok_or_else(|| Error::Internal("missing reap block".into()))?,
        );
        assert!(b1.fire.iter().sum::<u64>() > 0, "REAP layer {i} must record fires");
        assert_eq!(b1.fire, b0.fire, "REAP layer {i} fire counts mismatch (double-tap?)");
        assert_eq!(
            b1.wsum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b0.wsum.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "REAP layer {i} wsum mismatch"
        );
    }
    Ok(())
}

/// T4 (unit): Fail-closed safety guards (duplicate `ptr_id()`, out-of-bounds `ip`, lost
/// `inkling2` extra on replay), mid-forward `Err` after chunk registration, mid-replay `Err` +
/// `panic` unwind restoring exact pre-replay `DropoutCtx` BEFORE outer guards drop/clear it, and
/// `estimate_memory_for` on Inkling-2-Mini geometry at `T = 10,009` (`ck=0 > 40 GiB` -> `ck=1 < 12 GiB`).
#[test]
fn inkling2_grad_checkpoint_t4_safety_guards_unwind_and_mini_estimate() -> Result<()> {
    let mut m = build_synth_loop_model(Device::Cpu, 8, 2, 6)?;
    m.checkpoint_every = 1;
    let x = Array::from_slice(&[1.0f32; 4], &[1, 4], Device::Cpu)?;
    let y = x.try_binary(&x, BinaryOp::Add)?;

    // 1. Duplicate `ptr_id()` guard hits exact pinned `Error::Internal`.
    let err_dup = crate::checkpoint::register_inkling2_chunk(
        &m,
        "attn",
        0,
        vec![x.clone(), x.clone()],
        &y,
        |_, p| Ok(p[0].clone()),
    )
    .err()
    .ok_or_else(|| Error::Internal("expected duplicate input error".into()))?;
    match err_dup {
        Error::Internal(msg) => assert_eq!(msg, "checkpoint: duplicate input node in Inkling 2 chunk (attn, ip=0)"),
        other => panic!("expected pinned duplicate Internal error, got {other:?}"),
    }

    // 2. Out-of-bounds `ip` guard hits exact pinned `Error::Internal`.
    let err_oob = crate::checkpoint::register_inkling2_chunk(
        &m,
        "ffn",
        99,
        vec![x.clone()],
        &y,
        |_, p| Ok(p[0].clone()),
    )
    .err()
    .ok_or_else(|| Error::Internal("expected bounds error".into()))?;
    match err_oob {
        Error::Internal(msg) => assert_eq!(msg, "checkpoint: invalid Inkling 2 chunk layer ip=99 for 8 physical layers"),
        other => panic!("expected pinned bounds Internal error, got {other:?}"),
    }

    // 3. Missing `inkling2` extra on replay hits exact pinned `Error::Internal`.
    let mut m_no_ink = m.replay_snapshot()?;
    m_no_ink.inkling2 = None;
    let err_lost = crate::grad::value_and_grad(
        |p| {
            let out = p[0].try_binary(&p[0], BinaryOp::Add)?;
            crate::checkpoint::register_inkling2_chunk(&m_no_ink, "attn", 0, vec![p[0].clone()], &out, |snap, _| {
                let _ = snap
                    .inkling2
                    .as_deref()
                    .ok_or_else(|| Error::Internal("checkpoint replay lost Inkling 2 extra".into()))?;
                unreachable!()
            })?;
            out.try_sum(-1)?.try_sum(-1)
        },
        std::slice::from_ref(&x),
    )
    .err()
    .ok_or_else(|| Error::Internal("expected lost extra error".into()))?;
    match err_lost {
        Error::Internal(msg) => assert_eq!(msg, "checkpoint replay lost Inkling 2 extra"),
        other => panic!("expected pinned lost-extra Internal error, got {other:?}"),
    }

    // 4. Mid-forward `Err` AFTER real chunks are registered restores `DropoutCtx` & `!grad::is_tracing()`.
    {
        let mut m_mid = build_synth_loop_model(Device::Cpu, 6, 2, 4)?;
        m_mid.checkpoint_every = 1;
        let primals_mid = m_mid.adapter.as_ref().ok_or_else(|| Error::Internal("ad".into()))?.params();
        let ink_mut = m_mid.inkling2.as_deref_mut().ok_or_else(|| Error::Internal("ink".into()))?;
        ink_mut.layers.truncate(3); // ip=0,1,2 register 6 chunks; ip=3 fails mid-forward
        let _dg = m_mid.adapter.as_ref().ok_or_else(|| Error::Internal("ad".into()))?.dropout_guard(4, 1)?;
        let pre_fwd_ctx = DropoutCtx::snapshot();
        let saw_registered = Cell::new(0usize);
        let res = crate::grad::value_and_grad(
            |_| {
                let ink = m_mid.inkling2.as_deref().ok_or_else(|| Error::Internal("ink".into()))?;
                let r = forward_hidden(&m_mid, ink, &[1, 2, 3, 4], 1, None);
                saw_registered.set(crate::grad::active_custom_vjp_count());
                r?.try_sum(-1)?.try_sum(-1)
            },
            &primals_mid,
        );
        assert!(
            matches!(&res, Err(Error::Internal(msg)) if msg == "checkpoint: invalid Inkling 2 chunk layer ip=3 for 3 physical layers"),
            "expected mid-forward bounds error after chunk registration, got {res:?}"
        );
        assert!(saw_registered.get() >= 6, "expected >=6 chunks registered before mid-forward Err");
        assert!(!crate::grad::is_tracing(), "mid-forward Err left grad::is_tracing() set");
        assert!(
            DropoutCtx::snapshot().bits_eq(pre_fwd_ctx),
            "mid-forward Err did not restore exact pre-forward DropoutCtx before outer guard drop"
        );
    }
    assert!(DropoutCtx::snapshot().is_none(), "ACTIVE_DROPOUT leaked after mid-forward Err");

    // 5. Mid-replay `Err` unwind: verify replay activates chunk's `pass=2` and restores exact
    //    `pre_replay_ctx` (`pass=0`) BEFORE outer `_dg` drops (plus final `None` after `_dg` drops).
    {
        let _dg = m.adapter.as_ref().ok_or_else(|| Error::Internal("ad".into()))?.dropout_guard(5, 3)?;
        let pre_replay_ctx = DropoutCtx::snapshot();
        assert!(!pre_replay_ctx.is_none());
        let res = crate::grad::value_and_grad(
            |p| {
                let out = p[0].try_binary(&p[0], BinaryOp::Add)?;
                let _pg = crate::lora::dropout_pass_guard(2);
                let chunk_ctx = DropoutCtx::snapshot();
                assert!(!chunk_ctx.bits_eq(pre_replay_ctx));
                crate::checkpoint::register_inkling2_chunk(&m, "attn", 0, vec![p[0].clone()], &out, move |_, _| {
                    assert!(DropoutCtx::snapshot().bits_eq(chunk_ctx), "replay must activate captured pass=2");
                    Err(Error::Internal("injected mid-replay err".into()))
                })?;
                drop(_pg);
                out.try_sum(-1)?.try_sum(-1)
            },
            std::slice::from_ref(&x),
        );
        assert!(res.is_err());
        assert!(!crate::grad::is_tracing(), "mid-replay Err left grad::is_tracing() set");
        assert!(
            DropoutCtx::snapshot().bits_eq(pre_replay_ctx),
            "mid-replay Err did not restore exact pre-replay DropoutCtx before outer guard drop"
        );
    }
    assert!(DropoutCtx::snapshot().is_none(), "ACTIVE_DROPOUT leaked after mid-replay Err");

    // 6. Mid-replay `panic` unwind: verify replay activates chunk's `pass=2` and restores exact
    //    `pre_replay_ctx` (`pass=0`) BEFORE outer `_dg` drops (plus final `None` after `_dg` drops).
    {
        let _dg = m.adapter.as_ref().ok_or_else(|| Error::Internal("ad".into()))?.dropout_guard(7, 1)?;
        let pre_replay_ctx = DropoutCtx::snapshot();
        assert!(!pre_replay_ctx.is_none());
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = crate::grad::value_and_grad(
                |p| {
                    let out = p[0].try_binary(&p[0], BinaryOp::Add)?;
                    let _pg = crate::lora::dropout_pass_guard(2);
                    let chunk_ctx = DropoutCtx::snapshot();
                    assert!(!chunk_ctx.bits_eq(pre_replay_ctx));
                    crate::checkpoint::register_inkling2_chunk(&m, "ffn", 1, vec![p[0].clone()], &out, move |_, _| {
                        assert!(DropoutCtx::snapshot().bits_eq(chunk_ctx), "replay must activate captured pass=2");
                        panic!("injected mid-replay panic");
                    })?;
                    drop(_pg);
                    out.try_sum(-1)?.try_sum(-1)
                },
                std::slice::from_ref(&x),
            );
        }));
        assert!(panicked.is_err());
        assert!(!crate::grad::is_tracing(), "mid-replay panic left grad::is_tracing() set");
        assert!(
            DropoutCtx::snapshot().bits_eq(pre_replay_ctx),
            "mid-replay panic did not restore exact pre-replay DropoutCtx before outer guard drop"
        );
    }
    assert!(DropoutCtx::snapshot().is_none(), "ACTIVE_DROPOUT leaked after mid-replay panic");

    // 7. `estimate_memory_for` at Inkling-2-Mini geometry (`T = 10,009`, 24L -> 48 slots,
    //    `D=2304`, `H=24`, `H_kv=8`, `D_h=128`, `I=1152`, `ext=1024`, `blk=6`, BF16):
    //    `ck=0` (`> 40 GiB`) -> `ck=1` (`< 12 GiB`) monotonically, and `ck=2 == ck=1`.
    let mut mini = build_synth_loop_model(Device::Cpu, 1, 0, 0)?;
    mini.adapter = None;
    mini.embed = Embedding::device(
        Linear::Dense {
            w: Array::scalar(0.0, Device::Cpu)?.try_astype(Dtype::BF16)?.try_reshape(&[1, 1])?,
            bias: None,
        },
        false,
    );
    mini.config.hidden_size = 2304;
    mini.config.num_layers = 24;
    mini.config.num_heads = 24;
    mini.config.num_kv_heads = 8;
    mini.config.head_dim = 128;
    mini.config.intermediate_size = 1152;
    mini.config.vocab_size = 201_024;
    if let Some(mc) = &mut mini.config.moe {
        mc.num_experts = 128;
        mc.num_experts_per_tok = 8;
        mc.moe_intermediate_size = 1152;
    }
    mini.config.layer_attn = Some(vec![
        LayerAttnLayout {
            head_dim: 128,
            num_kv_heads: 8,
            has_k_proj: true,
            has_v_proj: true,
            has_attn_gate: true,
            intermediate_size: None,
        };
        24
    ]);
    let mut is_swa_mini = vec![true; 24];
    for &g in &[5usize, 11, 17, 23] {
        is_swa_mini[g] = false;
    }
    if let Some(ink_m) = mini.inkling2.as_deref_mut() {
        ink_m.config.is_swa = is_swa_mini;
        ink_m.config.sliding_window = 1024;
        ink_m.config.relative_extent = 1024;
        ink_m.config.attn_res_block_size = 6;
        ink_m.config.loop_cfg = Some(Inkling2LoopConfig {
            core_start: 6,
            core_end: 18,
            num_passes: 3,
            gate_rank: 64,
        });
        assert_eq!(ink_m.config.cache_slots(), 48);
    }
    let shape_10k = TrainShape { seq_len: 10_009, batch: 1, is_dpo: false };
    let lcfg = LoraConfig::default();
    let est0 = estimate_memory_for(&mini, &lcfg, 0, shape_10k)?;
    let est1 = estimate_memory_for(&mini, &lcfg, 1, shape_10k)?;
    let est2 = estimate_memory_for(&mini, &lcfg, 2, shape_10k)?;
    let gib = 1u64 << 30;
    assert!(
        est0.activation_bytes > 40 * gib,
        "Inkling-2-Mini ck=0 activation_bytes ({:.2} GiB) must exceed 40 GiB at T=10,009",
        est0.activation_bytes as f64 / gib as f64
    );
    assert!(
        est1.activation_bytes < 12 * gib,
        "Inkling-2-Mini ck=1 activation_bytes ({:.2} GiB) must be < 12 GiB at T=10,009",
        est1.activation_bytes as f64 / gib as f64
    );
    assert_eq!(est2.activation_bytes, est1.activation_bytes, "ck>=1 clamps to sub-layer granularity");

    // All-SWA model uses bounded `sliding_window + 256` VJP scratch instead of full `T`.
    if let Some(ink_m) = mini.inkling2.as_deref_mut() {
        ink_m.config.is_swa.fill(true);
    }
    let est1_swa = estimate_memory_for(&mini, &lcfg, 1, shape_10k)?;
    assert!(est1_swa.activation_bytes < est1.activation_bytes, "all-SWA VJP scratch should be smaller than global");
    Ok(())
}
