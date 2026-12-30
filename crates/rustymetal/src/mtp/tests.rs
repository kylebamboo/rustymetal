use super::{below_mtp_p_min, draft_top_prob};
use crate::Result;

#[test]
fn draft_top_prob_on_f32_rows_including_non_finite() -> Result<()> {
    let flat = draft_top_prob(&[0.0, 0.0, 0.0])?;
    let peaked = draft_top_prob(&[-8.0, -8.0, 0.0])?;
    // Three equal logits whose max is 0: `exp(0 - log(3))` from this graph.
    assert_eq!(flat.to_bits(), 1_051_372_203);
    assert_eq!(peaked.to_bits(), 1_065_341_968);
    assert!(peaked > flat && peaked < 1.0);
    // One finite logit among `-inf` is probability 1, and so is a lone finite logit.
    assert_eq!(draft_top_prob(&[f32::NEG_INFINITY, 1.5, f32::NEG_INFINITY])?, 1.0);
    assert_eq!(draft_top_prob(&[4.0])?, 1.0);
    assert!(draft_top_prob(&[f32::NEG_INFINITY, f32::NEG_INFINITY])?.is_nan());
    assert!(draft_top_prob(&[0.0, f32::NAN, 3.0])?.is_nan());
    assert!(draft_top_prob(&[f32::NAN])?.is_nan());
    assert!(draft_top_prob(&[f32::INFINITY, 0.0])?.is_nan());
    assert!(draft_top_prob(&[]).is_err());
    Ok(())
}

/// The propose loops stop through [`below_mtp_p_min`] before appending. `0.0` keeps every
/// token; a later sub-threshold logit leaves the prefix already drawn.
#[test]
fn p_min_zero_matches_todays_draft_and_a_low_token_returns_the_prefix() {
    let steps = [(4u32, Some(0.9)), (5, Some(0.40)), (6, Some(0.10)), (7, Some(0.80))];
    let keep = |p_min: f32| {
        let mut draft = Vec::new();
        for &(tok, p_top) in &steps {
            if below_mtp_p_min(p_min, p_top) {
                break;
            }
            draft.push(tok);
        }
        draft
    };
    assert_eq!(keep(0.0), vec![4, 5, 6, 7]);
    assert_eq!(keep(-0.0), vec![4, 5, 6, 7]);
    // 0.40 is not below 0.35; 0.10 is. The token equal to the cutoff stays.
    assert_eq!(keep(0.35), vec![4, 5]);
    assert_eq!(keep(0.40), vec![4, 5]);
    let forced = [(1u32, Some(0.80)), (2, None), (3, Some(0.05))];
    let mut draft = Vec::new();
    for &(tok, p_top) in &forced {
        if below_mtp_p_min(0.50, p_top) {
            break;
        }
        draft.push(tok);
    }
    assert_eq!(draft, vec![1, 2], "a grammar-forced token has no logits and stays");
    assert!(!below_mtp_p_min(0.35, Some(f32::NAN)));
    assert!(!below_mtp_p_min(1.0, None));
}

#[test]
fn pick_draft_token_multiple_fast_path_matches_masked_argmax_bit_exact() -> Result<()> {
    use super::{PickedDraft, pick_draft_token_with_arrays};
    use crate::gguf::{ArrayValue, Header, Value};
    use crate::grammar::{GrammarActivation, GrammarSession, VocabByteTrie, compile_gbnf};
    use crate::{Array, Device, Dtype, eval::LOCAL_COMMAND_BUFFERS, tokenizer::Tokenizer};
    let mut toks: Vec<String> = std::iter::once("a".into()).chain((0..2048).map(|i| format!("a{i}"))).collect();
    toks.extend(["b".into(), "c".into(), "<|im_end|>".into()]);
    let (v, eos) = (toks.len(), (toks.len() - 1) as u32);
    let mut types = vec![1i32; v];
    types[v - 1] = 3;
    let meta = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos)),
    ];
    let tok = Tokenizer::from_gguf_header(&Header { version: 3, alignment: 32, metadata: meta, tensors: vec![], data_start: 32 })?;
    let trie = VocabByteTrie::build(&tok, &[eos], v)?;
    let cur_h = Array::from_slice(&[1.0f32], &[1], Device::Gpu)?;
    for (gbnf, hit_i, miss_i, dense) in [(r#"root ::= "b" | "c""#, 2049usize, 5usize, false), (r#"root ::= "a" [0-9]*"#, 5, 2049, true)] {
        let mut sess = GrammarSession::new(&compile_gbnf(gbnf)?, GrammarActivation::OnAnswerStart, true, v)?;
        for (dt, hit, p_min) in [(Dtype::F32, true, 0.0f32), (Dtype::F32, true, 0.25), (Dtype::BF16, true, 0.0), (Dtype::F32, false, 0.0), (Dtype::BF16, false, 0.25)] {
            let mut raw = vec![-6.0f32; v];
            (raw[hit_i], raw[miss_i]) = if hit { (4.5, 1.0) } else { (2.0, 5.5) };
            let logits = Array::from_slice(&raw, &[1, v], Device::Gpu)?.try_astype(dt)?;
            let mut ref_probe = sess.draft_probe();
            ref_probe.prepare_draft_mask(v, &trie)?;
            let want_tok = ref_probe.masked_argmax_evaluated(&logits)?;
            let want_p = if p_min > 0.0 { Some(draft_top_prob(&logits.to_vec()?)?.to_bits()) } else { None };
            let fresh = Array::from_slice(&raw, &[1, v], Device::Gpu)?.try_astype(dt)?;
            let mut probe = sess.draft_probe();
            let cb0 = LOCAL_COMMAND_BUFFERS.with(|c| c.get());
            let (picked, p_top) = pick_draft_token_with_arrays(vec![], &cur_h, &fresh, &mut Some((&mut probe, &trie)), None, &mut None, 0, p_min)?;
            assert_eq!(LOCAL_COMMAND_BUFFERS.with(|c| c.get()) - cb0, 1);
            assert!(matches!(picked, PickedDraft::Token(t) if t == want_tok));
            assert_eq!(p_top.map(f32::to_bits), want_p);
        }
        if dense {
            // Dense `[1, 1, V]` fails `masked_row_evaluated` on miss; succeeding on hit proves 0 CPU logit readback.
            for (hit, top_i) in [(true, 7usize), (false, 2049usize)] {
                let mut raw = vec![-4.0f32; v];
                raw[top_i] = 5.0;
                let lg3 = Array::from_slice(&raw, &[1, 1, v], Device::Gpu)?;
                let mut probe = sess.draft_probe();
                let r = pick_draft_token_with_arrays(vec![], &cur_h, &lg3, &mut Some((&mut probe, &trie)), None, &mut None, 0, 0.0);
                if hit { assert!(matches!(r?, (PickedDraft::Token(t), None) if t == top_i as u32)); } else { assert!(r.is_err()); }
            }
        }
    }
    Ok(())
}

#[test]
fn subspace_native_glm_mtp_draft_and_verify_readout_parity() -> Result<()> {
    use crate::glm5::mtp::tests::tiny_glm54_model_with_kpool;
    use crate::steer::bank::{HookPoint, test_bank};
    use crate::{Array, Device};

    let model = tiny_glm54_model_with_kpool(Device::Cpu, true, 1);
    let g5 = model.glm5.as_ref().unwrap();
    let mtp = g5.mtp.as_ref().unwrap();
    let prompt = [1, 2, 3, 4];
    let tail = [5, 6];
    let width = model.config.hidden_size;
    let bank = test_bank(width, Device::Cpu, HookPoint::ReadoutPostNorm);
    let on = bank.select(&[(1, 1.0)])?;
    let mut axis = vec![0.0; width];
    axis[0] = 1.0;
    let basis = Array::from_slice(&axis, &[width, 1], Device::Cpu)?;
    let prime = |overlay: bool| -> Result<_> {
        let _guard = overlay.then(|| on.override_readout()).transpose()?;
        let mut cache = model.new_cache();
        cache.set_mtp_capture(true);
        let logits = model.forward(&prompt, &mut cache, false)?;
        cache.eval_arrays(&[&logits])?;
        let hidden = cache.take_mtp_hidden().unwrap();
        Ok((cache, hidden))
    };
    let (mut base, base_h) = prime(false)?;
    let (mut steered, on_h) = prime(true)?;
    assert_eq!(base_h.to_bits()?, on_h.to_bits()?);

    let last = base_h.try_slice(1, 3, 4)?;
    let block = &mtp.blocks[0];
    let (carry_base, draft_base) =
        block.forward_step(&model, &g5.config, &last, &tail[..1], None, None, true)?;
    let (carry_on, draft_on) = {
        let _guard = on.override_readout()?;
        block.forward_step(&model, &g5.config, &last, &tail[..1], None, None, true)?
    };
    assert_eq!(carry_base.to_bits()?, carry_on.to_bits()?);
    let projected = crate::steer::project_out_subspace(&carry_base.try_reshape(&[1, width])?, &basis, 1.0)?;
    let expected_draft = model.head_post().apply(&model.try_head_linear()?.forward_with(&projected, model.effective_matmul())?)?;
    assert_ne!(draft_base.unwrap().to_bits()?, expected_draft.to_bits()?);
    assert_eq!(draft_on.unwrap().to_bits()?, expected_draft.to_bits()?);

    let shortlist = super::PrunedDraftHead::from_linear(model.try_head_linear()?, 256, &[7, 8, 9])?;
    let (_, pruned) = {
        let _guard = on.override_readout()?;
        block.forward_step_with_head(
            &model, &g5.config, &last, &tail[..1], None, None,
            super::DraftLogitsMode::Pruned(&shortlist),
        )?
    };
    assert_eq!(
        pruned.unwrap().to_bits()?,
        shortlist.forward_with(&projected, model.effective_matmul())?.to_bits()?,
    );

    let base_verify = base.forward_speculative(&model, &tail)?.to_bits()?;
    let _guard = on.override_readout()?;
    let got = steered.forward_speculative(&model, &tail)?.to_bits()?;
    let mut cold = model.new_cache();
    let _ = model.forward(&prompt, &mut cold, true)?;
    let cold = model.forward(&tail, &mut cold, false)?.to_bits()?;
    assert_ne!(base_verify, cold);
    assert_eq!(got, cold);
    Ok(())
}
