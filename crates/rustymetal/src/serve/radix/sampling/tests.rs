use super::*;
use crate::grammar::{GrammarActivation, compile_gbnf};
use crate::serve::logprobs::SampleExt;
use crate::serve::loop_guard::tests::build_test_tokenizer;

#[test]
fn loop_guard_answer_only_cpu_rejects_banned_fallback() -> Result<()> {
    let params = SamplerChainParams { temperature: 0.0, ..Default::default() };
    let mut sampler = SamplerState::new(&params, Default::default(), &[]);
    let draw = |row: &Array, state: &mut SamplerState, grammar: Option<(&mut GrammarSession, &VocabByteTrie)>, bans: &[u32]| {
        sample_one(row, &params, state, grammar, 42, 3, &mut SampleExt::default(), bans)
    };
    for bans in [&[0][..], &[1][..]] {
        let x = if bans == [0] { [1.0, f32::NEG_INFINITY] } else { [f32::NEG_INFINITY, 1.0] };
        let row = Array::from_slice(&x, &[2], crate::Device::Cpu)?;
        assert!(matches!(draw(&row, &mut sampler, None, bans), Err(Error::InvalidArgument(ref message))
            if message == "no token available after suppressing thought openers"));
    }
    let row = Array::from_slice(&[1.0, -0.0], &[2], crate::Device::Cpu)?;
    let masked = suppress_thought_openers(&row, &[0])?.unwrap();
    assert_eq!(masked.to_bits()?, [f32::NEG_INFINITY.to_bits(), (-0.0f32).to_bits()]);
    assert_eq!(draw(&row, &mut sampler, None, &[0])?, 1);

    let tokenizer = build_test_tokenizer(&[], &[])?;
    let trie = VocabByteTrie::build(&tokenizer, &[], 256)?;
    let grammar = compile_gbnf(r#"root ::= "a" | "b""#)?;
    let mut grammar = GrammarSession::new(&grammar, GrammarActivation::OnAnswerStart, true, 256)?;
    let mut logits = vec![f32::NEG_INFINITY; 256];
    logits[b'a' as usize] = 1.0;
    let row = Array::from_slice(&logits, &[256], crate::Device::Cpu)?;
    assert!(matches!(grammar.mask_evaluated_row(&row, &trie)?, HostMaskStep::Sparse(_)));
    assert!(matches!(draw(&row, &mut sampler, Some((&mut grammar, &trie)), &[u32::from(b'a')]),
        Err(Error::InvalidArgument(ref message)) if message == "no token available after suppressing thought openers"));
    logits[b'b' as usize] = -0.0;
    let row = Array::from_slice(&logits, &[256], crate::Device::Cpu)?;
    assert_eq!(draw(&row, &mut sampler, Some((&mut grammar, &trie)), &[u32::from(b'a')])?, u32::from(b'b'));
    Ok(())
}

#[test]
fn loop_guard_preserves_grammar_singleton_mirostat() -> Result<()> {
    let tok = build_test_tokenizer(&[], &[])?;
    let trie = VocabByteTrie::build(&tok, &[], 256)?;
    let grammar = compile_gbnf(r#"root ::= "b""#)?;
    let mut grammar = GrammarSession::new(&grammar, GrammarActivation::OnAnswerStart, true, 256)?;
    let params = SamplerChainParams { mirostat: 2, mirostat_eta: 0.3, ..Default::default() };
    let mut sampler = SamplerState::new(&params, Default::default(), &[]);
    let expect = reference::ops::add(sampler.mirostat_mu, reference::ops::mul(params.mirostat_eta, params.mirostat_tau));
    let row = Array::from_slice(&[0.0f32; 256], &[256], crate::Device::Cpu)?;
    let token = sample_one(&row, &params, &mut sampler, Some((&mut grammar, &trie)),
        42, 3, &mut SampleExt::default(), &[u32::from(b'a')])?;
    assert_eq!(token, u32::from(b'b'));
    assert_eq!(sampler.mirostat_mu.to_bits(), expect.to_bits());
    Ok(())
}

#[test]
fn loop_guard_answer_only_dense_grammar_rejects_exhausted_row() -> Result<()> {
    let vocab_size = 4096;
    let vocab = (0..vocab_size).map(|id| format!(r#""tok{id}":{id}"#)).collect::<Vec<_>>().join(",");
    let tok = Tokenizer::from_json(&crate::json::parse(&format!(r###"{{
        "pre_tokenizer":{{"type":"WhitespaceSplit"}},
        "model":{{"type":"WordPiece","unk_token":"tok0","continuing_subword_prefix":"##",
            "vocab":{{{vocab}}}}}
    }}"###))?)?;
    let trie = VocabByteTrie::build(&tok, &[], vocab_size)?;
    let grammar = compile_gbnf(r#"root ::= "tok" [0-9]+"#)?;
    let mut grammar = GrammarSession::new(&grammar, GrammarActivation::OnAnswerStart, true, vocab_size)?;
    let params = SamplerChainParams { temperature: 0.0, ..Default::default() };
    let mut state = SamplerState::new(&params, Default::default(), &[]);
    let mut logits = vec![f32::NEG_INFINITY; vocab_size];
    logits[1] = 1.0;
    let row = Array::from_slice(&logits, &[vocab_size], crate::Device::Cpu)?;
    assert!(matches!(grammar.mask_evaluated_row(&row, &trie)?, HostMaskStep::Masked(_)));
    assert!(matches!(sample_one(&row, &params, &mut state, Some((&mut grammar, &trie)),
        42, 3, &mut SampleExt::default(), &[1]),
        Err(Error::InvalidArgument(ref message)) if message == "no token available after suppressing thought openers"));
    logits[2] = -0.0;
    let row = Array::from_slice(&logits, &[vocab_size], crate::Device::Cpu)?;
    assert_eq!(sample_one(&row, &params, &mut state, Some((&mut grammar, &trie)),
        42, 3, &mut SampleExt::default(), &[1])?, 2);
    Ok(())
}
