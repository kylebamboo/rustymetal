use super::*;
use crate::serve::loop_guard::tests::build_test_tokenizer;

#[test]
fn loop_guard_unsplit_close_drops_held_prefix() -> Result<()> {
    let tok = build_test_tokenizer(&["<think>", "</think>"], &[])?;
    let mut decoder = TokenStreamDecoder::new(ThoughtProtocol::XmlThink { prefilled_open: true }, false, Vec::new());
    decoder.track_thoughts();
    let mut before_close = String::new();
    for id in tok.encode("x</th", false)? {
        before_close.push_str(&decoder.push_token(&tok, &[], id)?.content_delta);
    }
    assert_eq!(before_close, "x</th");
    assert!(decoder.is_in_thought_channel());
    decoder.prepare_thought_close();
    let close = decoder.push_token(&tok, &[], tok.token_to_id("</think>").unwrap())?;
    assert!(close.content_delta.is_empty());
    assert_eq!(decoder.push_token(&tok, &[], u32::from(b'Z'))?.content_delta, "Z");
    Ok(())
}
