use super::{http_raw, start_live_spill_server};
use crate::tmp_path::TmpPath;
use rustymetal::json::{Json, parse};

#[test]
fn kv_spill_exact_length_continue_discards_previous_turn_prefetch() {
    let spill_dir = TmpPath::dir("kv-spill-continue", "slabs");
    let (port, handle, server) = start_live_spill_server(&spill_dir, false);
    let complete = |prompt: &str| {
        let body = format!(
            r#"{{"prompt":"{prompt}","max_tokens":2,"temperature":0,"cache_prompt":true,"logit_bias":{{"97":100}}}}"#
        );
        http_raw(port, &format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    };
    let metrics = || http_raw(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let count = |snapshot: &str, metric: &str| -> u64 {
        let prefix = format!("rustymetal:kv_spill_{metric}_total ");
        snapshot.lines().find_map(|line| line.strip_prefix(&prefix)).unwrap().parse().unwrap()
    };
    let body = |response: &str| {
        assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
        parse(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    };

    // The byte tokenizer and forced 'a' let the next prompt extend the whole cached sequence
    // by one token. With a two-token budget only the first generated token enters the cache.
    let prompt = "a".repeat(272);
    let first = complete(&prompt);
    let before = metrics();
    let slots = http_raw(port, "GET /slots HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let second = complete(&format!("{prompt}aa"));
    let after = metrics();
    handle.shutdown();
    server.join().unwrap();

    for response in [&first, &second] {
        let result = body(response);
        let choice = &result.get("choices").and_then(Json::as_array).unwrap()[0];
        assert_eq!(choice.get("text").and_then(Json::as_str), Some("aa"));
    }
    let slots = body(&slots);
    assert_eq!(slots.as_array().unwrap()[0].get("n_past").and_then(Json::as_u64), Some(273));
    let result = body(&second);
    let usage = result.get("usage").unwrap();
    assert_eq!(usage.get("prompt_tokens").and_then(Json::as_u64), Some(274));
    let details = usage.get("prompt_tokens_details").unwrap();
    assert_eq!(details.get("cached_tokens").and_then(Json::as_u64), Some(273));

    // Cold pages exist, and each turn executes only one decode forward. Its prefetch can
    // advance page-ins only if it incorrectly survives into the next request.
    assert!(count(&before, "page_outs") > 0);
    assert_eq!(count(&before, "page_ins"), 0);
    assert_eq!(count(&after, "page_ins"), 0, "previous turn's prefetch was committed");
}
