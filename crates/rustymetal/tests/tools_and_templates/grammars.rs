//! Forced, lazy, strict, and parallel tool-calling grammar compilation and acceptance checks.

use super::{
    ALL_FAMILIES, DS_CALL_BEGIN, DS_CALL_END, DS_CALLS_BEGIN, DS_CALLS_END, DS_SEP, KIMI_CALLS_BEGIN, LFM2_CALL_END,
    LFM2_CALL_START, defs,
};
use rustymetal::grammar::{Grammar, GrammarActivation};
use rustymetal::json;
use rustymetal::serve::tools::format::render_calls;
use rustymetal::serve::tools::{ToolChoice, ToolFamily, compile_tool_grammar, compile_tool_grammar_with, parse_parallel_tool_calls};

fn accepts(g: &Grammar, text: &str) -> bool {
    let st = g.start_state().unwrap();
    st.step_bytes(text.as_bytes()).unwrap().is_some_and(|s| s.is_accepting())
}

fn forced(family: ToolFamily, parallel: bool) -> Grammar {
    let (g, act) = compile_tool_grammar_with(&defs(), &ToolChoice::Required, family, parallel).unwrap().unwrap();
    assert_eq!(act, GrammarActivation::OnAnswerStart);
    g
}

#[test]
fn mistral_json_list_takes_an_id_and_at_most_one_space_before_it() {
    let g = forced(ToolFamily::Mistral { args_tag: false }, true);
    let call = |id: &str| format!(r#"{{"name":"get_time","arguments":{{"tz":"A"}}{id}}}"#);
    for id in ["", r#","id":"abc123XYZ""#, r#","id":7"#] {
        let c = call(id);
        assert!(accepts(&g, &format!("[TOOL_CALLS][{c}]")), "id {id:?}");
        assert!(accepts(&g, &format!("[TOOL_CALLS] [{c}]")), "spaced, id {id:?}");
    }
    assert!(!accepts(&g, &format!("[TOOL_CALLS]{}[{}]", " ".repeat(5), call(""))), "unbounded whitespace");
    assert!(!accepts(&g, &format!("[TOOL_CALLS]\n\n\n[{}]", call(""))), "unbounded newlines");
    assert!(!accepts(&g, &format!("[TOOL_CALLS][{}]", call(r#","id":null"#))), "null id");
}

#[test]
fn forced_grammars_accept_rendered_calls_and_respect_parallel_setting() {
    let one = vec![("get_weather".to_string(), r#"{"city":"Rome","days":2,"metric":true,"unit":"c"}"#.to_string())];
    let two = vec![one[0].clone(), ("get_time".to_string(), r#"{"tz":"UTC"}"#.to_string())];
    for fam in ALL_FAMILIES {
        let (single, parallel) = (forced(fam, false), forced(fam, true));
        let r1 = render_calls(fam, &one);
        assert!(accepts(&single, &r1), "{fam:?} single rejects {r1:?}");
        assert!(accepts(&parallel, &r1), "{fam:?} parallel rejects {r1:?}");
        if fam != ToolFamily::LlamaPythonTag {
            let r2 = render_calls(fam, &two);
            assert!(accepts(&parallel, &r2), "{fam:?} parallel rejects {r2:?}");
            assert!(!accepts(&single, &r2), "{fam:?} single accepts two calls {r2:?}");
        }
        let bogus = render_calls(fam, &[("nope".to_string(), "{}".to_string())]);
        assert!(!accepts(&parallel, &bogus), "{fam:?} accepts undeclared tool {bogus:?}");
    }
    // Schema-typed arguments: a string where an integer is declared is rejected.
    let q = "<|\"|>";
    let g = forced(ToolFamily::Gemma4, true);
    assert!(!accepts(&g, &format!("<|tool_call>call:get_weather{{days:{q}3{q}}}<tool_call|>")));
    assert!(!accepts(&g, &format!("<|tool_call>call:get_weather{{unit:{q}k{q}}}<tool_call|>")));
    let g = forced(ToolFamily::Mistral { args_tag: true }, true);
    assert!(!accepts(&g, "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"x\",\"days\":\"3\"}"));
    // `auto` with plain tools arms the family grammar lazily on the call-open tag.
    let (_, act) = compile_tool_grammar(&defs(), &ToolChoice::Auto, ToolFamily::Gemma4).unwrap().unwrap();
    assert_eq!(act, GrammarActivation::AfterTriggerToken("<|tool_call>".into()));
}

#[test]
fn strict_tools_arm_lazy_grammars_on_each_family_open_tag() {
    let mut strict = defs();
    strict.iter_mut().for_each(|t| t.strict = true);
    let cases = [
        (ToolFamily::Gemma4, "<|tool_call>", "call:get_time{tz:<|\"|>A<|\"|>}<tool_call|>"),
        (ToolFamily::DeepSeek, DS_CALLS_BEGIN, ""),
        (
            ToolFamily::Kimi,
            KIMI_CALLS_BEGIN,
            "<|tool_call_begin|>functions.get_time:0<|tool_call_argument_begin|>{\"tz\":\"A\"}<|tool_call_end|><|tool_calls_section_end|>",
        ),
        (ToolFamily::Glm, "<tool_call>", "get_time<arg_key>tz</arg_key><arg_value>A</arg_value></tool_call>"),
        (ToolFamily::Mistral { args_tag: true }, "[TOOL_CALLS]", "get_time[ARGS]{\"tz\":\"A\"}"),
        (ToolFamily::Mistral { args_tag: false }, "[TOOL_CALLS]", "[{\"name\":\"get_time\",\"arguments\":{\"tz\":\"A\"}}]"),
        (ToolFamily::Lfm2, LFM2_CALL_START, "[get_time(tz=\"A\")]<|tool_call_end|>"),
    ];
    for (fam, trig, tail) in cases {
        let (g, act) = compile_tool_grammar_with(&strict, &ToolChoice::Auto, fam, true).unwrap().unwrap();
        assert_eq!(act, GrammarActivation::AfterAnswerTrigger(trig.into()), "{fam:?}");
        let tail = if tail.is_empty() {
            format!("{DS_CALL_BEGIN}function{DS_SEP}get_time\n```json\n{{\"tz\":\"A\"}}\n```{DS_CALL_END}{DS_CALLS_END}")
        } else {
            tail.to_string()
        };
        assert!(accepts(&g, &tail), "{fam:?} lazy grammar rejects {tail:?}");
    }
}

#[test]
fn parallel_tool_calls_request_fields() {
    assert_eq!(parse_parallel_tool_calls(&json::parse(r#"{"parallel_tool_calls":false}"#).unwrap()), Some(false));
    let anth = json::parse(r#"{"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}"#).unwrap();
    assert_eq!(parse_parallel_tool_calls(&anth), Some(false));
    assert_eq!(parse_parallel_tool_calls(&json::parse("{}").unwrap()), None);
    assert!(!ToolFamily::LlamaPythonTag.default_parallel());
    assert!(ToolFamily::Mistral { args_tag: true }.default_parallel());
    assert!(ToolFamily::Lfm2.default_parallel());
}

#[test]
fn lfm2_pythonic_grammars_auto_required_named_and_schema_validation() {
    // 1. Auto (plain): arms lazily on `<|tool_call_start|>`, accepts single & parallel Pythonic calls.
    let (auto_g, auto_act) = compile_tool_grammar(&defs(), &ToolChoice::Auto, ToolFamily::Lfm2).unwrap().unwrap();
    assert_eq!(auto_act, GrammarActivation::AfterTriggerToken(LFM2_CALL_START.into()));
    assert!(accepts(&auto_g, &format!("[get_weather(city=\"Rome\", days=2, metric=True, unit='c')]{LFM2_CALL_END}")));
    assert!(accepts(&auto_g, &format!("[get_weather(city='Paris'), get_time(tz=\"UTC\")]{LFM2_CALL_END}")));
    assert!(accepts(&auto_g, &format!("[get_time()]{LFM2_CALL_END}")));
    // Schema rejections: wrong type, invalid enum, JSON lowercase bool, empty args when required non-empty, undeclared tool/arg.
    assert!(!accepts(&auto_g, &format!("[get_weather(days=\"3\")]{LFM2_CALL_END}")), "string for integer");
    assert!(!accepts(&auto_g, &format!("[get_weather(unit=\"k\")]{LFM2_CALL_END}")), "invalid enum");
    assert!(!accepts(&auto_g, &format!("[get_weather(metric=true)]{LFM2_CALL_END}")), "lowercase json bool");
    assert!(!accepts(&auto_g, &format!("[get_weather()]{LFM2_CALL_END}")), "empty args despite required city");
    assert!(!accepts(&auto_g, &format!("[get_time(unknown=\"x\")]{LFM2_CALL_END}")), "undeclared arg");
    assert!(!accepts(&auto_g, &format!("[nope()]{LFM2_CALL_END}")), "undeclared fn");
    assert!(!accepts(&auto_g, &format!("[]{LFM2_CALL_END}")), "empty call list");
    assert!(!accepts(&auto_g, "[get_time(tz=\"UTC\")]"), "missing close tag");

    // 2. Required: starts on `<|tool_call_start|>`, respects parallel flag.
    let req_par = forced(ToolFamily::Lfm2, true);
    let req_one = forced(ToolFamily::Lfm2, false);
    let two = format!("{LFM2_CALL_START}[get_weather(city=\"NYC\"), get_time(tz=\"EST\")]{LFM2_CALL_END}");
    let one = format!("{LFM2_CALL_START}[get_time(tz=\"EST\")]{LFM2_CALL_END}");
    assert!(accepts(&req_par, &one) && accepts(&req_par, &two));
    assert!(accepts(&req_one, &one) && !accepts(&req_one, &two));
    assert!(!accepts(&req_par, "[get_time(tz=\"EST\")]<|tool_call_end|>"), "forced requires open tag");

    // 3. Named: only the named function is accepted and strictly single-call even with parallel=true.
    let (named_g, named_act) =
        compile_tool_grammar_with(&defs(), &ToolChoice::Named("get_time".into()), ToolFamily::Lfm2, true)
            .unwrap()
            .unwrap();
    assert_eq!(named_act, GrammarActivation::OnAnswerStart);
    assert!(accepts(&named_g, &format!("{LFM2_CALL_START}[get_time(tz='UTC')]{LFM2_CALL_END}")));
    assert!(accepts(&named_g, &format!("{LFM2_CALL_START}[get_time()]{LFM2_CALL_END}")));
    assert!(!accepts(&named_g, &format!("{LFM2_CALL_START}[get_weather(city=\"NYC\")]{LFM2_CALL_END}")));
    assert!(!accepts(&named_g, &format!("{LFM2_CALL_START}[get_time(), get_time()]{LFM2_CALL_END}")));

    // 4. None: no grammar compiled.
    assert!(compile_tool_grammar(&defs(), &ToolChoice::None, ToolFamily::Lfm2).unwrap().is_none());
}
