use super::*;
use crate::Error;
use std::time::{Duration, Instant};

const DOS_LIMIT: Duration = Duration::from_millis(100);

fn eval(src: &str) -> crate::Result<String> {
    render_template(src, HashMap::new())
}

fn assert_ok(src: &str, expected: &str) {
    match eval(src) {
        Ok(got) => assert_eq!(got, expected, "template: {src}"),
        Err(e) => panic!("expected Ok({expected:?}) for {src}, got Err({e})"),
    }
}

fn assert_err_fast(src: &str, needle: &str) {
    let t0 = Instant::now();
    let res = eval(src);
    let dt = t0.elapsed();
    assert!(
        dt < DOS_LIMIT,
        "DoS template took {dt:?} (>= {DOS_LIMIT:?}): {}",
        &src[..src.len().min(80)]
    );
    match res {
        Ok(out) => panic!(
            "expected Err containing {needle:?}, got Ok({:?}) for {}",
            &out[..out.len().min(60)],
            &src[..src.len().min(80)]
        ),
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains(needle),
                "expected error containing {needle:?}, got {msg:?} for {}",
                &src[..src.len().min(80)]
            );
        }
    }
}

#[test]
fn fixed_now_unix_secs_renders_deterministic_utc_date() {
    let tmpl = match ChatTemplate::parse(
        "{{ strftime_now('%Y-%m-%d') }}|{{ strftime_now('%Y-%m-%dT%H:%M:%SZ') }}",
    ) {
        Ok(t) => t.with_fixed_now_unix_secs(1_767_225_600),
        Err(e) => panic!("parse failed: {e}"),
    };
    let rendered = match tmpl.render(HashMap::new()) {
        Ok(s) => s,
        Err(e) => panic!("render failed: {e}"),
    };
    assert_eq!(rendered, "2026-01-01|2026-01-01T00:00:00Z");
}

#[test]
fn strftime_now_handles_non_ascii_after_percent_without_utf8_panic() {
    assert_ok(r#"{{ strftime_now("%é") }}"#, "%é");
    let tmpl = match ChatTemplate::parse(r#"{{ strftime_now("%é%Y|%%é|%😀|%") }}"#) {
        Ok(t) => t.with_fixed_now_unix_secs(1_767_225_600),
        Err(e) => panic!("parse failed: {e}"),
    };
    let got = match tmpl.render(HashMap::new()) {
        Ok(s) => s,
        Err(e) => panic!("render failed: {e}"),
    };
    assert_eq!(got, "%é2026|%é|%😀|%");
}

#[test]
fn i64_min_divmod_and_divisibleby_neg_one_do_not_panic() {
    assert_ok(
        "{{ (-9223372036854775807 - 1) // -1 }}",
        "9223372036854775807",
    );
    assert_ok("{{ (-9223372036854775807 - 1) % -1 }}", "0");
    assert_ok("{{ (-9223372036854775807 - 1) is divisibleby(-1) }}", "True");
    assert_ok("{{ (-9223372036854775807 - 1) is divisibleby(2) }}", "True");
    assert_ok("{{ (-9223372036854775807 - 1) is divisibleby(3) }}", "False");
    assert_err_fast("{{ 4 is divisibleby(0) }}", "division by zero");
}

#[test]
fn conv_int_handles_negative_floats_and_i64_min_without_double_negation_or_panic() {
    assert_ok(r#"{{ "-3.5" | int }}"#, "-3");
    assert_ok(r#"{{ "+3.5" | int }}"#, "3");
    assert_ok(r#"{{ "-1e30" | int }}"#, "-9223372036854775808");
    assert_ok(r#"{{ "1e30" | int }}"#, "9223372036854775807");
    assert_ok(r#"{{ "-9223372036854775808" | int }}"#, "-9223372036854775808");
    assert_ok(r#"{{ "-0x10" | int(0, 0) }}"#, "-16");
    assert_ok(r#"{{ "-0x8000000000000000" | int(0, 0) }}"#, "-9223372036854775808");
    assert_ok(r#"{{ "--3" | int(99) }}"#, "99");
    assert_ok(r#"{{ "nan" | int(7) }}"#, "7");
    assert_ok(r#"{{ "-inf" | int(7) }}"#, "7");
}

#[test]
fn allocation_and_loop_dos_vectors_return_err_rapidly() {
    assert_err_fast("{{ [1] * 9223372036854775807 }}", "maximum length limit");
    assert_err_fast("{{ [1] * 262145 }}", "maximum length limit");
    assert_ok("{{ [] * 9223372036854775807 }}", "[]");

    assert_err_fast(
        "{% set ns = namespace(s='a') %}{% for _ in range(30) %}{% set ns.s = ns.s + ns.s %}{% endfor %}{{ ns.s }}",
        "32 MiB limit",
    );
    assert_err_fast(
        "{% set ns = namespace(s='a') %}{% for _ in range(30) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s }}",
        "32 MiB limit",
    );
    let unrolled_concat = format!(
        "{{% set s = 'a' %}}{}{{{{ s }}}}",
        "{% set s = s + s %}".repeat(30)
    );
    assert_err_fast(&unrolled_concat, "32 MiB limit");
    assert_err_fast(
        "{% set ns = namespace(a=[1]) %}{% for _ in range(25) %}{% set ns.a = ns.a + ns.a %}{% endfor %}{{ ns.a }}",
        "maximum length limit",
    );

    assert_err_fast(r#"{{ "a\nb" | indent(9223372036854775807) }}"#, "1024 limit");
    assert_err_fast(r#"{{ "a\nb" | indent(1025) }}"#, "1024 limit");
    assert_err_fast(
        r#"{% set p = " " * 1025 %}{{ "a\nb" | indent(p) }}"#,
        "1024 limit",
    );

    assert_err_fast(r#"{{ "%.9999999999f" | format(1.0) }}"#, "1024 limit");
    assert_err_fast(
        r#"{{ "%.99999999999999999999999999f" | format(1.0) }}"#,
        "1024 limit",
    );
    assert_err_fast(r#"{{ "%.1025f" | format(1.0) }}"#, "1024 limit");
    assert_ok(r#"{{ "%.2f" | format(1.5) }}"#, "1.50");

    assert_err_fast("{{ [1] | tojson(indent=9223372036854775807) }}", "1024 limit");
    assert_err_fast("{{ [1] | tojson(indent=1025) }}", "1024 limit");
    let t0 = Instant::now();
    let direct_err = Value::List(vec![Value::Int(1)]).to_json_with(Some(usize::MAX), None, false);
    assert!(t0.elapsed() < DOS_LIMIT);
    assert!(matches!(direct_err, Err(Error::InvalidArgument(_))));

    assert_err_fast(
        r#"{% set s = "a" * 100000 %}{{ s.replace("a", s) }}"#,
        "32 MiB limit",
    );
}

#[test]
fn cyclic_namespace_and_deep_value_nesting_return_err_rapidly() {
    assert_err_fast(
        "{% set ns = namespace() %}{% set ns.a = ns %}{{ ns }}",
        "circular namespace",
    );
    assert_err_fast(
        "{% set ns = namespace() %}{% set ns.a = ns %}{{ ns | tojson }}",
        "circular namespace",
    );
    assert_err_fast(
        "{% set ns = namespace() %}{% set ns.a = ns %}{% set ns.b = ns %}{{ ns }}",
        "circular namespace",
    );
    assert_err_fast(
        "{% set ns = namespace() %}{% set ns.a = ns %}{% set ns.b = ns %}{{ ns | tojson }}",
        "circular namespace",
    );
    assert_ok(
        "{% set ns = namespace(x=1) %}{{ [ns, ns] | tojson }}",
        r#"[{"x": 1}, {"x": 1}]"#,
    );

    assert_err_fast(
        "{% set ns = namespace(a=[]) %}{% for _ in range(70) %}{% set ns.a = [ns.a] %}{% endfor %}{{ ns.a }}",
        "maximum nesting depth",
    );
    assert_err_fast(
        "{% set ns = namespace(a=[]) %}{% for _ in range(70) %}{% set ns.a = [ns.a] %}{% endfor %}{{ ns.a | tojson }}",
        "maximum nesting depth",
    );
}

#[test]
fn deep_block_and_expression_nesting_return_parse_err_rapidly() {
    let deep_if = format!("{}{}", "{% if 1 %}".repeat(5000), "{% endif %}".repeat(5000));
    assert_err_fast(&deep_if, "maximum depth");

    let deep_for = format!(
        "{}{}",
        "{% for x in [1] %}".repeat(100),
        "{% endfor %}".repeat(100)
    );
    assert_err_fast(&deep_for, "maximum depth");

    let ok_if = format!("{}ok{}", "{% if 1 %}".repeat(16), "{% endif %}".repeat(16));
    assert_ok(&ok_if, "ok");

    let deep_parens = format!("{{{{ {}1{} }}}}", "(".repeat(5000), ")".repeat(5000));
    assert_err_fast(&deep_parens, "maximum depth");

    let deep_lists = format!("{{{{ {}1{} }}}}", "[".repeat(200), "]".repeat(200));
    assert_err_fast(&deep_lists, "maximum depth");

    let deep_not = format!("{{{{ {}true }}}}", "not ".repeat(200));
    assert_err_fast(&deep_not, "maximum depth");

    let deep_neg = format!("{{{{ {}1 }}}}", "-".repeat(200));
    assert_err_fast(&deep_neg, "maximum depth");

    let deep_pow = format!("{{{{ {}1 }}}}", "2 ** ".repeat(200));
    assert_err_fast(&deep_pow, "maximum depth");
}
