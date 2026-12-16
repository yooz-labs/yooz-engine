//! Exercise the same UniFFI buffers and entry points as the generated Swift client.

use uniffi::{Lift, Lower, RustBuffer, RustCallStatus, RustCallStatusCode};
use yooz_text_cleanup::{
    tokenize_with_pos_heuristic, uniffi_yooz_text_cleanup_fn_func_correct_grammar_full,
    uniffi_yooz_text_cleanup_fn_func_correct_grammar_full_simple,
    uniffi_yooz_text_cleanup_fn_func_correct_with_programmatic_rules, Category, Language, POSTag,
    POSToken, UniFfiTag,
};

fn lower<T: Lower<UniFfiTag, FfiType = RustBuffer>>(value: T) -> RustBuffer {
    T::lower(value)
}

fn lift_result(result: RustBuffer, status: RustCallStatus) -> String {
    assert_eq!(status.code, RustCallStatusCode::Success);
    <String as Lift<UniFfiTag>>::try_lift(result).unwrap()
}

fn correct_full(input: &str, categories: Vec<Category>) -> String {
    let mut status = RustCallStatus::default();
    let result = uniffi_yooz_text_cleanup_fn_func_correct_grammar_full(
        lower(tokenize_with_pos_heuristic(input)),
        lower(input.to_owned()),
        lower(Language::English),
        lower(categories),
        &mut status,
    );
    lift_result(result, status)
}

fn correct_full_simple(input: &str, categories: Vec<Category>) -> String {
    let mut status = RustCallStatus::default();
    let result = uniffi_yooz_text_cleanup_fn_func_correct_grammar_full_simple(
        lower(input.to_owned()),
        lower(Language::English),
        lower(categories),
        &mut status,
    );
    lift_result(result, status)
}

fn correct_programmatic(input: &str) -> String {
    correct_programmatic_with_tokens(input, tokenize_with_pos_heuristic(input))
}

fn correct_programmatic_with_tokens(input: &str, tokens: Vec<POSToken>) -> String {
    let mut status = RustCallStatus::default();
    let result = uniffi_yooz_text_cleanup_fn_func_correct_with_programmatic_rules(
        lower(tokens),
        lower(input.to_owned()),
        &mut status,
    );
    lift_result(result, status)
}

fn assert_number_filter(correct: fn(&str, Vec<Category>) -> String) {
    let all = Category::all();
    let without_numbers: Vec<_> = all
        .iter()
        .copied()
        .filter(|c| *c != Category::Numbers)
        .collect();
    for (input, formatted) in [
        ("I have twenty five items", "I have 25 items"),
        ("It is version zero point one point six", "It is version 0.1.6"),
        ("I have 75 point 8", "I have 75.8"),
        ("latency is five milliseconds", "latency is 5 ms"),
        ("version one point zero zero five", "version 1.005"),
        ("run port eight oh eight oh", "run port 8080"),
        ("meet at three thirty", "meet at 3:30"),
    ] {
        assert_eq!(correct(input, without_numbers.clone()), input);
        assert_eq!(correct(input, all.clone()), formatted);
    }
}

#[test]
fn pos_ffi_excludes_numbers() {
    assert_number_filter(correct_full);
}

#[test]
fn heuristic_ffi_excludes_numbers() {
    assert_number_filter(correct_full_simple);
}

#[test]
fn ffi_selects_grammar_programmatic_rules_independently() {
    let input = "we we test self - driving and twenty five items";
    for correct in [
        correct_full as fn(&str, Vec<Category>) -> String,
        correct_full_simple,
    ] {
        assert_eq!(correct(input, vec![]), input);
        assert_eq!(
            correct(input, vec![Category::Grammar]),
            "we test self-driving and twenty five items"
        );
        assert_eq!(
            correct(input, vec![Category::Numbers]),
            "we we test self - driving and 25 items"
        );
    }
}

#[test]
fn passes_retokenize_after_each_editing_rule() {
    let input = "ten ten items and pre - twenty examples";
    let corrected = correct_programmatic(input);
    assert_eq!(corrected, "10 items and pre-twenty examples");
    assert_eq!(correct_programmatic(&corrected), corrected);
}

#[test]
fn programmatic_ffi_preserves_bytes_outside_edit_spans() {
    let input = "\t🧪  cafe\u{301}\nwe we test self — driving and twenty\tfive items.  ";
    let expected = "\t🧪  cafe\u{301}\nwe test self-driving and 25 items.  ";
    assert_eq!(correct_programmatic(input), expected);
}

#[test]
fn heuristic_tokens_slice_the_original_utf8() {
    let input = " \t🧪  cafe\u{301}\n—\u{2003}ten\t";
    let tokens = tokenize_with_pos_heuristic(input);
    let spans: Vec<_> = tokens.iter().map(|t| (t.start, t.end)).collect();
    assert_eq!(spans, [(0, 0), (2, 6), (8, 14), (15, 18), (21, 24), (25, 25)]);
    assert_eq!(tokens[3].tag, POSTag::Punctuation);
    for token in tokens {
        assert_eq!(&input[token.start as usize..token.end as usize], token.text);
    }
}

#[test]
fn unicode_punctuation_remains_a_matching_boundary() {
    assert_eq!(correct_programmatic("twenty … five items"), "20 … five items");
    assert_eq!(correct_programmatic("we … we did it"), "we … we did it");
    assert_eq!(correct_programmatic("we … … waited"), "we … … waited");
    assert_eq!(correct_programmatic("we — — waited"), "we — — waited");
    assert_eq!(correct_programmatic("é é"), "é é");
}

#[test]
fn explicit_number_tags_survive_the_programmatic_ffi() {
    let tokens = vec![
        POSToken::new("75".into(), POSTag::Number, 0, 2),
        POSToken::new("point".into(), POSTag::Noun, 3, 8),
        POSToken::new("8".into(), POSTag::Number, 9, 10),
    ];
    assert_eq!(correct_programmatic_with_tokens("75 point 8", tokens), "75.8");
}

#[test]
fn dash_matrix_preserves_protected_text_and_is_idempotent() {
    let classes: &[(&str, &[(&str, &str)])] = &[
        ("CLI flags and separators", &[
            ("run -v", "run -v"),
            ("run -v -v", "run -v -v"),
            ("git log --oneline", "git log --oneline"),
            ("--", "--"),
            ("foo -- bar", "foo -- bar"),
            ("cmd --pre - order", "cmd --pre - order"),
            ("end -to - end", "end -to - end"),
        ]),
        ("signs", &[
            ("is -5", "is -5"),
            ("(-5)", "(-5)"),
            ("x = -5", "x = -5"),
            ("-3.5°C", "-3.5°C"),
            ("is –5", "is –5"),
            ("is —5", "is —5"),
        ]),
        ("arithmetic", &[
            ("5 - 10 = -5", "5 - 10 = -5"),
            ("10 - 10 = 0", "10 - 10 = 0"),
            ("5 - 10 kg", "5 - 10 kg"),
            ("x - y", "x - y"),
            ("x - it multiplies y", "x - it multiplies y"),
            ("1e-5", "1e-5"),
        ]),
        ("identifiers", &[
            ("8-bit COVID-19 C-130 UTF-8 M4-Pro", "8-bit COVID-19 C-130 UTF-8 M4-Pro"),
            ("COVID–19 and M4—Pro", "COVID–19 and M4—Pro"),
            ("pre - build_id", "pre - build_id"),
            ("pages 5 - 10-bit", "pages 5 - 10-bit"),
        ]),
        ("lists", &[
            ("- 5 items", "- 5 items"),
            ("- first item", "- first item"),
            ("  - item\n  - another item", "  - item\n  - another item"),
            ("read pre\r\n- order now", "read pre\r\n- order now"),
        ]),
        ("ambiguous pairs", &[
            ("Monday - Friday", "Monday - Friday"),
            ("Monday – Friday", "Monday – Friday"),
            ("red - blue", "red - blue"),
            ("red — blue gradient", "red — blue gradient"),
            ("walk over - there", "walk over - there"),
        ]),
        ("lexical compounds", &[
            ("Self – driving car", "Self-driving car"),
            ("well — known fact", "well-known fact"),
            ("a non- profit.", "a non-profit."),
            ("full - time", "full-time"),
            ("pre; - order", "pre; - order"),
        ]),
        ("multi-hyphen compounds", &[
            ("end - to - end", "end-to-end"),
            ("end-to — end", "end-to-end"),
            ("state – of-the — art.", "state-of-the-art."),
        ]),
        ("number compounds", &[
            ("seventy – six", "76"),
            ("forty — two minutes", "42 minutes"),
            ("a one - year term", "a one-year term"),
            ("a ten - minute break", "a ten-minute break"),
        ]),
        ("explicit numeric ranges", &[
            ("pages 5 - 10", "pages 5–10"),
            ("lines 12 — 15.", "lines 12–15."),
            ("pages 5 — 10 = -5", "pages 5 — 10 = -5"),
        ]),
        ("clock ranges", &[
            ("9:00 – 5:00", "9:00–5:00"),
            ("(09:30 - 17:00), please", "(09:30–17:00), please"),
            ("9:00 - 5:00 = 4:00", "9:00 - 5:00 = 4:00"),
            ("99:00 - 5:00", "99:00 - 5:00"),
        ]),
        ("prose and UTF-8 spans", &[
            ("He went home - and never came back", "He went home — and never came back"),
            ("It failed—but we tried again", "It failed — but we tried again"),
            ("We left—the rain was heavy", "We left — the rain was heavy"),
            ("We tried\t–\u{2003}it worked.", "We tried — it worked."),
            ("🧪 café\u{301}\tself — driving\nread pages 5 - 10", "🧪 café\u{301}\tself-driving\nread pages 5–10"),
            ("we — — waited", "we — — waited"),
        ]),
    ];
    for (class, cases) in classes {
        for (input, expected) in *cases {
            let result = correct_programmatic(input);
            assert_eq!(result, *expected, "{class}: {input:?}");
            assert_eq!(correct_programmatic(&result), result, "{class}: {input:?}");
            // The full grammar path joins tokens with spaces before checking dashes.
            if input == expected && !input.contains(['\r', '\n']) {
                assert_eq!(
                    correct_full_simple(input, Category::all()),
                    *input,
                    "{class}: {input:?}"
                );
            }
        }
    }
}

#[test]
fn suspended_hyphens_are_preserved() {
    let cases = ["short- and long-term", "pre- and post-war", "pre- or post-war", "pre- nor post-war"];
    assert_eq!(cases.map(correct_programmatic), cases);
    assert_eq!(
        cases.map(|input| correct_full_simple(input, Category::all())),
        cases
    );
}

#[test]
fn protections_apply_to_every_dash_in_a_compound_chain() {
    let cases = [
        "cmd --end - to - end",
        "end - to -end",
        "end- to - end",
        "end - to —end",
        "end - to - end = 0",
        "0 = end - to - end",
        "state - of - the - art + 1",
    ];
    assert_eq!(cases.map(correct_programmatic), cases);
    assert_eq!(
        cases.map(|input| correct_full_simple(input, Category::all())),
        cases
    );
}

#[test]
fn grammar_pass_tightens_spoken_numbers_before_conversion() {
    let input = "seventy – six";
    let tightened = correct_full_simple(input, vec![Category::Grammar]);
    assert_eq!(tightened, "seventy-six");
    assert_eq!(correct_full_simple(&tightened, vec![Category::Grammar]), tightened);
    assert_eq!(correct_full_simple(input, Category::all()), "76");
}

#[test]
fn number_context_disambiguates_written_technical_text() {
    let cases = [
        ("one bit of advice", "one bit of advice"),
        ("a two-bit hustler", "a two-bit hustler"),
        ("an eight-bit integer", "an 8-bit integer"),
        ("set it to eight bit", "set it to 8-bit"),
        ("three point five Gb", "3.5 Gb"),
        (
            "use port eight zero eight zero for HTTP",
            "use port 8080 for HTTP",
        ),
        ("before nineteen twenty", "before 1920"),
        ("at nineteen twenty", "at 19:20"),
        (
            "version one point twenty point release",
            "version one point twenty point release",
        ),
        (
            "type \x60yooz --timeout twenty seconds\x60 below",
            "type \x60yooz --timeout twenty seconds\x60 below",
        ),
        ("three\npoint five", "three\npoint five"),
    ];
    for (input, expected) in cases {
        let output = correct_programmatic(input);
        assert_eq!(output, expected, "{input:?}");
        assert_eq!(correct_programmatic(&output), expected, "{input:?}");
    }
}

#[test]
fn g1_golden_suite() {
    use std::collections::{BTreeMap, HashSet};

    // Each JSON row is [sub-pattern, input, expected, destructive-if-changed].
    // The checked-in fixture uses unescaped strings and one row per line so the
    // test can read it without changing the manifest or adding a JSON dependency.
    let fixture = include_str!("g1_golden_suite.json");
    let row = regex::Regex::new(r#"^  \["([^"\\]*)", "([^"\\]*)", "([^"\\]*)", (true|false)\],?$"#)
        .unwrap();
    let records = fixture
        .strip_prefix("[\n")
        .unwrap()
        .strip_suffix("\n]\n")
        .unwrap();
    let mut inputs = HashSet::new();
    let mut precision = BTreeMap::<&str, (usize, usize)>::new();
    let mut misses = Vec::new();
    let mut destructive = 0;
    let mut idempotent = 0;
    for record in records.lines() {
        let (_, [pattern, input, expected, protected]) = row.captures(record).unwrap().extract();
        assert!(inputs.insert(input), "duplicate G1 input: {input:?}");
        let output = correct_programmatic(input);
        let exact = output == expected;
        if !exact {
            misses.push(format!(
                "{pattern}: {input:?} → {output:?}, expected {expected:?}"
            ));
        }
        let (correct_edits, edits) = precision.entry(pattern).or_default();
        if output != input {
            *edits += 1;
            *correct_edits += usize::from(exact);
            destructive += usize::from(protected == "true");
        }
        idempotent += usize::from(correct_programmatic(&output) == output);
    }

    let total = inputs.len();
    let exact = total - misses.len();
    let score = 100.0 * exact as f64 / total as f64;
    println!("G1: {exact}/{total} exact ({score:.1}%), {destructive} destructive edits, {idempotent}/{total} idempotent");
    for (pattern, (correct_edits, edits)) in &precision {
        println!("  {pattern}: {correct_edits}/{edits} correct edits");
    }
    assert_eq!(total, 200);
    assert_eq!(idempotent, total, "G1 must be idempotent");
    assert_eq!(destructive, 0, "{misses:#?}");
    assert!(100 * exact >= 98 * total, "{misses:#?}");
    for (pattern, (correct_edits, edits)) in precision {
        assert!(100 * correct_edits >= 95 * edits, "{pattern}: {misses:#?}");
    }
}
