//! Exercise the same UniFFI buffers and entry points as the generated Swift client.

use uniffi::{Lift, Lower, RustBuffer, RustCallStatus, RustCallStatusCode};
use yooz_text_cleanup::{
    tokenize_with_pos_heuristic, uniffi_yooz_text_cleanup_fn_func_correct_grammar_full,
    uniffi_yooz_text_cleanup_fn_func_correct_grammar_full_simple,
    uniffi_yooz_text_cleanup_fn_func_correct_with_programmatic_rules, Category, Language, POSTag,
    UniFfiTag,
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
    let mut status = RustCallStatus::default();
    let result = uniffi_yooz_text_cleanup_fn_func_correct_with_programmatic_rules(
        lower(tokenize_with_pos_heuristic(input)),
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
}
