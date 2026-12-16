//! Programmatic Rules Engine
//!
//! Implements rules that can't be expressed in XML patterns, inspired by
//! LanguageTool's Java-based rules. These rules require programmatic logic
//! like comparing adjacent tokens, maintaining state, or complex conditions.
//!
//! ## Architecture (mirrors LanguageTool's Java design)
//!
//! ```text
//! LanguageTool Java          →  Rust Implementation
//! ─────────────────────────────────────────────────
//! Rule (abstract class)      →  ProgrammaticRule (trait)
//! RuleMatch                  →  RuleMatch (struct)
//! AnalyzedSentence           →  AnalyzedSentence (struct)
//! AnalyzedTokenReadings      →  POSToken (from pos.rs)
//! JLanguageTool.check()      →  ProgrammaticRuleEngine.correct()
//! ```
//!
//! ## Implemented Rules
//!
//! - `WordRepeatRule`: Detects repeated consecutive words ("to to" → "to")
//! - `DashNormalizationRule`: Distinguishes compound hyphens, ranges, and clause dashes
//! - `SpokenNumberConversionRule`: Converts spoken numbers to digits ("twenty five" → "25")
//!
//! ## Adding New Rules
//!
//! 1. Implement the `ProgrammaticRule` trait
//! 2. Add the rule to `ProgrammaticRuleEngine::new()`
//! 3. Add tests for correct/incorrect examples

use crate::pos::{tokenize_with_pos_heuristic, POSTag, POSToken};
use crate::Category;
use regex::{Match, Regex};
use std::{borrow::Cow, cmp::Reverse, collections::HashSet, sync::OnceLock};

// ============================================================================
// Match Types (mirrors LanguageTool's RuleMatch.Type)
// ============================================================================

/// Type of match, mirroring LanguageTool's RuleMatch.Type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MatchType {
    /// Unknown word (spelling error)
    UnknownWord,
    /// A hint/suggestion, not necessarily an error
    Hint,
    /// Other type of match (default)
    #[default]
    Other,
}

// ============================================================================
// Rule Example (mirrors LanguageTool's IncorrectExample/CorrectExample)
// ============================================================================

/// Example sentence demonstrating a rule
#[derive(Debug, Clone)]
pub struct RuleExample {
    /// The example sentence
    pub sentence: String,
    /// Whether this is a correct example (true) or incorrect example (false)
    pub is_correct: bool,
    /// For incorrect examples, the expected correction (if any)
    pub correction: Option<String>,
}

impl RuleExample {
    /// Create a correct example
    pub fn correct(sentence: impl Into<String>) -> Self {
        Self {
            sentence: sentence.into(),
            is_correct: true,
            correction: None,
        }
    }

    /// Create an incorrect example with expected correction
    pub fn incorrect(sentence: impl Into<String>, correction: impl Into<String>) -> Self {
        Self {
            sentence: sentence.into(),
            is_correct: false,
            correction: Some(correction.into()),
        }
    }
}

// ============================================================================
// Rule Match (mirrors LanguageTool's RuleMatch)
// ============================================================================

/// A match found by a programmatic rule
///
/// Mirrors LanguageTool's RuleMatch class with the most commonly used fields.
#[derive(Debug, Clone)]
pub struct RuleMatch {
    /// Unique identifier for the rule that found this match
    pub rule_id: String,

    /// Start position in the original text (byte offset)
    pub start: usize,

    /// End position in the original text (byte offset)
    pub end: usize,

    /// Human-readable message explaining the issue
    /// May contain `<suggestion>...</suggestion>` tags for inline suggestions
    pub message: String,

    /// Short message for UI menus (optional)
    pub short_message: Option<String>,

    /// Suggested replacements (first is preferred)
    pub suggestions: Vec<String>,

    /// Type of match (UnknownWord, Hint, Other)
    pub match_type: MatchType,

    /// Whether this match can be auto-corrected without user confirmation
    pub auto_correct: bool,

    /// URL for more information about this error (optional)
    pub url: Option<String>,
}

impl RuleMatch {
    /// Create a new RuleMatch with required fields
    pub fn new(rule_id: impl Into<String>, start: usize, end: usize, message: impl Into<String>) -> Self {
        Self {
            rule_id: rule_id.into(),
            start,
            end,
            message: message.into(),
            short_message: None,
            suggestions: Vec::new(),
            match_type: MatchType::Other,
            auto_correct: false,
            url: None,
        }
    }

    /// Builder pattern: add suggestions
    pub fn with_suggestions(mut self, suggestions: Vec<String>) -> Self {
        self.suggestions = suggestions;
        self
    }

    /// Builder pattern: set short message
    pub fn with_short_message(mut self, msg: impl Into<String>) -> Self {
        self.short_message = Some(msg.into());
        self
    }

    /// Builder pattern: set match type
    pub fn with_type(mut self, match_type: MatchType) -> Self {
        self.match_type = match_type;
        self
    }

    /// Builder pattern: mark as auto-correctable
    pub fn with_auto_correct(mut self) -> Self {
        self.auto_correct = true;
        self
    }

    /// Builder pattern: set URL
    pub fn with_url(mut self, url: impl Into<String>) -> Self {
        self.url = Some(url.into());
        self
    }
}

// ============================================================================
// Analyzed Sentence (mirrors LanguageTool's AnalyzedSentence)
// ============================================================================

/// A sentence with analyzed tokens
///
/// Provides convenient access methods similar to LanguageTool's AnalyzedSentence.
pub struct AnalyzedSentence<'a> {
    /// Original text
    pub text: &'a str,

    /// Cached matching tokens (excludes whitespace, ASCII punctuation, markers)
    word_tokens: Vec<&'a POSToken>,

    /// Cached lowercase token set for fast lookup
    token_set: HashSet<String>,
}

impl<'a> AnalyzedSentence<'a> {
    /// Create from tokens and original text
    pub fn new(tokens: &'a [POSToken], text: &'a str) -> Self {
        let word_tokens: Vec<&POSToken> = tokens
            .iter()
            .filter(|t| {
                !t.text.is_empty()
                    && match t.tag {
                        POSTag::SentenceStart | POSTag::SentenceEnd => false,
                        // Keep Unicode punctuation as a boundary between words.
                        POSTag::Punctuation => !t.text.is_ascii(),
                        _ => true,
                    }
            })
            .collect();

        let token_set: HashSet<String> = word_tokens.iter()
            .map(|t| t.text.to_lowercase())
            .collect();

        Self {
            text,
            word_tokens,
            token_set,
        }
    }

    /// Get matching tokens, including Unicode punctuation boundaries
    pub fn get_tokens_without_whitespace(&self) -> &[&POSToken] {
        &self.word_tokens
    }

    /// Get number of word tokens
    pub fn token_count(&self) -> usize {
        self.word_tokens.len()
    }

    /// Check if a word (lowercase) exists in the sentence
    pub fn contains_word(&self, word: &str) -> bool {
        self.token_set.contains(&word.to_lowercase())
    }

    /// Get token at index (word tokens only)
    pub fn get_token(&self, index: usize) -> Option<&POSToken> {
        self.word_tokens.get(index).copied()
    }

    /// Get original text
    pub fn get_text(&self) -> &str {
        self.text
    }
}

// ============================================================================
// Programmatic Rule Trait (mirrors LanguageTool's Rule abstract class)
// ============================================================================

/// Trait for programmatic grammar rules
///
/// Mirrors LanguageTool's Rule abstract class. Rules implementing this trait
/// can use full programmatic logic to detect and fix grammar issues.
///
/// ## Required Methods (from Java's abstract Rule)
/// - `id()` - Unique identifier (Java: getId())
/// - `category()` - Category used to select the rule
/// - `description()` - Short description (Java: getDescription())
/// - `check()` - Main matching logic (Java: match(AnalyzedSentence))
///
/// ## Optional Methods (with defaults)
/// - `name()` - Human-readable name
/// - `examples()` - Correct/incorrect examples
/// - `url()` - Link to more information
/// - `is_default_on()` - Whether enabled by default
/// - `is_goal_specific()` - Whether rule is context-dependent
pub trait ProgrammaticRule: Send + Sync {
    // ========== Required Methods ==========

    /// Unique identifier for this rule (e.g., "WORD_REPEAT")
    /// Must use only A-Z and underscores, matching LanguageTool conventions.
    fn id(&self) -> &str;

    /// Category that enables this rule during correction.
    fn category(&self) -> Category;

    /// Short description of what this rule checks
    /// Should be in the target language's idiom.
    fn description(&self) -> &str;

    /// Check tokens and return any matches found
    ///
    /// This is the main method that implements the rule's logic.
    /// Mirrors LanguageTool's `Rule.match(AnalyzedSentence)`.
    fn check(&self, sentence: &AnalyzedSentence) -> Vec<RuleMatch>;

    // ========== Optional Methods with Defaults ==========

    /// Human-readable name for this rule (defaults to description)
    fn name(&self) -> &str {
        self.description()
    }

    /// Get correct and incorrect examples for this rule
    fn examples(&self) -> Vec<RuleExample> {
        Vec::new()
    }

    /// URL for more information about this rule
    fn url(&self) -> Option<&str> {
        None
    }

    /// Whether this rule is enabled by default
    fn is_default_on(&self) -> bool {
        true
    }

    /// Whether this rule is goal-specific (context-dependent)
    fn is_goal_specific(&self) -> bool {
        false
    }

    /// Minimum number of previous matches before this rule triggers
    fn min_prev_matches(&self) -> usize {
        0
    }
}

// ============================================================================
// Word Repeat Rule
// ============================================================================

/// Detects and removes repeated consecutive words
///
/// Based on LanguageTool's EnglishWordRepeatRule (Java).
/// Examples: "to to" → "to", "we we" → "we"
///
/// Has exception lists for intentionally repeated words:
/// - Emphasis: "very very", "really really"
/// - Valid grammar: "had had" (past perfect)
/// - Interjections: "ha ha", "no no"
/// - Proper nouns: "Bora Bora", "Walla Walla"
pub struct WordRepeatRule {
    /// Words that CAN be intentionally repeated (don't flag these)
    allowed_repetitions: HashSet<&'static str>,
}

impl Default for WordRepeatRule {
    fn default() -> Self {
        Self::new()
    }
}

impl WordRepeatRule {
    /// Create a new WordRepeatRule with standard exception lists
    pub fn new() -> Self {
        let allowed = [
            // Emphasis words
            "very", "really", "so", "much", "many", "more", "most", "too",
            "well", "now", "just", "even", "only", "still", "ever", "never",
            "always", "often", "soon", "long", "far", "way", "right",

            // Valid grammar constructions
            "had",      // "had had" - past perfect
            "that",     // "that that" - conjunction + demonstrative

            // Interjections and onomatopoeia
            "ha", "ho", "he", "hi", "hey", "huh",
            "oh", "ah", "uh", "um", "er", "eh",
            "no", "yes", "yeah", "yep", "nope", "ok", "okay",
            "wow", "whoa", "ooh", "aah", "ow", "ouch",
            "shh", "ssh", "psst", "tsk",
            "la", "da", "na", "ba",
            "cha", "chi",
            "tick", "tock", "knock", "bang", "boom", "pop", "click",
            "blah", "yada", "yadda",
            "woof", "meow", "moo", "baa", "oink", "quack",
            "beep", "boop", "ding", "dong", "ring",
            "hip", "rah", "ole",

            // Number words that form valid year patterns (e.g., "twenty twenty" -> 2026)
            "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",

            // Proper nouns (places, names that repeat)
            "bora",     // Bora Bora
            "walla",    // Walla Walla
            "pago",     // Pago Pago
            "baden",    // Baden-Baden
            "duran",    // Duran Duran
            "tom",      // Tom Tom (GPS)
            "sing",     // Sing Sing (prison)
            "aye",      // Aye aye
            "bye",      // Bye bye
            "night",    // Night night
            "chop",     // Chop chop
            "go",       // Go go (dancers)
        ].into_iter().collect();

        Self {
            allowed_repetitions: allowed,
        }
    }

    /// Check if a word is allowed to be repeated
    fn is_allowed_repetition(&self, word: &str) -> bool {
        self.allowed_repetitions.contains(word.to_lowercase().as_str())
    }

    fn repeats_positional_digit(tokens: &[&POSToken], index: usize) -> bool {
        let is_digit = |word: &str| {
            digit(&word.to_ascii_lowercase()).is_some() || word.len() == 1 && is_ascii_integer(word)
        };
        is_digit(&tokens[index].text)
            && tokens[..index]
                .iter()
                .rev()
                .find(|token| !is_digit(&token.text) && !token.text.eq_ignore_ascii_case("oh"))
                .is_some_and(|token| {
                    matches!(
                        token.text.to_ascii_lowercase().as_str(),
                        "point" | "dot" | "port" | "build" | "issue" | "ticket"
                    )
                })
    }
}

impl ProgrammaticRule for WordRepeatRule {
    fn id(&self) -> &str {
        "WORD_REPEAT"
    }

    fn category(&self) -> Category {
        Category::Grammar
    }

    fn description(&self) -> &str {
        "Checks for repeated consecutive words"
    }

    fn name(&self) -> &str {
        "Word Repeat Rule"
    }

    fn examples(&self) -> Vec<RuleExample> {
        vec![
            RuleExample::incorrect("we need to to understand", "we need to understand"),
            RuleExample::incorrect("I I think so", "I think so"),
            RuleExample::correct("I am very very happy"),  // Emphasis allowed
            RuleExample::correct("I had had enough"),      // Past perfect allowed
            RuleExample::correct("ha ha that's funny"),    // Interjection allowed
        ]
    }

    fn url(&self) -> Option<&str> {
        Some("https://community.languagetool.org/rule/show/ENGLISH_WORD_REPEAT_RULE")
    }

    fn check(&self, sentence: &AnalyzedSentence) -> Vec<RuleMatch> {
        let mut matches = Vec::new();
        let word_tokens = sentence.get_tokens_without_whitespace();

        if word_tokens.len() < 2 {
            return matches;
        }

        let mut i = 1;
        while i < word_tokens.len() {
            let current = word_tokens[i];
            let previous = word_tokens[i - 1];

            // ASCII punctuation can be absent from word_tokens. Identical
            // operands on either side of a dash are not a repeated word.
            if current.tag == POSTag::Punctuation
                || previous.tag == POSTag::Punctuation
                || current.text.contains(is_dash)
                || sentence
                    .text
                    .get(previous.end as usize..current.start as usize)
                    .is_some_and(|gap| gap.contains(is_dash))
            {
                i += 1;
                continue;
            }
            // Check if same word (case-insensitive)
            if current.text.to_lowercase() == previous.text.to_lowercase() {
                // Skip if it's an allowed repetition
                if self.is_allowed_repetition(&current.text) || Self::repeats_positional_digit(word_tokens, i) {
                    i += 1;
                    continue;
                }

                // Skip single-character words except "I" (which commonly repeats in speech errors: "I I think")
                // Single letters like "A" or "B" are likely initials or abbreviations, not repetition errors
                if current.text.chars().count() == 1 && current.text.to_lowercase() != "i" {
                    i += 1;
                    continue;
                }

                // Skip if all caps (likely acronym or intentional)
                if current.text == current.text.to_uppercase() && current.text.len() > 1
                   && current.text.chars().all(|c| c.is_alphabetic()) {
                    i += 1;
                    continue;
                }

                // Found a repeated word - create match for the duplicate
                // Range: end of first word to end of second word
                // May include intervening whitespace depending on tokenizer behavior
                // Empty string suggestion removes both the duplicate and any whitespace
                matches.push(
                    RuleMatch::new(
                        self.id(),
                        previous.end as usize,
                        current.end as usize,
                        format!("Repeated word: '{}'", current.text),
                    )
                    .with_suggestions(vec!["".to_string()])
                    .with_short_message("Repeated word")
                    .with_auto_correct()
                );

                // Skip ahead to avoid flagging the same word again
                // (handles cases like "to to to" → one fix at a time)
                i += 1;
            }

            i += 1;
        }

        matches
    }
}

// ============================================================================
// Spoken Number Conversion Rule
// ============================================================================

/// Formats spoken numbers after dash normalization. The parser only advances
/// through recognized number states. Context determines whether the resulting
/// span is licensed and how its unit, if any, is displayed.
pub struct SpokenNumberConversionRule {
    symbol_formatting: bool,
}

impl Default for SpokenNumberConversionRule {
    fn default() -> Self {
        Self::new()
    }
}

fn digit(word: &str) -> Option<u32> {
    const WORDS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    WORDS
        .iter()
        .position(|&name| name == word)
        .map(|value| value as u32)
}

fn small_number(word: &str) -> Option<u32> {
    const TEENS: [&str; 10] = [
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    digit(word)
        .or_else(|| {
            TEENS
                .iter()
                .position(|&name| name == word)
                .map(|i| 10 + i as u32)
        })
        .or_else(|| {
            TENS.iter()
                .position(|&name| name == word)
                .map(|i| 20 + 10 * i as u32)
        })
}

fn is_tens(value: u32) -> bool {
    (20..100).contains(&value) && value.is_multiple_of(10)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NumberEvidence {
    Incomplete,
    Single,
    Cardinal,
    Explicit,
}

struct ParsedNumber {
    digits: String,
    end: usize,
    evidence: NumberEvidence,
}

struct NumberWord<'a> {
    raw: Match<'a>,
    word: String,
    start: usize,
    end: usize,
    in_code: bool,
    in_math: bool,
}

struct NumberLine<'a> {
    source: &'a str,
    words: Vec<NumberWord<'a>>,
}

impl<'a> NumberLine<'a> {
    fn new(line: &'a str) -> Self {
        static CHUNKS: OnceLock<Regex> = OnceLock::new();
        let chunks = CHUNKS.get_or_init(|| Regex::new(r"\S+").unwrap());
        let mut in_code = false;
        let words = chunks
            .find_iter(line)
            .map(|raw| {
                let chunk = raw.as_str();
                let after_open = chunk.trim_start_matches(['(', '[', '{', '"', '“', '‘', '«']);
                let word = after_open.trim_end_matches([
                    '.', ',', ';', ':', '!', '?', ')', ']', '}', '"', '”', '’', '»',
                ]);
                let start = raw.end() - after_open.len();
                let token = NumberWord {
                    raw,
                    word: word.to_ascii_lowercase(),
                    start,
                    end: start + word.len(),
                    in_code: in_code || chunk.contains('\u{60}'),
                    in_math: false,
                };
                if chunk.bytes().filter(|&byte| byte == b'\x60').count() % 2 == 1 {
                    in_code = !in_code;
                }
                token
            })
            .collect();
        let mut line = Self {
            source: line,
            words,
        };
        line.mark_math_operands();
        line
    }

    fn at(&self, index: usize) -> &str {
        self.words
            .get(index)
            .map_or("", |token| token.word.as_str())
    }

    /// Only syntactically adjacent words can form a multipart number or supply context.
    fn after(&self, index: usize) -> &str {
        let Some(left) = index.checked_sub(1).and_then(|i| self.words.get(i)) else {
            return "";
        };
        let Some(right) = self.words.get(index) else {
            return "";
        };
        if left.end == left.raw.end() && right.start == right.raw.start() && !right.in_code {
            &right.word
        } else {
            ""
        }
    }

    fn before(&self, index: usize) -> &str {
        if self.after(index).is_empty() {
            return "";
        }
        self.at(index - 1)
    }

    fn has_boundary_after(&self, index: usize) -> bool {
        self.words
            .get(index - 1)
            .is_some_and(|token| token.end < token.raw.end())
            || index == self.words.len()
    }

    fn protected(&self, start: usize, end: usize) -> bool {
        let first = &self.words[start];
        if first.in_code {
            return true;
        }
        let before = start.checked_sub(1).and_then(|i| self.words.get(i));
        let after = self.words.get(end);
        if [before, after]
            .into_iter()
            .flatten()
            .any(|token| contains_math_operator(token.raw))
        {
            return true;
        }
        if self.words[start..end].iter().any(|token| token.in_math) {
            return true;
        }

        // Leave signed operands, subtraction, and suspended hyphens intact.
        if before.is_some_and(|token| {
            token.raw.as_str().ends_with(['-', '−'])
                || token.word.starts_with("--")
                || token.word.strip_prefix('-').is_some_and(|flag| {
                    flag.starts_with(char::is_alphabetic)
                        && flag
                            .bytes()
                            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
                })
                || token
                    .word
                    .strip_prefix(['-', '−', '+'])
                    .is_some_and(|operand| small_number(operand).is_some())
        }) || after.is_some_and(|token| token.raw.as_str().starts_with(['-', '−']))
        {
            return true;
        }

        // Never rewrite the prefix of a longer compound, e.g. "twenty one-year-old".
        self.after(end)
            .split_once(['-', '‐', '‑', '–', '—'])
            .is_some_and(|(left, _)| small_number(left).is_some())
    }

    fn mark_math_operands(&mut self) {
        let is_math_word = |word: &str| {
            small_number(word).is_some()
                || is_ascii_integer(word)
                || matches!(
                    word,
                    "plus"
                        | "minus"
                        | "times"
                        | "divided"
                        | "by"
                        | "equals"
                        | "point"
                        | "dot"
                        | "hundred"
                        | "thousand"
                )
        };
        // A symbol can be separated from a number by spoken operators, as in
        // "x = twenty plus ten". Mark each adjacent operand run once per side.
        for index in 0..self.words.len() {
            if !contains_math_operator(self.words[index].raw) {
                continue;
            }
            for i in (0..index).rev() {
                if self.after(i + 1).is_empty() || !is_math_word(self.at(i)) {
                    break;
                }
                self.words[i].in_math = true;
            }
            for i in index + 1..self.words.len() {
                if !is_math_word(self.after(i)) {
                    break;
                }
                self.words[i].in_math = true;
            }
        }
    }

    fn under_hundred(&self, word: &str, start: usize) -> Option<(u32, usize)> {
        if let Some((left, right)) = word.split_once(['-', '‐', '‑', '–', '—']) {
            let tens = small_number(left).filter(|&value| is_tens(value))?;
            return Some((tens + digit(right).filter(|&value| value != 0)?, start + 1));
        }

        let value = small_number(word)?;
        if is_tens(value) {
            let next = self.after(start + 1);
            let step = if matches!(next, "-" | "‐" | "‑" | "–" | "—") {
                2
            } else {
                1
            };
            if let Some(ones) = digit(self.after(start + step)).filter(|&ones| ones > 0) {
                return Some((value + ones, start + step + 1));
            }
        }
        Some((value, start + 1))
    }

    fn group(&self, word: &str, start: usize) -> Option<(u32, usize)> {
        let (value, end) = self.under_hundred(word, start)?;
        if value == 0 || self.after(end) != "hundred" {
            return Some((value, end));
        }
        let tail = end + 1 + usize::from(self.after(end + 1) == "and");
        if let Some((value_after_hundred, tail_end)) = self.under_hundred(self.after(tail), tail) {
            return Some((100 * value + value_after_hundred, tail_end));
        }
        Some((100 * value, end + 1))
    }

    fn cardinal(&self, word: &str, start: usize) -> Option<(u32, usize)> {
        let (value, end) = self.group(word, start)?;
        if value == 0 || self.after(end) != "thousand" {
            return Some((value, end));
        }
        let tail = end + 1 + usize::from(self.after(end + 1) == "and");
        if let Some((value_after_thousand, tail_end)) = self.group(self.after(tail), tail) {
            return Some((1_000 * value + value_after_thousand, tail_end));
        }
        Some((1_000 * value, end + 1))
    }

    fn year(&self, word: &str, start: usize) -> Option<(u32, usize)> {
        let (suffix, end) = self.under_hundred(self.after(start + 1), start + 1)?;
        match word {
            "nineteen" if suffix >= 11 => Some((1900 + suffix, end)),
            "twenty" if (20..30).contains(&suffix) => Some((2000 + suffix, end)),
            _ => None,
        }
    }

    fn integer(&self, word: &str, start: usize) -> Option<ParsedNumber> {
        if is_ascii_integer(word) {
            let evidence = if word.len() == 1 {
                NumberEvidence::Single
            } else {
                NumberEvidence::Cardinal
            };
            return Some(ParsedNumber {
                digits: word.to_owned(),
                end: start + 1,
                evidence,
            });
        }

        let (value, end) = self
            .year(word, start)
            .or_else(|| self.cardinal(word, start))?;
        let evidence = if value < 10 {
            NumberEvidence::Single
        } else {
            NumberEvidence::Cardinal
        };
        Some(ParsedNumber {
            digits: value.to_string(),
            end,
            evidence,
        })
    }

    fn digit_run(&self, start: usize, first: &str, allow_oh: bool) -> (String, usize) {
        let mut digits = String::new();
        let mut end = start;
        let mut word = first;
        while let Some(value) = digit(word)
            .or_else(|| (allow_oh && word == "oh").then_some(0))
            .or_else(|| {
                (word.len() == 1 && is_ascii_integer(word))
                    .then(|| u32::from(word.as_bytes()[0] - b'0'))
            })
        {
            digits.push(char::from(b'0' + value as u8));
            end += 1;
            word = self.after(end);
        }
        (digits, end)
    }

    fn positional_segment(&self, start: usize) -> Option<(String, usize)> {
        let word = self.after(start);
        let (digits, end) = self.digit_run(start, word, true);
        if digits.len() > 1 || word == "oh" {
            return Some((digits, end));
        }
        if is_ascii_integer(word) {
            return Some((word.to_owned(), start + 1));
        }
        self.cardinal(word, start)
            .map(|(value, end)| (value.to_string(), end))
    }

    fn number(&self, start: usize, head: &str) -> Option<ParsedNumber> {
        let word = self.at(start);
        let positional_id = if matches!(head, "port" | "build" | "issue" | "ticket") {
            let (digits, end) = self.digit_run(start, word, true);
            let licensed = self.structural_tail(end)
                || head == "port" && matches!(self.after(end), "for" | "on" | "with");
            (digits.len() > 1 && licensed).then_some(ParsedNumber {
                digits,
                end,
                evidence: NumberEvidence::Explicit,
            })
        } else {
            None
        };
        let written_decimal = word
            .split_once('.')
            .is_some_and(|(whole, fraction)| is_ascii_integer(whole) && is_ascii_integer(fraction));
        if written_decimal {
            return Some(ParsedNumber {
                digits: word.to_owned(),
                end: start + 1,
                evidence: NumberEvidence::Explicit,
            });
        }
        let mut number = positional_id.or_else(|| self.integer(word, start))?;

        // Positional segments are appended as strings to retain zeros. Only
        // replace the whole chain if every separator has a valid segment.
        while matches!(self.after(number.end), "point" | "dot") {
            let Some((digits, end)) = self.positional_segment(number.end + 1) else {
                number.evidence = NumberEvidence::Incomplete;
                break;
            };
            number.digits.push('.');
            number.digits.push_str(&digits);
            number.end = end;
            number.evidence = NumberEvidence::Explicit;
        }
        Some(number)
    }

    fn meridiem(&self, index: usize) -> Option<(&'static str, usize)> {
        let suffix = match self.after(index) {
            "am" if self.after(index + 1) == "i" => return None,
            "am" | "a.m" => "AM",
            "pm" | "p.m" => "PM",
            _ => return None,
        };
        Some((suffix, index + 1))
    }

    fn structural_tail(&self, end: usize) -> bool {
        self.has_boundary_after(end)
            || matches!(
                self.after(end),
                "of" | "is"
                    | "was"
                    | "has"
                    | "failed"
                    | "passed"
                    | "open"
                    | "closed"
                    | "released"
                    | "starts"
            )
    }

    fn clock(&self, start: usize, head: &str) -> Option<ParsedNumber> {
        let word = self.at(start);
        let hour = small_number(word).or_else(|| {
            (word.len() <= 2 && is_ascii_integer(word)).then(|| word.parse().unwrap())
        })?;
        if hour >= 24 {
            return None;
        }
        let next = start + 1;
        let is_twelve_hour = (1..=12).contains(&hour);
        let clock = |digits, end| ParsedNumber {
            digits,
            end,
            evidence: NumberEvidence::Explicit,
        };
        if is_twelve_hour {
            if let Some((suffix, end)) = self.meridiem(next) {
                return Some(clock(format!("{hour} {suffix}"), end));
            }
        }

        let minute_word = self.after(next);
        let (minute, end) = if matches!(minute_word, "oh" | "zero") {
            (digit(self.after(next + 1))?, next + 2)
        } else if minute_word.len() == 2 && is_ascii_integer(minute_word) {
            (minute_word.parse().ok()?, next + 1)
        } else {
            let (minute, end) = self.under_hundred(minute_word, next)?;
            if minute < 10 {
                return None;
            }
            (minute, end)
        };
        if minute >= 60 {
            return None;
        }

        let digits = format!("{hour}:{minute:02}");
        if let Some((suffix, end)) = self.meridiem(end) {
            return is_twelve_hour.then(|| clock(format!("{digits} {suffix}"), end));
        }
        let time_head = matches!(head, "at" | "around" | "by" | "before" | "after" | "until");
        let time_tail = matches!(
            self.after(end),
            "today" | "tonight" | "tomorrow" | "yesterday" | "sharp"
        );
        let year = self.year(word, start).is_some();
        let boundary_clock =
            self.has_boundary_after(end) && (head == "at" || !year && (start == 0 || time_head));
        if boundary_clock || time_head && time_tail {
            return Some(clock(digits, end));
        }
        None
    }
}

fn is_ascii_integer(word: &str) -> bool {
    !word.is_empty() && word.bytes().all(|byte| byte.is_ascii_digit())
}

#[derive(Clone, Copy)]
enum NumberUnit {
    Keep,
    Spaced(&'static str),
    Joined(&'static str),
    Dollars,
    Percent,
}

impl NumberUnit {
    fn for_word(word: &str) -> Option<Self> {
        use NumberUnit::*;
        Some(match word {
            "ms" | "millisecond" | "milliseconds" => Spaced("ms"),
            "µs" | "μs" | "microsecond" | "microseconds" => Spaced("µs"),
            "ns" | "nanosecond" | "nanoseconds" => Spaced("ns"),
            "hz" | "hertz" => Spaced("Hz"),
            "khz" | "kilohertz" => Spaced("kHz"),
            "mhz" | "megahertz" => Spaced("MHz"),
            "ghz" | "gigahertz" => Spaced("GHz"),
            "kilobyte" | "kilobytes" => Spaced("KB"),
            "megabyte" | "megabytes" => Spaced("MB"),
            "gigabyte" | "gigabytes" => Spaced("GB"),
            "terabyte" | "terabytes" => Spaced("TB"),
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Spaced("mm"),
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Spaced("cm"),
            "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => Spaced("km"),
            "mg" | "milligram" | "milligrams" => Spaced("mg"),
            "kg" | "kilogram" | "kilograms" => Spaced("kg"),
            "x" => Joined("x"),
            "°" => Joined("°"),
            "dollar" | "dollars" => Dollars,
            "percent" => Percent,
            "cent" | "cents" | "euro" | "euros" | "pound" | "pounds" | "yen" | "gram" | "grams"
            | "liter" | "liters" | "litre" | "litres" | "meter" | "meters" | "metre" | "metres"
            | "mile" | "miles" | "volt" | "volts" | "watt" | "watts" | "amp" | "amps" | "bytes"
            | "bits" | "kb" | "mb" | "gb" | "tb" => Keep,
            _ => return None,
        })
    }
}

impl SpokenNumberConversionRule {
    pub fn new() -> Self {
        Self::with_symbol_formatting(false)
    }

    /// Opt-in for Rust callers. All normal programmatic and FFI entry points
    /// use the default, which retains the words for dollars and percent.
    pub fn with_symbol_formatting(symbol_formatting: bool) -> Self {
        Self { symbol_formatting }
    }

    fn bit_width_context(line: &NumberLine<'_>, end: usize, width: &str) -> bool {
        let tail = line.after(end);
        matches!(
            tail,
            "audio"
                | "color"
                | "data"
                | "depth"
                | "encoding"
                | "integer"
                | "integers"
                | "pixel"
                | "pixels"
                | "precision"
                | "sample"
                | "samples"
                | "video"
                | "architecture"
                | "processor"
                | "register"
                | "value"
                | "values"
        ) || (matches!(width, "8" | "16" | "24" | "32" | "64" | "128")
            && line.has_boundary_after(end))
    }

    fn replacement(&self, line: &NumberLine<'_>, start: usize) -> Option<(String, usize)> {
        let head = line.before(start);
        let word = line.at(start);
        if let Some(bit_number) = word.strip_suffix("-bit") {
            let (value, end) = line.under_hundred(bit_number, start)?;
            return (end == start + 1 && Self::bit_width_context(line, end, &value.to_string()))
                .then(|| (format!("{value}-bit"), end));
        }

        // Try an explicit clock before a standalone cardinal, while retaining
        // conventional spoken years when there is no time context.
        if let Some(clock) = line.clock(start, head) {
            return Some((clock.digits, clock.end));
        }
        let number = line.number(start, head)?;
        let ParsedNumber {
            digits,
            end,
            evidence,
        } = number;
        if evidence == NumberEvidence::Incomplete {
            let first = line.words[start].start;
            let last = line.words[end - 1].end;
            return Some((line.source[first..last].to_owned(), end));
        }
        let tail = line.after(end);
        let next = line.after(end + 1);
        let angle_head = if head == "of" {
            start.checked_sub(1).map_or("", |index| line.before(index))
        } else {
            head
        };
        let unit = match (tail, next) {
            ("bit", _) if Self::bit_width_context(line, end + 1, &digits) => {
                Some((NumberUnit::Joined("-bit"), 1))
            }
            ("degree" | "degrees", "celsius") => Some((NumberUnit::Joined("°C"), 2)),
            ("degree" | "degrees", "fahrenheit") => Some((NumberUnit::Joined("°F"), 2)),
            ("degree" | "degrees", _)
                if matches!(angle_head, "angle" | "rotate" | "tilt" | "turn") =>
            {
                Some((NumberUnit::Joined("°"), 1))
            }
            ("times", "faster" | "slower" | "larger" | "smaller") if digits.contains('.') => {
                Some((NumberUnit::Joined("x"), 1))
            }
            ("second" | "seconds" | "minute" | "minutes" | "hour" | "hours", _)
                if matches!(
                    head,
                    "for" | "after" | "within" | "takes" | "took" | "wait" | "waited"
                ) =>
            {
                Some((NumberUnit::Keep, 1))
            }
            _ => NumberUnit::for_word(tail).map(|unit| (unit, 1)),
        };

        let strong_head = matches!(head, "version" | "macos" | "ios" | "ipados" | "watchos");
        let structural_head = matches!(
            head,
            "build" | "issue" | "port" | "page" | "chapter" | "section" | "ticket" | "line"
        );
        let score = if unit.is_some() || strong_head || structural_head && line.structural_tail(end)
        {
            NumberEvidence::Explicit
        } else {
            evidence
        };
        let excluded = matches!(
            head,
            "this" | "that" | "which" | "every" | "no" | "another" | "each"
        ) || (end == start + 1 && matches!(tail, "of" | "in" | "on" | "at"));
        if score == NumberEvidence::Single || (score == NumberEvidence::Cardinal && excluded) {
            return None;
        }

        // An ambiguous standalone "x" is licensed only by an explicit decimal
        // ratio ("nine point four x"). Leave variable-like uses alone.
        match unit {
            Some((NumberUnit::Spaced(unit), count)) => {
                Some((format!("{digits} {unit}"), end + count))
            }
            Some((NumberUnit::Joined("x"), _)) if !digits.contains('.') => {
                (evidence > NumberEvidence::Single).then_some((digits, end))
            }
            Some((NumberUnit::Joined(unit), count)) => {
                Some((format!("{digits}{unit}"), end + count))
            }
            Some((NumberUnit::Dollars, count)) if self.symbol_formatting => {
                Some((format!("${digits}"), end + count))
            }
            Some((NumberUnit::Percent, count)) if self.symbol_formatting => {
                Some((format!("{digits}%"), end + count))
            }
            _ => Some((digits, end)),
        }
    }
}

impl ProgrammaticRule for SpokenNumberConversionRule {
    fn id(&self) -> &str {
        "SPOKEN_NUMBER_CONVERSION"
    }

    fn category(&self) -> Category {
        Category::Numbers
    }

    fn description(&self) -> &str {
        "Converts spoken number words to digits (e.g., twenty five → 25)"
    }

    fn name(&self) -> &str {
        "Spoken Number Conversion Rule"
    }

    fn examples(&self) -> Vec<RuleExample> {
        vec![
            RuleExample::incorrect("I have twenty five items", "I have 25 items"),
            RuleExample::incorrect("The price is five dollars", "The price is 5 dollars"),
            RuleExample::incorrect("three point zero five", "3.05"),
            RuleExample::incorrect("sixteen kilohertz", "16 kHz"),
            RuleExample::incorrect("meet at three thirty", "meet at 3:30"),
            RuleExample::correct("I have one apple"),
            RuleExample::correct("This one is better"),
            RuleExample::correct("a twenty-one-year-old oak"),
        ]
    }

    fn check(&self, sentence: &AnalyzedSentence) -> Vec<RuleMatch> {
        let mut matches = Vec::new();
        let mut offset = 0;
        for source in sentence.text.split_inclusive(is_line_break) {
            let line = NumberLine::new(source);
            let mut start = 0;
            while start < line.words.len() {
                let Some((replacement, end)) = self.replacement(&line, start) else {
                    start += 1;
                    continue;
                };
                if !line.protected(start, end) {
                    let first = line.words[start].start;
                    let final_word = &line.words[end - 1];
                    let mut last = final_word.end;
                    // The second dot in a.m./p.m. is also the sentence period
                    // at the end of a sentence. Drop it only within a sentence.
                    if matches!(final_word.word.as_str(), "a.m" | "p.m")
                        && &source[last..final_word.raw.end()] == "."
                        && line
                            .words
                            .get(end)
                            .is_some_and(|token| token.raw.as_str().starts_with(char::is_lowercase))
                    {
                        last += 1;
                    }
                    if source[first..last] != replacement {
                        matches.push(
                            RuleMatch::new(
                                self.id(),
                                offset + first,
                                offset + last,
                                self.description(),
                            )
                            .with_suggestions(vec![replacement])
                            .with_short_message("Number conversion")
                            .with_auto_correct(),
                        );
                    }
                }
                start = end;
            }
            offset += source.len();
        }
        matches
    }
}

// ============================================================================
// Dash Normalization Rule (including compound hyphen spacing)
// ============================================================================

fn is_dash(c: char) -> bool {
    matches!(c, '-' | '–' | '—')
}

fn is_single_dash(piece: Match<'_>) -> bool {
    let mut chars = piece.as_str().chars();
    chars.next().is_some_and(is_dash) && chars.next().is_none()
}

fn follows_flag(pieces: &[Match<'_>], word_index: usize) -> bool {
    pieces[..word_index].split_last().is_some_and(|(prefix, preceding)| {
        prefix.end() == pieces[word_index].start()
            && prefix.as_str().starts_with('-')
            && preceding.last().is_none_or(|arg| arg.end() < prefix.start())
    })
}

fn contains_math_operator(piece: Match<'_>) -> bool {
    piece.as_str().contains(['=', '+', '*', '/', '^', '×', '÷', '−'])
}

fn is_line_break(c: char) -> bool {
    matches!(c, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn dash_operand(piece: Match<'_>) -> &str {
    piece
        .as_str()
        .trim_start_matches(['(', '[', '"', '“', '‘'])
        .trim_end_matches(['.', ',', ';', '!', '?', ')', ']', '"', '”', '’'])
}

fn is_prose_word(word: &str) -> bool {
    !word.is_empty()
        && word.chars().next().is_some_and(char::is_alphabetic)
        && word.chars().all(|c| c.is_alphabetic() || matches!(c, '\'' | '’'))
}

fn is_clock(word: &str) -> bool {
    let Some((hours, minutes)) = word.split_once(':') else {
        return false;
    };
    (1..=2).contains(&hours.len())
        && minutes.len() == 2
        && hours.bytes().chain(minutes.bytes()).all(|c| c.is_ascii_digit())
        && hours.parse::<u8>().is_ok_and(|hour| hour < 24)
        && minutes.parse::<u8>().is_ok_and(|minute| minute < 60)
}

/// Pass 2 owns both compound hyphenation and dash typography. It inspects the
/// source rather than POS tokens, since different tokenizers split dashes
/// differently. Matches cover only the dash and its surrounding whitespace.
#[derive(Default)]
pub struct DashNormalizationRule;

impl DashNormalizationRule {
    fn is_compound(left: &str, right: &str) -> bool {
        if !is_prose_word(left) || !is_prose_word(right) {
            return false;
        }
        let left = left.to_ascii_lowercase();
        let right = right.to_ascii_lowercase();
        let right = right.as_str();

        let left = left.as_str();
        let unit = matches!(right, "second" | "minute" | "hour" | "day" | "week" | "month" | "year");
        match left {
            "twenty" | "thirty" | "forty" | "fifty" | "sixty" | "seventy" | "eighty" | "ninety" => {
                unit || matches!(right, "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine")
            }
            "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
            | "ten" | "eleven" | "twelve" | "thirteen" | "fourteen" | "fifteen" | "sixteen"
            | "seventeen" | "eighteen" | "nineteen" => unit,
            // These prefixes can also stand on their own in a clause.
            "well" => right.ends_with("ed") || matches!(right,
                "being" | "known" | "made" | "meaning" | "read" | "written"),
            "over" => matches!(right, "engineered" | "priced" | "simplified" | "sized"),
            "under" => matches!(right, "appreciated" | "funded" | "paid" | "represented"),
            "out" => matches!(right, "patient"),
            "up" => matches!(right, "front" | "market" | "scale"),
            "full" | "part" => right == "time",
            "long" | "short" => right == "term",
            "self" | "co" | "non" | "pre" | "post" | "re" | "anti" | "multi" | "semi"
            | "ex" | "cross" | "counter" | "inter" | "intra" | "mid" | "sub" | "super"
            | "trans" | "ultra" => {
                right.chars().count() > 1 && !matches!(right, "an" | "the" | "of" | "to")
                    && !Self::is_clause_starter(right)
            }
            _ => false,
        }
    }

    fn is_clause_starter(word: &str) -> bool {
        matches!(
            word,
            "and" | "but" | "because" | "yet" | "although" | "however" | "instead" | "then"
                | "i" | "we" | "you" | "he" | "she" | "they" | "it"
                | "is" | "are" | "was" | "were"
        )
    }

    fn is_chain(pieces: &[Match<'_>], index: usize) -> bool {
        const CHAINS: &[&[&str]] = &[
            &["end", "to", "end"],
            &["day", "to", "day"],
            &["one", "on", "one"],
            &["up", "to", "date"],
            &["out", "of", "date"],
            &["state", "of", "the", "art"],
        ];

        CHAINS.iter().any(|words| {
            let len = words.len() * 2 - 1;
            (1..len).step_by(2).any(|dash_offset| {
                let Some(start) = index.checked_sub(dash_offset) else {
                    return false;
                };
                let end = start + len;
                let Some(chain) = pieces.get(start..end) else {
                    return false;
                };

                // Check the entire chain before allowing any of its dashes to change.
                !follows_flag(pieces, start)
                    && !start.checked_sub(1).and_then(|i| pieces.get(i)).copied().is_some_and(contains_math_operator)
                    && !pieces.get(end).copied().is_some_and(contains_math_operator)
                    && chain.windows(3).step_by(2).all(|part| {
                        let dash = part[1];
                        let left_gap = part[0].end() < dash.start();
                        let right_gap = dash.end() < part[2].start();
                        is_single_dash(dash) && left_gap == right_gap
                    })
                    && chain.iter().step_by(2).zip(*words).enumerate().all(|(i, (&piece, word))| {
                        let operand = dash_operand(piece);
                        let raw = piece.as_str();
                        operand.eq_ignore_ascii_case(word)
                            && (i == 0 || raw.starts_with(operand))
                            && (i + 1 == words.len() || raw.ends_with(operand))
                    })
            })
        })
    }

    fn replacement(pieces: &[Match<'_>], index: usize) -> Option<&'static str> {
        let dash = pieces[index];
        let left_index = index.checked_sub(1)?;
        let left = pieces[left_index];
        let right = *pieces.get(index + 1)?;
        let before = index.checked_sub(2).and_then(|i| pieces.get(i)).copied();
        let after = pieces.get(index + 2).copied();
        let left_word = dash_operand(left);
        let right_word = dash_operand(right);
        let left_gap = left.end() < dash.start();
        let right_gap = dash.end() < right.start();

        // Protection takes precedence over every edit. Preserve runs, flags
        // (including an option immediately before this pair), signs, and math.
        if !is_single_dash(dash)
            || (left_gap && !right_gap
                && (dash.as_str() == "-" || right_word.starts_with(char::is_numeric)))
            || follows_flag(pieces, left_index)
            || left_word.is_empty()
            || right_word.is_empty()
            || left_word.ends_with(':')
            || !right.as_str().starts_with(right_word)
            || [before, after].into_iter().flatten().any(contains_math_operator)
        {
            return None;
        }

        let integer = |word: &str| word.bytes().all(|c| c.is_ascii_digit());
        let range_label = before.is_some_and(|piece| {
            matches!(dash_operand(piece).to_ascii_lowercase().as_str(),
                "page" | "pages" | "p" | "pp" | "line" | "lines" | "chapter" | "chapters")
        });
        let touches_other_dash = before.is_some_and(|piece| {
            piece.end() == left.start() && piece.as_str().contains(is_dash)
        }) || after.is_some_and(|piece| {
            right.end() == piece.start() && piece.as_str().contains(is_dash)
        });
        if !touches_other_dash && left.as_str().ends_with(left_word)
            && ((is_clock(left_word) && is_clock(right_word))
                || (range_label && integer(left_word) && integer(right_word)))
        {
            return Some("–");
        }

        let right_lower = right_word.to_ascii_lowercase();
        let suspended = !left_gap && right_gap && matches!(right_lower.as_str(), "or" | "nor");
        if left.as_str().ends_with(left_word)
            && ((!suspended && Self::is_compound(left_word, right_word)) || Self::is_chain(pieces, index))
        {
            return Some("-");
        }

        // Require evidence of a following clause. Bare pairs such as
        // "Monday - Friday" and "red - blue" stay as written.
        let has_clause = after.is_some_and(|piece| is_prose_word(dash_operand(piece)))
            && (Self::is_clause_starter(&right_lower)
                || (matches!(right_lower.as_str(), "a" | "an" | "the" | "this" | "that")
                    && pieces.get(index + 3).is_some_and(|verb| matches!(
                        dash_operand(*verb).to_ascii_lowercase().as_str(),
                        "is" | "are" | "was" | "were" | "has" | "had" | "will" | "would" | "can" | "could"
                    ))));
        if is_prose_word(left_word)
            && left_word.chars().count() > 1
            && has_clause
            && (dash.as_str() != "-" || (left_gap && right_gap))
        {
            return Some(" — ");
        }
        None
    }
}

impl ProgrammaticRule for DashNormalizationRule {
    fn id(&self) -> &str {
        "DASH_NORMALIZATION"
    }

    fn category(&self) -> Category {
        Category::Grammar
    }

    fn description(&self) -> &str {
        "Normalizes compound hyphens, explicit ranges, and prose clause dashes"
    }

    fn check(&self, sentence: &AnalyzedSentence) -> Vec<RuleMatch> {
        static PIECES: OnceLock<Regex> = OnceLock::new();
        let text = sentence.get_text();
        let mut matches = Vec::new();
        if !text.contains(is_dash) {
            return matches;
        }

        let pieces = PIECES.get_or_init(|| Regex::new(r"[^\s–—-]+|[-–—]+").unwrap());
        let mut line_start = 0;
        for line in text.split_inclusive(is_line_break) {
            if line.contains(is_dash) {
                let pieces: Vec<_> = pieces.find_iter(line).collect();
                for (index, piece) in pieces.iter().enumerate() {
                    if !piece.as_str().contains(is_dash) {
                        continue;
                    }
                    if let Some(replacement) = Self::replacement(&pieces, index) {
                        let start = pieces[index - 1].end();
                        let end = pieces[index + 1].start();
                        if &line[start..end] != replacement {
                            matches.push(
                                RuleMatch::new(
                                    self.id(),
                                    line_start + start,
                                    line_start + end,
                                    self.description(),
                                )
                                .with_suggestions(vec![replacement.to_owned()])
                                .with_auto_correct(),
                            );
                        }
                    }
                }
            }
            line_start += line.len();
        }
        matches
    }
}

// ============================================================================
// Programmatic Rule Engine (mirrors LanguageTool's JLanguageTool)
// ============================================================================

/// Engine for running programmatic rules
///
/// Manages a collection of programmatic rules and applies them to text.
/// Complements the XML-based RuleEngine with rules that require code logic.
/// Mirrors LanguageTool's JLanguageTool class for rule management.
pub struct ProgrammaticRuleEngine {
    rules: Vec<Box<dyn ProgrammaticRule>>,
}

impl Default for ProgrammaticRuleEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ProgrammaticRuleEngine {
    /// Create a new engine with default rules
    pub fn new() -> Self {
        // Registration order is correction pass order.
        let rules: Vec<Box<dyn ProgrammaticRule>> = vec![
            Box::new(WordRepeatRule::new()),
            Box::new(DashNormalizationRule),
            Box::new(SpokenNumberConversionRule::new()),
            // Add more rules here as we implement them:
            // Box::new(AvsAnRule::new()),
            // Box::new(EnglishWordRepeatBeginningRule::new()),
            // Box::new(LongSentenceRule::new()),
            // Box::new(EnglishRedundancyRule::new()),
        ];

        Self { rules }
    }

    /// Create an empty engine (for testing or custom rule sets)
    pub fn empty() -> Self {
        Self { rules: Vec::new() }
    }

    /// Append a rule as the final correction pass
    pub fn add_rule(&mut self, rule: Box<dyn ProgrammaticRule>) {
        self.rules.push(rule);
    }

    /// Get the number of registered rules
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    /// Get names of all registered rules
    pub fn rule_names(&self) -> Vec<String> {
        self.rules.iter().map(|r| r.name().to_string()).collect()
    }

    /// Get IDs of all registered rules
    pub fn rule_ids(&self) -> Vec<String> {
        self.rules.iter().map(|r| r.id().to_string()).collect()
    }

    /// Get descriptions of all registered rules
    pub fn rule_descriptions(&self) -> Vec<String> {
        self.rules.iter().map(|r| r.description().to_string()).collect()
    }

    /// Apply all rules and return corrected text
    pub fn correct(&self, tokens: &[POSToken], text: &str) -> String {
        self.correct_with_categories(tokens, text, &Category::all())
    }

    /// Apply the selected rules in order, using byte spans in each pass's input.
    pub fn correct_with_categories(
        &self,
        tokens: &[POSToken],
        text: &str,
        categories: &[Category],
    ) -> String {
        let mut result = text.to_string();
        let mut tokens = Some(Cow::Borrowed(tokens));

        for rule in &self.rules {
            if !rule.is_default_on() || !categories.contains(&rule.category()) {
                continue;
            }

            let current_tokens =
                tokens.get_or_insert_with(|| Cow::Owned(tokenize_with_pos_heuristic(&result)));
            let mut matches = rule.check(&AnalyzedSentence::new(current_tokens, &result));
            matches.sort_by_key(|m| Reverse(m.start));

            // Walking right to left keeps unedited byte spans valid and lets us
            // skip overlaps within this pass.
            let mut unedited_end = result.len();
            for m in matches {
                let Some(suggestion) = m.suggestions.first() else {
                    continue;
                };
                let span = m.start..m.end;
                if m.end <= unedited_end
                    && result
                        .get(span.clone())
                        .is_some_and(|original| original != suggestion)
                {
                    result.replace_range(span, suggestion);
                    unedited_end = m.start;
                    tokens = None;
                }
            }
        }

        result
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens_from_text(text: &str) -> Vec<POSToken> {
        tokenize_with_pos_heuristic(text)
    }

    #[test]
    fn test_word_repeat_basic() {
        let engine = ProgrammaticRuleEngine::new();

        let text = "we need to to understand";
        let tokens = tokens_from_text(text);
        let result = engine.correct(&tokens, text);

        assert_eq!(result, "we need to understand");
    }

    #[test]
    fn test_word_repeat_multiple() {
        let engine = ProgrammaticRuleEngine::new();

        let text = "I I think we we should go";
        let tokens = tokens_from_text(text);
        let result = engine.correct(&tokens, text);

        // May need multiple passes for all duplicates
        let tokens2 = tokens_from_text(&result);
        let result2 = engine.correct(&tokens2, &result);

        assert_eq!(result2, "I think we should go");
    }

    #[test]
    fn test_word_repeat_allowed_very() {
        let engine = ProgrammaticRuleEngine::new();

        let text = "I am very very happy";
        let tokens = tokens_from_text(text);
        let result = engine.correct(&tokens, text);

        // "very very" should be preserved (emphasis)
        assert_eq!(result, "I am very very happy");
    }

    #[test]
    fn test_word_repeat_allowed_had_had() {
        let engine = ProgrammaticRuleEngine::new();

        let text = "I had had enough";
        let tokens = tokens_from_text(text);
        let result = engine.correct(&tokens, text);

        // "had had" should be preserved (past perfect)
        assert_eq!(result, "I had had enough");
    }

    #[test]
    fn test_word_repeat_allowed_ha_ha() {
        let engine = ProgrammaticRuleEngine::new();

        let text = "ha ha that's funny";
        let tokens = tokens_from_text(text);
        let result = engine.correct(&tokens, text);

        // "ha ha" should be preserved (interjection)
        assert_eq!(result, "ha ha that's funny");
    }

    #[test]
    fn test_word_repeat_with_punctuation() {
        let engine = ProgrammaticRuleEngine::new();

        let text = "This is is a test";
        let tokens = tokens_from_text(text);
        let result = engine.correct(&tokens, text);

        assert_eq!(result, "This is a test");
    }

    #[test]
    fn test_rule_engine_info() {
        let engine = ProgrammaticRuleEngine::new();

        assert!(engine.rule_count() >= 1);
        assert!(engine.rule_names().contains(&"Word Repeat Rule".to_string()));
        assert!(engine.rule_ids().contains(&"WORD_REPEAT".to_string()));
    }

    #[test]
    fn test_rule_examples() {
        let rule = WordRepeatRule::new();
        let examples = rule.examples();

        // Should have both correct and incorrect examples
        assert!(examples.iter().any(|e| e.is_correct));
        assert!(examples.iter().any(|e| !e.is_correct));

        // Incorrect examples should have corrections
        for ex in examples.iter().filter(|e| !e.is_correct) {
            assert!(ex.correction.is_some());
        }
    }

    #[test]
    fn test_rule_metadata() {
        let rule = WordRepeatRule::new();

        assert_eq!(rule.id(), "WORD_REPEAT");
        assert!(!rule.description().is_empty());
        assert!(rule.url().is_some());
        assert!(rule.is_default_on());
        assert!(!rule.is_goal_specific());
    }

    #[test]
    fn test_analyzed_sentence() {
        let text = "I need to to go";
        let tokens = tokens_from_text(text);
        let sentence = AnalyzedSentence::new(&tokens, text);

        assert_eq!(sentence.get_text(), text);
        assert!(sentence.token_count() >= 4); // I, need, to, to, go
        assert!(sentence.contains_word("need"));
        assert!(sentence.contains_word("NEED")); // Case insensitive
        assert!(!sentence.contains_word("foo"));
    }

    #[test]
    fn test_match_builder() {
        let m = RuleMatch::new("TEST_RULE", 0, 5, "Test message")
            .with_suggestions(vec!["fix".to_string()])
            .with_short_message("Short")
            .with_type(MatchType::Hint)
            .with_auto_correct()
            .with_url("https://example.com");

        assert_eq!(m.rule_id, "TEST_RULE");
        assert_eq!(m.suggestions, vec!["fix"]);
        assert_eq!(m.short_message, Some("Short".to_string()));
        assert_eq!(m.match_type, MatchType::Hint);
        assert!(m.auto_correct);
        assert_eq!(m.url, Some("https://example.com".to_string()));
    }

    // ========================================================================
    // Spoken Number Conversion Tests
    // ========================================================================

    #[test]
    fn test_spoken_number_rule_registered() {
        let engine = ProgrammaticRuleEngine::new();

        // Verify the rule is registered
        assert_eq!(engine.rule_count(), 3); // WordRepeatRule + DashNormalizationRule + SpokenNumberConversionRule

        let ids = engine.rule_ids();
        assert!(ids.contains(&"SPOKEN_NUMBER_CONVERSION".to_string()));

        let names = engine.rule_names();
        assert!(names.contains(&"Spoken Number Conversion Rule".to_string()));
    }

    // Phase 1B: Basic Conversions Tests

    #[test]
    fn test_number_transitions_consume_the_longest_valid_cardinal() {
        let line = NumberLine::new("one thousand two hundred and forty-three cats");
        let parsed = line.number(0, "").unwrap();
        assert_eq!(parsed.digits, "1243");
        assert_eq!(line.after(parsed.end), "cats");

        let line = NumberLine::new("twenty, one item");
        let parsed = line.number(0, "").unwrap();
        assert_eq!(parsed.digits, "20");
        assert_eq!(parsed.end, 1);
    }

    #[test]
    fn test_symbol_formatting_is_opt_in() {
        let mut opted_in = ProgrammaticRuleEngine::empty();
        opted_in.add_rule(Box::new(
            SpokenNumberConversionRule::with_symbol_formatting(true),
        ));
        let default = ProgrammaticRuleEngine::new();
        for (input, plain, symbols) in [
            (
                "five dollars and five percent",
                "5 dollars and 5 percent",
                "$5 and 5%",
            ),
            (
                "one dollar and 3.5 percent",
                "1 dollar and 3.5 percent",
                "$1 and 3.5%",
            ),
            ("$5 plus 5%", "$5 plus 5%", "$5 plus 5%"),
        ] {
            assert_eq!(default.correct(&tokens_from_text(input), input), plain);
            assert_eq!(opted_in.correct(&tokens_from_text(input), input), symbols);
            assert_eq!(
                opted_in.correct(&tokens_from_text(symbols), symbols),
                symbols
            );
        }
    }

    #[test]
    fn test_single_digits_stay_as_words() {
        // Single digits 0-9 should NOT be converted (Apple dictation convention)
        // They stay as words unless in decimal/version context
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            "I have one apple",
            "Two cats",
            "Three birds",
            "Four dogs",
            "Five items",
            "Six people",
            "Seven days",
            "Eight hours",
            "Nine months",
            "the same one",
            "a later one",
        ];

        for input in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, input, "Should not convert single digit: '{}'", input);
        }
    }

    #[test]
    fn test_single_digits_in_decimal_context() {
        // Single digits SHOULD convert when followed by "point"/"dot" (decimal context)
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("zero point five", "0.5"),
            ("three point fourteen", "3.14"),
            ("one point zero", "1.0"),
            ("zero point one point six", "0.1.6"),
            ("five point two", "5.2"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed decimal context: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_tens() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("Ten items", "10 items"),
            ("Twenty people", "20 people"),
            ("Thirty dollars", "30 dollars"),
            ("Forty minutes", "40 minutes"),
            ("Fifty percent", "50 percent"),
            ("Sixty seconds", "60 seconds"),
            ("Seventy years", "70 years"),
            ("Eighty degrees", "80 degrees"),
            ("Ninety days", "90 days"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_context_exclusions_determiners() {
        let engine = ProgrammaticRuleEngine::new();

        // These should NOT be converted (context exclusions)
        let test_cases = vec![
            "This one is better",
            "That one works",
            "Which one do you want",
            "Every one of them",
            "this two is nice",  // "this two" stays as-is
            "that three options", // "that three" stays as-is
        ];

        for input in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, input, "Should not convert: '{}'", input);
        }
    }

    #[test]
    fn test_compound_exceptions() {
        let engine = ProgrammaticRuleEngine::new();

        // These should NOT be converted (compound word exceptions)
        let test_cases = vec![
            "Everyone is here",
            "Someone called",
            "Anyone can do it",
            "No one knows",
        ];

        for input in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, input, "Should not convert: '{}'", input);
        }
    }

    #[test]
    fn test_case_insensitivity() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Single digits stay as words regardless of case
            ("ONE apple", "ONE apple"),
            ("Two APPLES", "Two APPLES"),
            ("THREE items", "THREE items"),
            // 10+ still converts
            ("TWENTY people", "20 people"),
            ("TEN items", "10 items"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_multiple_numbers_in_sentence() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Single digits (1-9) stay as words
            ("I bought two apples and three oranges", "I bought two apples and three oranges"),
            // 10+ converts
            ("Twenty men and thirty women", "20 men and 30 women"),
            ("Five plus five equals ten", "Five plus five equals 10"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_mixed_contexts() {
        let engine = ProgrammaticRuleEngine::new();

        // Should convert "twenty" but not "this one"
        let input = "This one has twenty items";
        let expected = "This one has 20 items";
        let tokens = tokens_from_text(input);
        let result = engine.correct(&tokens, input);
        assert_eq!(result, expected);

        // Single digit "one" stays, compound "twenty one" converts
        let input2 = "This one has twenty one items";
        let expected2 = "This one has 21 items";
        let tokens2 = tokens_from_text(input2);
        let result2 = engine.correct(&tokens2, input2);
        assert_eq!(result2, expected2);
    }

    #[test]
    fn test_no_conversion_needed() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            "No numbers here",
            "I am happy",
            "The quick brown fox",
            "Already has 25 items", // Digits already present
        ];

        for input in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, input, "Should not change: '{}'", input);
        }
    }

    #[test]
    fn test_number_at_sentence_boundaries() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Single digits stay as words (preserving original case)
            ("One apple", "One apple"),
            ("Five.", "Five."),
            // 10+ converts
            ("Twenty", "20"),
            ("Ten!", "10!"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    // ========================================================================
    // Phase 1C: Compound Numbers & Hyphen Normalization Tests
    // ========================================================================

    #[test]
    fn test_teens() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("Eleven items", "11 items"),
            ("Twelve people", "12 people"),
            ("Thirteen cats", "13 cats"),
            ("Fourteen dogs", "14 dogs"),
            ("Fifteen books", "15 books"),
            ("Sixteen cars", "16 cars"),
            ("Seventeen years", "17 years"),
            ("Eighteen months", "18 months"),
            ("Nineteen days", "19 days"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_tens_space_separated() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("Twenty one items", "21 items"),
            ("Thirty two people", "32 people"),
            ("Forty five dollars", "45 dollars"),
            ("Fifty six minutes", "56 minutes"),
            ("Sixty seven seconds", "67 seconds"),
            ("Seventy eight degrees", "78 degrees"),
            ("Eighty nine points", "89 points"),
            ("Ninety nine problems", "99 problems"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_tens_hyphenated() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("twenty-one items", "21 items"),
            ("thirty-two people", "32 people"),
            ("forty-five dollars", "45 dollars"),
            ("fifty-six minutes", "56 minutes"),
            ("sixty-seven seconds", "67 seconds"),
            ("seventy-eight degrees", "78 degrees"),
            ("eighty-nine points", "89 points"),
            ("ninety-nine problems", "99 problems"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_hyphen_normalization() {
        let engine = ProgrammaticRuleEngine::new();

        // LLM errors: space around hyphens should be handled
        let test_cases = vec![
            ("seventy - six trombones", "76 trombones"),
            ("twenty - one pilots", "21 pilots"),
            ("thirty - five dollars", "35 dollars"),
            ("ninety - nine problems", "99 problems"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_all_compound_ranges() {
        let engine = ProgrammaticRuleEngine::new();

        // Test samples from each range
        let test_cases = vec![
            // 20s
            ("Twenty three", "23"),
            ("Twenty seven", "27"),
            // 30s
            ("Thirty one", "31"),
            ("Thirty nine", "39"),
            // 40s
            ("Forty two", "42"),
            ("Forty eight", "48"),
            // 50s
            ("Fifty three", "53"),
            ("Fifty nine", "59"),
            // 60s
            ("Sixty four", "64"),
            ("Sixty six", "66"),
            // 70s
            ("Seventy one", "71"),
            ("Seventy seven", "77"),
            // 80s
            ("Eighty two", "82"),
            ("Eighty five", "85"),
            // 90s
            ("Ninety one", "91"),
            ("Ninety six", "96"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_mixed_simple_and_compound() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("I have twenty items and thirty five apples", "I have 20 items and 35 apples"),
            ("Ten plus eleven equals twenty one", "10 plus 11 equals 21"),
            ("Forty-two is the answer", "42 is the answer"),
            // Single digits in compounds still convert (compound_tens consumes both tokens)
            ("Twenty one items", "21 items"),
            ("Thirty nine people", "39 people"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    // ========================================================================
    // Phase 1D: Hundreds Tests
    // ========================================================================

    #[test]
    fn test_simple_hundreds() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("One hundred items", "100 items"),
            ("Two hundred people", "200 people"),
            ("Three hundred dollars", "300 dollars"),
            ("Four hundred meters", "400 meters"),
            ("Five hundred points", "500 points"),
            ("Six hundred years", "600 years"),
            ("Seven hundred days", "700 days"),
            ("Eight hundred hours", "800 hours"),
            ("Nine hundred miles", "900 miles"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_thousands_x_hundred_style() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("Eleven hundred", "1100"),
            ("Twelve hundred", "1200"),
            ("Thirteen hundred", "1300"),
            ("Fourteen hundred", "1400"),
            ("Fifteen hundred", "1500"),
            ("Sixteen hundred", "1600"),
            ("Seventeen hundred", "1700"),
            ("Eighteen hundred", "1800"),
            ("Nineteen hundred", "1900"),
            ("Twenty hundred", "2000"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hundreds_101_109() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("One hundred one", "101"),
            ("One hundred two", "102"),
            ("One hundred three", "103"),
            ("One hundred four", "104"),
            ("One hundred five", "105"),
            ("One hundred six", "106"),
            ("One hundred seven", "107"),
            ("One hundred eight", "108"),
            ("One hundred nine", "109"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hundreds_111_119() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("One hundred eleven", "111"),
            ("One hundred twelve", "112"),
            ("One hundred thirteen", "113"),
            ("One hundred fourteen", "114"),
            ("One hundred fifteen", "115"),
            ("One hundred sixteen", "116"),
            ("One hundred seventeen", "117"),
            ("One hundred eighteen", "118"),
            ("One hundred nineteen", "119"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hundreds_tens() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // One hundred X0 (120-190)
            ("One hundred twenty", "120"),
            ("One hundred thirty", "130"),
            ("One hundred forty", "140"),
            ("One hundred fifty", "150"),
            ("One hundred sixty", "160"),
            ("One hundred seventy", "170"),
            ("One hundred eighty", "180"),
            ("One hundred ninety", "190"),
            // Two hundred X0 (210-250)
            ("Two hundred ten", "210"),
            ("Two hundred twenty", "220"),
            ("Two hundred thirty", "230"),
            ("Two hundred forty", "240"),
            ("Two hundred fifty", "250"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_specific_compound_hundreds() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("Three hundred sixty five days", "365 days"), // Days in year
            ("One hundred twenty three", "123"),            // Common pattern
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_mixed_hundreds_and_compounds() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("I have one hundred twenty three items and forty five apples", "I have 123 items and 45 apples"),
            ("Twelve hundred plus fifty", "1200 plus 50"),
            ("One hundred one plus twenty three", "101 plus 23"),
            // "and" connector
            ("One hundred and twenty three", "123"),
            ("One hundred and five items", "105 items"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed: '{}' → '{}'", input, expected);
        }
    }

    // ========================================================================
    // Phase 1E: Integration & Success Criteria Tests
    // ========================================================================

    #[test]
    fn test_issue_50_success_criteria() {
        // Verify all success criteria from GitHub issue #50
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Criterion 1: Basic conversions (10+ convert, 1-9 stay as words)
            ("I have twenty five items", "I have 25 items"),
            ("The price is thirty dollars", "The price is 30 dollars"),
            // Criterion 2: Context exclusions
            ("This one is better", "This one is better"),
            // Criterion 3: Hyphen normalization
            ("seventy - six", "76"),
            // Criterion 4: Hundreds
            ("one hundred twenty three", "123"),
            // Criterion 5: Single digits stay as words
            ("I have five items", "I have five items"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Success criterion failed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_end_to_end_comprehensive() {
        // Comprehensive end-to-end test covering all ranges
        let engine = ProgrammaticRuleEngine::new();

        // Single digits (one) stay as words, 10+ convert, compounds convert
        let input = "I have one apple, twenty items, thirty five books, one hundred pages, and twelve hundred dollars. This one costs ninety nine cents, not everyone can afford 365 days.";
        let expected = "I have one apple, 20 items, 35 books, 100 pages, and 1200 dollars. This one costs 99 cents, not everyone can afford 365 days.";

        let tokens = tokens_from_text(input);
        let result = engine.correct(&tokens, input);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_rule_metadata_complete() {
        // Verify rule metadata is correct
        let rule = SpokenNumberConversionRule::new();

        assert_eq!(rule.id(), "SPOKEN_NUMBER_CONVERSION");
        assert_eq!(rule.description(), "Converts spoken number words to digits (e.g., twenty five → 25)");
        assert_eq!(rule.name(), "Spoken Number Conversion Rule");

        let examples = rule.examples();
        assert!(!examples.is_empty());
        assert_eq!(examples.len(), 8); // 5 incorrect + 3 correct
    }

    #[test]
    fn test_engine_integration() {
        // Verify the rule is properly integrated in the engine
        let engine = ProgrammaticRuleEngine::new();

        assert_eq!(engine.rule_count(), 3); // WordRepeatRule + DashNormalizationRule + SpokenNumberConversionRule

        let ids = engine.rule_ids();
        assert!(ids.contains(&"SPOKEN_NUMBER_CONVERSION".to_string()));

        let names = engine.rule_names();
        assert!(names.contains(&"Spoken Number Conversion Rule".to_string()));
    }

    // ============================================================================
    // Edge Case Tests (PR #51 Review - Critical Test Coverage)
    // ============================================================================

    #[test]
    fn test_utf8_boundaries() {
        // Test UTF-8 multi-byte characters near number words
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Emoji adjacent to numbers (10+ converts)
            ("I have twenty five 🎉 items", "I have 25 🎉 items"),
            ("🔥 one hundred dollars", "🔥 100 dollars"),
            // Multi-byte characters (Japanese, Arabic, etc.)
            ("価格は thirty dollars", "価格は 30 dollars"),
            // Single digits stay as words
            ("عندي five items", "عندي five items"),
            // Combining characters
            ("café has ten tables", "café has 10 tables"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed UTF-8 test: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_multi_rule_interactions() {
        // Test when multiple programmatic rules could apply
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Word repeat + number conversion work together
            ("we need to to fix twenty issues", "we need to fix 20 issues"),
            // Single digits stay as words
            ("one apple and two oranges", "one apple and two oranges"),
            // 10+ converts
            ("I have twenty five items", "I have 25 items"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed multi-rule test: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_unicode_hyphens() {
        // Test various Unicode hyphen characters (en-dash, em-dash, etc.)
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Regular hyphen (already tested, but included for completeness)
            ("twenty-five items", "25 items"),
            // En-dash (U+2013) - normalized to ASCII hyphen during matching
            ("twenty–five items", "25 items"),
            // Em-dash (U+2014) - normalized to ASCII hyphen during matching
            ("twenty—five items", "25 items"),
            // Spaced ASCII hyphen
            ("seventy - six trombones", "76 trombones"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed Unicode hyphen test: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_pattern_conflicts() {
        // Test cases where multiple patterns could potentially match
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Greedy matching should pick longest pattern
            ("one hundred twenty three", "123"), // Not "1 hundred 20 3"
            ("twenty one", "21"), // Not "20 1"
            // Verify no partial matches
            ("I like the number twenty", "I like the number 20"),
            // Single digits stay as words
            ("Just one moment", "Just one moment"),
            // Multiple consecutive single digits stay as words
            ("one two three", "one two three"),
            // 10+ converts
            ("ten twenty thirty", "10 20 30"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed pattern conflict test: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_context_exclusion_boundaries() {
        // Test edge cases in context exclusion logic
        // Design: Determiners block ALL numbers, not just "one"
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Determiners should prevent conversion of ALL numbers
            ("this one", "this one"),
            ("that one", "that one"),
            ("which one", "which one"),
            ("every one", "every one"), // "every one" (two words)
            ("no one", "no one"),
            ("this two is better", "this two is better"), // ALL numbers blocked after determiners
            ("that three options", "that three options"),
            // Compound exceptions should stay as-is
            ("everyone", "everyone"),
            ("someone", "someone"),
            ("anyone", "anyone"),
            // Numbers AFTER compound exceptions: single digits stay as words, 10+ convert
            ("everyone has five items", "everyone has five items"),
            ("someone took twenty dollars", "someone took 20 dollars"),
            // Boundary: determiner at start of sentence
            ("This one is the best", "This one is the best"),
            // Multiple numbers - single digits stay regardless of context
            ("this one and five more", "this one and five more"),
            // Simple sentences without complex punctuation
            ("I want this one or that two", "I want this one or that two")
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed context exclusion test: '{}' → '{}'", input, expected);
        }
    }

    // ========================================================================
    // Decimal and Version Number Tests
    // ========================================================================

    #[test]
    fn test_decimal_point() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("three point five", "3.5"),
            ("seven point five percent", "7.5 percent"),
            ("zero point nine", "0.9"),
            ("one point two million", "1.2 million"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed decimal: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_version_numbers() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("version zero point one point six", "version 0.1.6"),
            ("zero point seven point twelve", "0.7.12"),
            ("one point zero point three", "1.0.3"),
            ("two point four", "2.4"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed version: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_dot_keyword() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("three dot five", "3.5"),
            ("zero dot one dot six", "0.1.6"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed dot: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_mixed_digit_and_word_numbers() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Word number + point + digit token
            ("one point 75 point 8", "1.75.8"),
            ("zero point 7 point 5", "0.7.5"),
            // Digit token + point + word number
            ("75 point eight", "75.8"),
            // Digit token + point + digit token
            ("1 point 75 point 8", "1.75.8"),
            // All digits through point
            ("0 point 7 point 12", "0.7.12"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed mixed: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_point_without_numbers() {
        let engine = ProgrammaticRuleEngine::new();

        // "point" not between numbers should not be converted
        let test_cases = vec![
            ("that is a good point", "that is a good point"),
            ("the point is clear", "the point is clear"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed non-number point: '{}' → '{}'", input, expected);
        }
    }

    // ========================================================================
    // Year Pattern Tests
    // ========================================================================

    #[test]
    fn test_year_patterns_2020s() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("twenty twenty", "2020"),
            ("twenty twenty one", "2021"),
            ("twenty twenty two", "2022"),
            ("twenty twenty three", "2023"),
            ("twenty twenty four", "2024"),
            ("twenty twenty five", "2025"),
            ("twenty twenty six", "2026"),
            ("twenty twenty seven", "2027"),
            ("twenty twenty eight", "2028"),
            ("twenty twenty nine", "2029"),
            ("in twenty twenty six we launched", "in 2026 we launched"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed year: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_year_patterns_1900s() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("nineteen eighty four", "1984"),
            ("nineteen ninety nine", "1999"),
            ("nineteen seventy", "1970"),
            ("nineteen sixty nine", "1969"),
            ("nineteen twenty", "1920"),
            ("nineteen eleven", "1911"),
            ("nineteen twelve", "1912"),
            ("born in nineteen eighty four", "born in 1984"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed year: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_thousands() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("one thousand items", "1000 items"),
            ("two thousand dollars", "2000 dollars"),
            ("five thousand people", "5000 people"),
            ("ten thousand steps", "10000 steps"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed thousands: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_and_connector_in_hundreds() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("one hundred and twenty three", "123"),
            ("one hundred and five", "105"),
            ("one hundred and eleven", "111"),
            ("one hundred and fifty", "150"),
            ("two hundred and ten", "210"),
            ("two hundred and twenty", "220"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed and-connector: '{}' → '{}'", input, expected);
        }
    }

    // ========================================================================
    // Compound Hyphen Spacing Tests
    // ========================================================================

    #[test]
    fn test_compound_hyphen_basic_prefixes() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("self - driving car", "self-driving car"),
            ("co - worker benefits", "co-worker benefits"),
            ("well - known fact", "well-known fact"),
            ("non - profit organization", "non-profit organization"),
            ("pre - order the book", "pre-order the book"),
            ("post - war economy", "post-war economy"),
            ("anti - virus software", "anti-virus software"),
            ("multi - tasking skills", "multi-tasking skills"),
            ("semi - annual report", "semi-annual report"),
            ("over - simplified view", "over-simplified view"),
            ("under - appreciated work", "under-appreciated work"),
            ("ex - husband called", "ex-husband called"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed compound: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hyphen_case_insensitive() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("Self - driving car", "Self-driving car"),
            ("NON - profit org", "NON-profit org"),
            ("Pre - order now", "Pre-order now"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed case: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hyphen_unicode_dashes() {
        let engine = ProgrammaticRuleEngine::new();

        // STT engines sometimes produce en-dash or em-dash instead of hyphen;
        // the rule normalizes them to regular hyphens for compound words
        let test_cases = vec![
            ("self \u{2013} driving car", "self-driving car"),   // en-dash
            ("co \u{2014} worker", "co-worker"),                 // em-dash
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed unicode dash: '{}' → '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hyphen_no_false_positives() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            // Regular words with dashes should NOT be joined
            // (neither side is a known prefix)
            ("Monday - Friday schedule", "Monday - Friday schedule"),
            ("New York - Boston train", "New York - Boston train"),
            ("red - blue gradient", "red - blue gradient"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "False positive: '{}' should stay '{}'", input, expected);
        }
    }

    #[test]
    fn test_compound_hyphen_in_sentence() {
        let engine = ProgrammaticRuleEngine::new();

        let test_cases = vec![
            ("the self - driving car is here", "the self-driving car is here"),
            ("she is a well - known author", "she is a well-known author"),
            ("this is a non - trivial problem", "this is a non-trivial problem"),
        ];

        for (input, expected) in test_cases {
            let tokens = tokens_from_text(input);
            let result = engine.correct(&tokens, input);
            assert_eq!(result, expected, "Failed in-sentence: '{}' → '{}'", input, expected);
        }
    }
}
