// InfiniteTurnComposer.swift
// InfiniteModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Produces the plain-text chat-template fragments turn-commit needs to
/// frame one conversational turn (engine#267, epic#263 phase 4). Every
/// fragment here is a raw string; tokenization happens in the backend via
/// `tokenizer.encode(text:addSpecialTokens:false)`, never in a composer.
///
/// Turn-commit's durable-session commits always use `stableAssistantWrap`'s
/// STABLE historical rendering of a turn — the form the chat template gives
/// a turn once it is no longer last — never the momentary "still last turn"
/// rendering, so a committed turn's bytes never depend on whether another
/// turn ever actually follows it (ADR 0007 D1: sessions are append-only).
public protocol InfiniteTurnComposer: Sendable {
    /// Opens a user turn, before the user's own text.
    var userOpen: String { get }
    /// Closes a user turn, after the user's own text.
    var userClose: String { get }
    /// Opens the assistant's turn for a fresh generation, with the model's
    /// framing for the requested thinking mode.
    func generationPrompt(thinking: Bool) -> String
    /// The stable historical rendering of a completed assistant turn: no
    /// reasoning markers, matching how the chat template renders a turn
    /// once a later turn exists. Trims `answer` itself (mirrors the chat
    /// template trimming message content before rendering it).
    func stableAssistantWrap(answer: String) -> String
    /// Splits a branch's raw decoded text into `(reasoning, answer)`.
    func splitThinking(_ text: String) -> (reasoning: String, answer: String)
    /// Whether a thinking-enabled decode stopped inside a reasoning block.
    func hasUnclosedThinking(_ text: String) -> Bool
}

public extension InfiniteTurnComposer {
    func hasUnclosedThinking(_ text: String) -> Bool { false }
}

/// Qwen3.5 ChatML framing — verified byte-exact against the pinned
/// `mlx-community/Qwen3.5-0.8B-MLX-4bit`'s `chat_template.jinja`
/// (revision `5d894f8cc4ef3e6c88537bf3746ed262f549da6a`): a historical
/// (non-last) assistant turn renders `<|im_start|>assistant\n{content}
/// <|im_end|>\n` with no `<think>` wrapper — only the momentary-last turn
/// gets one (`loop.index0 > ns.last_query_index`), and that wrapper
/// disappears the instant a later user turn makes it non-last. `content`
/// is always `|trim`-ed by the template before either branch runs.
public struct Qwen35ChatMLComposer: InfiniteTurnComposer {
    public init() {}

    public var userOpen: String { "<|im_start|>user\n" }
    public var userClose: String { "<|im_end|>\n" }

    public func generationPrompt(thinking: Bool) -> String {
        thinking
            ? "<|im_start|>assistant\n<think>\n"
            : "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    public func stableAssistantWrap(answer: String) -> String {
        let trimmed = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        return "<|im_start|>assistant\n" + trimmed + "<|im_end|>\n"
    }

    public func hasUnclosedThinking(_ text: String) -> Bool {
        // The generation prompt already opened the block.
        !text.contains("</think>")
    }

    /// Qwen's turn-commit split follows these rules:
    /// `reasoning = text.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n")`,
    /// `answer = text.split("</think>")[-1].lstrip("\n")`. Reasoning splits
    /// on the FIRST `</think>`; answer splits on the LAST — with more than
    /// one think/answer cycle in one decode, anything between the first
    /// close and the last close is neither reasoning nor answer and is
    /// silently dropped, exactly like the Python reference. `rstrip`/`lstrip`
    /// strip only `"\n"` characters, not general whitespace — general
    /// whitespace trimming of the answer happens in `stableAssistantWrap`,
    /// matching the Python call site's separate `answer.strip()` (mirrors
    /// the chat template's own content trimming), not in this split.
    public func splitThinking(_ text: String) -> (reasoning: String, answer: String) {
        guard text.contains("</think>") else {
            return ("", text)
        }
        let closeParts = text.components(separatedBy: "</think>")
        let beforeFirstClose = closeParts.first ?? ""
        let afterLastClose = closeParts.last ?? ""

        let reasoningRStripped = Self.rstripNewlines(beforeFirstClose)
        let openParts = reasoningRStripped.components(separatedBy: "<think>")
        let reasoning = Self.lstripNewlines(openParts.last ?? reasoningRStripped)
        let answer = Self.lstripNewlines(afterLastClose)
        return (reasoning, answer)
    }

    private static func lstripNewlines(_ s: String) -> String {
        var result = Substring(s)
        while result.first == "\n" {
            result = result.dropFirst()
        }
        return String(result)
    }

    private static func rstripNewlines(_ s: String) -> String {
        var result = Substring(s)
        while result.last == "\n" {
            result = result.dropLast()
        }
        return String(result)
    }
}

/// Gemma4 `chat_template.jinja` framing. With thinking disabled, the 12B
/// and 26B-A4B templates append an empty thought channel to the model
/// turn opener. The pinned E4B template (revision `b4966f32`) and all three
/// thinking-enabled prompts end at the model turn opener. All three models
/// use the same thought-channel markers in decoded output. The template's
/// `<|think|>` belongs to the initial system turn.
public struct Gemma4Composer: InfiniteTurnComposer {
    private static let thoughtOpen = "<|channel>thought\n"
    private static let channelClose = "<channel|>"

    private let emitEmptyThoughtWhenDisabled: Bool

    public init(emitEmptyThoughtWhenDisabled: Bool = true) {
        self.emitEmptyThoughtWhenDisabled = emitEmptyThoughtWhenDisabled
    }

    public var userOpen: String { "<|turn>user\n" }
    public var userClose: String { "<turn|>\n" }

    public func generationPrompt(thinking: Bool) -> String {
        let modelOpen = "<|turn>model\n"
        if !thinking && emitEmptyThoughtWhenDisabled {
            return modelOpen + Self.thoughtOpen + Self.channelClose
        }
        return modelOpen
    }

    public func stableAssistantWrap(answer: String) -> String {
        let trimmed = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        return "<|turn>model\n" + trimmed + "<turn|>\n"
    }

    public func splitThinking(_ text: String) -> (reasoning: String, answer: String) {
        var remaining = text[...]
        var reasoning: [String] = []
        var answer = ""
        while let open = remaining.range(of: Self.thoughtOpen) {
            answer += remaining[..<open.lowerBound]
            remaining = remaining[open.upperBound...]
            let close = remaining.range(of: Self.channelClose)
            let thought = remaining[..<(close?.lowerBound ?? remaining.endIndex)]
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if !thought.isEmpty { reasoning.append(thought) }
            remaining = remaining[(close?.upperBound ?? remaining.endIndex)...]
        }
        answer += remaining
        return (reasoning.joined(separator: "\n"), answer)
    }

    public func hasUnclosedThinking(_ text: String) -> Bool {
        guard let open = text.range(of: Self.thoughtOpen, options: .backwards) else { return false }
        return !text[open.upperBound...].contains(Self.channelClose)
    }
}
