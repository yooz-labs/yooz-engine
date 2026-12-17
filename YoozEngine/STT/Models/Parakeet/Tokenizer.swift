// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Canonical SentencePiece BPE tokenizer for Parakeet (and FastConformer) vocabularies.
///
/// Supports both decoding token IDs to text and exact SentencePiece BPE encoding
/// directly from `joint.vocabulary` without requiring an external protobuf runtime:
/// - Applies Unicode NFKC normalization (`nmt_nfkc` compatibility mapping),
/// - Escapes spaces to the SentencePiece word-boundary marker `"▁"` (U+2581),
/// - Treats control tokens (`<unk>`, `<pad>`, `<|...|>`) as non-lexical so hotwords
///   cannot inject special tokens,
/// - Honors SentencePiece `split_digits` (`USER_DEFINED` single ASCII digits `"0"..."9"`
///   that never merge with adjacent pieces when no multi-character digit piece exists),
/// - Merges adjacent BPE pairs in exact SentencePiece score/rank order (lowest normal
///   vocabulary ID = highest merge priority, leftmost tie-break).
public struct Tokenizer: Sendable {
    public static let wordBoundaryMarker: Character = "\u{2581}"
    public static let wordBoundaryString: String = "\u{2581}"

    public let vocabulary: [String]
    public let unkTokenID: Int?

    /// Mergeable NORMAL BPE pieces mapped to their lowest vocabulary ID
    /// (lower ID == higher SentencePiece BPE merge priority).
    private let normalPieceToID: [String: Int]
    /// Non-mergeable USER_DEFINED lexical symbols (e.g. digits `"0"..."9"` under `split_digits`).
    private let userDefinedLexicalToID: [String: Int]
    /// Special/control token IDs (`<unk>`, `<pad>`, `<|...|>`).
    private let specialTokenIDs: Set<Int>

    public init(vocabulary: [String]) {
        self.vocabulary = vocabulary

        // Detect whether the vocabulary uses SentencePiece `split_digits`
        // (i.e. digits appear only as standalone single-char pieces, never merged).
        var hasMultiCharDigitPiece = false
        for piece in vocabulary {
            if Self.isControlOrSpecialPiece(piece) { continue }
            if piece.unicodeScalars.count > 1,
               piece.unicodeScalars.contains(where: { $0.value >= 0x30 && $0.value <= 0x39 }) {
                hasMultiCharDigitPiece = true
                break
            }
        }

        var unkID: Int?
        var normalMap: [String: Int] = [:]
        normalMap.reserveCapacity(vocabulary.count)
        var userDefMap: [String: Int] = [:]
        var specials: Set<Int> = []

        for (id, piece) in vocabulary.enumerated() {
            if piece == "<unk>" {
                unkID = unkID ?? id
                specials.insert(id)
                continue
            }
            if piece.isEmpty || Self.isControlOrSpecialPiece(piece) {
                specials.insert(id)
                continue
            }
            if !hasMultiCharDigitPiece,
               piece.unicodeScalars.count == 1,
               let scalar = piece.unicodeScalars.first,
               scalar.value >= 0x30 && scalar.value <= 0x39 {
                if userDefMap[piece] == nil {
                    userDefMap[piece] = id
                }
                continue
            }
            if normalMap[piece] == nil {
                normalMap[piece] = id
            }
        }

        self.unkTokenID = unkID
        self.normalPieceToID = normalMap
        self.userDefinedLexicalToID = userDefMap
        self.specialTokenIDs = specials
    }

    // MARK: - Decoding

    /// Decode a single token to text
    /// - Parameter token: Token ID
    /// - Returns: Decoded text with ▁ replaced by space
    public func decode(token: Int) -> String {
        guard token >= 0, token < vocabulary.count else {
            return ""
        }
        return vocabulary[token].replacingOccurrences(of: Self.wordBoundaryString, with: " ")
    }

    /// Decode multiple tokens to text
    /// - Parameter tokens: Array of token IDs
    /// - Returns: Concatenated decoded text
    public func decode(tokens: [Int]) -> String {
        tokens.map { decode(token: $0) }.joined()
    }

    /// Decode multiple tokens to trimmed display text matching `TranscriptionResult.text`.
    public func decodeNormalized(tokens: [Int]) -> String {
        decode(tokens: tokens).trimmingCharacters(in: .whitespaces)
    }

    // MARK: - Token Metadata

    /// Returns true if the token begins with the SentencePiece word-boundary marker `"▁"`.
    public func isWordStart(token id: Int) -> Bool {
        guard id >= 0, id < vocabulary.count else { return false }
        return vocabulary[id].hasPrefix(Self.wordBoundaryString)
    }

    /// Returns true if the token is a special/control token (`<unk>`, `<pad>`, `<|...|>`).
    public func isSpecial(token id: Int) -> Bool {
        guard id >= 0, id < vocabulary.count else { return true }
        return specialTokenIDs.contains(id)
    }

    /// Returns true if the token is a standalone punctuation piece (non-alphanumeric, non-special).
    public func isPunctuation(token id: Int) -> Bool {
        guard id >= 0, id < vocabulary.count, !specialTokenIDs.contains(id) else { return false }
        let stripped = vocabulary[id].replacingOccurrences(of: Self.wordBoundaryString, with: "")
        guard !stripped.isEmpty else { return false }
        return stripped.unicodeScalars.allSatisfy { CharacterSet.punctuationCharacters.contains($0) }
    }

    // MARK: - Canonical SentencePiece BPE Encoding

    /// Normalize raw input text following SentencePiece `nmt_nfkc` + whitespace escaping.
    public static func normalizeForSentencePiece(
        _ text: String,
        addDummyPrefix: Bool = true,
        trimWhitespace: Bool = true
    ) -> String {
        let nfkc = text.precomposedStringWithCompatibilityMapping
        let stripped = trimWhitespace
            ? nfkc.trimmingCharacters(in: .whitespacesAndNewlines)
            : nfkc
        guard !stripped.isEmpty else { return "" }

        // Collapse whitespace runs to single SentencePiece word-boundary marker.
        var out = ""
        out.reserveCapacity(stripped.utf8.count + 4)
        var lastWasSpace = false
        for scalar in stripped.unicodeScalars {
            if CharacterSet.whitespacesAndNewlines.contains(scalar) {
                if !lastWasSpace {
                    out.append(Self.wordBoundaryString)
                    lastWasSpace = true
                }
            } else {
                out.unicodeScalars.append(scalar)
                lastWasSpace = false
            }
        }

        if addDummyPrefix, !out.hasPrefix(Self.wordBoundaryString) {
            return Self.wordBoundaryString + out
        }
        return out
    }

    /// Encode text into SentencePiece BPE token IDs, mapping unrepresentable characters
    /// to `<unk>` (ID 0) when present in the vocabulary.
    public func encode(
        _ text: String,
        addDummyPrefix: Bool = true,
        trimWhitespace: Bool = true
    ) -> [Int] {
        encodeInternal(
            text,
            addDummyPrefix: addDummyPrefix,
            trimWhitespace: trimWhitespace,
            allowUnknown: true
        ) ?? []
    }

    /// Strict SentencePiece BPE encoding for contextual biasing phrases.
    ///
    /// Returns `nil` if the input is empty, contains control-token syntax (`<|...|>`),
    /// or contains any character that would fall back to `<unk>`.
    public func encodeStrict(
        _ text: String,
        addDummyPrefix: Bool = true,
        trimWhitespace: Bool = true
    ) -> [Int]? {
        if Self.containsControlTokenSyntax(text) {
            return nil
        }
        guard let ids = encodeInternal(
            text,
            addDummyPrefix: addDummyPrefix,
            trimWhitespace: trimWhitespace,
            allowUnknown: false
        ), !ids.isEmpty else {
            return nil
        }
        return ids
    }

    /// Encode text and return the raw SentencePiece vocabulary pieces (e.g. `["▁N", "E", "M", "A", "R"]`).
    public func encodePieces(
        _ text: String,
        addDummyPrefix: Bool = true,
        trimWhitespace: Bool = true
    ) -> [String] {
        let ids = encode(text, addDummyPrefix: addDummyPrefix, trimWhitespace: trimWhitespace)
        return ids.map { id in
            (id >= 0 && id < vocabulary.count) ? vocabulary[id] : "<unk>"
        }
    }

    /// Verify that `text` strictly encodes without `<unk>` and decodes back to the exact
    /// NFKC whitespace-normalized string.
    public func verifyRoundTrip(_ text: String, addDummyPrefix: Bool = true) -> Bool {
        guard let ids = encodeStrict(text, addDummyPrefix: addDummyPrefix) else {
            return false
        }
        let decoded = decodeNormalized(tokens: ids)
        let expected = Self.normalizeForSentencePiece(
            text,
            addDummyPrefix: false,
            trimWhitespace: true
        ).replacingOccurrences(of: Self.wordBoundaryString, with: " ")
        return decoded == expected
    }

    // MARK: - Private BPE Implementation

    private struct BPESymbol {
        var text: String
        var mergeable: Bool
    }

    private func encodeInternal(
        _ text: String,
        addDummyPrefix: Bool,
        trimWhitespace: Bool,
        allowUnknown: Bool
    ) -> [Int]? {
        let normalized = Self.normalizeForSentencePiece(
            text,
            addDummyPrefix: addDummyPrefix,
            trimWhitespace: trimWhitespace
        )
        guard !normalized.isEmpty else { return nil }

        // Split into Unicode scalars (matching C++ SentencePiece UTF-8 code-point units).
        // Mark user-defined lexical symbols (e.g. digits under split_digits) as non-mergeable.
        var symbols: [BPESymbol] = []
        symbols.reserveCapacity(normalized.unicodeScalars.count)
        for scalar in normalized.unicodeScalars {
            let s = String(scalar)
            let isUserDef = (userDefinedLexicalToID[s] != nil)
            symbols.append(BPESymbol(text: s, mergeable: !isUserDef))
        }

        // Exact SentencePiece BPE greedy pair merging:
        // At each iteration, merge the adjacent mergeable pair whose concatenation
        // has the highest BPE score (lowest vocabulary ID in `normalPieceToID`),
        // breaking ties by leftmost index.
        while symbols.count >= 2 {
            var bestRank = Int.max
            var bestIndex = -1

            for i in 0..<(symbols.count - 1) {
                guard symbols[i].mergeable && symbols[i + 1].mergeable else { continue }
                let candidate = symbols[i].text + symbols[i + 1].text
                if let rank = normalPieceToID[candidate], rank < bestRank {
                    bestRank = rank
                    bestIndex = i
                }
            }

            if bestIndex < 0 {
                break
            }

            symbols[bestIndex].text += symbols[bestIndex + 1].text
            symbols.remove(at: bestIndex + 1)
        }

        var ids: [Int] = []
        ids.reserveCapacity(symbols.count)
        for sym in symbols {
            if !sym.mergeable, let id = userDefinedLexicalToID[sym.text] {
                ids.append(id)
            } else if let id = normalPieceToID[sym.text] {
                ids.append(id)
            } else if allowUnknown, let unk = unkTokenID {
                ids.append(unk)
            } else {
                return nil
            }
        }

        return ids
    }

    private static func isControlOrSpecialPiece(_ piece: String) -> Bool {
        if piece == "<unk>" || piece == "<pad>" || piece == "<s>" || piece == "</s>" {
            return true
        }
        return piece.hasPrefix("<|") && piece.hasSuffix("|>") && piece.count >= 4
    }

    private static func containsControlTokenSyntax(_ text: String) -> Bool {
        text.contains("<|") && text.contains("|>")
    }
}
