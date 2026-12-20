// Copyright 2026 Yooz Labs. All rights reserved.

import CryptoKit
import Foundation

/// Canonical SentencePiece BPE tokenizer for Parakeet (and FastConformer) vocabularies.
///
/// Supports both decoding token IDs to text and exact SentencePiece BPE encoding
/// directly from `joint.vocabulary` without requiring an external protobuf runtime:
/// - Keeps encoding tables lazily initialized so decode-only paths (`.off` biasing mode,
///   streaming partials) perform zero vocabulary scanning or dictionary allocation,
/// - Applies SentencePiece `nmt_nfkc` normalization (removing NMT control scalars,
///   mapping NMT invisible/format/space scalars to `" "`, preserving `U+0085`/`U+FF5E`,
///   and applying Unicode NFKC compatibility mapping),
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

    private struct EncodingTables: Sendable {
        let unkTokenID: Int?
        /// Mergeable NORMAL BPE pieces keyed by exact UTF-8 bytes (matching C++
        /// SentencePiece `std::string`, never Swift Unicode canonical equivalence
        /// so `"e" + "\u{0301}"` never falsely matches `"é"`; engine#332).
        /// Lower vocabulary ID == higher SentencePiece BPE merge priority.
        let normalPieceToID: [[UInt8]: Int]
        /// Non-mergeable USER_DEFINED lexical symbols (e.g. digits `"0"..."9"` under `split_digits`).
        let userDefinedLexicalToID: [[UInt8]: Int]

        static func build(from vocabulary: [String]) -> EncodingTables {
            // Detect whether the vocabulary uses SentencePiece `split_digits`
            // (i.e. digits appear only as standalone single-char pieces, never merged).
            var hasMultiCharDigitPiece = false
            for piece in vocabulary {
                if Tokenizer.isControlOrSpecialPiece(piece) { continue }
                if piece.unicodeScalars.count > 1,
                   piece.unicodeScalars.contains(where: { $0.value >= 0x30 && $0.value <= 0x39 }) {
                    hasMultiCharDigitPiece = true
                    break
                }
            }

            var unkID: Int?
            var normalMap: [[UInt8]: Int] = [:]
            normalMap.reserveCapacity(vocabulary.count)
            var userDefMap: [[UInt8]: Int] = [:]

            for (id, piece) in vocabulary.enumerated() {
                if piece == "<unk>" {
                    unkID = unkID ?? id
                    continue
                }
                if piece.isEmpty || Tokenizer.isControlOrSpecialPiece(piece) {
                    continue
                }
                let utf8Bytes = Array(piece.utf8)
                if !hasMultiCharDigitPiece,
                   piece.unicodeScalars.count == 1,
                   let scalar = piece.unicodeScalars.first,
                   scalar.value >= 0x30 && scalar.value <= 0x39 {
                    if userDefMap[utf8Bytes] == nil {
                        userDefMap[utf8Bytes] = id
                    }
                    continue
                }
                if normalMap[utf8Bytes] == nil {
                    normalMap[utf8Bytes] = id
                }
            }

            return EncodingTables(
                unkTokenID: unkID,
                normalPieceToID: normalMap,
                userDefinedLexicalToID: userDefMap
            )
        }
    }

    /// Thread-safe lazy container so decode-only callers never scan `vocabulary` or allocate tables.
    private final class EncodingTablesBox: @unchecked Sendable {
        private let lock = NSLock()
        private var cached: EncodingTables?
        private var cachedVocabFingerprint: Data?

        var isInitialized: Bool {
            lock.lock()
            defer { lock.unlock() }
            return cached != nil
        }

        func vocabularyFingerprint(vocabulary: [String]) -> Data {
            lock.lock()
            if let existing = cachedVocabFingerprint {
                lock.unlock()
                return existing
            }
            lock.unlock()

            var hasher = SHA256()
            var countLE = UInt64(vocabulary.count).littleEndian
            withUnsafeBytes(of: &countLE) { hasher.update(bufferPointer: $0) }
            for piece in vocabulary {
                var byteCountLE = UInt32(piece.utf8.count).littleEndian
                withUnsafeBytes(of: &byteCountLE) { hasher.update(bufferPointer: $0) }
                let hashedContiguously: Bool = piece.utf8.withContiguousStorageIfAvailable { buf in
                    hasher.update(bufferPointer: UnsafeRawBufferPointer(buf))
                    return true
                } ?? false
                if !hashedContiguously {
                    hasher.update(data: Data(piece.utf8))
                }
            }
            let digest = Data(hasher.finalize())

            lock.lock()
            defer { lock.unlock() }
            if let existing = cachedVocabFingerprint {
                return existing
            }
            cachedVocabFingerprint = digest
            return digest
        }

        func getOrBuild(vocabulary: [String]) -> EncodingTables {
            lock.lock()
            if let existing = cached {
                lock.unlock()
                return existing
            }
            lock.unlock()

            let built = EncodingTables.build(from: vocabulary)

            lock.lock()
            defer { lock.unlock() }
            if let existing = cached {
                return existing
            }
            cached = built
            return built
        }
    }

    public let vocabulary: [String]
    private let encodingTablesBox: EncodingTablesBox

    /// Lazily resolved `<unk>` token ID (builds encoding tables on first access).
    public var unkTokenID: Int? {
        encodingTablesBox.getOrBuild(vocabulary: vocabulary).unkTokenID
    }

    /// Test visibility hook confirming decode-only `.off` paths never allocate encoding tables.
    internal var hasInitializedEncodingTables: Bool {
        encodingTablesBox.isInitialized
    }

    /// Stable SHA-256 fingerprint of `vocabulary`, lazily computed and cached
    /// without initializing BPE encoding tables.
    internal var vocabularyFingerprint: Data {
        encodingTablesBox.vocabularyFingerprint(vocabulary: vocabulary)
    }

    public init(vocabulary: [String]) {
        self.vocabulary = vocabulary
        self.encodingTablesBox = EncodingTablesBox()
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
        let piece = vocabulary[id]
        return piece.isEmpty || Self.isControlOrSpecialPiece(piece)
    }

    /// Returns true if the token is a standalone punctuation piece (non-alphanumeric, non-special).
    public func isPunctuation(token id: Int) -> Bool {
        guard id >= 0, id < vocabulary.count, !isSpecial(token: id) else { return false }
        let stripped = vocabulary[id].replacingOccurrences(of: Self.wordBoundaryString, with: "")
        guard !stripped.isEmpty else { return false }
        return stripped.unicodeScalars.allSatisfy { CharacterSet.punctuationCharacters.contains($0) }
    }

    /// Returns true if token `id` is a bare (non-word-start) apostrophe piece
    /// (`'` or `’`). Bare apostrophes defer completion confirmation in
    /// `ParakeetBiasingAutomaton` so contractions (`can't` = `▁can`, `'`, `t`)
    /// never confirm the preceding stem (`can`), while closing quotes or plural
    /// possessives (`'can' `, `cats'`) confirm once a trailing boundary or EOS
    /// follows (engine#332).
    public func isBareApostrophe(token id: Int) -> Bool {
        guard id >= 0, id < vocabulary.count, !isSpecial(token: id) else { return false }
        let piece = vocabulary[id]
        return piece == "'" || piece == "\u{2019}"
    }

    /// Returns true if emitting token `id` definitely terminates the preceding word:
    /// starts with the SentencePiece word-boundary marker `"▁"`, or begins with a
    /// non-apostrophe punctuation/symbol separator (e.g. `.`, `,`, `?`, `!`, `:`, `-`).
    /// Bare apostrophes (`'` / `’`) return `false` here and are handled via
    /// `isBareApostrophe(token:)` deferral in `ParakeetBiasingAutomaton`.
    public func isTrailingWordBoundary(token id: Int) -> Bool {
        guard id >= 0, id < vocabulary.count, !isSpecial(token: id) else { return false }
        if isBareApostrophe(token: id) {
            return false
        }
        guard let first = vocabulary[id].unicodeScalars.first else { return false }
        if first == "\u{2581}" {
            return true
        }
        return CharacterSet.punctuationCharacters.contains(first)
            || CharacterSet.symbols.contains(first)
    }

    // MARK: - Canonical SentencePiece BPE Encoding

    /// Normalize raw input text following SentencePiece `nmt_nfkc` + whitespace escaping.
    ///
    /// Matches Parakeet's shipped `tokenizer.model` (`NormalizerSpec.name = "nmt_nfkc"`):
    /// - Removes NMT control characters (`U+0001..U+0008`, `U+000B`, `U+000E..U+001F`,
    ///   `U+007F`, `U+008F`, `U+009F`),
    /// - Maps NMT whitespace/invisible/format scalars (`\t`, `\n`, `\f`, `\r`, `" "`,
    ///   NBSP, Unicode spaces, `U+200B`, `U+200C`, `U+200E`, `U+200F`, `U+FEFF`, `U+FFFD`)
    ///   to ASCII space `" "` before escaping to `"▁"`,
    /// - Preserves `U+0085` (not treated as whitespace) and `U+FF5E` (`～`, exempted from NFKC),
    /// - Applies Unicode NFKC compatibility normalization to all other scalars.
    ///
    /// When `trimWhitespace` is `false`, matches `NormalizerSpec.remove_extra_whitespaces = false`
    /// verbatim (preserving every escaped space and unconditionally prepending `"▁"` when
    /// `addDummyPrefix` is `true` and `text` is non-empty).
    public static func normalizeForSentencePiece(
        _ text: String,
        addDummyPrefix: Bool = true,
        trimWhitespace: Bool = true
    ) -> String {
        guard !text.isEmpty else { return "" }
        let normalized = applyNmtNFKC(text)

        if !trimWhitespace {
            let escaped = normalized.replacingOccurrences(of: " ", with: Self.wordBoundaryString)
            return addDummyPrefix ? (Self.wordBoundaryString + escaped) : escaped
        }

        // Trim leading/trailing ASCII spaces produced by nmt_nfkc, then collapse runs to `"▁"`.
        let trimmed = normalized.trimmingCharacters(in: CharacterSet(charactersIn: " "))
        guard !trimmed.isEmpty else { return "" }

        var out = ""
        out.reserveCapacity(trimmed.utf8.count + 4)
        var lastWasSpace = false
        for scalar in trimmed.unicodeScalars {
            if scalar == " " {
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

    private static func isNmtRemovedScalar(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        return (v >= 0x0001 && v <= 0x0008)
            || v == 0x000B
            || (v >= 0x000E && v <= 0x001F)
            || v == 0x007F
            || v == 0x008F
            || v == 0x009F
    }

    private static func isNmtSpaceScalar(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        switch v {
        case 0x0009, 0x000A, 0x000C, 0x000D, 0x0020,
             0x00A0, 0x1680,
             0x2000...0x200A,
             0x200B, 0x200C, 0x200E, 0x200F,
             0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
             0xFEFF, 0xFFFD:
            return true
        default:
            return false
        }
    }

    private static func applyNmtNFKC(_ text: String) -> String {
        var out = ""
        out.reserveCapacity(text.utf8.count)
        var nfkcChunk = ""
        nfkcChunk.reserveCapacity(text.utf8.count)

        func flushChunk() {
            guard !nfkcChunk.isEmpty else { return }
            out.append(nfkcChunk.precomposedStringWithCompatibilityMapping)
            nfkcChunk.removeAll(keepingCapacity: true)
        }

        for scalar in text.unicodeScalars {
            if isNmtRemovedScalar(scalar) {
                // SentencePiece `nmt_nfkc` applies normalization left-to-right before
                // dropping control scalars, so removing a control scalar must flush
                // the preceding NFKC chunk and never merge an adjacent combining mark
                // into the preceding base character (e.g., `cafe\u{0001}\u{0301}`
                // stays `cafe` + `\u{0301}`, never composing `é`; engine#332).
                flushChunk()
                continue
            }
            if isNmtSpaceScalar(scalar) {
                flushChunk()
                out.append(" ")
            } else if scalar.value == 0xFF5E || scalar.value == 0x0085 {
                // SentencePiece `nmt_nfkc` preserves fullwidth tilde `～` (U+FF5E) and NEL (U+0085).
                flushChunk()
                out.unicodeScalars.append(scalar)
            } else {
                nfkcChunk.unicodeScalars.append(scalar)
            }
        }
        flushChunk()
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
        var bytes: [UInt8]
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

        let tables = encodingTablesBox.getOrBuild(vocabulary: vocabulary)

        // Split into Unicode scalars as exact UTF-8 byte slices (matching C++ SentencePiece
        // UTF-8 code-point units without Swift canonical string equivalence).
        // Mark user-defined lexical symbols (e.g. digits under split_digits) as non-mergeable.
        var symbols: [BPESymbol] = []
        symbols.reserveCapacity(normalized.unicodeScalars.count)
        for scalar in normalized.unicodeScalars {
            let scalarBytes = Array(String(scalar).utf8)
            let isUserDef = (tables.userDefinedLexicalToID[scalarBytes] != nil)
            symbols.append(BPESymbol(bytes: scalarBytes, mergeable: !isUserDef))
        }

        // Exact SentencePiece BPE greedy pair merging:
        // At each iteration, merge the adjacent mergeable pair whose UTF-8 concatenation
        // has the highest BPE score (lowest vocabulary ID in `normalPieceToID`),
        // breaking ties by leftmost index.
        while symbols.count >= 2 {
            var bestRank = Int.max
            var bestIndex = -1

            for i in 0..<(symbols.count - 1) {
                guard symbols[i].mergeable && symbols[i + 1].mergeable else { continue }
                var candidate = symbols[i].bytes
                candidate.append(contentsOf: symbols[i + 1].bytes)
                if let rank = tables.normalPieceToID[candidate], rank < bestRank {
                    bestRank = rank
                    bestIndex = i
                }
            }

            if bestIndex < 0 {
                break
            }

            symbols[bestIndex].bytes.append(contentsOf: symbols[bestIndex + 1].bytes)
            symbols.remove(at: bestIndex + 1)
        }

        var ids: [Int] = []
        ids.reserveCapacity(symbols.count)
        for sym in symbols {
            if !sym.mergeable, let id = tables.userDefinedLexicalToID[sym.bytes] {
                ids.append(id)
            } else if let id = tables.normalPieceToID[sym.bytes] {
                ids.append(id)
            } else if allowUnknown, let unk = tables.unkTokenID {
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
