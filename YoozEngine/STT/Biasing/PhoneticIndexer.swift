// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

// MARK: - Word Span Extraction

/// A contiguous word-level span reconstructed from Parakeet/FastConformer
/// `[AlignedToken]` output, preserving exact raw text slices, punctuation,
/// token boundaries, and audio timestamps.
public struct DecodedWordSpan: Sendable, Equatable {
    /// Original raw slice from the concatenated token texts, including any
    /// leading whitespace and surrounding punctuation.
    public let rawText: String
    /// Leading whitespace before the word (e.g. `" "`).
    public let leadingWhitespace: String
    /// Leading punctuation attached to this word (e.g. `"\""`, `"("`).
    public let leadingPunctuation: String
    /// Core lexical word text without surrounding whitespace/punctuation.
    public let cleanText: String
    /// Trailing punctuation attached to this word (e.g. `"."`, `","`).
    public let trailingPunctuation: String
    /// Half-open index range into the original `[AlignedToken]` array.
    public let tokenRange: Range<Int>
    /// Audio start time in seconds of the first token in this word.
    public let startTime: Float
    /// Audio end time in seconds of the last token in this word.
    public let endTime: Float
    /// Whether this word starts a sentence (index 0 or follows sentence-ending
    /// punctuation `.`, `!`, `?`).
    public let isSentenceInitial: Bool

    public init(
        rawText: String,
        leadingWhitespace: String,
        leadingPunctuation: String,
        cleanText: String,
        trailingPunctuation: String,
        tokenRange: Range<Int>,
        startTime: Float,
        endTime: Float,
        isSentenceInitial: Bool
    ) {
        self.rawText = rawText
        self.leadingWhitespace = leadingWhitespace
        self.leadingPunctuation = leadingPunctuation
        self.cleanText = cleanText
        self.trailingPunctuation = trailingPunctuation
        self.tokenRange = tokenRange
        self.startTime = startTime
        self.endTime = endTime
        self.isSentenceInitial = isSentenceInitial
    }
}

// MARK: - Phonetic Candidate Retrieval

/// An indexed hotword entry precomputed from `STTContext.hotwords`.
public struct IndexedHotword: Sendable, Equatable {
    /// Original canonical spelling from `STTContext.hotwords`.
    public let canonical: String
    /// Folded lowercase words for orthographic & length checks.
    public let words: [String]
    /// Joined folded lowercase form (whitespace/punctuation removed).
    public let joinedFolded: String
    /// Phonetic retrieval keys (Double Metaphone primary/alternate, acronym-
    /// expanded variants, or Arabic/Persian normalized skeletons).
    public let phoneticKeys: [String]
    /// Fine-grained pronunciation skeleton (vowel-aware IPA-lite or normalized
    /// script form) used alongside Double Metaphone for similarity scoring.
    public let pronunciationSkeletons: [String]
    /// Whether the term contains Arabic/Persian script characters.
    public let isArabicOrPersian: Bool
}

/// A phonetically retrieved candidate span + hotword pair awaiting acoustic
/// verification.
public struct PhoneticSpanCandidate: Sendable, Equatable {
    /// Half-open word index range in the decoded `[DecodedWordSpan]`.
    public let wordRange: Range<Int>
    /// Half-open token index range in the decoded `[AlignedToken]`.
    public let tokenRange: Range<Int>
    /// Audio start time in seconds of the matched span.
    public let startTime: Float
    /// Audio end time in seconds of the matched span.
    public let endTime: Float
    /// Original lexical text of the matched span (clean words joined by space).
    public let originalSpanText: String
    /// Candidate canonical hotword string from `STTContext.hotwords`.
    public let hotword: String
    /// Phonetic retrieval similarity in `[0, 1]`. Used strictly for candidate
    /// retrieval, never as a standalone replacement decision.
    public let phoneticSimilarity: Double
    /// Whether this candidate pair falls inside an English common-word
    /// homophone trap (e.g. `main`/`Maine`, `there`/`their`, `queen`/`Qwen`).
    public let isCommonWordHomophonePair: Bool
    /// Whether the matched utterance span is isolated (single-word utterance
    /// or lacking independent disambiguating context).
    public let isIsolatedUtterance: Bool
}

// MARK: - Isolated Common-Word Homophone Guard

/// Guards against flipping isolated common-word homophones (`main`/`Maine`,
/// `there`/`their`, etc.) where acoustics alone cannot distinguish spellings.
public enum HomophoneGuard {
    /// Curated equivalence classes of common English words and high-risk
    /// homophone traps. Lowercased keys map to their group ID.
    private static let homophoneGroups: [[String]] = [
        ["main", "maine", "mane"],
        ["there", "their", "they're"],
        ["here", "hear"],
        ["to", "too", "two"],
        ["for", "four", "fore"],
        ["by", "buy", "bye"],
        ["no", "know"],
        ["new", "knew", "gnu"],
        ["right", "write", "rite"],
        ["wait", "weight"],
        ["week", "weak"],
        ["peace", "piece"],
        ["plain", "plane"],
        ["pair", "pear", "pare"],
        ["see", "sea"],
        ["sun", "son"],
        ["wood", "would"],
        ["weather", "whether"],
        ["site", "sight", "cite"],
        ["role", "roll"],
        ["sail", "sale"],
        ["meet", "meat"],
        ["one", "won"],
        ["road", "rode"],
        ["root", "route"],
        ["hour", "our"],
        ["knight", "night"],
        ["mail", "male"],
        ["cell", "sell"],
        ["cent", "sent", "scent"],
        ["fair", "fare"],
        ["dear", "deer"],
        ["break", "brake"],
        ["flour", "flower"],
        ["steal", "steel"],
        ["tail", "tale"],
        ["wear", "where", "ware"],
        ["led", "lead"],
        ["read", "red"],
        ["blue", "blew"],
        ["threw", "through", "thru"],
        ["queen", "qwen", "quinn"],
        ["allowed", "aloud"],
        ["ate", "eight"],
        ["be", "bee"],
        ["bear", "bare"],
        ["beat", "beet"],
        ["board", "bored"],
        ["die", "dye"],
        ["feat", "feet"],
        ["flew", "flu"],
        ["grown", "groan"],
        ["guessed", "guest"],
        ["hall", "haul"],
        ["heal", "heel"],
        ["higher", "hire"],
        ["him", "hymn"],
        ["hole", "whole"],
        ["idle", "idol"],
        ["in", "inn"],
        ["its", "it's"],
        ["knot", "not"],
        ["knows", "nose"],
        ["loan", "lone"],
        ["made", "maid"],
        ["mind", "mined"],
        ["miner", "minor"],
        ["missed", "mist"],
        ["morning", "mourning"],
        ["none", "nun"],
        ["oar", "or", "ore"],
        ["pail", "pale"],
        ["pain", "pane"],
        ["passed", "past"],
        ["patience", "patients"],
        ["pause", "paws"],
        ["peak", "peek"],
        ["phase", "faze"],
        ["pie", "pi"],
        ["pole", "poll"],
        ["poor", "pour", "pore"],
        ["pray", "prey"],
        ["principal", "principle"],
        ["profit", "prophet"],
        ["rain", "reign", "rein"],
        ["raise", "rays"],
        ["rap", "wrap"],
        ["real", "reel"],
        ["ring", "wring"],
        ["rose", "rows"],
        ["scene", "seen"],
        ["seam", "seem"],
        ["sew", "so", "sow"],
        ["shoe", "shoo"],
        ["side", "sighed"],
        ["soar", "sore"],
        ["sole", "soul"],
        ["some", "sum"],
        ["stair", "stare"],
        ["stake", "steak"],
        ["suite", "sweet"],
        ["team", "teem"],
        ["tear", "tier"],
        ["thrown", "throne"],
        ["tide", "tied"],
        ["toe", "tow"],
        ["vain", "vein", "vane"],
        ["vary", "very"],
        ["waist", "waste"],
        ["way", "weigh"],
        ["whose", "who's"],
        ["your", "you're"],
    ]

    /// Lowercased common English words that belong to a homophone pair (the
    /// ordinary common word side that must never be flipped in isolation).
    public static let commonHomophoneWords: Set<String> = {
        var words: Set<String> = []
        for group in homophoneGroups {
            for word in group {
                words.insert(word)
            }
        }
        return words
    }()

    private static let wordToGroupID: [String: Int] = {
        var map: [String: Int] = [:]
        for (idx, group) in homophoneGroups.enumerated() {
            for word in group {
                map[word] = idx
            }
        }
        return map
    }()

    /// Frequent English function/stop words that must never be retrieved as
    /// standalone single-word targets for biasing.
    public static let stopwords: Set<String> = [
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by",
        "can", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "him", "his", "i", "if", "in", "into", "is", "it",
        "its", "me", "my", "no", "not", "of", "on", "or", "our", "out",
        "she", "so", "than", "that", "the", "them", "then", "they", "this",
        "to", "up", "us", "was", "we", "were", "what", "when", "who",
        "will", "with", "you", "your",
    ]

    /// Returns `true` when `original` and `candidate` belong to the same
    /// curated common-word homophone equivalence class (e.g. `main`/`Maine`,
    /// `there`/`their`, `queen`/`Qwen`), OR when they are identical under
    /// case folding and `original` is a common homophone word.
    public static func isCommonWordHomophonePair(
        original: String,
        candidate: String
    ) -> Bool {
        let origLower = original.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let candLower = candidate.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !origLower.isEmpty, !candLower.isEmpty else { return false }

        let origStripped = origLower.replacingOccurrences(of: "'", with: "")
        let candStripped = candLower.replacingOccurrences(of: "'", with: "")

        if origLower == candLower || origStripped == candStripped {
            return commonHomophoneWords.contains(origLower)
                || commonHomophoneWords.contains(origStripped)
        }
        let g1 = wordToGroupID[origLower] ?? wordToGroupID[origStripped]
        let g2 = wordToGroupID[candLower] ?? wordToGroupID[candStripped]
        if let g1, let g2 {
            return g1 == g2
        }
        return false
    }

    /// Returns `true` when flipping `original` -> `candidate` is an
    /// unsupported isolated common-word homophone flip and MUST be blocked.
    ///
    /// Policy (ENG-303 Decided Design):
    /// - Never flip isolated common-word homophones (`main`/`Maine`,
    ///   `there`/`their`, `here`/`hear`, `queen`/`Qwen`, etc.) in a 1-word
    ///   utterance or when no acoustic/contextual disambiguation exists.
    public static func isBlockedIsolatedHomophoneFlip(
        original: String,
        candidate: String,
        isIsolatedUtterance: Bool,
        rawJointMargin: Float?,
        requiredHomophoneJointMargin: Float
    ) -> Bool {
        guard isCommonWordHomophonePair(original: original, candidate: candidate) else {
            return false
        }
        // In an isolated single-word utterance, acoustics cannot distinguish
        // exact homophones (main vs Maine, there vs their) -> unconditionally block.
        if isIsolatedUtterance {
            return true
        }
        // Inside a sentence, an ordinary lowercase common-word homophone
        // (e.g. "main" in "Merge the main branch", "there" in "over there",
        // "queen" in "The chess queen") must NOT be flipped unless the full
        // transducer (encoder + LSTM context) strictly prefers the candidate
        // by at least `requiredHomophoneJointMargin`.
        let isOriginalLowercase = original == original.lowercased()
        if isOriginalLowercase {
            guard let jointMargin = rawJointMargin else {
                return true
            }
            return jointMargin <= requiredHomophoneJointMargin
        }
        return false
    }
}

// MARK: - Phonetic Indexer

/// Pure-Swift phonetic indexer combining Double Metaphone (Latin), acronym/
/// CamelCase pronunciation expansion, vowel-aware pronunciation skeletons, and
/// Arabic/Persian script normalization.
///
/// Used STRICTLY for candidate retrieval from `STTContext.hotwords` in Track C0.
public struct PhoneticIndexer: Sendable {
    public let indexedHotwords: [IndexedHotword]

    public init(hotwords: [String]) {
        var seen: Set<String> = []
        var items: [IndexedHotword] = []
        items.reserveCapacity(hotwords.count)

        for raw in hotwords {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            guard seen.insert(trimmed).inserted else { continue }
            items.append(Self.indexTerm(trimmed))
        }
        self.indexedHotwords = items
    }

    // MARK: - Word Span Extraction

    /// Reconstruct word-level spans with token ranges and timestamps from
    /// aligned subword tokens.
    public static func extractWordSpans(from tokens: [AlignedToken]) -> [DecodedWordSpan] {
        guard !tokens.isEmpty else { return [] }

        struct RawTokenGroup {
            let raw: String
            let range: Range<Int>
            let start: Float
            let end: Float
        }

        // Group tokens into whitespace-delimited words.
        // SentencePiece tokens decoded via `Tokenizer` begin new words with `" "`.
        var groups: [RawTokenGroup] = []
        var currentRaw = ""
        var currentStartIdx = 0
        var currentStartTime: Float = tokens[0].start
        var currentEndTime: Float = tokens[0].end
        var hasActiveWord = false

        for (idx, token) in tokens.enumerated() {
            let text = token.text
            let startsWithSpace = text.first?.isWhitespace == true

            if startsWithSpace && hasActiveWord && !currentRaw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                groups.append(RawTokenGroup(
                    raw: currentRaw,
                    range: currentStartIdx..<idx,
                    start: currentStartTime,
                    end: currentEndTime
                ))
                currentRaw = text
                currentStartIdx = idx
                currentStartTime = token.start
                currentEndTime = token.end
            } else {
                if !hasActiveWord {
                    currentStartIdx = idx
                    currentStartTime = token.start
                    hasActiveWord = true
                }
                currentRaw += text
                currentEndTime = max(currentEndTime, token.end)
            }
        }

        if hasActiveWord && !currentRaw.isEmpty {
            groups.append(RawTokenGroup(
                raw: currentRaw,
                range: currentStartIdx..<tokens.count,
                start: currentStartTime,
                end: currentEndTime
            ))
        }

        var result: [DecodedWordSpan] = []
        result.reserveCapacity(groups.count)
        var prevEndedSentence = true

        for group in groups {
            let affixes = splitWordAffixes(group.raw)
            // Keep punctuation-only tokens attached to the previous word if possible,
            // otherwise emit as a non-lexical span so raw text reconstruction stays lossless.
            if affixes.clean.isEmpty, let last = result.popLast() {
                let merged = DecodedWordSpan(
                    rawText: last.rawText + group.raw,
                    leadingWhitespace: last.leadingWhitespace,
                    leadingPunctuation: last.leadingPunctuation,
                    cleanText: last.cleanText,
                    trailingPunctuation: last.trailingPunctuation + group.raw,
                    tokenRange: last.tokenRange.lowerBound..<group.range.upperBound,
                    startTime: last.startTime,
                    endTime: max(last.endTime, group.end),
                    isSentenceInitial: last.isSentenceInitial
                )
                result.append(merged)
                if merged.trailingPunctuation.contains(where: { $0 == "." || $0 == "!" || $0 == "?" }) {
                    prevEndedSentence = true
                }
                continue
            }

            let span = DecodedWordSpan(
                rawText: group.raw,
                leadingWhitespace: affixes.leadingWhitespace,
                leadingPunctuation: affixes.leadingPunctuation,
                cleanText: affixes.clean,
                trailingPunctuation: affixes.trailingPunctuation,
                tokenRange: group.range,
                startTime: group.start,
                endTime: group.end,
                isSentenceInitial: prevEndedSentence
            )
            result.append(span)
            prevEndedSentence = affixes.trailingPunctuation.contains(where: { $0 == "." || $0 == "!" || $0 == "?" })
        }

        return result
    }

    // MARK: - Candidate Retrieval

    /// Retrieve phonetically similar `(span, hotword)` pairs from decoded words.
    ///
    /// - Parameters:
    ///   - words: Word spans extracted from first-pass `[AlignedToken]`.
    ///   - minSimilarity: Minimum phonetic similarity in `[0, 1]` to retrieve.
    ///   - maxCandidatesPerSpan: Maximum hotwords retained per word span.
    /// - Returns: Retrieved candidates sorted by phonetic similarity descending.
    public func retrieveCandidates(
        words: [DecodedWordSpan],
        minSimilarity: Double = 0.62,
        maxCandidatesPerSpan: Int = 3
    ) -> [PhoneticSpanCandidate] {
        guard !words.isEmpty, !indexedHotwords.isEmpty else { return [] }

        let lexicalWordCount = words.filter { !$0.cleanText.isEmpty }.count
        let isIsolatedUtterance = lexicalWordCount <= 1

        // Determine maximum sliding window width from hotwords (allow +1 word
        // for split compounds like "cloud flare" -> "Cloudflare" or "fast a p i" -> "FastAPI").
        let maxHotwordWords = indexedHotwords.map(\.words.count).max() ?? 1
        let maxWindow = min(words.count, max(maxHotwordWords + 2, 4))

        let canonicalSet = Set(indexedHotwords.map(\.canonical))
        // Precompute word indices already covered by a byte-identical hotword
        // match (e.g. "Jason", "JSON", "نيمار") so neither single-word competing
        // hotwords nor wider sliding windows ("JSON today") can overwrite or
        // absorb adjacent words next to an already-correct hotword.
        var exactProtectedWords: Set<Int> = []
        for start in 0..<words.count {
            guard !words[start].cleanText.isEmpty else { continue }
            for width in 1...min(maxHotwordWords, words.count - start) {
                let end = start + width
                let clean = words[start..<end].map(\.cleanText).filter { !$0.isEmpty }
                if clean.count == width, canonicalSet.contains(clean.joined(separator: " ")) {
                    for wIdx in start..<end { exactProtectedWords.insert(wIdx) }
                }
            }
        }

        var bySpan: [Range<Int>: [PhoneticSpanCandidate]] = [:]

        for start in 0..<words.count {
            guard !words[start].cleanText.isEmpty else { continue }

            for width in 1...maxWindow {
                let end = start + width
                guard end <= words.count else { break }
                guard !words[end - 1].cleanText.isEmpty else { continue }
                if (start..<end).contains(where: { exactProtectedWords.contains($0) }) {
                    continue
                }

                let slice = words[start..<end]
                let cleanWords = slice.map(\.cleanText).filter { !$0.isEmpty }
                guard !cleanWords.isEmpty else { continue }

                // Skip standalone single-word stopword windows.
                if cleanWords.count == 1 {
                    let lower = cleanWords[0].lowercased()
                    if HomophoneGuard.stopwords.contains(lower) || lower.count < 2 {
                        continue
                    }
                }

                // Skip multi-word windows that begin or end with a stopword
                // (prevents absorbing surrounding function words like "to NEMAR" or "the Qwen").
                if cleanWords.count > 1 {
                    let firstLower = cleanWords[0].lowercased()
                    let lastLower = cleanWords[cleanWords.count - 1].lowercased()
                    if HomophoneGuard.stopwords.contains(firstLower)
                        || HomophoneGuard.stopwords.contains(lastLower) {
                        continue
                    }
                }

                let spanText = cleanWords.joined(separator: " ")
                let spanIndexed = Self.indexTerm(spanText)

                var spanCandidates: [PhoneticSpanCandidate] = []
                for hotword in indexedHotwords {
                    // Already byte-identical -> no replacement needed.
                    if spanText == hotword.canonical {
                        continue
                    }
                    // Script mismatch fast-reject (Latin vs Arabic/Persian).
                    if spanIndexed.isArabicOrPersian != hotword.isArabicOrPersian {
                        continue
                    }
                    // Plausible word-count window guard:
                    // A 1-word hotword like "FastAPI" or "Cloudflare" can split into
                    // up to 4 words ("fast a p i"), while a 3-word hotword can match
                    // 2..5 words. Reject absurdly mismatched spans.
                    let minAllowedWidth = max(1, hotword.words.count - 1)
                    let maxAllowedWidth = max(hotword.words.count + 2, hotword.words.count == 1 ? 4 : hotword.words.count + 1)
                    guard width >= minAllowedWidth, width <= maxAllowedWidth else {
                        continue
                    }

                    // Length ratio sanity check on folded character strings so a
                    // 3-char word cannot match a 16-char phrase.
                    let lenA = spanIndexed.joinedFolded.count
                    let lenB = hotword.joinedFolded.count
                    guard lenA >= 2, lenB >= 2 else { continue }
                    let lenRatio = Double(min(lenA, lenB)) / Double(max(lenA, lenB))
                    guard lenRatio >= 0.42 else { continue }

                    let sim = Self.phoneticSimilarity(spanIndexed, hotword)
                    guard sim >= minSimilarity else { continue }

                    let isHomophone = HomophoneGuard.isCommonWordHomophonePair(
                        original: spanText,
                        candidate: hotword.canonical
                    )

                    let tokenRange = words[start].tokenRange.lowerBound..<words[end - 1].tokenRange.upperBound
                    spanCandidates.append(PhoneticSpanCandidate(
                        wordRange: start..<end,
                        tokenRange: tokenRange,
                        startTime: words[start].startTime,
                        endTime: words[end - 1].endTime,
                        originalSpanText: spanText,
                        hotword: hotword.canonical,
                        phoneticSimilarity: sim,
                        isCommonWordHomophonePair: isHomophone,
                        isIsolatedUtterance: isIsolatedUtterance
                    ))
                }

                if !spanCandidates.isEmpty {
                    spanCandidates.sort { lhs, rhs in
                        if lhs.phoneticSimilarity != rhs.phoneticSimilarity {
                            return lhs.phoneticSimilarity > rhs.phoneticSimilarity
                        }
                        return lhs.hotword < rhs.hotword
                    }
                    bySpan[start..<end] = Array(spanCandidates.prefix(maxCandidatesPerSpan))
                }
            }
        }

        return bySpan.values
            .flatMap { $0 }
            .sorted { lhs, rhs in
                if lhs.wordRange.lowerBound != rhs.wordRange.lowerBound {
                    return lhs.wordRange.lowerBound < rhs.wordRange.lowerBound
                }
                if lhs.phoneticSimilarity != rhs.phoneticSimilarity {
                    return lhs.phoneticSimilarity > rhs.phoneticSimilarity
                }
                return lhs.hotword < rhs.hotword
            }
    }

    // MARK: - Term Indexing & Similarity

    public static func indexTerm(_ term: String) -> IndexedHotword {
        let isArFa = containsArabicOrPersian(term)
        if isArFa {
            let norm = normalizeArabicPersian(term)
            let words = norm.split(separator: " ").map(String.init)
            let joined = words.joined()
            let folded = foldArabicPersianPhonetic(joined)
            return IndexedHotword(
                canonical: term,
                words: words,
                joinedFolded: joined,
                phoneticKeys: [folded, joined].uniquedPreservingOrder(),
                pronunciationSkeletons: [joined, folded].uniquedPreservingOrder(),
                isArabicOrPersian: true
            )
        }

        let words = splitCleanLatinWords(term)
        let joinedFolded = words.joined()
        let variants = expandLatinVariants(term: term, words: words)

        var dmKeys: [String] = []
        var skeletons: [String] = []
        for variant in variants {
            let (primary, alternate) = doubleMetaphone(variant)
            if !primary.isEmpty { dmKeys.append(primary) }
            if !alternate.isEmpty, alternate != primary { dmKeys.append(alternate) }
            let skel = ipaLiteSkeleton(variant)
            if !skel.isEmpty { skeletons.append(skel) }
        }

        return IndexedHotword(
            canonical: term,
            words: words,
            joinedFolded: joinedFolded,
            phoneticKeys: dmKeys.uniquedPreservingOrder(),
            pronunciationSkeletons: skeletons.uniquedPreservingOrder(),
            isArabicOrPersian: false
        )
    }

    /// Compute phonetic similarity in `[0, 1]` between two indexed terms.
    public static func phoneticSimilarity(_ a: IndexedHotword, _ b: IndexedHotword) -> Double {
        if a.joinedFolded == b.joinedFolded {
            return 1.0
        }

        var bestDM = 0.0
        for ka in a.phoneticKeys {
            for kb in b.phoneticKeys {
                let s = normalizedEditSimilarity(ka, kb)
                if s > bestDM { bestDM = s }
            }
        }

        var bestSkel = 0.0
        for sa in a.pronunciationSkeletons {
            for sb in b.pronunciationSkeletons {
                let s = normalizedEditSimilarity(sa, sb)
                if s > bestSkel { bestSkel = s }
            }
        }

        let charSim = normalizedEditSimilarity(a.joinedFolded, b.joinedFolded)

        if a.isArabicOrPersian || b.isArabicOrPersian {
            return 0.65 * bestDM + 0.35 * charSim
        }

        // Blend Double Metaphone (consonant-class invariance), IPA-lite
        // pronunciation skeleton (vowel + syllable fidelity), and light
        // orthographic tie-breaker.
        return 0.50 * bestDM + 0.35 * bestSkel + 0.15 * charSim
    }

    // MARK: - Latin Acronym & CamelCase Expansion

    private static let letterPronunciations: [Character: String] = [
        "a": "ay", "b": "bee", "c": "see", "d": "dee", "e": "ee",
        "f": "ef", "g": "jee", "h": "aych", "i": "eye", "j": "jay",
        "k": "kay", "l": "el", "m": "em", "n": "en", "o": "oh",
        "p": "pee", "q": "kyu", "r": "ar", "s": "es", "t": "tee",
        "u": "you", "v": "vee", "w": "doubleyou", "x": "ex", "y": "why",
        "z": "zee",
    ]

    /// Generate plausible spoken variants for technical/CamelCase/acronym terms
    /// (e.g. `FastAPI` -> `"fastapi"`, `"fast a p i"`, `"fast ay pee eye"`;
    /// `LiteLLM` -> `"litellm"`, `"lite el el em"`; `Oaxaca` -> `"wahaka"`).
    private static func expandLatinVariants(term: String, words: [String]) -> [String] {
        var variants: [String] = []
        let joined = words.joined()
        if !joined.isEmpty {
            variants.append(joined)
        }

        // Split CamelCase segments to detect trailing/embedded acronyms (API, LLM, DB, ML, PI, UI, SQL, UC).
        let segments = splitCamelCaseSegments(term)
        if segments.count > 1 {
            let expandedLetters = segments.map { seg -> String in
                if seg.count >= 2 && seg.count <= 4 && seg.allSatisfy({ $0.isUppercase && $0.isASCII }) {
                    return seg.lowercased().compactMap { letterPronunciations[$0] }.joined()
                }
                return seg.lowercased()
            }.joined()
            if !expandedLetters.isEmpty && expandedLetters != joined {
                variants.append(expandedLetters)
            }
        } else if term.count >= 2 && term.count <= 4 && term.allSatisfy({ $0.isUppercase && $0.isASCII }) {
            // Standalone short acronym (e.g., "UC", "NMR", "OSPO", "BIDS").
            let spelled = term.lowercased().compactMap { letterPronunciations[$0] }.joined()
            if !spelled.isEmpty {
                variants.append(spelled)
            }
        }

        // Also handle spaced single letters in ASR output ("fast a p i" -> "fast ay pee eye").
        if words.count > 1 && words.contains(where: { $0.count == 1 }) {
            let expanded = words.map { w -> String in
                if w.count == 1, let ch = w.first, let pron = letterPronunciations[ch] {
                    return pron
                }
                return w
            }.joined()
            if !expanded.isEmpty && expanded != joined {
                variants.append(expanded)
            }
        }

        // Known irregular tech/geo grapheme-to-phoneme stems that standard English
        // Double Metaphone misses (e.g. "oaxaca" -> "wahaka", "kubectl" -> "kubecontrol").
        let lowerJoined = joined.lowercased()
        if lowerJoined.contains("oaxac") {
            variants.append(lowerJoined.replacingOccurrences(of: "oaxac", with: "wahak"))
        }
        if lowerJoined.contains("kubectl") {
            variants.append(lowerJoined.replacingOccurrences(of: "kubectl", with: "kubecontrol"))
            variants.append(lowerJoined.replacingOccurrences(of: "kubectl", with: "kubeseeteeel"))
        }
        if lowerJoined.contains("nginx") {
            variants.append(lowerJoined.replacingOccurrences(of: "nginx", with: "enginex"))
        }
        if lowerJoined.contains("sql") {
            variants.append(lowerJoined.replacingOccurrences(of: "sql", with: "sequel"))
            variants.append(lowerJoined.replacingOccurrences(of: "sql", with: "eskyuel"))
        }
        if lowerJoined.hasPrefix("py") && lowerJoined.count > 2 {
            variants.append("pie" + lowerJoined.dropFirst(2))
        }
        if lowerJoined == "pypi" {
            variants.append("piepie")
            variants.append("piepeeeye")
        }
        if lowerJoined == "qwen" {
            variants.append("kwen")
            variants.append("kwin")
        }

        return variants.uniquedPreservingOrder()
    }

    private static func splitCamelCaseSegments(_ text: String) -> [String] {
        var segments: [String] = []
        var current = ""
        let chars = Array(text)

        for i in 0..<chars.count {
            let ch = chars[i]
            if !ch.isLetter && !ch.isNumber {
                if !current.isEmpty {
                    segments.append(current)
                    current = ""
                }
                continue
            }
            if !current.isEmpty {
                let prev = chars[i - 1]
                let next: Character? = (i + 1 < chars.count) ? chars[i + 1] : nil
                let lowerToUpper = prev.isLowercase && ch.isUppercase
                let acronymToWord = prev.isUppercase && ch.isUppercase && (next?.isLowercase == true)
                if lowerToUpper || acronymToWord {
                    segments.append(current)
                    current = ""
                }
            }
            current.append(ch)
        }
        if !current.isEmpty {
            segments.append(current)
        }
        return segments
    }

    // MARK: - IPA-Lite Pronunciation Skeleton

    /// Vowel-preserving, grapheme-normalized pronunciation skeleton so near-
    /// homophones (`NEMAR`/`Neymar`, `LiteLLM`/`light LLM`, `Cloudflare`/`cloud
    /// floor`) score high while consonant-similar non-matches (`Nadia`/`media`,
    /// `Parakeet`/`bracket`) stay separated.
    public static func ipaLiteSkeleton(_ raw: String) -> String {
        let folded = raw
            .folding(options: [.diacriticInsensitive, .caseInsensitive], locale: Locale(identifier: "en_US_POSIX"))
            .lowercased()
            .filter { $0.isASCII && ($0.isLetter || $0.isNumber) }
        guard !folded.isEmpty else { return "" }

        var s = folded
        // Multi-character English grapheme -> phonetic approximations.
        let replacements: [(String, String)] = [
            ("tion", "shun"),
            ("sion", "zhun"),
            ("ough", "o"),
            ("igh", "ai"),
            ("tch", "ch"),
            ("dge", "j"),
            ("ph", "f"),
            ("sh", "S"),
            ("ch", "C"),
            ("th", "T"),
            ("qu", "kw"),
            ("ck", "k"),
            ("kn", "n"),
            ("wr", "r"),
            ("wh", "w"),
            ("ee", "i"),
            ("ea", "i"),
            ("oo", "u"),
            ("ou", "au"),
            ("ow", "o"),
            ("ay", "e"),
            ("ey", "e"),
            ("ai", "e"),
            ("ei", "e"),
            ("au", "o"),
            ("aw", "o"),
            ("u" + "e", "u"),
            ("ew", "u"),
            ("ie", "i"),
            ("x", "ks"),
            ("c", "k"),
            ("q", "k"),
            ("z", "s"),
        ]
        for (pattern, repl) in replacements {
            s = s.replacingOccurrences(of: pattern, with: repl)
        }

        // Drop silent trailing 'e' on words > 3 chars (e.g. "flare" -> "flar", "base" -> "bas").
        if s.count > 3 && s.hasSuffix("e") {
            s.removeLast()
        }

        // Collapse consecutive duplicate characters.
        var collapsed = ""
        collapsed.reserveCapacity(s.count)
        var prev: Character?
        for ch in s where ch != prev {
            collapsed.append(ch)
            prev = ch
        }
        return collapsed
    }

    // MARK: - Double Metaphone (Latin)

    /// Compact, deterministic Double Metaphone encoder returning `(primary, alternate)`.
    public static func doubleMetaphone(_ input: String) -> (primary: String, alternate: String) {
        let ascii = input
            .folding(options: [.diacriticInsensitive, .caseInsensitive], locale: Locale(identifier: "en_US_POSIX"))
            .uppercased()
            .filter { $0.isASCII && $0.isLetter }
        guard !ascii.isEmpty else { return ("", "") }

        let chars = Array(ascii)
        let n = chars.count
        var primary = ""
        var alternate = ""
        primary.reserveCapacity(n)
        alternate.reserveCapacity(n)

        func charAt(_ index: Int) -> Character {
            (index >= 0 && index < n) ? chars[index] : "\0"
        }

        func isVowel(_ index: Int) -> Bool {
            switch charAt(index) {
            case "A", "E", "I", "O", "U", "Y": return true
            default: return false
            }
        }

        func matches(_ start: Int, _ options: String...) -> Bool {
            guard start >= 0 else { return false }
            for opt in options {
                let len = opt.count
                guard start + len <= n else { continue }
                var ok = true
                for (offset, ch) in opt.enumerated() where chars[start + offset] != ch {
                    ok = false
                    break
                }
                if ok { return true }
            }
            return false
        }

        func append(_ p: String, _ a: String? = nil) {
            primary += p
            alternate += (a ?? p)
        }

        var idx = 0

        // Skip silent initial clusters (gn-, kn-, p+n-, wr-, ps-).
        if matches(0, "GN", "KN", "P" + "N", "WR", "PS") {
            idx += 1
        }
        // Initial X pronounced Z/S.
        if charAt(0) == "X" {
            append("S")
            idx += 1
        }

        while idx < n {
            let ch = charAt(idx)
            switch ch {
            case "A", "E", "I", "O", "U", "Y":
                if idx == 0 {
                    append("A")
                }
                idx += 1

            case "B":
                append("P")
                idx += (charAt(idx + 1) == "B") ? 2 : 1

            case "C":
                if matches(idx, "CH") {
                    if idx > 0 && matches(idx, "CHAE") {
                        append("K", "X")
                    } else if matches(idx, "CHOR", "CHYM", "CHIA", "CHEM") {
                        append("K")
                    } else {
                        append("X", "K")
                    }
                    idx += 2
                } else if matches(idx, "CI", "CE", "CY") {
                    append("S")
                    idx += 1
                } else if matches(idx, "CK", "CG", "CQ") {
                    append("K")
                    idx += 2
                } else {
                    append("K")
                    idx += (charAt(idx + 1) == "C" && !matches(idx + 1, "CE", "CI")) ? 2 : 1
                }

            case "D":
                if matches(idx, "DG") {
                    if matches(idx + 2, "I", "E", "Y") {
                        append("J")
                        idx += 3
                    } else {
                        append("TK")
                        idx += 2
                    }
                } else if matches(idx, "DT", "DD") {
                    append("T")
                    idx += 2
                } else {
                    append("T")
                    idx += 1
                }

            case "F":
                append("F")
                idx += (charAt(idx + 1) == "F") ? 2 : 1

            case "G":
                if charAt(idx + 1) == "H" {
                    if idx > 0 && !isVowel(idx - 1) {
                        append("K")
                    } else if idx == 0 {
                        append(charAt(idx + 2) == "I" ? "J" : "K")
                    }
                    idx += 2
                } else if charAt(idx + 1) == "N" {
                    if idx == 1 && isVowel(0) {
                        append("KN", "N")
                    } else {
                        append("N", "KN")
                    }
                    idx += 2
                } else if matches(idx, "GE", "GI", "GY") {
                    append("J", "K")
                    idx += 1
                } else {
                    append("K")
                    idx += (charAt(idx + 1) == "G") ? 2 : 1
                }

            case "H":
                // Pronounce H only at start before vowel or between vowels.
                if (idx == 0 || isVowel(idx - 1)) && isVowel(idx + 1) {
                    append("H")
                    idx += 2
                } else {
                    idx += 1
                }

            case "J":
                append("J", "H")
                idx += (charAt(idx + 1) == "J") ? 2 : 1

            case "K":
                append("K")
                idx += (charAt(idx + 1) == "K") ? 2 : 1

            case "L":
                append("L")
                idx += (charAt(idx + 1) == "L") ? 2 : 1

            case "M":
                append("M")
                idx += (charAt(idx + 1) == "M") ? 2 : 1

            case "N":
                append("N")
                idx += (charAt(idx + 1) == "N") ? 2 : 1

            case "P":
                if charAt(idx + 1) == "H" {
                    append("F")
                    idx += 2
                } else {
                    append("P")
                    idx += (charAt(idx + 1) == "P" || charAt(idx + 1) == "B") ? 2 : 1
                }

            case "Q":
                append("K")
                idx += (charAt(idx + 1) == "Q") ? 2 : 1

            case "R":
                append("R")
                idx += (charAt(idx + 1) == "R") ? 2 : 1

            case "S":
                if matches(idx, "SH") {
                    append("X")
                    idx += 2
                } else if matches(idx, "SIO", "SIA") {
                    append("S", "X")
                    idx += 3
                } else if matches(idx, "SCH") {
                    append("SK", "X")
                    idx += 3
                } else {
                    append("S")
                    idx += (charAt(idx + 1) == "S" || charAt(idx + 1) == "Z") ? 2 : 1
                }

            case "T":
                if matches(idx, "TION", "TIA", "TCH") {
                    append("X")
                    idx += 3
                } else if matches(idx, "TH") {
                    append("0", "T")
                    idx += 2
                } else {
                    append("T")
                    idx += (charAt(idx + 1) == "T" || charAt(idx + 1) == "D") ? 2 : 1
                }

            case "V":
                append("F")
                idx += (charAt(idx + 1) == "V") ? 2 : 1

            case "W":
                if idx == 0 && isVowel(idx + 1) {
                    append("A", "F")
                } else if matches(idx, "WR") {
                    append("R")
                    idx += 2
                    continue
                } else if isVowel(idx + 1) {
                    append("A", "")
                }
                idx += 1

            case "X":
                append("KS")
                idx += (charAt(idx + 1) == "X") ? 2 : 1

            case "Z":
                append("S")
                idx += (charAt(idx + 1) == "Z") ? 2 : 1

            default:
                idx += 1
            }
        }

        return (primary, alternate)
    }

    // MARK: - Arabic & Persian Normalization

    private static func containsArabicOrPersian(_ text: String) -> Bool {
        text.unicodeScalars.contains { scalar in
            let v = scalar.value
            return (v >= 0x0600 && v <= 0x06FF) || (v >= 0x0750 && v <= 0x077F) || (v >= 0xFB50 && v <= 0xFDFF)
        }
    }

    /// Normalize Arabic/Persian orthographic variants, strip harakat/tatweel,
    /// and replace ZWNJ with a space boundary.
    public static func normalizeArabicPersian(_ text: String) -> String {
        var out = ""
        out.reserveCapacity(text.count)
        for scalar in text.unicodeScalars {
            let v = scalar.value
            // Strip Arabic diacritics / harakat / tatweel.
            if (v >= 0x064B && v <= 0x065F) || v == 0x0670 || v == 0x0640 {
                continue
            }
            if v == 0x200C || v == 0x200D {
                out.append(" ")
                continue
            }
            switch scalar {
            case "\u{0622}", "\u{0623}", "\u{0625}", "\u{0671}":
                out.append("\u{0627}") // alef
            case "\u{0649}", "\u{06CC}", "\u{0626}":
                out.append("\u{064A}") // yeh
            case "\u{06A9}":
                out.append("\u{0643}") // kaf
            case "\u{0629}", "\u{06C0}", "\u{06C1}":
                out.append("\u{0647}") // heh
            case "\u{0624}":
                out.append("\u{0648}") // waw
            default:
                if CharacterSet.whitespacesAndNewlines.contains(scalar) {
                    out.append(" ")
                } else if !CharacterSet.punctuationCharacters.contains(scalar) {
                    out.append(Character(scalar))
                }
            }
        }
        return out
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: " ")
    }

    /// Coarse consonant-class phonetic folding for Arabic/Persian candidate retrieval.
    private static func foldArabicPersianPhonetic(_ normalized: String) -> String {
        var out = ""
        out.reserveCapacity(normalized.count)
        for ch in normalized {
            switch ch {
            case "ط": out.append("ت")
            case "ص", "ث": out.append("س")
            case "ذ", "ض", "ظ", "ژ": out.append("ز")
            case "غ": out.append("ق")
            case "ح": out.append("ه")
            case "پ": out.append("ب")
            case "چ": out.append("ج")
            case "گ": out.append("ك")
            case "ڤ": out.append("ف")
            default: out.append(ch)
            }
        }
        return out
    }

    // MARK: - String Helpers

    private struct WordAffixes {
        let leadingWhitespace: String
        let leadingPunctuation: String
        let clean: String
        let trailingPunctuation: String
    }

    private static func splitWordAffixes(_ raw: String) -> WordAffixes {
        let chars = Array(raw)
        var i = 0
        while i < chars.count && chars[i].isWhitespace {
            i += 1
        }
        let leadWS = String(chars[0..<i])

        var start = i
        while start < chars.count && !isLexicalChar(chars[start]) {
            start += 1
        }
        let leadPunct = String(chars[i..<start])

        var end = chars.count
        while end > start && !isLexicalChar(chars[end - 1]) {
            end -= 1
        }
        let clean = String(chars[start..<end])
        let trailPunct = String(chars[end..<chars.count])
        return WordAffixes(
            leadingWhitespace: leadWS,
            leadingPunctuation: leadPunct,
            clean: clean,
            trailingPunctuation: trailPunct
        )
    }

    private static func isLexicalChar(_ ch: Character) -> Bool {
        ch.isLetter || ch.isNumber
    }

    private static func splitCleanLatinWords(_ text: String) -> [String] {
        let folded = text.folding(
            options: [.diacriticInsensitive, .caseInsensitive],
            locale: Locale(identifier: "en_US_POSIX")
        ).lowercased()

        var words: [String] = []
        var current = ""
        for ch in folded {
            if ch.isLetter || ch.isNumber {
                current.append(ch)
            } else if ch == "'" && !current.isEmpty {
                // Keep internal apostrophe stripped from phonetic word join.
                continue
            } else if !current.isEmpty {
                words.append(current)
                current = ""
            }
        }
        if !current.isEmpty {
            words.append(current)
        }
        return words
    }

    /// Normalized Damerau-Levenshtein similarity in `[0, 1]`.
    public static func normalizedEditSimilarity(_ a: String, _ b: String) -> Double {
        if a == b { return 1.0 }
        let ca = Array(a)
        let cb = Array(b)
        let m = ca.count
        let n = cb.count
        guard m > 0, n > 0 else { return 0.0 }

        var dp = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        for i in 0...m { dp[i][0] = i }
        for j in 0...n { dp[0][j] = j }

        for i in 1...m {
            for j in 1...n {
                let cost = (ca[i - 1] == cb[j - 1]) ? 0 : 1
                var best = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost
                )
                if i > 1 && j > 1 && ca[i - 1] == cb[j - 2] && ca[i - 2] == cb[j - 1] {
                    best = min(best, dp[i - 2][j - 2] + 1)
                }
                dp[i][j] = best
            }
        }

        let maxLen = max(m, n)
        return max(0.0, 1.0 - Double(dp[m][n]) / Double(maxLen))
    }
}

private extension Array where Element: Hashable {
    func uniquedPreservingOrder() -> [Element] {
        var seen: Set<Element> = []
        var result: [Element] = []
        result.reserveCapacity(count)
        for elem in self where seen.insert(elem).inserted {
            result.append(elem)
        }
        return result
    }
}
