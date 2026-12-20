// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Aho-Corasick prefix-trie biasing automaton over Parakeet SentencePiece token IDs.
///
/// Implements potential-based shaping with word-boundary-guarded completion reward and exact EOS refund:
/// - Root state `0` has `Φ(0) = 0`.
/// - Every trie state `s` at depth `d` has bounded shaping potential
///   `Φ(s) = β * min(d, maxPotentialDepth)`.
/// - Reaching a terminal node defers paying `λ * R_complete` until a trailing word boundary
///   (SentencePiece `"▁"` word-start, punctuation/symbol separator, or EOS) is observed.
///   If instead a non-boundary continuation subword follows (e.g. `al` after `▁cat` in `catalog`),
///   the pending completion is revoked and `-Φ(s)` refunds the temporary shaping potential to `0.0`.
/// - Transition `(s, t) -> s'` yields:
///   `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)`
///   where `R_complete(s, t) > 0` iff `s` is a pending terminal state and `t` is a trailing word boundary.
/// - At end-of-utterance, every hypothesis in state `s_T` receives `eosTransition(for: s_T)`:
///   `Δ_EOS = λ * R_complete_EOS(s_T) - Φ(s_T)` (EOS acts as a valid trailing word boundary).
///
/// Telescoping invariants (verified by unit tests):
/// - Any incomplete/abandoned partial match yields exact net reward `0.0`.
/// - Any hotword matched only as a non-boundary prefix of a longer word (e.g. `cat` inside `catalog`)
///   yields exact net reward `0.0` and `0` completed tokens.
/// - Any whole-word completed phrase of length `L` followed by a word boundary or EOS yields
///   exact net reward `+λ * min(L, maxPotentialDepth)`.
public struct ParakeetBiasingAutomaton: Sendable {
    public struct Node: Sendable {
        public let depth: Int
        public var children: [Int: Int]
        public var failure: Int
        /// Phrase completion reward mass at this exact node (`0` if non-terminal).
        public var terminalReward: Float
        /// Length of the phrase completed at this node (`0` if non-terminal).
        public var terminalLength: Int
        /// Potential `Φ(s)` for this state.
        public var potential: Float
        /// Cumulative reward already awarded on an ancestor prefix of this state
        /// (prevents double-counting when one hotword is a word-boundary prefix of another).
        public var awardedPrefixReward: Float
        /// Cumulative completed tokens already credited on an ancestor prefix of this state.
        public var awardedPrefixTokens: Int
        /// Optional deferred-apostrophe state linked from a pending terminal trie node
        /// (engine#332: defer completion across bare apostrophes until next token/EOS).
        public var deferredBoundaryState: Int?
        /// True for synthetic deferred-apostrophe nodes (no outgoing trie edges).
        public var isDeferredBoundary: Bool
    }

    public struct Transition: Sendable, Equatable {
        public let nextState: Int
        /// Net biasing delta `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)`.
        public let delta: Float
        /// Unweighted `R_complete(s, t)` triggered on this transition (`0` if not a completion).
        public let completionReward: Float
        /// Number of biased tokens credited upon completion (`0` if not a completion).
        public let completedTokens: Int
        /// True if this transition advanced along a hotword edge (depth increased or matched trie).
        public let isTrieMatch: Bool
    }

    public let nodes: [Node]
    public let completionLambda: Float
    public let potentialBeta: Float
    public let maxPotentialDepth: Int
    public let phraseCount: Int
    /// Fast-lookup set of all token IDs that can start a hotword from root state `0`.
    public let rootTokenIDs: Set<Int>
    /// Sorted unique token IDs appearing on any trie edge (used for O(M) GPU sparse joint gather).
    public let allTrieTokenIDs: [Int]
    /// Precomputed per-state `(tokenID, slot)` continuations into `allTrieTokenIDs` (zero per-frame allocation).
    public let activeContinuationTokenSlots: [[(tokenID: Int, slot: Int)]]
    /// Precomputed per-state direct child `(tokenID, slot)` edges into `allTrieTokenIDs`.
    public let directChildTokenSlots: [[(tokenID: Int, slot: Int)]]

    /// Optional dense O(1) mask of trailing word-boundary tokens (from `Tokenizer`).
    private let wordBoundaryMask: [Bool]?
    /// Optional explicit set of trailing word-boundary token IDs (for synthetic tests).
    private let wordBoundaryTokenSet: Set<Int>?
    /// Optional dense O(1) mask of deferred word-boundary tokens (bare apostrophes `'`/`’`).
    private let deferredBoundaryMask: [Bool]?
    /// Optional explicit set of deferred word-boundary token IDs (for synthetic tests).
    private let deferredBoundaryTokenSet: Set<Int>?

    public var isEmpty: Bool {
        phraseCount == 0
    }

    /// Returns true if emitting `tokenID` counts as a definite trailing word boundary for
    /// confirming a pending hotword completion.
    @inline(__always)
    public func isWordBoundary(token tokenID: Int) -> Bool {
        if let mask = wordBoundaryMask {
            return tokenID >= 0 && tokenID < mask.count && mask[tokenID]
        }
        if let set = wordBoundaryTokenSet {
            return set.contains(tokenID)
        }
        return !isDeferredWordBoundary(token: tokenID)
    }

    /// Returns true if emitting `tokenID` is a bare apostrophe (`'` / `’`) that defers
    /// completion confirmation until the following token or EOS (engine#332).
    @inline(__always)
    public func isDeferredWordBoundary(token tokenID: Int) -> Bool {
        if let mask = deferredBoundaryMask {
            return tokenID >= 0 && tokenID < mask.count && mask[tokenID]
        }
        if let set = deferredBoundaryTokenSet {
            return set.contains(tokenID)
        }
        return false
    }

    /// Returns `true` when `state` is a completed trie leaf (terminal with no child edges).
    /// Used by the C2.1 greedy comparator to reset to root on completed leaves so
    /// overlapping phrases (`New York` / `York City`) do not chain via failure links (engine#332).
    @inline(__always)
    public func isCompletedLeaf(state: Int) -> Bool {
        guard state > 0, state < nodes.count else { return false }
        let node = nodes[state]
        return !node.isDeferredBoundary && node.terminalReward > 0 && node.children.isEmpty
    }

    /// Build an Aho-Corasick biasing automaton from already-encoded token ID sequences.
    public init(
        encodedPhrases: [[Int]],
        completionLambda: Float = 1.2,
        potentialBeta: Float = 0.6,
        maxPotentialDepth: Int = 8,
        wordBoundaryTokenIDs: Set<Int>? = nil,
        deferredBoundaryTokenIDs: Set<Int>? = nil
    ) {
        self.init(
            encodedPhrases: encodedPhrases,
            completionLambda: completionLambda,
            potentialBeta: potentialBeta,
            maxPotentialDepth: maxPotentialDepth,
            wordBoundaryMask: nil,
            wordBoundaryTokenSet: wordBoundaryTokenIDs,
            deferredBoundaryMask: nil,
            deferredBoundaryTokenSet: deferredBoundaryTokenIDs
        )
    }

    private init(
        encodedPhrases: [[Int]],
        completionLambda: Float,
        potentialBeta: Float,
        maxPotentialDepth: Int,
        wordBoundaryMask: [Bool]?,
        wordBoundaryTokenSet: Set<Int>?,
        deferredBoundaryMask: [Bool]?,
        deferredBoundaryTokenSet: Set<Int>?
    ) {
        self.completionLambda = completionLambda
        self.potentialBeta = min(max(0, potentialBeta), max(0, completionLambda))
        self.maxPotentialDepth = max(1, maxPotentialDepth)
        self.wordBoundaryMask = wordBoundaryMask
        self.wordBoundaryTokenSet = wordBoundaryTokenSet
        self.deferredBoundaryMask = deferredBoundaryMask
        self.deferredBoundaryTokenSet = deferredBoundaryTokenSet

        let checkDeferred: (Int) -> Bool = { tokenID in
            if let mask = deferredBoundaryMask {
                return tokenID >= 0 && tokenID < mask.count && mask[tokenID]
            }
            if let set = deferredBoundaryTokenSet {
                return set.contains(tokenID)
            }
            return false
        }

        let checkBoundary: (Int) -> Bool = { tokenID in
            if checkDeferred(tokenID) {
                return false
            }
            if let mask = wordBoundaryMask {
                return tokenID >= 0 && tokenID < mask.count && mask[tokenID]
            }
            if let set = wordBoundaryTokenSet {
                return set.contains(tokenID)
            }
            return true
        }

        var builtNodes: [Node] = [
            Node(
                depth: 0,
                children: [:],
                failure: 0,
                terminalReward: 0,
                terminalLength: 0,
                potential: 0,
                awardedPrefixReward: 0,
                awardedPrefixTokens: 0,
                deferredBoundaryState: nil,
                isDeferredBoundary: false
            )
        ]

        // Deduplicate non-empty token sequences deterministically.
        var seen: Set<[Int]> = []
        var uniquePhrases: [[Int]] = []
        for seq in encodedPhrases where !seq.isEmpty {
            if seen.insert(seq).inserted {
                uniquePhrases.append(seq)
            }
        }
        self.phraseCount = uniquePhrases.count

        // 1. Insert all phrases into prefix trie.
        for seq in uniquePhrases {
            var state = 0
            for (idx, tokenID) in seq.enumerated() {
                if let next = builtNodes[state].children[tokenID] {
                    state = next
                } else {
                    let nextState = builtNodes.count
                    let depth = idx + 1
                    let pot = self.potentialBeta * Float(min(depth, self.maxPotentialDepth))
                    builtNodes.append(
                        Node(
                            depth: depth,
                            children: [:],
                            failure: 0,
                            terminalReward: 0,
                            terminalLength: 0,
                            potential: pot,
                            awardedPrefixReward: 0,
                            awardedPrefixTokens: 0,
                            deferredBoundaryState: nil,
                            isDeferredBoundary: false
                        )
                    )
                    builtNodes[state].children[tokenID] = nextState
                    state = nextState
                }
            }
            let rewardMass = Float(min(seq.count, self.maxPotentialDepth))
            if rewardMass > builtNodes[state].terminalReward {
                builtNodes[state].terminalReward = rewardMass
                builtNodes[state].terminalLength = seq.count
            }
        }

        // 2. Build Aho-Corasick failure links via BFS and propagate awardedPrefixReward
        //    only across word-boundary edges (so nested multi-word hotwords like "Yooz" ->
        //    "Yooz Dev" never double-count, while non-boundary extensions like "cat" -> "catalog"
        //    keep awardedPrefixReward = 0 because "cat" was not confirmed on "al").
        var queue: [Int] = []
        queue.reserveCapacity(builtNodes.count)
        for (_, child) in builtNodes[0].children {
            builtNodes[child].failure = 0
            queue.append(child)
        }

        var head = 0
        while head < queue.count {
            let current = queue[head]
            head += 1

            for (tokenID, child) in builtNodes[current].children {
                if checkBoundary(tokenID)
                    && builtNodes[current].terminalReward > builtNodes[current].awardedPrefixReward {
                    builtNodes[child].awardedPrefixReward = builtNodes[current].terminalReward
                    builtNodes[child].awardedPrefixTokens = builtNodes[current].terminalLength
                } else {
                    builtNodes[child].awardedPrefixReward = builtNodes[current].awardedPrefixReward
                    builtNodes[child].awardedPrefixTokens = builtNodes[current].awardedPrefixTokens
                    // When an explicit trie phrase extends a pending terminal across a bare
                    // apostrophe (e.g. hotwords ["can", "can't"]), carry the deferred terminal
                    // mass onto the apostrophe node so `"can' "` still confirms `"can"` while
                    // `"can't"` confirms only `"can't"` without double-counting.
                    if checkDeferred(tokenID),
                       builtNodes[current].terminalReward > builtNodes[current].awardedPrefixReward,
                       builtNodes[child].terminalReward == 0 {
                        builtNodes[child].terminalReward = builtNodes[current].terminalReward
                        builtNodes[child].terminalLength = builtNodes[current].terminalLength
                    }
                }

                var fail = builtNodes[current].failure
                while fail != 0 && builtNodes[fail].children[tokenID] == nil {
                    fail = builtNodes[fail].failure
                }
                if let target = builtNodes[fail].children[tokenID], target != child {
                    builtNodes[child].failure = target
                } else {
                    builtNodes[child].failure = 0
                }
                queue.append(child)
            }
        }

        // 3. Allocate one deferred-apostrophe state per pending terminal node so
        //    word-internal apostrophes (`can't` = `▁can`, `'`, `t`) defer confirmation
        //    without allocating during decode (engine#332).
        let trieNodeCount = builtNodes.count
        for idx in 1..<trieNodeCount {
            let node = builtNodes[idx]
            guard node.terminalReward > node.awardedPrefixReward else { continue }
            let deferredIdx = builtNodes.count
            builtNodes.append(
                Node(
                    depth: node.depth,
                    children: [:],
                    failure: 0,
                    terminalReward: node.terminalReward,
                    terminalLength: node.terminalLength,
                    potential: node.potential,
                    awardedPrefixReward: node.awardedPrefixReward,
                    awardedPrefixTokens: node.awardedPrefixTokens,
                    deferredBoundaryState: nil,
                    isDeferredBoundary: true
                )
            )
            builtNodes[idx].deferredBoundaryState = deferredIdx
        }

        self.nodes = builtNodes
        self.rootTokenIDs = Set(builtNodes[0].children.keys)

        // Precompute sorted unique trie token IDs and per-state continuation slots
        // so C2.2 decoding can gather only O(M) automaton token log-probs on GPU
        // without copying or scanning the full 8192-token vocabulary per frame.
        var uniqueTokens: Set<Int> = []
        for node in builtNodes {
            for tokenID in node.children.keys {
                uniqueTokens.insert(tokenID)
            }
        }
        let sortedTokens = uniqueTokens.sorted()
        var slotByToken: [Int: Int] = [:]
        slotByToken.reserveCapacity(sortedTokens.count)
        for (slot, tok) in sortedTokens.enumerated() {
            slotByToken[tok] = slot
        }

        let rootPairs: [(tokenID: Int, slot: Int)] = builtNodes[0].children.keys
            .sorted()
            .compactMap { tok in slotByToken[tok].map { (tok, $0) } }

        var activeSlots = [[(tokenID: Int, slot: Int)]](repeating: [], count: builtNodes.count)
        var directSlots = [[(tokenID: Int, slot: Int)]](repeating: [], count: builtNodes.count)
        for stateIdx in 0..<builtNodes.count {
            directSlots[stateIdx] = builtNodes[stateIdx].children.keys
                .sorted()
                .compactMap { tok in slotByToken[tok].map { (tok, $0) } }

            if stateIdx == 0 || builtNodes[stateIdx].isDeferredBoundary {
                activeSlots[stateIdx] = rootPairs
            } else {
                var combined: Set<Int> = self.rootTokenIDs
                var cursor = stateIdx
                while cursor != 0 {
                    for tok in builtNodes[cursor].children.keys {
                        combined.insert(tok)
                    }
                    cursor = builtNodes[cursor].failure
                }
                activeSlots[stateIdx] = combined.sorted().compactMap { tok in
                    slotByToken[tok].map { (tok, $0) }
                }
            }
        }
        self.allTrieTokenIDs = sortedTokens
        self.activeContinuationTokenSlots = activeSlots
        self.directChildTokenSlots = directSlots
    }

    /// Convenience initializer compiling raw hotword strings via canonical SentencePiece `Tokenizer`.
    public init(
        hotwords: [String],
        tokenizer: Tokenizer,
        config: ParakeetBiasingConfig
    ) {
        var encoded: [[Int]] = []
        encoded.reserveCapacity(min(hotwords.count, config.maxHotwords))

        var count = 0
        for raw in hotwords {
            guard count < config.maxHotwords else { break }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            guard trimmed.count >= config.minHotwordChars else { continue }
            guard let ids = tokenizer.encodeStrict(trimmed, addDummyPrefix: true) else {
                continue
            }
            encoded.append(ids)
            count += 1

            if config.includeNaturalCaseVariants {
                let asciiLetters = trimmed.filter { $0.isASCII && $0.isLetter }
                if !trimmed.contains(" "),
                   asciiLetters.count >= 4,
                   asciiLetters.allSatisfy(\.isUppercase) {
                    let lowered = trimmed.lowercased()
                    let titled = lowered.prefix(1).uppercased() + lowered.dropFirst()
                    if let titledIDs = tokenizer.encodeStrict(titled, addDummyPrefix: true) {
                        encoded.append(titledIDs)
                    }
                }
            }
        }

        let vocabCount = tokenizer.vocabulary.count
        var mask = [Bool](repeating: false, count: vocabCount)
        var deferredMask = [Bool](repeating: false, count: vocabCount)
        if !encoded.isEmpty {
            for id in 0..<vocabCount {
                mask[id] = tokenizer.isTrailingWordBoundary(token: id)
                deferredMask[id] = tokenizer.isBareApostrophe(token: id)
            }
        }

        self.init(
            encodedPhrases: encoded,
            completionLambda: config.completionLambda,
            potentialBeta: config.potentialBeta,
            maxPotentialDepth: config.maxPotentialDepth,
            wordBoundaryMask: mask,
            wordBoundaryTokenSet: nil,
            deferredBoundaryMask: deferredMask,
            deferredBoundaryTokenSet: nil
        )
    }

    /// Potential `Φ(s)` of automaton state `s`.
    @inline(__always)
    public func potential(of state: Int) -> Float {
        guard state >= 0, state < nodes.count else { return 0 }
        return nodes[state].potential
    }

    /// Exact EOS potential refund `-Φ(s_T)` for state `s_T` (excluding any EOS completion reward).
    @inline(__always)
    public func eosRefund(for state: Int) -> Float {
        -potential(of: state)
    }

    /// Exact EOS transition from `state` to root `0`.
    ///
    /// Because EOS is a valid trailing word boundary:
    /// - Incomplete non-terminal states receive pure potential refund `-Φ(s_T)`.
    /// - Pending terminal states receive `λ * R_complete(s_T) - Φ(s_T)` and credit their
    ///   remaining completed tokens.
    public func eosTransition(for state: Int) -> Transition {
        guard !isEmpty, state > 0, state < nodes.count else {
            return Transition(
                nextState: 0,
                delta: 0,
                completionReward: 0,
                completedTokens: 0,
                isTrieMatch: false
            )
        }
        let node = nodes[state]
        var rComplete: Float = 0
        var completedTokens = 0
        if node.terminalReward > 0 {
            rComplete = max(0, node.terminalReward - node.awardedPrefixReward)
            completedTokens = max(0, node.terminalLength - node.awardedPrefixTokens)
        }
        let delta = completionLambda * rComplete - node.potential
        return Transition(
            nextState: 0,
            delta: delta,
            completionReward: rComplete,
            completedTokens: completedTokens,
            isTrieMatch: false
        )
    }

    /// Return the direct continuation token IDs reachable from `state` (including failure-link
    /// continuations and root starters) that advance along the trie.
    public func activeContinuationTokens(from state: Int) -> Set<Int> {
        guard !isEmpty else { return [] }
        var result = rootTokenIDs
        var cursor = (state >= 0 && state < nodes.count) ? state : 0
        while cursor != 0 {
            for tokenID in nodes[cursor].children.keys {
                result.insert(tokenID)
            }
            cursor = nodes[cursor].failure
        }
        return result
    }

    /// Direct child continuation tokens strictly advancing the current partial match
    /// (does not include root restart tokens unless `state == 0`).
    public func directChildren(of state: Int) -> [Int: Int] {
        guard state >= 0, state < nodes.count else { return [:] }
        return nodes[state].children
    }

    /// Advance the automaton from `state` on non-blank token `tokenID`, returning the
    /// next state and exact shaping + boundary-guarded completion reward delta:
    /// `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)`.
    public func step(from state: Int, token tokenID: Int) -> Transition {
        guard !isEmpty, state >= 0, state < nodes.count else {
            return Transition(
                nextState: 0,
                delta: 0,
                completionReward: 0,
                completedTokens: 0,
                isTrieMatch: false
            )
        }

        let currentNode = nodes[state]
        let phiBefore = currentNode.potential

        // Word-internal apostrophe boundary guard (engine#332):
        // Bare apostrophes (`'` / `’`) defer pending completion until the following
        // token or EOS rather than immediately confirming inside contractions
        // (`can't` = `▁can`, `'`, `t`).
        if isDeferredWordBoundary(token: tokenID) {
            var cursor = state
            while cursor != 0 && nodes[cursor].children[tokenID] == nil {
                cursor = nodes[cursor].failure
            }
            if let matched = nodes[cursor].children[tokenID] {
                let phiAfter = nodes[matched].potential
                return Transition(
                    nextState: matched,
                    delta: phiAfter - phiBefore,
                    completionReward: 0,
                    completedTokens: 0,
                    isTrieMatch: true
                )
            }
            if !currentNode.isDeferredBoundary, let deferred = currentNode.deferredBoundaryState {
                let phiAfter = nodes[deferred].potential
                return Transition(
                    nextState: deferred,
                    delta: phiAfter - phiBefore,
                    completionReward: 0,
                    completedTokens: 0,
                    isTrieMatch: false
                )
            }
            return Transition(
                nextState: 0,
                delta: -phiBefore,
                completionReward: 0,
                completedTokens: 0,
                isTrieMatch: false
            )
        }

        let isBoundary = isWordBoundary(token: tokenID)

        // 1. Confirm a pending completion at `state` ONLY if `tokenID` is a definite trailing
        //    word boundary. Non-boundary subword continuations (e.g. `al` after `▁cat` in
        //    `catalog`, or `t` after deferred `▁can` + `'` in `can't`) never confirm it.
        var rComplete: Float = 0
        var completedTokens = 0
        if currentNode.terminalReward > 0 && isBoundary {
            rComplete = max(0, currentNode.terminalReward - currentNode.awardedPrefixReward)
            completedTokens = max(0, currentNode.terminalLength - currentNode.awardedPrefixTokens)
        }

        // 2. Walk failure links until a child edge for `tokenID` is found or root is reached.
        var cursor = state
        while cursor != 0 && nodes[cursor].children[tokenID] == nil {
            cursor = nodes[cursor].failure
        }

        let nextState: Int
        let isTrieMatch: Bool
        if let matched = nodes[cursor].children[tokenID] {
            nextState = matched
            isTrieMatch = true
        } else {
            nextState = 0
            isTrieMatch = false
        }

        let phiAfter = nodes[nextState].potential
        let delta = completionLambda * rComplete + (phiAfter - phiBefore)

        return Transition(
            nextState: nextState,
            delta: delta,
            completionReward: rComplete,
            completedTokens: completedTokens,
            isTrieMatch: isTrieMatch
        )
    }
}

/// Thread-safe bounded LRU cache of compiled `ParakeetBiasingAutomaton`
/// instances keyed by normalized hotwords, biasing automaton config parameters,
/// and tokenizer vocabulary fingerprint.
///
/// Repeated PTT dictations with the same Memory vocabulary skip rebuilding
/// the Aho-Corasick trie and per-state continuation tables on every request.
public final class ParakeetBiasingAutomatonCache: @unchecked Sendable {
    public static let shared = ParakeetBiasingAutomatonCache(maxEntries: 8)

    private struct CacheKey: Hashable {
        let normalizedHotwords: [String]
        let vocabularyFingerprint: Data
        let maxHotwords: Int
        let includeNaturalCaseVariants: Bool
        let minHotwordChars: Int
        let completionLambdaBits: UInt32
        let potentialBetaBits: UInt32
        let maxPotentialDepth: Int
    }

    private let maxEntries: Int
    private let lock = NSLock()
    private var entries: [CacheKey: ParakeetBiasingAutomaton] = [:]
    private var lruOrder: [CacheKey] = []
    private var _hitCount: Int = 0
    private var _missCount: Int = 0

    public init(maxEntries: Int = 8) {
        self.maxEntries = max(1, maxEntries)
    }

    public var hitCount: Int {
        lock.withLock { _hitCount }
    }

    public var missCount: Int {
        lock.withLock { _missCount }
    }

    public var count: Int {
        lock.withLock { entries.count }
    }

    public func clear() {
        lock.withLock {
            entries.removeAll(keepingCapacity: false)
            lruOrder.removeAll(keepingCapacity: false)
            _hitCount = 0
            _missCount = 0
        }
    }

    public func automaton(
        hotwords: [String],
        tokenizer: Tokenizer,
        config: ParakeetBiasingConfig
    ) -> ParakeetBiasingAutomaton {
        let normalizedHotwords = hotwords.compactMap { raw -> String? in
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.count >= config.minHotwordChars ? trimmed : nil
        }
        let key = CacheKey(
            normalizedHotwords: normalizedHotwords,
            vocabularyFingerprint: tokenizer.vocabularyFingerprint,
            maxHotwords: config.maxHotwords,
            includeNaturalCaseVariants: config.includeNaturalCaseVariants,
            minHotwordChars: config.minHotwordChars,
            completionLambdaBits: config.completionLambda.bitPattern,
            potentialBetaBits: config.potentialBeta.bitPattern,
            maxPotentialDepth: config.maxPotentialDepth
        )

        lock.lock()
        if let cached = entries[key] {
            if let idx = lruOrder.firstIndex(of: key) {
                lruOrder.remove(at: idx)
            }
            lruOrder.append(key)
            _hitCount += 1
            lock.unlock()
            return cached
        }
        lock.unlock()

        let built = ParakeetBiasingAutomaton(
            hotwords: normalizedHotwords,
            tokenizer: tokenizer,
            config: config
        )

        lock.lock()
        defer { lock.unlock() }
        if let existing = entries[key] {
            if let idx = lruOrder.firstIndex(of: key) {
                lruOrder.remove(at: idx)
            }
            lruOrder.append(key)
            _hitCount += 1
            return existing
        }
        _missCount += 1
        entries[key] = built
        lruOrder.append(key)
        while lruOrder.count > maxEntries {
            let evicted = lruOrder.removeFirst()
            entries.removeValue(forKey: evicted)
        }
        return built
    }
}
