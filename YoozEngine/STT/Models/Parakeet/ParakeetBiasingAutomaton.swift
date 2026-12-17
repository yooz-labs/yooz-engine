// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Aho-Corasick prefix-trie biasing automaton over Parakeet SentencePiece token IDs.
///
/// Implements potential-based shaping with completion reward and exact EOS refund:
/// - Root state `0` has `Φ(0) = 0`.
/// - Partial state `s` at depth `d` has bounded shaping potential
///   `Φ(s) = β * min(d, maxPotentialDepth)`.
/// - Transition `(s, t) -> s'` yields:
///   `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)`
///   where `R_complete(s, t) > 0` iff emitting token `t` completes a hotword phrase.
/// - At end-of-utterance, every hypothesis in state `s_T` receives EOS refund `-Φ(s_T)`.
///
/// Telescoping invariants (verified by unit tests):
/// - Any incomplete/abandoned partial match yields exact net reward `0.0`.
/// - Any completed phrase of length `L` yields exact net reward `+λ * min(L, maxPotentialDepth)`.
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
        /// (prevents double-counting when one hotword is a strict prefix of another).
        public var awardedPrefixReward: Float
    }

    public struct Transition: Sendable, Equatable {
        public let nextState: Int
        /// Net biasing delta `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)`.
        public let delta: Float
        /// Unweighted `R_complete(s, t)` triggered on this transition (`0` if not a completion).
        public let completionReward: Float
        /// Number of biased tokens credited upon completion (`0` if not a completion).
        public let completedTokens: Int
        /// True if this transition advanced along a hotword edge (depth increased or completed).
        public let isTrieMatch: Bool
    }

    public let nodes: [Node]
    public let completionLambda: Float
    public let potentialBeta: Float
    public let maxPotentialDepth: Int
    public let phraseCount: Int
    /// Fast-lookup set of all token IDs that can start a hotword from root state `0`.
    public let rootTokenIDs: Set<Int>

    public var isEmpty: Bool {
        phraseCount == 0
    }

    /// Build an Aho-Corasick biasing automaton from already-encoded token ID sequences.
    public init(
        encodedPhrases: [[Int]],
        completionLambda: Float = 1.2,
        potentialBeta: Float = 0.6,
        maxPotentialDepth: Int = 8
    ) {
        self.completionLambda = completionLambda
        self.potentialBeta = min(max(0, potentialBeta), max(0, completionLambda))
        self.maxPotentialDepth = max(1, maxPotentialDepth)

        var builtNodes: [Node] = [
            Node(
                depth: 0,
                children: [:],
                failure: 0,
                terminalReward: 0,
                terminalLength: 0,
                potential: 0,
                awardedPrefixReward: 0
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
                            awardedPrefixReward: 0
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
        //    so nested hotwords (e.g. "Yooz" prefix of "Yooz Whisper Dev") never double-count.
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

            let parentAwarded = max(
                builtNodes[current].awardedPrefixReward,
                builtNodes[current].terminalReward
            )

            for (tokenID, child) in builtNodes[current].children {
                builtNodes[child].awardedPrefixReward = parentAwarded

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

        // Leaf terminals immediately return to root upon completion (so their potential is 0).
        for idx in 1..<builtNodes.count {
            if builtNodes[idx].terminalReward > 0 && builtNodes[idx].children.isEmpty {
                builtNodes[idx].potential = 0
            }
        }

        self.nodes = builtNodes
        self.rootTokenIDs = Set(builtNodes[0].children.keys)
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

        self.init(
            encodedPhrases: encoded,
            completionLambda: config.completionLambda,
            potentialBeta: config.potentialBeta,
            maxPotentialDepth: config.maxPotentialDepth
        )
    }

    /// Potential `Φ(s)` of automaton state `s`.
    @inline(__always)
    public func potential(of state: Int) -> Float {
        guard state >= 0, state < nodes.count else { return 0 }
        return nodes[state].potential
    }

    /// Exact EOS refund `-Φ(s_T)` applied to a hypothesis terminating in state `s_T`.
    @inline(__always)
    public func eosRefund(for state: Int) -> Float {
        -potential(of: state)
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
    /// next state and exact shaping + completion reward delta:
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

        let phiBefore = nodes[state].potential

        // Walk failure links until a child edge for `tokenID` is found or root is reached.
        var cursor = state
        while cursor != 0 && nodes[cursor].children[tokenID] == nil {
            cursor = nodes[cursor].failure
        }

        guard let matched = nodes[cursor].children[tokenID] else {
            // No continuation matches: return to root `0` (`Φ(0) = 0`), refunding `-Φ(state)`.
            return Transition(
                nextState: 0,
                delta: -phiBefore,
                completionReward: 0,
                completedTokens: 0,
                isTrieMatch: false
            )
        }

        let matchedNode = nodes[matched]
        var rComplete: Float = 0
        var completedTokens = 0

        if matchedNode.terminalReward > 0 {
            // Only award incremental reward beyond any already-awarded strict prefix.
            let incremental = max(0, matchedNode.terminalReward - matchedNode.awardedPrefixReward)
            rComplete = incremental
            completedTokens = matchedNode.terminalLength
        }

        // Leaf terminals transition cleanly back to root `0` (with `Φ(0) = 0`)
        // so subsequent words can immediately match new hotwords from root.
        let nextState: Int = (matchedNode.terminalReward > 0 && matchedNode.children.isEmpty)
            ? 0
            : matched
        let phiAfter = nodes[nextState].potential

        let delta = completionLambda * rComplete + (phiAfter - phiBefore)

        return Transition(
            nextState: nextState,
            delta: delta,
            completionReward: rComplete,
            completedTokens: completedTokens,
            isTrieMatch: true
        )
    }
}
