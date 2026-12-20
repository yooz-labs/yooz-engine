// ParakeetTDTBiasingTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Darwin
import EngineCore
import Foundation
import MLX
import MLXNN
#if canImport(Qwen3ASR)
@testable import Qwen3ASR
#endif
@testable import STTModule
import XCTest
import YoozEngineClient
@testable import YoozEngineInProcess

final class ParakeetTDTBiasingTests: XCTestCase {

    // MARK: - Deterministic Synthetic TDT Step Evaluator

    private struct SyntheticTDTStepEvaluator: TDTStepEvaluator {
        typealias PredictorState = [Int]

        let maxLength: Int
        let blankToken: Int
        let durations: [Int]
        let maxSymbols: Int
        let timeToSeconds: Float
        let provider: (_ frame: Int, _ prefix: [Int]) -> (tokenLogits: [Float], durationLogits: [Float])

        func initialPredictorState() -> [Int] { [] }

        func advancePredictor(from state: [Int], emittedToken: Int) -> [Int] {
            state + [emittedToken]
        }

        func evaluateJoint(
            frame: Int,
            states: [[Int]]
        ) -> [(tokenLogits: [Float], durationLogits: [Float])] {
            states.map { provider(frame, $0) }
        }
    }

    private static let miniVocab: [String] = [
        "<unk>",        // 0
        "<|nospeech|>", // 1
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", // 2..11 (split_digits)
        "en",           // 12 (highest BPE merge priority)
        "▁N",           // 13
        "EM",           // 14
        "AR",           // 15
        "▁Nem",         // 16
        "ar",           // 17
        "▁Ney",         // 18
        "mar",          // 19
        "▁to",          // 20
        "▁Y",           // 21
        "oo",           // 22
        "z",            // 23
        "▁Yooz",        // 24
        "▁Dev",         // 25
        "▁",            // 26
        "▁t",           // 27 (intermediate BPE merge enabling ▁t + o -> ▁to)
        "▁Yoo",         // 28
        "▁De",          // 29
        "▁Ne",          // 30
        "ma",           // 31
        "N", "E", "M", "A", "R", "e", "m", "a", "r", "y", "t", "o", "Y", "D", "v", "n", "Q", "w"
    ]

    // MARK: - 1. Canonical SentencePiece BPE Encoder & Round-Trip

    func testSentencePieceBPEEncodingAndRoundTrip() throws {
        let tokenizer = Tokenizer(vocabulary: Self.miniVocab)

        // Exact BPE merge priority: "NEMAR" -> ["▁N", "EM", "AR"]
        let nemarPieces = tokenizer.encodePieces("NEMAR")
        XCTAssertEqual(nemarPieces, ["▁N", "EM", "AR"])
        let nemarIDs = try XCTUnwrap(tokenizer.encodeStrict("NEMAR"))
        XCTAssertEqual(nemarIDs, [13, 14, 15])
        XCTAssertEqual(tokenizer.decodeNormalized(tokens: nemarIDs), "NEMAR")
        XCTAssertTrue(tokenizer.verifyRoundTrip("NEMAR"))
        XCTAssertTrue(tokenizer.isWordStart(token: nemarIDs[0]))
        XCTAssertFalse(tokenizer.isWordStart(token: nemarIDs[1]))

        // Multi-word phrase with word boundaries
        XCTAssertTrue(tokenizer.verifyRoundTrip("to NEMAR"))
        let phraseIDs = try XCTUnwrap(tokenizer.encodeStrict("to NEMAR"))
        XCTAssertEqual(phraseIDs, [20, 13, 14, 15])

        // Split-digits (non-mergeable USER_DEFINED digits)
        let digitIDs = try XCTUnwrap(tokenizer.encodeStrict("48"))
        XCTAssertEqual(digitIDs, [26, 6, 10]) // "▁", "4", "8"
        XCTAssertEqual(tokenizer.decodeNormalized(tokens: digitIDs), "48")
        XCTAssertTrue(tokenizer.verifyRoundTrip("48"))

        // Special/control token rejection
        XCTAssertTrue(tokenizer.isSpecial(token: 0))
        XCTAssertTrue(tokenizer.isSpecial(token: 1))
        XCTAssertNil(tokenizer.encodeStrict("<|nospeech|>"))
        XCTAssertNil(tokenizer.encodeStrict("hello <|nospeech|>"))

        // OOV characters rejected by encodeStrict, mapped to <unk> (0) by encode
        XCTAssertNil(tokenizer.encodeStrict("نيمار"))
        XCTAssertTrue(tokenizer.encode("نيمار").contains(0))

        // If cached Parakeet v3 config.json is present on disk, verify real 8192-vocab BPE parity.
        if let dir = Self.resolveCachedParakeetDir() {
            let cfgURL = URL(fileURLWithPath: dir).appendingPathComponent("config.json")
            let cfg = try NeMoConfigParser.parse(from: cfgURL)
            let realTok = Tokenizer(vocabulary: cfg.joint.vocabulary)
            XCTAssertEqual(realTok.vocabulary.count, 8192)

            XCTAssertEqual(realTok.encodePieces("NEMAR"), ["▁N", "E", "M", "A", "R"])
            XCTAssertEqual(realTok.encodePieces("FastAPI"), ["▁F", "ast", "A", "P", "I"])
            XCTAssertEqual(realTok.encodePieces("Cloudflare"), ["▁C", "lo", "ud", "fl", "are"])
            XCTAssertEqual(realTok.encodePieces("LiteLLM"), ["▁L", "ite", "L", "L", "M"])
            XCTAssertEqual(realTok.encodePieces("Qwen"), ["▁Q", "w", "en"])
            XCTAssertEqual(realTok.encodePieces("48"), ["▁", "4", "8"])

            let entities = [
                "NEMAR", "FastAPI", "Cloudflare", "LiteLLM", "Qwen",
                "Yooz Whisper Dev", "Supabase", "Remi", "OSPO",
                "UC Santa Barbara", "ClickHouse", "DuckDB", "Polars",
                "Pydantic", "LangGraph", "SvelteKit", "Anthropic",
                "BIDS", "OpenNeuro", "PyTorch", "CoreML", "Maine",
                "Krakow", "Tbilisi", "Oaxaca", "Nuremberg", "Uppsala",
                "Raycast", "Datadog", "Figma", "kubectl", "PostgreSQL",
            ]
            for entity in entities {
                XCTAssertTrue(
                    realTok.verifyRoundTrip(entity),
                    "Round-trip failed for Parakeet entity: \(entity)"
                )
                let ids = try XCTUnwrap(realTok.encodeStrict(entity))
                XCTAssertTrue(
                    realTok.isWordStart(token: ids[0]),
                    "First subword of '\(entity)' should begin with ▁, got \(realTok.vocabulary[ids[0]])"
                )
            }
            // Non-Latin Arabic must fail strict encoding cleanly (no silent <unk> in trie)
            XCTAssertNil(realTok.encodeStrict("نيمار"))
        }
    }

    // MARK: - 2. Runtime Flag Default OFF & Privacy Redaction

    func testRuntimeFlagDefaultsToOffAndRedactsLogs() {
        let defaultCfg = ParakeetBiasingConfig()
        XCTAssertEqual(defaultCfg.mode, .off)
        XCTAssertFalse(defaultCfg.isEnabled)
        XCTAssertEqual(ParakeetBiasingConfig.fromEnvironment([:]).mode, .off)
        XCTAssertEqual(
            ParakeetBiasingConfig.fromEnvironment(["YOOZ_PARAKEET_BIASING_MODE": "c2_1"]).mode,
            .blankGuardedGreedy
        )
        XCTAssertEqual(
            ParakeetBiasingConfig.fromEnvironment(["YOOZ_PARAKEET_BIASING_MODE": "c2_2"]).mode,
            .completionRewardBeam
        )

        let secretHotword = "SuperSecretPatientNameXYZ"
        let ctx = ParakeetBiasingContext(hotwords: [secretHotword], audioRMS: 0.05)
        XCTAssertFalse(ctx.description.contains(secretHotword))
        XCTAssertTrue(ctx.description.contains("hotwordCount=1"))

        let draft = "PrivateDraftXYZ"
        let result = ParakeetResult(text: "\(secretHotword) \(draft)", finalized: secretHotword, draft: draft)
        for event in [YoozSTTEngine.TranscriptionLogEvent.batchComplete(.normal), .streamStopped, .streamUpdate] {
            let log = YoozSTTEngine.transcriptionLog(event, result: result)
            XCTAssertFalse(log.contains(secretHotword))
            XCTAssertFalse(log.contains(draft))
            XCTAssertTrue(log.contains("chars=\(result.text.count)"))
            XCTAssertTrue(log.contains("finalizedChars=\(secretHotword.count)"))
            XCTAssertTrue(log.contains("draftChars=\(draft.count)"))
        }
    }

    // MARK: - 3. Automaton Completion Reward & Exact EOS Refund Math

    func testAutomatonCompletionRewardAndEOSRefundMath() {
        // Phrase A: [13, 14, 15] (length 3, "NEMAR")
        // Phrase B: [24] (length 1, "Yooz")
        // Phrase C: [24, 25] (length 2, "Yooz Dev" — strict extension of Phrase B)
        let lambda: Float = 1.5
        let beta: Float = 0.7
        let automaton = ParakeetBiasingAutomaton(
            encodedPhrases: [[13, 14, 15], [24], [24, 25]],
            completionLambda: lambda,
            potentialBeta: beta,
            maxPotentialDepth: 8
        )

        // 3a. Incomplete partial match [13, 14] + EOS refund == EXACT 0.0
        var state = 0
        var totalDelta: Float = 0
        for tok in [13, 14] {
            let tr = automaton.step(from: state, token: tok)
            totalDelta += tr.delta
            state = tr.nextState
        }
        XCTAssertNotEqual(state, 0)
        XCTAssertGreaterThan(totalDelta, 0)
        let eosRefund = automaton.eosRefund(for: state)
        XCTAssertLessThan(eosRefund, 0)
        XCTAssertEqual(totalDelta + eosRefund, 0.0, accuracy: 1e-5)

        // 3b. Abandoned partial match [13, 14, 20] -> returns to root, cumulative delta == EXACT 0.0
        let abandon = automaton.step(from: state, token: 20)
        XCTAssertEqual(abandon.nextState, 0)
        XCTAssertEqual(totalDelta + abandon.delta, 0.0, accuracy: 1e-5)
        XCTAssertEqual(automaton.eosRefund(for: abandon.nextState), 0.0, accuracy: 1e-5)

        // 3c. Completed phrase [13, 14, 15] defers completion until trailing boundary or EOS.
        state = 0
        totalDelta = 0
        for tok in [13, 14, 15] {
            let tr = automaton.step(from: state, token: tok)
            totalDelta += tr.delta
            state = tr.nextState
        }
        XCTAssertNotEqual(state, 0, "Pending terminal stays active until trailing boundary or EOS")
        let eosComplete = automaton.eosTransition(for: state)
        XCTAssertEqual(eosComplete.nextState, 0)
        XCTAssertEqual(eosComplete.completedTokens, 3)
        XCTAssertEqual(totalDelta + eosComplete.delta, lambda * 3.0, accuracy: 1e-5)

        // Trailing boundary token (20 = "▁to") also confirms [13, 14, 15] cleanly.
        let boundaryComplete = automaton.step(from: state, token: 20)
        XCTAssertEqual(boundaryComplete.nextState, 0)
        XCTAssertEqual(boundaryComplete.completedTokens, 3)
        XCTAssertEqual(totalDelta + boundaryComplete.delta, lambda * 3.0, accuracy: 1e-5)

        // 3d. Nested prefix phrases: [24] alone + EOS == +lambda * 1.0
        let trPrefix = automaton.step(from: 0, token: 24)
        XCTAssertNotEqual(trPrefix.nextState, 0, "Prefix with children remains active")
        let eosPrefix = automaton.eosTransition(for: trPrefix.nextState)
        XCTAssertEqual(eosPrefix.completedTokens, 1)
        XCTAssertEqual(
            trPrefix.delta + eosPrefix.delta,
            lambda * 1.0,
            accuracy: 1e-5
        )
        // Extending [24] -> [24, 25] confirms [24] on boundary token 25 ("▁Dev"), then EOS confirms
        // incremental [24, 25] -> total == +lambda * 2.0 (no double count!)
        let trExtend = automaton.step(from: trPrefix.nextState, token: 25)
        XCTAssertEqual(trExtend.completedTokens, 1)
        let eosExtend = automaton.eosTransition(for: trExtend.nextState)
        XCTAssertEqual(eosExtend.completedTokens, 1)
        XCTAssertEqual(
            trPrefix.delta + trExtend.delta + eosExtend.delta,
            lambda * 2.0,
            accuracy: 1e-5
        )
    }

    // MARK: - 4. Blank Non-Boost & Silence Suppression (C2.1 & C2.2)

    func testBlankIsNeverBoostedAndSilenceIsSuppressed() {
        let tokenizer = Tokenizer(vocabulary: Self.miniVocab)
        let blank = Self.miniVocab.count
        let hotwordIDs = tokenizer.encodeStrict("NEMAR")! // [13, 14, 15]

        // Blank-dominated audio (blank logit = +8.0, hotword token logit = +2.0 -> margin = +6.0)
        let blankDominated = SyntheticTDTStepEvaluator(
            maxLength: 5,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { _, _ in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            tok[blank] = 8.0
            tok[hotwordIDs[0]] = 2.0
            let dur: [Float] = [-5.0, 5.0, -5.0, -5.0, -5.0]
            return (tok, dur)
        }

        let c21Cfg = ParakeetBiasingConfig(
            mode: .blankGuardedGreedy,
            greedyBoost: 10.0, // Huge boost must STILL be blocked by blank margin guard!
            greedyMaxBlankMargin: 2.0,
            greedyMaxTopTokenMargin: 4.0
        )
        let c22Cfg = ParakeetBiasingConfig(
            mode: .completionRewardBeam,
            beamWidth: 4,
            topKNonBlank: 8,
            completionLambda: 5.0,
            potentialBeta: 2.5,
            beamMaxBlankMargin: 2.0
        )
        let automaton = ParakeetBiasingAutomaton(
            hotwords: ["NEMAR"],
            tokenizer: tokenizer,
            config: c22Cfg
        )

        let resC21 = ParakeetTDTBiasingAlgorithms.decodeBlankGuardedGreedy(
            evaluator: blankDominated,
            tokenizer: tokenizer,
            automaton: automaton,
            config: c21Cfg,
            audioRMS: 0.05
        )
        XCTAssertTrue(resC21.tokens.isEmpty, "C2.1 must never force tokens on blank-dominated frames")
        XCTAssertEqual(resC21.boostedStepCount, 0)

        let resC22 = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: blankDominated,
            tokenizer: tokenizer,
            automaton: automaton,
            config: c22Cfg,
            audioRMS: 0.05
        )
        XCTAssertTrue(resC22.tokens.isEmpty, "C2.2 must never force tokens on blank-dominated frames")

        // Digital silence suppression: even if logits favored hotword, RMS < threshold suppresses biasing.
        let lowMargin = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            tok[blank] = 1.0
            tok[hotwordIDs[min(frame, hotwordIDs.count - 1)]] = 0.8
            return (tok, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }

        let silentC21 = ParakeetTDTBiasingAlgorithms.decodeBlankGuardedGreedy(
            evaluator: lowMargin,
            tokenizer: tokenizer,
            automaton: automaton,
            config: c21Cfg,
            audioRMS: 0.0
        )
        XCTAssertTrue(silentC21.suppressedForSilence)
        XCTAssertTrue(silentC21.tokens.isEmpty)

        let silentC22 = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: lowMargin,
            tokenizer: tokenizer,
            automaton: automaton,
            config: c22Cfg,
            audioRMS: 0.0
        )
        XCTAssertTrue(silentC22.suppressedForSilence)
        XCTAssertTrue(silentC22.tokens.isEmpty)
    }

    // MARK: - 5. C2.1 Blank-Guarded Greedy Eligibility Bounds

    func testC21BlankGuardedGreedyRescuesPlausibleAndBlocksImplausible() {
        let tokenizer = Tokenizer(vocabulary: Self.miniVocab)
        let blank = Self.miniVocab.count
        // Unbiased emits "▁Ney", "mar" ([18, 19]); hotword "NEMAR" is [13, 14, 15].
        let plausibleEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            tok[blank] = 0.0
            switch frame {
            case 0:
                tok[18] = 5.0 // ▁Ney
                tok[13] = 4.0 // ▁N (margin 1.0 <= 3.0)
            case 1:
                tok[19] = 5.0 // mar
                tok[14] = 4.0 // EM (margin 1.0 <= 3.0)
            default:
                tok[blank] = 4.5
                tok[15] = 4.2 // AR (blank margin 0.3 <= 2.0)
            }
            return (tok, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }

        let cfg = ParakeetBiasingConfig(
            mode: .blankGuardedGreedy,
            greedyBoost: 1.8,
            greedyMaxBlankMargin: 2.0,
            greedyMaxTopTokenMargin: 3.0,
            greedyMaxCandidateRank: 8
        )
        let automaton = ParakeetBiasingAutomaton(hotwords: ["NEMAR"], tokenizer: tokenizer, config: cfg)
        let res = ParakeetTDTBiasingAlgorithms.decodeBlankGuardedGreedy(
            evaluator: plausibleEval,
            tokenizer: tokenizer,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tokenizer.decodeNormalized(tokens: res.tokens.map(\.id)), "NEMAR")
        XCTAssertGreaterThan(res.boostedStepCount, 0)

        // Implausible distractor (margin 8.0 > greedyMaxTopTokenMargin 3.0) MUST NOT be boosted.
        let distractorEval = SyntheticTDTStepEvaluator(
            maxLength: 2,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            tok[blank] = 0.0
            if frame == 0 {
                tok[18] = 8.0
                tok[13] = 0.0 // margin 8.0 > 3.0
            } else {
                tok[19] = 8.0
                tok[14] = 0.0
            }
            return (tok, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let resDist = ParakeetTDTBiasingAlgorithms.decodeBlankGuardedGreedy(
            evaluator: distractorEval,
            tokenizer: tokenizer,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tokenizer.decodeNormalized(tokens: resDist.tokens.map(\.id)), "Neymar")
        XCTAssertEqual(resDist.boostedStepCount, 0)
    }

    // MARK: - 6. C2.2 Beam: EOS Refund vs Completion Reward

    func testC22BeamEOSRefundPreventsIncompletePartialWinAndRewardsCompletion() {
        let tokenizer = Tokenizer(vocabulary: Self.miniVocab)
        let blank = Self.miniVocab.count
        let cfg = ParakeetBiasingConfig(
            mode: .completionRewardBeam,
            beamWidth: 4,
            topKNonBlank: 8,
            completionLambda: 1.5,
            potentialBeta: 0.75,
            beamMaxBlankMargin: 3.0,
            beamMaxTokenMargin: 4.0,
            maxAcousticDropPerBiasedToken: 2.0
        )
        let automaton = ParakeetBiasingAutomaton(hotwords: ["NEMAR"], tokenizer: tokenizer, config: cfg)

        // 6a. Truncated at 2 frames -> partial match [13, 14] is INCOMPLETE at EOS.
        //     During frame 0..1, shaping (+0.75 per token) beats acoustic loss (-0.4 per token),
        //     but EOS refund (-1.50) wipes out shaping -> retained unbiased "Neymar" MUST win!
        let incompleteEval = SyntheticTDTStepEvaluator(
            maxLength: 2,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            tok[blank] = -2.0
            if frame == 0 {
                tok[18] = 5.0 // ▁Ney (unbiased winner)
                tok[13] = 4.6 // ▁N (acoustic -0.4, shaping +0.75 -> ahead mid-utterance)
            } else {
                tok[19] = 5.0 // mar
                tok[14] = 4.6 // EM (acoustic -0.4, shaping +0.75 -> ahead mid-utterance)
            }
            return (tok, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }

        let resIncomplete = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: incompleteEval,
            tokenizer: tokenizer,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertTrue(resIncomplete.usedUnbiasedFallback, "EOS refund must restore retained unbiased hypothesis")
        XCTAssertEqual(tokenizer.decodeNormalized(tokens: resIncomplete.tokens.map(\.id)), "Neymar")
        XCTAssertEqual(resIncomplete.winningBiasingScore, 0.0, accuracy: 1e-5)

        // 6b. Full 3 frames -> phrase [13, 14, 15] COMPLETES at frame 2.
        //     Total acoustic diff ~ -1.2, completion reward = +1.5 * 3 = +4.5 -> "NEMAR" wins!
        let completeEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            tok[blank] = -2.0
            switch frame {
            case 0:
                tok[18] = 5.0
                tok[13] = 4.6
            case 1:
                tok[19] = 5.0
                tok[14] = 4.6
            default:
                tok[blank] = 4.8
                tok[15] = 4.4
            }
            return (tok, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }

        let resComplete = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: completeEval,
            tokenizer: tokenizer,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertFalse(resComplete.usedUnbiasedFallback)
        XCTAssertEqual(tokenizer.decodeNormalized(tokens: resComplete.tokens.map(\.id)), "NEMAR")
        XCTAssertEqual(resComplete.winningBiasingScore, 1.5 * 3.0, accuracy: 1e-4)
        XCTAssertEqual(resComplete.completedBiasedTokens, 3)
    }

    // MARK: - 7. C2.2 Variable Duration Jumps & Zero-Duration Cap

    func testC22HandlesVariableDurationsAndZeroDurationMaxSymbolsCap() {
        let tokenizer = Tokenizer(vocabulary: Self.miniVocab)
        let blank = Self.miniVocab.count

        // Frame 0 emits d=0 repeatedly until maxSymbols=3 forces frame -> 1;
        // Frame 1 emits token 20 with d=3 -> jumps straight to frame 4;
        // Frame 4 emits blank with d=2 -> finishes (maxLength=6).
        let evaluator = SyntheticTDTStepEvaluator(
            maxLength: 6,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 3,
            timeToSeconds: 0.08
        ) { frame, prefix in
            var tok = [Float](repeating: -10.0, count: blank + 1)
            var dur: [Float] = [-5.0, -5.0, -5.0, -5.0, -5.0]
            switch frame {
            case 0:
                tok[20] = 6.0
                dur[0] = 6.0 // d=0 burst
            case 1:
                tok[18] = 6.0
                dur[3] = 6.0 // jump +3 -> frame 4
            default:
                tok[blank] = 6.0
                dur[2] = 6.0 // jump +2 -> done
            }
            _ = prefix
            return (tok, dur)
        }

        let emptyAutomaton = ParakeetBiasingAutomaton(encodedPhrases: [])
        let c22Cfg = ParakeetBiasingConfig(mode: .completionRewardBeam)

        let inst = ParakeetTDTBiasingAlgorithms.decodeWithInstrumentation(
            evaluator: evaluator,
            tokenizer: tokenizer,
            queriedTokens: [20, 18],
            topK: 4
        )
        let beam = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: evaluator,
            tokenizer: tokenizer,
            automaton: emptyAutomaton,
            config: c22Cfg
        )

        // Exact token-for-token equivalence with unbiased greedy and bounded zero-dur termination
        XCTAssertEqual(inst.tokens.map(\.id), [20, 20, 20, 18])
        XCTAssertEqual(beam.tokens.map(\.id), inst.tokens.map(\.id))
        XCTAssertEqual(inst.steps[0].queriedTokenRanks[20]?.rankAmongNonBlank, 1)
        XCTAssertEqual(inst.steps[0].durationFrames, 0)
        XCTAssertEqual(inst.steps[3].durationFrames, 3)
    }

    // MARK: - 8. Streaming Committed-Prefix Stability & Zero Duplicate Pastes

    private struct StreamingStabilitySummary {
        let chunks: Int
        let prefixStable: Bool
        let duplicatePastes: Int
        let committedPrefixBreaks: Int
        let finalText: String
    }

    /// Replicates `StreamingTranscriber`'s finalized/draft split (lines 183-197) and
    /// verifies monotonic committed-prefix stability and 0 duplicate pastes across chunks.
    private static func evaluateStreamingPrefixStability(
        chunkTokenOutputs: [(encoderLength: Int, tokens: [STTModule.AlignedToken])],
        finalTokens: [STTModule.AlignedToken],
        dropSize: Int = 24,
        timeToSeconds: Float = 0.08
    ) -> StreamingStabilitySummary {
        var committed = ""
        var pastedSegments: [String] = []
        var prefixBreaks = 0
        var duplicatePastes = 0

        for chunk in chunkTokenOutputs {
            let finalizedLen = max(0, chunk.encoderLength - dropSize)
            let finalizedDuration = Float(finalizedLen) * timeToSeconds
            let finalizedText = chunk.tokens
                .filter { $0.start + $0.duration <= finalizedDuration }
                .map(\.text)
                .joined()
                .trimmingCharacters(in: .whitespaces)

            if !committed.isEmpty && !finalizedText.hasPrefix(committed) {
                prefixBreaks += 1
            }

            if finalizedText.count > committed.count && finalizedText.hasPrefix(committed) {
                let delta = String(finalizedText.dropFirst(committed.count))
                if !delta.trimmingCharacters(in: .whitespaces).isEmpty {
                    pastedSegments.append(delta)
                }
                committed = finalizedText
            } else if !finalizedText.hasPrefix(committed) {
                // Non-monotonic rewrite would trigger duplicate paste if consumer falls back
                duplicatePastes += 1
            }
        }

        let finalText = finalTokens.map(\.text).joined().trimmingCharacters(in: .whitespaces)
        if !committed.isEmpty && !finalText.hasPrefix(committed) {
            prefixBreaks += 1
            duplicatePastes += 1
        } else if finalText.count > committed.count {
            let tail = String(finalText.dropFirst(committed.count))
            if !tail.trimmingCharacters(in: .whitespaces).isEmpty {
                pastedSegments.append(tail)
            }
        }

        let reconstructed = pastedSegments.joined().trimmingCharacters(in: .whitespaces)
        if reconstructed != finalText && duplicatePastes == 0 && prefixBreaks > 0 {
            duplicatePastes += 1
        }

        return StreamingStabilitySummary(
            chunks: chunkTokenOutputs.count,
            prefixStable: prefixBreaks == 0,
            duplicatePastes: duplicatePastes,
            committedPrefixBreaks: prefixBreaks,
            finalText: finalText
        )
    }

    func testStreamingCommittedPrefixStabilityWithDraftEOSRefundAndCompletion() {
        let tokenizer = Tokenizer(vocabulary: Self.miniVocab)
        let blank = Self.miniVocab.count
        let cfg = ParakeetBiasingConfig(
            mode: .completionRewardBeam,
            beamWidth: 4,
            topKNonBlank: 8,
            completionLambda: 1.5,
            potentialBeta: 0.75,
            beamMaxBlankMargin: 3.0,
            beamMaxTokenMargin: 4.0
        )
        let automaton = ParakeetBiasingAutomaton(hotwords: ["NEMAR"], tokenizer: tokenizer, config: cfg)

        // 40-frame utterance (~3.2s at 80ms/frame), dropSize=8 (~0.64s draft window):
        // - Frames 0..3 emit "to" ([20]) cleanly inside early finalized region.
        // - Frames 26..28 emit "NEMAR" ([13, 14, 15]) vs unbiased "Neymar" ([18, 19]).
        // Simulate 3 incremental chunks:
        // - Chunk 1 (20 frames): finalized covers frames 0..12 -> "to"
        // - Chunk 2 (28 frames): "NEMAR" is partially in draft window [20..28] -> EOS refunds partial;
        //   finalized [0..20] STILL starts with "to"!
        // - Chunk 3 (40 frames) + finalize: "NEMAR" completes -> finalized covers [0..32] -> "to NEMAR"!
        func decodeChunk(length: Int) -> [STTModule.AlignedToken] {
            let eval = SyntheticTDTStepEvaluator(
                maxLength: length,
                blankToken: blank,
                durations: [0, 1, 2, 3, 4],
                maxSymbols: 10,
                timeToSeconds: 0.08
            ) { frame, _ in
                var tok = [Float](repeating: -10.0, count: blank + 1)
                tok[blank] = 4.0
                switch frame {
                case 2:
                    tok[20] = 8.0 // "▁to"
                case 26:
                    tok[18] = 6.0
                    tok[13] = 5.6
                case 27:
                    tok[19] = 6.0
                    tok[14] = 5.6
                case 28:
                    tok[blank] = 5.5
                    tok[15] = 5.2
                default:
                    break
                }
                return (tok, [-5.0, 5.0, -5.0, -5.0, -5.0])
            }
            return ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
                evaluator: eval,
                tokenizer: tokenizer,
                automaton: automaton,
                config: cfg,
                audioRMS: 0.05
            ).tokens
        }

        let chunk1 = decodeChunk(length: 20)
        let chunk2 = decodeChunk(length: 28) // Ends right before frame 28 (partial in draft!)
        let chunk3 = decodeChunk(length: 40)

        let summary = Self.evaluateStreamingPrefixStability(
            chunkTokenOutputs: [
                (encoderLength: 20, tokens: chunk1),
                (encoderLength: 28, tokens: chunk2),
                (encoderLength: 40, tokens: chunk3),
            ],
            finalTokens: chunk3,
            dropSize: 8,
            timeToSeconds: 0.08
        )

        XCTAssertTrue(summary.prefixStable, "Committed prefix must stay 100% stable across chunks")
        XCTAssertEqual(summary.duplicatePastes, 0, "Streaming must produce 0 duplicate pastes")
        XCTAssertEqual(summary.committedPrefixBreaks, 0)
        XCTAssertEqual(summary.finalText, "to NEMAR")
    }

    // MARK: - 9. Real MLXTDTStepEvaluator Batched Joint & Multi-Child Predictor Smoke Test

    func testMLXTDTStepEvaluatorBatchedJointAndMultiChildPredictorOnCPU() {
        Device.withDefaultDevice(.cpu) {
            let vocab = Self.miniVocab
            let predCfg = PredictConfig(
                vocabSize: vocab.count,
                predHidden: 16,
                rnnHiddenSize: 16,
                predRnnLayers: 2,
                blankAsLastToken: true
            )
            let jointCfg = JointConfig(
                encoderHidden: 16,
                predHidden: 16,
                jointHidden: 16,
                numClasses: vocab.count,
                numExtraOutputs: 5,
                activation: "relu",
                vocabulary: vocab
            )
            let predictNet = PredictNetwork(config: predCfg, blankAsPad: true)
            let jointNet = JointNetwork(config: jointCfg)
            let features = MLXArray.zeros([1, 4, 16], dtype: .float32)
            let lengths = MLXArray([Int32(4)])
            eval(predictNet, jointNet, features, lengths)

            let tdt = TDTDecoder(
                vocabulary: vocab,
                durations: [0, 1, 2, 3, 4],
                subsamplingFactor: 8,
                sampleRate: 16_000,
                hopLength: 160,
                maxSymbols: 5
            )
            let ctx = ParakeetBiasingContext(hotwords: ["NEMAR", "Yooz"], audioRMS: 0.05)

            // Off mode == unbiased
            let offTokens = tdt.decode(features: features, lengths: lengths, decoder: predictNet, joint: jointNet)
            let c22Off = tdt.decodeBiased(
                features: features,
                lengths: lengths,
                decoder: predictNet,
                joint: jointNet,
                context: ctx,
                config: ParakeetBiasingConfig(mode: .off)
            )
            XCTAssertEqual(c22Off.tokens.map(\.id), offTokens.map(\.id))

            // C2.2 active with multi-hypothesis beam (exercises advancePredictors + batched evaluateJoint)
            let c22On = tdt.decodeBiased(
                features: features,
                lengths: lengths,
                decoder: predictNet,
                joint: jointNet,
                context: ctx,
                config: ParakeetBiasingConfig(
                    mode: .completionRewardBeam,
                    beamWidth: 4,
                    topKNonBlank: 4,
                    completionLambda: 2.0,
                    potentialBeta: 1.0,
                    beamMaxBlankMargin: 10.0,
                    beamMaxTokenMargin: 10.0
                )
            )
            XCTAssertEqual(c22On.mode, .completionRewardBeam)
            XCTAssertTrue(c22On.biasingActive)

            // Verify GPU/MLX sparse joint evaluation matches dense evaluateJointLogProbs numerically.
            let evalInstance = MLXTDTStepEvaluator(
                features: features,
                maxLength: 4,
                blankToken: vocab.count,
                durations: [0, 1, 2, 3, 4],
                maxSymbols: 5,
                timeToSeconds: 0.08,
                decoder: predictNet,
                joint: jointNet
            )
            let s0 = evalInstance.initialPredictorState()
            let s1 = evalInstance.advancePredictor(from: s0, emittedToken: 13)
            let queried = [13, 14, 15, 24]
            let dense = evalInstance.evaluateJointLogProbs(frame: 0, states: [s0, s1])
            let sparse = evalInstance.evaluateJointSparse(
                frame: 0,
                states: [s0, s1],
                queriedTokenIDs: queried,
                topK: 4
            )
            XCTAssertEqual(dense.count, sparse.count)
            for idx in 0..<dense.count {
                XCTAssertEqual(sparse[idx].blankLogProb, dense[idx].tokenLogProbs[vocab.count], accuracy: 1e-4)
                let topK = ParakeetTDTBiasingAlgorithms.topKIndices(dense[idx].tokenLogProbs, limit: vocab.count, k: 4)
                XCTAssertEqual(sparse[idx].topNonBlankToken, topK[0].index)
                XCTAssertEqual(sparse[idx].topNonBlankLogProb, topK[0].value, accuracy: 1e-4)
                XCTAssertEqual(sparse[idx].topKThresholdLogProb, topK[3].value, accuracy: 1e-4)
                for (qIdx, tokID) in queried.enumerated() {
                    XCTAssertEqual(sparse[idx].queriedTokenLogProbs[qIdx], dense[idx].tokenLogProbs[tokID], accuracy: 1e-4)
                }
            }
        }
    }

    // MARK: - 10. Default .off Zero-Overhead Invariant (No Encoder Table Allocation)

    func testDefaultOffPathSkipsEncoderTableInitializationAndMatchesUnbiased() {
        // Pure decode-only Tokenizer usage must never scan the vocabulary or allocate encoding tables.
        let tok = Tokenizer(vocabulary: Self.miniVocab)
        XCTAssertFalse(tok.hasInitializedEncodingTables)
        XCTAssertEqual(tok.decode(token: 13), " N")
        XCTAssertEqual(tok.decode(tokens: [13, 14, 15]), " NEMAR")
        XCTAssertEqual(tok.decodeNormalized(tokens: [13, 14, 15]), "NEMAR")
        XCTAssertTrue(tok.isWordStart(token: 13))
        XCTAssertTrue(tok.isSpecial(token: 0))
        XCTAssertTrue(tok.isSpecial(token: 1))
        XCTAssertFalse(tok.isPunctuation(token: 13))
        XCTAssertTrue(tok.isTrailingWordBoundary(token: 13))
        XCTAssertFalse(
            tok.hasInitializedEncodingTables,
            "Decode-only Tokenizer calls must not initialize encoding tables"
        )

        Device.withDefaultDevice(.cpu) {
            let vocab = Self.miniVocab
            let predCfg = PredictConfig(
                vocabSize: vocab.count,
                predHidden: 16,
                rnnHiddenSize: 16,
                predRnnLayers: 2,
                blankAsLastToken: true
            )
            let jointCfg = JointConfig(
                encoderHidden: 16,
                predHidden: 16,
                jointHidden: 16,
                numClasses: vocab.count,
                numExtraOutputs: 5,
                activation: "relu",
                vocabulary: vocab
            )
            let predictNet = PredictNetwork(config: predCfg, blankAsPad: true)
            let jointNet = JointNetwork(config: jointCfg)
            let features = MLXArray.zeros([1, 4, 16], dtype: .float32)
            let lengths = MLXArray([Int32(4)])
            eval(predictNet, jointNet, features, lengths)

            let tdt = TDTDecoder(
                vocabulary: vocab,
                durations: [0, 1, 2, 3, 4],
                subsamplingFactor: 8,
                sampleRate: 16_000,
                hopLength: 160,
                maxSymbols: 5
            )
            XCTAssertFalse(tdt.tokenizer.hasInitializedEncodingTables)

            let unbiasedTokens = tdt.decode(
                features: features,
                lengths: lengths,
                decoder: predictNet,
                joint: jointNet
            )
            XCTAssertFalse(
                tdt.tokenizer.hasInitializedEncodingTables,
                "Unbiased greedy decode must not initialize encoding tables"
            )

            // Populated hotwords with mode == .off must produce identical output and keep tables nil.
            let populatedCtx = ParakeetBiasingContext(
                hotwords: ["NEMAR", "Yooz", "Yooz Dev", "to NEMAR"],
                audioRMS: 0.05
            )
            let offResult = tdt.decodeBiased(
                features: features,
                lengths: lengths,
                decoder: predictNet,
                joint: jointNet,
                context: populatedCtx,
                config: ParakeetBiasingConfig(mode: .off)
            )
            XCTAssertEqual(offResult.tokens.map(\.id), unbiasedTokens.map(\.id))
            XCTAssertEqual(offResult.tokens.map(\.text), unbiasedTokens.map(\.text))
            XCTAssertFalse(offResult.biasingActive)
            XCTAssertTrue(offResult.usedUnbiasedFallback)
            XCTAssertFalse(
                tdt.tokenizer.hasInitializedEncodingTables,
                "mode == .off with populated hotwords must not initialize encoding tables"
            )

            // Enabling biasing initializes encoding tables lazily on first biased decode.
            _ = tdt.decodeBiased(
                features: features,
                lengths: lengths,
                decoder: predictNet,
                joint: jointNet,
                context: populatedCtx,
                config: ParakeetBiasingConfig(mode: .blankGuardedGreedy)
            )
            XCTAssertTrue(tdt.tokenizer.hasInitializedEncodingTables)
        }
    }

    // MARK: - 11. SentencePiece nmt_nfkc Normalization Parity & Reference Token-ID Fixtures

    func testSentencePieceNmtNFKCNormalizationAndReferenceTokenIDs() throws {
        // Synthetic miniVocab verification of nmt_nfkc control removal & invisible-space mapping.
        let miniTok = Tokenizer(vocabulary: Self.miniVocab)
        XCTAssertEqual(miniTok.encodeStrict("NE\u{0001}MAR"), [13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("NE\u{0008}MAR"), [13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("NE\u{000B}MAR"), [13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("NE\u{001F}MAR"), [13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("NE\u{007F}MAR"), [13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("to\u{200B}NEMAR"), [20, 13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("to\u{200C}NEMAR"), [20, 13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("to\u{FEFF}NEMAR"), [20, 13, 14, 15])
        XCTAssertEqual(miniTok.encodeStrict("to\u{00A0}NEMAR"), [20, 13, 14, 15])
        // U+0085 (NEL) is NOT mapped to space in nmt_nfkc -> OOV in encodeStrict, <unk> in encode.
        XCTAssertNil(miniTok.encodeStrict("NE\u{0085}MAR"))
        XCTAssertTrue(miniTok.encode("NE\u{0085}MAR").contains(0))
        // Control-only string encodes to empty under trimWhitespace: true, and "▁" under trimWhitespace: false.
        XCTAssertNil(miniTok.encodeStrict("\u{0001}\u{001F}"))
        XCTAssertEqual(miniTok.encode("\u{0001}", addDummyPrefix: true, trimWhitespace: false), [26])
        XCTAssertEqual(
            Tokenizer.normalizeForSentencePiece("to  NEMAR", addDummyPrefix: true, trimWhitespace: false),
            "▁to▁▁NEMAR"
        )
        // Fullwidth tilde U+FF5E is preserved verbatim by nmt_nfkc (not mapped to ASCII '~').
        XCTAssertEqual(
            Tokenizer.normalizeForSentencePiece("a\u{FF5E}b", addDummyPrefix: true, trimWhitespace: true),
            "▁a\u{FF5E}b"
        )

        // Exact reference token-ID fixtures verified directly against the shipped Parakeet
        // `tokenizer.model` via SentencePieceProcessor (C++ sentencepiece).
        guard let dir = Self.resolveCachedParakeetDir() else {
            return
        }
        let cfgURL = URL(fileURLWithPath: dir).appendingPathComponent("config.json")
        let cfg = try NeMoConfigParser.parse(from: cfgURL)
        let realTok = Tokenizer(vocabulary: cfg.joint.vocabulary)

        let referenceStrictFixtures: [(String, [Int])] = [
            ("NEMAR", [382, 7936, 7937, 7924, 7991]),
            ("FastAPI", [515, 534, 7924, 7946, 7945]),
            ("Cloudflare", [417, 630, 376, 6276, 490]),
            ("Cloud\u{0001}flare", [417, 630, 376, 6276, 490]),
            ("Cloud\u{001F}flare", [417, 630, 376, 6276, 490]),
            ("Cloud\u{007F}flare", [417, 630, 376, 6276, 490]),
            ("Cloud\u{000B}flare", [417, 630, 376, 6276, 490]),
            ("Cloud\u{200B}flare", [417, 630, 376, 1592, 490]),
            ("Cloud\u{200C}flare", [417, 630, 376, 1592, 490]),
            ("Cloud\u{FEFF}flare", [417, 630, 376, 1592, 490]),
            ("LiteLLM", [439, 582, 7968, 7968, 7937]),
            ("Qwen", [1182, 7898, 274]),
            ("48", [7863, 238, 242]),
            ("Yooz Whisper Dev", [990, 7869, 1822, 6572, 290, 847, 838, 7879]),
            ("UC Santa Barbara", [517, 7960, 343, 4913, 426, 2528, 885]),
            ("café", [298, 1389, 7906]),
            ("cafe\u{0301}", [298, 1389, 7906]),
            ("ﬁle", [309, 787]),
            ("A\u{00A0}B", [346, 426]),
            ("cat", [6911]),
            ("catalog", [6911, 295, 396]),
            ("CoreML", [417, 916, 7937, 7968]),
            ("PostgreSQL", [373, 487, 7881, 306, 7923, 8047, 7968]),
            ("kubectl", [708, 770, 1075, 7872]),
            ("Oaxaca", [452, 7865, 7950, 566, 7865]),
            ("Krakow", [430, 314, 5017]),
            ("Tbilisi", [357, 1526, 1214]),
        ]
        for (input, expectedIDs) in referenceStrictFixtures {
            let actual = realTok.encodeStrict(input)
            XCTAssertEqual(actual, expectedIDs, "Reference token-ID mismatch for \(input.debugDescription)")
        }

        // Exact `NormalizerSpec(remove_extra_whitespaces: false)` parity when trimWhitespace == false.
        let referenceUntrimmedFixtures: [(String, [Int])] = [
            ("Cloud  flare", [417, 630, 376, 7863, 1592, 490]),
            ("Cloud\r\nflare", [417, 630, 376, 7863, 1592, 490]),
            ("  Cloudflare  ", [7863, 7863, 417, 630, 376, 6276, 490, 7863, 7863]),
            ("\u{0001}", [7863]),
            ("Cloud\u{0085}flare", [417, 630, 376, 0, 6276, 490]),
            ("a\u{FF5E}b", [279, 0, 7886]),
        ]
        for (input, expectedIDs) in referenceUntrimmedFixtures {
            let actual = realTok.encode(input, addDummyPrefix: true, trimWhitespace: false)
            XCTAssertEqual(actual, expectedIDs, "Untrimmed reference token-ID mismatch for \(input.debugDescription)")
        }
        XCTAssertNil(realTok.encodeStrict("Cloud\u{0085}flare"))
    }

    // MARK: - 12. C2.2 Word-Boundary Completion Guard (`cat` vs `catalog`)

    func testC22WordBoundaryGuardCatVsCatalog() {
        // Mirrors Parakeet's real vocabulary segmentation: "catalog" -> ["▁cat", "al", "og"].
        let vocab: [String] = [
            "<unk>",   // 0
            "▁cat",    // 1
            "al",      // 2 (non-boundary subword continuation!)
            "og",      // 3 (non-boundary subword continuation!)
            "▁bat",    // 4
            "▁to",     // 5 (word-start boundary)
            ".",       // 6 (punctuation boundary)
            "▁Yooz",   // 7
            "▁Dev",    // 8
            "elop",    // 9 (non-boundary continuation for "Yooz Develop")
            "▁",       // 10
            // Intermediate BPE merge pieces so "cat", "Yooz", and "Dev" merge cleanly to [1], [7], [8]:
            "▁c", "▁ca", "▁Y", "▁Yo", "▁Yoo", "▁D", "▁De",
            "c", "a", "t", "l", "o", "g", "b", "Y", "z", "D", "e", "v", "p"
        ]
        let tok = Tokenizer(vocabulary: vocab)
        let blank = vocab.count
        let cfg = ParakeetBiasingConfig(
            mode: .completionRewardBeam,
            beamWidth: 4,
            topKNonBlank: 8,
            completionLambda: 2.0,
            potentialBeta: 1.0,
            beamMaxBlankMargin: 3.0,
            beamMaxTokenMargin: 4.0,
            maxAcousticDropPerBiasedToken: 3.0
        )

        // 12a. Automaton-level verification of `cat` inside `catalog` ([1, 2, 3]) vs valid boundaries.
        let catAutomaton = ParakeetBiasingAutomaton(hotwords: ["cat"], tokenizer: tok, config: cfg)
        XCTAssertEqual(tok.encodeStrict("cat"), [1])

        // `catalog` = [▁cat, al, og] -> net reward MUST be 0.0 and 0 completed tokens!
        var state = 0
        var netDelta: Float = 0
        var totalCompleted = 0
        for id in [1, 2, 3] {
            let tr = catAutomaton.step(from: state, token: id)
            netDelta += tr.delta
            totalCompleted += tr.completedTokens
            state = tr.nextState
        }
        let eosCatLog = catAutomaton.eosTransition(for: state)
        netDelta += eosCatLog.delta
        totalCompleted += eosCatLog.completedTokens
        XCTAssertEqual(netDelta, 0.0, accuracy: 1e-5, "`cat` inside `catalog` must yield 0.0 net reward")
        XCTAssertEqual(totalCompleted, 0, "`cat` inside `catalog` must credit 0 completed tokens")

        // `cat.` = [▁cat, .] -> punctuation boundary confirms completion (+lambda).
        let s1 = catAutomaton.step(from: 0, token: 1)
        let s2Punct = catAutomaton.step(from: s1.nextState, token: 6)
        XCTAssertEqual(s1.delta + s2Punct.delta, 2.0, accuracy: 1e-5)
        XCTAssertEqual(s2Punct.completedTokens, 1)

        // Nested multi-word hotwords ["Yooz", "Yooz Dev"] on "Yooz Develop" ([7, 8, 9]):
        // "Yooz" IS confirmed on boundary token "▁Dev" (+lambda), while "Yooz Dev" is revoked on "elop".
        let nestedAutomaton = ParakeetBiasingAutomaton(
            hotwords: ["Yooz", "Yooz Dev"],
            tokenizer: tok,
            config: cfg
        )
        let n1 = nestedAutomaton.step(from: 0, token: 7)
        let n2 = nestedAutomaton.step(from: n1.nextState, token: 8)
        let n3 = nestedAutomaton.step(from: n2.nextState, token: 9)
        let nEOS = nestedAutomaton.eosTransition(for: n3.nextState)
        XCTAssertEqual(n1.delta + n2.delta + n3.delta + nEOS.delta, 2.0, accuracy: 1e-5)
        XCTAssertEqual(n1.completedTokens + n2.completedTokens + n3.completedTokens + nEOS.completedTokens, 1)

        // 12b. Decoder-level test: speaker says "batalog" ([▁bat, al, og]) where `▁cat` trails `▁bat`
        //      by -0.4 on frame 0. Without the word-boundary guard, `cat` would fire on frame 0 and
        //      corrupt "batalog" -> "catalog". With the guard, `al` revokes `cat` -> "batalog" wins!
        let batalogEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            switch frame {
            case 0:
                logits[4] = 5.0 // ▁bat (true unbiased token)
                logits[1] = 4.6 // ▁cat (hotword prefix, trailing by -0.4)
            case 1:
                logits[2] = 6.0 // al (non-boundary continuation!)
            default:
                logits[3] = 6.0 // og (non-boundary continuation!)
            }
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let batalogRes = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: batalogEval,
            tokenizer: tok,
            automaton: catAutomaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: batalogRes.tokens.map(\.id)), "batalog")
        XCTAssertEqual(batalogRes.winningBiasingScore, 0.0, accuracy: 1e-5)
        XCTAssertEqual(batalogRes.completedBiasedTokens, 0)

        // 12c. Speaker says "catalog" directly -> outputs "catalog" with 0 biasing reward (no false credit).
        let catalogEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            logits[frame == 0 ? 1 : (frame == 1 ? 2 : 3)] = 6.0
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let catalogRes = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: catalogEval,
            tokenizer: tok,
            automaton: catAutomaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: catalogRes.tokens.map(\.id)), "catalog")
        XCTAssertEqual(catalogRes.winningBiasingScore, 0.0, accuracy: 1e-5)
        XCTAssertEqual(catalogRes.completedBiasedTokens, 0)

        // 12d. Speaker says "cat to" (word-start boundary) -> `cat` IS rescued and rewarded (+lambda)!
        let catToEval = SyntheticTDTStepEvaluator(
            maxLength: 2,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            if frame == 0 {
                logits[4] = 5.0 // ▁bat
                logits[1] = 4.6 // ▁cat
            } else {
                logits[5] = 6.0 // ▁to (word-start boundary!)
            }
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let catToRes = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: catToEval,
            tokenizer: tok,
            automaton: catAutomaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: catToRes.tokens.map(\.id)), "cat to")
        XCTAssertEqual(catToRes.winningBiasingScore, 2.0, accuracy: 1e-4)
        XCTAssertEqual(catToRes.completedBiasedTokens, 1)

        // 12e. Speaker says "cat" ending at EOS -> EOS boundary confirms `cat` (+lambda)!
        let catEOSEval = SyntheticTDTStepEvaluator(
            maxLength: 1,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { _, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            logits[4] = 5.0 // ▁bat
            logits[1] = 4.6 // ▁cat
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let catEOSRes = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: catEOSEval,
            tokenizer: tok,
            automaton: catAutomaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: catEOSRes.tokens.map(\.id)), "cat")
        XCTAssertEqual(catEOSRes.winningBiasingScore, 2.0, accuracy: 1e-4)
        XCTAssertEqual(catEOSRes.completedBiasedTokens, 1)
    }

    // MARK: - 13. C2.2 Terminal EOS Refund Before Expansion-Cap Pruning (Saturated Cap)

    func testC22SaturatedCapTerminalEOSPruningPreservesCompletedPhrase() {
        // Vocabulary with:
        // - Unbiased tokens: ▁u0 (1), ▁u1 (2)
        // - Completed 1-token hotword: ▁cat (3) + trailing boundary ▁to (4)
        // - Shared prefix ▁pre (5) branching into 8 unfinished 3-token hotwords [5, 6+k, 14+k]
        //   whose depth-2 temporary potential (+2 * beta = +2.8) exceeds the completed phrase's
        //   pre-refund score BEFORE EOS refund, saturating the expansion cap (`max(4, beamWidth * 2) = 6`).
        let vocab: [String] = [
            "<unk>", // 0
            "▁u0",   // 1
            "▁u1",   // 2
            "▁cat",  // 3
            "▁to",   // 4
            "▁pre",  // 5
            "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", // 6..13
            "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", // 14..21
        ]
        let tok = Tokenizer(vocabulary: vocab)
        let blank = vocab.count

        // beamWidth = 3 -> terminal expansion cap = 6 (1 unbiased slot + 5 biased slots).
        // 8 unfinished depth-2 expansions outnumber the 5 biased slots!
        let cfg = ParakeetBiasingConfig(
            mode: .completionRewardBeam,
            beamWidth: 3,
            topKNonBlank: 16,
            completionLambda: 1.5,
            potentialBeta: 1.4,
            beamMaxBlankMargin: 3.0,
            beamMaxTokenMargin: 4.0,
            beamScorePruneMargin: 10.0,
            maxAcousticDropPerBiasedToken: 3.0,
            topKDurations: 1
        )

        var phrases: [[Int]] = [[3]] // "cat" (completed length-1 hotword)
        for k in 0..<8 {
            phrases.append([5, 6 + k, 14 + k]) // 8 unfinished 3-token decoy hotwords
        }
        let boundaryIDs: Set<Int> = [1, 2, 3, 4, 5]
        let automaton = ParakeetBiasingAutomaton(
            encodedPhrases: phrases,
            completionLambda: cfg.completionLambda,
            potentialBeta: cfg.potentialBeta,
            maxPotentialDepth: cfg.maxPotentialDepth,
            wordBoundaryTokenIDs: boundaryIDs
        )

        let evaluator = SyntheticTDTStepEvaluator(
            maxLength: 2,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            if frame == 0 {
                logits[1] = 5.0 // ▁u0 (unbiased winner)
                logits[5] = 4.9 // ▁pre (enters trie at depth 1)
                logits[3] = 4.3 // ▁cat (enters pending terminal at depth 1, acoustic -0.7)
            } else {
                // Last frame (nextFrame == maxLength == 2 -> ALL expansions are terminal!):
                // - Unbiased emits ▁u1 (5.0).
                // - hypPre emits 8 unfinished children c0..c7 (each 4.9 -> raw score ~ +2.4 with 2*beta=2.8,
                //   but EOS-refunded score drops by -2.8 to ~ -0.4!).
                // - hypCat emits ▁to (4.9 -> confirms "cat", score ~ +0.5 with EOS refund 0!).
                // Because cap = 6 (5 biased slots) < 8 unfinished expansions, ranking BEFORE EOS refund
                // would fill all 5 biased slots with c0..c4 and EVICT [▁cat, ▁to]!
                logits[2] = 5.0 // ▁u1
                logits[4] = 4.9 // ▁to (trailing boundary confirming ▁cat)
                for k in 0..<8 {
                    logits[6 + k] = 4.9 // c0..c7 (unfinished depth-2 partial matches)
                }
            }
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }

        let res = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: evaluator,
            tokenizer: tok,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertFalse(
            res.usedUnbiasedFallback,
            "Completed phrase must survive saturated-cap terminal pruning once EOS refunds are ranked first"
        )
        XCTAssertEqual(res.tokens.map(\.id), [3, 2])
        XCTAssertEqual(tok.decodeNormalized(tokens: res.tokens.map(\.id)), "cat u1")
        XCTAssertEqual(res.winningBiasingScore, 1.5, accuracy: 1e-4)
        XCTAssertEqual(res.completedBiasedTokens, 1)
    }

    // MARK: - 14. engine#332 Fix 1: SentencePiece nmt_nfkc Across Removed Controls

    func testEngine332SentencePieceNmtNFKCAcrossRemovedControls() throws {
        // Synthetic vocab reproducing the exact Parakeet token IDs for `cafe\u{0001}\u{0301}`:
        // 0 = <unk>, 298 = ▁c, 1389 = af, 7864 = e, 7906 = é (plus filler slots).
        var fixtureVocab = [String](repeating: "", count: 7910)
        fixtureVocab[0] = "<unk>"
        fixtureVocab[298] = "▁c"
        fixtureVocab[1389] = "af"
        fixtureVocab[7864] = "e"
        fixtureVocab[7906] = "é"
        fixtureVocab[7865] = "c"
        fixtureVocab[7866] = "a"
        fixtureVocab[7867] = "f"
        fixtureVocab[7868] = "▁"
        let fixtureTok = Tokenizer(vocabulary: fixtureVocab)

        // Removed NMT control U+0001 must NOT allow following combining acute U+0301 to compose with `e`.
        XCTAssertEqual(fixtureTok.encode("cafe\u{0001}\u{0301}"), [298, 1389, 7864, 0])
        // Without a removed control in between, `e` + U+0301 still NFKC-composes to `é` (7906).
        XCTAssertEqual(fixtureTok.encode("cafe\u{0301}"), [298, 1389, 7906])
        XCTAssertNil(fixtureTok.encodeStrict("cafe\u{0001}\u{0301}"))

        // Also assert directly against the shipped Parakeet 8192-vocab when cached locally.
        if let dir = Self.resolveCachedParakeetDir() {
            let cfgURL = URL(fileURLWithPath: dir).appendingPathComponent("config.json")
            let cfg = try NeMoConfigParser.parse(from: cfgURL)
            let realTok = Tokenizer(vocabulary: cfg.joint.vocabulary)
            XCTAssertEqual(realTok.encode("cafe\u{0001}\u{0301}"), [298, 1389, 7864, 0])
            XCTAssertEqual(realTok.encode("cafe\u{0301}"), [298, 1389, 7906])
        }
    }

    // MARK: - 15. engine#332 Fix 2: Word-Internal Apostrophe Boundary Guard (`can` vs `can't`)

    func testEngine332WordInternalApostropheDefersCompletionAndBlocksCanInCant() {
        // Mirrors Parakeet's real contraction segmentation: `can't` = [`▁can`, `'`, `t`].
        let vocab: [String] = [
            "<unk>",  // 0
            "▁can",   // 1
            "'",      // 2 (bare non-word-start apostrophe)
            "t",      // 3 (non-boundary contraction suffix)
            "▁ban",   // 4
            "▁to",    // 5 (word-start boundary)
            ".",      // 6 (punctuation boundary)
            "▁'",     // 7 (word-start apostrophe: definite boundary)
            "▁",      // 8
            "▁c", "▁ca", "c", "a", "n",
        ]
        let tok = Tokenizer(vocabulary: vocab)
        let blank = vocab.count
        XCTAssertTrue(tok.isBareApostrophe(token: 2))
        XCTAssertFalse(tok.isTrailingWordBoundary(token: 2))
        XCTAssertFalse(tok.isBareApostrophe(token: 7))
        XCTAssertTrue(tok.isTrailingWordBoundary(token: 7))

        let cfg = ParakeetBiasingConfig(
            mode: .completionRewardBeam,
            beamWidth: 4,
            topKNonBlank: 8,
            completionLambda: 2.0,
            potentialBeta: 1.0,
            beamMaxBlankMargin: 3.0,
            beamMaxTokenMargin: 4.0,
            maxAcousticDropPerBiasedToken: 3.0
        )
        let automaton = ParakeetBiasingAutomaton(hotwords: ["can"], tokenizer: tok, config: cfg)
        XCTAssertEqual(tok.encodeStrict("can"), [1])

        // 15a. Automaton-level: `can't` = [▁can, ', t] must yield EXACT 0.0 net delta and 0 completed tokens.
        var state = 0
        var netDelta: Float = 0
        var completed = 0
        for id in [1, 2, 3] {
            let tr = automaton.step(from: state, token: id)
            netDelta += tr.delta
            completed += tr.completedTokens
            state = tr.nextState
        }
        let eosTr = automaton.eosTransition(for: state)
        netDelta += eosTr.delta
        completed += eosTr.completedTokens
        XCTAssertEqual(netDelta, 0.0, accuracy: 1e-5, "`can` must never complete inside `can't`")
        XCTAssertEqual(completed, 0)

        // 15b. Closing single quote `'can' to` ([▁can, ', ▁to]) and `'can'<EOS>` DO confirm `can` (+lambda).
        let q1 = automaton.step(from: 0, token: 1)
        let q2 = automaton.step(from: q1.nextState, token: 2)
        XCTAssertEqual(q2.completedTokens, 0, "Bare apostrophe must defer, not immediately confirm")
        let q3 = automaton.step(from: q2.nextState, token: 5)
        XCTAssertEqual(q1.delta + q2.delta + q3.delta, 2.0, accuracy: 1e-5)
        XCTAssertEqual(q3.completedTokens, 1)

        let qEOS = automaton.eosTransition(for: q2.nextState)
        XCTAssertEqual(q1.delta + q2.delta + qEOS.delta, 2.0, accuracy: 1e-5)
        XCTAssertEqual(qEOS.completedTokens, 1)

        // 15c. Decoder-level: speaker says `ban't` ([▁ban, ', t]) with `▁can` trailing by -0.4.
        // Without the apostrophe guard, `can` would confirm on `'` and corrupt `ban't` -> `can't`.
        let bantEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            switch frame {
            case 0:
                logits[4] = 5.0 // ▁ban (true unbiased token)
                logits[1] = 4.6 // ▁can (hotword trailing by -0.4)
            case 1:
                logits[2] = 6.0 // '
            default:
                logits[3] = 6.0 // t
            }
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let bantRes = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: bantEval,
            tokenizer: tok,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: bantRes.tokens.map(\.id)), "ban't")
        XCTAssertEqual(bantRes.completedBiasedTokens, 0)
        XCTAssertEqual(bantRes.winningBiasingScore, 0.0, accuracy: 1e-5)

        // 15d. Direct `can't` speech produces `can't` with 0 biased reward (no false credit).
        let cantEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            logits[frame == 0 ? 1 : (frame == 1 ? 2 : 3)] = 6.0
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let cantRes = ParakeetTDTBiasingAlgorithms.decodeCompletionRewardBeam(
            evaluator: cantEval,
            tokenizer: tok,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: cantRes.tokens.map(\.id)), "can't")
        XCTAssertEqual(cantRes.completedBiasedTokens, 0)
        XCTAssertEqual(cantRes.winningBiasingScore, 0.0, accuracy: 1e-5)
    }

    // MARK: - 16. engine#332 Fix 3: C2.1 Greedy Completed-Leaf Root Reset (`New York` / `York City`)

    func testEngine332C21GreedyCompletedLeafResetsToRootNewYorkYorkCity() {
        let vocab: [String] = [
            "<unk>",  // 0
            "▁New",   // 1
            "▁York",  // 2
            "▁City",  // 3
            "▁Times", // 4
            "▁",      // 5
            "▁N", "▁Ne", "▁Y", "▁Yo", "rk", "▁C", "▁Ci", "▁Cit",
            "N", "e", "w", "Y", "o", "r", "k", "C", "i", "t", "y",
        ]
        let tok = Tokenizer(vocabulary: vocab)
        let blank = vocab.count
        let cfg = ParakeetBiasingConfig(
            mode: .blankGuardedGreedy,
            greedyBoost: 1.5,
            greedyMaxBlankMargin: 2.0,
            greedyMaxTopTokenMargin: 2.5,
            greedyMaxCandidateRank: 8
        )
        let automaton = ParakeetBiasingAutomaton(
            hotwords: ["New York", "York City"],
            tokenizer: tok,
            config: cfg
        )
        XCTAssertEqual(tok.encodeStrict("New York"), [1, 2])
        XCTAssertEqual(tok.encodeStrict("York City"), [2, 3])

        // Speaker says "New York Times", with "▁City" trailing "▁Times" by -0.8.
        // After completing leaf "New York" ([1, 2]), C2.1 MUST reset to root 0 so
        // failure link -> "▁York" does NOT expose "▁City" and chain into "New York City".
        let nyTimesEval = SyntheticTDTStepEvaluator(
            maxLength: 3,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            switch frame {
            case 0:
                logits[1] = 6.0 // ▁New
            case 1:
                logits[2] = 6.0 // ▁York (completes leaf "New York")
            default:
                logits[4] = 5.0 // ▁Times (true spoken word)
                logits[3] = 4.2 // ▁City (must NOT be boosted after completed leaf!)
            }
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let nyTimesRes = ParakeetTDTBiasingAlgorithms.decodeBlankGuardedGreedy(
            evaluator: nyTimesEval,
            tokenizer: tok,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: nyTimesRes.tokens.map(\.id)), "New York Times")

        // Sanity: starting directly with "York City" from root 0 still boosts "▁City" as expected.
        let ycEval = SyntheticTDTStepEvaluator(
            maxLength: 2,
            blankToken: blank,
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10,
            timeToSeconds: 0.08
        ) { frame, _ in
            var logits = [Float](repeating: -10.0, count: blank + 1)
            logits[blank] = -2.0
            if frame == 0 {
                logits[2] = 6.0 // ▁York
            } else {
                logits[4] = 5.0 // ▁Times
                logits[3] = 4.2 // ▁City (boosted +1.5 -> 5.7 > 5.0)
            }
            return (logits, [-5.0, 5.0, -5.0, -5.0, -5.0])
        }
        let ycRes = ParakeetTDTBiasingAlgorithms.decodeBlankGuardedGreedy(
            evaluator: ycEval,
            tokenizer: tok,
            automaton: automaton,
            config: cfg,
            audioRMS: 0.05
        )
        XCTAssertEqual(tok.decodeNormalized(tokens: ycRes.tokens.map(\.id)), "York City")
    }

    // MARK: - 17. ENG-305 Frozen C2.2 Parameters, Kill-Switches, & Per-Backend Eligibility

    func testPrototypeOffOverridesVetoProgrammaticEnablement() {
        let c0 = SecondPassRescoringConfig(secondPassRescoringEnabled: true)
        XCTAssertTrue(c0.isEnabled(environment: [:]))
        XCTAssertFalse(c0.isEnabled(environment: ["YOOZ_SECOND_PASS_RESCORING_ENABLED": "0"]))
        XCTAssertFalse(c0.isEnabled(environment: ["YOOZ_SECOND_PASS_RESCORING_ENABLED": " OFF "]))
        XCTAssertTrue(c0.isEnabled(environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "0"]))

        let c1 = Qwen3ASRContextPromptConfig(enabled: true)
        XCTAssertTrue(c1.applyingOffOverride(environment: [:]).enabled)
        XCTAssertFalse(c1.applyingOffOverride(environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "0"]).enabled)
        XCTAssertFalse(c1.applyingOffOverride(environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": " OFF "]).enabled)
        XCTAssertTrue(c1.applyingOffOverride(environment: ["YOOZ_SECOND_PASS_RESCORING_ENABLED": "0"]).enabled)
    }

    func testENG305FrozenC22ConfigKillSwitchesAndPerBackendEligibility() async {
        // Default mode stays .off.
        XCTAssertEqual(ParakeetBiasingConfig.defaultMode, .off)
        XCTAssertEqual(ParakeetBiasingConfig().mode, .off)

        // Frozen CP3 C2.2 parameters match ENG-304 verbatim.
        let frozen = ParakeetBiasingConfig.frozenProductionC22
        XCTAssertEqual(frozen.mode, .completionRewardBeam)
        XCTAssertEqual(frozen.beamWidth, 6)
        XCTAssertEqual(frozen.topKNonBlank, 32)
        XCTAssertEqual(frozen.completionLambda, 2.4, accuracy: 1e-6)
        XCTAssertEqual(frozen.potentialBeta, 1.2, accuracy: 1e-6)
        XCTAssertEqual(frozen.beamMaxBlankMargin, 3.0, accuracy: 1e-6)
        XCTAssertEqual(frozen.beamMaxTokenMargin, 6.5, accuracy: 1e-6)
        XCTAssertEqual(frozen.maxAcousticDropPerBiasedToken, 3.0, accuracy: 1e-6)
        XCTAssertEqual(frozen.topKDurations, 2)
        XCTAssertEqual(frozen.secondDurationMargin, 1.5, accuracy: 1e-6)
        XCTAssertTrue(frozen.includeNaturalCaseVariants)
        XCTAssertEqual(frozen.silenceRMSThreshold, 0.0005, accuracy: 1e-6)

        // Packaged CP3 keeps C0 second-pass and C1 Qwen prompting strictly off,
        // including under explicit =0 overrides.
        XCTAssertFalse(EngineConfig.secondPassRescoringEnabled(environment: [:]))
        XCTAssertFalse(EngineConfig.secondPassRescoringEnabled(environment: ["YOOZ_SECOND_PASS_RESCORING_ENABLED": "0"]))
        XCTAssertFalse(EngineConfig.secondPassRescoringEnabled(environment: ["YOOZ_SECOND_PASS_RESCORING_ENABLED": "1"]))
        XCTAssertFalse(EngineConfig.qwenContextPromptingEnabled(environment: [:]))
        XCTAssertFalse(EngineConfig.qwenContextPromptingEnabled(environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "0"]))
        XCTAssertFalse(EngineConfig.qwenContextPromptingEnabled(environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "1"]))
        #if canImport(Qwen3ASR)
        let qwenEnabled = await Qwen3ASRBackend.shared.qwenContextPromptingEnabled
        XCTAssertFalse(qwenEnabled)
        #endif

        // Unknown explicit YOOZ_PARAKEET_BIASING_MODE normalizes to .off and vetoes live opt-in.
        XCTAssertEqual(ParakeetBiasingConfig.fromEnvironment(["YOOZ_PARAKEET_BIASING_MODE": "bogus_mode"]).mode, .off)
        XCTAssertEqual(
            ParakeetBiasingConfig.fromEnvironment([
                "YOOZ_PARAKEET_BIASING_MODE": "c2_2",
                "YOOZ_ASR_BIASING_ENABLED": "0",
            ]).mode,
            .off
        )

        let canaryCtx = STTContext(hotwords: ["NEMAR"], domainHint: "neuroscience", sessionGeneration: 1)
        let speechPCM = [Float](repeating: 0.05, count: 16_000)
        let silencePCM = [Float](repeating: 0.0, count: 16_000)

        // Authorized path: Parakeet + EN + explicit en_ptt_final + nonempty context + speech audio.
        XCTAssertTrue(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .english,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
                environment: [:]
            )
        )
        let resolved = YoozSTTEngine.resolveParakeetBatchBiasing(
            backend: .parakeet,
            language: .english,
            samples: speechPCM,
            context: canaryCtx,
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
            environment: [
                // Tuning overrides in env must NOT alter frozen CP3 parameters.
                "YOOZ_PARAKEET_BEAM_WIDTH": "2",
                "YOOZ_PARAKEET_COMPLETION_LAMBDA": "9.9",
            ]
        )
        XCTAssertEqual(resolved?.config, ParakeetBiasingConfig.frozenProductionC22)
        XCTAssertEqual(resolved?.context.hotwords, ["NEMAR"])

        // Environment enablement alone CANNOT authorize a request without explicit intent.
        let enableEnv = ["YOOZ_ASR_BIASING_ENABLED": "1", "YOOZ_PARAKEET_BIASING_MODE": "c2_2"]
        XCTAssertFalse(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .english, context: canaryCtx, biasingIntent: nil, environment: enableEnv
            )
        )
        XCTAssertNil(
            YoozSTTEngine.resolveParakeetBatchBiasing(
                backend: .parakeet, language: .english, samples: speechPCM,
                context: canaryCtx, biasingIntent: nil, environment: enableEnv
            )
        )

        // Kill-switch vetoes: YOOZ_PARAKEET_BIASING_MODE=off / c2_1 / unknown, YOOZ_ASR_BIASING_ENABLED=0.
        for vetoEnv in [
            ["YOOZ_PARAKEET_BIASING_MODE": "off"],
            ["YOOZ_PARAKEET_BIASING_MODE": "c2_1"],
            ["YOOZ_PARAKEET_BIASING_MODE": "unknown_value"],
            ["YOOZ_ASR_BIASING_ENABLED": "0"],
            ["YOOZ_ASR_BIASING_ENABLED": "false"],
        ] {
            XCTAssertFalse(
                STTBackendID.parakeet.asrBiasingEnabled(
                    language: .english,
                    context: canaryCtx,
                    biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
                    environment: vetoEnv
                ),
                "Expected veto for env \(vetoEnv)"
            )
        }

        // Absent/unknown intent, mismatched backend, mismatched language, empty context, and silence -> unbiased (nil).
        XCTAssertFalse(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .english, context: canaryCtx, biasingIntent: "toggle", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.fastConformer.asrBiasingEnabled(
                language: .english, context: canaryCtx, biasingIntent: "en_ptt_final", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.appleSTT.asrBiasingEnabled(
                language: .english, context: canaryCtx, biasingIntent: "en_ptt_final", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.qwen3ASRPreview.asrBiasingEnabled(
                language: .english, context: canaryCtx, biasingIntent: "en_ptt_final", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .arabic, context: canaryCtx, biasingIntent: "en_ptt_final", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .persian, context: canaryCtx, biasingIntent: "en_ptt_final", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .french, context: canaryCtx, biasingIntent: "en_ptt_final", environment: [:]
            )
        )
        XCTAssertFalse(
            STTBackendID.parakeet.asrBiasingEnabled(
                language: .english,
                context: STTContext(hotwords: ["   ", "\n"]),
                biasingIntent: "en_ptt_final",
                environment: [:]
            )
        )
        XCTAssertNil(
            YoozSTTEngine.resolveParakeetBatchBiasing(
                backend: .parakeet,
                language: .english,
                samples: silencePCM,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
                environment: [:]
            )
        )
        XCTAssertNil(
            YoozSTTEngine.resolveParakeetBatchBiasing(
                backend: .parakeet,
                language: .english,
                samples: [],
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
                environment: [:]
            )
        )
    }

    // MARK: - 18. ENG-305 End-to-End Canary Activation, Disabling, Stale Context, Parity & Streams Off C2.2

    /// Builds a deterministic tiny CPU-safe `ParakeetModel` whose joint output bias
    /// prefers unbiased token 20 (`▁to`) over canary hotword token 24 (`▁Yooz`) by +0.5,
    /// with duration index 4 (`d = 4`) dominant, so:
    /// - Unbiased decode & `StreamingTranscriber` emit only `"to"` tokens with zero
    ///   tokenizer encoding-table allocation;
    /// - Authorized C2.2 (`completionLambda = 2.4 > 0.5`) genuinely activates and switches
    ///   the emitted transcript to `"Yooz"` tokens through the real `ParakeetModel` ->
    ///   `YoozSTTEngine` -> `InProcessTransport` -> `XPCTransport` -> `YoozEngineClient` stack.
    private static func makeDeterministicCanaryParakeetModelOnCPU() throws -> ParakeetModel {
        let vocab = Self.miniVocab
        let preprocessCfg = PreprocessConfig(
            sampleRate: 16_000,
            normalize: "per_feature",
            windowSize: 0.025,
            windowStride: 0.01,
            window: "hann",
            features: 8,
            nFft: 512,
            dither: 0.0,
            padTo: 0,
            padValue: 0.0,
            preemph: 0.97
        )
        let encoderCfg = ConformerConfig(
            featIn: 8,
            nLayers: 1,
            dModel: 8,
            nHeads: 2,
            ffExpansionFactor: 2,
            subsamplingFactor: 4,
            selfAttentionModel: "rel_pos",
            subsampling: "dw_striding",
            convKernelSize: 3,
            subsamplingConvChannels: 8,
            posEmbMaxLen: 256,
            causalDownsampling: false,
            useBias: true,
            xscaling: false,
            subsamplingConvChunkingFactor: 1
        )
        let predCfg = PredictConfig(
            vocabSize: vocab.count,
            predHidden: 8,
            rnnHiddenSize: 8,
            predRnnLayers: 1,
            blankAsLastToken: true
        )
        let jointCfg = JointConfig(
            encoderHidden: 8,
            predHidden: 8,
            jointHidden: 8,
            numClasses: vocab.count,
            numExtraOutputs: 5,
            activation: "relu",
            vocabulary: vocab
        )
        let decodingCfg = TDTDecodingConfig(
            modelType: "tdt",
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 10
        )
        let modelCfg = ParakeetTDTConfig(
            preprocessor: preprocessCfg,
            encoder: encoderCfg,
            decoder: predCfg,
            joint: jointCfg,
            decoding: decodingCfg
        )
        let model = ParakeetModel(config: modelCfg)

        // Pin `joint.out` to deterministic logits: token 20 ("▁to") = +5.0,
        // canary token 24 ("▁Yooz") = +4.5, blank = -2.0, duration[4] (d=4) = +5.0.
        let totalOut = vocab.count + 1 + 5
        var bias = [Float](repeating: -10.0, count: totalOut)
        bias[20] = 5.0          // ▁to (unbiased argmax)
        bias[24] = 4.5          // ▁Yooz (canary hotword, trailing by -0.5)
        bias[vocab.count] = -2.0 // blank
        bias[vocab.count + 1 + 4] = 5.0 // duration index 4 (d = 4 frames)

        let zeroWeight = MLXArray.zeros([totalOut, jointCfg.jointHidden], dtype: .float32)
        let biasArray = MLXArray(bias)
        let params = ModuleParameters.unflattened([
            "joint.out.weight": zeroWeight,
            "joint.out.bias": biasArray,
        ])
        try model.update(parameters: params, verify: .none)
        eval(model)
        return model
    }

    func testENG305CanaryActivationDisablingStaleContextXPCAndStreamsOffC22() async throws {
        // Keep the entire deterministic MLX pass on CPU so `swift test` runs
        // without requiring Metal's `default.metallib`.
        let model = try Device.withDefaultDevice(.cpu) {
            try Self.makeDeterministicCanaryParakeetModelOnCPU()
        }
        XCTAssertFalse(model.tokenizer.hasInitializedEncodingTables)

        // 0.3s synthetic spoken-level tone (RMS ~ 0.1 >> 0.0005) and 0.3s digital silence.
        let speechPCM: [Float] = (0..<4_800).map { i in
            0.15 * sin(Float(i) * 0.1)
        }
        let silencePCM = [Float](repeating: 0.0, count: 4_800)
        let canaryCtx = STTContext(hotwords: ["Yooz"], domainHint: "product", sessionGeneration: 77)

        let flagNames = [
            "YOOZ_PARAKEET_BIASING_MODE", "YOOZ_ASR_BIASING_ENABLED",
            "YOOZ_SECOND_PASS_RESCORING_ENABLED", "YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED",
        ]
        let originalEnvironment = ProcessInfo.processInfo.environment
        defer {
            for name in flagNames {
                if let value = originalEnvironment[name] {
                    setenv(name, value, 1)
                } else {
                    unsetenv(name)
                }
            }
        }

        // 18a. StreamingTranscriber NEVER invokes C2.2 even when env vars are set!
        setenv("YOOZ_PARAKEET_BIASING_MODE", "c2_2", 1)
        setenv("YOOZ_ASR_BIASING_ENABLED", "1", 1)

        let streamFinal: STTModule.TranscriptionResult = Device.withDefaultDevice(.cpu) {
            let stream = StreamingTranscriber(
                model: model,
                contextSize: (4, 4),
                minChunkDuration: 0.1,
                partialEmissionInterval: 0.0
            )
            _ = stream.addAudio(samples: speechPCM)
            return stream.finalizeWithTimestamps()
        }
        XCTAssertFalse(streamFinal.tokens.isEmpty)
        XCTAssertTrue(streamFinal.tokens.allSatisfy { $0.id == 20 }, "Stream must stay unbiased ('to'), got \(streamFinal.text)")
        XCTAssertFalse(streamFinal.text.contains("Yooz"))
        XCTAssertFalse(
            model.tokenizer.hasInitializedEncodingTables,
            "StreamingTranscriber must NEVER invoke C2.2 or initialize tokenizer encoding tables"
        )

        // 18b. Digital silence on tdtDecodeBiased short-circuits BEFORE building automaton / encoding tables.
        let silRes: TDTBiasedDecodeResult = Device.withDefaultDevice(.cpu) {
            let (feat, len) = model.encodeAudio(silencePCM)
            return model.tdtDecodeBiased(
                features: feat,
                length: len,
                context: ParakeetBiasingContext(hotwords: ["Yooz"], audioRMS: 0.0),
                config: .frozenProductionC22
            )
        }
        XCTAssertTrue(silRes.suppressedForSilence)
        XCTAssertFalse(silRes.biasingActive)
        XCTAssertTrue(silRes.usedUnbiasedFallback)
        XCTAssertFalse(
            model.tokenizer.hasInitializedEncodingTables,
            "Silence must short-circuit before automaton/tokenizer table work"
        )

        // 18c. Full SDK -> XPCTransport -> XPCServiceHandler -> InProcessTransport -> YoozSTTEngine -> ParakeetModel
        unsetenv("YOOZ_PARAKEET_BIASING_MODE")
        unsetenv("YOOZ_ASR_BIASING_ENABLED")

        let engine = YoozSTTEngine.shared
        await engine.setBackend(.parakeet)
        engine.installModelForTesting(model, language: .english)
        defer { engine.installModelForTesting(nil, language: .english) }

        let listener = NSXPCListener.anonymous()
        let delegate = XPCServiceListenerDelegate {
            XPCServiceHandler(transport: InProcessTransport())
        }
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }

        let xpcClient = YoozEngineClient(
            transport: XPCTransport(connection: NSXPCConnection(listenerEndpoint: listener.endpoint))
        )

        // Run off-path EN + silence checks over XPC.
        let (baselineUnbiased, noIntentRes, badIntentRes, silBatchRes) = try await Device.withDefaultDevice(.cpu) {
            let baseline = try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: nil,
                biasingIntent: nil
            )
            let noIntent = try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: nil
            )
            let badIntent = try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: "toggle_stream"
            )
            let silenceBatch = try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: silencePCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
            return (baseline, noIntent, badIntent, silenceBatch)
        }

        // Non-English language request over XPC (with the synthetic model active for French
        // so start(language: .french) does not attempt a network/HF weight swap) takes the
        // exact unbiased path without initializing biasing encoding tables.
        engine.installModelForTesting(model, language: .french)
        let frenchRes = try await Device.withDefaultDevice(.cpu) {
            try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .french,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }
        engine.installModelForTesting(model, language: .english)

        // Exact off-path text + token parity AND zero biasing work before any authorized call!
        XCTAssertFalse(baselineUnbiased.text.contains("Yooz"))
        XCTAssertEqual(noIntentRes, baselineUnbiased)
        XCTAssertEqual(badIntentRes, baselineUnbiased)
        XCTAssertEqual(frenchRes.text, baselineUnbiased.text)
        XCTAssertEqual(frenchRes.tokens, baselineUnbiased.tokens)
        XCTAssertFalse(silencePCM.isEmpty)
        XCTAssertFalse(silBatchRes.text.contains("Yooz"))
        XCTAssertFalse(
            model.tokenizer.hasInitializedEncodingTables,
            "Off-path requests and silence must NOT initialize tokenizer encoding tables"
        )

        // CP3 keeps both prototypes off while the same nonempty canary activates C2.2 over XPC.
        setenv("YOOZ_SECOND_PASS_RESCORING_ENABLED", "0", 1)
        setenv("YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED", "0", 1)
        let (authorizedAligned, authorizedTextOnly) = try await Device.withDefaultDevice(.cpu) {
            let aligned = try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
            let textOnly = try await xpcClient.stt.transcribe(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
            return (aligned, textOnly)
        }
        XCTAssertTrue(
            authorizedAligned.text.contains("Yooz"),
            "Authorized XPC EN PTT final request must activate C2.2 on canary, got '\(authorizedAligned.text)'"
        )
        XCTAssertEqual(authorizedTextOnly.text, authorizedAligned.text)
        XCTAssertNil(authorizedTextOnly.tokens)
        XCTAssertNotNil(authorizedAligned.tokens)
        XCTAssertTrue(model.tokenizer.hasInitializedEncodingTables)

        // Same canary disabled via YOOZ_PARAKEET_BIASING_MODE=off -> exact unbiased parity.
        setenv("YOOZ_PARAKEET_BIASING_MODE", "off", 1)
        let modeOffRes = try await Device.withDefaultDevice(.cpu) {
            try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }
        unsetenv("YOOZ_PARAKEET_BIASING_MODE")
        XCTAssertEqual(modeOffRes, baselineUnbiased)

        // Same canary disabled via YOOZ_ASR_BIASING_ENABLED=0 -> exact unbiased parity.
        setenv("YOOZ_ASR_BIASING_ENABLED", "0", 1)
        let globalOffRes = try await Device.withDefaultDevice(.cpu) {
            try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: canaryCtx,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }
        unsetenv("YOOZ_ASR_BIASING_ENABLED")
        XCTAssertEqual(globalOffRes, baselineUnbiased)

        // Stale/cleared context immediately after an authorized canary call -> exact unbiased parity (zero bleed).
        let clearedAfterCanary = try await Device.withDefaultDevice(.cpu) {
            try await xpcClient.stt.batchTranscribeAligned(
                audioSamples: speechPCM,
                language: .english,
                mode: .normal,
                context: nil,
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }
        XCTAssertEqual(clearedAfterCanary, baselineUnbiased)

        // Streaming session opened over XPC with the same canary context NEVER invokes C2.2.
        let results = try await Device.withDefaultDevice(.cpu) {
            let xpcStream = try await xpcClient.stt.startStream(
                language: .english,
                mode: .normal,
                context: canaryCtx
            )
            try await xpcStream.sendAudio(speechPCM)
            xpcStream.close()
            var results: [StreamingSTTResult] = []
            while let item = try await xpcStream.receive() {
                results.append(item)
            }
            return results
        }
        XCTAssertFalse(results.isEmpty)
        for result in results {
            XCTAssertFalse(result.text.contains("Yooz"), "XPC stream must never invoke C2.2 biasing")
        }
    }

    func testENG305RejectsEnglishBatchWhenOverlappingFastConformerLoadWins() async throws {
        let engine = YoozSTTEngine.shared
        await engine.setBackend(.parakeet)
        let (englishModel, replacementModel) = try Device.withDefaultDevice(.cpu) {
            try (Self.makeDeterministicCanaryParakeetModelOnCPU(), Self.makeDeterministicCanaryParakeetModelOnCPU())
        }
        defer { engine.installModelForTesting(nil) }

        let context = STTContext(hotwords: ["Yooz"], sessionGeneration: 1)
        let intent = BatchSTTRequest.enPTTFinalBiasingIntent
        let samples = [Float](repeating: 0.05, count: 4_800)
        for language in [STTModule.STTLanguage.arabic, .persian] {
            engine.installModelForTesting(englishModel, language: .english)
            let decodeWindow = AsyncStream<Void>.makeStream()
            let englishBatch = Task {
                var ready = decodeWindow.stream.makeAsyncIterator()
                _ = await ready.next()
                return try await Device.withDefaultDevice(.cpu) {
                    try await engine.batchTranscribeAligned(
                        samples: samples, language: .english, context: context, biasingIntent: intent
                    )
                }
            }

            // Reproduce the interval between the English load and its decode.
            engine.installModelForTesting(replacementModel, language: language)
            decodeWindow.continuation.yield()
            decodeWindow.continuation.finish()

            XCTAssertEqual(engine.currentBackend, .parakeet)
            do {
                _ = try await englishBatch.value
                XCTFail("An English batch must reject weights loaded for \(language)")
            } catch YoozSTTError.notReady {
                XCTAssertFalse(replacementModel.tokenizer.hasInitializedEncodingTables)
            }
            try await Device.withDefaultDevice(.cpu) {
                do {
                    _ = try await engine.batchTranscribeText(
                        samples: samples, language: .english, context: context, biasingIntent: intent
                    )
                    XCTFail("A text-only English batch must reject weights loaded for \(language)")
                } catch YoozSTTError.notReady {
                    XCTAssertFalse(replacementModel.tokenizer.hasInitializedEncodingTables)
                }
            }
        }
    }

    // MARK: - Live Env-Gated Benchmark Runners (Skipped in Normal `swift test`)

    private struct ManifestEntitySpan: Decodable {
        let text: String
        let canonical: String?
        let start_char: Int
        let end_char: Int
        let start_token: Int
        let end_token: Int
        let aliases: [String]?
    }

    private struct ManifestCondition: Decodable {
        let hotwords: [String]
        let domain_hint: String?
        let expected_present: [String]
        let distractors: [String]
    }

    private struct ManifestRow: Decodable {
        let utterance_id: String
        let split: String
        let language: String
        let audio_path: String
        let reference_text: String
        let entity_spans: [ManifestEntitySpan]
        let conditions: [String: ManifestCondition]
        let duration_seconds: Double
        let is_empty_audio: Bool
    }

    private struct C20StepRecord: Encodable {
        let step: Int
        let frame: Int
        let emitted_token: Int
        let emitted_text: String
        let is_blank: Bool
        let dur_idx: Int
        let dur_frames: Int
        let zero_dur_count: Int
        let blank_logit: Float
        let blank_log_prob: Float
        let top_nb_token: Int
        let top_nb_logit: Float
        let top_nb_log_prob: Float
        let blank_margin_logit: Float
        let blank_margin_log_prob: Float
        let dur_log_probs: [Float]
        let queried: [String: C20QueriedToken]
    }

    private struct C20QueriedToken: Encodable {
        let rank_nb: Int
        let rank_all: Int
        let logit: Float
        let log_prob: Float
        let margin_to_top_nb: Float
        let margin_to_blank: Float
    }

    private struct C20EntityTokenization: Encodable {
        let text: String
        let canonical_ids: [Int]
        let canonical_pieces: [String]
        let title_ids: [Int]?
        let lower_ids: [Int]?
        let round_trip_ok: Bool
    }

    private struct C20UtteranceRecord: Encodable {
        let utterance_id: String
        let split: String
        let language: String
        let reference_text: String
        let unbiased_text: String
        let is_empty_audio: Bool
        let total_frames: Int
        let encode_ms: Double
        let decode_ms: Double
        let tokens: [C20AlignedTokenRecord]
        let entities: [C20EntityTokenization]
        let steps: [C20StepRecord]
    }

    private struct C20AlignedTokenRecord: Encodable {
        let id: Int
        let text: String
        let start: Float
        let duration: Float
    }

    /// Env-gated C2.0 unbiased decoder instrumentation runner.
    ///
    /// Invoke via `gpuq.py` with `YOOZ_ENG304_BENCH_MODE=c2_0`,
    /// `YOOZ_ENG304_BENCH_SPLIT=dev`, `YOOZ_ENG304_BENCH_OUT=/path.jsonl`, and
    /// `swift test -c release --filter ParakeetTDTBiasingTests/testRunENG304C20Instrumentation`.
    func testRunENG304C20Instrumentation() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["YOOZ_ENG304_BENCH_MODE"] == "c2_0" else {
            throw XCTSkip("Set YOOZ_ENG304_BENCH_MODE=c2_0 to run ENG-304 C2.0 instrumentation")
        }
        guard let outPath = env["YOOZ_ENG304_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG304_BENCH_OUT must be set")
            return
        }

        let manifestPath = env["YOOZ_ENG304_MANIFEST"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl"
        let splitFilter = env["YOOZ_ENG304_BENCH_SPLIT"] ?? "dev"
        let rows = try Self.loadManifest(path: manifestPath, split: splitFilter, language: "en")
        XCTAssertFalse(rows.isEmpty)

        guard let parakeetDir = env["YOOZ_ENG304_PARAKEET_DIR"] ?? Self.resolveCachedParakeetDir() else {
            XCTFail("Could not locate cached parakeet-tdt-0.6b-v3 snapshot")
            return
        }
        let model = try ParakeetModel.fromDirectory(URL(fileURLWithPath: parakeetDir), dtype: .bfloat16)
        _ = model.transcribe([Float](repeating: 0, count: 16_000)) // warm up Metal shaders

        let tokenizer = model.tokenizer
        let encoder = JSONEncoder()
        var lines: [String] = []
        lines.reserveCapacity(rows.count)

        for row in rows {
            let pcm = try Self.loadWAV16kMono(path: row.audio_path)

            // Collect all entity first-subword (and full-sequence) token IDs to query exact ranks.
            var queried = Set<Int>()
            var entityToks: [C20EntityTokenization] = []
            for span in row.entity_spans {
                let canonicalIDs = tokenizer.encodeStrict(span.text, addDummyPrefix: true) ?? []
                let canonicalPieces = tokenizer.encodePieces(span.text, addDummyPrefix: true)
                let lowered = span.text.lowercased()
                let titled = lowered.isEmpty ? "" : (lowered.prefix(1).uppercased() + lowered.dropFirst())
                let titleIDs = tokenizer.encodeStrict(titled, addDummyPrefix: true)
                let lowerIDs = tokenizer.encodeStrict(lowered, addDummyPrefix: true)

                if let first = canonicalIDs.first { queried.insert(first) }
                for id in canonicalIDs { queried.insert(id) }
                if let firstT = titleIDs?.first { queried.insert(firstT) }
                if let firstL = lowerIDs?.first { queried.insert(firstL) }

                entityToks.append(
                    C20EntityTokenization(
                        text: span.text,
                        canonical_ids: canonicalIDs,
                        canonical_pieces: canonicalPieces,
                        title_ids: titleIDs,
                        lower_ids: lowerIDs,
                        round_trip_ok: tokenizer.verifyRoundTrip(span.text)
                    )
                )
            }

            let tEnc = ContinuousClock.now
            let (features, totalFrames) = model.encodeAudio(pcm)
            let encodeMs = Self.elapsedMs(since: tEnc)

            let tDec = ContinuousClock.now
            let inst = model.tdtDecodeWithInstrumentation(
                features: features,
                length: totalFrames,
                queriedTokens: queried,
                topK: 32
            )
            let decodeMs = Self.elapsedMs(since: tDec)

            let stepRecs = inst.steps.map { s -> C20StepRecord in
                var qMap: [String: C20QueriedToken] = [:]
                for (tokID, obs) in s.queriedTokenRanks {
                    qMap[String(tokID)] = C20QueriedToken(
                        rank_nb: obs.rankAmongNonBlank,
                        rank_all: obs.rankAmongAll,
                        logit: obs.logit,
                        log_prob: obs.logProb,
                        margin_to_top_nb: obs.marginToTopNonBlank,
                        margin_to_blank: obs.marginToBlank
                    )
                }
                return C20StepRecord(
                    step: s.stepIndex,
                    frame: s.frameIndex,
                    emitted_token: s.emittedToken,
                    emitted_text: s.isBlank ? "<blank>" : tokenizer.decode(token: s.emittedToken),
                    is_blank: s.isBlank,
                    dur_idx: s.durationIndex,
                    dur_frames: s.durationFrames,
                    zero_dur_count: s.zeroDurCount,
                    blank_logit: s.blankLogit,
                    blank_log_prob: s.blankLogProb,
                    top_nb_token: s.topNonBlankToken,
                    top_nb_logit: s.topNonBlankLogit,
                    top_nb_log_prob: s.topNonBlankLogProb,
                    blank_margin_logit: s.blankMarginLogit,
                    blank_margin_log_prob: s.blankMarginLogProb,
                    dur_log_probs: s.durationLogProbs,
                    queried: qMap
                )
            }

            let tokRecs = inst.tokens.map {
                C20AlignedTokenRecord(id: $0.id, text: $0.text, start: $0.start, duration: $0.duration)
            }
            let rec = C20UtteranceRecord(
                utterance_id: row.utterance_id,
                split: row.split,
                language: row.language,
                reference_text: row.reference_text,
                unbiased_text: STTModule.TranscriptionResult(tokens: inst.tokens).text,
                is_empty_audio: row.is_empty_audio,
                total_frames: totalFrames,
                encode_ms: Self.round2(encodeMs),
                decode_ms: Self.round2(decodeMs),
                tokens: tokRecs,
                entities: entityToks,
                steps: stepRecs
            )
            lines.append(String(bytes: try encoder.encode(rec), encoding: .utf8) ?? "")
        }

        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(
            at: outURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try (lines.joined(separator: "\n") + "\n").write(to: outURL, atomically: true, encoding: .utf8)
    }

    private struct ShootoutPredictionRow: Encodable {
        let utterance_id: String
        let split: String
        let language: String
        let condition: String
        let system: String
        let hypothesis_text: String
        let latency_ms: Double
        let encode_ms: Double
        let decode_ms: Double
        let suppressed_for_silence: Bool
        let biasing_active: Bool
        let used_unbiased_fallback: Bool
        let winning_log_prob: Float
        let winning_acoustic_log_prob: Float
        let winning_biasing_score: Float
        let unbiased_log_prob: Float
        let eos_refund_applied: Float
        let completed_biased_tokens: Int
        let boosted_step_count: Int
    }

    /// Env-gated C2.1 & C2.2 corpus shootout runner on `yooz-context-bench-v1`.
    func testRunENG304C2Shootout() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["YOOZ_ENG304_BENCH_MODE"] == "shootout" else {
            throw XCTSkip("Set YOOZ_ENG304_BENCH_MODE=shootout to run ENG-304 C2 shootout")
        }
        guard let outPath = env["YOOZ_ENG304_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG304_BENCH_OUT must be set")
            return
        }

        let manifestPath = env["YOOZ_ENG304_MANIFEST"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl"
        let splitFilter = env["YOOZ_ENG304_BENCH_SPLIT"] ?? "dev"
        let variantsEnv = env["YOOZ_ENG304_VARIANTS"] ?? "unbiased,c2_1,c2_2"
        let variants = variantsEnv.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }

        let rows = try Self.loadManifest(path: manifestPath, split: splitFilter, language: "en")
        XCTAssertFalse(rows.isEmpty)

        guard let parakeetDir = env["YOOZ_ENG304_PARAKEET_DIR"] ?? Self.resolveCachedParakeetDir() else {
            XCTFail("Could not locate cached parakeet-tdt-0.6b-v3 snapshot")
            return
        }
        let model = try ParakeetModel.fromDirectory(URL(fileURLWithPath: parakeetDir), dtype: .bfloat16)
        _ = model.transcribe([Float](repeating: 0, count: 16_000))

        let baseCfg = ParakeetBiasingConfig.fromEnvironment(env)
        var c21Cfg = baseCfg
        c21Cfg.mode = .blankGuardedGreedy
        var c22Cfg = baseCfg
        c22Cfg.mode = .completionRewardBeam

        let conditionOrder = ["empty", "true_context", "realistic_retrieved", "adversarial_distractor"]
        let encoder = JSONEncoder()
        var lines: [String] = []
        lines.reserveCapacity(rows.count * conditionOrder.count * variants.count)

        for row in rows {
            let pcm = try Self.loadWAV16kMono(path: row.audio_path)
            let rms = ParakeetBiasingContext.computeAudioRMS(pcm)

            // Encode once per utterance (identical across conditions).
            let tEnc = ContinuousClock.now
            let (features, totalFrames) = model.encodeAudio(pcm)
            let encodeMs = Self.elapsedMs(since: tEnc)

            // Unbiased decode once per utterance.
            let tUnb = ContinuousClock.now
            let unbiasedTokens = model.tdtDecode(features: features, length: totalFrames)
            let unbiasedDecodeMs = Self.elapsedMs(since: tUnb)
            let unbiasedText = STTModule.TranscriptionResult(tokens: unbiasedTokens).text

            for condName in conditionOrder {
                guard let cond = row.conditions[condName] else { continue }
                let ctx = ParakeetBiasingContext(hotwords: cond.hotwords, audioRMS: rms)

                for variant in variants {
                    switch variant {
                    case "unbiased":
                        let rec = ShootoutPredictionRow(
                            utterance_id: row.utterance_id,
                            split: row.split,
                            language: row.language,
                            condition: condName,
                            system: "parakeet_unbiased",
                            hypothesis_text: unbiasedText,
                            latency_ms: Self.round2(encodeMs + unbiasedDecodeMs),
                            encode_ms: Self.round2(encodeMs),
                            decode_ms: Self.round2(unbiasedDecodeMs),
                            suppressed_for_silence: false,
                            biasing_active: false,
                            used_unbiased_fallback: true,
                            winning_log_prob: 0,
                            winning_acoustic_log_prob: 0,
                            winning_biasing_score: 0,
                            unbiased_log_prob: 0,
                            eos_refund_applied: 0,
                            completed_biased_tokens: 0,
                            boosted_step_count: 0
                        )
                        lines.append(String(bytes: try encoder.encode(rec), encoding: .utf8) ?? "")

                    case "c2_1":
                        let t0 = ContinuousClock.now
                        let out = model.tdtDecodeBiased(
                            features: features,
                            length: totalFrames,
                            context: ctx,
                            config: c21Cfg
                        )
                        let decMs = Self.elapsedMs(since: t0)
                        let text = STTModule.TranscriptionResult(tokens: out.tokens).text
                        let rec = ShootoutPredictionRow(
                            utterance_id: row.utterance_id,
                            split: row.split,
                            language: row.language,
                            condition: condName,
                            system: "parakeet_c2_1",
                            hypothesis_text: text,
                            latency_ms: Self.round2(encodeMs + decMs),
                            encode_ms: Self.round2(encodeMs),
                            decode_ms: Self.round2(decMs),
                            suppressed_for_silence: out.suppressedForSilence,
                            biasing_active: out.biasingActive,
                            used_unbiased_fallback: out.usedUnbiasedFallback,
                            winning_log_prob: out.winningLogProb,
                            winning_acoustic_log_prob: out.winningAcousticLogProb,
                            winning_biasing_score: out.winningBiasingScore,
                            unbiased_log_prob: out.unbiasedLogProb,
                            eos_refund_applied: out.eosRefundApplied,
                            completed_biased_tokens: out.completedBiasedTokens,
                            boosted_step_count: out.boostedStepCount
                        )
                        lines.append(String(bytes: try encoder.encode(rec), encoding: .utf8) ?? "")

                    case "c2_2":
                        let t0 = ContinuousClock.now
                        let out = model.tdtDecodeBiased(
                            features: features,
                            length: totalFrames,
                            context: ctx,
                            config: c22Cfg
                        )
                        let decMs = Self.elapsedMs(since: t0)
                        let text = STTModule.TranscriptionResult(tokens: out.tokens).text
                        let rec = ShootoutPredictionRow(
                            utterance_id: row.utterance_id,
                            split: row.split,
                            language: row.language,
                            condition: condName,
                            system: "parakeet_c2_2",
                            hypothesis_text: text,
                            latency_ms: Self.round2(encodeMs + decMs),
                            encode_ms: Self.round2(encodeMs),
                            decode_ms: Self.round2(decMs),
                            suppressed_for_silence: out.suppressedForSilence,
                            biasing_active: out.biasingActive,
                            used_unbiased_fallback: out.usedUnbiasedFallback,
                            winning_log_prob: out.winningLogProb,
                            winning_acoustic_log_prob: out.winningAcousticLogProb,
                            winning_biasing_score: out.winningBiasingScore,
                            unbiased_log_prob: out.unbiasedLogProb,
                            eos_refund_applied: out.eosRefundApplied,
                            completed_biased_tokens: out.completedBiasedTokens,
                            boosted_step_count: out.boostedStepCount
                        )
                        lines.append(String(bytes: try encoder.encode(rec), encoding: .utf8) ?? "")

                    default:
                        break
                    }
                }
            }
        }

        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(
            at: outURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try (lines.joined(separator: "\n") + "\n").write(to: outURL, atomically: true, encoding: .utf8)
    }

    private struct StreamingProbeUtterance: Encodable {
        let utterance_id: String
        let variant: String
        let chunk_count: Int
        let finalized_emissions: Int
        let committed_prefix_stable: Bool
        let committed_prefix_breaks: Int
        let duplicate_pastes: Int?
        let duplicate_pastes_status: String
        let duplicate_pastes_note: String
        let final_text: String

        enum CodingKeys: String, CodingKey {
            case utterance_id
            case variant
            case chunk_count
            case finalized_emissions
            case committed_prefix_stable
            case committed_prefix_breaks
            case duplicate_pastes
            case duplicate_pastes_status
            case duplicate_pastes_note
            case final_text
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(utterance_id, forKey: .utterance_id)
            try container.encode(variant, forKey: .variant)
            try container.encode(chunk_count, forKey: .chunk_count)
            try container.encode(finalized_emissions, forKey: .finalized_emissions)
            try container.encode(committed_prefix_stable, forKey: .committed_prefix_stable)
            try container.encode(committed_prefix_breaks, forKey: .committed_prefix_breaks)
            if let duplicatePastes = duplicate_pastes {
                try container.encode(duplicatePastes, forKey: .duplicate_pastes)
            } else {
                try container.encodeNil(forKey: .duplicate_pastes)
            }
            try container.encode(duplicate_pastes_status, forKey: .duplicate_pastes_status)
            try container.encode(duplicate_pastes_note, forKey: .duplicate_pastes_note)
            try container.encode(final_text, forKey: .final_text)
        }
    }

    /// Env-gated live `StreamingTranscriber` committed-prefix stability probe.
    ///
    /// Note: observes `StreamingTranscriber`'s finalized prefix strings only; downstream
    /// app paste-consumer duplicate pastes are explicitly marked `null` / `"unmeasured"`.
    func testRunENG304StreamingPrefixStability() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["YOOZ_ENG304_BENCH_MODE"] == "streaming" else {
            throw XCTSkip("Set YOOZ_ENG304_BENCH_MODE=streaming to run ENG-304 live streaming probe")
        }
        guard let outPath = env["YOOZ_ENG304_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG304_BENCH_OUT must be set")
            return
        }

        let manifestPath = env["YOOZ_ENG304_MANIFEST"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl"
        let rows = try Self.loadManifest(path: manifestPath, split: "holdout", language: "en")
            .filter { !$0.is_empty_audio && $0.duration_seconds >= 4.0 }
            .prefix(15)
        XCTAssertFalse(rows.isEmpty)

        guard let parakeetDir = env["YOOZ_ENG304_PARAKEET_DIR"] ?? Self.resolveCachedParakeetDir() else {
            XCTFail("Could not locate cached parakeet-tdt-0.6b-v3 snapshot")
            return
        }
        let model = try ParakeetModel.fromDirectory(URL(fileURLWithPath: parakeetDir), dtype: .bfloat16)
        _ = model.transcribe([Float](repeating: 0, count: 16_000))

        let variants: [(String, ParakeetBiasingMode)] = [
            ("parakeet_unbiased", .off),
        ]

        var records: [StreamingProbeUtterance] = []
        let chunkSamples = 16_000 // 1.0s chunks
        let unmeasuredNote = "StreamingTranscriber probe observes finalized prefix strings only "
            + "and does not observe the downstream app paste consumer."

        for (variantName, _) in variants {
            for row in rows {
                let pcm = try Self.loadWAV16kMono(path: row.audio_path)

                let transcriber = StreamingTranscriber(
                    model: model,
                    contextSize: (24, 24),
                    minChunkDuration: 0.5,
                    partialEmissionInterval: 1.0
                )

                var committed = ""
                var finalizedEmissions = 0
                var prefixBreaks = 0
                var chunkCount = 0

                var offset = 0
                while offset < pcm.count {
                    let end = min(pcm.count, offset + chunkSamples)
                    let res = transcriber.addAudio(samples: Array(pcm[offset..<end]))
                    chunkCount += 1
                    offset = end

                    if !res.finalized.isEmpty {
                        finalizedEmissions += 1
                    }
                    // Also catch empty finalized results after a prior non-empty commit.
                    if !committed.isEmpty && !res.finalized.hasPrefix(committed) {
                        prefixBreaks += 1
                    }
                    if res.finalized.count > committed.count && res.finalized.hasPrefix(committed) {
                        committed = res.finalized
                    }
                }

                let finalRes = transcriber.finalize()
                if !committed.isEmpty && !finalRes.text.hasPrefix(committed) {
                    prefixBreaks += 1
                }

                records.append(
                    StreamingProbeUtterance(
                        utterance_id: row.utterance_id,
                        variant: variantName,
                        chunk_count: chunkCount,
                        finalized_emissions: finalizedEmissions,
                        committed_prefix_stable: prefixBreaks == 0,
                        committed_prefix_breaks: prefixBreaks,
                        duplicate_pastes: nil,
                        duplicate_pastes_status: "unmeasured",
                        duplicate_pastes_note: unmeasuredNote,
                        final_text: finalRes.text
                    )
                )
            }
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(
            at: outURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try encoder.encode(records).write(to: outURL, options: .atomic)
    }

    private struct RSSProbeRecord: Encodable {
        let mode: String
        let model: String
        let clip_sec: Int
        let build_config: String
        let load_ms: Double
        let warm_p50_ms: Double
        let warm_p95_ms: Double
        let warm_runs_ms: [Double]
        let decode_p50_ms: Double
        let decode_p95_ms: Double
        let peak_rss_mb: Double
        let resident_mb: Double
        let phys_footprint_mb: Double
        let mlx_peak_mb: Double
        let mlx_active_mb: Double
        let mlx_cache_mb: Double
    }

    /// Env-gated isolated single-process Release RSS & warm latency probe
    /// comparing `unbiased`, `c2_1`, and `c2_2` on 5s and 15s clips.
    func testRunENG304RSSProbe() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["YOOZ_ENG304_BENCH_MODE"] == "rss_probe" else {
            throw XCTSkip("Set YOOZ_ENG304_BENCH_MODE=rss_probe to run ENG-304 RSS probe")
        }
        guard let outPath = env["YOOZ_ENG304_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG304_BENCH_OUT must be set")
            return
        }

        let probeMode = env["YOOZ_ENG304_RSS_VARIANT"] ?? "c2_2"
        let clipSec = Int(env["YOOZ_ENG304_CLIP_SEC"] ?? "5") ?? 5
        let warmTrials = Int(env["YOOZ_ENG304_WARM_RUNS"] ?? "7") ?? 7
        guard let parakeetDir = env["YOOZ_ENG304_PARAKEET_DIR"] ?? Self.resolveCachedParakeetDir() else {
            XCTFail("Could not locate cached parakeet-tdt-0.6b-v3 snapshot")
            return
        }

        let wavPath = env["YOOZ_ENG304_WAV_PATH"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/audio/dev/dev_cf_en_001.wav"
        let pcm = try Self.loadSlicedWAV16kMono(path: wavPath, seconds: clipSec)
        let rms = ParakeetBiasingContext.computeAudioRMS(pcm)
        let ctx = ParakeetBiasingContext(
            hotwords: ["NEMAR", "Neymar", "NMR", "Nadia", "Kubernetes", "Priya"],
            audioRMS: rms
        )

        var cfg = ParakeetBiasingConfig.fromEnvironment(env)
        switch probeMode {
        case "c2_1": cfg.mode = .blankGuardedGreedy
        case "c2_2": cfg.mode = .completionRewardBeam
        default: cfg.mode = .off
        }

        Memory.peakMemory = 0
        let loadStart = ContinuousClock.now
        let model = try ParakeetModel.fromDirectory(URL(fileURLWithPath: parakeetDir), dtype: .bfloat16)
        let loadMs = Self.elapsedMs(since: loadStart)

        // Warmup run
        do {
            let (feat, len) = model.encodeAudio(pcm)
            _ = model.tdtDecodeBiased(features: feat, length: len, context: ctx, config: cfg)
        }

        var warmTotalMs: [Double] = []
        var warmDecodeMs: [Double] = []

        for _ in 0..<warmTrials {
            let t0 = ContinuousClock.now
            let (feat, len) = model.encodeAudio(pcm)
            let tDec = ContinuousClock.now
            _ = model.tdtDecodeBiased(features: feat, length: len, context: ctx, config: cfg)
            warmDecodeMs.append(Self.elapsedMs(since: tDec))
            warmTotalMs.append(Self.elapsedMs(since: t0))
        }

        let snap = Memory.snapshot()
        let mem = Self.processMemoryMB()

        #if DEBUG
        let buildConfig = "debug"
        #else
        let buildConfig = "release"
        #endif

        let rec = RSSProbeRecord(
            mode: probeMode,
            model: "parakeet-tdt-0.6b-v3",
            clip_sec: clipSec,
            build_config: buildConfig,
            load_ms: Self.round2(loadMs),
            warm_p50_ms: Self.round2(Self.percentile(warmTotalMs, 0.50)),
            warm_p95_ms: Self.round2(Self.percentile(warmTotalMs, 0.95)),
            warm_runs_ms: warmTotalMs.map(Self.round2),
            decode_p50_ms: Self.round2(Self.percentile(warmDecodeMs, 0.50)),
            decode_p95_ms: Self.round2(Self.percentile(warmDecodeMs, 0.95)),
            peak_rss_mb: Self.round2(mem.peakRSS),
            resident_mb: Self.round2(mem.resident),
            phys_footprint_mb: Self.round2(mem.physFootprint),
            mlx_peak_mb: Self.round2(Double(snap.peakMemory) / 1_048_576.0),
            mlx_active_mb: Self.round2(Double(snap.activeMemory) / 1_048_576.0),
            mlx_cache_mb: Self.round2(Double(snap.cacheMemory) / 1_048_576.0)
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(
            at: outURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try encoder.encode(rec).write(to: outURL, options: .atomic)
    }

    // MARK: - Helpers

    private static func loadManifest(
        path: String,
        split: String,
        language: String
    ) throws -> [ManifestRow] {
        let text = try String(contentsOfFile: path, encoding: .utf8)
        let decoder = JSONDecoder()
        return try text
            .split(separator: "\n")
            .compactMap { line -> ManifestRow? in
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return nil }
                return try decoder.decode(ManifestRow.self, from: Data(trimmed.utf8))
            }
            .filter { row in
                (split == "all" || row.split == split)
                    && (language == "all" || row.language == language)
            }
    }

    private static func resolveCachedParakeetDir() -> String? {
        let home = FileManager.default.homeDirectoryForCurrentUser
        let snapshotsDir = home.appendingPathComponent(
            ".cache/huggingface/hub/models--mlx-community--parakeet-tdt-0.6b-v3/snapshots"
        )
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshotsDir,
            includingPropertiesForKeys: nil
        ) else {
            return nil
        }
        for entry in entries
        where FileManager.default.fileExists(atPath: entry.appendingPathComponent("model.safetensors").path) {
            return entry.path
        }
        return nil
    }

    private static func loadWAV16kMono(path: String) throws -> [Float] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count >= 44 else {
            throw NSError(domain: "ENG304Bench", code: 1, userInfo: [NSLocalizedDescriptionKey: "WAV too short: \(path)"])
        }
        var offset = 12
        while offset + 8 <= data.count {
            let chunkID = String(data: data[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let chunkSize = Int(data.withUnsafeBytes { raw in
                raw.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self).littleEndian
            })
            let bodyStart = offset + 8
            let bodyEnd = min(data.count, bodyStart + chunkSize)
            if chunkID == "data" {
                let sampleCount = (bodyEnd - bodyStart) / 2
                var samples = [Float](repeating: 0, count: sampleCount)
                data.withUnsafeBytes { raw in
                    for i in 0..<sampleCount {
                        let s = raw.loadUnaligned(fromByteOffset: bodyStart + i * 2, as: Int16.self).littleEndian
                        samples[i] = Float(s) / 32768.0
                    }
                }
                return samples
            }
            offset = bodyStart + chunkSize + (chunkSize % 2)
        }
        throw NSError(domain: "ENG304Bench", code: 2, userInfo: [NSLocalizedDescriptionKey: "No data chunk in WAV: \(path)"])
    }

    private static func loadSlicedWAV16kMono(path: String, seconds: Int) throws -> [Float] {
        let base = try loadWAV16kMono(path: path)
        let target = seconds * 16_000
        guard !base.isEmpty else { return [Float](repeating: 0, count: target) }
        if base.count >= target {
            return Array(base.prefix(target))
        }
        var out: [Float] = []
        out.reserveCapacity(target)
        while out.count < target {
            out.append(contentsOf: base.prefix(target - out.count))
        }
        return out
    }

    private struct ProcessMemorySnapshot {
        let peakRSS: Double
        let resident: Double
        let physFootprint: Double
    }

    private static func processMemoryMB() -> ProcessMemorySnapshot {
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let peakRSSMB = Double(usage.ru_maxrss) / 1_048_576.0

        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        if kr == KERN_SUCCESS {
            return ProcessMemorySnapshot(
                peakRSS: peakRSSMB,
                resident: Double(info.resident_size) / 1_048_576.0,
                physFootprint: Double(info.phys_footprint) / 1_048_576.0
            )
        }
        return ProcessMemorySnapshot(peakRSS: peakRSSMB, resident: 0, physFootprint: 0)
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0 + Double(d.components.attoseconds) / 1e15
    }

    private static func percentile(_ values: [Double], _ p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let idx = p * Double(sorted.count - 1)
        let lo = Int(floor(idx))
        let hi = Int(ceil(idx))
        if lo == hi { return sorted[lo] }
        let frac = idx - Double(lo)
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    private static func round2(_ v: Double) -> Double {
        (v * 100.0).rounded() / 100.0
    }

    // MARK: - C2.2 Biasing Automaton Cache

    func testBiasingAutomatonCacheHitsNormalizesAndIsolatesByVocabAndLRU() {
        let vocabA = [
            "<unk>", "▁cat", "▁dog", "▁bat",
            "▁", "▁c", "▁ca", "▁d", "▁do", "▁b", "▁ba",
            "c", "a", "t", "d", "o", "g", "b",
        ]
        let vocabB = [
            "<unk>", "▁bat", "▁cat", "▁dog",
            "▁", "▁c", "▁ca", "▁d", "▁do", "▁b", "▁ba",
            "c", "a", "t", "d", "o", "g", "b",
        ]
        let tokA1 = Tokenizer(vocabulary: vocabA)
        let tokA2 = Tokenizer(vocabulary: vocabA)
        let tokB = Tokenizer(vocabulary: vocabB)
        let cfg = ParakeetBiasingConfig.frozenProductionC22
        let cache = ParakeetBiasingAutomatonCache(maxEntries: 2)

        // First build misses.
        let first = cache.automaton(hotwords: ["cat", "dog"], tokenizer: tokA1, config: cfg)
        XCTAssertFalse(first.isEmpty)
        XCTAssertEqual(first.phraseCount, 2)
        XCTAssertEqual(cache.missCount, 1)
        XCTAssertEqual(cache.hitCount, 0)
        XCTAssertEqual(cache.count, 1)

        // Identical hotwords with surrounding whitespace / ignored too-short items hit.
        let second = cache.automaton(
            hotwords: ["  cat ", " ", "x", "\tdog\n"],
            tokenizer: tokA2,
            config: cfg
        )
        XCTAssertEqual(cache.missCount, 1)
        XCTAssertEqual(cache.hitCount, 1)
        XCTAssertEqual(second.phraseCount, first.phraseCount)
        XCTAssertEqual(second.allTrieTokenIDs, first.allTrieTokenIDs)
        XCTAssertEqual(second.rootTokenIDs, first.rootTokenIDs)

        // Different vocabulary (different token IDs for the same strings) must NOT collide.
        let otherVocab = cache.automaton(hotwords: ["cat", "dog"], tokenizer: tokB, config: cfg)
        XCTAssertFalse(otherVocab.isEmpty)
        XCTAssertEqual(cache.missCount, 2)
        XCTAssertEqual(cache.hitCount, 1)
        XCTAssertEqual(cache.count, 2)
        XCTAssertNotEqual(otherVocab.allTrieTokenIDs, first.allTrieTokenIDs)

        // LRU eviction: refresh entry 1 (tokA1), then insert entry 3 -> entry 2 (tokB) is evicted.
        _ = cache.automaton(hotwords: ["cat", "dog"], tokenizer: tokA1, config: cfg)
        XCTAssertEqual(cache.hitCount, 2)

        _ = cache.automaton(hotwords: ["bat"], tokenizer: tokA1, config: cfg)
        XCTAssertEqual(cache.missCount, 3)
        XCTAssertEqual(cache.count, 2)

        // Entry 1 (tokA1, ["cat", "dog"]) must still be cached.
        _ = cache.automaton(hotwords: ["cat", "dog"], tokenizer: tokA1, config: cfg)
        XCTAssertEqual(cache.hitCount, 3)

        // Evicted entry 2 (tokB) must miss on re-request.
        _ = cache.automaton(hotwords: ["cat", "dog"], tokenizer: tokB, config: cfg)
        XCTAssertEqual(cache.missCount, 4)

        // Config-field isolation: changing completionLambda, maxHotwords, or
        // includeNaturalCaseVariants must miss cache and build the right automaton.
        let cfgVocab = [
            "<unk>", "▁CATS", "▁Cats", "▁dog",
            "▁", "▁C", "▁CA", "▁CAT", "▁Ca", "▁Cat", "▁d", "▁do",
            "C", "A", "T", "S", "a", "t", "s", "d", "o", "g",
        ]
        let cfgTok = Tokenizer(vocabulary: cfgVocab)
        let cfgCache = ParakeetBiasingAutomatonCache(maxEntries: 8)

        var baseCfg = ParakeetBiasingConfig.frozenProductionC22
        baseCfg.includeNaturalCaseVariants = false
        baseCfg.maxHotwords = 2
        baseCfg.completionLambda = 2.4

        let baseAuto = cfgCache.automaton(hotwords: ["CATS", "dog"], tokenizer: cfgTok, config: baseCfg)
        XCTAssertEqual(cfgCache.missCount, 1)
        XCTAssertEqual(baseAuto.phraseCount, 2)
        XCTAssertEqual(baseAuto.completionLambda, 2.4)

        var lambdaCfg = baseCfg
        lambdaCfg.completionLambda = 1.8
        let lambdaAuto = cfgCache.automaton(hotwords: ["CATS", "dog"], tokenizer: cfgTok, config: lambdaCfg)
        XCTAssertEqual(cfgCache.missCount, 2)
        XCTAssertEqual(lambdaAuto.completionLambda, 1.8)

        var maxHotwordsCfg = baseCfg
        maxHotwordsCfg.maxHotwords = 1
        let maxAuto = cfgCache.automaton(hotwords: ["CATS", "dog"], tokenizer: cfgTok, config: maxHotwordsCfg)
        XCTAssertEqual(cfgCache.missCount, 3)
        XCTAssertEqual(maxAuto.phraseCount, 1)

        var naturalCaseCfg = baseCfg
        naturalCaseCfg.includeNaturalCaseVariants = true
        let naturalAuto = cfgCache.automaton(hotwords: ["CATS", "dog"], tokenizer: cfgTok, config: naturalCaseCfg)
        XCTAssertEqual(cfgCache.missCount, 4)
        XCTAssertEqual(naturalAuto.phraseCount, 3, "Natural case variant 'Cats' must add a 3rd phrase")
    }
}
