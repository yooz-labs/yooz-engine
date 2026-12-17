// SecondPassRescorerTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Darwin
import EngineCore
import Foundation
import MLX
@testable import STTModule
import XCTest
import YoozEngineWire

final class SecondPassRescorerTests: XCTestCase {

    // MARK: - Deterministic Mock Acoustic Scorer

    private final class StubAcousticScorer: SpanAcousticScoring, @unchecked Sendable {
        struct Key: Hashable {
            let original: String
            let candidate: String
        }

        private let scores: [Key: SpanRescoringComparison]
        private let defaultComparison: SpanRescoringComparison?
        private let lock = NSLock()
        private(set) var callCount = 0

        init(
            scores: [Key: SpanRescoringComparison] = [:],
            defaultComparison: SpanRescoringComparison? = nil
        ) {
            self.scores = scores
            self.defaultComparison = defaultComparison
        }

        func scoreSpanCandidate(_ request: SpanScoringRequest) -> SpanRescoringComparison? {
            lock.lock()
            callCount += 1
            lock.unlock()

            let orig = request.originalTokens[request.spanTokenRange]
                .map(\.text)
                .joined()
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .trimmingCharacters(in: .punctuationCharacters)

            if let exact = scores[Key(original: orig, candidate: request.candidateText)] {
                return exact
            }
            return defaultComparison
        }
    }

    private static func makeTokens(from words: [String]) -> [STTModule.AlignedToken] {
        var tokens: [STTModule.AlignedToken] = []
        var t: Float = 0.16
        for (idx, word) in words.enumerated() {
            let piece = (idx == 0) ? word : (" " + word)
            tokens.append(STTModule.AlignedToken(id: 300 + idx, text: piece, start: t, duration: 0.24))
            t += 0.24
        }
        return tokens
    }

    private static func makeComparison(
        origJoint: Float,
        origILM: Float,
        candJoint: Float,
        candILM: Float,
        ilmWeight: Float = 0.35
    ) -> SpanRescoringComparison {
        let orig = SpanAcousticScore(
            jointLogProb: origJoint,
            ilmLogProb: origILM,
            acousticEvidence: origJoint - ilmWeight * origILM,
            tokenCount: 2,
            frameCount: 6
        )
        let cand = SpanAcousticScore(
            jointLogProb: candJoint,
            ilmLogProb: candILM,
            acousticEvidence: candJoint - ilmWeight * candILM,
            tokenCount: 2,
            frameCount: 6
        )
        return SpanRescoringComparison(originalScore: orig, candidateScore: cand)
    }

    // MARK: - 1. Runtime Flag Default OFF

    func testRuntimeFlagDefaultsToFalseAndBypassesRescoring() {
        let defaultCfg = SecondPassRescoringConfig()
        XCTAssertFalse(defaultCfg.secondPassRescoringEnabled)
        XCTAssertFalse(SecondPassRescoringConfig.defaultEnabled)
        XCTAssertFalse(SecondPassRescoringConfig.fromEnvironment([:]).secondPassRescoringEnabled)
        XCTAssertTrue(
            SecondPassRescoringConfig.fromEnvironment(
                ["YOOZ_SECOND_PASS_RESCORING_ENABLED": "1"]
            ).secondPassRescoringEnabled
        )
        XCTAssertFalse(
            SecondPassRescoringConfig.fromEnvironment(
                ["YOOZ_SECOND_PASS_RESCORING_ENABLED": "false"]
            ).secondPassRescoringEnabled
        )

        let tokens = Self.makeTokens(from: ["Upload", "to", "Neymar", "before", "Friday."])
        let scorer = StubAcousticScorer(
            defaultComparison: Self.makeComparison(
                origJoint: -5.0, origILM: -4.0,
                candJoint: -3.0, candILM: -6.0
            )
        )
        let ctx = STTContext(hotwords: ["NEMAR"])

        let result = SecondPassRescorer.rescore(
            tokens: tokens,
            context: ctx,
            scorer: scorer,
            config: defaultCfg
        )

        XCTAssertFalse(result.triggered)
        XCTAssertEqual(result.replacementsApplied, 0)
        XCTAssertEqual(result.candidatesScored, 0)
        XCTAssertEqual(scorer.callCount, 0)
        XCTAssertEqual(result.text, "Upload to Neymar before Friday.")
        XCTAssertEqual(result.tokens, tokens)
    }

    // MARK: - 2. Phonetic Candidate Retrieval

    private struct PhoneticRetrievalCase {
        let utterance: [String]
        let hotword: String
        let expectedSpan: String
    }

    func testPhoneticRetrievalFindsASRCorruptionsAndMultiWordSplits() {
        let cases: [PhoneticRetrievalCase] = [
            .init(utterance: ["Upload", "to", "Neymar", "today."], hotword: "NEMAR", expectedSpan: "Neymar"),
            .init(utterance: ["Route", "via", "cloud", "floor", "now."], hotword: "Cloudflare", expectedSpan: "cloud floor"),
            .init(utterance: ["Use", "light", "LLM", "here."], hotword: "LiteLLM", expectedSpan: "light LLM"),
            .init(utterance: ["Assign", "the", "super", "base", "ticket."], hotword: "Supabase", expectedSpan: "super base"),
            .init(utterance: ["Build", "a", "fast", "API", "service."], hotword: "FastAPI", expectedSpan: "fast API"),
            .init(utterance: ["Query", "click", "house", "shards."], hotword: "ClickHouse", expectedSpan: "click house"),
            .init(utterance: ["Train", "with", "pie", "torch", "models."], hotword: "PyTorch", expectedSpan: "pie torch"),
            .init(utterance: ["Fly", "toward", "Wahaka", "tomorrow."], hotword: "Oaxaca", expectedSpan: "Wahaka"),
            .init(utterance: ["Depart", "from", "Cracow", "soon."], hotword: "Krakow", expectedSpan: "Cracow"),
        ]

        for testCase in cases {
            let tokens = Self.makeTokens(from: testCase.utterance)
            let words = PhoneticIndexer.extractWordSpans(from: tokens)
            let indexer = PhoneticIndexer(hotwords: [testCase.hotword])
            let retrieved = indexer.retrieveCandidates(words: words, minSimilarity: 0.62)

            let retrievedSummary = retrieved.map {
                "\($0.originalSpanText)->\($0.hotword)(\(String(format: "%.2f", $0.phoneticSimilarity)))"
            }
            XCTAssertTrue(
                retrieved.contains(where: {
                    $0.hotword == testCase.hotword && $0.originalSpanText == testCase.expectedSpan
                }),
                "Expected '\(testCase.hotword)' for '\(testCase.expectedSpan)', got: \(retrievedSummary)"
            )
        }
    }

    func testPhoneticRetrievalSkipsUnrelatedHotwordsAndStopwords() {
        let tokens = Self.makeTokens(from: ["Please", "double", "check", "the", "release", "notes", "tonight."])
        let words = PhoneticIndexer.extractWordSpans(from: tokens)
        let indexer = PhoneticIndexer(hotwords: [
            "Kubernetes", "Supabase", "NEMAR", "ClickHouse", "PyTorch", "Oaxaca", "Tbilisi",
        ])
        let retrieved = indexer.retrieveCandidates(words: words, minSimilarity: 0.62)
        XCTAssertTrue(retrieved.isEmpty, "Unrelated hotwords should not trigger: \(retrieved)")
    }

    func testArabicAndPersianPhoneticRetrievalNormalizesScriptVariants() {
        let arTokens = Self.makeTokens(from: ["ارفع", "البيانات", "إلى", "نمار", "اليوم"])
        let arWords = PhoneticIndexer.extractWordSpans(from: arTokens)
        let arIndexer = PhoneticIndexer(hotwords: ["نيمار", "كوبرنيتيس"])
        let arRetrieved = arIndexer.retrieveCandidates(words: arWords, minSimilarity: 0.62)
        XCTAssertTrue(arRetrieved.contains(where: { $0.hotword == "نيمار" && $0.originalSpanText == "نمار" }))
        XCTAssertFalse(arRetrieved.contains(where: { $0.hotword == "كوبرنيتيس" }))
    }

    // MARK: - 3. Strict Positive Acoustic Margin Gate

    func testPhoneticMatchBelowDefaultAcousticFloorNeverReplaces() {
        let tokens = Self.makeTokens(from: ["Upload", "to", "Neymar", "today."])
        let cfg = SecondPassRescoringConfig(secondPassRescoringEnabled: true)
        for margin: Float in [-0.4, 0, 0.1] {
            let scorer = StubAcousticScorer(
                defaultComparison: Self.makeComparison(
                    origJoint: -4.0, origILM: -4.0,
                    candJoint: -4.0 + margin, candILM: -4.0,
                    ilmWeight: cfg.ilmWeight
                )
            )
            let res = SecondPassRescorer.rescore(
                tokens: tokens,
                context: STTContext(hotwords: ["NEMAR"]),
                scorer: scorer,
                config: cfg
            )

            XCTAssertTrue(res.triggered)
            XCTAssertEqual(res.candidatesScored, 1)
            XCTAssertEqual(res.replacementsApplied, 0)
            XCTAssertEqual(res.text, "Upload to Neymar today.")
            XCTAssertEqual(res.decisions.first?.outcome, .rejectedInsufficientAcousticMargin)
            XCTAssertEqual(res.decisions.first?.acousticMargin ?? .nan, margin, accuracy: 0.001)
        }
    }

    func testAlreadyExactHotwordSpanIsNotOverwrittenByCompetingHotword() {
        let tokens = Self.makeTokens(from: ["Ask", "Jason", "about", "JSON", "today."])
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            minPhoneticSimilarity: 0.62,
            minAcousticMargin: 0.15
        )
        let optimisticScorer = StubAcousticScorer(
            defaultComparison: Self.makeComparison(
                origJoint: -5.0, origILM: -3.0,
                candJoint: -2.0, candILM: -6.0
            )
        )
        let res = SecondPassRescorer.rescore(
            tokens: tokens,
            context: STTContext(hotwords: ["Jason", "JSON", "Jayson"]),
            scorer: optimisticScorer,
            config: cfg
        )
        XCTAssertFalse(res.triggered)
        XCTAssertEqual(res.replacementsApplied, 0)
        XCTAssertEqual(optimisticScorer.callCount, 0)
        XCTAssertEqual(res.text, "Ask Jason about JSON today.")
    }

    func testPositiveAcousticMarginReplacesSpanPreservingPunctuation() {
        let tokens = Self.makeTokens(from: ["Upload", "to", "Neymar.", "Then", "use", "cloud", "floor,"])
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            minPhoneticSimilarity: 0.62,
            minAcousticMargin: 0.15,
            ilmWeight: 0.35
        )
        let scorer = StubAcousticScorer(
            scores: [
                .init(original: "Neymar", candidate: "NEMAR"): Self.makeComparison(
                    origJoint: -5.0, origILM: -3.0,
                    candJoint: -4.2, candILM: -6.0,
                    ilmWeight: 0.35
                ),
                .init(original: "cloud floor", candidate: "Cloudflare"): Self.makeComparison(
                    origJoint: -6.5, origILM: -3.5,
                    candJoint: -5.5, candILM: -6.5,
                    ilmWeight: 0.35
                ),
            ]
        )

        let res = SecondPassRescorer.rescore(
            tokens: tokens,
            context: STTContext(hotwords: ["NEMAR", "Cloudflare"]),
            scorer: scorer,
            config: cfg
        )

        XCTAssertTrue(res.triggered)
        XCTAssertEqual(res.replacementsApplied, 2)
        XCTAssertEqual(res.text, "Upload to NEMAR. Then use Cloudflare,")
    }

    func testExcessiveJointDropIsRejectedEvenIfILMSubtractionLooksPositive() {
        let tokens = Self.makeTokens(from: ["Upload", "to", "Neymar", "today."])
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            minPhoneticSimilarity: 0.62,
            minAcousticMargin: 0.15,
            ilmWeight: 0.50,
            maxJointLogProbDrop: 3.0
        )
        // Candidate joint is -12 vs orig -4 (drop = -8.0 < -3.0) even though
        // tiny ILM (-30 vs -4) would make ILM-subtracted acoustic margin positive (+5.0).
        let scorer = StubAcousticScorer(
            scores: [
                .init(original: "Neymar", candidate: "NEMAR"): Self.makeComparison(
                    origJoint: -4.0, origILM: -4.0,
                    candJoint: -12.0, candILM: -30.0,
                    ilmWeight: 0.50
                ),
            ]
        )

        let res = SecondPassRescorer.rescore(
            tokens: tokens,
            context: STTContext(hotwords: ["NEMAR"]),
            scorer: scorer,
            config: cfg
        )

        XCTAssertTrue(res.triggered)
        XCTAssertEqual(res.replacementsApplied, 0)
        XCTAssertEqual(res.decisions.first?.outcome, .rejectedExcessiveJointDrop)
    }

    // MARK: - 4. Zero Unsupported Isolated Common-Word Homophone Flips

    func testZeroUnsupportedIsolatedCommonWordHomophoneFlips() {
        let isolatedPairs: [(original: String, hotword: String)] = [
            ("main", "Maine"),
            ("Maine", "main"),
            ("there", "their"),
            ("their", "there"),
            ("here", "hear"),
            ("hear", "here"),
            ("right", "write"),
            ("write", "right"),
            ("new", "knew"),
            ("wait", "weight"),
            ("week", "weak"),
            ("plain", "plane"),
            ("peace", "piece"),
            ("wood", "would"),
            ("weather", "whether"),
            ("queen", "Qwen"),
            ("sun", "son"),
            ("site", "sight"),
            ("role", "roll"),
            ("pair", "pear"),
        ]

        let cfg = SecondPassRescoringConfig(secondPassRescoringEnabled: true)
        // Even with an artificially optimistic scorer, isolated common-word
        // homophones MUST NEVER flip (0 unsupported isolated homophone flips).
        let optimisticScorer = StubAcousticScorer(
            defaultComparison: Self.makeComparison(
                origJoint: -5.0, origILM: -3.0,
                candJoint: -2.0, candILM: -8.0
            )
        )

        var totalFlips = 0
        for pair in isolatedPairs {
            let tokens = Self.makeTokens(from: [pair.original])
            let res = SecondPassRescorer.rescore(
                tokens: tokens,
                context: STTContext(hotwords: [pair.hotword]),
                scorer: optimisticScorer,
                config: cfg
            )
            totalFlips += res.replacementsApplied
            XCTAssertEqual(
                res.text,
                pair.original,
                "Isolated homophone '\(pair.original)' must never flip to '\(pair.hotword)'"
            )
            XCTAssertEqual(res.replacementsApplied, 0)
            let requiresVeto = ["main", "maine", "there", "their"].contains(pair.original.lowercased())
            if requiresVeto || res.triggered {
                XCTAssertTrue(res.triggered, "Expected retrieval for \(pair.original) → \(pair.hotword)")
                XCTAssertGreaterThanOrEqual(res.blockedHomophoneFlips, 1)
                XCTAssertTrue(res.decisions.allSatisfy { $0.outcome == .blockedIsolatedHomophone })
            }
        }
        XCTAssertEqual(totalFlips, 0, "Expected 0 unsupported isolated homophone flips")
        XCTAssertEqual(optimisticScorer.callCount, 0, "Isolated homophones should block before GPU scoring")
    }

    private struct SentenceHomophoneCase {
        let words: [String]
        let hotword: String
        let expected: String
    }

    func testInSentenceCommonWordHomophoneTrapsDoNotFlipWithoutStrongJointMargin() {
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            minPhoneticSimilarity: 0.62,
            minAcousticMargin: 0.15,
            ilmWeight: 0.35,
            homophoneJointMargin: 0.50
        )
        // Realistic transducer scores: raw joint prefers ordinary "main"/"there"/"queen"
        // (jointMargin <= 0), even if ILM subtraction gives a slight positive acousticMargin.
        let realisticScorer = StubAcousticScorer(
            defaultComparison: Self.makeComparison(
                origJoint: -3.0, origILM: -2.0,
                candJoint: -3.4, candILM: -6.0,
                ilmWeight: 0.35
            )
        )

        let sentenceCases: [SentenceHomophoneCase] = [
            .init(words: ["Merge", "the", "main", "branch", "carefully."], hotword: "Maine", expected: "Merge the main branch carefully."),
            .init(words: ["Leave", "the", "package", "over", "there."], hotword: "their", expected: "Leave the package over there."),
            .init(words: ["The", "chess", "queen", "controls", "midgame."], hotword: "Qwen", expected: "The chess queen controls midgame."),
        ]

        for testCase in sentenceCases {
            let tokens = Self.makeTokens(from: testCase.words)
            let res = SecondPassRescorer.rescore(
                tokens: tokens,
                context: STTContext(hotwords: [testCase.hotword]),
                scorer: realisticScorer,
                config: cfg
            )
            XCTAssertEqual(res.text, testCase.expected)
            XCTAssertEqual(res.replacementsApplied, 0)
            XCTAssertGreaterThanOrEqual(res.blockedHomophoneFlips, 1)
        }
    }

    // MARK: - 5. Silence Guard, Overlap Resolution, and Privacy Redaction

    func testSilentAudioSuppressesRescoringCompletely() {
        let tokens = Self.makeTokens(from: ["Neymar"])
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            silenceRMSThreshold: 1e-4
        )
        let scorer = StubAcousticScorer(
            defaultComparison: Self.makeComparison(
                origJoint: -5.0, origILM: -3.0,
                candJoint: -2.0, candILM: -6.0
            )
        )
        let res = SecondPassRescorer.rescore(
            tokens: tokens,
            context: STTContext(hotwords: ["NEMAR"]),
            scorer: scorer,
            config: cfg,
            audioRMS: 0.0
        )
        XCTAssertTrue(res.suppressedForSilence)
        XCTAssertFalse(res.triggered)
        XCTAssertEqual(res.replacementsApplied, 0)
        XCTAssertEqual(scorer.callCount, 0)
    }

    func testOverlappingCandidatesResolveToHighestAcousticMargin() {
        let tokens = Self.makeTokens(from: ["Run", "cloud", "flare", "workers."])
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            minPhoneticSimilarity: 0.55,
            minAcousticMargin: 0.10,
            ilmWeight: 0.0
        )
        let scorer = StubAcousticScorer(
            scores: [
                .init(original: "cloud flare", candidate: "Cloudflare"): Self.makeComparison(
                    origJoint: -6.0, origILM: -4.0,
                    candJoint: -4.0, candILM: -4.0,
                    ilmWeight: 0.0
                ),
                .init(original: "flare", candidate: "Flair"): Self.makeComparison(
                    origJoint: -4.0, origILM: -4.0,
                    candJoint: -3.5, candILM: -4.0,
                    ilmWeight: 0.0
                ),
            ]
        )

        let res = SecondPassRescorer.rescore(
            tokens: tokens,
            context: STTContext(hotwords: ["Cloudflare", "Flair"]),
            scorer: scorer,
            config: cfg
        )

        XCTAssertEqual(res.text, "Run Cloudflare workers.")
        XCTAssertEqual(res.replacementsApplied, 1)
        XCTAssertTrue(res.decisions.contains(where: { $0.outcome == .rejectedOverlapConflict }))
    }

    func testDecisionAndResultDescriptionsRedactRawTermsAndTranscripts() {
        let secretHotword = "SecretProjectXyz"
        let secretTranscriptWord = "SecretProjecktXyz"
        let tokens = Self.makeTokens(from: ["Check", secretTranscriptWord])
        let cfg = SecondPassRescoringConfig(
            secondPassRescoringEnabled: true,
            minPhoneticSimilarity: 0.60,
            minAcousticMargin: 0.10,
            ilmWeight: 0.0
        )
        let scorer = StubAcousticScorer(
            defaultComparison: Self.makeComparison(
                origJoint: -5.0, origILM: -4.0,
                candJoint: -3.0, candILM: -4.0,
                ilmWeight: 0.0
            )
        )
        let res = SecondPassRescorer.rescore(
            tokens: tokens,
            context: STTContext(hotwords: [secretHotword]),
            scorer: scorer,
            config: cfg
        )

        let combinedLogs = String(describing: res)
            + " " + String(reflecting: res)
            + " " + res.decisions.map { String(describing: $0) + " " + String(reflecting: $0) }.joined(separator: " ")

        XCTAssertFalse(combinedLogs.contains(secretHotword), "Result/decision logs must redact hotwords")
        XCTAssertFalse(combinedLogs.contains(secretTranscriptWord), "Result/decision logs must redact transcript text")

        var mirrorDump = ""
        for child in Mirror(reflecting: res).children {
            mirrorDump += "\(child.label ?? ""):\(child.value) "
        }
        XCTAssertFalse(mirrorDump.contains(secretHotword))
        XCTAssertFalse(mirrorDump.contains(secretTranscriptWord))
    }

    // MARK: - 6. SentencePiece BPE Encoder & Forward DP Correctness

    func testSentencePieceVocabularyEncoderMergesInPriorityOrder() {
        let vocab = [
            "<unk>", "<|en|>", "▁Cloud", "flare", "▁C", "loud",
            "C", "l", "o", "u", "d", "f", "a", "r", "e", "▁",
        ]
        let encoder = SentencePieceVocabularyEncoder(vocabulary: vocab)
        let ids = encoder.encode("Cloudflare", prependWordStart: true)
        XCTAssertEqual(ids, [2, 3])
    }

    func testTransducerForwardDPExactTDTAndRNNTProbabilities() {
        // 1-frame, 1-label RNNT: path (0,0) -label-> (0,1) -blank-> (1,1).
        // logP = labelLP[0,0] + blankLP[0,1] = (-0.5) + (-0.2) = -0.7
        let rnntLP = TransducerForwardDP.forwardLogLikelihood(
            TransducerForwardDP.Lattice(
                blankLogProbs: [-1.0, -0.2],
                labelLogProbs: [-0.5],
                durationLogProbs: nil,
                durations: [],
                frameCount: 1,
                labelCount: 1
            )
        )
        XCTAssertEqual(rnntLP, -0.7, accuracy: 1e-5)

        // 1-frame, 1-label TDT with durations [0, 1], uniform log(0.5) duration probs:
        // Path A (d=0 emit then d=1 blank): label(-0.5) + dur0 + blank(-0.2) + dur1
        // Path B (d=1 emit directly to (1,1)): label(-0.5) + dur1
        let logHalf = logf(0.5)
        let tdtLP = TransducerForwardDP.forwardLogLikelihood(
            TransducerForwardDP.Lattice(
                blankLogProbs: [-1.0, -0.2],
                labelLogProbs: [-0.5],
                durationLogProbs: [logHalf, logHalf, logHalf, logHalf],
                durations: [0, 1],
                frameCount: 1,
                labelCount: 1
            )
        )
        let pathA = -0.5 + logHalf + -0.2 + logHalf
        let pathB = -0.5 + logHalf
        let expected = logf(expf(pathA) + expf(pathB))
        XCTAssertEqual(tdtLP, expected, accuracy: 1e-5)
    }

    // MARK: - 7. Env-Gated Live Corpus & RSS Benchmark Runners (ENG-303)

    private struct ManifestCondition: Decodable {
        let hotwords: [String]
        let domain_hint: String?
    }

    private struct ManifestRow: Decodable {
        let utterance_id: String
        let split: String
        let language: String
        let audio_path: String
        let reference_text: String
        let is_empty_audio: Bool
        let category: String?
        let conditions: [String: ManifestCondition]
    }

    private struct BenchPredictionRow: Encodable {
        let utterance_id: String
        let split: String
        let language: String
        let condition: String
        let system: String
        let hypothesis_text: String
        let latency_ms: Double
        let first_pass_latency_ms: Double
        let scorer_setup_latency_ms: Double
        let rescoring_latency_ms: Double
        let triggered: Bool
        let suppressed_for_silence: Bool
        let candidate_spans_evaluated: Int
        let candidates_scored: Int
        let replacements_applied: Int
        let blocked_homophone_flips: Int
        let decision_summary: [DecisionTelemetry]
    }

    private struct DecisionTelemetry: Encodable {
        let word_start: Int
        let word_end: Int
        let phonetic_similarity: Double
        let acoustic_margin: Float?
        let joint_margin: Float?
        let original_joint_log_prob: Float?
        let original_ilm_log_prob: Float?
        let candidate_joint_log_prob: Float?
        let candidate_ilm_log_prob: Float?
        let outcome: String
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
        let rescoring_p50_ms: Double
        let rescoring_p95_ms: Double
        let triggered_rate: Double
        let peak_rss_mb: Double
        let resident_mb: Double
        let phys_footprint_mb: Double
        let mlx_peak_mb: Double
        let mlx_active_mb: Double
        let mlx_cache_mb: Double
    }

    /// Env-gated live corpus runner for Track C0 shootout on `yooz-context-bench-v1`.
    ///
    /// Skips immediately during normal `swift test`.
    /// Invoke under `python3 ~/.gpu/gpuq.py run ... -- env`:
    ///   YOOZ_ENG303_BENCH_MODE=corpus \
    ///   YOOZ_ENG303_BENCH_SPLIT=dev \
    ///   YOOZ_ENG303_BENCH_OUT=/path/to/preds.jsonl \
    ///   swift test -c release --filter SecondPassRescorerTests/testRunENG303ContextBenchShootout
    func testRunENG303ContextBenchShootout() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["YOOZ_ENG303_BENCH_MODE"] == "corpus" else {
            throw XCTSkip("Set YOOZ_ENG303_BENCH_MODE=corpus to run ENG-303 live corpus benchmark")
        }
        guard let outPath = env["YOOZ_ENG303_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG303_BENCH_OUT must be set")
            return
        }

        let manifestPath = env["YOOZ_ENG303_MANIFEST"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl"
        let splitFilter = env["YOOZ_ENG303_BENCH_SPLIT"] ?? "dev"
        let backend = env["YOOZ_ENG303_BACKEND"] ?? "parakeet"
        let defaultLang: String = switch backend {
        case "fastconformer_ar": "ar"
        case "fastconformer_fa": "fa"
        default: "en"
        }
        let langFilter = env["YOOZ_ENG303_BENCH_LANG"] ?? defaultLang

        var c0Config = SecondPassRescoringConfig.fromEnvironment(env)
        c0Config.secondPassRescoringEnabled = true

        let manifestText = try String(contentsOfFile: manifestPath, encoding: .utf8)
        let decoder = JSONDecoder()
        let rows: [ManifestRow] = try manifestText
            .split(separator: "\n")
            .compactMap { line -> ManifestRow? in
                let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { return nil }
                return try decoder.decode(ManifestRow.self, from: Data(trimmed.utf8))
            }
            .filter { row in
                (splitFilter == "all" || row.split == splitFilter)
                    && (langFilter == "all" || row.language == langFilter)
            }

        XCTAssertFalse(rows.isEmpty, "No manifest rows matched split=\(splitFilter) lang=\(langFilter)")

        enum LoadedBackend {
            case parakeet(ParakeetModel)
            case fastConformer(FastConformerModel)
        }

        let loadedBackend: LoadedBackend
        let baseSystemName: String
        let c0SystemName: String
        switch backend {
        case "fastconformer_ar":
            let dir = env["YOOZ_ENG303_FASTCONFORMER_DIR"] ?? "/Volumes/S1/yooz/stt-models/fastconformer-ar"
            let fc = try FastConformerModel.fromDirectory(URL(fileURLWithPath: dir), dtype: .bfloat16)
            _ = fc.transcribe([Float](repeating: 0, count: 16_000))
            loadedBackend = .fastConformer(fc)
            baseSystemName = "fastconformer_ar_unbiased"
            c0SystemName = "fastconformer_ar_c0"
        case "fastconformer_fa":
            let dir = env["YOOZ_ENG303_FASTCONFORMER_DIR"] ?? "/Volumes/S1/yooz/stt-models/fastconformer-fa"
            let fc = try FastConformerModel.fromDirectory(URL(fileURLWithPath: dir), dtype: .bfloat16)
            _ = fc.transcribe([Float](repeating: 0, count: 16_000))
            loadedBackend = .fastConformer(fc)
            baseSystemName = "fastconformer_fa_unbiased"
            c0SystemName = "fastconformer_fa_c0"
        default:
            let parakeetDir = env["YOOZ_ENG303_PARAKEET_DIR"] ?? Self.resolveCachedParakeetDir()
            guard let parakeetDir else {
                XCTFail("Could not locate cached parakeet-tdt-0.6b-v3 snapshot")
                return
            }
            let pk = try ParakeetModel.fromDirectory(URL(fileURLWithPath: parakeetDir), dtype: .bfloat16)
            // Warm up MLX Metal shaders once before timing.
            _ = pk.transcribe([Float](repeating: 0, count: 16_000))
            loadedBackend = .parakeet(pk)
            baseSystemName = "parakeet_unbiased"
            c0SystemName = "parakeet_c0"
        }

        let conditionOrder = ["empty", "true_context", "realistic_retrieved", "adversarial_distractor"]
        let encoder = JSONEncoder()
        var outputLines: [String] = []
        outputLines.reserveCapacity(rows.count * conditionOrder.count * 2)

        for row in rows {
            let pcm = try Self.loadWAV16kMono(path: row.audio_path)

            // Encode + first-pass decode ONCE per utterance; reuse exact
            // encoder features across conditions (identical to PTT single-encode).
            let t0 = ContinuousClock.now
            let tokens: [STTModule.AlignedToken]
            let makeScorer: () -> ParakeetTDTSpanScorer
            switch loadedBackend {
            case .parakeet(let model):
                let preprocessor = AudioPreprocessor(config: model.config.preprocessor)
                let mel = preprocessor.logMelSpectrogram(MLXArray(pcm))
                let (features, lengths) = model.encoder(mel)
                eval(features, lengths)
                let totalFrames = Int(lengths[0].item(Int32.self))
                tokens = model.tdtDecode(features: features, length: totalFrames)
                makeScorer = {
                    ParakeetTDTSpanScorer(model: model, encoderFeatures: features, totalFrames: totalFrames)
                }
            case .fastConformer(let model):
                let preprocessor = AudioPreprocessor(config: model.config.preprocessor)
                let mel = preprocessor.logMelSpectrogram(MLXArray(pcm))
                let (features, lengths) = model.encoder(mel)
                eval(features, lengths)
                let totalFrames = Int(lengths[0].item(Int32.self))
                tokens = model.rnntDecode(features: features, length: totalFrames)
                makeScorer = {
                    ParakeetTDTSpanScorer(model: model, encoderFeatures: features, totalFrames: totalFrames)
                }
            }
            let firstPassText = STTModule.TranscriptionResult(tokens: tokens).text
            let firstPassMs = Self.elapsedMs(since: t0)

            for condName in conditionOrder {
                guard let cond = row.conditions[condName] else { continue }
                // Unbiased baseline record
                let baseRecord = BenchPredictionRow(
                    utterance_id: row.utterance_id,
                    split: row.split,
                    language: row.language,
                    condition: condName,
                    system: baseSystemName,
                    hypothesis_text: firstPassText,
                    latency_ms: firstPassMs,
                    first_pass_latency_ms: firstPassMs,
                    scorer_setup_latency_ms: 0.0,
                    rescoring_latency_ms: 0.0,
                    triggered: false,
                    suppressed_for_silence: false,
                    candidate_spans_evaluated: 0,
                    candidates_scored: 0,
                    replacements_applied: 0,
                    blocked_homophone_flips: 0,
                    decision_summary: []
                )
                outputLines.append(String(bytes: try encoder.encode(baseRecord), encoding: .utf8) ?? "")

                // Offline batch timing charges each condition for a fresh scorer and its own caches.
                let c0Start = ContinuousClock.now
                let sttCtx = STTContext(
                    hotwords: cond.hotwords.isEmpty ? nil : cond.hotwords,
                    domainHint: cond.domain_hint
                )
                let rms = SecondPassRescorer.audioRMS(pcm)
                let setupStart = ContinuousClock.now
                let scorer = makeScorer()
                let scorerSetupMs = Self.elapsedMs(since: setupStart)
                let c0Res = SecondPassRescorer.rescore(
                    tokens: tokens,
                    context: sttCtx,
                    scorer: scorer,
                    config: c0Config,
                    audioRMS: rms
                )
                let c0Ms = Self.elapsedMs(since: c0Start)
                let decisions = c0Res.decisions.map { d in
                    DecisionTelemetry(
                        word_start: d.wordRange.lowerBound,
                        word_end: d.wordRange.upperBound,
                        phonetic_similarity: d.phoneticSimilarity,
                        acoustic_margin: d.acousticMargin,
                        joint_margin: d.jointMargin,
                        original_joint_log_prob: d.originalJointLogProb,
                        original_ilm_log_prob: d.originalILMLogProb,
                        candidate_joint_log_prob: d.candidateJointLogProb,
                        candidate_ilm_log_prob: d.candidateILMLogProb,
                        outcome: d.outcome.rawValue
                    )
                }
                let c0Record = BenchPredictionRow(
                    utterance_id: row.utterance_id,
                    split: row.split,
                    language: row.language,
                    condition: condName,
                    system: c0SystemName,
                    hypothesis_text: c0Res.text,
                    latency_ms: firstPassMs + c0Ms,
                    first_pass_latency_ms: firstPassMs,
                    scorer_setup_latency_ms: scorerSetupMs,
                    rescoring_latency_ms: c0Res.rescoringLatencyMs,
                    triggered: c0Res.triggered,
                    suppressed_for_silence: c0Res.suppressedForSilence,
                    candidate_spans_evaluated: c0Res.candidateSpansEvaluated,
                    candidates_scored: c0Res.candidatesScored,
                    replacements_applied: c0Res.replacementsApplied,
                    blocked_homophone_flips: c0Res.blockedHomophoneFlips,
                    decision_summary: decisions
                )
                outputLines.append(String(bytes: try encoder.encode(c0Record), encoding: .utf8) ?? "")
            }
        }

        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(
            at: outURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try (outputLines.joined(separator: "\n") + "\n").write(to: outURL, atomically: true, encoding: .utf8)
    }

    /// Env-gated isolated single-process Release RSS & warm latency probe
    /// comparing unbiased Parakeet vs Track C0 enabled on 5s/15s clips.
    func testRunENG303RSSProbe() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["YOOZ_ENG303_BENCH_MODE"] == "rss_probe" else {
            throw XCTSkip("Set YOOZ_ENG303_BENCH_MODE=rss_probe to run ENG-303 RSS probe")
        }
        guard let outPath = env["YOOZ_ENG303_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG303_BENCH_OUT must be set")
            return
        }
        let probeMode = env["YOOZ_ENG303_RSS_VARIANT"] ?? "c0_enabled"
        let clipSec = Int(env["YOOZ_ENG303_CLIP_SEC"] ?? "5") ?? 5
        let warmTrials = Int(env["YOOZ_ENG303_WARM_RUNS"] ?? "7") ?? 7
        guard let parakeetDir = env["YOOZ_ENG303_PARAKEET_DIR"] ?? Self.resolveCachedParakeetDir() else {
            XCTFail("Could not locate cached parakeet-tdt-0.6b-v3 snapshot")
            return
        }

        let wavPath = env["YOOZ_ENG303_WAV_PATH"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/audio/dev/dev_cf_en_001.wav"
        let pcm = try Self.loadSlicedWAV16kMono(path: wavPath, seconds: clipSec)

        var cfg = SecondPassRescoringConfig.fromEnvironment(env)
        cfg.secondPassRescoringEnabled = (probeMode == "c0_enabled")

        let ctx = STTContext(
            hotwords: ["NEMAR", "Neymar", "NMR", "Nadia", "Kubernetes", "Priya"],
            domainHint: "neuroscience"
        )

        Memory.peakMemory = 0
        let loadStart = ContinuousClock.now
        let model = try ParakeetModel.fromDirectory(URL(fileURLWithPath: parakeetDir), dtype: .bfloat16)
        let loadMs = Self.elapsedMs(since: loadStart)

        // Cold/JIT warmup pass
        _ = SecondPassRescorer.transcribeAndRescore(samples: pcm, model: model, context: ctx, config: cfg)

        var warmTotalMs: [Double] = []
        var rescoreMs: [Double] = []
        var triggeredCount = 0

        for _ in 0..<warmTrials {
            let t0 = ContinuousClock.now
            let out = SecondPassRescorer.transcribeAndRescore(
                samples: pcm,
                model: model,
                context: ctx,
                config: cfg
            )
            warmTotalMs.append(Self.elapsedMs(since: t0))
            rescoreMs.append(out.rescored.rescoringLatencyMs)
            if out.rescored.triggered { triggeredCount += 1 }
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
            rescoring_p50_ms: Self.round2(Self.percentile(rescoreMs, 0.50)),
            rescoring_p95_ms: Self.round2(Self.percentile(rescoreMs, 0.95)),
            triggered_rate: Double(triggeredCount) / Double(max(1, warmTrials)),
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

    // MARK: - Benchmark Support Helpers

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
            throw NSError(domain: "ENG303Bench", code: 1, userInfo: [NSLocalizedDescriptionKey: "WAV too short: \(path)"])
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
        throw NSError(domain: "ENG303Bench", code: 2, userInfo: [NSLocalizedDescriptionKey: "No data chunk in WAV: \(path)"])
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
            let remain = target - out.count
            out.append(contentsOf: base.prefix(remain))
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
            let physMB = Double(info.phys_footprint) / 1_048_576.0
            let resMB = Double(info.resident_size) / 1_048_576.0
            return ProcessMemorySnapshot(peakRSS: peakRSSMB, resident: resMB, physFootprint: physMB)
        }
        return ProcessMemorySnapshot(peakRSS: peakRSSMB, resident: 0, physFootprint: 0)
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0
            + Double(d.components.attoseconds) / 1e15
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
}
