// GrammarModuleTests.swift
// GrammarModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// These tests hit the real Rust FFI (YoozTextCleanup.xcframework) and the
// real NLTagger. No mocks, per yooz project policy.

import XCTest
import EngineCore
@testable import GrammarModule

final class GrammarModuleTests: XCTestCase {

    // MARK: - Rule availability

    func testRulesLoadedFromFFI() async {
        let engine = GrammarEngine.shared
        XCTAssertTrue(engine.isAvailable, "Rust FFI failed to load any rules")
        XCTAssertGreaterThan(engine.ruleCount, 1_500, "Expected 1,560+ rules; got \(engine.ruleCount)")
        XCTAssertGreaterThan(engine.simpleRuleCount, 0)
        XCTAssertGreaterThan(engine.posRuleCount, 0)
        XCTAssertFalse(engine.version.isEmpty)
        XCTAssertNotEqual(engine.version, "unavailable")
    }

    // MARK: - Correction behavior

    func testSubjectVerbAgreement() async {
        let engine = GrammarEngine.shared
        let result = await engine.check(
            text: "I are happy and they is sad",
            categories: nil,
            usePOS: true
        )
        XCTAssertNotEqual(result.result, "I are happy and they is sad",
                          "SVA rule did not fire")
        XCTAssertGreaterThan(result.correctionsApplied, 0)
    }

    func testRepeatedWordsRemoved() async {
        let engine = GrammarEngine.shared
        let result = await engine.check(
            text: "we need to to understand this",
            categories: nil,
            usePOS: false
        )
        XCTAssertFalse(result.result.contains("to to"),
                       "programmatic WORD_REPEAT rule should collapse duplicate 'to'")
    }

    func testEmptyTextPassesThrough() async {
        let engine = GrammarEngine.shared
        let result = await engine.check(text: "", categories: nil)
        XCTAssertEqual(result.result, "")
        XCTAssertEqual(result.correctionsApplied, 0)
    }

    func testUnknownCategoryFallsBackToAll() async {
        let engine = GrammarEngine.shared
        let resultNil = await engine.check(
            text: "I are happy",
            categories: nil,
            usePOS: true
        )
        let resultBogus = await engine.check(
            text: "I are happy",
            categories: ["does_not_exist_xyz"],
            usePOS: true
        )
        XCTAssertEqual(resultBogus.result, resultNil.result,
                       "bogus category should degrade to 'all categories'")
    }

    // MARK: - Tier routing

    func testFreeTierHasFewerCategoriesThanPro() async {
        let engine = GrammarEngine.shared
        let freeCats = await engine.categoriesForTier(.free)
        let proCats = await engine.categoriesForTier(.pro)
        XCTAssertLessThan(freeCats.count, proCats.count,
                          "free tier should be a subset")
    }

    func testPremiumTierMatchesPro() async {
        let engine = GrammarEngine.shared
        let pro = await engine.categoriesForTier(.pro)
        let premium = await engine.categoriesForTier(.premium)
        XCTAssertEqual(pro.count, premium.count,
                       "premium == pro at engine layer; LLM fallback lives in TouchUp")
    }

    // MARK: - AIModule conformance

    func testAIModuleName() {
        XCTAssertEqual(GrammarEngine.name, "grammar")
    }

    func testAIModuleIsReadyReflectsAvailability() {
        XCTAssertEqual(GrammarEngine.shared.isReady, GrammarEngine.shared.isAvailable)
    }

    func testHealthCheckReportsRuleCounts() async {
        let health = await GrammarEngine.shared.healthCheck()
        XCTAssertTrue(health.loaded)
        XCTAssertNil(health.error)
        XCTAssertEqual(health.detail["rules_total"], String(GrammarEngine.shared.totalRuleCount))
        XCTAssertEqual(health.detail["library_version"], GrammarEngine.shared.version)
    }

    func testHealthCheckDetailKeysPresent() async {
        let health = await GrammarEngine.shared.healthCheck()
        let expected: Set<String> = ["rules_total", "rules_simple", "rules_pos",
                                     "rules_programmatic", "library_version"]
        XCTAssertEqual(Set(health.detail.keys), expected)
    }

    // MARK: - Regression tests ("the" -> "to" & hyphenated compound preservation)

    func testRealDictationSentencesPreserveTheAndHyphenatedCompounds() async {
        let engine = GrammarEngine.shared
        let s1 = "So my taking is that if we have the four-billing parameters, if we say something and then correct it, it should actually be pretty good in that correction."
        let s2 = "Okay, so it is working, but I don't know if this is the thing that we want or if this is something that we should have."

        for usePOS in [true, false] {
            let r1 = await engine.check(text: s1, categories: nil, usePOS: usePOS)
            XCTAssertTrue(
                r1.result.contains("have the four-billing parameters"),
                "usePOS=\(usePOS) corrupted s1: \(r1.result)"
            )
            XCTAssertFalse(
                r1.result.contains("have to four-billing"),
                "usePOS=\(usePOS) rewrote 'the' to 'to' in s1: \(r1.result)"
            )
            XCTAssertEqual(r1.result, s1, "usePOS=\(usePOS) unexpectedly altered s1")
            XCTAssertEqual(r1.correctionsApplied, 0, "usePOS=\(usePOS) expected 0 corrections for s1")

            let r2 = await engine.check(text: s2, categories: nil, usePOS: usePOS)
            XCTAssertTrue(
                r2.result.contains("is the thing"),
                "usePOS=\(usePOS) corrupted s2: \(r2.result)"
            )
            XCTAssertFalse(
                r2.result.contains("is to thing"),
                "usePOS=\(usePOS) rewrote 'the' to 'to' in s2: \(r2.result)"
            )
            XCTAssertEqual(r2.result, s2, "usePOS=\(usePOS) unexpectedly altered s2")
            XCTAssertEqual(r2.correctionsApplied, 0, "usePOS=\(usePOS) expected 0 corrections for s2")
        }

        for tier in [GrammarEngine.Tier.free, .pro, .premium] {
            let c1 = await engine.correct(s1, tier: tier)
            XCTAssertEqual(c1, s1, "tier=\(tier.rawValue) corrupted s1")
            let c2 = await engine.correct(s2, tier: tier)
            XCTAssertEqual(c2, s2, "tier=\(tier.rawValue) corrupted s2")
        }
    }

    func testArticleFollowedByIngEdOrModalNounNotRewrittenToTo() async {
        let engine = GrammarEngine.shared
        let phrases = [
            "I will see you in the morning.",
            "We discussed this at the meeting.",
            "The building is very tall.",
            "Check the speed of the network.",
            "There is a need for better testing.",
            "We understand the need for accuracy.",
            "The update fixed the issue.",
            "The running water is cold.",
            "The finished product looks great.",
            "That is my thing to handle.",
        ]

        for phrase in phrases {
            for usePOS in [true, false] {
                let res = await engine.check(text: phrase, categories: nil, usePOS: usePOS)
                XCTAssertEqual(
                    res.result,
                    phrase,
                    "usePOS=\(usePOS) unexpectedly altered '\(phrase)' -> '\(res.result)'"
                )
            }
        }
    }

    func testLegitimateGrammarCorrectionsStillWorkBothModes() async {
        let engine = GrammarEngine.shared
        for usePOS in [true, false] {
            let sva = await engine.check(text: "I are happy", categories: nil, usePOS: usePOS)
            XCTAssertEqual(sva.result, "I am happy", "SVA broken for usePOS=\(usePOS)")

            let repeatRes = await engine.check(text: "we need to to understand", categories: nil, usePOS: usePOS)
            XCTAssertEqual(repeatRes.result, "we need to understand", "WORD_REPEAT broken for usePOS=\(usePOS)")

            let numRes = await engine.check(text: "five dollars", categories: ["grammar", "numbers"], usePOS: usePOS)
            XCTAssertEqual(numRes.result, "5 dollars", "NUMBERS broken for usePOS=\(usePOS)")
        }

        // Spaced hyphen ranges must remain spaced (not merged like contiguous compounds).
        let spacedRange = await engine.check(text: "pages 5 - 10", categories: ["grammar", "numbers"], usePOS: true)
        XCTAssertEqual(spacedRange.result, "pages 5–10")
        let spacedRangeSimple = await engine.check(text: "pages 5 - 10", categories: ["grammar", "numbers"], usePOS: false)
        XCTAssertEqual(spacedRangeSimple.result, "pages 5–10")

        // Multi-hyphen compounds and negative numbers must remain intact in both modes.
        let tagger = NLTaggerBridge()
        let stateOfTheArtTokens = tagger.tokenize("This is a state-of-the-art model.").map(\.text)
        XCTAssertTrue(
            stateOfTheArtTokens.contains("state-of-the-art"),
            "Expected multi-hyphen compound merged into a single token; got \(stateOfTheArtTokens)"
        )

        let multiHyphenAll = "We ran an end-to-end benchmark."
        for usePOS in [true, false] {
            let res = await engine.check(text: multiHyphenAll, categories: nil, usePOS: usePOS)
            XCTAssertEqual(res.result, multiHyphenAll, "Multi-hyphen corrupted for usePOS=\(usePOS)")
        }

        let negativeNum = "The temperature dropped to -5 degrees."
        for usePOS in [true, false] {
            let res = await engine.check(text: negativeNum, categories: nil, usePOS: usePOS)
            XCTAssertTrue(
                res.result.contains("-5"),
                "Negative number corrupted for usePOS=\(usePOS): \(res.result)"
            )
        }
    }
}
