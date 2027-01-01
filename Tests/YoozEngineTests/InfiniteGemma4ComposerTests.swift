// InfiniteGemma4ComposerTests.swift
// YoozEngineTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import InfiniteModule
import XCTest

final class InfiniteGemma4ComposerTests: XCTestCase {
    private let composer = Gemma4Composer()

    func testGenerationPromptSuppressesThoughtWhenThinkingIsOff() {
        XCTAssertEqual(composer.generationPrompt(thinking: false), "<|turn>model\n<|channel>thought\n<channel|>")
    }

    func testGenerationPromptLetsModelOpenThoughtWhenThinkingIsOn() {
        XCTAssertEqual(composer.generationPrompt(thinking: true), "<|turn>model\n")
    }

    func testSplitThinkingStripsEmptyChannel() {
        let output = "<|channel>thought\n<channel|>Oslo"
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "")
        XCTAssertEqual(answer, "Oslo")
        XCTAssertFalse(composer.hasUnclosedThinking(output))
    }

    func testSplitThinkingExtractsThoughtsAndPreservesAnswerSpans() {
        let output = "The capital is <|channel>thought\nRecall Norway.\n<channel|>"
            + "<|channel>thought\nCheck the spelling.<channel|>Oslo."
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "Recall Norway.\nCheck the spelling.")
        XCTAssertEqual(answer, "The capital is Oslo.")
        XCTAssertEqual(composer.stableAssistantWrap(answer: answer), "<|turn>model\nThe capital is Oslo.<turn|>\n")
        XCTAssertFalse(composer.hasUnclosedThinking(output))
    }

    func testSplitThinkingQuarantinesIncompleteThought() {
        let output = "<|channel>thought\nRecall Norway."
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "Recall Norway.")
        XCTAssertEqual(answer, "")
        XCTAssertTrue(composer.hasUnclosedThinking(output))
    }

    func testSplitThinkingPreservesUnmarkedAnswer() {
        let output = " Oslo\n"
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "")
        XCTAssertEqual(answer, output)
        XCTAssertFalse(composer.hasUnclosedThinking(output))
    }
}
