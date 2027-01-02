// InfiniteGemma4ComposerTests.swift
// InfiniteModuleTests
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

    func testDisabledThinkingPromptMatchesEachModelTemplate() {
        let modelOpen = "<|turn>model\n"
        let withEmptyThought = modelOpen + "<|channel>thought\n<channel|>"

        XCTAssertEqual(InfiniteModelSelection.gemma4E4B1M.turnComposer.generationPrompt(thinking: false), modelOpen)
        for model in [InfiniteModelSelection.gemma4_12B1M, .gemma4_26B_A4B1M] {
            XCTAssertEqual(model.turnComposer.generationPrompt(thinking: false), withEmptyThought, model.rawValue)
        }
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

    func testSplitThinkingPreservesAnswerBetweenClosedAndUnclosedThoughts() {
        let output = "<|channel>thought\na<channel|>b<|channel>thought\nc"
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "a\nc")
        XCTAssertEqual(answer, "b")
        XCTAssertTrue(composer.hasUnclosedThinking(output))
    }

    func testSplitThinkingPreservesAnswerPrefixBeforeUnclosedThought() {
        let output = "prefix <|channel>thought\npartial"
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "partial")
        XCTAssertEqual(answer, "prefix ")
        XCTAssertTrue(composer.hasUnclosedThinking(output))
    }

    func testSplitThinkingStripsWhitespaceOnlyThought() {
        let output = "<|channel>thought\n  \n<channel|>Oslo"
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "")
        XCTAssertEqual(answer, "Oslo")
        XCTAssertFalse(composer.hasUnclosedThinking(output))
    }

    func testSplitThinkingPreservesUnmarkedAnswer() {
        let output = " Oslo\n"
        let (reasoning, answer) = composer.splitThinking(output)
        XCTAssertEqual(reasoning, "")
        XCTAssertEqual(answer, output)
        XCTAssertFalse(composer.hasUnclosedThinking(output))
    }
}
