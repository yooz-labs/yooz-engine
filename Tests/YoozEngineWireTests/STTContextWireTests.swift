// STTContextWireTests.swift
// YoozEngineWireTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import XCTest
@testable import YoozEngineWire

/// Wire serialization, backward compatibility, nil-omission, validation, and
/// zero-logging redaction tests for `STTContext`, stream start/reset payloads,
/// `BatchSTTRequest.context`, and `TouchUpRequest.contextScenario` (engine#320).
final class STTContextWireTests: XCTestCase {
    private func jsonObject(from data: Data) throws -> [String: Any] {
        let obj = try JSONSerialization.jsonObject(with: data)
        return try XCTUnwrap(obj as? [String: Any])
    }

    // MARK: - STTContext round-trip & nil-omission

    func testSTTContextRoundTripPopulated() throws {
        let ctx = STTContext(
            hotwords: ["YoozWhisper", "MLXLMCommon"],
            domainHint: "code_editor",
            sessionGeneration: 42
        )
        let data = try JSONEncoder().encode(ctx)
        let decoded = try JSONDecoder().decode(STTContext.self, from: data)
        XCTAssertEqual(decoded, ctx)
    }

    func testSTTContextOmitsNilFieldsOnEncode() throws {
        let empty = STTContext()
        let emptyJSON = try jsonObject(from: JSONEncoder().encode(empty))
        XCTAssertTrue(emptyJSON.isEmpty, "All-nil STTContext must encode to {}, got: \(emptyJSON)")

        let partial = STTContext(hotwords: nil, domainHint: "terminal", sessionGeneration: nil)
        let partialJSON = try jsonObject(from: JSONEncoder().encode(partial))
        XCTAssertEqual(Set(partialJSON.keys), ["domainHint"])
        XCTAssertNil(partialJSON["hotwords"])
        XCTAssertNil(partialJSON["sessionGeneration"])
    }

    func testSTTContextDecodesEmptyObject() throws {
        let decoded = try JSONDecoder().decode(STTContext.self, from: Data("{}".utf8))
        XCTAssertEqual(decoded, STTContext(hotwords: nil, domainHint: nil, sessionGeneration: nil))
    }

    // MARK: - STTContext validation helper

    func testSTTContextValidatedCapsTermsAndLength() {
        let overlong = String(repeating: "a", count: 60)
        let manyTerms = (0 ..< 75).map { idx in idx == 0 ? "  \(overlong)  " : "term-\(idx)" }
        let raw = STTContext(
            hotwords: ["", "   ", "\n"] + manyTerms,
            domainHint: "code_editor",
            sessionGeneration: 7
        )

        let validated = raw.validated()
        XCTAssertEqual(validated.domainHint, "code_editor")
        XCTAssertEqual(validated.sessionGeneration, 7)

        let terms = validated.hotwords ?? []
        XCTAssertEqual(terms.count, STTContext.maxHotwords)
        XCTAssertEqual(terms.first?.count, STTContext.maxHotwordLength)
        XCTAssertEqual(terms.first, String(repeating: "a", count: 40))
        XCTAssertEqual(terms[1], "term-1")
        XCTAssertEqual(terms.last, "term-49")
    }

    func testSTTContextValidatedDropsAllWhitespaceToNil() {
        let raw = STTContext(hotwords: ["", "   ", "\t\n"], domainHint: nil, sessionGeneration: 1)
        let validated = raw.validated()
        XCTAssertNil(validated.hotwords)
        XCTAssertEqual(validated.sessionGeneration, 1)
    }

    // MARK: - STTContext zero-logging redaction

    func testSTTContextRedactsVocabularyInDescriptionAndDebugDescription() {
        let secretHotwords = ["SuperSecretClientName", "ProjectPhoenix", "InternalCodename99"]
        let secretDomain = "private_domain_hint"
        let ctx = STTContext(
            hotwords: secretHotwords,
            domainHint: secretDomain,
            sessionGeneration: 12
        )

        let outputs = [
            ctx.description,
            ctx.debugDescription,
            String(describing: ctx),
            String(reflecting: ctx),
        ]

        XCTAssertEqual(ctx.description, "STTContext(hotwords: 3, gen: 12)")
        XCTAssertEqual(ctx.debugDescription, "STTContext(hotwords: 3, gen: 12)")

        for output in outputs {
            for word in secretHotwords {
                XCTAssertFalse(
                    output.contains(word),
                    "Redacted output leaked hotword '\(word)': \(output)"
                )
            }
            XCTAssertFalse(
                output.contains(secretDomain),
                "Redacted output leaked domainHint '\(secretDomain)': \(output)"
            )
        }
    }

    func testSTTContextEmptyDescriptionFormat() {
        let empty = STTContext()
        XCTAssertEqual(empty.description, "STTContext(hotwords: 0, gen: nil)")
        XCTAssertEqual(empty.debugDescription, "STTContext(hotwords: 0, gen: nil)")
    }

    // MARK: - BatchSTTRequest context field

    func testBatchSTTRequestWithContextRoundTrip() throws {
        let ctx = STTContext(
            hotwords: ["Parakeet", "FastConformer"],
            domainHint: "code_editor",
            sessionGeneration: 5
        )
        let request = BatchSTTRequest(
            samples: [0.25, -0.5],
            language: "en",
            mode: "normal",
            aligned: true,
            context: ctx
        )
        let data = try JSONEncoder().encode(request)
        let decoded = try JSONDecoder().decode(BatchSTTRequest.self, from: data)
        XCTAssertEqual(decoded, request)
    }

    func testBatchSTTRequestLegacyPayloadDecodesContextAsNil() throws {
        let legacyJSON = #"{"samples":[0.1,-0.2],"language":"en","mode":"normal"}"#
        let decoded = try JSONDecoder().decode(BatchSTTRequest.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decoded.samples, [0.1, -0.2])
        XCTAssertEqual(decoded.language, "en")
        XCTAssertEqual(decoded.mode, "normal")
        XCTAssertNil(decoded.aligned)
        XCTAssertNil(decoded.context)
    }

    func testBatchSTTRequestOmitsContextWhenNil() throws {
        let request = BatchSTTRequest(samples: [0.1], language: "en", mode: "normal")
        let json = try jsonObject(from: JSONEncoder().encode(request))
        XCTAssertNil(json["context"], "Nil context must be omitted on encode")
        XCTAssertNil(json["aligned"], "Nil aligned must be omitted on encode")
    }

    // MARK: - Stream start & reset payloads

    func testSTTStreamStartRequestRoundTripAndNilOmission() throws {
        let ctx = STTContext(hotwords: ["XcodeGen"], domainHint: "terminal", sessionGeneration: 9)
        let populated = STTStreamStartRequest(language: "en", mode: "normal", context: ctx)
        let encodedPopulated = try JSONEncoder().encode(populated)
        let decodedPopulated = try JSONDecoder().decode(STTStreamStartRequest.self, from: encodedPopulated)
        XCTAssertEqual(decodedPopulated, populated)

        let minimal = STTStreamStartRequest(language: "en", mode: "normal")
        let minimalJSON = try jsonObject(from: JSONEncoder().encode(minimal))
        XCTAssertEqual(minimalJSON["type"] as? String, "config")
        XCTAssertNil(minimalJSON["context"], "Nil context must be omitted on stream start encode")

        let legacy = #"{"type":"config","language":"fr","mode":"whispered"}"#
        let decodedLegacy = try JSONDecoder().decode(STTStreamStartRequest.self, from: Data(legacy.utf8))
        XCTAssertEqual(
            decodedLegacy,
            STTStreamStartRequest(type: "config", language: "fr", mode: "whispered", context: nil)
        )
    }

    func testSTTStreamResetRequestRoundTripAndNilOmission() throws {
        let ctx = STTContext(hotwords: ["Hummingbird"], domainHint: "code_editor", sessionGeneration: 10)
        let populated = STTStreamResetRequest(context: ctx)
        let encodedPopulated = try JSONEncoder().encode(populated)
        let decodedPopulated = try JSONDecoder().decode(STTStreamResetRequest.self, from: encodedPopulated)
        XCTAssertEqual(decodedPopulated, populated)

        let clear = STTStreamResetRequest()
        let clearJSON = try jsonObject(from: JSONEncoder().encode(clear))
        XCTAssertEqual(clearJSON["type"] as? String, "reset")
        XCTAssertNil(clearJSON["context"], "Nil context must be omitted on stream reset encode")

        let legacy = #"{"type":"reset"}"#
        let decodedLegacy = try JSONDecoder().decode(STTStreamResetRequest.self, from: Data(legacy.utf8))
        XCTAssertEqual(decodedLegacy, STTStreamResetRequest(type: "reset", context: nil))
    }

    // MARK: - TouchUpRequest contextScenario field

    func testTouchUpRequestContextScenarioRoundTripAllScenarios() throws {
        let scenarios = ["code_editor", "terminal", "chat", "email", "prose"]
        for scenario in scenarios {
            let request = TouchUpRequest(
                text: "fix the build",
                mode: .standard,
                language: "en",
                contextVocabulary: ["YoozEngine"],
                contextAppName: "Cursor",
                contextScenario: scenario
            )
            let data = try JSONEncoder().encode(request)
            let decoded = try JSONDecoder().decode(TouchUpRequest.self, from: data)
            XCTAssertEqual(decoded, request)
            XCTAssertEqual(decoded.contextScenario, scenario)
        }
    }

    func testTouchUpRequestLegacyPayloadDecodesContextScenarioAsNil() throws {
        let legacy = #"{"text":"hello world","mode":"standard","language":"en"}"#
        let decoded = try JSONDecoder().decode(TouchUpRequest.self, from: Data(legacy.utf8))
        XCTAssertNil(decoded.contextScenario)
        XCTAssertNil(decoded.contextVocabulary)
        XCTAssertNil(decoded.contextAppName)
    }

    func testTouchUpRequestOmitsContextScenarioWhenNil() throws {
        let request = TouchUpRequest(text: "hello world", mode: .standard, language: "en")
        let json = try jsonObject(from: JSONEncoder().encode(request))
        XCTAssertNil(json["contextScenario"], "Nil contextScenario must be omitted on encode")
    }
}
