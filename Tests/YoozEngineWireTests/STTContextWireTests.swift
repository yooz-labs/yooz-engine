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

    func testSTTContextRedactsVocabularyInDump() {
        let secretHotwords = ["SuperSecretClientName", "ProjectPhoenix", "InternalCodename99"]
        let secretDomain = "private_domain_hint"
        let ctx = STTContext(
            hotwords: secretHotwords,
            domainHint: secretDomain,
            sessionGeneration: 12
        )

        var directDump = ""
        dump(ctx, to: &directDump)

        var nestedDump = ""
        dump(BatchSTTRequest(samples: [0.1], context: ctx), to: &nestedDump)

        XCTAssertTrue(directDump.contains("hotwordCount: 3"), "Unexpected dump: \(directDump)")
        XCTAssertTrue(directDump.contains("hasDomainHint: true"), "Unexpected dump: \(directDump)")
        XCTAssertTrue(directDump.contains("12"), "Unexpected dump: \(directDump)")

        for output in [directDump, nestedDump] {
            for word in secretHotwords {
                XCTAssertFalse(
                    output.contains(word),
                    "dump() leaked hotword '\(word)': \(output)"
                )
            }
            XCTAssertFalse(
                output.contains(secretDomain),
                "dump() leaked domainHint '\(secretDomain)': \(output)"
            )
        }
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
        XCTAssertNil(decoded.biasingIntent)
    }

    func testBatchSTTRequestWithBiasingIntentRoundTripAndNilOmission() throws {
        let ctx = STTContext(hotwords: ["NEMAR"], domainHint: "neuroscience", sessionGeneration: 8)
        let optedIn = BatchSTTRequest(
            samples: [0.1, 0.2],
            language: "en",
            mode: "normal",
            aligned: true,
            context: ctx,
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
        )
        XCTAssertEqual(optedIn.biasingIntent, "en_ptt_final")
        let data = try JSONEncoder().encode(optedIn)
        let json = try jsonObject(from: data)
        XCTAssertEqual(json["biasingIntent"] as? String, "en_ptt_final")
        let decoded = try JSONDecoder().decode(BatchSTTRequest.self, from: data)
        XCTAssertEqual(decoded, optedIn)

        let legacyJSON = #"{"samples":[0.1,-0.2],"language":"en","mode":"normal"}"#
        let legacyDecoded = try JSONDecoder().decode(BatchSTTRequest.self, from: Data(legacyJSON.utf8))
        XCTAssertNil(legacyDecoded.biasingIntent)

        let omitted = BatchSTTRequest(samples: [0.1], language: "en", mode: "normal", context: ctx)
        let omittedJSON = try jsonObject(from: JSONEncoder().encode(omitted))
        XCTAssertNil(omittedJSON["biasingIntent"], "Nil biasingIntent must be omitted on encode")

        let qwenOptedIn = BatchSTTRequest(
            samples: [0.1, 0.2],
            language: "fa",
            mode: "normal",
            aligned: nil,
            context: ctx,
            biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        )
        XCTAssertEqual(qwenOptedIn.biasingIntent, "qwen_batch_context")
        let qwenData = try JSONEncoder().encode(qwenOptedIn)
        let qwenJSON = try jsonObject(from: qwenData)
        XCTAssertEqual(qwenJSON["biasingIntent"] as? String, "qwen_batch_context")
        XCTAssertEqual(try JSONDecoder().decode(BatchSTTRequest.self, from: qwenData), qwenOptedIn)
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
            STTStreamStartRequest(language: "fr", mode: "whispered", context: nil)
        )
        XCTAssertEqual(decodedLegacy.type, STTStreamStartRequest.expectedType)
    }

    func testSTTStreamResetRequestRoundTripAndNilOmission() throws {
        let ctx = STTContext(hotwords: ["Hummingbird"], domainHint: "code_editor", sessionGeneration: 10)
        let populated = STTStreamResetRequest(context: ctx, resetID: UUID())
        let encodedPopulated = try JSONEncoder().encode(populated)
        let decodedPopulated = try JSONDecoder().decode(STTStreamResetRequest.self, from: encodedPopulated)
        XCTAssertEqual(decodedPopulated, populated)

        let clear = STTStreamResetRequest()
        let clearJSON = try jsonObject(from: JSONEncoder().encode(clear))
        XCTAssertEqual(clearJSON["type"] as? String, "reset")
        XCTAssertNil(clearJSON["context"], "Nil context must be omitted on stream reset encode")

        let legacy = #"{"type":"reset"}"#
        let decodedLegacy = try JSONDecoder().decode(STTStreamResetRequest.self, from: Data(legacy.utf8))
        XCTAssertEqual(decodedLegacy, STTStreamResetRequest(context: nil))
        XCTAssertEqual(decodedLegacy.type, STTStreamResetRequest.expectedType)
    }

    func testSTTStreamStartRequestRejectsMissingAndSwappedType() {
        let missingPayloads = [
            #"{}"#,
            #"{"language":"en","mode":"normal"}"#,
        ]
        for payload in missingPayloads {
            XCTAssertThrowsError(
                try JSONDecoder().decode(STTStreamStartRequest.self, from: Data(payload.utf8)),
                "Expected missing type to fail for \(payload)"
            ) { error in
                guard case DecodingError.keyNotFound(let key, _) = error else {
                    XCTFail("Expected keyNotFound for \(payload), got \(error)")
                    return
                }
                XCTAssertEqual(key.stringValue, "type")
            }
        }

        let wrongPayloads = [
            #"{"type":"reset","language":"en","mode":"normal"}"#,
            #"{"type":"unknown","language":"en"}"#,
        ]
        for payload in wrongPayloads {
            XCTAssertThrowsError(
                try JSONDecoder().decode(STTStreamStartRequest.self, from: Data(payload.utf8)),
                "Expected wrong type to fail for \(payload)"
            ) { error in
                guard case DecodingError.dataCorrupted = error else {
                    XCTFail("Expected dataCorrupted for \(payload), got \(error)")
                    return
                }
            }
        }
    }

    func testSTTStreamResetRequestRejectsMissingAndSwappedType() {
        let missingPayloads = [
            #"{}"#,
            #"{"context":{"sessionGeneration":1}}"#,
        ]
        for payload in missingPayloads {
            XCTAssertThrowsError(
                try JSONDecoder().decode(STTStreamResetRequest.self, from: Data(payload.utf8)),
                "Expected missing type to fail for \(payload)"
            ) { error in
                guard case DecodingError.keyNotFound(let key, _) = error else {
                    XCTFail("Expected keyNotFound for \(payload), got \(error)")
                    return
                }
                XCTAssertEqual(key.stringValue, "type")
            }
        }

        let wrongPayloads = [
            #"{"type":"config"}"#,
            #"{"type":"unknown","context":{"sessionGeneration":2}}"#,
        ]
        for payload in wrongPayloads {
            XCTAssertThrowsError(
                try JSONDecoder().decode(STTStreamResetRequest.self, from: Data(payload.utf8)),
                "Expected wrong type to fail for \(payload)"
            ) { error in
                guard case DecodingError.dataCorrupted = error else {
                    XCTFail("Expected dataCorrupted for \(payload), got \(error)")
                    return
                }
            }
        }
    }

    func testStreamControlPayloadsAlwaysEncodeFixedDiscriminatorAndRedactDump() throws {
        let secret = STTContext(
            hotwords: ["SecretStreamHotword"],
            domainHint: "secret_stream_domain",
            sessionGeneration: 7
        )
        let start = STTStreamStartRequest(language: "en", mode: "normal", context: secret)
        let reset = STTStreamResetRequest(context: secret)

        XCTAssertEqual(start.type, STTStreamStartRequest.expectedType)
        XCTAssertEqual(reset.type, STTStreamResetRequest.expectedType)

        let startData = try JSONEncoder().encode(start)
        let resetData = try JSONEncoder().encode(reset)
        XCTAssertEqual(try jsonObject(from: startData)["type"] as? String, "config")
        XCTAssertEqual(try jsonObject(from: resetData)["type"] as? String, "reset")

        // Encoded frames must always round-trip cleanly through their own decoders.
        XCTAssertEqual(try JSONDecoder().decode(STTStreamStartRequest.self, from: startData), start)
        XCTAssertEqual(try JSONDecoder().decode(STTStreamResetRequest.self, from: resetData), reset)

        var startDump = ""
        dump(start, to: &startDump)
        var resetDump = ""
        dump(reset, to: &resetDump)
        for output in [startDump, resetDump] {
            XCTAssertFalse(output.contains("SecretStreamHotword"))
            XCTAssertFalse(output.contains("secret_stream_domain"))
        }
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

    // MARK: - Source-compatible initializer function references

    func testLegacyInitializerFunctionReferencesCompileAndForward() {
        let legacyBatchInit: ([Float], String, String, Bool?) -> BatchSTTRequest = BatchSTTRequest.init
        let batch = legacyBatchInit([0.25], "en", "normal", true)
        XCTAssertEqual(batch.samples, [0.25])
        XCTAssertEqual(batch.language, "en")
        XCTAssertEqual(batch.mode, "normal")
        XCTAssertEqual(batch.aligned, true)
        XCTAssertNil(batch.context)

        let newBatchInit: ([Float], String, String, Bool?, STTContext?) -> BatchSTTRequest = BatchSTTRequest.init
        let ctx = STTContext(hotwords: ["Yooz"], sessionGeneration: 3)
        let batchWithContext = newBatchInit([0.5], "fr", "whispered", nil, ctx)
        XCTAssertEqual(batchWithContext.context, ctx)
        XCTAssertNil(batchWithContext.biasingIntent)

        let intentBatchInit: ([Float], String, String, Bool?, STTContext?, String?) -> BatchSTTRequest = BatchSTTRequest.init
        let batchWithIntent = intentBatchInit([0.5], "en", "normal", true, ctx, BatchSTTRequest.enPTTFinalBiasingIntent)
        XCTAssertEqual(batchWithIntent.context, ctx)
        XCTAssertEqual(batchWithIntent.biasingIntent, "en_ptt_final")

        let legacyTouchUpInit: (
            String,
            TouchUpMode,
            String?,
            GPUWorkloadClass?,
            [String]?,
            String?
        ) -> TouchUpRequest = TouchUpRequest.init
        let touchUp = legacyTouchUpInit("hello", .standard, "en", .interactive, ["Yooz"], "Slack")
        XCTAssertEqual(touchUp.text, "hello")
        XCTAssertEqual(touchUp.mode, .standard)
        XCTAssertEqual(touchUp.language, "en")
        XCTAssertEqual(touchUp.workloadClass, .interactive)
        XCTAssertEqual(touchUp.contextVocabulary, ["Yooz"])
        XCTAssertEqual(touchUp.contextAppName, "Slack")
        XCTAssertNil(touchUp.contextScenario)

        let newTouchUpInit: (
            String,
            TouchUpMode,
            String?,
            GPUWorkloadClass?,
            [String]?,
            String?,
            String?
        ) -> TouchUpRequest = TouchUpRequest.init
        let touchUpWithScenario = newTouchUpInit("hello", .light, nil, nil, nil, nil, "terminal")
        XCTAssertEqual(touchUpWithScenario.contextScenario, "terminal")
    }
}
