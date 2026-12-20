// StructurePipelineTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import XCTest
import YoozEngineWire
@testable import LLMModule

/// CPU-only unit tests for Stage-0/1/2A/3 structure pipeline, shared-base
/// 4-bit adapter resolution, dual Hot-KV prewarming, and wire backward
/// compatibility. Zero Metal GPU inference.
final class StructurePipelineTests: XCTestCase {

    // MARK: - Stage0StructureGate

    func testStage0SkipsPlainProseTerminalEmptyAndOffMode() {
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "The meeting is tomorrow at two pm and I think we should prepare the slides.",
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true
            ),
            .skip
        )

        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "First check git status, second run the tests, new paragraph done.",
                scenario: "terminal",
                mode: .smart,
                isPushToTalk: true
            ),
            .skip
        )

        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "   \n  ",
                scenario: "email",
                mode: .smart,
                isPushToTalk: true
            ),
            .skip
        )

        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "First buy milk, second call Bob, new paragraph thanks.",
                scenario: "email",
                mode: .off,
                isPushToTalk: true
            ),
            .skip
        )
    }

    func testStage0ExplicitSplitEnglishPersianArabicAndLiteralNPRejection() {
        let paragraphDecision = Stage0StructureGate.decide(
            text: "Hello team, new paragraph please review the release notes.",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: false
        )
        XCTAssertEqual(
            paragraphDecision,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["Hello team", "please review the release notes."],
                tail: nil
            ))
        )

        let persianDecision = Stage0StructureGate.decide(
            text: "سلام تیم پاراگراف جدید لطفاً گزارش را بررسی کنید",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            persianDecision,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["سلام تیم", "لطفاً گزارش را بررسی کنید"],
                tail: nil
            ))
        )

        let arabicDecision = Stage0StructureGate.decide(
            text: "مرحبا بالفريق فقرة جديدة يرجى مراجعة التقرير",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            arabicDecision,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["مرحبا بالفريق", "يرجى مراجعة التقرير"],
                tail: nil
            ))
        )

        // Clause-boundary "new line" splits cleanly
        let clauseNewLine = Stage0StructureGate.decide(
            text: "Hey Alice, new line Please send the updated invoice.",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            clauseNewLine,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["Hey Alice", "Please send the updated invoice."],
                tail: nil
            ))
        )

        // Literal NP frames MUST NOT split
        let literalCases = [
            "We need a new line of code in the parser function.",
            "Please add a new line at the bottom of the file.",
            "Check the new line before deploying to production.",
            "There is a new line character at the end.",
            "لطفاً یک خط جدید در فایل اضافه کن",
            "أضف سطر جديد في نهاية الملف",
        ]
        for sample in literalCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "code_editor",
                    mode: .explicit,
                    isPushToTalk: true
                ),
                .skip,
                "Literal NP frame must not split: \(sample)"
            )
        }
    }

    func testStage0SmartTriggersENARFAAndToggleNeverRunsStage1() {
        let smartTriggers = [
            "First check the logs, second restart the worker, third notify the team.",
            "Make this a bullet list buy milk grab eggs and get bread.",
            "Number one review the PR and number two deploy staging.",
            "We have three priorities for today: fix auth, ship docs, and test CI.",
            "اول لاگ ها را چک کن دوم سرور را ریستارت کن سوم تست بگیر",
            "سه تا نکته مهم داریم اول سرعت دوم دقت سوم امنیت",
            "أولاً راجع الخطة وثانياً ابدأ التنفيذ فوراً",
            "لدينا ثلاث نقاط مهمة للمراجعة اليوم قبل الإطلاق",
            "Item one period item two colon check status",
        ]

        for sample in smartTriggers {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "email",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .runStage1Model,
                "Expected .runStage1Model for PTT smart trigger: \(sample)"
            )

            // Toggle mode (isPushToTalk == false) must NEVER return .runStage1Model
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "email",
                    mode: .smart,
                    isPushToTalk: false
                ),
                .skip,
                "Toggle mode must never run Stage-1 for: \(sample)"
            )

            // Explicit mode must NEVER return .runStage1Model
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "email",
                    mode: .explicit,
                    isPushToTalk: true
                ),
                .skip,
                "Explicit mode must never run Stage-1 for: \(sample)"
            )
        }

        // Literal cue nouns & plain prose stay .skip even in smart PTT
        let proseCases = [
            "There is a grace period of thirty days before billing starts.",
            "The bullet train from Tokyo to Kyoto runs every ten minutes.",
            "At first I thought it was broken but it worked fine.",
            "Short first second", // < 6 words
        ]
        for sample in proseCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .skip,
                "Plain prose/literal cue noun must skip Stage-1: \(sample)"
            )
        }
    }

    // MARK: - Stage-1 JSON Parser

    func testParseStructuredPlanStrictDecodeAndNormalization() {
        XCTAssertEqual(
            StructurePipeline.parseStructuredPlan(#"{"kind":"prose"}"#),
            StructuredUtterancePlan(kind: .prose, lead: nil, items: [], tail: nil)
        )

        let fenced = """
            ```json
            {"kind":"bullet","lead":"   ","items":["buy milk","  ","call Bob"],"tail":""}
            ```
            """
        XCTAssertEqual(
            StructurePipeline.parseStructuredPlan(fenced),
            StructuredUtterancePlan(
                kind: .bullet,
                lead: nil,
                items: ["buy milk", "call Bob"],
                tail: nil
            )
        )

        // Reject < 2 non-empty items on non-prose kinds
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"{"kind":"bullet","items":["only one"]}"#))
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"{"kind":"numbered","items":["one","   "]}"#))
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"{"kind":"paragraphs","items":[]}"#))

        // Reject non-JSON / trailing chatter
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"Here is JSON: {"kind":"prose"}"#))
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"["a","b"]"#))
    }

    // MARK: - StructureLosslessGuard

    func testLosslessGuardAcceptsValidPlansAndRejectsHallucinationsOrDrops() {
        // Always true for .prose
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "anything at all",
                plan: StructuredUtterancePlan(kind: .prose)
            )
        )

        // Valid bullet plan with framing/cue words dropped cleanly
        let rawBullet = "Make this a bullet list: first buy milk, second call Bob, and finally send the report."
        let validPlan = StructuredUtterancePlan(
            kind: .bullet,
            lead: nil,
            items: ["buy milk", "call Bob", "finally send the report."],
            tail: nil
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: rawBullet, plan: validPlan))

        // Stripped explicit list cue digits ("number 1", "bullet 2", "1.") pass while payload digits must survive
        let rawCueDigits = "1. transfer 500 dollars 2. email Alice at 3pm"
        let planWith500 = StructuredUtterancePlan(
            kind: .numbered,
            items: ["transfer 500 dollars", "email Alice at 3pm"]
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: rawCueDigits, plan: planWith500))

        let planDropped500 = StructuredUtterancePlan(
            kind: .numbered,
            items: ["transfer dollars", "email Alice at 3pm"]
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(raw: rawCueDigits, plan: planDropped500),
            "Dropping payload number 500 must be rejected"
        )

        // Hallucinated novel token rejected
        let hallucinatedPlan = StructuredUtterancePlan(
            kind: .bullet,
            items: ["buy almond milk", "call Bob"]
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(raw: "first buy milk second call Bob", plan: hallucinatedPlan),
            "Hallucinated token 'almond' must be rejected"
        )

        // Dropped payload word rejected
        let droppedPayloadPlan = StructuredUtterancePlan(
            kind: .bullet,
            items: ["buy", "call Bob"]
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(raw: "first buy milk second call Bob", plan: droppedPayloadPlan),
            "Dropping payload token 'milk' must be rejected"
        )

        // Explicit "bullet point" and "number one" cues allowed to drop
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "bullet point check CI bullet point merge PR",
                plan: StructuredUtterancePlan(kind: .bullet, items: ["check CI", "merge PR"])
            )
        )
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "number one check CI number two merge PR",
                plan: StructuredUtterancePlan(kind: .numbered, items: ["check CI", "merge PR"])
            )
        )

        // 95% non-cue content coverage threshold: 19/20 (95%) passes, 9/10 (90%) fails
        let twentyWords = [
            "alpha", "bravo", "charlie", "delta", "echo",
            "foxtrot", "golf", "hotel", "india", "juliet",
            "kilo", "lima", "mike", "november", "oscar",
            "papa", "quebec", "romeo", "sierra", "tango",
        ]
        let twentyRaw = "first " + twentyWords[0..<10].joined(separator: " ")
            + " second " + twentyWords[10..<20].joined(separator: " ")
        let nineteenPlan = StructuredUtterancePlan(
            kind: .bullet,
            items: [
                twentyWords[0..<10].joined(separator: " "),
                twentyWords[10..<19].joined(separator: " "),
            ]
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: twentyRaw, plan: nineteenPlan))

        let tenRaw = "first alpha beta gamma delta epsilon second zeta eta theta iota kappa"
        let ninePlan = StructuredUtterancePlan(
            kind: .bullet,
            items: ["alpha beta gamma delta epsilon", "zeta eta theta iota"]
        )
        XCTAssertFalse(StructureLosslessGuard.verify(raw: tenRaw, plan: ninePlan))
    }

    // MARK: - StructuredFormatRenderer

    func testStructuredFormatRendererAcrossStylesAndScenarios() {
        let bulletPlan = StructuredUtterancePlan(
            kind: .bullet,
            lead: "Action items:",
            items: ["- Buy milk.", "• Call Bob.", "1. Send report."],
            tail: "Thanks!"
        )

        // Markdown default
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: bulletPlan.lead,
                polishedItems: bulletPlan.items,
                polishedTail: bulletPlan.tail,
                scenario: "email",
                bulletStyle: .markdown
            ),
            "Action items:\n- Buy milk.\n- Call Bob.\n- Send report.\n\nThanks!"
        )

        // Auto: email/prose -> "• ", code_editor/chat -> "- "
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: nil,
                polishedItems: ["Buy milk.", "Call Bob."],
                polishedTail: nil,
                scenario: "email",
                bulletStyle: .auto
            ),
            "• Buy milk.\n• Call Bob."
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: nil,
                polishedItems: ["Fix parser.", "Add tests."],
                polishedTail: nil,
                scenario: "code_editor",
                bulletStyle: .auto
            ),
            "- Fix parser.\n- Add tests."
        )

        // Bullet style -> "• " for .bullet, "1. " for .numbered
        let numberedPlan = StructuredUtterancePlan(
            kind: .numbered,
            lead: "Steps:",
            items: ["1. Clone repo.", "2) Build target.", "2026 roadmap check."],
            tail: nil
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: numberedPlan,
                polishedLead: numberedPlan.lead,
                polishedItems: numberedPlan.items,
                polishedTail: nil,
                scenario: "chat",
                bulletStyle: .bullet
            ),
            "Steps:\n1. Clone repo.\n2. Build target.\n3. 2026 roadmap check."
        )

        // Paragraphs
        let paragraphPlan = StructuredUtterancePlan(
            kind: .paragraphs,
            items: ["First paragraph.", "Second paragraph."]
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: paragraphPlan,
                polishedLead: nil,
                polishedItems: paragraphPlan.items,
                polishedTail: nil,
                scenario: "prose",
                bulletStyle: .markdown
            ),
            "First paragraph.\n\nSecond paragraph."
        )

        // Terminal ALWAYS flattens to single-line prose (never emits \n)
        let terminalOut = StructuredFormatRenderer.render(
            plan: bulletPlan,
            polishedLead: "Run these:\n",
            polishedItems: ["git status", "swift test"],
            polishedTail: "Done.",
            scenario: "terminal",
            bulletStyle: .markdown
        )
        XCTAssertFalse(terminalOut.contains("\n"))
        XCTAssertEqual(terminalOut, "Run these: git status swift test Done.")
    }

    // MARK: - Wire DTO Backward Compatibility

    func testTouchUpRequestAndResponseCodableBackwardCompatibility() throws {
        // Legacy JSON decodes all new fields as nil
        let legacyReqJSON = #"{"text":"hello","mode":"standard","language":"en"}"#
        let decodedLegacyReq = try JSONDecoder().decode(
            TouchUpRequest.self,
            from: Data(legacyReqJSON.utf8)
        )
        XCTAssertNil(decodedLegacyReq.structureMode)
        XCTAssertNil(decodedLegacyReq.bulletStyle)
        XCTAssertNil(decodedLegacyReq.isPushToTalk)
        XCTAssertNil(decodedLegacyReq.enableLegacySpokenPunctuation)

        // Nil new fields are omitted on encode
        let minimalReq = TouchUpRequest(text: "hello", mode: .standard)
        let minimalReqObj = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(minimalReq)) as? [String: Any]
        )
        XCTAssertNil(minimalReqObj["structureMode"])
        XCTAssertNil(minimalReqObj["bulletStyle"])
        XCTAssertNil(minimalReqObj["isPushToTalk"])
        XCTAssertNil(minimalReqObj["enableLegacySpokenPunctuation"])

        // Populated round-trip
        let fullReq = TouchUpRequest(
            text: "first buy milk second call Bob",
            mode: .full,
            language: "en",
            contextScenario: "email",
            structureMode: "smart",
            bulletStyle: "auto",
            isPushToTalk: true,
            enableLegacySpokenPunctuation: false
        )
        let roundTrippedReq = try JSONDecoder().decode(
            TouchUpRequest.self,
            from: JSONEncoder().encode(fullReq)
        )
        XCTAssertEqual(roundTrippedReq, fullReq)

        // TouchUpResponse legacy decode + populated round-trip
        let legacyRespJSON = #"{"result":"Hello.","mode":"standard"}"#
        let decodedLegacyResp = try JSONDecoder().decode(
            TouchUpResponse.self,
            from: Data(legacyRespJSON.utf8)
        )
        XCTAssertNil(decodedLegacyResp.structureKind)
        XCTAssertNil(decodedLegacyResp.structureItemCount)
        XCTAssertNil(decodedLegacyResp.stage1Used)

        let fullResp = TouchUpResponse(
            result: "- Buy milk.\n- Call Bob.",
            mode: .full,
            processingTimeMs: 420,
            modelUsed: "yooz-quality-v3",
            warnings: nil,
            structureKind: "bullet",
            structureItemCount: 2,
            stage1Used: true
        )
        let roundTrippedResp = try JSONDecoder().decode(
            TouchUpResponse.self,
            from: JSONEncoder().encode(fullResp)
        )
        XCTAssertEqual(roundTrippedResp, fullResp)
    }

    // MARK: - Shared-Base 4-Bit Adapter Catalog & Resolution

    func testAdapterCatalogAndQualityLoadPlanResolution() throws {
        let touchup = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-touchup"))
        XCTAssertEqual(touchup.baseModelID, "yooz-instruct-4b")
        XCTAssertEqual(touchup.huggingFaceID, "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B")
        XCTAssertEqual(touchup.estimatedSize, 16 * 1024 * 1024)

        let structure = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-structure"))
        XCTAssertEqual(structure.baseModelID, "yooz-instruct-4b")
        XCTAssertEqual(structure.huggingFaceID, "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
        XCTAssertEqual(structure.estimatedSize, 9 * 1024 * 1024)

        let tempHub = FileManager.default.temporaryDirectory
            .appendingPathComponent("quality-plan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempHub, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempHub) }

        // 1. Fresh download with shared adapters disabled -> legacy fused HF
        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [:],
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .huggingFace(id: "YoozLabs/Yooz-Quality-v3-Qwen3.5-4B"))
        )

        // 2. Fresh download with shared adapters enabled -> shared 4B base + both adapters HF
        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [EngineConfig.sharedQualityAdaptersEnabledEnvVar: "1"],
                hubCacheDirectory: tempHub
            ),
            .sharedBase(
                base: .huggingFace(id: "YoozLabs/Qwen3.5-4B-qat-lean-4bit-mlx"),
                touchUpAdapter: .huggingFace(id: "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B"),
                structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
            )
        )

        // 3. Legacy fused cached locally without shared adapters -> falls back cleanly to legacy fused local
        let legacySnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Yooz-Quality-v3-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: legacySnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: legacySnapshot.appendingPathComponent("config.json"))
        try Data([1]).write(to: legacySnapshot.appendingPathComponent("model.safetensors"))

        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [EngineConfig.sharedQualityAdaptersEnabledEnvVar: "1"],
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .localDirectory(legacySnapshot))
        )

        // 4. Shared 4B base + nava-touchup (+ nava-structure) cached locally -> prefers sharedBase local
        let baseSnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Qwen3.5-4B-qat-lean-4bit-mlx/snapshots/main")
        try FileManager.default.createDirectory(at: baseSnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: baseSnapshot.appendingPathComponent("config.json"))
        try Data([1]).write(to: baseSnapshot.appendingPathComponent("model.safetensors"))

        let touchUpSnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Yooz-Quality-v4-Adapter-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: touchUpSnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: touchUpSnapshot.appendingPathComponent("adapter_config.json"))
        try Data([1]).write(to: touchUpSnapshot.appendingPathComponent("adapters.safetensors"))

        let structureSnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Nava-Structure-v1-Adapter-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: structureSnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: structureSnapshot.appendingPathComponent("adapter_config.json"))
        try Data([1]).write(to: structureSnapshot.appendingPathComponent("adapters.safetensors"))

        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [:],
                hubCacheDirectory: tempHub
            ),
            .sharedBase(
                base: .localDirectory(baseSnapshot),
                touchUpAdapter: .localDirectory(touchUpSnapshot),
                structureAdapter: .localDirectory(structureSnapshot)
            )
        )
    }

    // MARK: - TouchUpEngine Stage-0/1/2A/3 + Dual Prewarm Orchestration

    private actor AdapterMockBackend: LLMBackend {
        struct GenerateCall: Equatable {
            let prompt: String
            let systemPrompt: String
            let postProcess: Bool
            let adapterId: String?
        }

        struct PrewarmCall: Equatable {
            let systemPrompt: String
            let adapterId: String?
        }

        let identifier: String
        let modelType: LLMModelType
        let isLoaded: Bool = true
        let downloadProgress: Double = 1.0
        let isModelCached: Bool = true
        let registeredAdapterIDs: [String]

        private(set) var generateCalls: [GenerateCall] = []
        private(set) var prewarmCalls: [PrewarmCall] = []

        var stage1Response: String = #"{"kind":"prose"}"#
        var stage1DelayNanoseconds: UInt64 = 0
        var stage1ShouldThrow = false

        init(modelType: LLMModelType, registeredAdapterIDs: [String]) {
            self.identifier = modelType.rawValue
            self.modelType = modelType
            self.registeredAdapterIDs = registeredAdapterIDs
        }

        func setStage1(response: String, delayNanoseconds: UInt64 = 0, shouldThrow: Bool = false) {
            self.stage1Response = response
            self.stage1DelayNanoseconds = delayNanoseconds
            self.stage1ShouldThrow = shouldThrow
        }

        func load() async throws {}
        func unload() {}
        func clearSession() {}
        func clearSessionIfLoaded() -> Bool { true }
        func resetForNewSession() async {}

        func prewarm(
            systemPrompt: String,
            workloadClass: MLXWorkloadClass
        ) async throws -> MLXPrewarmOutcome {
            try await prewarm(systemPrompt: systemPrompt, workloadClass: workloadClass, adapterId: nil)
        }

        func prewarm(
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            adapterId: String?
        ) async throws -> MLXPrewarmOutcome {
            prewarmCalls.append(PrewarmCall(systemPrompt: systemPrompt, adapterId: adapterId))
            return MLXPrewarmOutcome(
                wasHit: false,
                tokenCount: 120,
                promptSHA256: EngineConfig.sha256Hex(systemPrompt),
                elapsedMs: 1.0
            )
        }

        func generate(
            prompt: String,
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            postProcess: Bool
        ) async throws -> String {
            try await generate(
                prompt: prompt,
                systemPrompt: systemPrompt,
                workloadClass: workloadClass,
                postProcess: postProcess,
                adapterId: nil
            )
        }

        func generate(
            prompt: String,
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            postProcess: Bool,
            adapterId: String?
        ) async throws -> String {
            generateCalls.append(GenerateCall(
                prompt: prompt,
                systemPrompt: systemPrompt,
                postProcess: postProcess,
                adapterId: adapterId
            ))
            if adapterId == "nava-structure" {
                if stage1DelayNanoseconds > 0 {
                    try await Task.sleep(nanoseconds: stage1DelayNanoseconds)
                }
                if stage1ShouldThrow {
                    throw LLMError.generationFailed("simulated stage1 failure")
                }
                return stage1Response
            }
            let escaped = prompt
                .replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "\"", with: "\\\"")
            return #"{"result": "\#(escaped)"}"#
        }
    }

    func testEngineOrchestratesStage0Stage1Stage2AStage3AndDualPrewarm() async throws {
        let lightStub = AdapterMockBackend(modelType: .yoozLight, registeredAdapterIDs: [])
        let qualityStub = AdapterMockBackend(
            modelType: .yoozQuality,
            registeredAdapterIDs: ["nava-touchup", "nava-structure"]
        )

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(
                physicalMemoryBytes: 64 * 1024 * 1024 * 1024,
                environment: [:]
            ),
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )
        _ = try await engine.setActiveModel(.yoozQuality, preload: true)

        // 1. Dual prewarm warms BOTH nava-touchup and nava-structure
        let prewarmResp = await engine.prewarmPrefix(mode: .full, contextScenario: "email")
        XCTAssertEqual(prewarmResp.status, .warmed)
        let prewarms = await qualityStub.prewarmCalls
        XCTAssertEqual(prewarms.count, 2)
        XCTAssertEqual(prewarms[0].adapterId, "nava-touchup")
        XCTAssertEqual(prewarms[1].adapterId, "nava-structure")
        XCTAssertEqual(prewarms[1].systemPrompt, YoozPrompts.navaStructure)

        // 2. Smart trigger on shared-base Quality runs Stage-1 + Stage-2A loop + Stage-3 render
        let rawTranscript = "Here is the update: first buy milk, second call Bob, thanks."
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","lead":"Here is the update:","items":["buy milk","call Bob"],"tail":"thanks."}"#
        )
        let smartResult = await engine.processWithActiveModel(
            text: rawTranscript,
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            bulletStyle: "auto",
            isPushToTalk: true
        )
        XCTAssertEqual(smartResult.structureKind, "bullet")
        XCTAssertEqual(smartResult.structureItemCount, 2)
        XCTAssertEqual(smartResult.stage1Used, true)
        XCTAssertEqual(smartResult.text, "Here is the update:\n• buy milk\n• call Bob\n\nthanks.")

        let callsAfterSmart = await qualityStub.generateCalls
        XCTAssertEqual(callsAfterSmart.count, 5) // 1 Stage-1 + 4 Stage-2A (lead, item1, item2, tail)
        XCTAssertEqual(callsAfterSmart[0].adapterId, "nava-structure")
        XCTAssertFalse(callsAfterSmart[0].postProcess)
        XCTAssertEqual(callsAfterSmart[0].systemPrompt, YoozPrompts.navaStructure)
        XCTAssertEqual(
            callsAfterSmart[0].prompt,
            YoozPrompts.navaStructureUserMessage(scenario: "email", transcript: rawTranscript)
        )
        for idx in 1...4 {
            XCTAssertEqual(callsAfterSmart[idx].adapterId, "nava-touchup")
            XCTAssertTrue(callsAfterSmart[idx].postProcess)
        }

        // 3. Stage-1 hallucination rejected by StructureLosslessGuard -> fails open to prose single-pass
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","items":["buy almond milk","call Bob"]}"#
        )
        let rejectedResult = await engine.processWithActiveModel(
            text: "first buy milk second call Bob",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(rejectedResult.structureKind, "prose")
        XCTAssertNil(rejectedResult.structureItemCount)
        XCTAssertEqual(rejectedResult.stage1Used, true)
        XCTAssertEqual(rejectedResult.text, "first buy milk second call Bob")

        // 4. Plain prose skips Stage-1 (single-pass Touch-Up)
        let callsBeforeProse = await qualityStub.generateCalls.count
        let proseResult = await engine.processWithActiveModel(
            text: "The build succeeded and we are ready to merge the pull request.",
            mode: .standard,
            contextScenario: "chat",
            structureMode: "smart",
            isPushToTalk: true
        )
        let callsAfterProse = await qualityStub.generateCalls
        XCTAssertEqual(callsAfterProse.count, callsBeforeProse + 1)
        XCTAssertEqual(callsAfterProse.last?.adapterId, "nava-touchup")
        XCTAssertEqual(proseResult.structureKind, "prose")
        XCTAssertEqual(proseResult.stage1Used, false)

        // 5. Legacy applyCommands skipped when structureMode is set unless enableLegacySpokenPunctuation == true
        let noLegacyResult = await engine.processWithActiveModel(
            text: "add a new line of code period",
            mode: .standard,
            contextScenario: "code_editor",
            structureMode: "explicit",
            isPushToTalk: true
        )
        XCTAssertEqual(noLegacyResult.text, "add a new line of code period")

        let legacyEnabledResult = await engine.processWithActiveModel(
            text: "hello comma world period",
            mode: .standard,
            contextScenario: "prose",
            structureMode: "explicit",
            isPushToTalk: true,
            enableLegacySpokenPunctuation: true
        )
        XCTAssertEqual(legacyEnabledResult.text, "Hello, world.")

        // 6. Stage-1 error falls back cleanly to single-pass prose (.skip)
        await qualityStub.setStage1(response: "", shouldThrow: true)
        let errorFallback = await engine.processWithActiveModel(
            text: "first check status second deploy build",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(errorFallback.structureKind, "prose")
        XCTAssertEqual(errorFallback.stage1Used, false)
        XCTAssertEqual(errorFallback.text, "first check status second deploy build")

        // 7. Light 0.8B NEVER runs Stage-1 even on smart triggers, but still runs Stage-0 explicitSplit
        _ = try await engine.setActiveModel(.yoozLight, preload: true)
        let lightSmartResult = await engine.processWithActiveModel(
            text: "first buy milk second call Bob third send report",
            mode: .standard,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        let lightCalls = await lightStub.generateCalls
        XCTAssertFalse(lightCalls.contains { $0.adapterId == "nava-structure" })
        XCTAssertEqual(lightSmartResult.structureKind, "prose")
        XCTAssertEqual(lightSmartResult.stage1Used, false)

        let lightExplicitResult = await engine.processWithActiveModel(
            text: "First paragraph new paragraph second paragraph",
            mode: .standard,
            contextScenario: "prose",
            structureMode: "explicit",
            isPushToTalk: false
        )
        XCTAssertEqual(lightExplicitResult.structureKind, "paragraphs")
        XCTAssertEqual(lightExplicitResult.structureItemCount, 2)
        XCTAssertEqual(lightExplicitResult.stage1Used, false)
        XCTAssertEqual(lightExplicitResult.text, "First paragraph\n\nsecond paragraph")

        // 8. Stage-1 timeout falls back gracefully to single-pass prose (.skip)
        _ = try await engine.setActiveModel(.yoozQuality, preload: true)
        let priorTimeout = ProcessInfo.processInfo.environment[EngineConfig.stage1StructureTimeoutSecEnvVar]
        setenv(EngineConfig.stage1StructureTimeoutSecEnvVar, "0.05", 1)
        defer {
            if let priorTimeout {
                setenv(EngineConfig.stage1StructureTimeoutSecEnvVar, priorTimeout, 1)
            } else {
                unsetenv(EngineConfig.stage1StructureTimeoutSecEnvVar)
            }
        }
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","items":["check status","deploy build"]}"#,
            delayNanoseconds: 300_000_000
        )
        let timeoutFallback = await engine.processWithActiveModel(
            text: "first check status second deploy build",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(timeoutFallback.structureKind, "prose")
        XCTAssertEqual(timeoutFallback.stage1Used, false)
        XCTAssertEqual(timeoutFallback.text, "first check status second deploy build")
    }
}
