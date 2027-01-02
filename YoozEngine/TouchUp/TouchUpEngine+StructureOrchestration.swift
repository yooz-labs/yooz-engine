// TouchUpEngine+StructureOrchestration.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log
import YoozGuard

extension TouchUpEngine {
    // MARK: - Stage-0/1/2A/3 Structure Pipeline Orchestration

    struct MLXTouchUpExecutionRequest {
        let text: String
        let replacements: [TouchUpProcessor.Replacement]
        let lightModel: any LLMBackend
        let targetModel: any LLMBackend
        let reportedModelUsed: TouchUpProcessor.ModelUsed
        let proofreadPrompt: String
        let workloadClass: MLXWorkloadClass
        let contextScenario: String?
        let structureMode: String?
        let bulletStyle: String?
        let isPushToTalk: Bool?
        let enableLegacySpokenPunctuation: Bool?
        let fallbackReasonOverride: String?
    }

    static func resolvedApplyLegacyCommands(
        structureMode: String?,
        enableLegacySpokenPunctuation: Bool?
    ) -> Bool {
        if let explicit = enableLegacySpokenPunctuation {
            return explicit
        }
        let parsed = StructureMode(rawWireValue: structureMode)
        return parsed != .explicit && parsed != .smart
    }

    func executeMLXTouchUp(
        _ request: MLXTouchUpExecutionRequest
    ) async throws -> TouchUpProcessor.ProcessResult {
        let text = request.text
        let replacements = request.replacements
        let lightModel = request.lightModel
        let targetModel = request.targetModel
        let reportedModelUsed = request.reportedModelUsed
        let proofreadPrompt = request.proofreadPrompt
        let workloadClass = request.workloadClass
        let contextScenario = request.contextScenario
        let structureMode = request.structureMode
        let bulletStyle = request.bulletStyle
        let isPushToTalk = request.isPushToTalk
        let enableLegacySpokenPunctuation = request.enableLegacySpokenPunctuation
        let fallbackReasonOverride = request.fallbackReasonOverride

        let parsedMode = StructureMode(rawWireValue: structureMode)
        let isStructureOptedIn = (parsedMode == .explicit || parsedMode == .smart)
        let applyLegacyCommands = Self.resolvedApplyLegacyCommands(
            structureMode: structureMode,
            enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
        )

        let targetModelType = await targetModel.modelType
        let registeredAdapters = await targetModel.registeredAdapterIDs
        let touchUpAdapterId: String? = (
            targetModelType == .yoozQuality && registeredAdapters.contains("nava-touchup")
        ) ? "nava-touchup" : nil
        let hasNavaStructure = (
            targetModelType == .yoozQuality && registeredAdapters.contains("nava-structure")
        )

        guard isStructureOptedIn, let activeStructureMode = parsedMode else {
            let singlePass = try await TouchUpProcessor.process(
                text: text,
                replacements: replacements,
                lightModel: lightModel,
                qualityModel: targetModel,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                adapterId: touchUpAdapterId,
                applyLegacyCommands: applyLegacyCommands
            )
            let finalModelUsed: TouchUpProcessor.ModelUsed = (
                reportedModelUsed == .quality && singlePass.modelUsed == .light
            ) ? .quality : singlePass.modelUsed
            let isOffWireMode = (parsedMode == .off)
            return TouchUpProcessor.ProcessResult(
                text: singlePass.text,
                keepDecisions: singlePass.keepDecisions,
                modelUsed: finalModelUsed,
                latencyMs: singlePass.latencyMs,
                fallbackReason: fallbackReasonOverride ?? singlePass.fallbackReason,
                structureKind: isOffWireMode ? StructureKind.prose.rawValue : nil,
                structureItemCount: nil,
                stage1Used: isOffWireMode ? false : nil
            )
        }

        let startTime = CFAbsoluteTimeGetCurrent()
        let resolvedScenario = contextScenario?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? "prose"
        let resolvedBulletStyle = BulletStyle(rawWireValue: bulletStyle)
        let resolvedPushToTalk = isPushToTalk ?? false

        // Frozen L0 whole-sentence spoken punctuation rule (runs on both Light 0.8B
        // and Quality 4B on replacement-free requests whenever legacy regex commands
        // are disabled and mode != .off).
        let workingText: String = (replacements.isEmpty && !applyLegacyCommands)
            ? StandaloneSpokenPunctuation.apply(to: text, scenario: resolvedScenario)
            : text

        var verifiedPlan: StructuredUtterancePlan?
        var stage1Used = false

        // Gate Stage-0 / Stage-1 strictly on replacement-free requests and when
        // legacy regex spoken punctuation is disabled (applyLegacyCommands == false).
        if replacements.isEmpty && !applyLegacyCommands {
            let decision = Stage0StructureGate.decide(
                text: workingText,
                scenario: resolvedScenario,
                mode: activeStructureMode,
                isPushToTalk: resolvedPushToTalk,
                hasNavaStructure: hasNavaStructure
            )

            switch decision {
            case .skip:
                verifiedPlan = nil
            case .explicitSplit(let splitPlan):
                if StructureLosslessGuard.verify(raw: workingText, plan: splitPlan) {
                    verifiedPlan = splitPlan
                } else {
                    verifiedPlan = nil
                }
            case .runStage1Model:
                if hasNavaStructure {
                    let stage1UserPrompt = YoozPrompts.navaStructureUserMessage(
                        scenario: resolvedScenario,
                        transcript: workingText
                    )
                    do {
                        let rawStage1 = try await generateStage1WithTimeout(
                            backend: targetModel,
                            prompt: stage1UserPrompt,
                            workloadClass: workloadClass,
                            timeoutSeconds: EngineConfig.stage1StructureTimeoutSeconds()
                        )
                        if let parsedPlan = StructurePipeline.parseStructuredPlan(rawStage1) {
                            stage1Used = true
                            if parsedPlan.kind != .prose,
                               StructureLosslessGuard.verify(raw: workingText, plan: parsedPlan) {
                                verifiedPlan = parsedPlan
                            } else {
                                verifiedPlan = nil
                            }
                        } else {
                            touchUpEngineLogger.debug("Stage-1 returned unparsable output; failing open to prose")
                            verifiedPlan = nil
                            stage1Used = false
                        }
                    } catch let error as GuardError {
                        throw error
                    } catch is CancellationError {
                        touchUpEngineLogger.debug("Stage-1 structure generation cancelled; failing open to skip")
                        verifiedPlan = nil
                        stage1Used = false
                    } catch {
                        touchUpEngineLogger.debug("Stage-1 structure generation fell back to skip: \(error.localizedDescription)")
                        verifiedPlan = nil
                        stage1Used = false
                    }
                } else {
                    verifiedPlan = nil
                }
            }
        }

        if Task.isCancelled {
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: text,
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: latencyMs,
                fallbackReason: "Generation cancelled",
                structureKind: StructureKind.prose.rawValue,
                structureItemCount: nil,
                stage1Used: stage1Used
            )
        }

        if let plan = verifiedPlan, plan.kind != .prose, replacements.isEmpty {
            do {
                let polishedLead: String?
                if let lead = plan.lead {
                    polishedLead = try await polishStructureSegment(
                        lead,
                        backend: targetModel,
                        proofreadPrompt: proofreadPrompt,
                        workloadClass: workloadClass,
                        adapterId: touchUpAdapterId
                    )
                } else {
                    polishedLead = nil
                }

                var polishedItems: [String] = []
                polishedItems.reserveCapacity(plan.items.count)
                for item in plan.items {
                    let polished = try await polishStructureSegment(
                        item,
                        backend: targetModel,
                        proofreadPrompt: proofreadPrompt,
                        workloadClass: workloadClass,
                        adapterId: touchUpAdapterId
                    )
                    polishedItems.append(polished)
                }

                let polishedTail: String?
                if let tail = plan.tail {
                    polishedTail = try await polishStructureSegment(
                        tail,
                        backend: targetModel,
                        proofreadPrompt: proofreadPrompt,
                        workloadClass: workloadClass,
                        adapterId: touchUpAdapterId
                    )
                } else {
                    polishedTail = nil
                }

                let rendered = StructuredFormatRenderer.render(
                    plan: plan,
                    polishedLead: polishedLead,
                    polishedItems: polishedItems,
                    polishedTail: polishedTail,
                    scenario: resolvedScenario,
                    bulletStyle: resolvedBulletStyle
                )
                let renderedItemCount = polishedItems
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                    .count
                let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
                return TouchUpProcessor.ProcessResult(
                    text: rendered,
                    keepDecisions: [],
                    modelUsed: reportedModelUsed,
                    latencyMs: latencyMs,
                    fallbackReason: fallbackReasonOverride,
                    structureKind: plan.kind.rawValue,
                    structureItemCount: renderedItemCount > 0 ? renderedItemCount : nil,
                    stage1Used: stage1Used
                )
            } catch let error as GuardError {
                throw error
            } catch is CancellationError {
                let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
                return TouchUpProcessor.ProcessResult(
                    text: text,
                    keepDecisions: [],
                    modelUsed: .fallbackRegex,
                    latencyMs: latencyMs,
                    fallbackReason: "Generation cancelled",
                    structureKind: StructureKind.prose.rawValue,
                    structureItemCount: nil,
                    stage1Used: stage1Used
                )
            } catch {
                touchUpEngineLogger.warning("Stage-2A per-item loop failed, falling back to single-pass: \(error.localizedDescription)")
            }
        }

        // Plain prose, `.skip`, or fail-open fallback: run exact single-pass Touch-Up path.
        let singlePass = try await TouchUpProcessor.process(
            text: workingText,
            replacements: replacements,
            lightModel: lightModel,
            qualityModel: targetModel,
            proofreadPrompt: proofreadPrompt,
            workloadClass: workloadClass,
            adapterId: touchUpAdapterId,
            applyLegacyCommands: applyLegacyCommands
        )
        let finalModelUsed: TouchUpProcessor.ModelUsed = (
            reportedModelUsed == .quality && singlePass.modelUsed == .light
        ) ? .quality : singlePass.modelUsed
        return TouchUpProcessor.ProcessResult(
            text: singlePass.text,
            keepDecisions: singlePass.keepDecisions,
            modelUsed: finalModelUsed,
            latencyMs: singlePass.latencyMs,
            fallbackReason: fallbackReasonOverride ?? singlePass.fallbackReason,
            structureKind: StructureKind.prose.rawValue,
            structureItemCount: nil,
            stage1Used: stage1Used
        )
    }

    private func polishStructureSegment(
        _ segment: String,
        backend: any LLMBackend,
        proofreadPrompt: String,
        workloadClass: MLXWorkloadClass,
        adapterId: String?
    ) async throws -> String {
        let rawResponse = try await backend.generate(
            prompt: segment,
            systemPrompt: proofreadPrompt,
            workloadClass: workloadClass,
            postProcess: true,
            adapterId: adapterId
        )
        let parsed = parseProofreadResponse(rawResponse, fallback: segment).text
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return parsed.isEmpty ? segment : parsed
    }

    private func generateStage1WithTimeout(
        backend: any LLMBackend,
        prompt: String,
        workloadClass: MLXWorkloadClass,
        timeoutSeconds: Double
    ) async throws -> String {
        try await withThrowingTaskGroup(of: String.self) { group in
            group.addTask {
                try await backend.generate(
                    prompt: prompt,
                    systemPrompt: YoozPrompts.navaStructure,
                    workloadClass: workloadClass,
                    postProcess: false,
                    adapterId: "nava-structure"
                )
            }
            group.addTask {
                let nanos = UInt64(max(0.01, timeoutSeconds) * 1_000_000_000)
                try await Task.sleep(nanoseconds: nanos)
                throw LLMError.generationFailed("Stage-1 structure timeout after \(timeoutSeconds)s")
            }
            guard let first = try await group.next() else {
                throw LLMError.generationFailed("Stage-1 structure returned no result")
            }
            group.cancelAll()
            return first
        }
    }
}
