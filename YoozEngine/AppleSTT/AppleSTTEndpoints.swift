// AppleSTTEndpoints.swift
// AppleSTTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import YoozEngineWire

/// Shared Apple STT wire operations and Lite-variant table endpoints.
///
/// Used in two ways:
/// 1. Full/Whisper/InProcess builds inject `status`, `load`, and `batch` into
///    `STTEndpoints` (`STTModule`) so `STTModule` never takes a dependency on
///    `AppleSTTModule` while both transports share one Apple STT handler body.
/// 2. Lite builds (no `STTModule`, only `AppleSTTModule`) bind `liteEndpoints`
///    directly onto `EndpointTable`.
public enum AppleSTTEndpoints {
    /// The typed wire error for "macOS has no on-device model for this
    /// language", or `nil` when `error` is anything else. Every Apple STT path
    /// (load, batch, and streaming on all transports) goes through this, so a
    /// client can branch on one code, `STTErrorCode.onDeviceModelUnavailable`.
    public static func onDeviceRefusal(for error: Error) -> WireError? {
        guard case AppleSTTError.onDeviceModelUnavailable = error else { return nil }
        return WireError(
            status: 501,
            code: STTErrorCode.onDeviceModelUnavailable,
            message: error.localizedDescription
        )
    }

    /// Current `STTStatus` for `AppleSTTEngine.shared`.
    public static func status() async throws -> STTStatus {
        guard await ModuleRegistry.shared.isBundled("apple_stt") else {
            throw WireError(
                status: 501,
                code: "module_not_bundled",
                message: "Module 'apple_stt' not bundled in this build variant (\(BuildVariant.current.rawValue))"
            )
        }
        let engine = AppleSTTEngine.shared
        let loaded = await engine.isLoaded
        let lang = await engine.currentLanguage
        let streaming = await engine.isStreaming
        return STTStatus(
            loaded: loaded,
            language: loaded ? lang.rawValue : nil,
            streaming: streaming,
            progress: nil,
            state: loaded ? .ready : .idle,
            lastError: nil
        )
    }

    /// Start / load `AppleSTTEngine.shared` for `languageCode`.
    public static func load(languageCode: String) async throws {
        guard let appleLang = AppleSTTLanguage.from(rawCode: languageCode) else {
            throw WireError(
                status: 400,
                code: "invalid_language",
                message: "Language '\(languageCode)' is not supported by Apple STT"
            )
        }
        do {
            try await AppleSTTEngine.shared.start(language: appleLang)
        } catch {
            throw onDeviceRefusal(for: error) ?? WireError(
                status: 500,
                code: "apple_stt_start_failed",
                message: error.localizedDescription
            )
        }
    }

    /// Batch transcribe via `AppleSTTEngine.shared`.
    public static func batch(
        samples: [Float],
        languageCode: String,
        aligned: Bool,
        context: STTContext?
    ) async throws -> YoozEngineWire.TranscriptionResult {
        guard await ModuleRegistry.shared.isBundled("apple_stt") else {
            throw WireError(
                status: 501,
                code: "module_not_bundled",
                message: "Module 'apple_stt' not bundled in this build variant (\(BuildVariant.current.rawValue))"
            )
        }
        guard let language = AppleSTTLanguage.from(rawCode: languageCode) else {
            throw WireError(
                status: 400,
                code: "invalid_language",
                message: "Unknown language for Apple STT: \(languageCode)"
            )
        }
        let engine = AppleSTTEngine.shared
        do {
            try await engine.start(language: language)
        } catch {
            throw onDeviceRefusal(for: error) ?? WireError(
                status: 500,
                code: "apple_stt_start_failed",
                message: error.localizedDescription
            )
        }
        do {
            if aligned {
                let result = try await engine.batchTranscribeAligned(
                    samples: samples,
                    context: context
                )
                let wireTokens = result.tokens.map {
                    AlignedToken(text: $0.text, start: $0.start, end: $0.end)
                }
                return YoozEngineWire.TranscriptionResult(
                    text: result.transcription,
                    finalized: result.transcription,
                    draft: "",
                    language: language.rawValue,
                    tokens: wireTokens
                )
            }
            let text = try await engine.batchTranscribe(samples: samples, context: context)
            return YoozEngineWire.TranscriptionResult(
                text: text,
                finalized: text,
                draft: "",
                language: language.rawValue
            )
        } catch {
            throw onDeviceRefusal(for: error) ?? WireError(
                status: 500,
                code: "apple_stt_failed",
                message: error.localizedDescription
            )
        }
    }

    /// Lite-variant STT endpoints (when `STTModule` is not linked and
    /// `AppleSTTModule` is the sole speech engine).
    public static func liteEndpoints(
        onBackendSelected: (@Sendable () async -> Void)? = nil
    ) -> [Endpoint] {
        [
            Endpoint(EndpointSpecs.sttEngine) { _ in
                let loaded = await AppleSTTEngine.shared.isLoaded
                return try WireResponse.json(STTBackendsResponse(
                    backends: [appleBackendInfo(activeLoaded: loaded)],
                    activeId: "apple_stt"
                ))
            },
            Endpoint(EndpointSpecs.sttSetEngine) { request in
                let body: LegacySTTSetBackendRequest
                do {
                    body = try JSONDecoder().decode(LegacySTTSetBackendRequest.self, from: request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }
                let resolvedID = try body.resolveBackendID()
                guard resolvedID == "apple_stt" else {
                    throw WireError(
                        status: 400,
                        code: "invalid_model",
                        message: "Unknown engine '\(resolvedID)'. Available: apple_stt"
                    )
                }
                await onBackendSelected?()
                let loaded = await AppleSTTEngine.shared.isLoaded
                return try WireResponse.json(appleBackendInfo(activeLoaded: loaded))
            },
            Endpoint(EndpointSpecs.sttLanguages) { _ in
                guard await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return try WireResponse.moduleNotBundled("apple_stt")
                }
                let languages = AppleSTTLanguage.allCases.map { lang in
                    STTLanguageInfo(
                        code: lang.rawValue,
                        name: lang.rawValue.uppercased(),
                        implemented: AppleSTTBackend.isAvailable(localeIdentifier: lang.bcp47),
                        family: "apple"
                    )
                }
                return try WireResponse.json(STTLanguagesResponse(languages: languages))
            },
            Endpoint(EndpointSpecs.sttStatus) { _ in
                guard await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return try WireResponse.moduleNotBundled("apple_stt")
                }
                return try WireResponse.json(try await status())
            },
            Endpoint(EndpointSpecs.sttLoad) { _ in
                try WireResponse.moduleNotBundled("stt")
            },
            Endpoint(EndpointSpecs.sttBatch) { request in
                guard await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return try WireResponse.moduleNotBundled("apple_stt")
                }
                let body: BatchSTTRequest
                do {
                    body = try BatchSTTRequest.decodeWire(request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }
                if let expected = body.expectedBackend, expected != "apple_stt" {
                    throw WireError(
                        status: 409,
                        code: "backend_mismatch",
                        message: "Expected STT backend '\(expected)' but active backend is 'apple_stt'"
                    )
                }
                let result = try await batch(
                    samples: body.samples,
                    languageCode: body.language,
                    aligned: body.aligned == true,
                    context: body.context?.validated()
                )
                return try WireResponse.json(result)
            },
        ]
    }

    private static func appleBackendInfo(activeLoaded: Bool) -> STTBackendInfo {
        STTBackendInfo(
            id: "apple_stt",
            displayName: "Apple Speech (On-device)",
            description: "On-device, no download",
            tier: .premium,
            sizeBytes: nil,
            loadState: activeLoaded ? .loaded : .available,
            isActive: true,
            supportsBatch: true,
            supportsStreaming: false,
            supportedLanguages: AppleSTTLanguage.allCases.map(\.rawValue)
        )
    }
}
