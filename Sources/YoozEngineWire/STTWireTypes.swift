// STTWireTypes.swift
// YoozEngineWire
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

// MARK: - STT Backend Picker (canonical module-picker pattern, second
// adopter; AGENTS.md "Module model picker pattern"). Single definition —
// previously separate copies in `YoozEngine/Server/APITypes.swift` (server)
// and `YoozEngineClient/Types/STTTypes.swift` (SDK).

/// One STT backend in the picker. Canonical fields mirror
/// `TouchUpModelInfo`; STT-specific capability flags ride along
/// as optional extensions per AGENTS.md "Module-specific picker
/// extensions". The extensions are `Optional` on the wire so a
/// future engine that drops a capability (e.g. once every backend
/// streams, `supportsStreaming` becomes meaningless) does not
/// brick older SDK consumers.
public struct STTBackendInfo: Codable, Sendable, Equatable {
    /// Stable wire id (e.g. `parakeet`, `fast_conformer`,
    /// `apple_stt`, `qwen3_asr_preview`). Matches
    /// `STTBackendID.rawValue`.
    public let id: String
    /// Picker-visible name.
    public let displayName: String
    /// One-line subtitle for picker UX.
    public let description: String
    /// Coarse tier (`light` / `quality` / `premium` / `unknown`).
    /// MLX backends report `.quality`; Apple STT reports `.premium`
    /// (OS-provided); preview backends report `.unknown` so the UI
    /// can render a "preview" hint without inventing a new tier.
    public let tier: ModelTier
    /// Approximate first-run download size. `nil` for backends
    /// that do not require a download (Apple, bundled MLX).
    public let sizeBytes: Int64?
    /// Lifecycle state. Same total ordering as TouchUp picker.
    public let loadState: ModelLoadState
    /// Whether `/v1/stt/batch` + `/v1/stt/stream` currently route
    /// through this backend. Exactly one row per response has
    /// `isActive == true`.
    public let isActive: Bool
    /// Fraction-completed [0, 1) while THIS backend's weights are being
    /// fetched, else nil (engine#291). Lets a picker scope a progress row to
    /// the right backend instead of reading an engine-wide value, matching
    /// the touch-up picker's per-row `downloadProgress` (engine#292).
    public let downloadProgress: Double?
    public let supportsBatch: Bool?
    public let supportsStreaming: Bool?
    public let supportedLanguages: [String]?

    public init(
        id: String,
        displayName: String,
        description: String,
        tier: ModelTier,
        sizeBytes: Int64?,
        loadState: ModelLoadState,
        isActive: Bool,
        downloadProgress: Double? = nil,
        supportsBatch: Bool? = nil,
        supportsStreaming: Bool? = nil,
        supportedLanguages: [String]? = nil
    ) {
        self.id = id
        self.displayName = displayName
        self.description = description
        self.tier = tier
        self.sizeBytes = sizeBytes
        self.loadState = loadState
        self.isActive = isActive
        self.downloadProgress = downloadProgress
        self.supportsBatch = supportsBatch
        self.supportsStreaming = supportsStreaming
        self.supportedLanguages = supportedLanguages
    }
}

/// Response for `GET /v1/stt/engine`. `activeId` is the id of the
/// entry where `isActive == true`.
public struct STTBackendsResponse: Codable, Sendable, Equatable {
    public let backends: [STTBackendInfo]
    public let activeId: String

    public init(backends: [STTBackendInfo], activeId: String) {
        self.backends = backends
        self.activeId = activeId
    }
}

/// Request body for `POST /v1/stt/engine`. The legacy `engine` fallback
/// field pre-#99 clients post is a server-only decode concern — see
/// `LegacySTTSetBackendRequest` in `YoozEngine/Server/APITypes.swift` — not
/// part of this canonical shared shape.
public struct STTSetBackendRequest: Codable, Sendable, Equatable {
    public let id: String
    public let preload: Bool?

    public init(id: String, preload: Bool? = nil) {
        self.id = id
        self.preload = preload
    }
}

// MARK: - Status / languages

/// Response body for `GET /v1/stt/status`. Shape parity with `LLMStatus` so
/// consumer apps can template a single progress-banner view-model over both
/// endpoints.
public struct STTStatus: Codable, Sendable, Equatable {
    public let loaded: Bool
    public let language: String?
    public let streaming: Bool
    /// Fraction-completed [0.0, 1.0] for an in-progress HF model
    /// download. `nil` when no download is in flight (idle, loaded,
    /// or Apple STT — which has no HF pull).
    public let progress: Double?
    /// Lifecycle state for the active STT backend (engine#125). `nil`
    /// on builds that predate the fire-and-forget rollout.
    public let state: LoadState?
    /// Human-readable error message when `state == .failed`. `nil`
    /// in every other state.
    public let lastError: String?
    /// Active encoder backend for Parakeet/Conformer STT (ENG-601b):
    /// `"coreml_ane"` when `CoreMLParakeetEncoder` is active for `.parakeet`,
    /// `"mlx_gpu"` when MLX `Conformer` is active, or `nil` when unloaded /
    /// not applicable. Omitted on encode when `nil` so legacy wire payloads
    /// stay byte-identical.
    public let encoderBackend: String?

    public init(
        loaded: Bool,
        language: String?,
        streaming: Bool,
        progress: Double? = nil,
        state: LoadState? = nil,
        lastError: String? = nil,
        encoderBackend: String? = nil
    ) {
        self.loaded = loaded
        self.language = language
        self.streaming = streaming
        self.progress = progress
        self.state = state
        self.lastError = lastError
        self.encoderBackend = encoderBackend
    }

    private enum CodingKeys: String, CodingKey {
        case loaded, language, streaming, progress, state, lastError, encoderBackend
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(loaded, forKey: .loaded)
        try container.encodeIfPresent(language, forKey: .language)
        try container.encode(streaming, forKey: .streaming)
        try container.encodeIfPresent(progress, forKey: .progress)
        try container.encodeIfPresent(state, forKey: .state)
        try container.encodeIfPresent(lastError, forKey: .lastError)
        try container.encodeIfPresent(encoderBackend, forKey: .encoderBackend)
    }
}

public struct STTLanguageInfo: Codable, Sendable, Equatable {
    public let code: String
    public let name: String
    public let implemented: Bool
    public let family: String

    public init(code: String, name: String, implemented: Bool, family: String) {
        self.code = code
        self.name = name
        self.implemented = implemented
        self.family = family
    }
}

public struct STTLanguagesResponse: Codable, Sendable, Equatable {
    public let languages: [STTLanguageInfo]

    public init(languages: [STTLanguageInfo]) {
        self.languages = languages
    }
}

// MARK: - Load / batch requests

/// Request body for `POST /v1/stt/load`.
///
/// `language` is non-optional with a decode-side default: a body that omits
/// the key decodes as `"en"`. That bakes the "missing language means
/// English" rule — which the loopback server has always applied — into the
/// type itself, so every transport (loopback, in-process, future XPC)
/// behaves identically by construction instead of each handler re-deciding
/// what absence means (#225 review). SDK callers always supply a language;
/// the default only fires for hand-rolled callers.
public struct STTLoadRequest: Codable, Sendable, Equatable {
    public let language: String
    /// When true (or unset), the engine fetches the model from Hugging Face
    /// if no local snapshot is staged. When false, the load fails with
    /// `model_not_cached` rather than touching the network.
    public let allowFetch: Bool?

    public init(language: String = "en", allowFetch: Bool? = nil) {
        self.language = language
        self.allowFetch = allowFetch
    }

    private enum CodingKeys: String, CodingKey {
        case language, allowFetch
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.language = try container.decodeIfPresent(String.self, forKey: .language) ?? "en"
        self.allowFetch = try container.decodeIfPresent(Bool.self, forKey: .allowFetch)
    }
}

// MARK: - Contextual biasing metadata

/// Optional per-request / per-session contextual biasing metadata for STT
/// (engine#320, Epic 2 E2.4a).
///
/// Privacy: `CustomStringConvertible`, `CustomDebugStringConvertible`, and
/// `CustomReflectable` intentionally redact all raw vocabulary terms and domain
/// hints so accidental string interpolation, debug logs, or `dump(_:)` never
/// leak user vocabulary into logs.
public struct STTContext: Codable, Sendable, Equatable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    /// Maximum number of hotword terms retained by ``validated()``.
    public static let maxHotwords = 50
    /// Maximum character count per hotword term retained by ``validated()``.
    public static let maxHotwordLength = 40

    /// Optional list of domain/user terms to bias recognition toward.
    /// Use ``validated()`` to enforce the 50-term / 40-char cap.
    public let hotwords: [String]?
    /// Optional coarse domain hint (e.g. `"code_editor"`, `"terminal"`, `"prose"`).
    public let domainHint: String?
    /// Monotonic session generation counter used to bind fresh context on
    /// prewarmed streams and reject stale context across recording boundaries.
    public let sessionGeneration: UInt64?

    public init(
        hotwords: [String]? = nil,
        domainHint: String? = nil,
        sessionGeneration: UInt64? = nil
    ) {
        self.hotwords = hotwords
        self.domainHint = domainHint
        self.sessionGeneration = sessionGeneration
    }

    /// Returns a sanitized copy with `hotwords` trimmed of surrounding
    /// whitespace, empty terms dropped, each term capped at
    /// ``maxHotwordLength`` (40) characters, and the list capped at
    /// ``maxHotwords`` (50) terms. Returns `nil` for `hotwords` if the input
    /// was `nil` or no non-empty terms remain.
    public func validated() -> STTContext {
        let sanitizedHotwords: [String]? = hotwords.flatMap { terms in
            var result: [String] = []
            result.reserveCapacity(min(terms.count, Self.maxHotwords))
            for raw in terms {
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                result.append(String(trimmed.prefix(Self.maxHotwordLength)))
                if result.count >= Self.maxHotwords {
                    break
                }
            }
            return result.isEmpty ? nil : result
        }
        return STTContext(
            hotwords: sanitizedHotwords,
            domainHint: domainHint,
            sessionGeneration: sessionGeneration
        )
    }

    /// Redacted summary: counts and generation only, never raw vocabulary.
    public var description: String {
        let count = hotwords?.count ?? 0
        let gen = sessionGeneration.map(String.init) ?? "nil"
        return "STTContext(hotwords: \(count), gen: \(gen))"
    }

    /// Redacted debug summary: identical to ``description`` so debug logs
    /// never leak raw vocabulary.
    public var debugDescription: String {
        description
    }

    /// Redacted mirror so `dump(_:)` and reflection-based loggers expose
    /// counts and generation only, never raw vocabulary or domain hints.
    public var customMirror: Mirror {
        Mirror(
            self,
            children: [
                "hotwordCount": hotwords?.count ?? 0,
                "hasDomainHint": domainHint != nil,
                "sessionGeneration": sessionGeneration as Any,
            ],
            displayStyle: .struct
        )
    }

    private enum CodingKeys: String, CodingKey {
        case hotwords
        case domainHint
        case sessionGeneration
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encodeIfPresent(hotwords, forKey: .hotwords)
        try container.encodeIfPresent(domainHint, forKey: .domainHint)
        try container.encodeIfPresent(sessionGeneration, forKey: .sessionGeneration)
    }
}

/// Stable `code` values of STT errors that clients are expected to branch on
/// (`YoozEngineError.serverError(statusCode:code:message:)`).
public enum STTErrorCode {
    /// Apple Speech is active but macOS has no on-device model for the
    /// requested language. The engine refuses instead of letting macOS send
    /// the audio to Apple's servers; nothing was transcribed. Offer another
    /// backend. Branch on the code, not the status: REST and in-process report
    /// 501, a WebSocket stream reports 400.
    public static let onDeviceModelUnavailable = "on_device_model_unavailable"
}

/// Request body for `POST /v1/stt/batch`.
///
/// `language`/`mode` are non-optional with decode-side defaults (`"en"` /
/// `"normal"`) — same transport-parity-by-construction rationale as
/// `STTLoadRequest`. `aligned` and `context` stay true optionals: absence
/// means unset, and both are omitted on encode when `nil` so legacy
/// clients/servers see byte-identical traffic.
public struct BatchSTTRequest: Codable, Sendable, Equatable {
    /// Explicit wire intent value opting an EN Parakeet TDT v3 final PTT batch
    /// request into frozen Track C2.2 contextual biasing (DEC-301 / ENG-305).
    public static let enPTTFinalBiasingIntent = "en_ptt_final"

    /// Explicit wire intent value opting a Qwen3-ASR batch request into frozen
    /// Track C1 contextual prompt conditioning (ENG-501).
    public static let qwenBatchContextBiasingIntent = "qwen_batch_context"

    public let samples: [Float]
    public let language: String
    public let mode: String
    /// Opt-in flag for per-token alignment in the response. Omitted on the
    /// wire when `nil` so old clients/servers stay byte-identical.
    public let aligned: Bool?
    /// Optional per-request contextual biasing metadata (engine#320).
    /// Omitted on the wire when `nil` for legacy JSON compatibility.
    public let context: STTContext?
    /// Optional explicit contextual-biasing intent (`"en_ptt_final"` for EN
    /// Parakeet TDT v3 final PTT batch opt-in; `"qwen_batch_context"` for
    /// Qwen3-ASR Track C1 batch opt-in). Nil unless the caller explicitly opts
    /// in; omitted on encode when `nil` so legacy wire payloads stay
    /// byte-identical. Absent or unknown values take the unbiased path.
    public let biasingIntent: String?
    /// Optional atomic backend guard (e.g. `"parakeet"`, `"qwen3_asr_preview"`,
    /// `"apple_stt"`). When non-nil, the server verifies the active backend
    /// matches before running transcription and fails fast with HTTP 409
    /// `backend_mismatch` on mismatch. Omitted on JSON encode when `nil` so
    /// legacy wire payloads stay byte-identical.
    public let expectedBackend: String?

    /// 4-byte ASCII magic header (`"YPCM"`) identifying binary Float32 PCM
    /// wire framing for `POST /v1/stt/batch`.
    public static let binaryWireMagic: [UInt8] = [0x59, 0x50, 0x43, 0x4D]

    /// Upper bound on the JSON metadata header size in binary wire frames
    /// (guards against malformed/corrupted length prefixes).
    private static let maxBinaryMetadataBytes = 1024 * 1024

    public init(
        samples: [Float],
        language: String = "en",
        mode: String = "normal",
        aligned: Bool? = nil,
        context: STTContext? = nil,
        biasingIntent: String? = nil,
        expectedBackend: String?
    ) {
        self.samples = samples
        self.language = language
        self.mode = mode
        self.aligned = aligned
        self.context = context
        self.biasingIntent = biasingIntent
        self.expectedBackend = expectedBackend
    }

    /// Source-compatible forwarding overload preserving the 6-argument
    /// initializer signature for typed function references and callers that
    /// omit `expectedBackend`.
    public init(
        samples: [Float],
        language: String = "en",
        mode: String = "normal",
        aligned: Bool? = nil,
        context: STTContext? = nil,
        biasingIntent: String?
    ) {
        self.init(
            samples: samples,
            language: language,
            mode: mode,
            aligned: aligned,
            context: context,
            biasingIntent: biasingIntent,
            expectedBackend: nil
        )
    }

    /// Source-compatible forwarding overload preserving the ENG-201
    /// 5-argument initializer signature for typed function references and
    /// callers that omit `biasingIntent` and `expectedBackend`.
    public init(
        samples: [Float],
        language: String = "en",
        mode: String = "normal",
        aligned: Bool? = nil,
        context: STTContext?
    ) {
        self.init(
            samples: samples,
            language: language,
            mode: mode,
            aligned: aligned,
            context: context,
            biasingIntent: nil,
            expectedBackend: nil
        )
    }

    /// Source-compatible forwarding overload preserving the pre-ENG-201
    /// initializer signature for typed function references and callers that
    /// omit `context`, `biasingIntent`, and `expectedBackend`.
    public init(
        samples: [Float],
        language: String = "en",
        mode: String = "normal",
        aligned: Bool? = nil
    ) {
        self.init(
            samples: samples,
            language: language,
            mode: mode,
            aligned: aligned,
            context: nil,
            biasingIntent: nil,
            expectedBackend: nil
        )
    }

    private enum CodingKeys: String, CodingKey {
        case samples, language, mode, aligned, context, biasingIntent, expectedBackend
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.samples = try container.decode([Float].self, forKey: .samples)
        self.language = try container.decodeIfPresent(String.self, forKey: .language) ?? "en"
        self.mode = try container.decodeIfPresent(String.self, forKey: .mode) ?? "normal"
        self.aligned = try container.decodeIfPresent(Bool.self, forKey: .aligned)
        self.context = try container.decodeIfPresent(STTContext.self, forKey: .context)
        self.biasingIntent = try container.decodeIfPresent(String.self, forKey: .biasingIntent)
        self.expectedBackend = try container.decodeIfPresent(String.self, forKey: .expectedBackend)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(samples, forKey: .samples)
        try container.encode(language, forKey: .language)
        try container.encode(mode, forKey: .mode)
        try container.encodeIfPresent(aligned, forKey: .aligned)
        try container.encodeIfPresent(context, forKey: .context)
        try container.encodeIfPresent(biasingIntent, forKey: .biasingIntent)
        try container.encodeIfPresent(expectedBackend, forKey: .expectedBackend)
    }

    private struct BinaryWireMetadata: Codable {
        let language: String
        let mode: String
        let aligned: Bool?
        let context: STTContext?
        let biasingIntent: String?
        let expectedBackend: String?
        let sampleCount: Int

        private enum CodingKeys: String, CodingKey {
            case language, mode, aligned, context, biasingIntent, expectedBackend, sampleCount
        }

        init(
            language: String,
            mode: String,
            aligned: Bool?,
            context: STTContext?,
            biasingIntent: String?,
            expectedBackend: String?,
            sampleCount: Int
        ) {
            self.language = language
            self.mode = mode
            self.aligned = aligned
            self.context = context
            self.biasingIntent = biasingIntent
            self.expectedBackend = expectedBackend
            self.sampleCount = sampleCount
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            self.language = try container.decodeIfPresent(String.self, forKey: .language) ?? "en"
            self.mode = try container.decodeIfPresent(String.self, forKey: .mode) ?? "normal"
            self.aligned = try container.decodeIfPresent(Bool.self, forKey: .aligned)
            self.context = try container.decodeIfPresent(STTContext.self, forKey: .context)
            self.biasingIntent = try container.decodeIfPresent(String.self, forKey: .biasingIntent)
            self.expectedBackend = try container.decodeIfPresent(String.self, forKey: .expectedBackend)
            self.sampleCount = try container.decode(Int.self, forKey: .sampleCount)
        }

        func encode(to encoder: Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(language, forKey: .language)
            try container.encode(mode, forKey: .mode)
            try container.encodeIfPresent(aligned, forKey: .aligned)
            try container.encodeIfPresent(context, forKey: .context)
            try container.encodeIfPresent(biasingIntent, forKey: .biasingIntent)
            try container.encodeIfPresent(expectedBackend, forKey: .expectedBackend)
            try container.encode(sampleCount, forKey: .sampleCount)
        }
    }

    /// Encode this request into the compact `"YPCM"` binary Float32 PCM wire
    /// format:
    /// `4-byte ASCII "YPCM"` + `4-byte LE UInt32 metadataLength`
    /// + `UTF-8 JSON metadata` + `raw LE IEEE-754 Float32 PCM (sampleCount * 4 bytes)`.
    public func encodeBinaryWire() throws -> Data {
        let metadata = BinaryWireMetadata(
            language: language,
            mode: mode,
            aligned: aligned,
            context: context,
            biasingIntent: biasingIntent,
            expectedBackend: expectedBackend,
            sampleCount: samples.count
        )
        let metadataBytes = try JSONEncoder().encode(metadata)
        guard metadataBytes.count <= Self.maxBinaryMetadataBytes else {
            throw EncodingError.invalidValue(
                metadataBytes.count,
                EncodingError.Context(
                    codingPath: [],
                    debugDescription: "YPCM metadata length \(metadataBytes.count) exceeds maximum \(Self.maxBinaryMetadataBytes)"
                )
            )
        }

        let (pcmByteCount, overflow) = samples.count.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        guard !overflow else {
            throw EncodingError.invalidValue(
                samples.count,
                EncodingError.Context(codingPath: [], debugDescription: "YPCM sampleCount overflow")
            )
        }

        var output = Data()
        output.reserveCapacity(8 + metadataBytes.count + pcmByteCount)
        output.append(contentsOf: Self.binaryWireMagic)
        var metaLengthLE = UInt32(metadataBytes.count).littleEndian
        withUnsafeBytes(of: &metaLengthLE) { output.append(contentsOf: $0) }
        output.append(metadataBytes)

        if !samples.isEmpty {
            #if _endian(little)
            samples.withUnsafeBytes { raw in
                output.append(contentsOf: raw)
            }
            #else
            for sample in samples {
                var bits = sample.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { output.append(contentsOf: $0) }
            }
            #endif
        }

        return output
    }

    /// Decode either the `"YPCM"` binary Float32 PCM wire format or a legacy
    /// UTF-8 JSON `BatchSTTRequest` payload.
    public static func decodeWire(_ data: Data) throws -> BatchSTTRequest {
        let start = data.startIndex
        if data.count >= 4,
           data[start] == binaryWireMagic[0],
           data[data.index(start, offsetBy: 1)] == binaryWireMagic[1],
           data[data.index(start, offsetBy: 2)] == binaryWireMagic[2],
           data[data.index(start, offsetBy: 3)] == binaryWireMagic[3] {
            guard data.count >= 8 else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: [],
                        debugDescription: "Truncated YPCM header: expected at least 8 bytes, got \(data.count)"
                    )
                )
            }

            let b0 = UInt32(data[data.index(start, offsetBy: 4)])
            let b1 = UInt32(data[data.index(start, offsetBy: 5)])
            let b2 = UInt32(data[data.index(start, offsetBy: 6)])
            let b3 = UInt32(data[data.index(start, offsetBy: 7)])
            let rawMetaLength = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

            guard rawMetaLength > 0, rawMetaLength <= UInt32(maxBinaryMetadataBytes) else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: [],
                        debugDescription: "Invalid YPCM metadata length: \(rawMetaLength)"
                    )
                )
            }
            let metaLength = Int(rawMetaLength)
            guard data.count - 8 >= metaLength else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: [],
                        debugDescription: "Truncated YPCM metadata: expected \(metaLength) bytes, got \(data.count - 8)"
                    )
                )
            }

            let metaStart = data.index(start, offsetBy: 8)
            let metaEnd = data.index(metaStart, offsetBy: metaLength)
            let metadata = try JSONDecoder().decode(BinaryWireMetadata.self, from: data[metaStart..<metaEnd])

            guard metadata.sampleCount >= 0 else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: [],
                        debugDescription: "Negative YPCM sampleCount: \(metadata.sampleCount)"
                    )
                )
            }

            let (expectedPCMBytes, overflow) = metadata.sampleCount.multipliedReportingOverflow(
                by: MemoryLayout<Float>.size
            )
            let remainingBytes = data.count - 8 - metaLength
            guard !overflow, remainingBytes == expectedPCMBytes else {
                throw DecodingError.dataCorrupted(
                    DecodingError.Context(
                        codingPath: [],
                        debugDescription: "YPCM PCM byte count mismatch: expected \(expectedPCMBytes), got \(remainingBytes)"
                    )
                )
            }

            let samples: [Float]
            if metadata.sampleCount == 0 {
                samples = []
            } else {
                let pcmSlice = data[metaEnd..<data.endIndex]
                #if _endian(little)
                samples = [Float](unsafeUninitializedCapacity: metadata.sampleCount) { dest, initializedCount in
                    pcmSlice.withUnsafeBytes { raw in
                        UnsafeMutableRawBufferPointer(dest).copyBytes(from: raw)
                    }
                    initializedCount = metadata.sampleCount
                }
                #else
                var decoded: [Float] = []
                decoded.reserveCapacity(metadata.sampleCount)
                var cursor = pcmSlice.startIndex
                for _ in 0..<metadata.sampleCount {
                    let f0 = UInt32(pcmSlice[cursor])
                    let f1 = UInt32(pcmSlice[pcmSlice.index(cursor, offsetBy: 1)])
                    let f2 = UInt32(pcmSlice[pcmSlice.index(cursor, offsetBy: 2)])
                    let f3 = UInt32(pcmSlice[pcmSlice.index(cursor, offsetBy: 3)])
                    decoded.append(Float(bitPattern: f0 | (f1 << 8) | (f2 << 16) | (f3 << 24)))
                    cursor = pcmSlice.index(cursor, offsetBy: 4)
                }
                samples = decoded
                #endif
            }

            return BatchSTTRequest(
                samples: samples,
                language: metadata.language,
                mode: metadata.mode,
                aligned: metadata.aligned,
                context: metadata.context,
                biasingIntent: metadata.biasingIntent,
                expectedBackend: metadata.expectedBackend
            )
        }

        return try JSONDecoder().decode(BatchSTTRequest.self, from: data)
    }
}

// MARK: - Streaming control payloads

/// Wire payload for starting/configuring a streaming STT session
/// (e.g. the initial `"config"` frame on `/v1/stt/stream`, engine#320).
///
/// `context` is optional and omitted on encode when `nil` so legacy stream
/// endpoints see byte-identical `"config"` frames.
public struct STTStreamStartRequest: Codable, Sendable, Equatable {
    public static let expectedType = "config"

    public let type: String
    public let language: String
    public let mode: String
    public let context: STTContext?

    public init(
        language: String = "en",
        mode: String = "normal",
        context: STTContext? = nil
    ) {
        self.type = Self.expectedType
        self.language = language
        self.mode = mode
        self.context = context
    }

    private enum CodingKeys: String, CodingKey {
        case type, language, mode, context
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedType = try container.decode(String.self, forKey: .type)
        guard decodedType == Self.expectedType else {
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: container,
                debugDescription: "Expected stream frame type '\(Self.expectedType)', got '\(decodedType)'"
            )
        }
        self.type = Self.expectedType
        self.language = try container.decodeIfPresent(String.self, forKey: .language) ?? "en"
        self.mode = try container.decodeIfPresent(String.self, forKey: .mode) ?? "normal"
        self.context = try container.decodeIfPresent(STTContext.self, forKey: .context)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(Self.expectedType, forKey: .type)
        try container.encode(language, forKey: .language)
        try container.encode(mode, forKey: .mode)
        try container.encodeIfPresent(context, forKey: .context)
    }
}

/// Wire payload for resetting a live/prewarmed streaming STT session and
/// optionally binding fresh per-recording ``STTContext`` (engine#320).
///
/// Passing `context: nil` clears any previously bound context so prewarmed
/// streams never bleed vocabulary across recordings.
public struct STTStreamResetRequest: Codable, Sendable, Equatable {
    public static let expectedType = "reset"

    public let type: String
    public let context: STTContext?
    /// Optional correlation ID echoed by newer WebSocket servers in reset replies.
    public let resetID: UUID?

    public init(context: STTContext? = nil, resetID: UUID? = nil) {
        self.type = Self.expectedType
        self.context = context
        self.resetID = resetID
    }

    private enum CodingKeys: String, CodingKey {
        case type, context, resetID
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let decodedType = try container.decode(String.self, forKey: .type)
        guard decodedType == Self.expectedType else {
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: container,
                debugDescription: "Expected stream frame type '\(Self.expectedType)', got '\(decodedType)'"
            )
        }
        self.type = Self.expectedType
        self.context = try container.decodeIfPresent(STTContext.self, forKey: .context)
        self.resetID = try container.decodeIfPresent(UUID.self, forKey: .resetID)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(Self.expectedType, forKey: .type)
        try container.encodeIfPresent(context, forKey: .context)
        try container.encodeIfPresent(resetID, forKey: .resetID)
    }
}

// MARK: - Batch transcription

/// A single token from an aligned transcription with start/end timestamps.
///
/// Used by callers that need word- or sub-word-level timing. Timestamps are
/// in seconds from the start of the submitted audio buffer. The shape
/// `text/start/end` is intentionally backend-agnostic: Parakeet +
/// FastConformer surface native TDT token alignments, Apple STT derives them
/// from `SFTranscriptionSegment` (`timestamp` + `duration`).
public struct AlignedToken: Codable, Sendable, Equatable {
    public let text: String
    /// Seconds from start of the audio buffer.
    public let start: Float
    /// Seconds from start of the audio buffer. `end >= start`.
    public let end: Float

    public init(text: String, start: Float, end: Float) {
        self.text = text
        self.start = start
        self.end = end
    }
}

/// Response for `POST /v1/stt/batch`.
public struct TranscriptionResult: Codable, Sendable, Equatable {
    public let text: String
    public let finalized: String
    public let draft: String
    public let language: String?
    /// Aligned tokens with timestamps. Non-nil (possibly empty) on every
    /// response from the `aligned=true` path — the server ships
    /// `"tokens": []` on silent audio rather than omitting the key. `nil`
    /// only on responses from the non-aligned path.
    public let tokens: [AlignedToken]?

    public init(
        text: String,
        finalized: String,
        draft: String,
        language: String? = nil,
        tokens: [AlignedToken]? = nil
    ) {
        self.text = text
        self.finalized = finalized
        self.draft = draft
        self.language = language
        self.tokens = tokens
    }
}

/// Request body for `POST /v1/stt/download` and
/// `POST /v1/stt/download/cancel` (engine#291): fetch a speech backend's
/// weights (or abort the fetch) WITHOUT changing the active selection.
/// `language` selects which repo a multilingual backend pulls; omitted means
/// English. Progress and the terminal outcome arrive via `/v1/events` on the
/// `stt` module with `modelId` set to the backend id.
public struct STTDownloadRequest: Codable, Sendable, Equatable {
    public let id: String
    public let language: String?

    public init(id: String, language: String? = nil) {
        self.id = id
        self.language = language
    }
}

/// Response for the STT download/cancel pair: echoes the backend id and
/// whether a fetch is now in flight for it.
public struct STTDownloadResponse: Codable, Sendable, Equatable {
    public let id: String
    public let downloading: Bool

    public init(id: String, downloading: Bool) {
        self.id = id
        self.downloading = downloading
    }
}
