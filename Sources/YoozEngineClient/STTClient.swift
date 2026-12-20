import Foundation

/// Client for the STT API endpoints.
///
/// Supports batch transcription (REST) and streaming (WebSocket).
public struct STTClient: Sendable {
    private let engine: YoozEngineClient

    init(engine: YoozEngineClient) {
        self.engine = engine
    }

    // MARK: - REST Endpoints

    /// Batch transcribe an audio buffer.
    public func transcribe(
        audioSamples: [Float],
        language: STTLanguage = .english,
        mode: AudioMode = .normal,
        context: STTContext? = nil
    ) async throws -> TranscriptionResult {
        try await transcribe(
            audioSamples: audioSamples, language: language, mode: mode, context: context, biasingIntent: nil
        )
    }

    /// Batch transcribe with an explicit per-request biasing intent
    /// (`BatchSTTRequest.enPTTFinalBiasingIntent` or
    /// `BatchSTTRequest.qwenBatchContextBiasingIntent`).
    public func transcribe(
        audioSamples: [Float],
        language: STTLanguage = .english,
        mode: AudioMode = .normal,
        context: STTContext? = nil,
        biasingIntent: String?
    ) async throws -> TranscriptionResult {
        let request = BatchSTTRequest(
            samples: audioSamples,
            language: language.rawValue,
            mode: mode.rawValue,
            aligned: nil,
            context: context,
            biasingIntent: biasingIntent
        )
        let body = try JSONEncoder().encode(request)
        let data = try await engine.post("/v1/stt/batch", body: body)
        return try JSONDecoder().decode(TranscriptionResult.self, from: data)
    }

    /// Batch transcribe an audio buffer using the compact `"YPCM"` binary
    /// Float32 PCM wire format (`BatchSTTRequest.encodeBinaryWire()`) to
    /// eliminate JSON float encode/decode overhead on large dictation buffers.
    ///
    /// When `expectedBackend` is non-nil, the engine verifies atomically that
    /// the active STT backend matches before running transcription, failing
    /// fast with HTTP 409 `backend_mismatch` on mismatch.
    public func transcribeBinary(
        audioSamples: [Float],
        language: STTLanguage = .english,
        mode: AudioMode = .normal,
        context: STTContext? = nil,
        biasingIntent: String? = nil,
        expectedBackend: String? = nil
    ) async throws -> TranscriptionResult {
        let request = BatchSTTRequest(
            samples: audioSamples,
            language: language.rawValue,
            mode: mode.rawValue,
            aligned: nil,
            context: context,
            biasingIntent: biasingIntent,
            expectedBackend: expectedBackend
        )
        let body = try request.encodeBinaryWire()
        let data = try await engine.post("/v1/stt/batch", body: body)
        return try JSONDecoder().decode(TranscriptionResult.self, from: data)
    }

    /// Batch transcribe with word/token-level timestamps.
    ///
    /// Identical to `transcribe(...)` but sets the server-side `aligned` flag
    /// so the response includes `TranscriptionResult.tokens` — each token's
    /// `start` / `end` is seconds from the start of `audioSamples`. Used by
    /// callers that need chunk-boundary deduplication, subtitle alignment, or
    /// per-word highlighting.
    ///
    /// Supported backends: Parakeet (TDT token alignment), FastConformer, and
    /// Apple STT (derived from `SFTranscriptionSegment`). `tokens` is non-nil
    /// (possibly empty) on every response from this method — the server ships
    /// `"tokens": []` on silent audio rather than omitting the key. Only the
    /// text-only `transcribe(...)` path ever returns `nil` tokens.
    public func batchTranscribeAligned(
        audioSamples: [Float],
        language: STTLanguage = .english,
        mode: AudioMode = .normal,
        context: STTContext? = nil
    ) async throws -> TranscriptionResult {
        try await batchTranscribeAligned(
            audioSamples: audioSamples, language: language, mode: mode, context: context, biasingIntent: nil
        )
    }

    /// Batch transcribe with timestamps and an explicit per-request biasing intent
    /// (`BatchSTTRequest.enPTTFinalBiasingIntent` or
    /// `BatchSTTRequest.qwenBatchContextBiasingIntent`).
    public func batchTranscribeAligned(
        audioSamples: [Float],
        language: STTLanguage = .english,
        mode: AudioMode = .normal,
        context: STTContext? = nil,
        biasingIntent: String?
    ) async throws -> TranscriptionResult {
        let request = BatchSTTRequest(
            samples: audioSamples,
            language: language.rawValue,
            mode: mode.rawValue,
            aligned: true,
            context: context,
            biasingIntent: biasingIntent
        )
        let body = try JSONEncoder().encode(request)
        let data = try await engine.post("/v1/stt/batch", body: body)
        return try JSONDecoder().decode(TranscriptionResult.self, from: data)
    }

    /// Pre-load the STT model for a language. Blocks until the
    /// model is loaded (or the load fails).
    ///
    /// Sends `?wait=true` so the call preserves its pre-engine#125
    /// blocking semantics. New code that wants to dispatch and
    /// poll for completion should call `loadModelAsync(...)` and
    /// poll `/v1/stt/status` for the `state == .ready` transition.
    public func loadModel(language: STTLanguage = .english) async throws -> STTStatus {
        let request = STTLoadRequest(language: language.rawValue)
        let body = try JSONEncoder().encode(request)
        let data = try await engine.post("/v1/stt/load?wait=true", body: body)
        return try JSONDecoder().decode(STTStatus.self, from: data)
    }

    /// Dispatch a load on the engine and return immediately
    /// (HTTP 202). The returned `STTStatus` will have
    /// `loaded == false` and `state == .loading`; poll
    /// `/v1/stt/status` until `state == .ready` (or `.failed`).
    /// Use for first-run pulls of large weights (qwen3 preview
    /// ~2.5 GB, etc.) where the blocking call would HTTP-timeout.
    /// Idempotent: a second `loadModelAsync` for the same language
    /// while a load is in flight shares the same Task on the
    /// server.
    public func loadModelAsync(
        language: STTLanguage = .english
    ) async throws -> STTStatus {
        let request = STTLoadRequest(language: language.rawValue)
        let body = try JSONEncoder().encode(request)
        let data = try await engine.post("/v1/stt/load", body: body)
        return try JSONDecoder().decode(STTStatus.self, from: data)
    }

    /// Get the current STT engine status.
    public func status() async throws -> STTStatus {
        let data = try await engine.get("/v1/stt/status")
        return try JSONDecoder().decode(STTStatus.self, from: data)
    }

    /// Get available STT languages.
    public func languages() async throws -> [STTLanguageInfo] {
        let data = try await engine.get("/v1/stt/languages")
        let response = try JSONDecoder().decode(STTLanguagesResponse.self, from: data)
        return response.languages
    }

    // MARK: - Picker (canonical module-picker pattern, #99)
    //
    // Mirrors `TouchUpClient.availableModels()` /
    // `setModel(id:preload:)` so consumer apps can template a
    // single ModelPickerStore<T> across pickers. See AGENTS.md
    // "Module model picker pattern" for the full recipe.

    /// List every STT backend the engine knows about, with
    /// lifecycle state + active flag + STT-specific capability
    /// extensions (`supportsBatch`, `supportsStreaming`,
    /// `supportedLanguages`).
    public func availableEngines() async throws -> STTBackendsResponse {
        let data = try await engine.get("/v1/stt/engine")
        return try JSONDecoder().decode(STTBackendsResponse.self, from: data)
    }

    /// Set the active STT backend. `preload` is accepted for shape
    /// parity with the TouchUp picker but is currently a no-op on
    /// the server — STT models load lazily on the first
    /// `/v1/stt/batch` or `/v1/stt/load` call after the switch.
    /// Documented as a future enhancement so the SDK shape stays
    /// stable as the engine adds eager preload.
    @discardableResult
    public func setEngine(
        id: String,
        preload: Bool = true
    ) async throws -> STTBackendInfo {
        let body = try JSONEncoder().encode(
            STTSetBackendRequest(id: id, preload: preload)
        )
        let data = try await engine.post("/v1/stt/engine", body: body)
        return try JSONDecoder().decode(STTBackendInfo.self, from: data)
    }

    // MARK: - Explicit download / cancel (engine#291)

    /// Download a speech backend's weights WITHOUT changing the active
    /// selection — the picker's "Download" button. Returns immediately; the
    /// fetch runs detached in the engine and survives selection changes,
    /// window closes, and tab switches. Progress and the terminal outcome
    /// arrive on the event stream as `downloadProgress` /
    /// `loadStateChanged` frames on the `stt` module, with `modelId` set to
    /// the backend id so a consumer can scope a progress row to that row.
    ///
    /// `language` picks which repo a multilingual backend pulls and is
    /// REQUIRED — deliberately not defaulted (PR #295 review). Unlike the
    /// backend-implicit calls in this file (`transcribe`, `loadModel`,
    /// `startStream`, which safely default to English because whatever
    /// backend is active supports it), `id:` here can name ANY backend, and
    /// FastConformer supports only `[ar, fa, he]`. A blanket English default
    /// would make `downloadModel(id: "fast_conformer")` fail with a 400 for
    /// no reason the caller could see. The SDK cannot pick a safe default on
    /// the caller's behalf either: its `STTBackendID` mirror is a bare
    /// rawValue enum by design, and copying the engine's per-backend language
    /// table here is exactly the drift this codebase avoids. A picker already
    /// has `STTBackendInfo.supportedLanguages` from `availableEngines()`
    /// before it can render a Download button, so passing one is free.
    ///
    /// Throws 400 `invalid_model` for unknown ids, Apple STT (OS-provided,
    /// nothing to fetch), or a language the backend doesn't support.
    @discardableResult
    public func downloadModel(
        id: String,
        language: STTLanguage
    ) async throws -> STTDownloadResponse {
        let body = try JSONEncoder().encode(
            STTDownloadRequest(id: id, language: language.rawValue)
        )
        let data = try await engine.post("/v1/stt/download", body: body)
        return try JSONDecoder().decode(STTDownloadResponse.self, from: data)
    }

    /// Cancel an in-flight download — the picker's "Cancel" button. No-op
    /// (`downloading: false`) when that backend isn't downloading; never
    /// disturbs a settled or loaded backend. Takes no language: cancellation
    /// is keyed purely by backend.
    @discardableResult
    public func cancelDownload(id: String) async throws -> STTDownloadResponse {
        let body = try JSONEncoder().encode(STTDownloadRequest(id: id))
        let data = try await engine.post("/v1/stt/download/cancel", body: body)
        return try JSONDecoder().decode(STTDownloadResponse.self, from: data)
    }

    // MARK: - WebSocket Streaming

    /// Open a streaming STT session over WebSocket.
    ///
    /// Usage:
    /// ```swift
    /// let stream = try await client.stt.startStream(language: .english)
    /// try await stream.sendAudio(samples)
    /// if let result = try await stream.receive() {
    ///     print(result.text)
    /// }
    /// ```
    @available(macOS 14.0, iOS 17.0, *)
    public func startStream(
        language: STTLanguage = .english,
        mode: AudioMode = .normal,
        context: STTContext? = nil
    ) async throws -> STTStream {
        // The transport opens the stream: the loopback transport performs the
        // WebSocket config/ready handshake; the in-process transport sets up an
        // engine StreamingTranscriber / Qwen3 session / Apple buffer directly
        // (epic #192 Phase 2b). Either way the SDK gets a uniform session.
        let session = try await engine.openSTTStream(
            language: language.rawValue,
            mode: mode.rawValue,
            context: context
        )
        return STTStream(session: session)
    }
}

// MARK: - Request/Response Types (Client SDK)
//
// `BatchSTTRequest`, `STTLoadRequest`, `STTLanguagesResponse`,
// `STTLanguageInfo`, `STTStatus`, `STTStreamStartRequest`, and
// `STTStreamResetRequest` live in `YoozEngineWire` (#225 / #320) —
// visible here via `YoozEngineClient`'s `WireReexport.swift`.

struct WSReadyResponse: Decodable {
    let type: String
    let message: String?
    let code: String?
}

public enum AudioMode: String, Codable, Sendable {
    case normal
    case whispered
}

// MARK: - STT Stream

/// A streaming STT session.
///
/// Send audio samples via `sendAudio(_:)` and receive partial/final results via
/// `receive()`. The session is transport-backed (epic #192 Phase 2b): loopback
/// over a WebSocket, or in-process driving the engine transcriber directly. The
/// public API is identical either way.
@available(macOS 14.0, iOS 17.0, *)
public final class STTStream: @unchecked Sendable {
    private let session: any STTStreamSession

    init(session: any STTStreamSession) {
        self.session = session
    }

    deinit {
        // Release transport resources if the caller dropped the stream without
        // calling close() — cancels the WebSocket (loopback) or finalizes the
        // engine transcriber / Apple buffer (in-process). close() is idempotent.
        session.close()
    }

    /// Send audio samples (Float32 at 16kHz) to the engine.
    public func sendAudio(_ samples: [Float]) async throws {
        try await session.sendAudio(samples)
    }

    /// Receive the next transcription result from the engine.
    ///
    /// Returns nil when the session is closed/exhausted. Throws on decoding
    /// errors or unexpected failures.
    public func receive() async throws -> StreamingSTTResult? {
        try await session.receive()
    }

    /// Reset accumulated streaming audio/transcript state and bind fresh
    /// per-recording context (`nil` clears any previously bound context) so
    /// prewarmed streams never bleed vocabulary across recordings.
    public func resetSession(context: STTContext? = nil) async throws {
        try await session.resetSession(context: context)
    }

    /// Close the streaming session.
    public func close() {
        session.close()
    }
}

/// A streaming STT result (partial or final).
public struct StreamingSTTResult: Codable, Sendable {
    /// "partial" or "final"
    public let type: String
    public let text: String
    public let finalized: String
    public let draft: String
    /// Transport-local recording sequence. An omitted value denotes the initial recording.
    let recordingID: UInt64?

    func forRecording(_ id: UInt64) -> Self {
        Self(type: type, text: text, finalized: finalized, draft: draft, recordingID: id)
    }

    public var isFinal: Bool { type == "final" }

    public init(type: String, text: String, finalized: String, draft: String) {
        self.init(type: type, text: text, finalized: finalized, draft: draft, recordingID: nil)
    }

    private init(type: String, text: String, finalized: String, draft: String, recordingID: UInt64?) {
        self.recordingID = recordingID
        self.type = type
        self.text = text
        self.finalized = finalized
        self.draft = draft
    }
}
