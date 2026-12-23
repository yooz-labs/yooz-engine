// AppleSTTBackend.swift
// AppleSTTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import Speech
import AVFoundation

/// Which Apple-provided STT framework this backend is driving.
///
/// Reported in `/v1/modules` detail and derived from the OS version only.
/// Recognition itself runs through `SFSpeechRecognizer` with on-device
/// recognition required on every OS version today; a `SpeechAnalyzer` path
/// (macOS 26+, on-device by design) is not wired yet. `AppleSTTBackend` hides
/// the split so `AppleSTTEngine` can call one API regardless of OS.
public enum AppleSTTBackendKind: String, Sendable {
    /// Legacy `SFSpeechRecognizer` path (macOS 14-25).
    case sfSpeechRecognizer = "sf_speech_recognizer"
    /// Modern `SpeechAnalyzer` path (macOS 26+).
    case speechAnalyzer = "speech_analyzer"
}

/// A single token with start/end timestamps in seconds, emitted by the
/// Apple STT alignment path. Derived from `SFTranscriptionSegment` on the
/// legacy recognizer; SpeechAnalyzer on macOS 26+ exposes equivalent timing
/// via the same shape so the public type stays stable across OS paths.
///
/// Shape mirrors SDK `AlignedToken` (text + start + end, both in seconds)
/// so the server can map directly at the `/v1/stt/batch` boundary without
/// loss. Wiring tracked in engine#34.
public struct AppleAlignedToken: Sendable, Equatable {
    public let text: String
    public let start: Float
    public let end: Float

    public init(text: String, start: Float, end: Float) {
        self.text = text
        self.start = start
        self.end = end
    }
}

/// Transcription result with aligned tokens for the Apple STT backend.
///
/// `transcription` is the full best-guess text (identical to
/// `AppleSTTBackend.transcribe`'s return). `tokens` is the per-segment
/// alignment list; empty on "no speech detected" results.
public struct AppleAlignedTranscription: Sendable, Equatable {
    public let transcription: String
    public let tokens: [AppleAlignedToken]

    public init(transcription: String, tokens: [AppleAlignedToken]) {
        self.transcription = transcription
        self.tokens = tokens
    }

    public static let empty = AppleAlignedTranscription(transcription: "", tokens: [])
}

/// Authorization status reported by the OS for speech recognition.
///
/// Mirrors `SFSpeechRecognizerAuthorizationStatus` but exposed as a Swift enum
/// so module consumers don't need to import `Speech`.
public enum AppleSTTAuthorizationStatus: String, Sendable {
    case notDetermined = "not_determined"
    case denied
    case restricted
    case authorized
}

public enum AppleSTTError: LocalizedError, Sendable {
    case recognizerUnavailable(locale: String)
    /// macOS has no on-device speech model for the locale. Recognizing anyway
    /// would send the audio to Apple's servers, so the request is refused
    /// before any audio reaches the Speech framework.
    case onDeviceModelUnavailable(locale: String)
    case authorizationDenied(status: AppleSTTAuthorizationStatus)
    case recognitionFailed(String)
    case pcmBufferCreationFailed
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .recognizerUnavailable(let locale):
            return "Apple STT recognizer unavailable for locale '\(locale)'"
        case .onDeviceModelUnavailable(let locale):
            return "Apple STT has no on-device model for locale '\(locale)'; refusing to send audio to Apple's servers"
        case .authorizationDenied(let status):
            return "Apple STT authorization denied (status: \(status.rawValue))"
        case .recognitionFailed(let message):
            return "Apple STT recognition failed: \(message)"
        case .pcmBufferCreationFailed:
            return "Apple STT failed to create AVAudioPCMBuffer from samples"
        case .cancelled:
            return "Apple STT request cancelled"
        }
    }
}

/// Thin wrapper over Apple's Speech framework: `SFSpeechRecognizer` with
/// `SFSpeechAudioBufferRecognitionRequest` for batch transcription of in-memory
/// `[Float]` samples at 16 kHz.
///
/// **Audio never leaves the Mac.** Left to its defaults, `SFSpeechRecognizer`
/// sends audio to Apple's servers for any language without an on-device model.
/// Every request therefore comes from `makeOnDeviceRequest(for:localeIdentifier:)`,
/// which throws `AppleSTTError.onDeviceModelUnavailable` for such a language
/// and otherwise sets `requiresOnDeviceRecognition`. There is no fallback.
///
/// The backend exposes *batch* transcription today. Streaming plumbs through
/// the same request type because `SFSpeechAudioBufferRecognitionRequest`
/// handles continuous audio via `append(_:)` naturally; a real streaming
/// surface can be layered later without reshaping the public API.
///
/// Authorization is surfaced but never automatically requested — callers are
/// responsible for prompting at the right UX moment (e.g. first use). The
/// backend only *reads* the current status.
///
/// No microphone permission is required for batch transcription of
/// pre-recorded `[Float]` samples; mic permission is only needed for live
/// audio capture (not implemented here).
public struct AppleSTTBackend: Sendable {

    /// Which underlying framework this process will use. Fixed at init time so
    /// a running engine doesn't silently swap paths mid-session.
    public let kind: AppleSTTBackendKind

    /// BCP-47 locale string (e.g. `"en-US"`, `"fa-IR"`).
    public let localeIdentifier: String

    public init(localeIdentifier: String) {
        self.localeIdentifier = localeIdentifier
        // Informational only: `recognize` uses SFSpeechRecognizer on every OS.
        if #available(macOS 26, *) {
            self.kind = .speechAnalyzer
        } else {
            self.kind = .sfSpeechRecognizer
        }
    }

    // MARK: - Availability

    /// Current authorization status from `SFSpeechRecognizer`. Reading is
    /// always safe (no prompt is shown). Use `requestAuthorization()` to prompt.
    public static var authorizationStatus: AppleSTTAuthorizationStatus {
        Self.map(SFSpeechRecognizer.authorizationStatus())
    }

    /// Whether the given locale can be transcribed right now: a recognizer
    /// with an on-device model exists *and* the user has granted
    /// authorization. Callers use this for the `/v1/stt/engine` capability
    /// advertisement.
    public static func isAvailable(localeIdentifier: String) -> Bool {
        (try? readyRecognizer(localeIdentifier: localeIdentifier)) != nil
    }

    /// The recognizer for `localeIdentifier`, or the typed reason it cannot be
    /// used. On-device support is checked before authorization: granting
    /// permission cannot make a language without an on-device model usable.
    static func readyRecognizer(localeIdentifier: String) throws -> SFSpeechRecognizer {
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeIdentifier)) else {
            throw AppleSTTError.recognizerUnavailable(locale: localeIdentifier)
        }
        guard recognizer.supportsOnDeviceRecognition else {
            throw AppleSTTError.onDeviceModelUnavailable(locale: localeIdentifier)
        }
        let status = authorizationStatus
        guard status == .authorized else {
            throw AppleSTTError.authorizationDenied(status: status)
        }
        guard recognizer.isAvailable else {
            throw AppleSTTError.recognizerUnavailable(locale: localeIdentifier)
        }
        return recognizer
    }

    /// The only place in the engine that creates a Speech recognition request.
    ///
    /// Throws `onDeviceModelUnavailable` when the recognizer has no on-device
    /// model. Also sets `requiresOnDeviceRecognition` unconditionally, so a
    /// model removed after the check makes macOS fail the request instead of
    /// sending the audio to Apple.
    static func makeOnDeviceRequest(
        for recognizer: SFSpeechRecognizer,
        localeIdentifier: String
    ) throws -> SFSpeechAudioBufferRecognitionRequest {
        guard recognizer.supportsOnDeviceRecognition else {
            throw AppleSTTError.onDeviceModelUnavailable(locale: localeIdentifier)
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.requiresOnDeviceRecognition = true
        return request
    }

    /// Request speech recognition authorization from the user.
    ///
    /// Wraps the callback-based API into an async call. Safe to call multiple
    /// times; subsequent calls return the cached status without re-prompting.
    @discardableResult
    public static func requestAuthorization() async -> AppleSTTAuthorizationStatus {
        await withCheckedContinuation { continuation in
            SFSpeechRecognizer.requestAuthorization { status in
                continuation.resume(returning: Self.map(status))
            }
        }
    }

    private static func map(_ status: SFSpeechRecognizerAuthorizationStatus) -> AppleSTTAuthorizationStatus {
        switch status {
        case .authorized: return .authorized
        case .denied: return .denied
        case .restricted: return .restricted
        case .notDetermined: return .notDetermined
        @unknown default: return .notDetermined
        }
    }

    // MARK: - Batch transcription

    /// Run a single-shot transcription over an in-memory Float32 buffer.
    ///
    /// Audio must be 16 kHz mono Float32 (the engine's canonical format). The
    /// backend constructs an `AVAudioPCMBuffer`, drives the chosen framework
    /// path end-to-end, and returns the best hypothesis.
    ///
    /// - Note: Per-token timestamps from
    ///   `SFTranscriptionSegment.timestamp` / `.duration` are surfaced through
    ///   `transcribeAligned(samples:sampleRate:)`; this entry point keeps the
    ///   simpler text-only contract for callers that don't need alignment.
    public func transcribe(
        samples: [Float], sampleRate: Double = 16_000, context: STTContext? = nil
    ) async throws -> String {
        let result = try await recognize(samples: samples, sampleRate: sampleRate, context: context)
        return result.transcription
    }

    /// Run a single-shot transcription and return aligned tokens alongside
    /// the text. Each `SFTranscriptionSegment` maps to one
    /// `AppleAlignedToken` with `start = segment.timestamp` and
    /// `end = segment.timestamp + segment.duration` (both in seconds from
    /// the start of the submitted buffer).
    ///
    /// Backs `/v1/stt/batch?aligned=true` for the Apple backend (engine#34).
    /// SpeechAnalyzer on macOS 26+ exposes equivalent per-token timing; this
    /// entry point stays stable when the 26+ path lands behind `#available`.
    public func transcribeAligned(
        samples: [Float],
        sampleRate: Double = 16_000,
        context: STTContext? = nil
    ) async throws -> AppleAlignedTranscription {
        try await recognize(samples: samples, sampleRate: sampleRate, context: context)
    }

    private func recognize(
        samples: [Float],
        sampleRate: Double,
        context _: STTContext?
    ) async throws -> AppleAlignedTranscription {
        // Only SFSpeechRecognizer for now, on-device only on both branches. We
        // keep the branch explicit so SpeechAnalyzer wiring can land behind
        // `#available` without disturbing callers.
        if #available(macOS 26, *) {
            return try await recognizeViaSFRecognizer(samples: samples, sampleRate: sampleRate)
        } else {
            return try await recognizeViaSFRecognizer(samples: samples, sampleRate: sampleRate)
        }
    }

    private func recognizeViaSFRecognizer(samples: [Float], sampleRate: Double) async throws -> AppleAlignedTranscription {
        let recognizer = try Self.readyRecognizer(localeIdentifier: localeIdentifier)
        let request = try Self.makeOnDeviceRequest(for: recognizer, localeIdentifier: localeIdentifier)
        request.shouldReportPartialResults = false

        guard let buffer = Self.makePCMBuffer(samples: samples, sampleRate: sampleRate) else {
            throw AppleSTTError.pcmBufferCreationFailed
        }
        request.append(buffer)
        request.endAudio()

        return try await withCheckedThrowingContinuation { continuation in
            var didResume = false
            let task = recognizer.recognitionTask(with: request) { result, error in
                guard !didResume else { return }
                if let error = error {
                    let nsError = error as NSError
                    // Speech framework emits "No speech detected" (1110) for
                    // empty audio on some locales. Treat as empty transcript.
                    if nsError.domain == "kAFAssistantErrorDomain" && nsError.code == 1110 {
                        didResume = true
                        continuation.resume(returning: AppleAlignedTranscription.empty)
                        return
                    }
                    didResume = true
                    continuation.resume(throwing: AppleSTTError.recognitionFailed(error.localizedDescription))
                    return
                }
                guard let result = result, result.isFinal else { return }
                didResume = true
                let tokens = result.bestTranscription.segments.map { segment in
                    AppleAlignedToken(
                        text: segment.substring,
                        start: Float(segment.timestamp),
                        end: Float(segment.timestamp + segment.duration)
                    )
                }
                continuation.resume(
                    returning: AppleAlignedTranscription(
                        transcription: result.bestTranscription.formattedString,
                        tokens: tokens
                    )
                )
            }
            // Retain the task for the lifetime of the continuation — if the
            // recognizer ever dropped it before callback we'd deadlock.
            _ = task
        }
    }

    // MARK: - Helpers

    private static func makePCMBuffer(samples: [Float], sampleRate: Double) -> AVAudioPCMBuffer? {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: false
        ) else {
            return nil
        }
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(samples.count)
        ) else {
            return nil
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        guard let channel = buffer.floatChannelData?[0] else { return nil }
        samples.withUnsafeBufferPointer { src in
            channel.initialize(from: src.baseAddress!, count: samples.count)
        }
        return buffer
    }
}
