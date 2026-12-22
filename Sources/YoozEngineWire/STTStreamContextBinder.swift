// STTStreamContextBinder.swift
// YoozEngineWire
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Typed error raised when an STT stream `"config"` or `"reset"` frame carries
/// a stale, duplicate, or unversioned `sessionGeneration` on a generation-tracked
/// stream (engine#320, ENG-202). Never contains raw hotwords or `domainHint`.
public enum STTStreamContextBindError: Error, LocalizedError, Sendable, Equatable {
    case staleSessionGeneration(String)

    public var statusCode: Int { 409 }
    public var code: String { "stale_session_generation" }

    public var message: String {
        switch self {
        case .staleSessionGeneration(let detail):
            return detail
        }
    }

    public var errorDescription: String? { message }
}

/// Tracks per-stream contextual biasing metadata and monotonic
/// `sessionGeneration` binding so prewarmed streams bind fresh context per
/// recording and reject stale out-of-order context across recording boundaries
/// (engine#320, ENG-202).
///
/// Single home in `YoozEngineWire` shared by loopback WebSocket streams
/// (`APIServer`), in-process streams (`InProcessSTTStreamSession`), and SDK
/// client streams (`WebSocketSTTStreamSession`).
///
/// Privacy: `CustomStringConvertible`, `CustomDebugStringConvertible`, and all
/// error messages expose counts and generation numbers only — never raw
/// hotwords or `domainHint`.
public struct STTStreamContextBinder: Sendable, Equatable, CustomStringConvertible, CustomDebugStringConvertible {
    /// Currently active sanitized context for the live recording, or `nil`
    /// when prewarmed / explicitly cleared.
    public private(set) var boundContext: STTContext?

    /// Monotonic high-water mark of accepted `sessionGeneration` values on
    /// this stream. Preserved across `bind(nil)` clears so a delayed frame
    /// from an earlier recording cannot resurrect cleared hotwords.
    public private(set) var lastAcceptedGeneration: UInt64?

    public init(initialContext: STTContext? = nil) {
        let sanitized = initialContext?.validated()
        self.boundContext = sanitized
        self.lastAcceptedGeneration = sanitized?.sessionGeneration
    }

    /// Bind fresh context (or clear with `nil`) for a new recording session.
    ///
    /// - `context == nil`: Always succeeds; clears `boundContext` to `nil` and
    ///   preserves `lastAcceptedGeneration`.
    /// - `context != nil`: Sanitizes via `validated()`. When a generation has
    ///   already been accepted on this stream, requires `incoming > previous`
    ///   (rejecting stale, duplicate, or unversioned non-nil contexts with
    ///   `STTStreamContextBindError.staleSessionGeneration` without mutating state).
    @discardableResult
    public mutating func bind(_ context: STTContext?) throws -> STTContext? {
        guard let context else {
            boundContext = nil
            return nil
        }

        let sanitized = context.validated()
        if let incoming = sanitized.sessionGeneration {
            if let previous = lastAcceptedGeneration, incoming <= previous {
                throw STTStreamContextBindError.staleSessionGeneration(
                    "Rejected stale STT session generation \(incoming) (current: \(previous))"
                )
            }
            lastAcceptedGeneration = incoming
        } else if let previous = lastAcceptedGeneration {
            throw STTStreamContextBindError.staleSessionGeneration(
                "Rejected unversioned STT context on generation-tracked stream (current: \(previous))"
            )
        }

        boundContext = sanitized
        return sanitized
    }

    /// Clear `boundContext` on stream teardown while retaining the generation
    /// high-water mark.
    public mutating func clearBoundContext() {
        boundContext = nil
    }

    public var description: String {
        let bound = boundContext?.description ?? "none"
        let highWater = lastAcceptedGeneration.map(String.init) ?? "nil"
        return "STTStreamContextBinder(bound: \(bound), highWaterGen: \(highWater))"
    }

    public var debugDescription: String {
        description
    }
}
