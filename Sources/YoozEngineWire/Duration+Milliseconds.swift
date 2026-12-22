// Duration+Milliseconds.swift
// YoozEngineWire
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Single millisecond-projection helper for Swift `Duration`, shared across
/// `EngineCore`, `YoozEngineClient`, engine modules, harnesses, and tests
/// (both `EngineCore` and `YoozEngineClient` `@_exported import YoozEngineWire`).
public extension Duration {
    /// Total duration expressed in milliseconds as a `Double`.
    var millisecondsDouble: Double {
        let (seconds, attoseconds) = components
        return Double(seconds) * 1_000.0 + Double(attoseconds) / 1_000_000_000_000_000.0
    }
}
