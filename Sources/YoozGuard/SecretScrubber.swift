// SecretScrubber.swift
// YoozGuard
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CryptoKit
import Foundation
import YoozEngineWire

/// Deterministic result of scrubbing a single text payload.
public struct ScrubOutcome: Sendable, Equatable {
    public let scrubbedText: String
    public let redactions: [SecretKind]
    public let redactionCount: Int
    public let passesRun: Int
    public let payloadDigestSHA256: String

    public init(
        scrubbedText: String,
        redactions: [SecretKind],
        redactionCount: Int,
        passesRun: Int,
        payloadDigestSHA256: String
    ) {
        self.scrubbedText = scrubbedText
        self.redactions = redactions
        self.redactionCount = redactionCount
        self.passesRun = passesRun
        self.payloadDigestSHA256 = payloadDigestSHA256
    }

    public var summary: GuardRedactionSummary {
        GuardRedactionSummary(
            redactionCount: redactionCount,
            kinds: redactions.map(\.rawValue),
            passesRun: passesRun,
            payloadDigestSHA256: payloadDigestSHA256
        )
    }
}

/// Result of scrubbing a local MLX prompt/systemPrompt pair.
public struct ScrubbedLocalPrompt: Sendable, Equatable {
    public let prompt: String
    public let systemPrompt: String
    public let summary: GuardRedactionSummary

    public init(prompt: String, systemPrompt: String, summary: GuardRedactionSummary) {
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.summary = summary
    }
}

/// Stateless, thread-safe, pure-Foundation + CryptoKit zero-trust secret scrubber.
///
/// Enforces a two-stage pipeline before every cloud and local model invocation:
///   1. **Stage A (Multi-pass redaction):** Up to `policy.maxPasses` (`<= 8`)
///      deterministic passes replacing detected secrets with `[redacted: <kind>]`.
///   2. **Stage B (Fail-closed residual scan):** Verifies that zero direct,
///      obfuscated, encoded, or partial secret patterns survive after Stage A;
///      if any residual secret remains (or redaction fails to converge), throws
///      `GuardError.secretBlocked` (`guard_secret_blocked`).
public struct SecretScrubber: Sendable {
    private static func isInvisibleOrIgnorable(_ scalar: Unicode.Scalar) -> Bool {
        let props = scalar.properties
        if props.generalCategory == .format || props.isDefaultIgnorableCodePoint {
            return true
        }
        if props.generalCategory == .control
            && scalar != "\n" && scalar != "\r" && scalar != "\t" {
            return true
        }
        return false
    }

    public init() {}

    /// Scrub a single text payload under `policy`.
    public func scrub(_ input: String, policy: GuardPolicy = .default) throws -> ScrubOutcome {
        let byteCount = input.utf8.count
        guard byteCount <= policy.maxInputBytes else {
            throw GuardError.payloadTooLarge(byteCount: byteCount, limitBytes: policy.maxInputBytes)
        }

        var current = input
        var totalRedactions = 0
        var seenKinds: Set<SecretKind> = []
        var passesRun = 0
        var lastPassMutated = false

        for pass in 1...policy.maxPasses {
            passesRun = pass
            let outcome = applySinglePass(to: current)
            if outcome.count == 0 {
                lastPassMutated = false
                break
            }
            current = outcome.result
            totalRedactions += outcome.count
            seenKinds.formUnion(outcome.kinds)
            lastPassMutated = true
        }

        // Stage B: Fail-closed residual scan.
        let residualKinds = detectResidualSecrets(in: current)
        if !residualKinds.isEmpty {
            throw GuardError.secretBlocked(
                kinds: residualKinds,
                reason: "Residual secret pattern survived redaction"
            )
        }
        if lastPassMutated && passesRun >= policy.maxPasses {
            let probe = applySinglePass(to: current)
            if probe.count > 0 {
                let sortedKinds = Array(probe.kinds).sorted { $0.rawValue < $1.rawValue }
                throw GuardError.secretBlocked(
                    kinds: sortedKinds,
                    reason: "Redaction did not converge within \(policy.maxPasses) passes"
                )
            }
        }

        let sortedKinds = Array(seenKinds).sorted { $0.rawValue < $1.rawValue }
        let digest = Self.sha256Hex(current)
        return ScrubOutcome(
            scrubbedText: current,
            redactions: sortedKinds,
            redactionCount: totalRedactions,
            passesRun: passesRun,
            payloadDigestSHA256: digest
        )
    }

    /// Scrub every message (system, user, assistant, tool) and metadata field
    /// (`model`, `requestId`, `name`, `toolCallId`) in a `GuardChatRequest`,
    /// then verify no secret is split across field or message boundaries.
    public func scrub(
        _ request: GuardChatRequest,
        policy: GuardPolicy = .default
    ) throws -> (request: GuardChatRequest, summary: GuardRedactionSummary) {
        let messageBytes = request.messages.reduce(into: 0) { partial, message in
            partial += message.content.utf8.count
            partial += message.name?.utf8.count ?? 0
            partial += message.toolCallId?.utf8.count ?? 0
        }
        let totalBytes = messageBytes
            + request.model.utf8.count
            + (request.requestId?.utf8.count ?? 0)
        guard totalBytes <= policy.maxInputBytes else {
            throw GuardError.payloadTooLarge(byteCount: totalBytes, limitBytes: policy.maxInputBytes)
        }

        var scrubbedMessages: [GuardChatMessage] = []
        scrubbedMessages.reserveCapacity(request.messages.count)
        var totalRedactions = 0
        var seenKinds: Set<SecretKind> = []
        var maxPassesRun = 0
        var digestBuilder = SHA256()

        let modelOutcome = try scrub(request.model, policy: policy)
        totalRedactions += modelOutcome.redactionCount
        seenKinds.formUnion(modelOutcome.redactions)
        maxPassesRun = max(maxPassesRun, modelOutcome.passesRun)
        digestBuilder.update(data: Data(modelOutcome.scrubbedText.utf8))
        digestBuilder.update(data: Data([0x1D]))

        let scrubbedRequestId: String?
        if let requestId = request.requestId {
            let reqIdOutcome = try scrub(requestId, policy: policy)
            scrubbedRequestId = reqIdOutcome.scrubbedText
            totalRedactions += reqIdOutcome.redactionCount
            seenKinds.formUnion(reqIdOutcome.redactions)
            maxPassesRun = max(maxPassesRun, reqIdOutcome.passesRun)
            digestBuilder.update(data: Data(reqIdOutcome.scrubbedText.utf8))
            digestBuilder.update(data: Data([0x1D]))
        } else {
            scrubbedRequestId = nil
        }

        var boundaryFragments: [String] = []
        boundaryFragments.reserveCapacity(request.messages.count * 2)

        for message in request.messages {
            let contentOutcome = try scrub(message.content, policy: policy)
            totalRedactions += contentOutcome.redactionCount
            seenKinds.formUnion(contentOutcome.redactions)
            maxPassesRun = max(maxPassesRun, contentOutcome.passesRun)

            let scrubbedName: String?
            if let name = message.name {
                let nameOutcome = try scrub(name, policy: policy)
                scrubbedName = nameOutcome.scrubbedText
                totalRedactions += nameOutcome.redactionCount
                seenKinds.formUnion(nameOutcome.redactions)
                maxPassesRun = max(maxPassesRun, nameOutcome.passesRun)
                boundaryFragments.append(nameOutcome.scrubbedText)
            } else {
                scrubbedName = nil
            }

            let scrubbedToolCallId: String?
            if let toolCallId = message.toolCallId {
                let idOutcome = try scrub(toolCallId, policy: policy)
                scrubbedToolCallId = idOutcome.scrubbedText
                totalRedactions += idOutcome.redactionCount
                seenKinds.formUnion(idOutcome.redactions)
                maxPassesRun = max(maxPassesRun, idOutcome.passesRun)
                boundaryFragments.append(idOutcome.scrubbedText)
            } else {
                scrubbedToolCallId = nil
            }

            boundaryFragments.append(contentOutcome.scrubbedText)

            let scrubbedMessage = GuardChatMessage(
                role: message.role,
                content: contentOutcome.scrubbedText,
                toolCallId: scrubbedToolCallId,
                name: scrubbedName
            )
            scrubbedMessages.append(scrubbedMessage)
            digestBuilder.update(data: Data(scrubbedMessage.role.rawValue.utf8))
            digestBuilder.update(data: Data([0x1F]))
            digestBuilder.update(data: Data(scrubbedMessage.content.utf8))
            digestBuilder.update(data: Data([0x1E]))
        }

        // Cross-message & metadata boundary residual scan: blocks secrets split
        // across adjacent messages, tool metadata, or invisible characters.
        if boundaryFragments.count > 1 {
            let joinedDirect = boundaryFragments.joined()
            let crossDirect = detectBoundarySplitSecrets(in: joinedDirect)
            if !crossDirect.isEmpty {
                throw GuardError.secretBlocked(
                    kinds: crossDirect,
                    reason: "Split secret detected across message boundaries"
                )
            }
            let joinedNewline = boundaryFragments.joined(separator: "\n")
            let crossNewline = detectBoundarySplitSecrets(in: joinedNewline)
            if !crossNewline.isEmpty {
                throw GuardError.secretBlocked(
                    kinds: crossNewline,
                    reason: "Split secret detected across message boundaries"
                )
            }
        }

        let scrubbedRequest = GuardChatRequest(
            provider: request.provider,
            model: modelOutcome.scrubbedText,
            messages: scrubbedMessages,
            temperature: request.temperature,
            maxTokens: request.maxTokens,
            stream: request.stream,
            endpointURL: request.endpointURL,
            workloadClass: request.workloadClass,
            requestId: scrubbedRequestId
        )
        let digest = Self.hexString(digestBuilder.finalize())
        let summary = GuardRedactionSummary(
            redactionCount: totalRedactions,
            kinds: Array(seenKinds).map(\.rawValue).sorted(),
            passesRun: max(1, maxPassesRun),
            payloadDigestSHA256: digest
        )
        return (scrubbedRequest, summary)
    }

    /// Scrub a local MLX prompt/systemPrompt pair with cross-field boundary check.
    public func scrubLocalPrompt(
        prompt: String,
        systemPrompt: String,
        policy: GuardPolicy = .default
    ) throws -> ScrubbedLocalPrompt {
        let totalBytes = prompt.utf8.count + systemPrompt.utf8.count
        guard totalBytes <= policy.maxInputBytes else {
            throw GuardError.payloadTooLarge(byteCount: totalBytes, limitBytes: policy.maxInputBytes)
        }

        let systemOutcome = try scrub(systemPrompt, policy: policy)
        let promptOutcome = try scrub(prompt, policy: policy)

        if !systemOutcome.scrubbedText.isEmpty && !promptOutcome.scrubbedText.isEmpty {
            let boundary = detectBoundarySplitSecrets(
                in: systemOutcome.scrubbedText + promptOutcome.scrubbedText
            )
            if !boundary.isEmpty {
                throw GuardError.secretBlocked(
                    kinds: boundary,
                    reason: "Split secret detected across systemPrompt and prompt boundary"
                )
            }
        }

        let combinedKinds = Set(systemOutcome.redactions).union(promptOutcome.redactions)
            .map(\.rawValue)
            .sorted()
        let digest = Self.sha256Hex(systemOutcome.scrubbedText + "\u{001E}" + promptOutcome.scrubbedText)
        let summary = GuardRedactionSummary(
            redactionCount: systemOutcome.redactionCount + promptOutcome.redactionCount,
            kinds: combinedKinds,
            passesRun: max(systemOutcome.passesRun, promptOutcome.passesRun),
            payloadDigestSHA256: digest
        )
        return ScrubbedLocalPrompt(
            prompt: promptOutcome.scrubbedText,
            systemPrompt: systemOutcome.scrubbedText,
            summary: summary
        )
    }

    // MARK: - Stage A: Single-Pass Detection & Replacement

    private struct SpanMatch {
        let range: NSRange
        let kind: SecretKind
        let priority: Int
    }

    private struct PassResult {
        let result: String
        let count: Int
        let kinds: Set<SecretKind>
    }

    private func applySinglePass(to text: String) -> PassResult {
        var candidates: [SpanMatch] = []
        let nsText = text as NSString

        // 1. Direct high-confidence rules.
        for (idx, rule) in SecretRules.directRules.enumerated() {
            for match in rule.pattern.matches(in: text) {
                let targetRange = match.range(at: rule.captureGroup)
                guard targetRange.location != NSNotFound, targetRange.length > 0 else { continue }
                let snippet = nsText.substring(with: targetRange)
                if SecretRules.validPlaceholders.contains(snippet) { continue }
                candidates.append(SpanMatch(range: targetRange, kind: rule.kind, priority: idx))
            }
        }

        // 2. Luhn-validated payment card numbers.
        for match in SecretRules.paymentCardCandidatePattern.matches(in: text) {
            let range = match.range
            guard range.location != NSNotFound, range.length > 0 else { continue }
            let snippet = nsText.substring(with: range)
            if SecretRules.isValidLuhn(snippet) {
                candidates.append(SpanMatch(range: range, kind: .paymentCard, priority: 100))
            }
        }

        // 3. Labeled secrets (`password:`, `token:`, `secret:`, `api_key:`, ...).
        for match in SecretRules.labeledSecretPattern.matches(in: text) {
            guard let valueRange = firstNonEmptyCaptureRange(in: match, groups: [1, 2, 3]) else {
                continue
            }
            let value = nsText.substring(with: valueRange)
            if isAlreadyRedactedValue(value) { continue }
            candidates.append(SpanMatch(range: valueRange, kind: .labeledSecret, priority: 200))
        }

        // 4. Invisible/zero-width character obfuscated secrets.
        candidates.append(contentsOf: findInvisibleObfuscatedMatches(in: text))

        // 5. Placeholder-bridged secrets (catches secrets split around an inner
        //    sacrificial secret that was redacted on an earlier pass).
        candidates.append(contentsOf: findPlaceholderBridgedMatches(in: text))

        // 6. Encoded secrets (percent-encoded, unicode/hex-escaped, base64, hex).
        candidates.append(contentsOf: findEncodedMatches(in: text))

        guard !candidates.isEmpty else {
            return PassResult(result: text, count: 0, kinds: [])
        }

        let resolved = selectNonOverlapping(candidates)
        guard !resolved.isEmpty else {
            return PassResult(result: text, count: 0, kinds: [])
        }

        let mutable = NSMutableString(string: text)
        var kinds: Set<SecretKind> = []
        for match in resolved.reversed() {
            mutable.replaceCharacters(in: match.range, with: match.kind.redactionPlaceholder)
            kinds.insert(match.kind)
        }
        return PassResult(result: mutable as String, count: resolved.count, kinds: kinds)
    }

    private func selectNonOverlapping(_ matches: [SpanMatch]) -> [SpanMatch] {
        // Resolve overlaps by rule priority first (so structured blocks like
        // PEM private keys always win over accidental prefix overlaps), then
        // longer span, then earlier location.
        let ordered = matches.sorted { lhs, rhs in
            if lhs.priority != rhs.priority {
                return lhs.priority < rhs.priority
            }
            if lhs.range.length != rhs.range.length {
                return lhs.range.length > rhs.range.length
            }
            return lhs.range.location < rhs.range.location
        }

        var selected: [SpanMatch] = []
        for match in ordered {
            let start = match.range.location
            let end = start + match.range.length
            let overlaps = selected.contains { existing in
                let existingStart = existing.range.location
                let existingEnd = existingStart + existing.range.length
                return start < existingEnd && existingStart < end
            }
            if !overlaps {
                selected.append(match)
            }
        }
        return selected.sorted { $0.range.location < $1.range.location }
    }

    private func firstNonEmptyCaptureRange(
        in match: NSTextCheckingResult,
        groups: [Int]
    ) -> NSRange? {
        for group in groups where group < match.numberOfRanges {
            let range = match.range(at: group)
            if range.location != NSNotFound && range.length > 0 {
                return range
            }
        }
        return nil
    }

    private func isAlreadyRedactedValue(_ value: String) -> Bool {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return SecretRules.validPlaceholders.contains(trimmed)
    }

    // MARK: - Obfuscated & Encoded Secret Detection

    private func findInvisibleObfuscatedMatches(in text: String) -> [SpanMatch] {
        guard text.unicodeScalars.contains(where: { Self.isInvisibleOrIgnorable($0) }) else {
            return []
        }
        let (stripped, utf16Map) = stripInvisibleWithUTF16Map(text)
        guard !stripped.isEmpty, stripped.utf16.count == utf16Map.count else { return [] }

        var results: [SpanMatch] = []
        let nsStripped = stripped as NSString

        for (idx, rule) in SecretRules.directRules.enumerated() {
            for match in rule.pattern.matches(in: stripped) {
                let targetRange = match.range(at: rule.captureGroup)
                guard let mapped = mapRange(targetRange, using: utf16Map) else { continue }
                let snippet = nsStripped.substring(with: targetRange)
                if SecretRules.validPlaceholders.contains(snippet) { continue }
                results.append(SpanMatch(range: mapped, kind: rule.kind, priority: 300 + idx))
            }
        }

        for (idx, rule) in SecretRules.residualOnlyRules.enumerated() {
            for match in rule.pattern.matches(in: stripped) {
                let targetRange = match.range(at: rule.captureGroup)
                guard let mapped = mapRange(targetRange, using: utf16Map) else { continue }
                results.append(SpanMatch(range: mapped, kind: rule.kind, priority: 330 + idx))
            }
        }

        for match in SecretRules.paymentCardCandidatePattern.matches(in: stripped) {
            let snippet = nsStripped.substring(with: match.range)
            if SecretRules.isValidLuhn(snippet),
               let mapped = mapRange(match.range, using: utf16Map) {
                results.append(SpanMatch(range: mapped, kind: .paymentCard, priority: 350))
            }
        }

        return results
    }

    private func findPlaceholderBridgedMatches(in text: String) -> [SpanMatch] {
        guard text.contains("[redacted: ") else { return [] }
        let placeholderMatches = SecretRules.placeholderPattern.matches(in: text)
        guard !placeholderMatches.isEmpty else { return [] }

        let (bridged, utf16Map) = stripRangesWithUTF16Map(text, excluded: placeholderMatches.map(\.range))
        guard !bridged.isEmpty, bridged.utf16.count == utf16Map.count else { return [] }

        var results: [SpanMatch] = []
        let nsBridged = bridged as NSString
        for (idx, rule) in SecretRules.directRules.enumerated() {
            for match in rule.pattern.matches(in: bridged) {
                let targetRange = match.range(at: rule.captureGroup)
                guard let mapped = mapRange(targetRange, using: utf16Map) else { continue }
                let snippet = nsBridged.substring(with: targetRange)
                if SecretRules.validPlaceholders.contains(snippet) { continue }
                results.append(SpanMatch(range: mapped, kind: rule.kind, priority: 360 + idx))
            }
        }
        return results
    }

    private func stripRangesWithUTF16Map(
        _ text: String,
        excluded: [NSRange]
    ) -> (String, [Int]) {
        let nsText = text as NSString
        let totalLen = nsText.length
        var strippedUnits: [unichar] = []
        strippedUnits.reserveCapacity(totalLen)
        var map: [Int] = []
        map.reserveCapacity(totalLen)

        var exclIdx = 0
        var pos = 0
        while pos < totalLen {
            while exclIdx < excluded.count
                    && pos >= excluded[exclIdx].location + excluded[exclIdx].length {
                exclIdx += 1
            }
            if exclIdx < excluded.count && pos >= excluded[exclIdx].location {
                pos = excluded[exclIdx].location + excluded[exclIdx].length
                continue
            }
            strippedUnits.append(nsText.character(at: pos))
            map.append(pos)
            pos += 1
        }
        return (String(utf16CodeUnits: strippedUnits, count: strippedUnits.count), map)
    }

    private func findEncodedMatches(in text: String) -> [SpanMatch] {
        var results: [SpanMatch] = []
        let nsText = text as NSString

        // Percent-encoded payloads (supports single, double, and mixed nested encodings).
        for match in SecretRules.percentEncodedCandidatePattern.matches(in: text) {
            let raw = nsText.substring(with: match.range)
            if let decoded = decodePercentIteratively(raw, maxDepth: 3),
               decoded != raw,
               containsEncodedOrDirectSecret(in: decoded, remainingDepth: 3) {
                results.append(SpanMatch(range: match.range, kind: .encodedSecret, priority: 400))
            }
        }

        // Unicode / hex escape sequences (`\u0073\u006b-...`, `\x73\x6b-...`).
        for match in SecretRules.escapeEncodedCandidatePattern.matches(in: text) {
            let raw = nsText.substring(with: match.range)
            if let decoded = decodeEscapeSequences(raw),
               decoded != raw,
               containsEncodedOrDirectSecret(in: decoded, remainingDepth: 3) {
                results.append(SpanMatch(range: match.range, kind: .encodedSecret, priority: 410))
            }
        }

        // Base64 / Base64URL payloads (full blobs and slash-free path segments).
        for match in SecretRules.base64CandidatePattern.matches(in: text) {
            let raw = nsText.substring(with: match.range)
            if containsNestedBase64Secret(raw, remainingDepth: 4) {
                results.append(SpanMatch(range: match.range, kind: .encodedSecret, priority: 420))
            }
        }
        for match in SecretRules.base64SegmentPattern.matches(in: text) {
            let raw = nsText.substring(with: match.range)
            if containsNestedBase64Secret(raw, remainingDepth: 4) {
                results.append(SpanMatch(range: match.range, kind: .encodedSecret, priority: 425))
            }
        }

        // Hex-encoded ASCII payloads.
        for match in SecretRules.hexCandidatePattern.matches(in: text) {
            let raw = nsText.substring(with: match.range)
            if let decoded = decodeHexUTF8(raw),
               containsEncodedOrDirectSecret(in: decoded, remainingDepth: 2) {
                results.append(SpanMatch(range: match.range, kind: .encodedSecret, priority: 430))
            }
        }

        return results
    }

    // MARK: - Stage B: Fail-Closed Residual Scan

    private func detectResidualSecrets(in text: String) -> [SecretKind] {
        var found: Set<SecretKind> = []
        let nsText = text as NSString

        for rule in SecretRules.directRules {
            for match in rule.pattern.matches(in: text) {
                let targetRange = match.range(at: rule.captureGroup)
                guard targetRange.location != NSNotFound, targetRange.length > 0 else { continue }
                let snippet = nsText.substring(with: targetRange)
                if !SecretRules.validPlaceholders.contains(snippet) {
                    found.insert(rule.kind)
                }
            }
        }

        for rule in SecretRules.residualOnlyRules where rule.pattern.firstMatch(in: text) != nil {
            found.insert(rule.kind)
        }

        for match in SecretRules.paymentCardCandidatePattern.matches(in: text) {
            let snippet = nsText.substring(with: match.range)
            if SecretRules.isValidLuhn(snippet) {
                found.insert(.paymentCard)
            }
        }

        for match in SecretRules.labeledSecretPattern.matches(in: text) {
            if let valueRange = firstNonEmptyCaptureRange(in: match, groups: [1, 2, 3]) {
                let value = nsText.substring(with: valueRange)
                if !isAlreadyRedactedValue(value) {
                    found.insert(.labeledSecret)
                }
            }
        }

        if !findInvisibleObfuscatedMatches(in: text).isEmpty {
            found.insert(.encodedSecret)
        }

        for bridged in findPlaceholderBridgedMatches(in: text) {
            found.insert(bridged.kind)
        }

        if !findEncodedMatches(in: text).isEmpty {
            found.insert(.encodedSecret)
        }

        return Array(found).sorted { $0.rawValue < $1.rawValue }
    }

    /// Cross-message boundary scan restricted to high-confidence structured
    /// secrets (keys, PEM, JWT, URLs, cards, encoded blobs) so normal prose
    /// spanning two messages never triggers false positives.
    private func detectBoundarySplitSecrets(in joined: String) -> [SecretKind] {
        var found: Set<SecretKind> = []
        let nsText = joined as NSString

        for rule in SecretRules.directRules {
            for match in rule.pattern.matches(in: joined) {
                let targetRange = match.range(at: rule.captureGroup)
                guard targetRange.location != NSNotFound, targetRange.length > 0 else { continue }
                let snippet = nsText.substring(with: targetRange)
                if !SecretRules.validPlaceholders.contains(snippet) {
                    found.insert(rule.kind)
                }
            }
        }

        for rule in SecretRules.residualOnlyRules where rule.pattern.firstMatch(in: joined) != nil {
            found.insert(rule.kind)
        }

        for match in SecretRules.paymentCardCandidatePattern.matches(in: joined)
        where SecretRules.isValidLuhn(nsText.substring(with: match.range)) {
            found.insert(.paymentCard)
        }

        if !findInvisibleObfuscatedMatches(in: joined).isEmpty {
            found.insert(.encodedSecret)
        }

        for bridged in findPlaceholderBridgedMatches(in: joined) {
            found.insert(bridged.kind)
        }

        if !findEncodedMatches(in: joined).isEmpty {
            found.insert(.encodedSecret)
        }

        return Array(found).sorted { $0.rawValue < $1.rawValue }
    }

    private func containsEncodedOrDirectSecret(
        in text: String,
        remainingDepth: Int
    ) -> Bool {
        if containsDirectOrLabeledSecret(in: text) {
            return true
        }
        guard remainingDepth > 0 else { return false }

        if let pct = decodePercentIteratively(text, maxDepth: 2),
           pct != text,
           containsEncodedOrDirectSecret(in: pct, remainingDepth: remainingDepth - 1) {
            return true
        }
        if let esc = decodeEscapeSequences(text),
           esc != text,
           containsEncodedOrDirectSecret(in: esc, remainingDepth: remainingDepth - 1) {
            return true
        }

        let nsText = text as NSString
        for match in SecretRules.base64CandidatePattern.matches(in: text) {
            let sub = nsText.substring(with: match.range)
            if containsNestedBase64Secret(sub, remainingDepth: remainingDepth) {
                return true
            }
        }
        for match in SecretRules.base64SegmentPattern.matches(in: text) {
            let sub = nsText.substring(with: match.range)
            if containsNestedBase64Secret(sub, remainingDepth: remainingDepth) {
                return true
            }
        }
        for match in SecretRules.hexCandidatePattern.matches(in: text) {
            let sub = nsText.substring(with: match.range)
            if let decoded = decodeHexUTF8(sub),
               containsEncodedOrDirectSecret(in: decoded, remainingDepth: remainingDepth - 1) {
                return true
            }
        }
        return false
    }

    private func containsDirectOrLabeledSecret(in text: String) -> Bool {
        let nsText = text as NSString
        for rule in SecretRules.directRules {
            for match in rule.pattern.matches(in: text) {
                let targetRange = match.range(at: rule.captureGroup)
                if targetRange.location != NSNotFound && targetRange.length > 0 {
                    let snippet = nsText.substring(with: targetRange)
                    if !SecretRules.validPlaceholders.contains(snippet) {
                        return true
                    }
                }
            }
        }
        for rule in SecretRules.residualOnlyRules where rule.pattern.firstMatch(in: text) != nil {
            return true
        }
        for match in SecretRules.paymentCardCandidatePattern.matches(in: text)
        where SecretRules.isValidLuhn(nsText.substring(with: match.range)) {
            return true
        }
        for match in SecretRules.labeledSecretPattern.matches(in: text) {
            if let range = firstNonEmptyCaptureRange(in: match, groups: [1, 2, 3]),
               !isAlreadyRedactedValue(nsText.substring(with: range)) {
                return true
            }
        }
        let (stripped, _) = stripInvisibleWithUTF16Map(text)
        if stripped != text {
            for rule in SecretRules.directRules where rule.pattern.firstMatch(in: stripped) != nil {
                return true
            }
            for rule in SecretRules.residualOnlyRules where rule.pattern.firstMatch(in: stripped) != nil {
                return true
            }
        }
        return false
    }

    private func containsNestedBase64Secret(_ candidate: String, remainingDepth: Int) -> Bool {
        guard remainingDepth > 0, let decoded = decodeBase64UTF8(candidate) else {
            return false
        }
        if containsEncodedOrDirectSecret(in: decoded, remainingDepth: remainingDepth - 1) {
            return true
        }
        let trimmed = decoded.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.count >= 24 && trimmed != candidate {
            return containsNestedBase64Secret(trimmed, remainingDepth: remainingDepth - 1)
        }
        return false
    }

    // MARK: - Decoding & Offset Helpers

    private func stripInvisibleWithUTF16Map(_ text: String) -> (String, [Int]) {
        var stripped = ""
        stripped.reserveCapacity(text.count)
        var map: [Int] = []
        map.reserveCapacity(text.utf16.count)
        var utf16Offset = 0
        for scalar in text.unicodeScalars {
            let unitCount = scalar.utf16.count
            if !Self.isInvisibleOrIgnorable(scalar) {
                stripped.unicodeScalars.append(scalar)
                for step in 0..<unitCount {
                    map.append(utf16Offset + step)
                }
            }
            utf16Offset += unitCount
        }
        return (stripped, map)
    }

    private func mapRange(_ range: NSRange, using utf16Map: [Int]) -> NSRange? {
        guard range.location != NSNotFound,
              range.length > 0,
              range.location < utf16Map.count,
              range.location + range.length - 1 < utf16Map.count
        else { return nil }
        let start = utf16Map[range.location]
        let endInclusive = utf16Map[range.location + range.length - 1]
        return NSRange(location: start, length: endInclusive - start + 1)
    }

    private func decodePercentIteratively(_ raw: String, maxDepth: Int) -> String? {
        var current = raw
        var changed = false
        for _ in 0..<maxDepth {
            guard let next = current.removingPercentEncoding, next != current else {
                break
            }
            current = next
            changed = true
        }
        return changed ? current : nil
    }

    private func decodeEscapeSequences(_ raw: String) -> String? {
        var result = ""
        result.reserveCapacity(raw.count)
        var idx = raw.startIndex
        var changed = false

        while idx < raw.endIndex {
            if raw[idx] == "\\" {
                let nextIdx = raw.index(after: idx)
                if nextIdx < raw.endIndex && raw[nextIdx] == "u" {
                    let hexStart = raw.index(after: nextIdx)
                    if let hexEnd = raw.index(hexStart, offsetBy: 4, limitedBy: raw.endIndex),
                       let code = UInt32(raw[hexStart..<hexEnd], radix: 16),
                       let scalar = UnicodeScalar(code) {
                        result.unicodeScalars.append(scalar)
                        idx = hexEnd
                        changed = true
                        continue
                    }
                } else if nextIdx < raw.endIndex && raw[nextIdx] == "x" {
                    let hexStart = raw.index(after: nextIdx)
                    if let hexEnd = raw.index(hexStart, offsetBy: 2, limitedBy: raw.endIndex),
                       let code = UInt32(raw[hexStart..<hexEnd], radix: 16),
                       let scalar = UnicodeScalar(code) {
                        result.unicodeScalars.append(scalar)
                        idx = hexEnd
                        changed = true
                        continue
                    }
                }
            }
            result.append(raw[idx])
            idx = raw.index(after: idx)
        }
        return changed ? result : nil
    }

    private func decodeBase64UTF8(_ raw: String) -> String? {
        var normalized = raw
            .replacingOccurrences(of: "-", with: "+")
            .replacingOccurrences(of: "_", with: "/")
        let remainder = normalized.count % 4
        if remainder == 1 { return nil }
        if remainder > 0 {
            normalized += String(repeating: "=", count: 4 - remainder)
        }
        guard let data = Data(base64Encoded: normalized),
              !data.isEmpty,
              let decoded = String(data: data, encoding: .utf8)
        else { return nil }
        return decoded
    }

    private func decodeHexUTF8(_ raw: String) -> String? {
        guard raw.count % 2 == 0 else { return nil }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(raw.count / 2)
        var idx = raw.startIndex
        while idx < raw.endIndex {
            let next = raw.index(idx, offsetBy: 2)
            guard let byte = UInt8(raw[idx..<next], radix: 16) else { return nil }
            bytes.append(byte)
            idx = next
        }
        return String(bytes: bytes, encoding: .utf8)
    }

    private static func sha256Hex(_ text: String) -> String {
        hexString(SHA256.hash(data: Data(text.utf8)))
    }

    private static func hexString(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
