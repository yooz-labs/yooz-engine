// SecretRules.swift
// YoozGuard
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Categories of secrets detected and redacted by `SecretScrubber`.
public enum SecretKind: String, Codable, Sendable, CaseIterable, Equatable, Hashable {
    case pemPrivateKey = "pem_private_key"
    case anthropicKey = "anthropic_key"
    case openRouterKey = "openrouter_key"
    case openAIKey = "openai_key"
    case cerebrasKey = "cerebras_key"
    case awsAccessKey = "aws_access_key"
    case awsSecretKey = "aws_secret_key"
    case githubToken = "github_token"
    case jwtToken = "jwt_token"
    case bearerToken = "bearer_token"
    case credentialURL = "credential_url"
    case paymentCard = "payment_card"
    case labeledSecret = "labeled_secret"
    case encodedSecret = "encoded_secret"

    /// Canonical redaction token written into scrubbed payloads.
    public var redactionPlaceholder: String {
        "[redacted: \(rawValue)]"
    }
}

/// Thread-safe compiled regular expression wrapper.
/// `NSRegularExpression` is documented thread-safe for concurrent matching.
final class CompiledPattern: @unchecked Sendable {
    let regex: NSRegularExpression

    init(_ pattern: String, options: NSRegularExpression.Options = []) {
        do {
            self.regex = try NSRegularExpression(pattern: pattern, options: options)
        } catch {
            preconditionFailure("Invalid secret rule regex '\(pattern)': \(error)")
        }
    }

    func matches(in text: String) -> [NSTextCheckingResult] {
        let range = NSRange(location: 0, length: (text as NSString).length)
        return regex.matches(in: text, options: [], range: range)
    }

    func firstMatch(in text: String) -> NSTextCheckingResult? {
        let range = NSRange(location: 0, length: (text as NSString).length)
        return regex.firstMatch(in: text, options: [], range: range)
    }
}

/// Single deterministic secret detection rule.
struct SecretRule: Sendable {
    let kind: SecretKind
    let pattern: CompiledPattern
    /// Capture group index to redact. `0` redacts the full match.
    let captureGroup: Int

    init(
        kind: SecretKind,
        pattern: String,
        options: NSRegularExpression.Options = [],
        captureGroup: Int = 0
    ) {
        self.kind = kind
        self.pattern = CompiledPattern(pattern, options: options)
        self.captureGroup = captureGroup
    }
}

/// Canonical rule catalog and deterministic validators (including Luhn).
public enum SecretRules {
    /// Set of all canonical placeholder tokens produced by this scrubber.
    static let validPlaceholders: Set<String> = Set(SecretKind.allCases.map(\.redactionPlaceholder))

    /// Ordered high-confidence direct rules. Specific prefixes (`sk-ant-`,
    /// `sk-or-`) precede generic `sk-` so classifications stay deterministic.
    static let directRules: [SecretRule] = [
        // Complete PEM private key blocks (RSA, EC, OPENSSH, DSA, PGP, generic).
        SecretRule(
            kind: .pemPrivateKey,
            pattern: #"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"#
        ),
        // Truncated PEM private key block carrying key material without footer.
        SecretRule(
            kind: .pemPrivateKey,
            pattern: #"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[ \t]*\r?\n[A-Za-z0-9+/=\r\n]{24,}"#
        ),
        // Anthropic API keys (`sk-ant-...`).
        SecretRule(
            kind: .anthropicKey,
            pattern: #"(?<![A-Za-z0-9])sk-ant-(?:api\d{2}-|admin\d{2}-|oat\d{2}-)?[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"#
        ),
        // OpenRouter API keys (`sk-or-...`).
        SecretRule(
            kind: .openRouterKey,
            pattern: #"(?<![A-Za-z0-9])sk-or-(?:v1-)?[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"#
        ),
        // OpenAI API keys (`sk-...`, `sk-proj-...`, `sk-svcacct-...`, etc.).
        SecretRule(
            kind: .openAIKey,
            pattern: #"(?<![A-Za-z0-9])sk-(?:proj-|svcacct-|live-|test-|admin-)?[A-Za-z0-9_-]{20,}(?![A-Za-z0-9_-])"#
        ),
        // Cerebras API keys (`csk-...`).
        SecretRule(
            kind: .cerebrasKey,
            pattern: #"(?<![A-Za-z0-9])csk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])"#
        ),
        // AWS access key IDs (`AKIA`, `ASIA`, `ABIA`, `ACCA`).
        SecretRule(
            kind: .awsAccessKey,
            pattern: #"(?<![A-Za-z0-9])(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16}(?![A-Za-z0-9])"#
        ),
        // Labeled AWS secret access keys (40-char base64-like secret).
        SecretRule(
            kind: .awsSecretKey,
            pattern: #"(?i)\baws[_-]?secret(?:[_-]?access)?[_-]?key\b[ \t]*[:=][ \t]*["']?([A-Za-z0-9/+=]{32,64})["']?"#,
            captureGroup: 1
        ),
        // GitHub personal access and fine-grained tokens.
        SecretRule(
            kind: .githubToken,
            pattern: #"(?<![A-Za-z0-9_])(?:"#
                + #"ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|ghu_[A-Za-z0-9]{20,}|"#
                + #"ghs_[A-Za-z0-9]{20,}|ghr_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,}"#
                + #")(?![A-Za-z0-9_])"#
        ),
        // JSON Web Tokens (`header.payload.signature`).
        SecretRule(
            kind: .jwtToken,
            pattern: #"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{4,}\.eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{6,}(?![A-Za-z0-9_-])"#
        ),
        // HTTP Bearer and Basic authorization tokens.
        SecretRule(
            kind: .bearerToken,
            pattern: #"(?i)(?<![A-Za-z0-9_])(?:Bearer|Basic)[ \t]+[A-Za-z0-9._~+/=-]{12,}"#
        ),
        // Password-bearing URLs (`scheme://user:password@host...`).
        SecretRule(
            kind: .credentialURL,
            pattern: #"(?i)\b[a-z][a-z0-9+.-]{1,15}://[^/\s:@"'<>]{0,128}:[^/\s@"'<>]{1,256}@[^\s"'<>]+"#
        ),
    ]

    /// Labeled secret pattern matching `password:`, `token:`, `secret:`,
    /// `api_key:`, JSON `"password": "..."`, etc. Captures the value group so
    /// the label stays readable.
    static let labeledSecretPattern = CompiledPattern(
        #"(?i)(?<![A-Za-z0-9_])(?:"#
            + #"password|passwd|pwd|passphrase|secret|client[_-]?secret|secret[_-]?key|"#
            + #"private[_-]?key|api[_-]?key|apikey|x-api-key|access[_-]?token|"#
            + #"refresh[_-]?token|auth[_-]?token|id[_-]?token|session[_-]?token|"#
            + #"token|authorization)["']?[ \t]*[:=][ \t]*(?:"#
            + #""([^"\r\n]{4,})"|'([^'\r\n]{4,})'|"#
            + #"(\[redacted:[ \t]*[a-z0-9_]+\]|(?:Basic|Bearer|Token|Digest)[ \t]+[^\s,;'"`}\])<>]{4,}|[^\s,;'"`}\])<>]{4,}))"#
    )

    /// Matches canonical `[redacted: <kind>]` placeholders for multi-pass
    /// bridged-secret detection.
    static let placeholderPattern = CompiledPattern(#"\[redacted: [a-z0-9_]+\]"#)

    /// Candidate payment-card digit sequences (13 to 19 digits with optional
    /// single spaces or hyphens between groups). Validated via `isValidLuhn`.
    static let paymentCardCandidatePattern = CompiledPattern(
        #"(?<![A-Za-z0-9])(?:\d[ -]?){13,19}(?<![ -])(?![A-Za-z0-9])"#
    )

    /// Residual-only sentinel patterns checked in Stage B fail-closed scan.
    /// Catches surviving PEM headers or fragments that could not be safely
    /// auto-redacted by Stage A.
    static let residualOnlyRules: [SecretRule] = [
        SecretRule(
            kind: .pemPrivateKey,
            pattern: #"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"#
        ),
        SecretRule(
            kind: .pemPrivateKey,
            pattern: #"-----END [A-Z0-9 ]*PRIVATE KEY-----"#
        ),
        SecretRule(
            kind: .anthropicKey,
            pattern: #"(?<![A-Za-z0-9])sk-ant-[A-Za-z0-9_-]{8,}"#
        ),
        SecretRule(
            kind: .openRouterKey,
            pattern: #"(?<![A-Za-z0-9])sk-or-[A-Za-z0-9_-]{8,}"#
        ),
        SecretRule(
            kind: .cerebrasKey,
            pattern: #"(?<![A-Za-z0-9])csk-[A-Za-z0-9_-]{8,}"#
        ),
    ]

    /// Candidate base64 / base64url blob pattern for nested encoded secret checks.
    /// Allows `=`, `/`, and `-` immediately before the blob so query params
    /// (`data=<b64>`, `?payload=<b64>`) and URL path segments are detected.
    static let base64CandidatePattern = CompiledPattern(
        #"(?<![A-Za-z0-9+_])[A-Za-z0-9+/_-]{24,}={0,2}(?![A-Za-z0-9+_=])"#
    )

    /// Candidate base64 segment without `/` for URL path segments (`/seg/<b64>`).
    static let base64SegmentPattern = CompiledPattern(
        #"(?<![A-Za-z0-9+_])[A-Za-z0-9+_-]{24,}={0,2}(?![A-Za-z0-9+_=])"#
    )

    /// Candidate percent-encoded token containing at least 1 `%XX` escape.
    static let percentEncodedCandidatePattern = CompiledPattern(
        #"(?:[^\s"'<>]*%[0-9A-Fa-f]{2}){1,}[^\s"'<>]*"#
    )

    /// Candidate unicode (`\uXXXX`) or hex (`\xXX`) escaped token (>= 1 escape).
    static let escapeEncodedCandidatePattern = CompiledPattern(
        #"(?:[^\s"'<>]*(?:\\u[0-9A-Fa-f]{4}|\\x[0-9A-Fa-f]{2})){1,}[^\s"'<>]*"#
    )

    /// Candidate contiguous hex-encoded ASCII secret (>= 40 hex chars).
    static let hexCandidatePattern = CompiledPattern(
        #"(?<![A-Za-z0-9])[0-9A-Fa-f]{40,}(?![A-Za-z0-9])"#
    )

    /// Deterministic Luhn checksum check for payment card numbers (13–19 digits).
    public static func isValidLuhn(_ candidate: String) -> Bool {
        var digits: [Int] = []
        digits.reserveCapacity(19)
        for scalar in candidate.unicodeScalars {
            if scalar.value >= 48 && scalar.value <= 57 {
                digits.append(Int(scalar.value - 48))
            } else if scalar == " " || scalar == "-" {
                continue
            } else {
                return false
            }
        }
        guard (13...19).contains(digits.count) else { return false }
        // Reject all-identical digit runs such as 0000000000000000.
        if Set(digits).count == 1 { return false }
        // Standard IIN prefix check (Visa 4, Mastercard 51-55/2221-2720,
        // Amex 34/37, Discover 6011/65/644-649, Diners 300-305/36/38, JCB 35).
        guard hasRecognizedCardPrefix(digits) else { return false }

        var sum = 0
        var shouldDouble = false
        for digit in digits.reversed() {
            var value = digit
            if shouldDouble {
                value *= 2
                if value > 9 { value -= 9 }
            }
            sum += value
            shouldDouble.toggle()
        }
        return sum % 10 == 0
    }

    private static func hasRecognizedCardPrefix(_ digits: [Int]) -> Bool {
        guard digits.count >= 4 else { return false }
        let d0 = digits[0]
        let prefix2 = d0 * 10 + digits[1]
        let prefix3 = prefix2 * 10 + digits[2]
        let prefix4 = prefix3 * 10 + digits[3]
        if d0 == 4 { return true }
        if (51...55).contains(prefix2) || (2221...2720).contains(prefix4) { return true }
        if prefix2 == 34 || prefix2 == 37 { return true }
        if prefix4 == 6011 || prefix2 == 65 || (644...649).contains(prefix3) { return true }
        if (300...305).contains(prefix3) || prefix2 == 36 || prefix2 == 38 { return true }
        if (3528...3589).contains(prefix4) { return true }
        return false
    }
}
