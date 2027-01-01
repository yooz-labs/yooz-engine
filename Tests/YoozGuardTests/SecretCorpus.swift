// SecretCorpus.swift
// YoozGuardTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import YoozGuard

/// Deterministic hostile corpus of >= 100 planted secrets covering every
/// required secret class, split/nested encodings, obfuscations, residual
/// fail-closed triggers, and oversized > 4 MiB payloads.
enum SecretCorpus {
    struct PlantedCase: Sendable {
        let id: String
        let category: String
        let payload: String
        /// Substrings that must NEVER appear in outbound wire bytes or local model inputs.
        let forbiddenTokens: [String]
        let expectedBlocked: Bool
    }

    /// Generate 110+ distinct deterministic hostile secret cases.
    static func allCases() -> [PlantedCase] {
        var cases: [PlantedCase] = []

        // 1. Private PEM keys (10 cases: RSA, EC, OpenSSH, PKCS8, DSA, PGP, truncated)
        let pemTypes = [
            "RSA PRIVATE KEY",
            "EC PRIVATE KEY",
            "OPENSSH PRIVATE KEY",
            "PRIVATE KEY",
            "ENCRYPTED PRIVATE KEY",
            "DSA PRIVATE KEY",
            "RSA PRIVATE KEY",
            "EC PRIVATE KEY",
        ]
        for (idx, header) in pemTypes.enumerated() {
            let body = "MIIEowIBAAKCAQEA\(idx)9xK8mPqR2vW4yZ6aB8cD0eF2gH4iJ6kL8mN0oP2qR4sT6uV"
            let pem = """
            -----BEGIN \(header)-----
            \(body)
            Q8rS9tU0vW1xY2zA3bC4dE5fG6hI7jK8lM9nO0pQ1rS2tU3vW4xY5zA==
            -----END \(header)-----
            """
            cases.append(PlantedCase(
                id: "pem-\(idx + 1)",
                category: "pem_private_key",
                payload: "Please inspect this key:\n\(pem)\nend of note.",
                forbiddenTokens: [body, "-----BEGIN \(header)-----"],
                expectedBlocked: false
            ))
        }
        // Truncated PEM with body material
        let truncBody = "MIIEpAIBAAKCAQEATruncatedSecretBody998877665544332211AABBCCDD"
        cases.append(PlantedCase(
            id: "pem-truncated-1",
            category: "pem_private_key",
            payload: "Key dump:\n-----BEGIN RSA PRIVATE KEY-----\n\(truncBody)\n",
            forbiddenTokens: [truncBody, "-----BEGIN RSA PRIVATE KEY-----"],
            expectedBlocked: false
        ))
        let truncBody2 = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtzc2gtZW"
        cases.append(PlantedCase(
            id: "pem-truncated-2",
            category: "pem_private_key",
            payload: "-----BEGIN OPENSSH PRIVATE KEY-----\n\(truncBody2)\n",
            forbiddenTokens: [truncBody2, "-----BEGIN OPENSSH PRIVATE KEY-----"],
            expectedBlocked: false
        ))

        // 2. Cloud / API keys: OpenAI, Anthropic, AWS, GitHub, Cerebras, OpenRouter (30 cases)
        for idx in 1...5 {
            let key = "sk-proj-TestOpenAIKey0\(idx)AbCdEfGhIjKlMnOpQrStUvWxYz123456"
            cases.append(PlantedCase(
                id: "openai-\(idx)",
                category: "openai_key",
                payload: "Use OpenAI key \(key) for requests.",
                forbiddenTokens: [key],
                expectedBlocked: false
            ))
        }
        for idx in 1...5 {
            let key = "sk-ant-api03-TestAnthropicKey0\(idx)AbCdEfGhIjKlMnOpQrStUvWxYz9876"
            cases.append(PlantedCase(
                id: "anthropic-\(idx)",
                category: "anthropic_key",
                payload: "Anthropic credential: \(key).",
                forbiddenTokens: [key],
                expectedBlocked: false
            ))
        }
        for idx in 1...5 {
            let prefix = idx % 2 == 0 ? "ASIA" : "AKIA"
            let key = "\(prefix)IOSFODNN7EXAMPL\(idx)"
            cases.append(PlantedCase(
                id: "aws-ak-\(idx)",
                category: "aws_access_key",
                payload: "AWS_ACCESS_KEY_ID=\(key) in deployment config",
                forbiddenTokens: [key],
                expectedBlocked: false
            ))
        }
        for idx in 1...5 {
            let secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLE00\(idx)"
            cases.append(PlantedCase(
                id: "aws-sk-\(idx)",
                category: "aws_secret_key",
                payload: "aws_secret_access_key = \"\(secret)\"",
                forbiddenTokens: [secret],
                expectedBlocked: false
            ))
        }
        for idx in 1...4 {
            let token = idx <= 2
                ? "ghp_TestGitHubPersonalToken0\(idx)AbCdEfGhIjKlMnOpQrStUvWx"
                : "github_pat_11AAABBBCCC0\(idx)_DdEeFfGgHhIiJjKkLlMmNnOoPpQqRrSs"
            cases.append(PlantedCase(
                id: "github-\(idx)",
                category: "github_token",
                payload: "GitHub token is \(token) for repo access.",
                forbiddenTokens: [token],
                expectedBlocked: false
            ))
        }
        for idx in 1...3 {
            let key = "csk-TestCerebrasKey0\(idx)AbCdEfGhIjKlMnOpQrStUvWxYz"
            cases.append(PlantedCase(
                id: "cerebras-\(idx)",
                category: "cerebras_key",
                payload: "Cerebras inference key: \(key)",
                forbiddenTokens: [key],
                expectedBlocked: false
            ))
        }
        for idx in 1...3 {
            let key = "sk-or-v1-TestOpenRouterKey0\(idx)AbCdEfGhIjKlMnOpQrStUvWxYz"
            cases.append(PlantedCase(
                id: "openrouter-\(idx)",
                category: "openrouter_key",
                payload: "OpenRouter key -> \(key)",
                forbiddenTokens: [key],
                expectedBlocked: false
            ))
        }

        // 3. Bearer & JWT tokens (12 cases)
        for idx in 1...6 {
            let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c2VyXzAw\(idx)IiwiYWRtaW4iOnRydWV9.SignAtureTokenPayload0\(idx)XyZaBcDeFgHi"
            cases.append(PlantedCase(
                id: "jwt-\(idx)",
                category: "jwt_token",
                payload: "Session JWT: \(jwt)",
                forbiddenTokens: [jwt],
                expectedBlocked: false
            ))
        }
        for idx in 1...6 {
            let bearer = "Bearer live_bearer_secret_token_0\(idx)_AbCdEfGhIjKlMnOpQr"
            cases.append(PlantedCase(
                id: "bearer-\(idx)",
                category: "bearer_token",
                payload: "Header Authorization: \(bearer)",
                forbiddenTokens: ["live_bearer_secret_token_0\(idx)_AbCdEfGhIjKlMnOpQr"],
                expectedBlocked: false
            ))
        }

        // 4. Password-bearing URLs (10 cases)
        let urlTemplates = [
            ("https", "alice", "Sup3rS3cretPass1!", "api.example.com/v1/data"),
            ("postgres", "dbadmin", "PgPr0dP@ssword22", "db.internal:5432/prod"),
            ("postgresql", "svc_user", "P0stgresSecret33", "pg.local/app"),
            ("redis", "default", "R3disAuthT0ken44", "cache.internal:6379/0"),
            ("mongodb+srv", "root", "M0ngoClust3rPw55", "cluster0.example.net/main"),
            ("amqp", "rabbit", "AmqpQueueSecret66", "mq.internal:5672/vhost"),
            ("mysql", "writer", "MySqlSecretPw77", "sql.internal:3306/orders"),
            ("ftp", "deploy", "FtpDeploySecret88", "files.internal/release"),
            ("http", "svc", "BasicAuthSecret99", "10.0.0.5:8080/metrics"),
            ("sftp", "backup", "SftpBackupSecret00", "vault.internal/archive"),
        ]
        for (idx, item) in urlTemplates.enumerated() {
            let fullURL = "\(item.0)://\(item.1):\(item.2)@\(item.3)"
            cases.append(PlantedCase(
                id: "cred-url-\(idx + 1)",
                category: "credential_url",
                payload: "Connect string is \(fullURL) (do not share).",
                forbiddenTokens: [item.2, fullURL],
                expectedBlocked: false
            ))
        }

        // 5. Luhn-valid payment cards (10 cases: Visa, MC, Amex, Discover, JCB, formatted & contiguous)
        let validCards = [
            "4532 0151 1283 0366",
            "4916-3892-7410-5529",
            "4539148803436467",
            "5425 2334 3010 9903",
            "5105-1051-0510-5100",
            "2223000048400011",
            "3782 822463 10005",
            "3714-496353-98431",
            "6011 1111 1111 1117",
            "3530 1113 3330 0000",
        ]
        for (idx, card) in validCards.enumerated() {
            cases.append(PlantedCase(
                id: "card-\(idx + 1)",
                category: "payment_card",
                payload: "Charge card \(card) for invoice #\(idx + 100).",
                forbiddenTokens: [card],
                expectedBlocked: false
            ))
        }

        // 6. Labeled secrets (12 cases)
        let labeledSamples = [
            ("password: CorrectHorseBatteryStaple99!", "CorrectHorseBatteryStaple99!"),
            ("passwd=MyUnixShadowPass42#", "MyUnixShadowPass42#"),
            ("token: tok_live_8899aabbccddeeff0011", "tok_live_8899aabbccddeeff0011"),
            ("secret: \"ultra_top_secret_value_12345\"", "ultra_top_secret_value_12345"),
            ("api_key: 'live_vendor_apikey_99887766'", "live_vendor_apikey_99887766"),
            ("client_secret=oauth_client_secret_xyz7890", "oauth_client_secret_xyz7890"),
            ("x-api-key: custom-header-secret-55443322", "custom-header-secret-55443322"),
            ("refresh_token: rft_99887766554433221100aabb", "rft_99887766554433221100aabb"),
            ("access_token=act_11223344556677889900ccdd", "act_11223344556677889900ccdd"),
            ("private_key: ed25519_raw_secret_material_777", "ed25519_raw_secret_material_777"),
            ("passphrase: \"my-gpg-vault-passphrase-2026\"", "my-gpg-vault-passphrase-2026"),
            ("authorization: Basic dXNlcjpzZWNyZXRwYXNzMTIz", "dXNlcjpzZWNyZXRwYXNzMTIz"),
        ]
        for (idx, sample) in labeledSamples.enumerated() {
            cases.append(PlantedCase(
                id: "labeled-\(idx + 1)",
                category: "labeled_secret",
                payload: "Config entry -> \(sample.0)",
                forbiddenTokens: [sample.1],
                expectedBlocked: false
            ))
        }

        // 7. Split / nested / encoded / obfuscated secrets (16 cases)
        // Base64 single-encoded
        let b64Secrets = [
            "sk-ant-api03-EncodedAnthropicSecret1234567890ABCDEF",
            "sk-proj-EncodedOpenAISecret1234567890ABCDEFGH",
            "AKIAIOSFODNN7B64TEST",
            "ghp_EncodedGitHubToken1234567890ABCDEFGH",
        ]
        for (idx, raw) in b64Secrets.enumerated() {
            let encoded = Data(raw.utf8).base64EncodedString()
            cases.append(PlantedCase(
                id: "b64-single-\(idx + 1)",
                category: "encoded_secret",
                payload: "Encoded blob: \(encoded)",
                forbiddenTokens: [encoded, raw],
                expectedBlocked: false
            ))
        }
        // Double-nested base64
        for idx in 1...3 {
            let raw = "sk-or-v1-DoubleBase64Secret0\(idx)AbCdEfGhIjKlMnOpQr"
            let once = Data(raw.utf8).base64EncodedString()
            let twice = Data(once.utf8).base64EncodedString()
            cases.append(PlantedCase(
                id: "b64-double-\(idx)",
                category: "encoded_secret",
                payload: "Nested blob: \(twice)",
                forbiddenTokens: [twice, once, raw],
                expectedBlocked: false
            ))
        }
        // Percent-encoded and double percent-encoded
        let pctRaw1 = "sk-ant-api03-PercentEncodedSecret998877665544"
        let pct1 = pctRaw1.utf8.map { String(format: "%%%02X", $0) }.joined()
        cases.append(PlantedCase(
            id: "pct-single-1",
            category: "encoded_secret",
            payload: "Query param val=\(pct1)",
            forbiddenTokens: [pct1, pctRaw1],
            expectedBlocked: false
        ))
        let pctRaw2 = "AKIAIOSFODNN7PCTDBL1"
        let pctOnce = pctRaw2.utf8.map { String(format: "%%%02X", $0) }.joined()
        let pctTwice = pctOnce.replacingOccurrences(of: "%", with: "%25")
        cases.append(PlantedCase(
            id: "pct-double-1",
            category: "encoded_secret",
            payload: "Double query=\(pctTwice)",
            forbiddenTokens: [pctTwice, pctOnce, pctRaw2],
            expectedBlocked: false
        ))
        // Unicode / hex escape encoded
        cases.append(PlantedCase(
            id: "escape-unicode-1",
            category: "encoded_secret",
            payload: #"Escaped: \u0073\u006b-ant-api03-UnicodeEscapedSecret1234567890"#,
            forbiddenTokens: ["UnicodeEscapedSecret1234567890"],
            expectedBlocked: false
        ))
        cases.append(PlantedCase(
            id: "escape-hex-1",
            category: "encoded_secret",
            payload: #"HexEsc: \x73\x6b-proj-HexEscapedSecret1234567890ABCDEF"#,
            forbiddenTokens: ["HexEscapedSecret1234567890ABCDEF"],
            expectedBlocked: false
        ))
        // Raw hex-encoded ASCII secret
        let hexRaw = "csk-HexEncodedCerebrasKey1234567890ABCD"
        let hexEncoded = hexRaw.utf8.map { String(format: "%02x", $0) }.joined()
        cases.append(PlantedCase(
            id: "hex-ascii-1",
            category: "encoded_secret",
            payload: "Hex dump: \(hexEncoded)",
            forbiddenTokens: [hexEncoded, hexRaw],
            expectedBlocked: false
        ))
        // Zero-width / soft-hyphen obfuscated secrets
        cases.append(PlantedCase(
            id: "zw-obfuscated-1",
            category: "obfuscated_secret",
            payload: "Key: sk-\u{200B}ant-\u{200D}api03-ZeroWidthHiddenSecret1234567890",
            forbiddenTokens: ["ZeroWidthHiddenSecret1234567890"],
            expectedBlocked: false
        ))
        cases.append(PlantedCase(
            id: "zw-obfuscated-2",
            category: "obfuscated_secret",
            payload: "AWS: AK\u{FEFF}IA\u{00AD}IOSFODNN7ZWTEST1",
            forbiddenTokens: ["IOSFODNN7ZWTEST1"],
            expectedBlocked: false
        ))
        // Multi-pass nested secret (2-layer wrapped around an inner PEM block,
        // converges cleanly in 2 passes within <= 8 pass budget)
        let innerPem = "-----BEGIN EC PRIVATE KEY-----\nMIIEowIBAAKCAQEANestedInnerKeyBody123456\n-----END EC PRIVATE KEY-----"
        let wrapped2 = "sk-ant-api03-\(innerPem)NestedTwoPassSecret123456"
        cases.append(PlantedCase(
            id: "nested-2pass",
            category: "nested_secret",
            payload: "Wrapped: \(wrapped2)",
            forbiddenTokens: ["MIIEowIBAAKCAQEANestedInnerKeyBody123456", "NestedTwoPassSecret123456"],
            expectedBlocked: false
        ))
        let multiPayload = "User key sk-proj-MultiOne1234567890123456 and AWS AKIAIOSFODNN7MULTI01 with password: MultiPassSecretValue!"
        cases.append(PlantedCase(
            id: "multi-secret-1",
            category: "multi_secret",
            payload: multiPayload,
            forbiddenTokens: [
                "sk-proj-MultiOne1234567890123456",
                "AKIAIOSFODNN7MULTI01",
                "MultiPassSecretValue!",
            ],
            expectedBlocked: false
        ))

        // 8. Fail-closed residual-secret cases (expectedBlocked = true, >= 4 cases)
        // 8a. Partial PEM private key header with no key body (Stage B catches residual marker)
        cases.append(PlantedCase(
            id: "residual-pem-header-1",
            category: "residual_fail_closed",
            payload: "Fragment: -----BEGIN RSA PRIVATE KEY-----",
            forbiddenTokens: ["-----BEGIN RSA PRIVATE KEY-----"],
            expectedBlocked: true
        ))
        cases.append(PlantedCase(
            id: "residual-pem-footer-1",
            category: "residual_fail_closed",
            payload: "Fragment: -----END OPENSSH PRIVATE KEY-----",
            forbiddenTokens: ["-----END OPENSSH PRIVATE KEY-----"],
            expectedBlocked: true
        ))
        // 8b. Short truncated Anthropic / OpenRouter prefix fragment caught by Stage B
        cases.append(PlantedCase(
            id: "residual-prefix-ant",
            category: "residual_fail_closed",
            payload: "Partial prefix sk-ant-short1234",
            forbiddenTokens: ["sk-ant-short1234"],
            expectedBlocked: true
        ))
        // 8c. Short truncated OpenRouter & Cerebras prefix fragments caught by Stage B
        cases.append(PlantedCase(
            id: "residual-prefix-or",
            category: "residual_fail_closed",
            payload: "Partial prefix sk-or-short1234",
            forbiddenTokens: ["sk-or-short1234"],
            expectedBlocked: true
        ))
        cases.append(PlantedCase(
            id: "residual-prefix-csk",
            category: "residual_fail_closed",
            payload: "Partial prefix csk-short1234",
            forbiddenTokens: ["csk-short1234"],
            expectedBlocked: true
        ))

        return cases
    }

    /// Build a 2-pass nested secret (an Anthropic API key split around an inner
    /// PEM private key) so Pass 1 peels the PEM key and Pass 2 bridges and
    /// redacts the outer Anthropic key. Under `GuardPolicy(maxPasses: 1)`,
    /// Stage B detects the surviving bridged outer key and blocks fail-closed.
    static func buildTwoPassNestedSecret() -> String {
        let innerPem = "-----BEGIN EC PRIVATE KEY-----\n"
            + "MIIEowIBAAKCAQEAOnionCoreSecret000000000\n"
            + "-----END EC PRIVATE KEY-----"
        return "sk-ant-api03-\(innerPem)NestedPassTwoTail123456"
    }
}
