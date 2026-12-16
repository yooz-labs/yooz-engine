// Copyright 2026 Yooz Labs. All rights reserved.

#if SWIFT_PACKAGE && os(macOS)
import CryptoKit
import Foundation
import GrammarModule
import XCTest
import YoozEngineClient

final class G1GrammarModuleTests: XCTestCase {
    private struct Case: Decodable {
        let input: String
        let expected: String

        init(from decoder: Decoder) throws {
            var row = try decoder.unkeyedContainer()
            _ = try row.decode(String.self) // Sub-pattern
            input = try row.decode(String.self)
            expected = try row.decode(String.self)
            _ = try row.decode(Bool.self) // Destructive if changed
        }
    }

    func testPackagedXPCParity() async throws {
        guard let probePath = ProcessInfo.processInfo.environment["YOOZ_GRAMMAR_XPC_PROBE"] else {
            throw XCTSkip("Set YOOZ_GRAMMAR_XPC_PROBE to the executable from Tests/GrammarXPCProbe/prepare.sh")
        }
        let fixture = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("text-cleanup/tests/g1_golden_suite.json")
        let cases = try JSONDecoder().decode([Case].self, from: Data(contentsOf: fixture))
        XCTAssertEqual(cases.count, 200)
        XCTAssertEqual(Set(cases.map(\.input)).count, 200)
        let requests = cases.map {
            GrammarCheckRequest(text: $0.input, categories: ["grammar", "numbers"], usePOS: false)
        }

        let engine = GrammarEngine.shared
        XCTAssertTrue(engine.isAvailable)
        var swiftPM: [GrammarCheckResponse] = []
        for request in requests {
            let result = await engine.check(text: request.text, categories: request.categories, usePOS: false)
            swiftPM.append(GrammarCheckResponse(result: result.result, correctionsApplied: result.correctionsApplied,
                                                ruleCount: engine.ruleCount))
        }
        // Require both new rules to fire so two stale artifacts cannot pass on equality.
        for input in ["pages 5 - 10", "five dollars"] {
            let canary = try XCTUnwrap(cases.firstIndex { $0.input == input })
            XCTAssertEqual(swiftPM[canary].result, cases[canary].expected, input)
        }

        let xpc = try await runProbe(at: probePath, requests: requests)
        XCTAssertEqual(xpc.count, requests.count)
        for (index, pair) in zip(swiftPM, xpc).enumerated() {
            XCTAssertTrue(pair.0.result.utf8.elementsEqual(pair.1.result.utf8), "G1 row \(index + 1) text")
            XCTAssertEqual(pair.0.correctionsApplied, pair.1.correctionsApplied, "G1 row \(index + 1) corrections")
            XCTAssertEqual(pair.0.ruleCount, pair.1.ruleCount, "G1 row \(index + 1) rule count")
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let swiftPMFingerprint = SHA256.hash(data: try encoder.encode(swiftPM))
        let xpcFingerprint = SHA256.hash(data: try encoder.encode(xpc))
        XCTAssertEqual(swiftPMFingerprint, xpcFingerprint)
        print("G1 rows=\(xpc.count) SwiftPM \(swiftPMFingerprint) XPC \(xpcFingerprint)")
    }

    private func runProbe(at path: String, requests: [GrammarCheckRequest]) async throws -> [GrammarCheckResponse] {
        let temp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: temp, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: temp) }
        let input = temp.appendingPathComponent("requests.json")
        let output = temp.appendingPathComponent("responses.json")
        try JSONEncoder().encode(requests).write(to: input)
        let child = Process()
        child.executableURL = URL(fileURLWithPath: path)
        child.arguments = [input.path, output.path]
        let exited = expectation(description: "Packaged XPC grammar probe exited")
        child.terminationHandler = { _ in exited.fulfill() }
        try child.run()
        let status = await XCTWaiter.fulfillment(of: [exited], timeout: 60)
        guard status == .completed else {
            if child.isRunning { child.terminate() }
            throw ProbeError.timedOut
        }
        guard child.terminationStatus == 0 else {
            throw ProbeError.failed(child.terminationStatus)
        }
        return try JSONDecoder().decode([GrammarCheckResponse].self, from: Data(contentsOf: output))
    }

    private enum ProbeError: Error {
        case timedOut
        case failed(Int32)
    }
}
#endif
