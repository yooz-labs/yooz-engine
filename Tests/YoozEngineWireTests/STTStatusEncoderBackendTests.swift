// STTStatusEncoderBackendTests.swift
// YoozEngineWireTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import XCTest
@testable import YoozEngineWire

final class STTStatusEncoderBackendTests: XCTestCase {
    func testSTTStatusOmitsEncoderBackendWhenNil() throws {
        let status = STTStatus(
            loaded: true,
            language: "en",
            streaming: false,
            progress: nil,
            state: .ready,
            lastError: nil
        )
        XCTAssertNil(status.encoderBackend)

        let data = try JSONEncoder().encode(status)
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertNil(json["encoderBackend"], "encoderBackend must be omitted on encode when nil")

        let decoded = try JSONDecoder().decode(STTStatus.self, from: data)
        XCTAssertEqual(decoded, status)
        XCTAssertNil(decoded.encoderBackend)
    }

    func testSTTStatusRoundTripsCoreMLAndMLXEncoderBackend() throws {
        for label in ["coreml_ane", "mlx_gpu"] {
            let status = STTStatus(
                loaded: true,
                language: "en",
                streaming: false,
                progress: nil,
                state: .ready,
                lastError: nil,
                encoderBackend: label
            )
            let data = try JSONEncoder().encode(status)
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            XCTAssertEqual(json["encoderBackend"] as? String, label)

            let decoded = try JSONDecoder().decode(STTStatus.self, from: data)
            XCTAssertEqual(decoded, status)
            XCTAssertEqual(decoded.encoderBackend, label)
        }
    }

    func testLegacySTTStatusJSONDecodesWithNilEncoderBackend() throws {
        let legacyJSON = #"{"loaded":true,"language":"en","streaming":false,"state":"ready"}"#
        let decoded = try JSONDecoder().decode(STTStatus.self, from: Data(legacyJSON.utf8))
        XCTAssertTrue(decoded.loaded)
        XCTAssertEqual(decoded.language, "en")
        XCTAssertEqual(decoded.state, .ready)
        XCTAssertNil(decoded.encoderBackend)
    }
}
