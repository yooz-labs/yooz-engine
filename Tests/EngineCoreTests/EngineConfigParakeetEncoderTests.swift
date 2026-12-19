// EngineConfigParakeetEncoderTests.swift
// EngineCoreTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

@testable import EngineCore
import XCTest

final class EngineConfigParakeetEncoderTests: XCTestCase {
    func testParakeetEncoderBackendDefaultIsAuto() {
        XCTAssertEqual(EngineConfig.defaultParakeetEncoderBackend, .auto)
        XCTAssertEqual(EngineConfig.parakeetEncoderBackend(environment: [:]), .auto)
    }

    func testParakeetEncoderBackendParsesAllCasesAndNormalizesCaseWhitespace() {
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "auto"]),
            .auto
        )
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "coreml"]),
            .coreml
        )
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "mlx"]),
            .mlx
        )
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "  CoReML \n"]),
            .coreml
        )
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "MLX"]),
            .mlx
        )
    }

    func testParakeetEncoderBackendFallsBackToDefaultOnBlankOrUnknown() {
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": ""]),
            EngineConfig.defaultParakeetEncoderBackend
        )
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "   "]),
            EngineConfig.defaultParakeetEncoderBackend
        )
        XCTAssertEqual(
            EngineConfig.parakeetEncoderBackend(environment: ["YOOZ_PARAKEET_ENCODER_BACKEND": "ane_unknown"]),
            EngineConfig.defaultParakeetEncoderBackend
        )
    }

    func testParakeetEncoderBackendCodableAndCaseIterable() throws {
        XCTAssertEqual(ParakeetEncoderBackend.allCases, [.auto, .coreml, .mlx])
        for backend in ParakeetEncoderBackend.allCases {
            let encoded = try JSONEncoder().encode(backend)
            let decoded = try JSONDecoder().decode(ParakeetEncoderBackend.self, from: encoded)
            XCTAssertEqual(decoded, backend)
        }
    }

    func testParakeetCoreMLPathEnvParsing() {
        XCTAssertNil(EngineConfig.parakeetCoreMLPath(environment: [:]))
        XCTAssertNil(EngineConfig.parakeetCoreMLPath(environment: ["YOOZ_PARAKEET_COREML_PATH": ""]))
        XCTAssertNil(EngineConfig.parakeetCoreMLPath(environment: ["YOOZ_PARAKEET_COREML_PATH": "   "]))

        let url = EngineConfig.parakeetCoreMLPath(
            environment: ["YOOZ_PARAKEET_COREML_PATH": "/tmp/ParakeetEncoder.mlmodelc"]
        )
        XCTAssertEqual(url?.path, "/tmp/ParakeetEncoder.mlmodelc")
    }
}
