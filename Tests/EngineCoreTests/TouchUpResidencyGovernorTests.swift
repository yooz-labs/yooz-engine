// TouchUpResidencyGovernorTests.swift
// EngineCoreTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import XCTest
@testable import EngineCore

final class TouchUpResidencyGovernorTests: XCTestCase {
    private let gib: UInt64 = 1024 * 1024 * 1024
    private let mib: Int = 1024 * 1024

    func test16GBTierPolicyDefaults() {
        let policy = TouchUpResidencyPolicy(physicalMemoryBytes: 16 * gib, environment: [:])
        XCTAssertEqual(policy.tier, .constrained16GB)
        XCTAssertTrue(policy.keepLightHotWithQuality)
        XCTAssertEqual(policy.touchUpCacheCapWhen4BLoadedBytes, 384 * mib)
        XCTAssertEqual(policy.standardTouchUpCacheCapBytes, 512 * mib)
        XCTAssertEqual(policy.qualityIdleTTLSeconds, 180)
        XCTAssertEqual(policy.touchUpCacheCapBytes(isQuality4BLoaded: true), 384 * mib)
        XCTAssertEqual(policy.touchUpCacheCapBytes(isQuality4BLoaded: false), 512 * mib)
    }

    func test18GiBBoundaryUsesConstrainedTierAnd24GiBUsesStandardTier() {
        let boundary18 = TouchUpResidencyPolicy(physicalMemoryBytes: 18 * gib, environment: [:])
        XCTAssertEqual(boundary18.tier, .constrained16GB)
        XCTAssertTrue(boundary18.keepLightHotWithQuality)
        XCTAssertEqual(boundary18.qualityIdleTTLSeconds, 180)

        let tier24 = TouchUpResidencyPolicy(physicalMemoryBytes: 24 * gib, environment: [:])
        XCTAssertEqual(tier24.tier, .standard24GBPlus)
        XCTAssertFalse(tier24.keepLightHotWithQuality)
        XCTAssertEqual(tier24.touchUpCacheCapWhen4BLoadedBytes, 512 * mib)
        XCTAssertEqual(tier24.qualityIdleTTLSeconds, 0)

        let tier64 = TouchUpResidencyPolicy(physicalMemoryBytes: 64 * gib, environment: [:])
        XCTAssertEqual(tier64.tier, .standard24GBPlus)
        XCTAssertFalse(tier64.keepLightHotWithQuality)
        XCTAssertEqual(tier64.qualityIdleTTLSeconds, 0)
    }

    func test16GBEnvOverridesClampCacheAndHonorTTL() {
        let policy = TouchUpResidencyPolicy(
            physicalMemoryBytes: 16 * gib,
            environment: [
                EngineConfig.mlxAir4BCacheMBEnvVar: "900",
                EngineConfig.touchUp4BIdleTTLSecEnvVar: "45",
            ]
        )
        XCTAssertEqual(policy.touchUpCacheCapWhen4BLoadedBytes, 512 * mib)
        XCTAssertEqual(policy.qualityIdleTTLSeconds, 45)

        let custom256 = TouchUpResidencyPolicy(
            physicalMemoryBytes: 16 * gib,
            environment: [EngineConfig.mlxAir4BCacheMBEnvVar: "256"]
        )
        XCTAssertEqual(custom256.touchUpCacheCapWhen4BLoadedBytes, 256 * mib)
    }

    func testMLXResidencyCategoryBudgetOverrideFor4BCappedTier() {
        let residency = MLXResidency()
        _ = residency.register(.stt)
        _ = residency.register(.touchUp)
        XCTAssertEqual(residency.currentCacheLimitBytes(), 1024 * mib)

        let capped = residency.setCategoryBudgetOverride(384 * mib, for: .touchUp)
        XCTAssertFalse(capped.flush)
        XCTAssertEqual(capped.cacheLimitBytes, (512 + 384) * mib)
        XCTAssertEqual(residency.currentCacheLimitBytes(), (512 + 384) * mib)

        let restored = residency.setCategoryBudgetOverride(nil, for: .touchUp)
        XCTAssertFalse(restored.flush)
        XCTAssertEqual(restored.cacheLimitBytes, 1024 * mib)
    }

    func testPrewarmEnvHelpersAndSHA256Hex() {
        XCTAssertTrue(EngineConfig.isTouchUpPrewarmEnabled(environment: [:]))
        XCTAssertFalse(EngineConfig.isTouchUpPrewarmEnabled(environment: ["YOOZ_TOUCHUP_PREWARM_ENABLED": "0"]))
        XCTAssertFalse(EngineConfig.shouldClearPrefixOnSessionReset(environment: [:]))
        XCTAssertTrue(EngineConfig.shouldClearPrefixOnSessionReset(environment: ["YOOZ_TOUCHUP_CLEAR_PREFIX_ON_RESET": "1"]))

        XCTAssertEqual(
            EngineConfig.sha256Hex("hello"),
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        )
    }

    func testTouchUpPrewarmSpecIsConvertedAndInManifest() {
        XCTAssertTrue(EndpointSpecs.converted.contains(EndpointSpecs.touchUpPrewarm))
        let manifestKeys = Set(RouteManifest.all.map(\.key))
        XCTAssertTrue(manifestKeys.contains("POST /v1/touchup/prewarm"))
    }
}
