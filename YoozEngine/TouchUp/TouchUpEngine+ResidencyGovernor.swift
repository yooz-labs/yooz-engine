// TouchUpEngine+ResidencyGovernor.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

extension TouchUpEngine {
    func applyQualityResidencyCap(loaded: Bool) {
        let overrideBytes: Int? = loaded
            ? residencyPolicy.touchUpCacheCapWhen4BLoadedBytes
            : nil
        let directive = residency.setCategoryBudgetOverride(overrideBytes, for: .touchUp)
        if residency.isResident(.touchUp) {
            applyResidencyDirective(directive)
        }
    }

    func touchQualityActivity() {
        lastQualityActivityAt = now()
        scheduleQualityIdleUnloadIfNeeded()
    }

    func scheduleQualityIdleUnloadIfNeeded() {
        qualityIdleUnloadTask?.cancel()
        qualityIdleUnloadTask = nil
        let ttl = residencyPolicy.qualityIdleTTLSeconds
        guard ttl > 0, qualityInUseCount == 0 else { return }
        qualityIdleUnloadTask = Task { [weak self] in
            let sleepNanos = UInt64(max(0.01, ttl) * 1_000_000_000)
            try? await Task.sleep(nanoseconds: sleepNanos)
            guard !Task.isCancelled else { return }
            await self?.evaluateQualityIdleUnloadIfNeeded()
        }
    }

    /// Unload `yooz-quality-v3` if the idle TTL has elapsed while preserving
    /// `activeModel == .yoozQuality` (ENG-602 16 GB Air Residency Governor).
    @discardableResult
    public func evaluateQualityIdleUnloadIfNeeded() async -> Bool {
        let ttl = residencyPolicy.qualityIdleTTLSeconds
        guard ttl > 0 else { return false }
        guard await isQualityModelLoaded else { return false }
        // Re-check synchronously after the `await isQualityModelLoaded` hop so no
        // concurrent `processWithActiveModel` / `prewarmPrefix` can increment
        // `qualityInUseCount` before `unload(.yoozQuality)` begins.
        guard qualityInUseCount == 0,
              let last = lastQualityActivityAt,
              now().timeIntervalSince(last) >= ttl else {
            return false
        }
        await unloadQualityPreservingActiveSelection()
        return true
    }

    private func unloadQualityPreservingActiveSelection() async {
        await unload(.yoozQuality)
        qualityUnloadedForGovernor = true
        let row = await catalogRow(for: .yoozQuality)
        await publishLoadStateChanged(LLMModelType.yoozQuality.rawValue, state: row.loadState)
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .residencyChanged,
            module: Self.selectionStoreModule,
            modelId: LLMModelType.yoozQuality.rawValue
        ))
    }

    /// Handle macOS memory pressure events.
    ///
    /// - `.warning`: drops cached KV state across loaded tiers on all machines.
    /// - `.critical`: drops cached KV state on all machines, and on `.constrained16GB`
    ///   (`<= 18 GiB`) systems also unloads idle `yooz-quality-v3` while preserving
    ///   `activeModel == .yoozQuality`. (`>= 24 GB` machines keep Quality resident.)
    public func handleMemoryPressure(_ level: TouchUpMemoryPressureLevel) async {
        switch level {
        case .normal:
            break
        case .warning:
            _ = await clearCache(nil)
        case .critical:
            _ = await clearCache(nil)
            guard residencyPolicy.tier == .constrained16GB else { return }
            guard await isQualityModelLoaded else { return }
            // Re-check synchronously after `await isQualityModelLoaded` with no
            // suspension point before initiating `unload(.yoozQuality)`.
            if qualityInUseCount == 0 {
                await unloadQualityPreservingActiveSelection()
            }
        }
    }

    func installMemoryPressureMonitorIfNeeded() {
        guard memoryPressureSource == nil else { return }
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: DispatchQueue.global(qos: .utility)
        )
        source.setEventHandler { [weak self] in
            let event = source.data
            let level: TouchUpMemoryPressureLevel
            if event.contains(.critical) {
                level = .critical
            } else if event.contains(.warning) {
                level = .warning
            } else {
                return
            }
            Task { await self?.handleMemoryPressure(level) }
        }
        source.resume()
        memoryPressureSource = source
    }
}
