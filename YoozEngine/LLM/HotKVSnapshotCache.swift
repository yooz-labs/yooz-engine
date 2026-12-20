// HotKVSnapshotCache.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

#if canImport(MLXLMCommon)
import MLX
#endif

/// Composite cache key for `HotKVSnapshotCache`, isolating pre-user KV/Mamba prefix
/// snapshots across models, active LoRA adapters, system prompts, and token counts.
struct PromptKVSlotKey: Hashable, Sendable {
    let modelId: String
    let adapterId: String
    let systemPromptSHA256: String
    let tokenCount: Int
}

/// Protocol satisfied by cached prefix snapshot entries so `HotKVSnapshotCache`
/// can be unit-tested on CPU without Metal tensor allocations.
protocol HotKVSnapshotEntry {
    var modelId: String { get }
    var adapterId: String { get }
    var systemPromptSHA256: String { get }
    var systemPrompt: String { get }
    var tokenCount: Int { get }
    var prefixTokenIDs: [Int] { get }
    var estimatedBytes: Int { get }
    var isVerifiedPreUser: Bool { get }
}

extension HotKVSnapshotEntry {
    var slotKey: PromptKVSlotKey {
        PromptKVSlotKey(
            modelId: modelId,
            adapterId: adapterId,
            systemPromptSHA256: systemPromptSHA256,
            tokenCount: tokenCount
        )
    }

    func matches(
        modelId: String,
        adapterId: String,
        promptSHA256: String,
        systemPrompt: String
    ) -> Bool {
        isVerifiedPreUser
            && self.modelId == modelId
            && self.adapterId == adapterId
            && self.systemPromptSHA256 == promptSHA256
            && self.systemPrompt == systemPrompt
    }
}

/// Byte-budgeted, slot-bounded LRU cache for verified pre-user prefix KV/Mamba snapshots.
///
/// Default limits: `maxBytes = 192 MiB`, `maxSlots = 3` (accommodating e.g.
/// `vanilla:stage1`, `nava-touchup:full`, `nava-touchup:standard` simultaneously
/// without exceeding ~192 MiB).
struct HotKVSnapshotCache<Entry: HotKVSnapshotEntry> {
    static var defaultMaxBytes: Int { 192 * 1024 * 1024 }
    static var defaultMaxSlots: Int { 3 }

    let maxBytes: Int
    let maxSlots: Int

    private var entries: [PromptKVSlotKey: Entry] = [:]
    /// Ordered from least-recently-used (`first`) to most-recently-used (`last`).
    private var lruOrder: [PromptKVSlotKey] = []
    private(set) var totalBytes: Int = 0

    init(
        maxBytes: Int = HotKVSnapshotCache.defaultMaxBytes,
        maxSlots: Int = HotKVSnapshotCache.defaultMaxSlots
    ) {
        self.maxBytes = max(0, maxBytes)
        self.maxSlots = max(0, maxSlots)
    }

    var count: Int { entries.count }
    var isEmpty: Bool { entries.isEmpty }

    /// Keys ordered from least-recently-used to most-recently-used.
    var orderedKeys: [PromptKVSlotKey] { lruOrder }

    /// Most recently used entry, if any.
    var mostRecentEntry: Entry? {
        guard let lastKey = lruOrder.last else { return nil }
        return entries[lastKey]
    }

    /// Look up a matching pre-user snapshot by `(modelId, adapterId, promptSHA256, systemPrompt)`
    /// without requiring `tokenCount` up front (used by `prewarm`). Promotes hit to MRU.
    mutating func lookup(
        modelId: String,
        adapterId: String,
        promptSHA256: String,
        systemPrompt: String
    ) -> Entry? {
        // Scan from MRU to LRU so most-recent slot is checked first.
        for key in lruOrder.reversed() {
            guard key.modelId == modelId,
                  key.adapterId == adapterId,
                  key.systemPromptSHA256 == promptSHA256,
                  let entry = entries[key],
                  entry.matches(
                      modelId: modelId,
                      adapterId: adapterId,
                      promptSHA256: promptSHA256,
                      systemPrompt: systemPrompt
                  )
            else { continue }
            touch(key)
            return entry
        }
        return nil
    }

    /// Look up a matching pre-user snapshot AND verify exact prefix token IDs against `fullTokenIDs`.
    /// Promotes hit to MRU.
    mutating func lookup(
        modelId: String,
        adapterId: String,
        promptSHA256: String,
        systemPrompt: String,
        fullTokenIDs: [Int]
    ) -> Entry? {
        for key in lruOrder.reversed() {
            guard key.modelId == modelId,
                  key.adapterId == adapterId,
                  key.systemPromptSHA256 == promptSHA256,
                  let entry = entries[key],
                  entry.matches(
                      modelId: modelId,
                      adapterId: adapterId,
                      promptSHA256: promptSHA256,
                      systemPrompt: systemPrompt
                  ),
                  entry.tokenCount > 0,
                  fullTokenIDs.count > entry.tokenCount,
                  Array(fullTokenIDs[..<entry.tokenCount]) == entry.prefixTokenIDs
            else { continue }
            touch(key)
            return entry
        }
        return nil
    }

    /// Insert or replace `entry`, evicting LRU entries as needed to satisfy both
    /// `maxSlots` and `maxBytes`. Returns `true` if `entry` was retained, or
    /// `false` if `entry.estimatedBytes > maxBytes` or cache limits are zero (in
    /// which case existing entries are left untouched).
    @discardableResult
    mutating func insert(_ entry: Entry) -> Bool {
        guard maxSlots > 0, maxBytes > 0, entry.estimatedBytes <= maxBytes else {
            return false
        }

        let key = entry.slotKey
        if let existing = entries.removeValue(forKey: key) {
            totalBytes -= max(0, existing.estimatedBytes)
            lruOrder.removeAll { $0 == key }
        }

        let incomingBytes = max(0, entry.estimatedBytes)

        while !lruOrder.isEmpty
                && (entries.count >= maxSlots || totalBytes + incomingBytes > maxBytes) {
            let victimKey = lruOrder.removeFirst()
            if let victim = entries.removeValue(forKey: victimKey) {
                totalBytes -= max(0, victim.estimatedBytes)
            }
        }

        entries[key] = entry
        lruOrder.append(key)
        totalBytes += incomingBytes
        return true
    }

    @discardableResult
    mutating func invalidate(key: PromptKVSlotKey) -> Entry? {
        guard let removed = entries.removeValue(forKey: key) else { return nil }
        totalBytes -= max(0, removed.estimatedBytes)
        lruOrder.removeAll { $0 == key }
        return removed
    }

    mutating func removeAll() {
        entries.removeAll()
        lruOrder.removeAll()
        totalBytes = 0
    }

    mutating func removeAll(forAdapterId adapterId: String) {
        let keysToRemove = entries.keys.filter { $0.adapterId == adapterId }
        for key in keysToRemove {
            _ = invalidate(key: key)
        }
    }

    mutating func removeUnverified() {
        let keysToRemove = entries.compactMap { key, entry in
            entry.isVerifiedPreUser ? nil : key
        }
        for key in keysToRemove {
            _ = invalidate(key: key)
        }
    }

    private mutating func touch(_ key: PromptKVSlotKey) {
        guard let index = lruOrder.firstIndex(of: key), index != lruOrder.count - 1 else {
            return
        }
        lruOrder.remove(at: index)
        lruOrder.append(key)
    }
}

#if canImport(MLXLMCommon)
func estimateLayerStatesBytes(_ layerStates: [[MLXArray]]) -> Int {
    var total = 0
    for layer in layerStates {
        for tensor in layer {
            total += tensor.size * tensor.dtype.size
        }
    }
    return total
}
#endif
