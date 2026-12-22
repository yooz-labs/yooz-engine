// InfiniteCacheProbe.swift
// InfiniteModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

private let infiniteCacheLogger = Logger(
    subsystem: "live.yooz.engine",
    category: "InfiniteCacheProbe"
)

enum InfiniteCacheProbe {
    static func isCached(_ descriptor: InfiniteBackendDescriptor) -> Bool {
        guard let repository = descriptor.repository else {
            return false
        }
        guard let repo = HubSnapshotProbe.repoID(for: repository.id) else {
            infiniteCacheLogger.error("Malformed Infinite HF id \(repository.id, privacy: .public)")
            return false
        }

        let requiredExtensions = descriptor.requiredCachedFiles.filter { $0.hasPrefix(".") }
        return HubSnapshotProbe.hubCacheSnapshots(for: repo).contains { snapshot in
            snapshot.lastPathComponent == repository.revision
                && HubSnapshotProbe.hasRequiredModelFiles(
                    in: snapshot,
                    requiredExtensions: requiredExtensions
                )
        }
    }
}
