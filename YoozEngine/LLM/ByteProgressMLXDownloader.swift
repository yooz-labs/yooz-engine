// ByteProgressMLXDownloader.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

#if canImport(MLXLMCommon) && canImport(MLXHuggingFace)
import HuggingFace
import MLXHuggingFace
import MLXLMCommon

/// `MLXLMCommon.Downloader` bridge backed by ``ByteProgressHubDownloader``.
///
/// Replaces `#hubDownloader()` so `loadModelContainer(...)` receives genuine
/// 1% byte-accurate `Progress` updates even for single-blob `.safetensors`
/// checkpoints (such as `Yooz-Quality 4B`), instead of stalling at 0% until
/// the multi-GB weights file finishes.
struct ByteProgressMLXDownloader: MLXLMCommon.Downloader {
    private let downloader: ByteProgressHubDownloader

    init(downloader: ByteProgressHubDownloader = .shared) {
        self.downloader = downloader
    }

    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Progress) -> Void
    ) async throws -> URL {
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw HuggingFaceDownloaderError.invalidRepositoryID(id)
        }
        let resolvedRevision = revision ?? "main"
        let progress = Progress(totalUnitCount: 0)

        return try await downloader.downloadSnapshot(
            of: repoID,
            kind: .model,
            revision: resolvedRevision,
            matching: patterns,
            localFilesOnly: false,
            progressHandler: { update in
                let total = max(update.totalBytes, 1)
                let completed = min(max(update.completedBytes, 0), total)
                progress.totalUnitCount = total
                progress.completedUnitCount = completed
                progressHandler(progress)
            }
        )
    }
}
#endif
