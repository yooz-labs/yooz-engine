// HubSnapshotProbe.swift
// EngineCore
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import HuggingFace
import os.log

private let hubProbeLogger = Logger(
    subsystem: "live.yooz.engine",
    category: "HubSnapshotProbe"
)

/// Shared Hugging Face Hub snapshot probing helpers used across `MLXLLMBackend`,
/// `STTModelHFDownloader`, and `InfiniteCacheProbe`.
public enum HubSnapshotProbe {
    /// Parse a `"namespace/name"` Hugging Face repository id into a typed
    /// `HuggingFace.Repo.ID` using `Repo.ID(rawValue:)`. Returns `nil` for
    /// malformed strings or ids missing a namespace or name.
    public static func repoID(for huggingFaceID: String) -> Repo.ID? {
        let trimmed = huggingFaceID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let repo = Repo.ID(rawValue: trimmed),
              !repo.namespace.isEmpty,
              !repo.name.isEmpty else {
            return nil
        }
        return repo
    }

    /// Enumerate candidate snapshot directories under `hubCacheDirectory` for
    /// `huggingFaceID`, placing the `refs/main` commit first (when present)
    /// followed by remaining snapshots sorted lexicographically.
    public static func snapshotCandidates(
        forHuggingFaceID id: String,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> [URL] {
        guard let repoDirName = ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: id) else {
            return []
        }
        let repoRoot = hubCacheDirectory.appendingPathComponent(repoDirName)
        let snapshotsRoot = repoRoot.appendingPathComponent("snapshots")
        let refsMain = repoRoot.appendingPathComponent("refs").appendingPathComponent("main")

        var candidates: [URL] = []
        var seenNames: Set<String> = []
        if let mainHash = try? String(contentsOf: refsMain, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !mainHash.isEmpty {
            candidates.append(snapshotsRoot.appendingPathComponent(mainHash))
            seenNames.insert(mainHash)
        }
        if let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshotsRoot, includingPropertiesForKeys: nil
        ) {
            for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            where seenNames.insert(entry.lastPathComponent).inserted {
                candidates.append(entry)
            }
        }
        return candidates
    }

    /// Probe `hubCacheDirectory` for a valid cached snapshot of `huggingFaceID`
    /// using `validator` over `snapshotCandidates(forHuggingFaceID:hubCacheDirectory:)`.
    public static func cachedSnapshotDirectory(
        forHuggingFaceID id: String,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory,
        validator: ([URL]) -> URL?
    ) -> URL? {
        let candidates = snapshotCandidates(
            forHuggingFaceID: id,
            hubCacheDirectory: hubCacheDirectory
        )
        return validator(candidates)
    }

    /// Enumerate cached snapshot directories for `repo` in `HubCache`, returning
    /// an empty list when the repo has never been cached (and logging non-ENOENT
    /// filesystem errors at `.warning`).
    public static func hubCacheSnapshots(
        for repo: Repo.ID,
        kind: Repo.Kind = .model,
        cache: HubCache = HubCache()
    ) -> [URL] {
        let snapshotsRoot = cache.snapshotsDirectory(repo: repo, kind: kind)
        do {
            return try FileManager.default.contentsOfDirectory(
                at: snapshotsRoot,
                includingPropertiesForKeys: nil
            )
        } catch let error as NSError where error.code == NSFileReadNoSuchFileError {
            return []
        } catch {
            hubProbeLogger.warning(
                """
                Hub snapshot probe failed for \(repo.namespace, privacy: .public)/\(repo.name, privacy: .public): \
                \(error.localizedDescription, privacy: .public)
                """
            )
            return []
        }
    }

    /// Verify a snapshot directory contains `config.json` and at least one file
    /// matching each required file extension (e.g. `["safetensors"]` or
    /// `[".safetensors"]`).
    public static func hasRequiredModelFiles(
        in snapshot: URL,
        requiredExtensions: [String] = ["safetensors"]
    ) -> Bool {
        guard FileManager.default.fileExists(
            atPath: snapshot.appendingPathComponent("config.json").path
        ) else {
            return false
        }
        let entries: [URL]
        do {
            entries = try FileManager.default.contentsOfDirectory(
                at: snapshot, includingPropertiesForKeys: nil
            )
        } catch {
            hubProbeLogger.warning(
                "Hub snapshot directory read failed at \(snapshot.path, privacy: .public): \(error.localizedDescription, privacy: .public)"
            )
            return false
        }
        for rawExt in requiredExtensions {
            let ext = rawExt.hasPrefix(".") ? String(rawExt.dropFirst()) : rawExt
            guard !ext.isEmpty else { continue }
            guard entries.contains(where: { $0.pathExtension == ext }) else {
                return false
            }
        }
        return true
    }
}
