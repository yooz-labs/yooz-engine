// InfiniteEngine+Checkpoints.swift
// InfiniteModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

extension InfiniteEngine {
    /// Checkpoints a session's live KV cache to disk (`InfiniteSessionStore`),
    /// pinned with the model identity, tokenizer hash, and token record a
    /// later `resume`/`fork` verifies against. `request.park == true` also
    /// releases the session's live state afterward (engine#266).
    public func checkpoint(
        sessionID: String,
        request: InfiniteCheckpointSessionRequest
    ) async throws -> InfiniteCheckpointSessionResponse {
        let (record0, wasParked) = try beginBusyOperation(sessionID: sessionID)
        var record = record0
        // See `append`'s identical `becameLive` doc comment.
        var becameLive = false
        do {
            let selection = record.selection
            guard isModelSelectable(selection) else {
                throw InfiniteError.modelUnavailable(selection.rawValue)
            }
            try requireSwiftRuntimeSupport(selection)

            let backend = try await loadBackend(for: selection)
            record = try await ensureLiveBackendState(record: record, wasParked: wasParked, backend: backend)
            becameLive = true

            let parentCheckpointId = record.lastCheckpointId
            let outcome = try await performCheckpoint(
                sessionID: sessionID,
                record: record,
                backend: backend,
                label: request.label,
                park: request.park ?? false
            )
            return InfiniteCheckpointSessionResponse(
                session: sessionInfo(outcome.record),
                checkpoint: outcome.checkpoint,
                sizeBytes: outcome.result.sizeBytes,
                tokenCount: outcome.result.tokenRecord.count,
                durationSeconds: outcome.result.durationSeconds,
                parentCheckpointId: parentCheckpointId
            )
        } catch {
            endBusyOperation(sessionID: sessionID, finalState: becameLive ? .open : (wasParked ? .parked : .open))
            throw error
        }
    }

    /// Resumes a session from a checkpoint (engine#266): integrity-verifies
    /// the checkpoint against the model actually loaded, loads its KV cache,
    /// and reinstalls it as the session's live state. A no-op success when
    /// the session is already `.open` and no explicit `checkpointId` was
    /// requested. Works even if `sessionID` was never touched by this
    /// process (rehydrates a minimal record from the checkpoint's own
    /// manifest) — a checkpoint is meant to survive process exit, not just
    /// RAM eviction, so a fresh engine process must still be able to resume it.
    public func resume(
        sessionID: String,
        request: InfiniteResumeSessionRequest
    ) async throws -> InfiniteSessionInfo {
        let alreadyTracked = sessions[sessionID] != nil
        guard let existing = try lookupOrRehydrate(sessionID: sessionID) else {
            throw InfiniteError.sessionNotFound(sessionID)
        }
        guard existing.state != .generating else {
            throw InfiniteError.sessionBusy(sessionID)
        }
        if !alreadyTracked {
            guard sessions.count < Self.maxActiveSessions else {
                throw InfiniteError.sessionLimitExceeded(Self.maxActiveSessions)
            }
        }
        sessions[sessionID] = existing

        if existing.state == .open, request.checkpointId == nil {
            return sessionInfo(existing)
        }

        var record = existing
        let priorState = record.state
        record.state = .generating
        sessions[sessionID] = record
        do {
            guard isModelSelectable(record.selection) else {
                throw InfiniteError.modelUnavailable(record.selection.rawValue)
            }
            try requireSwiftRuntimeSupport(record.selection)

            // Resolve + read the checkpoint before paying for a model load,
            // so an unknown checkpoint id 404s fast.
            let (checkpointId, manifest) = try resolveCheckpointForResume(
                sessionID: sessionID, requested: request.checkpointId
            )
            try await enforceHotBudget(admitting: sessionID)
            let backend = try await loadBackend(for: record.selection)
            record = try await installResumedCheckpoint(
                record: record, backend: backend, checkpointId: checkpointId, manifest: manifest
            )
            record.state = .open
            sessions[sessionID] = record
            return sessionInfo(record)
        } catch {
            record.state = priorState
            sessions[sessionID] = record
            throw error
        }
    }

    /// Forks a checkpoint into a brand-new, independent session
    /// (engine#266): clones the on-disk checkpoint (`InfiniteSessionStore.fork`)
    /// under a fresh session id and does NOT auto-resume it (the new
    /// session starts `.parked`). Respects the 16-session cap. A hot,
    /// never-checkpointed source session takes one implicit checkpoint first.
    public func fork(
        sessionID: String,
        request: InfiniteForkSessionRequest
    ) async throws -> InfiniteSessionInfo {
        let trackedSource = sessions[sessionID]
        if let trackedSource {
            guard trackedSource.state != .generating else {
                throw InfiniteError.sessionBusy(sessionID)
            }
        } else {
            guard try store.latestCheckpoint(session: sessionID) != nil else {
                throw InfiniteError.sessionNotFound(sessionID)
            }
        }
        guard sessions.count < Self.maxActiveSessions else {
            throw InfiniteError.sessionLimitExceeded(Self.maxActiveSessions)
        }

        let checkpointId = try await resolveForkCheckpointId(
            sessionID: sessionID, requested: request.checkpointId, trackedSource: trackedSource
        )

        let newSessionID = UUID().uuidString
        let newCheckpointID = UUID().uuidString
        do {
            try store.fork(
                session: sessionID,
                checkpoint: checkpointId,
                intoSession: newSessionID,
                newCheckpointId: newCheckpointID,
                label: request.label
            )
        } catch is InfiniteSessionStoreError {
            throw InfiniteError.checkpointNotFound(session: sessionID, checkpoint: checkpointId)
        }

        let forkedManifest = try store.readManifest(session: newSessionID, checkpoint: newCheckpointID)
        let sourceSelection: InfiniteModelSelection
        if let trackedSource {
            sourceSelection = trackedSource.selection
        } else if let selection = InfiniteModelSelection(rawValue: forkedManifest.model.selectionId) {
            sourceSelection = selection
        } else {
            throw InfiniteError.invalidModel(forkedManifest.model.selectionId)
        }

        let now = Self.timestamp()
        let checkpointInfo = InfiniteSessionCheckpoint(
            id: newCheckpointID,
            label: request.label,
            createdAt: now,
            // Character-count bookkeeping lives only on the in-memory
            // SessionRecord, not the manifest, so a forked (or rehydrated)
            // checkpoint's own char count is unknown; 0 is an honest gap,
            // not a wrong answer.
            inputCharacters: 0,
            estimatedInputTokens: forkedManifest.tokenCount,
            resources: resourceMetrics(for: sourceSelection)
        )
        let newRecord = SessionRecord(
            id: newSessionID,
            selection: sourceSelection,
            label: request.label,
            createdAt: now,
            updatedAt: now,
            tokenCount: forkedManifest.tokenCount,
            checkpoints: [checkpointInfo],
            state: .parked,
            lastCheckpointId: newCheckpointID,
            hasLiveBackendState: false,
            turnPolicy: forkedManifest.cacheConfig.turnPolicy,
            kvBits: forkedManifest.cacheConfig.kvBits,
            kvGroupSize: forkedManifest.cacheConfig.kvGroupSize,
            kvScheme: forkedManifest.cacheConfig.kvScheme
        )
        sessions[newSessionID] = newRecord
        return sessionInfo(newRecord)
    }

    // MARK: - Checkpoint disk I/O (engine#266)

    /// Result of `performCheckpoint`: the wire DTO, the raw disk-write
    /// facts (`CheckpointWriteResult`), and the session record updated to
    /// reflect the new checkpoint.
    struct CheckpointOutcome {
        let checkpoint: InfiniteSessionCheckpoint
        let result: CheckpointWriteResult
        let record: SessionRecord
    }

    /// Writes a checkpoint (`cache.safetensors` + `tokens.bin` +
    /// `manifest.json` via the MLX backend + `InfiniteSessionStore`) and
    /// applies the result to `record`'s bookkeeping, optionally parking it.
    /// Shared by the public `checkpoint` route, hot-budget eviction,
    /// backend-eviction parking, and fork's implicit pre-checkpoint.
    @discardableResult
    func performCheckpoint(
        sessionID: String,
        record: SessionRecord,
        backend: MLXInfiniteBackend,
        label: String?,
        park: Bool
    ) async throws -> CheckpointOutcome {
        let result = try await writeCheckpoint(sessionID: sessionID, record: record, backend: backend, label: label)
        let checkpointInfo = InfiniteSessionCheckpoint(
            id: result.checkpointId,
            label: label,
            createdAt: Self.timestamp(),
            inputCharacters: record.inputCharacters,
            estimatedInputTokens: result.tokenRecord.count,
            resources: resourceMetrics(for: record.selection)
        )
        var updated = record
        updated.checkpoints.append(checkpointInfo)
        updated.lastCheckpointId = result.checkpointId
        updated.tokenCount = result.tokenRecord.count
        updated.updatedAt = Self.timestamp()
        updated.state = park ? .parked : .open
        sessions[sessionID] = updated
        if park {
            await backend.releaseSession(id: sessionID)
        }
        return CheckpointOutcome(checkpoint: checkpointInfo, result: result, record: updated)
    }

    /// Branches + persists session `sessionID`'s live KV cache to a fresh
    /// checkpoint directory (`InfiniteSessionStore.checkpointDirectory`),
    /// pinning the model identity, tokenizer hash, and token record a later
    /// `resume`/`fork` verifies against. Pure disk + backend I/O — does not
    /// touch `sessions[sessionID]`; `performCheckpoint` owns that.
    private func writeCheckpoint(
        sessionID: String,
        record: SessionRecord,
        backend: MLXInfiniteBackend,
        label: String?
    ) async throws -> CheckpointWriteResult {
        let checkpointId = UUID().uuidString
        let checkpointDir = try store.checkpointDirectory(session: sessionID, checkpoint: checkpointId)
        let cacheURL = checkpointDir.appendingPathComponent("cache.safetensors", isDirectory: false)

        let start = Date.timeIntervalSinceReferenceDate
        let snapshot = try await backend.checkpointSession(id: sessionID, cacheURL: cacheURL)
        let durationSeconds = Date.timeIntervalSinceReferenceDate - start
        let tokenizerHash = try await backend.tokenizerHash()

        try store.writeTokens(snapshot.tokenRecord, session: sessionID, checkpoint: checkpointId)
        let tokensData = try InfiniteSessionStore.encodeTokens(snapshot.tokenRecord)
        let manifest = InfiniteSessionManifest(
            model: ModelIdentity(
                selectionId: record.selection.rawValue,
                repoId: record.selection.huggingFaceID ?? "",
                revision: record.selection.revision ?? ""
            ),
            tokenizerHash: tokenizerHash,
            tokenCount: snapshot.tokenRecord.count,
            pendingTokenId: snapshot.pendingToken,
            tokenIdsSHA256: InfiniteSessionStore.sha256Hex(tokensData),
            cacheConfig: SessionKnobs(
                kvBits: record.kvBits,
                kvGroupSize: record.kvGroupSize,
                kvScheme: record.kvScheme,
                turnPolicy: record.turnPolicy
            ),
            parentCheckpointId: record.lastCheckpointId,
            label: label
        )
        try store.writeManifest(manifest, session: sessionID, checkpoint: checkpointId)

        let attrs = try? FileManager.default.attributesOfItem(atPath: cacheURL.path)
        let sizeBytes = (attrs?[.size] as? NSNumber)?.int64Value ?? 0

        return CheckpointWriteResult(
            checkpointId: checkpointId,
            tokenRecord: snapshot.tokenRecord,
            pendingToken: snapshot.pendingToken,
            sizeBytes: sizeBytes,
            durationSeconds: durationSeconds
        )
    }

    // MARK: - Resume disk I/O (engine#266)

    /// Resolves which checkpoint a resume (explicit or auto-rehydrate)
    /// should use — an explicit id, or the session's latest — and reads its
    /// manifest. Pure disk I/O, no backend/MLX work, so an unknown
    /// checkpoint id 404s before paying for a model load.
    func resolveCheckpointForResume(
        sessionID: String,
        requested: String?
    ) throws -> (id: String, manifest: InfiniteSessionManifest) {
        let checkpointId: String
        if let requested {
            checkpointId = requested
        } else if let latest = try store.latestCheckpoint(session: sessionID)?.id {
            checkpointId = latest
        } else {
            throw InfiniteError.checkpointNotFound(session: sessionID, checkpoint: "<none>")
        }
        do {
            let manifest = try store.readManifest(session: sessionID, checkpoint: checkpointId)
            return (checkpointId, manifest)
        } catch {
            throw InfiniteError.checkpointNotFound(session: sessionID, checkpoint: checkpointId)
        }
    }

    /// Integrity-verifies (`InfiniteSessionStore.verify`) the resolved
    /// checkpoint against `backend`'s live facts, loads its KV cache, and
    /// installs it. Returns `record` updated to reflect the resumed state;
    /// does not touch `.state` — callers own that.
    func installResumedCheckpoint(
        record: SessionRecord,
        backend: MLXInfiniteBackend,
        checkpointId: String,
        manifest: InfiniteSessionManifest
    ) async throws -> SessionRecord {
        let liveFacts = LiveSessionFacts(
            schemaVersion: InfiniteSessionManifest.currentSchemaVersion,
            repoId: record.selection.huggingFaceID ?? "",
            revision: record.selection.revision ?? "",
            tokenizerHash: try await backend.tokenizerHash()
        )
        do {
            try store.verify(
                manifest: manifest, against: liveFacts, session: record.id, checkpoint: checkpointId
            )
        } catch let error as SessionIntegrityError {
            throw InfiniteError.checkpointIntegrity(error.description)
        } catch {
            // `verify` also re-reads tokens.bin from disk to recompute its
            // sha256 — a missing/unreadable file surfaces as a plain
            // CocoaError/POSIXError, not a `SessionIntegrityError`. Still an
            // integrity failure from the caller's point of view.
            throw InfiniteError.checkpointIntegrity(
                "failed to verify checkpoint \(checkpointId): \(error.localizedDescription)"
            )
        }

        let tokenRecord = try store.readTokens(session: record.id, checkpoint: checkpointId)
        let cacheURL = try store.checkpointDirectory(session: record.id, checkpoint: checkpointId)
            .appendingPathComponent("cache.safetensors", isDirectory: false)
        try await backend.resumeSession(
            id: record.id,
            cacheURL: cacheURL,
            tokenRecord: tokenRecord,
            pendingToken: manifest.pendingTokenId
        )

        var updated = record
        updated.tokenCount = tokenRecord.count
        updated.lastCheckpointId = checkpointId
        updated.hasLiveBackendState = true
        updated.updatedAt = Self.timestamp()
        return updated
    }

    /// Looks up `sessionID` in the in-memory `sessions` dict; if absent (the
    /// engine process restarted since this session was last active — the
    /// `SessionRecord` bookkeeping row is in-memory only, but a checkpoint
    /// durably survives on disk, per engine#266's core promise that a
    /// session survives process exit, not just RAM eviction), reconstructs a
    /// minimal `.parked` record from its most recent on-disk checkpoint.
    /// Returns `nil` only when there is truly no record and no checkpoint at
    /// all for `sessionID`.
    private func lookupOrRehydrate(sessionID: String) throws -> SessionRecord? {
        if let record = sessions[sessionID] { return record }
        guard let (checkpointId, manifest) = try store.latestCheckpoint(session: sessionID) else {
            return nil
        }
        guard let selection = InfiniteModelSelection(rawValue: manifest.model.selectionId) else {
            return nil
        }
        let diskCheckpoints = try store.listCheckpoints(session: sessionID)
        let now = Self.timestamp()
        return SessionRecord(
            id: sessionID,
            selection: selection,
            label: manifest.label,
            createdAt: Self.isoTimestampFormatter.string(from: diskCheckpoints.first?.manifest.createdAt ?? manifest.createdAt),
            updatedAt: now,
            tokenCount: manifest.tokenCount,
            checkpoints: diskCheckpoints.map { entry in
                InfiniteSessionCheckpoint(
                    id: entry.id,
                    label: entry.manifest.label,
                    createdAt: Self.isoTimestampFormatter.string(from: entry.manifest.createdAt),
                    // Character-count bookkeeping is in-memory only (see
                    // `fork`'s identical caveat) — unknown after rehydration.
                    inputCharacters: 0,
                    estimatedInputTokens: entry.manifest.tokenCount,
                    resources: resourceMetrics(for: selection)
                )
            },
            state: .parked,
            lastCheckpointId: checkpointId,
            hasLiveBackendState: false,
            turnPolicy: manifest.cacheConfig.turnPolicy,
            kvBits: manifest.cacheConfig.kvBits,
            kvGroupSize: manifest.cacheConfig.kvGroupSize,
            kvScheme: manifest.cacheConfig.kvScheme
        )
    }

    /// Resolves which checkpoint `fork` should clone: an explicit id, the
    /// source's latest on disk, or — when neither exists and the source is
    /// hot (`.open`) — an implicit checkpoint taken on the spot (a
    /// never-checkpointed but live session should still be forkable).
    private func resolveForkCheckpointId(
        sessionID: String,
        requested: String?,
        trackedSource: SessionRecord?
    ) async throws -> String {
        if let requested {
            return requested
        }
        if let latest = try store.latestCheckpoint(session: sessionID)?.id {
            return latest
        }
        guard let trackedSource, trackedSource.state == .open else {
            throw InfiniteError.checkpointNotFound(session: sessionID, checkpoint: "<none>")
        }

        let (record0, wasParked) = try beginBusyOperation(sessionID: sessionID)
        var record = record0
        // See `append`'s identical `becameLive` doc comment.
        var becameLive = false
        do {
            let selection = record.selection
            guard isModelSelectable(selection) else {
                throw InfiniteError.modelUnavailable(selection.rawValue)
            }
            try requireSwiftRuntimeSupport(selection)
            let backend = try await loadBackend(for: selection)
            record = try await ensureLiveBackendState(record: record, wasParked: wasParked, backend: backend)
            becameLive = true
            let outcome = try await performCheckpoint(
                sessionID: sessionID, record: record, backend: backend, label: nil, park: false
            )
            return outcome.result.checkpointId
        } catch {
            endBusyOperation(sessionID: sessionID, finalState: becameLive ? .open : (wasParked ? .parked : .open))
            throw error
        }
    }
}

/// Sendable facts a checkpoint write hands back to `InfiniteEngine` so it
/// can update `SessionRecord` bookkeeping and build the wire response
/// without re-deriving them.
struct CheckpointWriteResult {
    let checkpointId: String
    let tokenRecord: [Int]
    let pendingToken: Int?
    let sizeBytes: Int64
    let durationSeconds: Double
}
