// InfiniteEngine+HotSessionBudget.swift
// InfiniteModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

extension InfiniteEngine {
    // MARK: - Busy guard (engine#266)

    /// Existence + busy-guard + "claim exclusive access for the duration of
    /// this call" — shared by `append`/`generate`/`checkpoint`. Marks the
    /// session `.generating` immediately (before any `await`) so a second
    /// concurrent call for the same session — actor reentrancy during this
    /// call's own awaits, e.g. a client racing two requests — observes
    /// `sessionBusy` instead of interleaving with the backend actor's own
    /// in-flight work. Callers MUST call `endBusyOperation` on every exit path.
    /// Refuses a model switch that would orphan a backend while one of its
    /// sessions is mid-generate (engine#266 review): the orphaned instance
    /// deallocates after the in-flight call and takes the session's live
    /// KV state with it, the exact silent-loss class this epic removes.
    /// The caller retries once generation completes.
    func requireNoGeneratingSessions(under selection: InfiniteModelSelection) throws {
        if let busy = sessions.values.first(
            where: { $0.selection == selection && $0.state == .generating }
        ) {
            throw InfiniteError.sessionBusy(busy.id)
        }
    }

    func beginBusyOperation(sessionID: String) throws -> (record: SessionRecord, wasParked: Bool) {
        guard var record = sessions[sessionID] else {
            throw InfiniteError.sessionNotFound(sessionID)
        }
        guard record.state != .generating else {
            throw InfiniteError.sessionBusy(sessionID)
        }
        let wasParked = record.state == .parked
        record.state = .generating
        sessions[sessionID] = record
        return (record, wasParked)
    }

    /// Restores `sessionID`'s state after `beginBusyOperation`, on both the
    /// success and failure paths (`finalState` is the caller's choice either
    /// way — success sets `.open`/`.parked` deliberately; failure passes
    /// whatever the pre-operation state effectively was, so a failed call
    /// never leaves a session stuck `.generating`). A no-op if the session
    /// was deleted mid-operation.
    func endBusyOperation(sessionID: String, finalState: SessionState) {
        guard var record = sessions[sessionID] else { return }
        record.state = finalState
        sessions[sessionID] = record
    }

    // MARK: - Hot-session lifecycle (engine#266)

    /// Ensures `record`'s session has real backend-resident state before the
    /// caller does its own work: resumes from the latest checkpoint if it
    /// was parked (enforcing the hot-session budget first), or opens a
    /// fresh — possibly empty — backend session the first time it is ever
    /// touched (a session checkpointed before its first append/generate is
    /// trivial but must still produce a loadable `cache.safetensors`).
    /// Returns `record` unchanged if it already has live backend state.
    func ensureLiveBackendState(
        record: SessionRecord,
        wasParked: Bool,
        backend: MLXInfiniteBackend
    ) async throws -> SessionRecord {
        if wasParked {
            let (checkpointId, manifest) = try resolveCheckpointForResume(
                sessionID: record.id, requested: nil
            )
            try await enforceHotBudget(admitting: record.id)
            return try await installResumedCheckpoint(
                record: record, backend: backend, checkpointId: checkpointId, manifest: manifest
            )
        }
        guard !record.hasLiveBackendState else { return record }
        try await enforceHotBudget(admitting: record.id)
        await backend.openSession(id: record.id, kvBits: record.kvBits, kvGroupSize: record.kvGroupSize)
        var updated = record
        updated.hasLiveBackendState = true
        return updated
    }

    /// Enforces `maxHotSessions` (engine#266): if `id` is about to become
    /// (or remain) hot alongside `maxHotSessions` other non-parked sessions,
    /// checkpoints + releases the least-recently-touched OTHER `.open`
    /// session first (by `updatedAt`). Never picks a `.generating` session —
    /// evicting mid-flight would race the backend actor's own in-flight
    /// call for it. Throws `sessionBusy` if every other hot session is
    /// currently generating (nothing safe to evict right now).
    func enforceHotBudget(admitting id: String) async throws {
        let hotOthers = sessions.values.filter { $0.id != id && $0.state != .parked }
        guard hotOthers.count >= Self.maxHotSessions else { return }
        let evictable = hotOthers
            .filter { $0.state == .open }
            .sorted { $0.updatedAt < $1.updatedAt }
        guard let victim = evictable.first else {
            throw InfiniteError.sessionBusy(id)
        }
        let backend = try await loadBackend(for: victim.selection)
        _ = try await performCheckpoint(
            sessionID: victim.id, record: victim, backend: backend, label: nil, park: true
        )
    }

    /// Backend eviction parking (engine#266): checkpoints + releases every
    /// session still `.open` under `selection` before its backend instance
    /// (`backend`) is orphaned by `loadBackend` switching to a different
    /// model. `.generating` sessions cannot occur here: `loadBackend`
    /// refuses the switch outright (`sessionBusy`, re-checked immediately
    /// before the swap) while any session under the outgoing selection is
    /// mid-generate, so by the time this runs every hot session is safely
    /// parkable. Best-effort: a single session's checkpoint failure is
    /// logged and does not block parking the rest or throw into the
    /// caller's own unrelated model load.
    func parkHotSessions(usingSelection selection: InfiniteModelSelection, backend: MLXInfiniteBackend) async {
        let victims = sessions.values.filter { $0.selection == selection && $0.state == .open }
        for victim in victims {
            do {
                _ = try await performCheckpoint(
                    sessionID: victim.id, record: victim, backend: backend, label: nil, park: true
                )
            } catch {
                let detail = "session \(victim.id): \(error.localizedDescription)"
                infiniteEngineLogger.error(
                    "Infinite backend-eviction checkpoint failed for \(detail, privacy: .public)"
                )
            }
        }
    }
}
