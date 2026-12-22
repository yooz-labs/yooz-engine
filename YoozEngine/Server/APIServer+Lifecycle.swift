// APIServer+Lifecycle.swift
// YoozEngine
//
// Copyright 2026 Yooz Labs. All rights reserved.

#if canImport(AppleSTTModule)
import AppleSTTModule
#endif
import EngineCore
import Foundation
import Hummingbird
import HummingbirdWebSocket
#if canImport(LLMModule)
import LLMModule
#endif
import Logging
#if canImport(STTModule)
import STTModule
#endif
#if canImport(VADModule)
import VADModule
#endif

extension APIServer {
    // MARK: - Lifecycle

    func start() async throws {
        // Allow starting from `.stopped` OR `.crashed` (recovery path).
        guard state == .stopped || state == .crashed else { return }
        state = .starting
        lastError = nil

        let port = EngineConfig.port
        let host = EngineConfig.host

        // Pre-check the port. A `bind()` + catch-EADDRINUSE probe is
        // cheaper, has no race with a task-group (which previously
        // dead-locked on `task.value` since Hummingbird's `run()` never
        // returns on the happy path), and gives us a distinct error
        // before we spend the cost of spinning up the router.
        //
        // There's a TOCTOU window between this check and Hummingbird
        // binding the port — but the failure mode we care about (a
        // stale engine from a previous run still holding the port) is
        // persistent, not transient, so the race in practice is a
        // non-issue.
        if PortDiagnostics.isPortInUse(port) {
            let pid = PortDiagnostics.pidHoldingPort(port)
            state = .stopped
            let startError = ServerStartError.portInUse(port: port, pid: pid)
            lastError = startError.errorDescription
            logger.error("Cannot start: port \(port) already in use (pid=\(pid.map(String.init) ?? "unknown"))")
            throw startError
        }

        let httpRouter = buildRouter()
        let wsRouter = buildWebSocketRouter()

        let app = Application(
            router: httpRouter,
            server: .http1WebSocketUpgrade(webSocketRouter: wsRouter),
            configuration: .init(
                address: .hostname(host, port: port),
                serverName: "YoozEngine/\(EngineConfig.version)"
            ),
            logger: logger
        )

        self.app = app

        let task: Task<Void, any Error> = Task { [weak self] in
            do {
                try await app.run()
            } catch is CancellationError {
                // Expected during stop(). Swallow + return normally.
                return
            } catch {
                // Propagate everything else; the crash watcher reads
                // this via `await task.value`.
                throw error
            }
        }
        self.serverTask = task

        // Verify Hummingbird actually came up. A short probe loop of
        // `/v1/health`; per-attempt timeout of 0.5s, up to ~2s total.
        do {
            try await APIServer.waitForHealthy(host: host, port: port)
        } catch {
            // Health probe failed. Cancel the task (it'll exit on the
            // next NIO event) and surface the most informative error.
            task.cancel()
            serverTask = nil
            self.app = nil
            state = .stopped

            // If the task died with a bind-error during our wait we
            // can still surface EADDRINUSE here. `Task.result` is
            // awaited with a brief deadline to avoid hanging if the
            // server is still coming up — we've already cancelled it.
            let observedError = await Self.observeTaskExit(task, deadlineMs: 500)
            if let observed = observedError, PortDiagnostics.isAddressInUse(observed) {
                let pid = PortDiagnostics.pidHoldingPort(port)
                let startError = ServerStartError.portInUse(port: port, pid: pid)
                lastError = startError.errorDescription
                throw startError
            }

            if let startError = error as? ServerStartError {
                lastError = startError.errorDescription
                throw startError
            }
            let wrapped = ServerStartError.failedToBind(error.localizedDescription)
            lastError = wrapped.errorDescription
            throw wrapped
        }

        // Watch the running task for unexpected termination.
        installCrashWatcher(for: task)

        state = .running
        logger.info("Yooz Engine started on \(EngineConfig.host):\(EngineConfig.port)")

        // Always apply variant gating so the snapshot reflects the
        // active build variant (e.g. VAD `unavailable` on whisper)
        // even when eager-load is disabled in tests. This is cheap
        // (touches the readiness map only); no module loads run.
        await ModuleEagerLoader.shared.markVariantUnavailableModules(
            variant: EngineConfig.variant
        )

        // Kick off the variant-aware module eager-load so modules
        // are primed by the time thin clients hit them. The kickoff
        // itself is non-blocking — it spawns a background TaskGroup
        // and returns immediately, so the server is fully responsive
        // while loads run.
        //
        // Tying this to `start()` (rather than only to the app's
        // `applicationDidFinishLaunching` hook) makes the menu Stop
        // -> Start path symmetric: `stop()` resets the loader,
        // `start()` re-kicks. Without this, a second `start()`
        // would leave every module in the previous run's terminal
        // state while the underlying engines are unloaded.
        //
        // Disabled in test runs (`EngineConfig.eagerLoadOnLaunch`
        // checks for XCTest env vars) so route tests boot fast and
        // don't pay the model-fetch cost.
        if EngineConfig.eagerLoadOnLaunch {
            await ModuleEagerLoader.shared.kickoff(
                variant: EngineConfig.variant
            )
        }
    }

    func stop() async {
        guard state == .running || state == .crashed else { return }
        state = .stopping

        // Run module teardown as a detached task. Structured-concurrency
        // task groups don't help here because the module unloads
        // (`YoozSTTEngine.stop`, `TouchUpEngine.unload`, etc.) don't
        // check for Task cancellation — calling `group.cancelAll()`
        // would not unblock them, so `stop()` would still be pinned
        // waiting for the teardown child to return. Instead we signal
        // completion through an actor flag and poll with a bounded
        // deadline. If the deadline passes first we log and move on;
        // the detached task keeps running until it completes or the
        // process exits.
        let completionFlag = TeardownCompletionFlag()
        let logger = self.logger
        Task.detached {
            await Self.performTeardown(logger: logger)
            await completionFlag.markDone()
        }

        let deadlineNs = stopWatchdogSeconds * 1_000_000_000
        let pollNs: UInt64 = 100_000_000  // 100 ms
        var elapsedNs: UInt64 = 0
        while elapsedNs < deadlineNs {
            if await completionFlag.isDone { break }
            try? await Task.sleep(nanoseconds: pollNs)
            elapsedNs += pollNs
        }
        if await !completionFlag.isDone {
            logger.error(
                "Module teardown exceeded \(stopWatchdogSeconds)s watchdog; forcing server shutdown"
            )
        }

        // Reset the eager loader so a subsequent `start()` (e.g. the
        // user toggled Stop -> Start from the menu bar) re-runs the
        // load policy against the now-unloaded modules. Without this
        // reset, the second start would leave the loader thinking
        // every module is `ready` (its last terminal state) while
        // the underlying modules are actually unloaded — health
        // would lie until the user hit each route.
        await ModuleEagerLoader.shared.reset()

        serverTask?.cancel()
        _ = await serverTask?.result
        serverTask = nil
        app = nil

        state = .stopped
        logger.info("Yooz Engine stopped")
    }

    /// One-shot "done" flag consumed by the stop() watchdog. The
    /// detached teardown task sets it; `stop()` polls it.
    private actor TeardownCompletionFlag {
        private(set) var isDone: Bool = false
        func markDone() { isDone = true }
    }

    /// Tear down the engine and start it again. Used by the "Restart
    /// Engine" menu item after a crash, or by operators in response to
    /// a stuck server. Idempotent: if already running it stops first.
    func restart() async throws {
        if state == .running || state == .crashed {
            await stop()
        }
        try await start()
    }

    // MARK: - Lifecycle helpers

    /// Module teardown in a well-defined order: STT → AppleSTT → LLM → VAD.
    /// Each step is independently isolated so one module failing cannot
    /// starve the others. The `canImport` guards let slim variants (e.g.
    /// Lite, which drops MLX STT) compile without pulling the absent module.
    ///
    /// `static` + `nonisolated` so `Task.detached` in `stop()` can call
    /// it without capturing the MainActor-isolated instance. Logger is
    /// `Sendable` (swift-log) and is the only state required.
    nonisolated private static func performTeardown(logger: Logging.Logger) async {
        // Stop the MLX STT engine to free GPU memory
        #if canImport(STTModule)
        YoozSTTEngine.shared.stop()
        #endif

        // Release the Apple STT backend reference (no model weights to free)
        #if canImport(AppleSTTModule)
        await AppleSTTEngine.shared.stop()
        #endif

        // Unload LLM models to free GPU memory
        await TouchUpEngine.shared.unload()

        // Reset VAD hidden/cell state to free memory
        #if canImport(VADModule)
        do {
            try await VADEngine.shared.reset()
        } catch {
            logger.error("Failed to reset VAD state: \(error)")
        }
        #endif
    }

    /// Spawn a background watcher that waits for `task` to terminate.
    /// If termination is due to a non-cancellation error and the server
    /// was in `.running`, flip to `.crashed` and post the notification.
    private func installCrashWatcher(for task: Task<Void, any Error>) {
        Task { [weak self] in
            do {
                _ = try await task.value
                // Task returned cleanly (cancelled via stop() or similar).
                // No crash bookkeeping required.
                return
            } catch is CancellationError {
                return
            } catch {
                await MainActor.run {
                    guard let self = self else { return }
                    // Only escalate to .crashed if we were actually
                    // running. A start() failure path takes care of its
                    // own state transitions.
                    guard self.state == .running else { return }
                    self.logger.error("Server terminated unexpectedly: \(error)")
                    self.state = .crashed
                    self.lastError = error.localizedDescription
                    NotificationCenter.default.post(
                        name: APIServer.crashedNotification,
                        object: self,
                        userInfo: [APIServer.crashErrorKey: error.localizedDescription]
                    )
                }
            }
        }
    }

    /// Poll `/v1/health` until a 200 OK arrives, or ~2s has elapsed.
    /// Uses a short per-attempt timeout so a single failed probe cannot
    /// swallow the whole budget. Throws `ServerStartError.healthCheckFailed`
    /// when the budget is exhausted.
    nonisolated private static func waitForHealthy(host: String, port: Int) async throws {
        let url = URL(string: "http://\(host):\(port)/v1/health")!
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 0.5
        config.timeoutIntervalForResource = 2.0
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }

        // Up to 10 attempts × 200ms ≈ 2s budget. Larger than the old
        // 200ms sleep so a slow cold-start bind doesn't false-negative.
        for _ in 0..<10 {
            try Task.checkCancellation()
            do {
                let (_, response) = try await session.data(from: url)
                if let http = response as? HTTPURLResponse, http.statusCode == 200 {
                    return
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // Connection refused / timeout — loop and retry.
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        throw ServerStartError.healthCheckFailed
    }

    /// Briefly wait for the server task to surface its exit error (if
    /// any). Returns nil when the task has not finished within
    /// `deadlineMs` or exited cleanly. Used by `start()` to upgrade a
    /// generic health-check timeout into the more informative
    /// `portInUse` branch when Hummingbird already failed to bind.
    ///
    /// Callers must have `task.cancel()`ed before invoking this so
    /// Hummingbird is guaranteed to unwind within the deadline —
    /// without the cancel, the task's `app.run()` never returns and
    /// `task.value` would block indefinitely.
    ///
    /// Implementation uses an actor-backed one-shot slot polled from
    /// a single await loop. Avoids structured-concurrency group
    /// semantics that would otherwise wait for BOTH children before
    /// the group body returns.
    nonisolated private static func observeTaskExit(
        _ task: Task<Void, any Error>,
        deadlineMs: UInt64
    ) async -> Error? {
        let slot = ExitSlot()
        Task.detached {
            do {
                _ = try await task.value
                await slot.set(nil)
            } catch {
                await slot.set(error)
            }
        }

        let pollNs: UInt64 = 25_000_000  // 25 ms
        let deadlineNs = deadlineMs * 1_000_000
        var elapsed: UInt64 = 0
        while elapsed < deadlineNs {
            if await slot.isSet { return await slot.value }
            try? await Task.sleep(nanoseconds: pollNs)
            elapsed += pollNs
        }
        return nil
    }

    /// Single-assignment storage for `observeTaskExit`.
    private actor ExitSlot {
        private(set) var isSet: Bool = false
        private(set) var value: Error?
        func set(_ error: Error?) {
            guard !isSet else { return }
            value = error
            isSet = true
        }
    }
}
