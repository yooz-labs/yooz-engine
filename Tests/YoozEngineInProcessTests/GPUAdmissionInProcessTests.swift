// GPUAdmissionInProcessTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// In-process coverage for engine#228's GPU admission wiring:
//
// 1. Scoped interactive-marker lifecycle on `InProcessSTTStreamSession`:
//    - An open, idle prewarmed stream (including across `resetSession`) never
//      holds `interactiveActive >= 1`, so background TouchUp / prewarm
//      admission checkpoints pass immediately without hitting the 2,000 ms
//      aging stall.
//    - Active GPU-contending inference scoped via `withInteractiveAdmission`
//      acquires `interactiveActive >= baseline + 1` while running and always
//      releases back to `baseline` on normal completion, thrown errors, and
//      `Task` cancellation.
//
// 2. The wire contract of the optional `workloadClass` request field on the
//    in-process TouchUp path: omitted/known values pass, unknown values are
//    a hard 400 (parity with the loopback server's typed enum decode and
//    with this transport's own "unknown mode is a hard error" precedent).
//
// No model weights: the streaming session is constructed directly against
// the Apple backend (buffer-then-finalize; finalizing an empty buffer may
// error, which still must clear the marker), and the TouchUp requests use
// mode "off" (regex-only, no LLM load).

import EngineCore
import XCTest
import YoozEngineClient

@testable import AppleSTTModule
@testable import YoozEngineInProcess

final class GPUAdmissionInProcessTests: XCTestCase {

    /// Poll the shared gate until `interactiveActive` returns to `baseline`
    /// or the deadline passes. Bounded so a leak fails with a clear message
    /// instead of hanging the suite.
    private func waitForInteractiveActive(
        toReturnTo baseline: Int,
        within: Duration = .seconds(5)
    ) async throws -> Bool {
        let deadline = ContinuousClock.now.advanced(by: within)
        while ContinuousClock.now < deadline {
            let state = await MLXAdmissionGate.shared.queueState
            if state.interactiveActive == baseline { return true }
            try await Task.sleep(for: .milliseconds(10))
        }
        return false
    }

    // MARK: - Interactive-marker lifecycle

    func testStreamSessionCloseClearsInteractiveMarker() async throws {
        let baseline = await MLXAdmissionGate.shared.queueState.interactiveActive

        let session = InProcessSTTStreamSession(
            backend: .apple(AppleSTTEngine.shared)
        )
        session.close()

        let cleared = try await waitForInteractiveActive(toReturnTo: baseline)
        XCTAssertTrue(
            cleared,
            "interactiveActive did not return to \(baseline) after close(); the session leaked its marker"
        )
    }

    func testRapidCreateCloseLoopDoesNotLeakInteractiveMarker() async throws {
        // Statistical net for the begin/end ordering race: close()
        // immediately after init is the trigger window. 25 iterations keeps
        // the test fast while giving the scheduler plenty of chances to
        // reorder unordered tasks — under the pre-fix code this leaked
        // within a handful of iterations.
        let baseline = await MLXAdmissionGate.shared.queueState.interactiveActive

        for _ in 0..<25 {
            let session = InProcessSTTStreamSession(
                backend: .apple(AppleSTTEngine.shared)
            )
            session.close()
        }

        let cleared = try await waitForInteractiveActive(toReturnTo: baseline)
        XCTAssertTrue(
            cleared,
            "interactiveActive did not return to \(baseline) after 25 create-close cycles; the begin/end pairing is leaking"
        )
    }

    func testDroppedSessionWithoutCloseClearsMarkerViaDeinit() async throws {
        let baseline = await MLXAdmissionGate.shared.queueState.interactiveActive

        // Dropping a session without calling close() must leave interactiveActive
        // untouched at baseline (no leaked marker for the process lifetime).
        _ = InProcessSTTStreamSession(backend: .apple(AppleSTTEngine.shared))

        let cleared = try await waitForInteractiveActive(toReturnTo: baseline)
        XCTAssertTrue(
            cleared,
            "interactiveActive did not remain at \(baseline) after dropping a session without close()"
        )
    }

    func testWithInteractiveAdmissionAcquiresDuringActiveWorkAndReleasesOnSuccessErrorAndCancellation() async throws {
        struct SyntheticInferenceError: Error {}
        let baseline = await MLXAdmissionGate.shared.queueState.interactiveActive

        // 1. Normal completion: acquires while active, releases on return.
        let value = await InProcessSTTStreamSession.withInteractiveAdmission {
            let active = await MLXAdmissionGate.shared.queueState.interactiveActive
            XCTAssertGreaterThanOrEqual(
                active,
                baseline + 1,
                "Active inference must hold interactiveActive >= baseline + 1"
            )
            return 42
        }
        XCTAssertEqual(value, 42)
        let afterSuccess = await MLXAdmissionGate.shared.queueState.interactiveActive
        XCTAssertEqual(afterSuccess, baseline, "interactiveActive must return to baseline after normal return")

        // 2. Thrown error: acquires while active, releases on throw.
        do {
            _ = try await InProcessSTTStreamSession.withInteractiveAdmission {
                let active = await MLXAdmissionGate.shared.queueState.interactiveActive
                XCTAssertGreaterThanOrEqual(active, baseline + 1)
                throw SyntheticInferenceError()
            }
            XCTFail("Expected SyntheticInferenceError to propagate")
        } catch is SyntheticInferenceError {
            // expected
        }
        let afterError = await MLXAdmissionGate.shared.queueState.interactiveActive
        XCTAssertEqual(afterError, baseline, "interactiveActive must return to baseline when inference throws")

        // 3. Task cancellation: acquires while active, releases even when cancelled mid-await.
        let entered = AsyncStream<Void>.makeStream()
        let task = Task<Void, Error> {
            try await InProcessSTTStreamSession.withInteractiveAdmission {
                let active = await MLXAdmissionGate.shared.queueState.interactiveActive
                XCTAssertGreaterThanOrEqual(active, baseline + 1)
                entered.continuation.yield()
                entered.continuation.finish()
                try await Task.sleep(for: .seconds(10))
            }
        }
        for await _ in entered.stream { break }
        let activeWhileSuspended = await MLXAdmissionGate.shared.queueState.interactiveActive
        XCTAssertGreaterThanOrEqual(
            activeWhileSuspended,
            baseline + 1,
            "Suspended active inference must hold interactiveActive >= baseline + 1"
        )
        task.cancel()
        do {
            try await task.value
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            // expected
        }
        let afterCancel = await MLXAdmissionGate.shared.queueState.interactiveActive
        XCTAssertEqual(afterCancel, baseline, "interactiveActive must return to baseline after Task cancellation")
    }

    func testIdlePrewarmedStreamDoesNotStallBackgroundAdmissionCheckpoint() async throws {
        let before = await MLXAdmissionGate.shared.queueState

        // Open a prewarmed stream session and keep it open and idle across
        // recordings (mirroring Nava's StreamCoordinator lifecycle).
        let session = InProcessSTTStreamSession(backend: .apple(AppleSTTEngine.shared))
        defer { session.close() }

        let stateWhileOpen = await MLXAdmissionGate.shared.queueState
        XCTAssertEqual(
            stateWhileOpen.interactiveActive,
            before.interactiveActive,
            "An open idle stream session must not hold interactiveActive >= 1"
        )

        // Reset between recordings without closing the stream.
        try await session.resetSession(context: nil)

        let stateAfterReset = await MLXAdmissionGate.shared.queueState
        XCTAssertEqual(
            stateAfterReset.interactiveActive,
            before.interactiveActive,
            "resetSession on a prewarmed stream must not hold interactiveActive >= 1"
        )

        // A background admission checkpoint (TouchUp / prewarm) must pass
        // immediately (< 100 ms) without hitting the 2,000 ms aging stall.
        let start = ContinuousClock.now
        try await MLXAdmissionGate.shared.checkpoint()
        let elapsed = start.duration(to: .now)
        let after = await MLXAdmissionGate.shared.queueState

        XCTAssertLessThan(
            elapsed,
            .milliseconds(100),
            "Background admission checkpoint stalled for \(elapsed) while prewarmed stream was idle"
        )
        XCTAssertEqual(
            after.backgroundForcedByAging,
            before.backgroundForcedByAging,
            "Background checkpoint must not age out while prewarmed stream is idle"
        )
    }

    // MARK: - workloadClass wire contract (in-process TouchUp)

    private func touchUpBody(workloadClassJSON: String?) -> Data {
        var json = #"{"text":"hello world","mode":"off""#
        if let workloadClassJSON {
            json += #","workloadClass":\#(workloadClassJSON)"#
        }
        json += "}"
        return Data(json.utf8)
    }

    func testTouchUpOmittedWorkloadClassSucceeds() async throws {
        let transport = InProcessTransport()
        try await transport.connect()
        // mode "off" is regex-only — no LLM load, deterministic.
        let data = try await transport.post(
            "/v1/touchup", body: touchUpBody(workloadClassJSON: nil)
        )
        XCTAssertFalse(data.isEmpty)
    }

    func testTouchUpKnownWorkloadClassSucceeds() async throws {
        let transport = InProcessTransport()
        try await transport.connect()
        let data = try await transport.post(
            "/v1/touchup", body: touchUpBody(workloadClassJSON: "\"interactive\"")
        )
        XCTAssertFalse(data.isEmpty)
    }

    func testTouchUpUnknownWorkloadClassIsHard400() async throws {
        let transport = InProcessTransport()
        try await transport.connect()
        do {
            _ = try await transport.post(
                "/v1/touchup", body: touchUpBody(workloadClassJSON: "\"turbo\"")
            )
            XCTFail("expected a 400 for an unknown workloadClass")
        } catch let error as YoozEngineError {
            guard case let .serverError(statusCode, code, _) = error else {
                return XCTFail("expected serverError, got \(error)")
            }
            XCTAssertEqual(statusCode, 400)
            XCTAssertEqual(code, "invalid_request")
        }
    }
}
