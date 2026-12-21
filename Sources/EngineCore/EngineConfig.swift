// EngineConfig.swift
// EngineCore
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CryptoKit
import Foundation

/// Execution backend policy for the Parakeet FastConformer encoder (ENG-601b).
///
/// - `auto`: Probe `YOOZ_PARAKEET_COREML_PATH` and `<parakeetModelDir>/ParakeetEncoder.mlmodelc`
///   (compiling `ParakeetEncoder.mlpackage` once if present). Use Core ML on CPU + ANE
///   (`"coreml_ane"`) for `<= 1512`-frame (`<= ~15s`) batch utterances when available,
///   and fall back cleanly (info log, zero error) to MLX `Conformer` (`"mlx_gpu"`) when
///   absent, still warming up, streaming, or exceeding `1512` mel frames.
/// - `coreml`: Require `CoreMLParakeetEncoder` for `.parakeet`; loads and warms up
///   synchronously inside `start()` (cold `.mlmodelc` load + ANE specialization can
///   take ~35s on first launch, within `EngineConfig.modelLoadDeadlineSeconds`) and
///   fails model load if absent or incompatible.
/// - `mlx`: Always use the MLX `Conformer` encoder (`"mlx_gpu"`), never probing Core ML.
public enum ParakeetEncoderBackend: String, Codable, Sendable, CaseIterable {
    case auto
    case coreml
    case mlx
}

/// Process-wide engine configuration.
///
/// Lives in `EngineCore` so every module target (STT, LLM, VAD, Grammar)
/// can read ports, version, and on-disk locations without pulling in the
/// `YoozEngine` app target.
public enum EngineConfig {
    public static let defaultPort: Int = 19920
    public static let portEnvVar = "YOOZ_ENGINE_PORT"

    public static var port: Int {
        // Use `getenv()` rather than `ProcessInfo.processInfo.environment`
        // so this accessor reads the libc env table directly. The
        // YoozEngineTests suite mutates `YOOZ_ENGINE_PORT` via `setenv()`
        // between cases (see `UniqueEnginePort`, yooz-engine#122) so each
        // `APIServer` boot binds its own loopback port. `getenv()` is the
        // matching read primitive for `setenv()` — same libc table, no
        // intermediate `[String: String]` rebuild, no risk that a future
        // Foundation cache layer (Darwin's `ProcessInfo.environment` has
        // historically been live, but swift-corelibs-foundation snapshots)
        // would silently freeze the value. Production callers see no
        // behavior change: `YOOZ_ENGINE_PORT` is set once before launch
        // via `NSWorkspace.OpenConfiguration.environment` and never
        // mutated thereafter.
        guard let rawPointer = getenv(portEnvVar) else {
            return defaultPort
        }
        let raw = String(cString: rawPointer)
        guard let parsed = Int(raw), (1...65535).contains(parsed) else {
            return defaultPort
        }
        return parsed
    }

    public static let host: String = "127.0.0.1"
    public static let version: String = "0.7.8"

    /// Budget for MLX's Metal buffer cache **per resident model category**. The
    /// process-global `MLX.Memory.cacheLimit` is set to this value times the
    /// number of resident categories, by `MLXResidency` at the MLX model-load /
    /// teardown paths (`MLXLLMBackend`, `YoozSTTEngine`, the Qwen3 backend).
    ///
    /// mlx-swift's default `cacheLimit` equals its memory limit (~1.5x the
    /// device's recommended working set), which scales with installed RAM and
    /// lets the cache of freed-but-retained buffers grow into the tens of GB.
    /// The loopback packaging hid this by running the engine in a separate,
    /// kill-able helper process; in-process that growth is charged to the
    /// consumer app's own RSS for the app's lifetime (the observed multi-tens-
    /// of-GB runaway). Capping the cache keeps steady-state RAM at roughly
    /// (resident model weights + this cache).
    ///
    /// 512 MB is ample scratch for **one** model category (the STT encoder, or
    /// the LLM KV). It was the original whole-process cap, which starved a
    /// coexisting second MLX model — Parakeet STT + the Quality LLM share one
    /// process, and a single 512 MB pool made them evict each other's buffers
    /// every cycle. Treating it as a *per-category* budget that `MLXResidency`
    /// sums across resident categories (e.g. STT + LLM -> 1 GB) keeps each
    /// category's scratch warm while RAM stays bounded and scales with how many
    /// models actually coexist. See `MLXResidency`.
    ///
    /// Applied at the load paths (not at process start) on purpose: setting it
    /// touches the Metal allocator, which needs `default.metallib` — present in
    /// the real app and under xcodebuild, absent under a plain `swift test`
    /// run. The load paths only execute when a model is actually being loaded,
    /// so the cap lands before the cache-growing inference begins and never
    /// fires in the non-GPU structural tests.
    public static let mlxCacheBudgetPerCategoryBytes: Int = 512 * 1024 * 1024

    /// Upper bound, in seconds, for a single blocking model-load await on the
    /// in-process transport. The in-process path has no HTTP-client timeout to
    /// fall back on, so a blocking caller (`loadModel(wait:true)`, the TouchUp
    /// model switch, a stream open) wraps its load `Task` in this deadline via
    /// `awaitLoadTask(_:deadlineSeconds:)`. Generous on purpose — a legitimate
    /// first-run multi-GB Hugging Face pull on a slow link can run many minutes;
    /// the deadline only exists so a genuinely wedged load surfaces an error
    /// instead of blocking the caller forever. Matches the consumer-side
    /// `awaitModelReady` poll ceiling in yooz-whisper.
    public static let modelLoadDeadlineSeconds: Double = 600

    /// Convenience accessor for the active build variant. Mirrors
    /// `BuildVariant.current` so callers reading other engine config
    /// values can stay on the `EngineConfig` namespace.
    public static var variant: BuildVariant { BuildVariant.current }

    /// Environment variable host apps set when launching the engine as an
    /// embedded helper. When `YOOZ_ENGINE_HEADLESS=1` the app suppresses its
    /// menu-bar UI and Settings scene, but still starts the API server and
    /// writes to the same OSLog subsystem. This contract is consumed by
    /// `YoozEngineApp` and `EngineAppDelegate`; host apps (e.g. yooz-whisper's
    /// `EngineHelperController`) pass the variable through
    /// `NSWorkspace.OpenConfiguration.environment` when spawning the helper.
    ///
    /// Note: `NSWorkspace.OpenConfiguration.environment` is NOT reliably
    /// propagated to nested helper bundles on macOS 26 (LaunchServices
    /// quirk verified in yooz-whisper#179, this repo #117). The env-var
    /// channel is kept for backward compat with direct shell exec, scripts,
    /// and test harnesses that set the environment. Host apps launching
    /// the helper via `NSWorkspace.openApplication` must additionally pass
    /// `--headless` through `OpenConfiguration.arguments`, which
    /// LaunchServices DOES preserve. See `helperModeArg`.
    public static let headlessEnvVar = "YOOZ_ENGINE_HEADLESS"

    /// Command-line argument that flips the engine into helper mode. This
    /// is the reliable channel for `NSWorkspace.openApplication` launches:
    /// `OpenConfiguration.arguments` IS propagated by LaunchServices, while
    /// `OpenConfiguration.environment` is not (#117). Host apps should pass
    /// both `--headless` (argv) and `YOOZ_ENGINE_HEADLESS=1` (env) so the
    /// helper enters headless mode regardless of which channel survives.
    public static let helperModeArg = "--headless"

    /// `true` when the engine process should run as a background helper
    /// (no menu-bar icon, no Settings scene). Helper mode is signaled
    /// from two channels:
    ///
    /// 1. Env var `YOOZ_ENGINE_HEADLESS=1` (preserved for direct shell
    ///    exec / scripts / test harnesses that set the environment).
    /// 2. Command-line argument `--headless` (the reliable channel when
    ///    the process is spawned via `NSWorkspace.openApplication`).
    ///
    /// Either source alone is sufficient. Used to gate menu-bar/Settings
    /// UI, modal alerts, and any other host-app-inappropriate behaviour.
    public static var isHelper: Bool {
        isHelperMode(
            environment: ProcessInfo.processInfo.environment,
            arguments: CommandLine.arguments
        )
    }

    /// Pure predicate that decides helper mode from a given environment
    /// and argument vector. Extracted so unit tests can drive both
    /// channels without mutating process-global state (`CommandLine.arguments`
    /// is read-only at the language level). The runtime accessor
    /// `isHelper` simply binds this to the live process. Public so
    /// callers that already have an environment dictionary in hand (e.g.
    /// future spawn helpers, integration tests) can reuse the contract.
    public static func isHelperMode(
        environment: [String: String],
        arguments: [String]
    ) -> Bool {
        if environment[headlessEnvVar] == "1" {
            return true
        }
        if arguments.contains(helperModeArg) {
            return true
        }
        return false
    }

    /// `~/Library/Application Support/YoozEngine/Models` — long-lived model
    /// artifacts keyed by `LLMModelType.rawValue` or STT model identifier.
    public static let modelsDirectory: URL = {
        guard let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first else {
            fatalError("EngineConfig: Application Support directory not found")
        }
        return appSupport.appendingPathComponent("YoozEngine/Models")
    }()

    /// `~/Library/Caches/live.yooz.engine` — ephemeral downloads, tarballs,
    /// partial models. Safe for the OS to evict.
    public static let cacheDirectory: URL = {
        guard let caches = FileManager.default.urls(
            for: .cachesDirectory,
            in: .userDomainMask
        ).first else {
            fatalError("EngineConfig: Caches directory not found")
        }
        return caches.appendingPathComponent("live.yooz.engine")
    }()

    /// Root of the HuggingFace hub cache that the engine's downloaders write
    /// into — `<root>/models--<namespace>--<repo>/{blobs,refs,snapshots}`.
    ///
    /// This duplicates swift-huggingface's `CacheLocationProvider.environment`
    /// resolution **in pure Foundation** so `ModelStore` (disk hygiene) stays
    /// independent of `HubCache` internals and tests can resolve environment
    /// overrides deterministically. The two resolvers must agree byte-for-byte
    /// or cleanup would scan the wrong directory; the order below mirrors
    /// `CacheLocationProvider.resolveFromEnvironment` / `defaultCacheDirectory`
    /// exactly and is pinned by `ModelStoreTests`.
    ///
    /// Resolution order:
    /// 1. `HF_HUB_CACHE` (tilde-expanded).
    /// 2. `HF_HOME` + `/hub` (tilde-expanded).
    /// 3. Default — sandboxed (`APP_SANDBOX_CONTAINER_ID` set, the in-process
    ///    case inside a host app's container): `<container>/Library/Caches/
    ///    huggingface/hub`; otherwise `~/.cache/huggingface/hub`.
    ///
    /// Computed (not cached) because tests redirect it via `HF_HOME`.
    public static var huggingFaceCacheDirectory: URL {
        let env = ProcessInfo.processInfo.environment
        if let hubCache = env["HF_HUB_CACHE"], !hubCache.isEmpty {
            return URL(fileURLWithPath: (hubCache as NSString).expandingTildeInPath)
        }
        if let hfHome = env["HF_HOME"], !hfHome.isEmpty {
            return URL(fileURLWithPath: (hfHome as NSString).expandingTildeInPath)
                .appendingPathComponent("hub")
        }
        if env["APP_SANDBOX_CONTAINER_ID"] != nil {
            guard let caches = FileManager.default.urls(
                for: .cachesDirectory,
                in: .userDomainMask
            ).first else {
                fatalError("EngineConfig: Caches directory not found")
            }
            return caches
                .appendingPathComponent("huggingface")
                .appendingPathComponent("hub")
        }
        return URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
            .appendingPathComponent(".cache")
            .appendingPathComponent("huggingface")
            .appendingPathComponent("hub")
    }

    /// Whether the eager-load loop runs when `APIServer.start()`
    /// completes. Production keeps this on; tests turn it off because
    /// the route tests boot a real `APIServer` and a kickoff would
    /// drag in MLX weight loads on every test invocation (the eager
    /// loader would still finish quickly for VAD / Grammar but the
    /// MLX STT + LLM paths take seconds and run network fetches).
    ///
    /// Resolution order:
    /// 1. `YOOZ_DISABLE_EAGER_LOAD=1` env var → off (explicit
    ///    override; useful when running the engine binary against
    ///    a remote model store you don't want pre-warmed).
    /// 2. Detected XCTest invocation → off (`XCInjectBundleInto` is
    ///    set by xctest; the inject env keys are documented stable).
    /// 3. Otherwise → on.
    public static var eagerLoadOnLaunch: Bool {
        let env = ProcessInfo.processInfo.environment
        if let raw = env["YOOZ_DISABLE_EAGER_LOAD"], raw != "0" {
            return false
        }
        // XCTest injects these env vars when running tests via
        // `xcodebuild test`. Either is sufficient to identify a
        // test process; the loader stays off so route tests boot
        // fast and don't pay the model-fetch cost.
        if env["XCTestConfigurationFilePath"] != nil ||
            env["XCInjectBundleInto"] != nil {
            return false
        }
        return true
    }

    // MARK: - STT streaming cadence

    /// Default minimum interval (seconds) between successive streaming
    /// partial emissions from `StreamingTranscriber`. Host apps that
    /// don't override the value in `StreamingTranscriber.init(...)`
    /// inherit this. `2.0` gives users a partial roughly every two
    /// seconds during continuous speech — substantially more
    /// responsive than the prior "process every WS frame" behaviour
    /// (effective ~5 s when the upstream chunks are large) without
    /// burning encode cycles on every 64 ms audio buffer.
    ///
    /// Override at runtime via `YOOZ_STT_PARTIAL_INTERVAL_SEC`. Values
    /// below `0.1` are clamped up (preventing accidental no-throttle
    /// configs that would re-encode on every frame); `0` is honored
    /// as an explicit "disable throttle" opt-out. Non-numeric values
    /// fall back to the compiled default.
    public static let defaultStreamingPartialIntervalSec: Float = 2.0

    /// Resolved STT partial-emission cadence in seconds. Reads
    /// `YOOZ_STT_PARTIAL_INTERVAL_SEC` via `getenv` (matching the rest
    /// of this enum's env-var pattern). Returns
    /// `defaultStreamingPartialIntervalSec` on unset, empty, or
    /// non-numeric values. `0` is honored as a literal "disable" opt-out;
    /// positive values below `0.1` are clamped to `0.1` so a typo can't
    /// accidentally turn the throttle off.
    public static var streamingPartialIntervalSec: Float {
        guard let rawPointer = getenv("YOOZ_STT_PARTIAL_INTERVAL_SEC") else {
            return defaultStreamingPartialIntervalSec
        }
        let raw = String(cString: rawPointer)
        guard let parsed = Float(raw), parsed >= 0 else {
            return defaultStreamingPartialIntervalSec
        }
        if parsed == 0 {
            return 0
        }
        return max(0.1, parsed)
    }

    // MARK: - GPU admission control (engine#228)

    /// Wall-clock ceiling (seconds) a queued background MLX submission waits
    /// for an active interactive workload to clear before `MLXAdmissionGate`
    /// force-admits it regardless of interactive load — the starvation
    /// guard backing the "no deadlock" acceptance criterion on engine#228.
    /// 2s matches the #263 bench target ("touch-up latency under an active
    /// streaming session bounded... within 2x of idle latency"): a
    /// background submission never queues longer than this for the GPU,
    /// even under sustained interactive load.
    ///
    /// Override via `YOOZ_GPU_ADMISSION_AGING_SEC` for load-testing / bench
    /// harnesses that want to exercise the aging path faster than a real
    /// multi-second wait. Set it *before* anything touches
    /// `MLXAdmissionGate.shared` — the shared gate reads this once at its
    /// lazy first access and later mutations are ignored.
    ///
    /// Values above `gpuAdmissionAgingCeilingSeconds` are clamped down: this
    /// knob is the starvation guard, and an absurdly large value (a typo, a
    /// load-test env leaking into a real launch) would silently defeat the
    /// "no deadlock" guarantee. Non-numeric / non-positive values fall back
    /// to the 2.0 default (mirrors `streamingPartialIntervalSec`).
    public static var gpuAdmissionAgingSeconds: Double {
        guard let rawPointer = getenv("YOOZ_GPU_ADMISSION_AGING_SEC") else {
            return 2.0
        }
        let raw = String(cString: rawPointer)
        guard let parsed = Double(raw), parsed > 0 else {
            return 2.0
        }
        return min(parsed, gpuAdmissionAgingCeilingSeconds)
    }

    /// Hard upper bound on `gpuAdmissionAgingSeconds`. 30s is far beyond any
    /// sensible production value (default 2s) while still short enough that
    /// a misconfigured override cannot turn the starvation guard into an
    /// effective deadlock.
    public static let gpuAdmissionAgingCeilingSeconds: Double = 30

    // MARK: - Telemetry

    /// Whether the user has opted into local STT telemetry. Default
    /// `false`. Driven by the `YOOZ_TELEMETRY_STT` env var:
    /// `"local"` opts in to the on-disk JSONL sink; any other value
    /// (including unset) opts out.
    ///
    /// No HTTP route surfaces this flag or the recorded metrics —
    /// telemetry consumption is local-file-only.
    public static var telemetryOptedIn: Bool {
        let raw = ProcessInfo.processInfo.environment["YOOZ_TELEMETRY_STT"]
        return raw == "local"
    }

    /// Directory the on-disk JSONL metrics file lives in. Defaults
    /// to `~/Library/Application Support/YoozEngine/telemetry/`.
    /// Tests redirect via `YOOZ_TELEMETRY_DIR`.
    public static var telemetryDirectory: URL {
        if let override = ProcessInfo.processInfo.environment[
            "YOOZ_TELEMETRY_DIR"
        ] {
            return URL(fileURLWithPath: override)
        }
        guard let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first else {
            // Fall back to a temp location rather than crashing — a
            // sink failure must never take down the engine.
            return URL(fileURLWithPath: NSTemporaryDirectory())
                .appendingPathComponent("YoozEngine/telemetry")
        }
        return appSupport
            .appendingPathComponent("YoozEngine/telemetry")
    }

    // MARK: - TouchUp context injection (engine#280 Phase 4, ENG-401 per-cell matrix)

    /// TouchUp LLM backend axis for the per-`(backend, mode)` context
    /// injection matrix (ENG-401).
    public enum TouchUpContextBackend: String, CaseIterable, Codable, Sendable, Hashable {
        case light
        case quality
        case apple
    }

    /// TouchUp processing mode axis for the per-`(backend, mode)` context
    /// injection matrix (ENG-401). `.light` and `.standard` share `.standard`;
    /// `.full` maps to `.full`; `.off` skips LLM entirely.
    public enum TouchUpContextMode: String, CaseIterable, Codable, Sendable, Hashable {
        case standard
        case full

        public init?(touchUpMode: TouchUpMode) {
            switch touchUpMode {
            case .off: return nil
            case .light, .standard: self = .standard
            case .full: self = .full
            }
        }
    }

    /// Compiled default per-`(backend, mode)` matrix for TouchUp context
    /// injection (ENG-401). Populated strictly from the 500-sample 6-cell
    /// ablation (`ENG-401` `touchup-ablation.json`); ONLY cells passing BOTH
    /// fidelity (no regression, no extra literal-span drops) AND `<= 0.3%`
    /// distractor insertion are enabled:
    /// - `light/standard`: PASS (fidelity 95.80% -> 95.80%, 0.000% distractors;
    ///   marginal gold sim -0.0028 vs -0.003 floor, P95 +285 ms / +16%) -> `true`
    /// - `light/full`: FAIL (literal-span drops +1, 9 -> 10) -> `false`
    /// - `quality/standard`: PASS (fidelity 96.80% -> 97.20%, 0.000% distractors) -> `true`
    /// - `quality/full`: FAIL (fidelity -0.80 pp, 93.20% -> 92.40%) -> `false`
    /// - `apple/standard`: FAIL (distractors 0.800% > 0.3%, fidelity -0.20 pp) -> `false`
    /// - `apple/full`: FAIL (fidelity -0.40 pp, literal-span drops +1) -> `false`
    ///
    /// Note (`yooz-engine#335`): `.apple` remains `[.standard: false, .full: false]`
    /// until `FoundationModelsBackend.extractRules` rule retention (keeping `Convert ...`
    /// rules alongside `preserveFinalizedNumbersRule`, matching MLX) is re-evaluated
    /// and the Apple cells in `touchup-ablation.json` are re-run against the reverted
    /// `main` Apple base prompts.
    public static let defaultTouchUpContextMatrix: [TouchUpContextBackend: [TouchUpContextMode: Bool]] = [
        .light: [.standard: true, .full: false],
        .quality: [.standard: true, .full: false],
        .apple: [.standard: false, .full: false]
    ]

    /// Per-cell environment variable name for overriding a single
    /// `(backend, mode)` cell (e.g. `YOOZ_TOUCHUP_CONTEXT_LIGHT_STANDARD`).
    public static func touchUpContextEnvVar(
        backend: TouchUpContextBackend,
        mode: TouchUpContextMode
    ) -> String {
        "YOOZ_TOUCHUP_CONTEXT_\(backend.rawValue.uppercased())_\(mode.rawValue.uppercased())"
    }

    /// Whether the compact vocabulary/app-name/scenario context block
    /// (`TouchUpEngine.withContext`) is appended to the TouchUp system prompt
    /// for `(backend, mode)`.
    ///
    /// Precedence:
    /// 1. Per-cell env override `YOOZ_TOUCHUP_CONTEXT_<BACKEND>_<MODE>`
    ///    (`"1"`/`"true"` forces on, `"0"`/`"false"` forces off).
    /// 2. Global env override `YOOZ_TOUCHUP_CONTEXT_ENABLED`
    ///    (`"1"`/`"true"` forces all cells on, `"0"`/`"false"` forces all cells off).
    /// 3. Compiled per-cell ablation default `defaultTouchUpContextMatrix`.
    public static func isTouchUpContextEnabled(
        backend: TouchUpContextBackend,
        mode: TouchUpContextMode
    ) -> Bool {
        let env = ProcessInfo.processInfo.environment
        if let cellRaw = env[touchUpContextEnvVar(backend: backend, mode: mode)] {
            switch cellRaw {
            case "1", "true": return true
            case "0", "false": return false
            default: break
            }
        }
        if let globalRaw = env["YOOZ_TOUCHUP_CONTEXT_ENABLED"] {
            switch globalRaw {
            case "1", "true": return true
            case "0", "false": return false
            default: break
            }
        }
        return defaultTouchUpContextMatrix[backend]?[mode] ?? false
    }

    /// Convenience overload accepting wire `TouchUpMode`. Returns `false` for `.off`.
    public static func isTouchUpContextEnabled(
        backend: TouchUpContextBackend,
        touchUpMode: TouchUpMode
    ) -> Bool {
        guard let contextMode = TouchUpContextMode(touchUpMode: touchUpMode) else {
            return false
        }
        return isTouchUpContextEnabled(backend: backend, mode: contextMode)
    }

    /// Legacy aggregate compiled default: `true` iff at least one cell in
    /// `defaultTouchUpContextMatrix` is enabled. Prefer
    /// `defaultTouchUpContextMatrix` and `isTouchUpContextEnabled(backend:mode:)`.
    @available(*, deprecated, message: "Use isTouchUpContextEnabled(backend:mode:) instead")
    public static var defaultTouchUpContextEnabled: Bool {
        defaultTouchUpContextMatrix.values.contains { modes in
            modes.values.contains(true)
        }
    }

    /// Legacy aggregate accessor driven by `YOOZ_TOUCHUP_CONTEXT_ENABLED`:
    /// `"1"`/`"true"` forces on, `"0"`/`"false"` forces off; unset or any
    /// other value falls back to `defaultTouchUpContextEnabled`. Prefer
    /// `isTouchUpContextEnabled(backend:mode:)`.
    @available(*, deprecated, message: "Use isTouchUpContextEnabled(backend:mode:) instead")
    public static var touchUpContextEnabled: Bool {
        switch ProcessInfo.processInfo.environment["YOOZ_TOUCHUP_CONTEXT_ENABLED"] {
        case "1", "true": return true
        case "0", "false": return false
        default: return defaultTouchUpContextEnabled
        }
    }

    /// Path to the JSONL metrics file under `telemetryDirectory`.
    public static var sttMetricsFileURL: URL {
        telemetryDirectory.appendingPathComponent("stt_metrics.jsonl")
    }

    // MARK: - Engine-owned state (engine#226)

    /// `~/Library/Application Support/YoozEngine/State` — engine-owned
    /// persisted state, e.g. per-module active model selection
    /// (`ModelSelectionStore`). Suitable for both packagings: this resolves
    /// to the CURRENT PROCESS's own sandbox container, same as
    /// `modelsDirectory` / `cacheDirectory` — the host app's container for
    /// the in-process transport, the helper's own container over loopback.
    ///
    /// `YOOZ_ENGINE_STATE_DIR` overrides the resolved path (mirrors the
    /// `YOOZ_TELEMETRY_DIR` override on `telemetryDirectory`) so tests and
    /// throwaway `ModelSelectionStore` instances can redirect away from a
    /// developer's real Application Support directory without needing a
    /// dedicated per-instance file argument.
    public static var stateDirectory: URL {
        if let override = ProcessInfo.processInfo.environment["YOOZ_ENGINE_STATE_DIR"],
           !override.isEmpty {
            return URL(fileURLWithPath: override)
        }
        guard let appSupport = FileManager.default.urls(
            for: .applicationSupportDirectory,
            in: .userDomainMask
        ).first else {
            fatalError("EngineConfig: Application Support directory not found")
        }
        return appSupport.appendingPathComponent("YoozEngine/State")
    }

    /// Path to the persisted per-module active-model-selection file
    /// (`ModelSelectionStore`).
    public static var modelSelectionFileURL: URL {
        stateDirectory.appendingPathComponent("model-selection.json")
    }

    // MARK: - ASR contextual biasing kill-switches (DEC-301 / ENG-305)

    /// Compiled CP3 default for second-pass span rescoring (Track C0).
    /// Remains strictly `false` in packaged CP3; `YOOZ_SECOND_PASS_RESCORING_ENABLED=0`
    /// provides an explicit off override.
    public static let defaultSecondPassRescoringEnabled = false

    /// Compiled CP3 default for Qwen3-ASR contextual prompt conditioning (Track C1).
    /// Remains strictly `false` in packaged CP3; `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED=0`
    /// provides an explicit off override.
    public static let defaultQwenContextPromptingEnabled = false

    /// Returns `true` when `YOOZ_ASR_BIASING_ENABLED` explicitly vetoes ASR
    /// contextual biasing in the engine process (`"0"`, `"false"`, `"no"`, `"off"`).
    ///
    /// Environment enablement alone (`"1"`, `"true"`, etc.) never authorizes a
    /// request — explicit per-request `biasingIntent` opt-in is always required.
    public static func isASRBiasingVetoed(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        isExplicitlyOff(environment["YOOZ_ASR_BIASING_ENABLED"])
    }

    private static func isExplicitlyOff(_ value: String?) -> Bool {
        guard let value else { return false }
        return ["0", "false", "no", "off"].contains(
            value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        )
    }

    /// Returns `true` when `YOOZ_PARAKEET_BIASING_MODE` explicitly vetoes live
    /// C2.2 opt-in in the engine process.
    ///
    /// - Unset or empty: does not veto opt-in (request opt-in governs).
    /// - `"c2_2"` / `"c2.2"` / `"beam"` / `"completion_reward_beam"`: does not
    ///   veto opt-in (and cannot authorize requests without explicit intent).
    /// - `"off"`, `"0"`, `"false"`, `"c2_1"` (bench-only comparator), or any
    ///   unknown explicit mode value: normalizes to `.off` and vetoes opt-in.
    public static func isParakeetBiasingModeVetoed(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment["YOOZ_PARAKEET_BIASING_MODE"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !raw.isEmpty
        else {
            return false
        }
        switch raw {
        case "c2_2", "c2.2", "beam", "completion_reward_beam":
            return false
        default:
            return true
        }
    }

    /// The C0 override also vetoes a programmatically enabled rescorer.
    public static func isSecondPassRescoringVetoed(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        isExplicitlyOff(environment["YOOZ_SECOND_PASS_RESCORING_ENABLED"])
    }

    /// Returns `true` when `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED` or the global
    /// `YOOZ_ASR_BIASING_ENABLED` kill-switch explicitly vetoes Qwen3-ASR Track C1
    /// contextual prompting in the engine process (`"0"`, `"false"`, `"no"`, `"off"`).
    ///
    /// Environment enablement alone (`"1"`, `"true"`, etc.) never authorizes a
    /// request — explicit per-request `biasingIntent == "qwen_batch_context"`
    /// opt-in is always required.
    public static func isQwenContextPromptingVetoed(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        isASRBiasingVetoed(environment: environment)
            || isExplicitlyOff(environment["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED"])
    }

    /// Effective packaged CP3 flag for C0.
    public static func secondPassRescoringEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        defaultSecondPassRescoringEnabled && !isSecondPassRescoringVetoed(environment: environment)
    }

    /// Effective packaged CP3 flag for C1. Qwen3ASR applies this same explicit
    /// off policy to its own runtime config so it can remain a standalone target.
    public static func qwenContextPromptingEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        defaultQwenContextPromptingEnabled && !isQwenContextPromptingVetoed(environment: environment)
    }

    // MARK: - TouchUp Hot-KV & 16 GB Air Residency Governor (ENG-602)

    public static let touchUpPrewarmEnabledEnvVar = "YOOZ_TOUCHUP_PREWARM_ENABLED"
    public static let touchUpClearPrefixOnResetEnvVar = "YOOZ_TOUCHUP_CLEAR_PREFIX_ON_RESET"
    public static let mlxAir4BCacheMBEnvVar = "YOOZ_MLX_AIR_4B_CACHE_MB"
    public static let touchUp4BIdleTTLSecEnvVar = "YOOZ_TOUCHUP_4B_IDLE_TTL_SEC"
    public static let sharedQualityAdaptersEnabledEnvVar = "YOOZ_SHARED_QUALITY_ADAPTERS_ENABLED"
    public static let navaTouchUpAdapterDirEnvVar = "YOOZ_NAVA_TOUCHUP_ADAPTER_DIR"
    public static let navaStructureAdapterDirEnvVar = "YOOZ_NAVA_STRUCTURE_ADAPTER_DIR"
    public static let stage1StructureTimeoutSecEnvVar = "YOOZ_STAGE1_STRUCTURE_TIMEOUT_SEC"

    /// Default policy for Quality loads: `true` (uses the shared 4-bit base
    /// `yooz-instruct-4b` + `"nava-touchup"` + `"nava-structure"` adapters).
    /// Set `YOOZ_SHARED_QUALITY_ADAPTERS_ENABLED=0` to opt out to the legacy fused
    /// `Yooz-Quality-v3-Qwen3.5-4B` checkpoint when `yooz-instruct-4b` and
    /// `"nava-touchup"` are not already cached locally.
    public static let defaultSharedQualityAdaptersEnabled = true

    /// Default timeout (seconds) for a single Stage-1 (`nava-structure`) generation call.
    public static let defaultStage1StructureTimeoutSeconds: Double = 8.0

    /// Whether Quality loads pull the shared 4-bit base (`yooz-instruct-4b`)
    /// plus `"nava-touchup"` / `"nava-structure"` adapters instead of legacy fused
    /// `Yooz-Quality-v3-Qwen3.5-4B`. Defaults to `true`; `YOOZ_SHARED_QUALITY_ADAPTERS_ENABLED=0`
    /// opts out to the legacy fused checkpoint when `yooz-instruct-4b` and
    /// `"nava-touchup"` are not already cached locally.
    public static func isSharedQualityAdaptersEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[sharedQualityAdaptersEnabledEnvVar]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !raw.isEmpty
        else {
            return defaultSharedQualityAdaptersEnabled
        }
        if ["1", "true", "yes", "on"].contains(raw) {
            return true
        }
        if ["0", "false", "no", "off"].contains(raw) {
            return false
        }
        return defaultSharedQualityAdaptersEnabled
    }

    /// Timeout (seconds) for Stage-1 (`nava-structure`) inference before failing open to `.prose`.
    public static func stage1StructureTimeoutSeconds(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Double {
        guard let raw = environment[stage1StructureTimeoutSecEnvVar]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            let parsed = Double(raw),
            parsed.isFinite,
            parsed > 0
        else {
            return defaultStage1StructureTimeoutSeconds
        }
        return min(parsed, 60.0)
    }

    /// Macs with <= 18 GiB physical RAM use the constrained 16 GB Air residency tier.
    public static let constrainedMemoryThresholdBytes: UInt64 = 18 * 1024 * 1024 * 1024
    public static let defaultAir4BCacheLimitMB: Int = 384
    public static let defaultAir4BIdleTTLSeconds: TimeInterval = 180

    /// True unless `YOOZ_TOUCHUP_PREWARM_ENABLED` explicitly disables prewarm (`0`/`false`/`no`/`off`).
    public static func isTouchUpPrewarmEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        !isExplicitlyOff(environment[touchUpPrewarmEnabledEnvVar])
    }

    /// True when `YOOZ_TOUCHUP_CLEAR_PREFIX_ON_RESET` explicitly opts into dropping the
    /// verified pre-user prefix KV snapshot on `resetForNewSession()`.
    public static func shouldClearPrefixOnSessionReset(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        guard let raw = environment[touchUpClearPrefixOnResetEnvVar]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        else {
            return false
        }
        return ["1", "true", "yes", "on"].contains(raw)
    }

    /// Lowercase hex SHA-256 digest of a UTF-8 string (shared across engine prompt-hash parity checks).
    public static func sha256Hex(_ string: String) -> String {
        let digest = SHA256.hash(data: Data(string.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    // MARK: - Parakeet Core ML ANE encoder (ENG-601b / B10)

    /// Environment variable selecting the Parakeet encoder backend (`auto|coreml|mlx`).
    public static let parakeetEncoderBackendEnvVar = "YOOZ_PARAKEET_ENCODER_BACKEND"

    /// Environment variable pointing directly to a compiled `ParakeetEncoder.mlmodelc`
    /// (or `.mlpackage` / parent directory containing one) for dev/bench overrides.
    public static let parakeetCoreMLPathEnvVar = "YOOZ_PARAKEET_COREML_PATH"

    /// Compiled default Parakeet encoder backend policy.
    ///
    /// Under `.auto`, `"coreml_ane"` activates automatically wherever
    /// `ParakeetEncoder.mlmodelc` is present while safely running `"mlx_gpu"`
    /// on Macs where the Core ML bundle has not yet been distributed.
    public static let defaultParakeetEncoderBackend: ParakeetEncoderBackend = .auto

    /// Resolved Parakeet encoder backend for the current process environment.
    /// Computed (not cached) so tests and harnesses can flip it via `setenv`/`unsetenv`.
    public static var parakeetEncoderBackend: ParakeetEncoderBackend {
        parakeetEncoderBackend(environment: ProcessInfo.processInfo.environment)
    }

    /// Pure parser for `YOOZ_PARAKEET_ENCODER_BACKEND` (`auto|coreml|mlx`).
    /// Trims whitespace, matches case-insensitively, and falls back to
    /// `defaultParakeetEncoderBackend` on unset, empty, or unknown values.
    public static func parakeetEncoderBackend(
        environment: [String: String]
    ) -> ParakeetEncoderBackend {
        guard let raw = environment[parakeetEncoderBackendEnvVar]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased(),
            !raw.isEmpty,
            let parsed = ParakeetEncoderBackend(rawValue: raw)
        else {
            return defaultParakeetEncoderBackend
        }
        return parsed
    }

    /// Optional explicit Core ML Parakeet encoder path override from
    /// `YOOZ_PARAKEET_COREML_PATH` (tilde-expanded). Returns `nil` when unset or blank.
    public static var parakeetCoreMLPath: URL? {
        parakeetCoreMLPath(environment: ProcessInfo.processInfo.environment)
    }

    /// Pure parser for `YOOZ_PARAKEET_COREML_PATH`.
    public static func parakeetCoreMLPath(
        environment: [String: String]
    ) -> URL? {
        guard let raw = environment[parakeetCoreMLPathEnvVar]?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            !raw.isEmpty
        else {
            return nil
        }
        return URL(fileURLWithPath: (raw as NSString).expandingTildeInPath)
    }
}
