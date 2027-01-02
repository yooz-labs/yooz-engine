// swift-tools-version: 5.9

import PackageDescription

// Root SwiftPM package for the engine repository.
//
// Three products:
//
//   - `YoozEngineClient`: the thin-client SDK consumed by Yooz apps
//     (Whisper, Notes, etc.) that talk to the engine over HTTP/WS.
//
//   - `Qwen3ASRMelFrontend`: the Phase 2 native Swift mel-spectrogram
//     frontend. Lives under
//     `YoozEngine/STT/Models/Qwen3ASR/MelFrontend/`. Kept as its own
//     SwiftPM target so the Phase 2 mel parity tests keep running
//     unchanged after Phase 3 lands the broader `Qwen3ASR` umbrella.
//
//   - `Qwen3ASR`: the Phase 3 Qwen3-ASR audio encoder library. Lives
//     under `YoozEngine/STT/Models/Qwen3ASR/` (the parent of the mel
//     frontend) and re-exports `Qwen3ASRMelFrontend`. The path
//     excludes `MelFrontend/` so the two SwiftPM targets do not
//     overlap on disk; symbolically the encoder reaches the mel
//     frontend through the SwiftPM target dependency.
//
// Both `Qwen3ASR*` libraries compile from the exact same source
// files that the Xcode `YoozEngine` app target ingests via xcodegen
// (`project.yml` `sources:` glob), so SwiftPM and xcodegen share a
// single source of truth.
//
// Why expose `Qwen3ASR` via SwiftPM at all? The heavy parity tests
// (606 MB safetensors load) deadlock under `xcodebuild test`: the
// Xcode test host is a GUI app subject to TCC / Launch Services
// gating that never resolves headlessly. Running the same tests via
// `swift test` produces a plain CLI binary that bypasses the GUI
// gating. The xcodebuild flow still runs the structural / unit
// tests; the parity suite runs from SwiftPM.
let package = Package(
    name: "YoozEngineRepo",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "YoozEngineClient", targets: ["YoozEngineClient"]),
        .library(
            name: "Qwen3ASRMelFrontend",
            targets: ["Qwen3ASRMelFrontend"]
        ),
        .library(name: "Qwen3ASR", targets: ["Qwen3ASR"]),

        // Single wire-type home (#225): every request/response DTO the
        // loopback server, the SDK, and the in-process transport share,
        // declared exactly once. Deliberately its own target rather than
        // folded into `EngineCore` — `EngineCore` also carries engine
        // orchestration (`AIModule`, `ModuleRegistry`, `SessionCoordinator`,
        // `ModelStore`, `MLXResidency`, ...) that the thin-client SDK has no
        // business re-exporting to consumer apps. `YoozEngineWire` stays
        // pure DTOs with zero dependencies so both `EngineCore` (engine
        // side) and `YoozEngineClient` (SDK side) can depend on it without
        // pulling anything else in.
        .library(name: "YoozEngineWire", targets: ["YoozEngineWire"]),

        // Zero-external-dependency zero-trust secret scrubber and unified
        // provider harmonizer enforced before both cloud and local LLM calls.
        .library(name: "YoozGuard", targets: ["YoozGuard"]),

        // Engine modules exposed for in-process linking by standalone App Store
        // apps (epic #192). Same source dirs the xcodegen module-framework targets
        // (STTModule, LLMModule, …) ingest via project.yml — the app targets
        // (YoozEngine*) exclude those dirs and just link the frameworks — so
        // SwiftPM and xcodegen share one source of truth.
        .library(name: "EngineCore", targets: ["EngineCore"]),
        .library(name: "AppleSTTModule", targets: ["AppleSTTModule"]),
        .library(name: "VADModule", targets: ["VADModule"]),
        .library(name: "LLMModule", targets: ["LLMModule"]),
        .library(name: "GrammarModule", targets: ["GrammarModule"]),
        .library(name: "STTModule", targets: ["STTModule"]),

        // In-process facade (epic #192 Phase 2): the `YoozEngineClient` SDK
        // surface backed by direct calls into the engine module actors, with no
        // loopback socket. Standalone App Store apps link this to run the engine
        // in-sandbox. Depends on YoozEngineClient (SDK + transport seam) plus the
        // module products it routes to.
        .library(name: "YoozEngineInProcess", targets: ["YoozEngineInProcess"]),

        // Pure, dependency-free helpers for YoozEngineXPCHarness's
        // `--batch-wav` mode (whisper#280 PR #251 review). The harness
        // app target itself is deliberately not an XCTest target (headless
        // build environment can't attach an app-hosted XCTest runner), so
        // its pure logic lives here instead, where `swift test` can reach
        // it directly.
        .library(name: "XPCHarnessSupport", targets: ["XPCHarnessSupport"]),
    ],
    dependencies: [
        // mlx-swift 0.31.4 release (what mlx-swift-lm main declares). Pin the
        // release, not mlx-swift main, which is on the unreleased swift-tools 6.3
        // toolchain. Kept in lockstep with project.yml.
        .package(
            url: "https://github.com/ml-explore/mlx-swift",
            exact: "0.31.4"
        ),
        // Phase 4: Qwen3 text decoder + tokenizer-aware chat template
        // are reused from mlx-swift-lm + swift-transformers. The
        // engine Xcode project already pulls these in via project.yml;
        // SwiftPM needs them too so the headless parity tests can
        // exercise the full bridge. Kept in lockstep with project.yml: our clean
        // ml-explore fork (yooz-labs/mlx-swift-lm) main = ml-explore main + the
        // gemma4_unified `vision_embedder` fix (PR #363) + the MLXLLM Gemma4 MoE
        // port (PR #364); E-series KV-sharing rides upstream #342.
        .package(
            url: "https://github.com/yooz-labs/mlx-swift-lm",
            revision: "4dc7817510fc4c7700cf8df7855df639603dcc1d"
        ),
        .package(
            url: "https://github.com/huggingface/swift-transformers",
            "1.2.0" ..< "1.3.0"
        ),
        // swift-huggingface (HubClient) — used by the #huggingFaceTokenizerLoader
        // macro that LLM/Infinite expand. Matches project.yml.
        .package(
            url: "https://github.com/huggingface/swift-huggingface",
            "0.9.0" ..< "0.10.0"
        ),
    ],
    targets: [
        // Single wire-type home (#225). Zero dependencies — see the
        // `YoozEngineWire` product doc comment above for why this is its
        // own target rather than folded into `EngineCore`.
        .target(
            name: "YoozEngineWire",
            path: "Sources/YoozEngineWire"
        ),
        .target(
            name: "YoozGuard",
            dependencies: ["YoozEngineWire"],
            path: "Sources/YoozGuard"
        ),
        .target(
            name: "YoozEngineClient",
            dependencies: ["YoozEngineWire"],
            path: "Sources/YoozEngineClient"
        ),

        // MARK: - Engine modules (in-process, epic #192)
        .target(
            name: "EngineCore",
            dependencies: [
                "YoozEngineWire",
                .product(name: "HuggingFace", package: "swift-huggingface"),
            ],
            path: "Sources/EngineCore"
        ),
        .target(
            name: "AppleSTTModule",
            dependencies: ["EngineCore"],
            path: "YoozEngine/AppleSTT"
        ),
        .target(
            name: "VADModule",
            dependencies: ["EngineCore"],
            path: "YoozEngine/VAD"
        ),
        // LLM + TouchUp are mutually referential (one module in xcodegen), so a
        // single SPM target spans both dirs. The #huggingFaceTokenizerLoader
        // macro builds natively under SwiftPM (the xcodegen-only
        // -skipMacroValidation flag is an xcodebuild flag, not a swiftc one, and
        // isn't needed here), so this stays a usable versioned dependency.
        .target(
            name: "LLMModule",
            dependencies: [
                "EngineCore",
                "YoozGuard",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
            ],
            path: "YoozEngine",
            sources: ["LLM", "TouchUp"]
        ),
        // Grammar depends on the Rust text-cleanup xcframework, published as a
        // public HuggingFace artifact (YoozLabs/YoozTextCleanup) so consumers
        // resolving the engine by git revision can fetch it — the in-repo Vendor/
        // tree is gitignored build output and absent on a clean checkout. The
        // checksum pins content integrity; the versioned filename is never
        // overwritten in place, so the `main` resolve URL is effectively immutable.
        // To re-release on a new crate version: run text-cleanup/build-xcframework.sh,
        // `swift package compute-checksum` the zip, upload to YoozLabs/YoozTextCleanup,
        // then bump the url + checksum here.
        .target(
            name: "GrammarModule",
            dependencies: ["EngineCore", "YoozTextCleanup"],
            path: "YoozEngine/Grammar"
        ),
        .binaryTarget(
            name: "YoozTextCleanup",
            url: "https://huggingface.co/YoozLabs/YoozTextCleanup/resolve/main/YoozTextCleanup-0.6.6-b6c5982.xcframework.zip",
            checksum: "169fd7001ef4ce4136a7590c68692d4dc26500c3ab4d0cb9d09eff53196d5fc9"
        ),
        // STTModule is the whole YoozEngine/STT EXCEPT Models/Qwen3ASR, which
        // stays its own SPM target so the 606 MB parity tests can run headlessly
        // via `swift test` (see the file-header comment for why xcodebuild
        // deadlocks). The STT engine references Qwen3ASR types (public,
        // one-directional), bridged by a `#if canImport(Qwen3ASR)` import in the
        // few referencing files.
        .target(
            name: "STTModule",
            dependencies: [
                "EngineCore",
                "Qwen3ASR",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
            ],
            path: "YoozEngine/STT",
            exclude: ["Models/Qwen3ASR"]
        ),
        .target(
            name: "Qwen3ASRMelFrontend",
            path: "YoozEngine/STT/Models/Qwen3ASR/MelFrontend"
        ),
        .target(
            name: "Qwen3ASR",
            dependencies: [
                "Qwen3ASRMelFrontend",
                "YoozEngineWire",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "YoozEngine/STT/Models/Qwen3ASR",
            exclude: ["MelFrontend"]
        ),
        // In-process facade (epic #192 Phase 2). Routes the SDK surface to the
        // engine actors directly. Infinite is intentionally NOT a dependency
        // (its consumer is the loopback super-yooz host); the in-process
        // transport returns `unsupportedOperation` for that API.
        .target(
            name: "YoozEngineInProcess",
            dependencies: [
                "YoozEngineClient",
                "YoozGuard",
                "EngineCore",
                "STTModule",
                "LLMModule",
                "GrammarModule",
                "AppleSTTModule",
                "VADModule",
            ],
            path: "Sources/YoozEngineInProcess"
        ),
        .target(
            name: "XPCHarnessSupport",
            path: "Sources/XPCHarnessSupport"
        ),
        // Developer tool: measures `VADStreamSession` on a recording and writes
        // time per frame and the Core ML compute plan as JSON.
        .executableTarget(
            name: "vad-receipt",
            dependencies: ["VADModule"],
            path: "Sources/VADReceipt"
        ),
        // Developer tool: measures `ParakeetANEStreamSession` across a fixed
        // speech corpus and writes accuracy, latency, stability, and compute
        // plan metrics as JSON.
        .executableTarget(
            name: "stream-receipt",
            dependencies: [
                "STTModule",
                "VADModule",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/StreamReceipt"
        ),
        // Decode-compat fixture tests (#225): proves the post-refactor
        // `YoozEngineWire` types still decode the committed
        // `Tests/Fixtures/wire-v0.7.5/*.json` captured from the pre-refactor
        // server/SDK encoders.
        .testTarget(
            name: "YoozEngineWireTests",
            dependencies: ["YoozEngineWire"],
            path: "Tests/YoozEngineWireTests"
        ),
        .testTarget(
            name: "YoozGuardTests",
            dependencies: [
                "YoozGuard",
                "YoozEngineWire",
                "YoozEngineClient",
                "YoozEngineInProcess",
                "LLMModule",
                "EngineCore",
            ],
            path: "Tests/YoozGuardTests"
        ),
        // Pure-logic EngineCore unit tests. Mirrors the xcodegen
        // `EngineCoreTests` bundle (project.yml) so this suite also runs under
        // a headless `swift test` — it has no MLX / macro / app-host
        // dependencies (only `EngineCore` + `HuggingFace`).
        .testTarget(
            name: "EngineCoreTests",
            dependencies: [
                "EngineCore",
                .product(name: "HuggingFace", package: "swift-huggingface"),
            ],
            path: "Tests/EngineCoreTests"
        ),
        .testTarget(
            name: "YoozEngineClientTests",
            dependencies: ["YoozEngineClient"],
            path: "Tests/YoozEngineClientTests"
        ),
        .testTarget(
            name: "GrammarModuleTests",
            dependencies: ["EngineCore", "GrammarModule", "YoozEngineClient"],
            path: "Tests/GrammarModuleTests"
        ),
        .testTarget(
            name: "LLMModuleTests",
            dependencies: [
                "LLMModule",
                "EngineCore",
                "YoozEngineWire",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
            ],
            path: "Tests/LLMModuleTests"
        ),
        // Runs the real Silero model (gitignored; the tests skip without it).
        .testTarget(
            name: "VADStreamTests",
            dependencies: ["VADModule"],
            path: "Tests/VADStreamTests"
        ),
        // Tests for the live ANE Parakeet streaming transcriber.
        .testTarget(
            name: "ParakeetANEStreamTests",
            dependencies: [
                "STTModule",
                "VADModule",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Tests/ParakeetANEStreamTests"
        ),
        .testTarget(
            name: "XPCHarnessSupportTests",
            dependencies: ["XPCHarnessSupport"],
            path: "Tests/XPCHarnessSupportTests"
        ),
        .testTarget(
            name: "YoozEngineInProcessTests",
            dependencies: [
                "YoozEngineInProcess",
                "EngineCore",
                // Direct dep (also transitive via YoozEngineInProcess) so the
                // dispatch tests can `@testable import LLMModule` for the
                // FoundationModels availability self-skip gate.
                "LLMModule",
                // Direct dep (also transitive via YoozEngineInProcess), PR
                // #255 review: the warmup tests (`enqueueLoad` coalescing,
                // cache-miss skip, language resolution) touch
                // `YoozSTTEngine`/`STTLanguage` directly, not just through
                // the `YoozEngineClient` abstraction the pre-existing
                // in-process tests use.
                "STTModule",
                "Qwen3ASR",
                "Qwen3ASRMelFrontend",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "Tests/YoozEngineInProcessTests"
        ),
        .testTarget(
            name: "Qwen3ASRMelFrontendTests",
            dependencies: ["Qwen3ASRMelFrontend"],
            path: "Tests/Qwen3ASRMelFrontendTests"
        ),
        .testTarget(
            name: "Qwen3ASRTests",
            dependencies: [
                "Qwen3ASR",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "Tests/YoozEngineTests/Qwen3ASR"
        ),
    ]
)
