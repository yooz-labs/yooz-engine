// ParakeetANEBenchRunner.swift
// YoozEngineXPCHarness
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Headless `--bench-parakeet-ane` runner for ENG-601b (Gate GB-1b):
// Evaluates `CoreMLParakeetEncoder` (`ParakeetEncoder.mlmodelc`, FP16 on CPU + ANE,
// pure-CPU Accelerate mel + pure-CPU TDT/C2.2) against MLX BFloat16 `Conformer` on
// `context-bench-v1/manifest.jsonl` (EN holdout, paired bootstrap 1,000 resamples,
// seed 42 via BEN-302), verifies 0 Metal GPU memory delta (`MLX.Memory.activeMemory`
// and `MLX.Memory.peakMemory` delta == 0) on warm `<= 15s` ANE calls, verifies
// `>= 100x` warm RTFx, measures cold vs warm `.mlmodelc` load ms, checks the two
// ENG-601a worst-frame clips, and verifies `> 15s` MLX fallback without truncation.

import Darwin
import EngineCore
import Foundation
import MLX
@_spi(Testing) import STTModule
import XPCHarnessSupport
import YoozEngineClient

// MARK: - Local Manifest & BEN-302 Wire Models

private struct ANEManifestCondition: Decodable {
    let hotwords: [String]
    let domain_hint: String?
}

private struct ANEManifestRow: Decodable {
    let utterance_id: String
    let split: String
    let language: String
    let audio_path: String
    let duration_seconds: Double
    let is_empty_audio: Bool
    let conditions: [String: ANEManifestCondition]
}

private struct ANEHypothesisRow: Encodable {
    let utterance_id: String
    let condition: String
    let hypothesis_text: String
    let model: String
    let latency_ms: Double
}

private struct ANEBootstrapCI: Codable {
    let estimate: Double?
    let ci_low: Double?
    let ci_high: Double?
    let n_resamples: Int
    let valid_resamples: Int
    let confidence: Double
    let seed: Int
}

private struct ANECorpusMetrics: Codable {
    let num_utterances: Int
    let num_spoken_utterances: Int
    let num_empty_audio_utterances: Int
    let raw_wer: Double?
    let normalized_wer: Double?
    let cer: Double?
    let b_wer: Double?
    let u_wer: Double?
    let entity_precision: Double?
    let entity_recall: Double?
    let entity_f1: Double?
    let unspoken_insertions_count: Int
    let unspoken_insertions_per_100w: Double?
    let empty_audio_hallucination_rate: Double?
    let empty_audio_prompt_echo_count: Int
    let empty_audio_prompt_echo_rate: Double?
}

private struct ANEPairedReport: Codable {
    let num_utterances: Int
    let n_resamples: Int
    let confidence: Double
    let seed: Int
    let deltas: [String: ANEBootstrapCI]
}

private struct ANEConditionEval: Codable {
    let condition: String
    let metrics: ANECorpusMetrics
}

private struct ANEEvalReport: Codable {
    let split: String
    let num_utterances: Int
    let conditions: [String: ANEConditionEval]
    let vs_baseline_by_condition: [String: ANEPairedReport]
}

// MARK: - Metrics-Only Receipt Models (Zero Raw Transcripts / Zero Hotwords)

private struct ANEBucketProbeReceipt: Codable {
    let bucket_mel_frames: Int
    let clip_seconds: Int
    let warm_runs: Int
    let warm_p50_ms: Double
    let warm_p95_ms: Double
    let warm_mean_ms: Double
    let warm_rtfx: Double
    let warm_runs_ms: [Double]
    let mlx_active_delta_bytes: Int
    let mlx_peak_delta_bytes: Int
}

private struct ANEWorstClipParityCheck: Codable {
    let utterance_id: String
    let duration_seconds: Double
    let unbiased_exact_match: Bool
    let c22_realistic_exact_match: Bool
    let ane_unbiased_latency_ms: Double
    let mlx_unbiased_latency_ms: Double
}

private struct ANEOverflowFallbackCheck: Codable {
    let clip_seconds: Double
    let aligned_mel_frames: Int
    let exceeds_1512_ceiling: Bool
    let ane_encoder_label_active: String?
    let transcript_non_empty: Bool
    let exact_match_with_mlx: Bool
}

private struct ANEPairedBootstrapSummary: Codable {
    let condition: String
    let mlx_normalized_wer: Double?
    let ane_normalized_wer: Double?
    let normalized_wer_delta_pp: ANEBootstrapCI?
    let mlx_b_wer: Double?
    let ane_b_wer: Double?
    let b_wer_delta_pp: ANEBootstrapCI?
    let mlx_u_wer: Double?
    let ane_u_wer: Double?
    let u_wer_delta_pp: ANEBootstrapCI?
    let ane_empty_audio_prompt_echo_count: Int
}

private struct ANEReceipt: Codable {
    let card: String
    let gate: String
    let generated_at_utc: String
    let source_head_sha: String?
    let git_dirty: Bool
    let manifest_path: String
    let coreml_model_path: String
    let active_encoder_backend_coreml: String?
    let active_encoder_backend_mlx: String?
    let privacy_assertion: String
    let int8_evaluated: Bool
    let int8_note: String
    let host_hw_model: String
    let host_chip: String
    let host_ram_gb: Int
    let host_macos_version: String
    let cold_mlmodelc_load_ms: Double
    let cold_mlmodelc_warmup_ms: Double
    let warm_mlmodelc_load_ms: Double
    let warm_mlmodelc_warmup_ms: Double
    let en_holdout_clips: Int
    let en_holdout_spoken_clips: Int
    let en_holdout_empty_clips: Int
    let total_spoken_audio_seconds: Double
    let mlx_unbiased_total_ms: Double
    let mlx_unbiased_warm_rtfx: Double
    let ane_unbiased_total_ms: Double
    let ane_unbiased_warm_rtfx: Double
    let ane_c22_total_ms: Double
    let ane_c22_warm_rtfx: Double
    let ane_warm_mlx_active_memory_delta_bytes: Int
    let ane_warm_mlx_peak_memory_delta_bytes: Int
    let mlx_warm_15s_mlx_peak_memory_delta_bytes: Int
    let bucket_probes: [String: ANEBucketProbeReceipt]
    let worst_frame_clips_from_601a: [ANEWorstClipParityCheck]
    let overflow_16s_fallback_check: ANEOverflowFallbackCheck
    let unbiased_paired_bootstrap: ANEPairedBootstrapSummary
    let c22_paired_bootstrap_by_condition: [String: ANEPairedBootstrapSummary]
    let measured_gate_inputs: GB1BMeasuredMetrics
    let threshold_evaluation: GB1BThresholdEvaluation
    let default_parakeet_encoder_backend: String
}

// MARK: - Runner

enum ParakeetANEBenchRunner {
    private static let orderedConditions = [
        "empty",
        "true_context",
        "realistic_retrieved",
        "adversarial_distractor",
    ]

    private static let worstClipsFrom601a: Set<String> = [
        "holdout_common-voice_ls_clean_7729-102255-0043",
        "holdout_common-voice_ls_clean_4077-13751-0011",
    ]

    static func run(arguments: [String]) async {
        let parsed: ParakeetANEBenchArguments
        switch ParakeetANEBenchArguments.parse(arguments) {
        case .success(let value):
            parsed = value
        case .failure(let error):
            log("BENCH_ANE_USAGE \(error)")
            log("BENCH_ANE_USAGE --bench-parakeet-ane --manifest <manifest.jsonl> --out <receipt.json> [--warm-runs N]")
            exit(1)
        }

        do {
            let passed = try await execute(parsed)
            if passed {
                log("BENCH_ANE_PASS receipt=\(parsed.outPath)")
                exit(0)
            } else {
                log("BENCH_ANE_FAIL_THRESHOLD receipt=\(parsed.outPath)")
                exit(1)
            }
        } catch {
            log("BENCH_ANE_ERROR \(error)")
            exit(1)
        }
    }

    // MARK: - Execution

    private static func execute(_ args: ParakeetANEBenchArguments) async throws -> Bool {
        let outURL = URL(fileURLWithPath: args.outPath)
        let outDir = outURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        let workDir = args.workDirPath.map { URL(fileURLWithPath: $0) }
            ?? outDir.appendingPathComponent("paired-inputs")
        try FileManager.default.createDirectory(at: workDir, withIntermediateDirectories: true)

        guard let parakeetDir = resolveCachedParakeetDir() else {
            throw BenchError.message("Could not locate cached mlx-community/parakeet-tdt-0.6b-v3 snapshot")
        }
        guard let coreMLURL = resolveCoreMLURL(args: args, parakeetDir: parakeetDir) else {
            throw BenchError.message(
                "Could not locate ParakeetEncoder.mlmodelc (set YOOZ_PARAKEET_COREML_PATH or --coreml-path)"
            )
        }

        log("BENCH_ANE_START parakeetDir=\(parakeetDir.path) coreML=\(coreMLURL.path)")

        // 1. Measure cold vs warm `.mlmodelc` load + 504-frame warmup ms
        let tColdLoad = ContinuousClock.now
        let coldEncoder = try CoreMLParakeetEncoder(compiledModelURL: coreMLURL)
        let coldLoadMs = elapsedMs(since: tColdLoad)

        let tColdWarmup = ContinuousClock.now
        try coldEncoder.warmup()
        let coldWarmupMs = elapsedMs(since: tColdWarmup)
        log("BENCH_ANE_COLD_COREML loadMs=\(round2(coldLoadMs)) warmupMs=\(round2(coldWarmupMs))")

        let tWarmLoad = ContinuousClock.now
        let warmEncoder = try CoreMLParakeetEncoder(compiledModelURL: coreMLURL)
        let warmLoadMs = elapsedMs(since: tWarmLoad)

        let tWarmWarmup = ContinuousClock.now
        try warmEncoder.warmup()
        let warmWarmupMs = elapsedMs(since: tWarmWarmup)
        log("BENCH_ANE_WARM_COREML loadMs=\(round2(warmLoadMs)) warmupMs=\(round2(warmWarmupMs))")

        // Pre-warm 1008 and 1512 buckets too so all 3 ANE shapes are specialized before timed runs.
        for bucket in CoreMLParakeetEncoder.buckets where bucket != 504 {
            let zeros = [Float](repeating: 0, count: bucket * warmEncoder.featureDimension)
            _ = try warmEncoder.encode(mel: zeros, melFrames: bucket, featIn: warmEncoder.featureDimension)
        }

        // 2. Load ParakeetModel (with Bug #339 model.train(false) active) and prepare CPU TDT weights
        let parakeetModel = try ParakeetModel.fromDirectory(parakeetDir, dtype: .bfloat16)
        parakeetModel.prepareCPUDecoder()

        // 3. Load EN holdout manifest rows
        let manifestContent = try String(contentsOfFile: args.manifestPath, encoding: .utf8)
        let decoder = JSONDecoder()
        var enManifestLines: [String] = []
        var enHoldoutRows: [ANEManifestRow] = []

        for rawLine in manifestContent.split(whereSeparator: \.isNewline) {
            let line = String(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { continue }
            let row = try decoder.decode(ANEManifestRow.self, from: Data(line.utf8))
            if row.language.lowercased() == "en" {
                enManifestLines.append(line)
                if row.split == "holdout" {
                    enHoldoutRows.append(row)
                }
            }
        }
        guard !enHoldoutRows.isEmpty else {
            throw BenchError.message("No EN holdout rows found in \(args.manifestPath)")
        }
        let enManifestURL = workDir.appendingPathComponent("en-manifest.jsonl")
        try (enManifestLines.joined(separator: "\n") + "\n")
            .write(to: enManifestURL, atomically: true, encoding: .utf8)

        let spokenRows = enHoldoutRows.filter { !$0.is_empty_audio }
        let emptyRows = enHoldoutRows.filter { $0.is_empty_audio }
        let totalSpokenAudioSec = spokenRows.reduce(0.0) { $0 + $1.duration_seconds }

        // Preload audio samples once so WAV I/O is excluded from encoder/decoder timings.
        var samplesByID: [String: [Float]] = [:]
        samplesByID.reserveCapacity(enHoldoutRows.count)
        for row in enHoldoutRows {
            samplesByID[row.utterance_id] = try HarnessMain.loadFloat32Samples(path: row.audio_path)
        }

        let engine = YoozSTTEngine.shared
        await engine.setBackend(.parakeet)

        // 4. Phase A: MLX BFloat16 baseline (unbiased + C2.2 biased)
        engine.setLoadedParakeetModel(
            parakeetModel,
            language: .english,
            coreMLEncoder: nil,
            encoderBackendPolicy: .mlx
        )
        let mlxLabel = engine.activeEncoderBackendLabel
        log("BENCH_ANE_PHASE_MLX activeEncoderBackend=\(mlxLabel ?? "nil")")

        // Warm MLX Metal kernels
        if let firstSpoken = spokenRows.first, let warmSamples = samplesByID[firstSpoken.utterance_id] {
            _ = try await engine.batchTranscribeText(samples: warmSamples, mode: .normal, language: .english)
            _ = try await engine.batchTranscribeText(
                samples: warmSamples,
                mode: .normal,
                language: .english,
                context: STTContext(hotwords: firstSpoken.conditions["realistic_retrieved"]?.hotwords),
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }

        // Measure MLX GPU peak delta on a 15s clip for comparison
        guard let longestSpoken = spokenRows.max(by: { $0.duration_seconds < $1.duration_seconds }),
              let longestSamples = samplesByID[longestSpoken.utterance_id]
        else {
            throw BenchError.message("No spoken clips found")
        }
        let (clip15sSamples, _) = G3PTTStatistics.sliceOrLoopPCM(longestSamples, targetSeconds: 15)
        Memory.clearCache()
        Memory.peakMemory = 0
        let mlx15PeakBefore = Memory.peakMemory
        _ = try await engine.batchTranscribeText(samples: clip15sSamples, mode: .normal, language: .english)
        let mlx15PeakDeltaBytes = max(0, Memory.peakMemory - mlx15PeakBefore)

        var mlxUnbiasedHyps: [ANEHypothesisRow] = []
        var mlxC22Hyps: [ANEHypothesisRow] = []
        var mlxUnbiasedTextByID: [String: String] = [:]
        var mlxC22RealisticByID: [String: String] = [:]
        var mlxUnbiasedLatByID: [String: Double] = [:]
        var mlxUnbiasedTotalMs: Double = 0

        for (idx, row) in enHoldoutRows.enumerated() {
            let pcm = samplesByID[row.utterance_id] ?? []

            // Unbiased runs once per clip (output is independent of hotwords), duplicated across conditions for BEN-302
            let t0 = ContinuousClock.now
            let unb = try await engine.batchTranscribeText(
                samples: pcm,
                mode: .normal,
                language: .english,
                context: nil,
                biasingIntent: nil
            )
            let unbMs = elapsedMs(since: t0)
            if !row.is_empty_audio {
                mlxUnbiasedTotalMs += unbMs
            }
            mlxUnbiasedTextByID[row.utterance_id] = unb.text
            mlxUnbiasedLatByID[row.utterance_id] = unbMs

            for condName in orderedConditions {
                mlxUnbiasedHyps.append(
                    ANEHypothesisRow(
                        utterance_id: row.utterance_id,
                        condition: condName,
                        hypothesis_text: unb.text,
                        model: "parakeet_mlx_unbiased",
                        latency_ms: round2(unbMs)
                    )
                )

                let ctx = makeContext(from: row.conditions[condName])
                let t1 = ContinuousClock.now
                let c22 = try await engine.batchTranscribeText(
                    samples: pcm,
                    mode: .normal,
                    language: .english,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
                )
                let c22Ms = elapsedMs(since: t1)
                if condName == "realistic_retrieved" {
                    mlxC22RealisticByID[row.utterance_id] = c22.text
                }
                mlxC22Hyps.append(
                    ANEHypothesisRow(
                        utterance_id: row.utterance_id,
                        condition: condName,
                        hypothesis_text: c22.text,
                        model: "parakeet_mlx_c2_2",
                        latency_ms: round2(c22Ms)
                    )
                )
            }
            if (idx + 1) % 25 == 0 || (idx + 1) == enHoldoutRows.count {
                log("BENCH_ANE_MLX progress=\(idx + 1)/\(enHoldoutRows.count)")
            }
        }

        // 5. Phase B: Core ML ANE FP16 (pure-CPU mel + ANE encoder + pure-CPU TDT / C2.2)
        engine.setLoadedParakeetModel(
            parakeetModel,
            language: .english,
            coreMLEncoder: warmEncoder,
            encoderBackendPolicy: .coreml
        )
        let coreMLLabel = engine.activeEncoderBackendLabel
        log("BENCH_ANE_PHASE_COREML activeEncoderBackend=\(coreMLLabel ?? "nil")")

        // Warm one clip on ANE + CPU TDT + C2.2 before resetting MLX memory counters
        if let firstSpoken = spokenRows.first, let warmSamples = samplesByID[firstSpoken.utterance_id] {
            _ = try await engine.batchTranscribeText(samples: warmSamples, mode: .normal, language: .english)
            _ = try await engine.batchTranscribeText(
                samples: warmSamples,
                mode: .normal,
                language: .english,
                context: STTContext(hotwords: firstSpoken.conditions["realistic_retrieved"]?.hotwords),
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }

        // Snapshot MLX GPU allocator right before the entire warm <=15s ANE pass!
        Memory.clearCache()
        Memory.peakMemory = 0
        let aneActiveBefore = Memory.activeMemory
        let anePeakBefore = Memory.peakMemory

        var aneUnbiasedHyps: [ANEHypothesisRow] = []
        var aneC22Hyps: [ANEHypothesisRow] = []
        var aneUnbiasedTextByID: [String: String] = [:]
        var aneC22RealisticByID: [String: String] = [:]
        var aneUnbiasedLatByID: [String: Double] = [:]
        var aneUnbiasedTotalMs: Double = 0
        var aneC22TotalMs: Double = 0

        for (idx, row) in enHoldoutRows.enumerated() {
            let pcm = samplesByID[row.utterance_id] ?? []

            let t0 = ContinuousClock.now
            let unb = try await engine.batchTranscribeText(
                samples: pcm,
                mode: .normal,
                language: .english,
                context: nil,
                biasingIntent: nil
            )
            let unbMs = elapsedMs(since: t0)
            if !row.is_empty_audio {
                aneUnbiasedTotalMs += unbMs
            }
            aneUnbiasedTextByID[row.utterance_id] = unb.text
            aneUnbiasedLatByID[row.utterance_id] = unbMs

            for condName in orderedConditions {
                aneUnbiasedHyps.append(
                    ANEHypothesisRow(
                        utterance_id: row.utterance_id,
                        condition: condName,
                        hypothesis_text: unb.text,
                        model: "parakeet_ane_fp16_unbiased",
                        latency_ms: round2(unbMs)
                    )
                )

                let ctx = makeContext(from: row.conditions[condName])
                let t1 = ContinuousClock.now
                let c22 = try await engine.batchTranscribeText(
                    samples: pcm,
                    mode: .normal,
                    language: .english,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
                )
                let c22Ms = elapsedMs(since: t1)
                if !row.is_empty_audio, condName == "realistic_retrieved" {
                    aneC22TotalMs += c22Ms
                }
                if condName == "realistic_retrieved" {
                    aneC22RealisticByID[row.utterance_id] = c22.text
                }
                aneC22Hyps.append(
                    ANEHypothesisRow(
                        utterance_id: row.utterance_id,
                        condition: condName,
                        hypothesis_text: c22.text,
                        model: "parakeet_ane_fp16_c2_2",
                        latency_ms: round2(c22Ms)
                    )
                )
            }
            if (idx + 1) % 25 == 0 || (idx + 1) == enHoldoutRows.count {
                log("BENCH_ANE_COREML progress=\(idx + 1)/\(enHoldoutRows.count)")
            }
        }

        let aneActiveAfter = Memory.activeMemory
        let anePeakAfter = Memory.peakMemory
        let aneActiveDeltaBytes = aneActiveAfter - aneActiveBefore
        let anePeakDeltaBytes = anePeakAfter - anePeakBefore

        struct BucketProbeSpec {
            let key: String
            let clipSec: Int
            let bucketFrames: Int
        }
        // 6. Per-bucket warm probes (5s / 10s / 15s, verifying 0 MLX memory delta on each!)
        var bucketProbes: [String: ANEBucketProbeReceipt] = [:]
        let bucketSpecs: [BucketProbeSpec] = [
            BucketProbeSpec(key: "5s_504", clipSec: 4, bucketFrames: 504),
            BucketProbeSpec(key: "10s_1008", clipSec: 9, bucketFrames: 1008),
            BucketProbeSpec(key: "15s_1512", clipSec: 14, bucketFrames: 1512),
        ]
        for spec in bucketSpecs {
            let (clipSamples, _) = G3PTTStatistics.sliceOrLoopPCM(longestSamples, targetSeconds: spec.clipSec)
            _ = try await engine.batchTranscribeText(samples: clipSamples, mode: .normal, language: .english)

            Memory.peakMemory = 0
            let bActiveBefore = Memory.activeMemory
            let bPeakBefore = Memory.peakMemory
            var runsMs: [Double] = []
            runsMs.reserveCapacity(args.warmRuns)
            for _ in 0..<args.warmRuns {
                let t0 = ContinuousClock.now
                _ = try await engine.batchTranscribeText(samples: clipSamples, mode: .normal, language: .english)
                runsMs.append(elapsedMs(since: t0))
            }
            let bActiveDelta = Memory.activeMemory - bActiveBefore
            let bPeakDelta = Memory.peakMemory - bPeakBefore
            let meanMs = runsMs.reduce(0, +) / Double(runsMs.count)
            let p50 = G3PTTStatistics.percentile(runsMs, quantile: 0.50)
            let p95 = G3PTTStatistics.percentile(runsMs, quantile: 0.95)
            let rtfx = GB1BThresholdEvaluator.computeRTFx(
                totalAudioSeconds: Double(spec.clipSec),
                totalComputeMs: p50
            )
            bucketProbes[spec.key] = ANEBucketProbeReceipt(
                bucket_mel_frames: spec.bucketFrames,
                clip_seconds: spec.clipSec,
                warm_runs: args.warmRuns,
                warm_p50_ms: round2(p50),
                warm_p95_ms: round2(p95),
                warm_mean_ms: round2(meanMs),
                warm_rtfx: round2(rtfx),
                warm_runs_ms: runsMs.map(round2),
                mlx_active_delta_bytes: bActiveDelta,
                mlx_peak_delta_bytes: bPeakDelta
            )
        }

        // 7. Verify > 15s (> 1512 mel frames) fallback to MLX Conformer without truncation
        let (clip16sSamples, _) = G3PTTStatistics.sliceOrLoopPCM(longestSamples, targetSeconds: 16)
        let silencePad = [Float](repeating: 0, count: parakeetModel.config.preprocessor.sampleRate / 5)
        let clip16Mel = parakeetModel.cpuMelSpectrogram(mode: .normal).compute(
            samples: clip16sSamples + silencePad,
            subsamplingFactor: parakeetModel.config.encoder.subsamplingFactor
        )
        let overflowANEResult = try await engine.batchTranscribeText(
            samples: clip16sSamples,
            mode: .normal,
            language: .english
        )
        engine.setLoadedParakeetModel(
            parakeetModel,
            language: .english,
            coreMLEncoder: nil,
            encoderBackendPolicy: .mlx
        )
        let overflowMLXResult = try await engine.batchTranscribeText(
            samples: clip16sSamples,
            mode: .normal,
            language: .english
        )
        let overflowCheck = ANEOverflowFallbackCheck(
            clip_seconds: 16.0,
            aligned_mel_frames: clip16Mel.alignedFrames,
            exceeds_1512_ceiling: clip16Mel.alignedFrames > CoreMLParakeetEncoder.maxMelFrames,
            ane_encoder_label_active: coreMLLabel,
            transcript_non_empty: !overflowANEResult.text.isEmpty,
            exact_match_with_mlx: overflowANEResult.text == overflowMLXResult.text
        )

        // 8. Check the 2 worst-frame clips from ENG-601a
        let worstClipChecks: [ANEWorstClipParityCheck] = enHoldoutRows
            .filter { worstClipsFrom601a.contains($0.utterance_id) }
            .sorted { $0.utterance_id < $1.utterance_id }
            .map { row in
                ANEWorstClipParityCheck(
                    utterance_id: row.utterance_id,
                    duration_seconds: row.duration_seconds,
                    unbiased_exact_match: aneUnbiasedTextByID[row.utterance_id] == mlxUnbiasedTextByID[row.utterance_id],
                    c22_realistic_exact_match: aneC22RealisticByID[row.utterance_id] == mlxC22RealisticByID[row.utterance_id],
                    ane_unbiased_latency_ms: round2(aneUnbiasedLatByID[row.utterance_id] ?? 0),
                    mlx_unbiased_latency_ms: round2(mlxUnbiasedLatByID[row.utterance_id] ?? 0)
                )
            }

        // 9. Run BEN-302 paired bootstrap evaluator (1,000 resamples, seed 42)
        let mlxUnbURL = workDir.appendingPathComponent("mlx-unbiased.jsonl")
        let aneUnbURL = workDir.appendingPathComponent("ane-unbiased.jsonl")
        let mlxC22URL = workDir.appendingPathComponent("mlx-c2_2.jsonl")
        let aneC22URL = workDir.appendingPathComponent("ane-c2_2.jsonl")
        try writeJSONL(mlxUnbiasedHyps, to: mlxUnbURL)
        try writeJSONL(aneUnbiasedHyps, to: aneUnbURL)
        try writeJSONL(mlxC22Hyps, to: mlxC22URL)
        try writeJSONL(aneC22Hyps, to: aneC22URL)

        let evaluatorRepo = try locateEvaluatorRepo(explicitPath: args.evaluatorRepoPath)
        let unbPairedURL = workDir.appendingPathComponent("ben302-ane-vs-mlx-unbiased.json")
        let mlxUnbEvalURL = workDir.appendingPathComponent("ben302-mlx-unbiased.json")
        let c22PairedURL = workDir.appendingPathComponent("ben302-ane-vs-mlx-c2_2.json")
        let mlxC22EvalURL = workDir.appendingPathComponent("ben302-mlx-c2_2.json")

        try runBEN302Evaluator(
            repoDir: evaluatorRepo, manifestURL: enManifestURL,
            hypothesesURL: aneUnbURL, baselineURL: mlxUnbURL, outURL: unbPairedURL
        )
        try runBEN302Evaluator(
            repoDir: evaluatorRepo, manifestURL: enManifestURL,
            hypothesesURL: mlxUnbURL, baselineURL: nil, outURL: mlxUnbEvalURL
        )
        try runBEN302Evaluator(
            repoDir: evaluatorRepo, manifestURL: enManifestURL,
            hypothesesURL: aneC22URL, baselineURL: mlxC22URL, outURL: c22PairedURL
        )
        try runBEN302Evaluator(
            repoDir: evaluatorRepo, manifestURL: enManifestURL,
            hypothesesURL: mlxC22URL, baselineURL: nil, outURL: mlxC22EvalURL
        )

        let unbPaired = try decoder.decode(ANEEvalReport.self, from: Data(contentsOf: unbPairedURL))
        let mlxUnbEval = try decoder.decode(ANEEvalReport.self, from: Data(contentsOf: mlxUnbEvalURL))
        let c22Paired = try decoder.decode(ANEEvalReport.self, from: Data(contentsOf: c22PairedURL))
        let mlxC22Eval = try decoder.decode(ANEEvalReport.self, from: Data(contentsOf: mlxC22EvalURL))

        let unbSummary = buildPairedSummary(
            condition: "empty",
            mlxEval: mlxUnbEval,
            anePaired: unbPaired
        )

        var c22Summaries: [String: ANEPairedBootstrapSummary] = [:]
        var totalEmptyEchoes = unbSummary.ane_empty_audio_prompt_echo_count
        for cond in orderedConditions {
            let summary = buildPairedSummary(condition: cond, mlxEval: mlxC22Eval, anePaired: c22Paired)
            c22Summaries[cond] = summary
            totalEmptyEchoes += summary.ane_empty_audio_prompt_echo_count
        }

        let realisticC22Summary = c22Summaries["realistic_retrieved"]
        let aneUnbiasedRTFx = GB1BThresholdEvaluator.computeRTFx(
            totalAudioSeconds: totalSpokenAudioSec,
            totalComputeMs: aneUnbiasedTotalMs
        )
        let aneC22RTFx = GB1BThresholdEvaluator.computeRTFx(
            totalAudioSeconds: totalSpokenAudioSec,
            totalComputeMs: aneC22TotalMs
        )
        let mlxUnbiasedRTFx = GB1BThresholdEvaluator.computeRTFx(
            totalAudioSeconds: totalSpokenAudioSec,
            totalComputeMs: mlxUnbiasedTotalMs
        )

        let measuredInputs = GB1BMeasuredMetrics(
            unbiasedWERDeltaEstimatePP: unbSummary.normalized_wer_delta_pp?.estimate,
            unbiasedWERDeltaCIHighPP: unbSummary.normalized_wer_delta_pp?.ci_high,
            c22BWERDeltaEstimatePP: realisticC22Summary?.b_wer_delta_pp?.estimate,
            c22BWERDeltaCIHighPP: realisticC22Summary?.b_wer_delta_pp?.ci_high,
            emptyAudioPromptEchoes: totalEmptyEchoes,
            warmRTFx: round2(aneUnbiasedRTFx),
            mlxGPUActiveMemoryDeltaBytes: aneActiveDeltaBytes,
            mlxGPUPeakMemoryDeltaBytes: anePeakDeltaBytes
        )
        let evaluation = GB1BThresholdEvaluator.evaluate(measuredInputs)

        let ramBytes = sysctlUInt64("hw.memsize") ?? 0
        let receipt = ANEReceipt(
            card: "ENG-601b",
            gate: "GB-1b",
            generated_at_utc: ISO8601DateFormatter().string(from: Date()),
            source_head_sha: resolveGitHeadSHA(),
            git_dirty: resolveGitDirty(),
            manifest_path: args.manifestPath,
            coreml_model_path: coreMLURL.path,
            active_encoder_backend_coreml: coreMLLabel,
            active_encoder_backend_mlx: mlxLabel,
            privacy_assertion: "Metrics only; zero raw transcripts or hotword strings are recorded in this receipt.",
            int8_evaluated: false,
            int8_note: "Skipped per ENG-601b rule: ENG-601a INT8 mean framewise cosine was "
                + "0.998196 (< 0.999 gate; min frame cosine 0.316457). Shipping FP16.",
            host_hw_model: sysctlString("hw.model") ?? "unknown",
            host_chip: sysctlString("machdep.cpu.brand_string") ?? "unknown",
            host_ram_gb: Int(ramBytes / (1024 * 1024 * 1024)),
            host_macos_version: ProcessInfo.processInfo.operatingSystemVersionString,
            cold_mlmodelc_load_ms: round2(coldLoadMs),
            cold_mlmodelc_warmup_ms: round2(coldWarmupMs),
            warm_mlmodelc_load_ms: round2(warmLoadMs),
            warm_mlmodelc_warmup_ms: round2(warmWarmupMs),
            en_holdout_clips: enHoldoutRows.count,
            en_holdout_spoken_clips: spokenRows.count,
            en_holdout_empty_clips: emptyRows.count,
            total_spoken_audio_seconds: round2(totalSpokenAudioSec),
            mlx_unbiased_total_ms: round2(mlxUnbiasedTotalMs),
            mlx_unbiased_warm_rtfx: round2(mlxUnbiasedRTFx),
            ane_unbiased_total_ms: round2(aneUnbiasedTotalMs),
            ane_unbiased_warm_rtfx: round2(aneUnbiasedRTFx),
            ane_c22_total_ms: round2(aneC22TotalMs),
            ane_c22_warm_rtfx: round2(aneC22RTFx),
            ane_warm_mlx_active_memory_delta_bytes: aneActiveDeltaBytes,
            ane_warm_mlx_peak_memory_delta_bytes: anePeakDeltaBytes,
            mlx_warm_15s_mlx_peak_memory_delta_bytes: mlx15PeakDeltaBytes,
            bucket_probes: bucketProbes,
            worst_frame_clips_from_601a: worstClipChecks,
            overflow_16s_fallback_check: overflowCheck,
            unbiased_paired_bootstrap: unbSummary,
            c22_paired_bootstrap_by_condition: c22Summaries,
            measured_gate_inputs: measuredInputs,
            threshold_evaluation: evaluation,
            default_parakeet_encoder_backend: EngineConfig.defaultParakeetEncoderBackend.rawValue
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(receipt).write(to: outURL, options: .atomic)

        log(
            "BENCH_ANE_SUMMARY unbiasedWERDeltaPP=\(fmtOpt(measuredInputs.unbiasedWERDeltaEstimatePP)) "
                + "ciHighPP=\(fmtOpt(measuredInputs.unbiasedWERDeltaCIHighPP)) "
                + "c22BWERDeltaPP=\(fmtOpt(measuredInputs.c22BWERDeltaEstimatePP)) "
                + "c22CIHighPP=\(fmtOpt(measuredInputs.c22BWERDeltaCIHighPP)) "
                + "warmRTFx=\(round2(aneUnbiasedRTFx))x "
                + "c22RTFx=\(round2(aneC22RTFx))x "
                + "mlxActiveDelta=\(aneActiveDeltaBytes)B "
                + "mlxPeakDelta=\(anePeakDeltaBytes)B "
                + "allPassed=\(evaluation.allPassed) failed=\(evaluation.failedChecks)"
        )

        engine.setLoadedParakeetModel(nil)
        return evaluation.allPassed
    }

    // MARK: - Helpers

    private static func makeContext(from condition: ANEManifestCondition?) -> STTContext? {
        guard let condition, !condition.hotwords.isEmpty || condition.domain_hint != nil else {
            return nil
        }
        return STTContext(
            hotwords: condition.hotwords.isEmpty ? nil : condition.hotwords,
            domainHint: condition.domain_hint,
            sessionGeneration: nil
        )
    }

    private static func scaleCIPercent(_ ci: ANEBootstrapCI?) -> ANEBootstrapCI? {
        guard let ci else { return nil }
        return ANEBootstrapCI(
            estimate: ci.estimate.map { round4($0 * 100.0) },
            ci_low: ci.ci_low.map { round4($0 * 100.0) },
            ci_high: ci.ci_high.map { round4($0 * 100.0) },
            n_resamples: ci.n_resamples,
            valid_resamples: ci.valid_resamples,
            confidence: ci.confidence,
            seed: ci.seed
        )
    }

    private static func buildPairedSummary(
        condition: String,
        mlxEval: ANEEvalReport,
        anePaired: ANEEvalReport
    ) -> ANEPairedBootstrapSummary {
        let mlxMetrics = mlxEval.conditions[condition]?.metrics
        let aneMetrics = anePaired.conditions[condition]?.metrics
        let deltas = anePaired.vs_baseline_by_condition[condition]?.deltas ?? [:]
        return ANEPairedBootstrapSummary(
            condition: condition,
            mlx_normalized_wer: mlxMetrics?.normalized_wer,
            ane_normalized_wer: aneMetrics?.normalized_wer,
            normalized_wer_delta_pp: scaleCIPercent(deltas["normalized_wer_delta"]),
            mlx_b_wer: mlxMetrics?.b_wer,
            ane_b_wer: aneMetrics?.b_wer,
            b_wer_delta_pp: scaleCIPercent(deltas["b_wer_delta"]),
            mlx_u_wer: mlxMetrics?.u_wer,
            ane_u_wer: aneMetrics?.u_wer,
            u_wer_delta_pp: deltas["u_wer_delta_pp"],
            ane_empty_audio_prompt_echo_count: aneMetrics?.empty_audio_prompt_echo_count ?? 0
        )
    }

    private static func resolveCoreMLURL(args: ParakeetANEBenchArguments, parakeetDir: URL) -> URL? {
        if let explicit = args.coreMLPath, !explicit.isEmpty {
            return URL(fileURLWithPath: explicit)
        }
        switch CoreMLParakeetEncoder.resolveArtifact(modelDirectory: parakeetDir, backend: .auto) {
        case .compiled(let url):
            return url
        case .package(let src, let dst):
            return try? CoreMLParakeetEncoder.compilePackageOnce(packageURL: src, destinationURL: dst)
        case .missing, .useMLX:
            return nil
        }
    }

    private static func resolveCachedParakeetDir() -> URL? {
        let home = NSHomeDirectory()
        let hubRoots = [
            ProcessInfo.processInfo.environment["HF_HUB_CACHE"],
            "\(home)/.cache/huggingface/hub",
            "\(home)/Library/Group Containers/live.yooz.engine.shared/Library/Caches/huggingface/hub",
            "\(home)/Library/Containers/live.yooz.engine.xpc/Data/Library/Caches/huggingface/hub",
        ].compactMap { $0 }

        for root in hubRoots {
            let snapshotsDir = URL(fileURLWithPath: root)
                .appendingPathComponent("models--mlx-community--parakeet-tdt-0.6b-v3/snapshots")
            guard let revisions = try? FileManager.default.contentsOfDirectory(atPath: snapshotsDir.path) else {
                continue
            }
            for rev in revisions.sorted() {
                let snap = snapshotsDir.appendingPathComponent(rev)
                if FileManager.default.fileExists(atPath: snap.appendingPathComponent("config.json").path),
                   FileManager.default.fileExists(atPath: snap.appendingPathComponent("model.safetensors").path) {
                    return snap
                }
            }
        }
        return nil
    }

    private static func locateEvaluatorRepo(explicitPath: String?) throws -> URL {
        var candidates: [String] = []
        if let explicitPath, !explicitPath.isEmpty { candidates.append(explicitPath) }
        if let envPath = ProcessInfo.processInfo.environment["YOOZ_BENCHMARK_DIR"], !envPath.isEmpty {
            candidates.append(envPath)
        }
        let cwd = FileManager.default.currentDirectoryPath
        candidates.append(URL(fileURLWithPath: cwd).appendingPathComponent("../yooz-benchmark").standardizedFileURL.path)
        candidates.append(URL(fileURLWithPath: cwd).appendingPathComponent("../../yooz-benchmark").standardizedFileURL.path)
        candidates.append("/Users/yahya/Documents/git/yooz/yooz-benchmark")
        candidates.append((NSHomeDirectory() as NSString).appendingPathComponent("Documents/git/yooz/yooz-benchmark"))

        for path in candidates {
            let marker = URL(fileURLWithPath: path).appendingPathComponent("benchmarks/asr_biasing/metrics.py").path
            if FileManager.default.fileExists(atPath: marker) {
                return URL(fileURLWithPath: path)
            }
        }
        throw BenchError.message("Could not locate BEN-302 evaluator repo (yooz-benchmark); pass --evaluator-repo")
    }

    private static func runBEN302Evaluator(
        repoDir: URL,
        manifestURL: URL,
        hypothesesURL: URL,
        baselineURL: URL?,
        outURL: URL
    ) throws {
        let uvPath = ["/opt/homebrew/bin/uv", "/usr/local/bin/uv", "\(NSHomeDirectory())/.local/bin/uv"]
            .first { FileManager.default.isExecutableFile(atPath: $0) }
        var args = [
            "run", "--project", repoDir.path,
            "python", "-m", "benchmarks.asr_biasing.metrics",
            "--manifest", manifestURL.path,
            "--hypotheses", hypothesesURL.path,
            "--split", "holdout",
            "--n-resamples", "1000",
            "--seed", "42",
            "--out", outURL.path,
        ]
        if let baselineURL {
            args += ["--baseline", baselineURL.path]
        }
        let res: ProcessResult
        if let uvPath {
            res = try runProcess(executable: uvPath, arguments: args)
        } else {
            res = try runProcess(executable: "/usr/bin/env", arguments: ["uv"] + args)
        }
        guard res.exitCode == 0 else {
            throw BenchError.message("BEN-302 evaluator exited \(res.exitCode): \(res.stderr)")
        }
    }

    private struct ProcessResult {
        let exitCode: Int32
        let stdout: String
        let stderr: String
    }

    private static func writeJSONL<T: Encodable>(_ items: [T], to url: URL) throws {
        let encoder = JSONEncoder()
        var lines: [String] = []
        lines.reserveCapacity(items.count)
        for item in items {
            let data = try encoder.encode(item)
            if let line = String(data: data, encoding: .utf8) {
                lines.append(line)
            }
        }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }

    private static func runProcess(
        executable: String,
        arguments: [String]
    ) throws -> ProcessResult {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        let group = DispatchGroup()
        var outData = Data()
        var errData = Data()
        group.enter()
        DispatchQueue.global(qos: .utility).async {
            outData = outPipe.fileHandleForReading.readDataToEndOfFile()
            group.leave()
        }
        group.enter()
        DispatchQueue.global(qos: .utility).async {
            errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            group.leave()
        }
        group.wait()
        proc.waitUntilExit()
        return ProcessResult(
            exitCode: proc.terminationStatus,
            stdout: String(data: outData, encoding: .utf8) ?? "",
            stderr: String(data: errData, encoding: .utf8) ?? ""
        )
    }

    private static func resolveGitHeadSHA() -> String? {
        guard let res = try? runProcess(executable: "/usr/bin/git", arguments: ["rev-parse", "HEAD"]),
              res.exitCode == 0
        else { return nil }
        let trimmed = res.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func resolveGitDirty() -> Bool {
        guard let res = try? runProcess(
            executable: "/usr/bin/git",
            arguments: ["status", "--porcelain", "--untracked-files=normal"]
        ), res.exitCode == 0 else {
            return true
        }
        return !res.stdout.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private static func sysctlString(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return nil }
        return String(cString: buf)
    }

    private static func sysctlUInt64(_ name: String) -> UInt64? {
        var value: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return nil }
        return value
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0 + Double(d.components.attoseconds) / 1e15
    }

    private static func round2(_ v: Double) -> Double {
        (v * 100.0).rounded() / 100.0
    }

    private static func round4(_ v: Double) -> Double {
        (v * 10_000.0).rounded() / 10_000.0
    }

    private static func fmtOpt(_ v: Double?) -> String {
        guard let v else { return "nil" }
        return String(format: "%.4f", v)
    }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data((message + "\n").utf8))
    }

    private enum BenchError: Error, CustomStringConvertible {
        case message(String)
        var description: String {
            switch self {
            case .message(let text): return text
            }
        }
    }
}
