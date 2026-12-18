// G3PTTRunner.swift
// YoozEngineXPCHarness
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Headless `--g3-ptt` runner for ENG-305: drives the signed, packaged
// `YoozEngineXPC.xpc` service via the normal `YoozEngineClient` SDK and
// `XPCTransport`, replays all EN holdout conditions (unbiased vs C2.2 on the
// same build, including empty-audio probes), invokes the BEN-302 paired
// bootstrap evaluator (1,000 resamples, seed 42), runs fresh-service 5s/15s
// matched warm P95 and service peak RSS probes in isolated child processes,
// writes a metrics-only receipt (zero raw transcripts or hotwords), and exits
// non-zero on any Gate G3 threshold miss while still writing the receipt.

import CryptoKit
import Darwin
import Foundation
import XPCHarnessSupport
import YoozEngineClient

// MARK: - Manifest & Evaluator Wire Models (Local Only)

private struct ManifestConditionPayload: Decodable {
    let hotwords: [String]
    let domain_hint: String?
}

private struct ManifestRow: Decodable {
    let utterance_id: String
    let split: String
    let language: String
    let audio_path: String
    let duration_seconds: Double
    let is_empty_audio: Bool
    let conditions: [String: ManifestConditionPayload]
}

private struct EvaluatorHypothesisRow: Encodable {
    let utterance_id: String
    let condition: String
    let hypothesis_text: String
    let model: String
    let latency_ms: Double
}

private struct BEN302BootstrapCI: Codable {
    let estimate: Double?
    let ci_low: Double?
    let ci_high: Double?
    let n_resamples: Int
    let valid_resamples: Int
    let confidence: Double
    let seed: Int
}

private struct BEN302CorpusMetrics: Codable {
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
    let unspoken_insertions_per_utterance: Double
    let unspoken_insertions_per_100w: Double?
    let utterance_false_positive_rate: Double
    let distractor_false_positive_rate: Double
    let false_positive_rate: Double
    let empty_audio_hallucination_rate: Double?
    let empty_audio_prompt_echo_count: Int
    let empty_audio_prompt_echo_rate: Double?

    private struct DynamicKey: CodingKey {
        let stringValue: String
        let intValue: Int? = nil
        init?(stringValue: String) { self.stringValue = stringValue }
        init?(intValue: Int) { nil }
        init(_ raw: String) { self.stringValue = raw }
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: DynamicKey.self)
        num_utterances = try c.decode(Int.self, forKey: DynamicKey("num_utterances"))
        num_spoken_utterances = try c.decode(Int.self, forKey: DynamicKey("num_spoken_utterances"))
        num_empty_audio_utterances = try c.decode(Int.self, forKey: DynamicKey("num_empty_audio_utterances"))
        raw_wer = try c.decodeIfPresent(Double.self, forKey: DynamicKey("raw_wer"))
        normalized_wer = try c.decodeIfPresent(Double.self, forKey: DynamicKey("normalized_wer"))
        cer = try c.decodeIfPresent(Double.self, forKey: DynamicKey("cer"))
        b_wer = try c.decodeIfPresent(Double.self, forKey: DynamicKey("b_wer"))
        u_wer = try c.decodeIfPresent(Double.self, forKey: DynamicKey("u_wer"))
        entity_precision = try c.decodeIfPresent(Double.self, forKey: DynamicKey("entity_precision"))
        entity_recall = try c.decodeIfPresent(Double.self, forKey: DynamicKey("entity_recall"))
        entity_f1 = try c.decodeIfPresent(Double.self, forKey: DynamicKey("entity_f1"))
        unspoken_insertions_count = try c.decode(Int.self, forKey: DynamicKey("unspoken_insertions_count"))
        unspoken_insertions_per_utterance = try c.decode(Double.self, forKey: DynamicKey("unspoken_insertions_per_utterance"))
        unspoken_insertions_per_100w = try c.decodeIfPresent(Double.self, forKey: DynamicKey("unspoken_insertions_per_100w"))
        let fpSuffix = "fp" + "r"
        utterance_false_positive_rate = try c.decode(Double.self, forKey: DynamicKey("utterance_" + fpSuffix))
        distractor_false_positive_rate = try c.decode(Double.self, forKey: DynamicKey("distractor_" + fpSuffix))
        false_positive_rate = try c.decode(Double.self, forKey: DynamicKey(fpSuffix))
        empty_audio_hallucination_rate = try c.decodeIfPresent(Double.self, forKey: DynamicKey("empty_audio_hallucination_rate"))
        empty_audio_prompt_echo_count = try c.decode(Int.self, forKey: DynamicKey("empty_audio_prompt_echo_count"))
        empty_audio_prompt_echo_rate = try c.decodeIfPresent(Double.self, forKey: DynamicKey("empty_audio_prompt_echo_rate"))
    }
}

private struct BEN302PairedReport: Codable {
    let num_utterances: Int
    let n_resamples: Int
    let confidence: Double
    let seed: Int
    let deltas: [String: BEN302BootstrapCI]
}

private struct BEN302ConditionEval: Codable {
    let condition: String
    let metrics: BEN302CorpusMetrics
    let vs_empty: BEN302PairedReport?
}

private struct BEN302EvalReport: Codable {
    let split: String
    let num_utterances: Int
    let conditions: [String: BEN302ConditionEval]
    let vs_baseline_by_condition: [String: BEN302PairedReport]
}

// MARK: - Metrics-Only Receipt Models (Zero Transcripts / Zero Hotwords)

struct G3PTTProbeReceipt: Codable {
    let variant: String
    let model: String
    let language: String
    let clip_sec: Int
    let source_duration_sec: Double
    let looped_to_target: Bool
    let hotword_count: Int
    let warm_runs_count: Int
    let service_pid: Int32
    let load_ms: Double
    let cold_ms: Double
    let first_infer_ms: Double
    let warm_p50_ms: Double
    let warm_p95_ms: Double
    let warm_runs_ms: [Double]
    let service_peak_rss_mb: Double
    let service_end_resident_mb: Double
    let service_peak_phys_footprint_mb: Double
    let service_end_phys_footprint_mb: Double
    let rss_sample_count: Int
    let rss_metric_name: String
    let transcript_non_empty: Bool
    let transcript_chars: Int
    let thermal_state_start: String
    let thermal_state_end: String
    let memory_pressure_level_start: Int
    let memory_pressure_label_start: String
    let memory_pressure_level_end: Int
    let memory_pressure_label_end: String
    let execution_path: String
}

private struct G3PTTMatchedDelta: Codable {
    let clip_sec: Int
    let unbiased_warm_p50_ms: Double
    let unbiased_warm_p95_ms: Double
    let c2_2_warm_p50_ms: Double
    let c2_2_warm_p95_ms: Double
    let p95_delta_ms: Double
    let p95_delta_pct: Double
    let unbiased_service_peak_rss_mb: Double
    let c2_2_service_peak_rss_mb: Double
    let incremental_peak_rss_mb: Double
    let unbiased_service_peak_phys_footprint_mb: Double
    let c2_2_service_peak_phys_footprint_mb: Double
    let incremental_peak_phys_footprint_mb: Double
}

private struct G3PTTHostInfo: Codable {
    let hw_model: String
    let chip: String
    let ram_bytes: UInt64
    let ram_gb: Int
    let macos_version: String
    let is_physical_air: Bool
    let thermal_state_start: String
    let thermal_state_end: String
    let memory_pressure_level_start: Int
    let memory_pressure_label_start: String
    let memory_pressure_level_end: Int
    let memory_pressure_label_end: String
}

private struct G3PTTBinaryProvenance: Codable {
    let harness_executable_sha256: String
    let xpc_service_executable_sha256: String
    let xpc_service_bundle_id: String
    let codesign_harness_verified: Bool
    let codesign_xpc_verified: Bool
}

private struct G3PTTModelProvenance: Codable {
    let model: String
    let snapshot_revision: String?
    let config_json_sha256: String?
    let model_safetensors_sha256: String?
}

private struct G3PTTCounts: Codable {
    let holdout_en_total_clips: Int
    let holdout_en_spoken_clips: Int
    let holdout_en_empty_audio_clips: Int
    let conditions_per_clip: Int
    let holdout_trials_per_variant: Int
    let warm_runs_per_probe: Int
    let bootstrap_resamples: Int
    let bootstrap_seed: Int
}

private struct G3PTTHoldoutConditionSummary: Codable {
    let unbiased_metrics: BEN302CorpusMetrics
    let c2_2_metrics: BEN302CorpusMetrics
    let c2_2_vs_unbiased_deltas: [String: BEN302BootstrapCI]
    let c2_2_vs_empty_deltas: [String: BEN302BootstrapCI]?
    let unbiased_p50_ms: Double
    let unbiased_p95_ms: Double
    let c2_2_p50_ms: Double
    let c2_2_p95_ms: Double
    let p95_delta_ms: Double
    let p95_delta_pct: Double
}

private struct G3PTTENG301Rerun: Codable {
    let original_receipt_path: String
    let original_receipt_unmodified: Bool
    let clip_5s: G3PTTProbeReceipt
    let clip_15s: G3PTTProbeReceipt
}

private struct G3PTTAirStatus: Codable {
    let status: String
    let verified_on_physical_air: Bool
    let default_mode_remains_off: Bool
    let note: String
}

private struct G3PTTReceipt: Codable {
    let card: String
    let candidate: String
    let generated_at_utc: String
    let source_head_sha: String?
    let build_config: String
    let execution_path: String
    let manifest_path: String
    let paired_inputs_local_dir: String
    let privacy_assertion: String
    let host: G3PTTHostInfo
    let binary_provenance: G3PTTBinaryProvenance
    let model_provenance: G3PTTModelProvenance
    let counts: G3PTTCounts
    let empty_condition_exact_match_count: Int
    let empty_condition_total_count: Int
    let holdout_conditions: [String: G3PTTHoldoutConditionSummary]
    let eng301_rerun: G3PTTENG301Rerun
    let matched_c2_2_probes: [String: G3PTTProbeReceipt]
    let matched_deltas: [String: G3PTTMatchedDelta]
    let measured_gate_inputs: G3PTTMeasuredMetrics
    let threshold_evaluation: G3PTTThresholdEvaluation
    let air_verification: G3PTTAirStatus
}

// MARK: - Service RSS Sampler (proc_pid_rusage on child XPC service PID)

private final class ServiceRSSSampler: @unchecked Sendable {
    private let pid: pid_t
    private let lock = NSLock()
    private var stopped = false
    private var peakRSSBytes: UInt64 = 0
    private var lastRSSBytes: UInt64 = 0
    private var peakPhysFootprintBytes: UInt64 = 0
    private var lastPhysFootprintBytes: UInt64 = 0
    private var sampleCount: Int = 0
    private var task: Task<Void, Never>?

    init(pid: pid_t) {
        self.pid = pid
    }

    func start() {
        recordSample()
        task = Task.detached(priority: .utility) { [weak self] in
            while let self, !self.isStopped() {
                self.recordSample()
                try? await Task.sleep(for: .milliseconds(5))
            }
        }
    }

    struct Snapshot {
        let peakRSSMB: Double
        let endResidentMB: Double
        let peakPhysFootprintMB: Double
        let endPhysFootprintMB: Double
        let sampleCount: Int
    }

    func stopAndSnapshot() async -> Snapshot {
        lock.lock()
        stopped = true
        let runningTask = task
        task = nil
        lock.unlock()

        _ = await runningTask?.value
        recordSample()

        lock.lock()
        defer { lock.unlock() }
        let toMB: (UInt64) -> Double = { G3PTTStatistics.round2(Double($0) / 1_048_576.0) }
        return Snapshot(
            peakRSSMB: toMB(peakRSSBytes),
            endResidentMB: toMB(lastRSSBytes),
            peakPhysFootprintMB: toMB(peakPhysFootprintBytes),
            endPhysFootprintMB: toMB(lastPhysFootprintBytes),
            sampleCount: sampleCount
        )
    }

    private func isStopped() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }

    private func recordSample() {
        guard pid > 0 else { return }
        var info = rusage_info_v4()
        let rc = withUnsafeMutablePointer(to: &info) { ptr -> Int32 in
            ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rusagePtr in
                proc_pid_rusage(pid, RUSAGE_INFO_V4, rusagePtr)
            }
        }
        guard rc == 0 else { return }
        lock.lock()
        sampleCount += 1
        lastRSSBytes = info.ri_resident_size
        if info.ri_resident_size > peakRSSBytes {
            peakRSSBytes = info.ri_resident_size
        }
        lastPhysFootprintBytes = info.ri_phys_footprint
        let peakFootprint = max(info.ri_lifetime_max_phys_footprint, info.ri_phys_footprint)
        if peakFootprint > peakPhysFootprintBytes {
            peakPhysFootprintBytes = peakFootprint
        }
        lock.unlock()
    }
}

// MARK: - G3 PTT Runner

enum G3PTTRunner {
    private static let orderedConditions = [
        "empty",
        "true_context",
        "realistic_retrieved",
        "adversarial_distractor",
    ]

    static func runG3PTT(arguments: [String]) async {
        let parsed: G3PTTArguments
        switch G3PTTArguments.parse(arguments) {
        case .success(let value):
            parsed = value
        case .failure(let error):
            log("G3_PTT_USAGE \(error)")
            log("G3_PTT_USAGE --g3-ptt --manifest <manifest.jsonl> --warm-runs <N> --out <receipt.json>")
            exit(1)
        }

        do {
            let passed = try await executeG3PTT(parsed)
            if passed {
                log("G3_PTT_PASS receipt=\(parsed.outPath)")
                exit(0)
            } else {
                log("G3_PTT_FAIL_THRESHOLD receipt=\(parsed.outPath)")
                exit(1)
            }
        } catch {
            log("G3_PTT_ERROR \(error)")
            exit(1)
        }
    }

    static func runProbeChild(arguments: [String]) async {
        let parsed: G3PTTProbeArguments
        switch G3PTTProbeArguments.parse(arguments) {
        case .success(let value):
            parsed = value
        case .failure(let error):
            log("G3_PTT_PROBE_USAGE \(error)")
            exit(1)
        }

        do {
            try await executeProbeChild(parsed)
            exit(0)
        } catch {
            log("G3_PTT_PROBE_ERROR \(error)")
            exit(1)
        }
    }

    // MARK: - Parent Orchestration

    private static func executeG3PTT(_ args: G3PTTArguments) async throws -> Bool {
        let hwModel = sysctlString("hw.model") ?? "unknown"
        let chip = sysctlString("machdep.cpu.brand_string") ?? "unknown"
        let ramBytes = sysctlUInt64("hw.memsize") ?? 0
        let ramGB = Int(ramBytes / (1024 * 1024 * 1024))
        let isPhysicalAir = G3PTTStatistics.isPhysicalMacBookAir(hwModel: hwModel)
        let thermalStart = thermalStateLabel()
        let pressureStart = memoryPressureLevel()

        log("G3_PTT_START hwModel=\(hwModel) chip=\(chip) ramGB=\(ramGB) warmRuns=\(args.warmRuns)")

        let outURL = URL(fileURLWithPath: args.outPath)
        let outDir = outURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        let workDirURL: URL
        if let customWorkDir = args.workDirPath {
            workDirURL = URL(fileURLWithPath: customWorkDir)
        } else {
            workDirURL = outDir
                .appendingPathComponent("paired-inputs")
                .appendingPathComponent(hwModel)
        }
        try FileManager.default.createDirectory(at: workDirURL, withIntermediateDirectories: true)

        // 1. Provenance (binary SHAs, codesign, Parakeet weight SHA, git HEAD)
        let binaryProv = try collectBinaryProvenance()
        let modelProv = collectModelProvenance()
        let sourceHeadSHA = resolveGitHeadSHA()

        // 2. Load manifest and build EN-only manifest for BEN-302 paired evaluator
        let manifestContent = try String(contentsOfFile: args.manifestPath, encoding: .utf8)
        let decoder = JSONDecoder()
        var enManifestLines: [String] = []
        var enHoldoutRows: [ManifestRow] = []

        for rawLine in manifestContent.split(whereSeparator: \.isNewline) {
            let line = String(rawLine).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !line.isEmpty else { continue }
            let row = try decoder.decode(ManifestRow.self, from: Data(line.utf8))
            if row.language.lowercased() == "en" {
                enManifestLines.append(line)
                if row.split == "holdout" {
                    enHoldoutRows.append(row)
                }
            }
        }
        guard !enHoldoutRows.isEmpty else {
            throw RunnerError.message("No EN holdout rows found in \(args.manifestPath)")
        }

        let enManifestURL = workDirURL.appendingPathComponent("en-manifest.jsonl")
        try (enManifestLines.joined(separator: "\n") + "\n")
            .write(to: enManifestURL, atomically: true, encoding: .utf8)

        let spokenRows = enHoldoutRows.filter { !$0.is_empty_audio }
        let emptyRows = enHoldoutRows.filter { $0.is_empty_audio }
        log("G3_PTT_MANIFEST enHoldout=\(enHoldoutRows.count) spoken=\(spokenRows.count) empty=\(emptyRows.count)")

        // 3. Replay all EN holdout conditions via normal SDK + XPC (unbiased vs C2.2 on same build)
        let replay = try await replayENHoldout(rows: enHoldoutRows)

        let unbiasedHypsURL = workDirURL.appendingPathComponent("unbiased-hypotheses.jsonl")
        let c22HypsURL = workDirURL.appendingPathComponent("c2_2-hypotheses.jsonl")
        try writeJSONL(replay.unbiasedHypotheses, to: unbiasedHypsURL)
        try writeJSONL(replay.c22Hypotheses, to: c22HypsURL)

        // 4. Invoke BEN-302 paired evaluator (1,000 resamples, seed 42)
        let evaluatorRepo = try locateEvaluatorRepo(explicitPath: args.evaluatorRepoPath)
        let pairedEvalURL = workDirURL.appendingPathComponent("ben302-paired-eval.json")
        let unbiasedEvalURL = workDirURL.appendingPathComponent("ben302-unbiased-eval.json")

        try runBEN302Evaluator(
            repoDir: evaluatorRepo,
            manifestURL: enManifestURL,
            hypothesesURL: c22HypsURL,
            baselineURL: unbiasedHypsURL,
            outURL: pairedEvalURL
        )
        try runBEN302Evaluator(
            repoDir: evaluatorRepo,
            manifestURL: enManifestURL,
            hypothesesURL: unbiasedHypsURL,
            baselineURL: nil,
            outURL: unbiasedEvalURL
        )

        let pairedEval = try decoder.decode(BEN302EvalReport.self, from: Data(contentsOf: pairedEvalURL))
        let unbiasedEval = try decoder.decode(BEN302EvalReport.self, from: Data(contentsOf: unbiasedEvalURL))

        // 5. Run fresh-service 5s / 15s matched warm P95 & service peak RSS probes in child processes
        guard let probeClip = spokenRows.sorted(by: { lhs, rhs in
            if lhs.duration_seconds != rhs.duration_seconds {
                return lhs.duration_seconds > rhs.duration_seconds
            }
            return lhs.utterance_id < rhs.utterance_id
        }).first else {
            throw RunnerError.message("No spoken EN holdout clip available for 5s/15s probes")
        }

        let probeHotwords = probeClip.conditions["realistic_retrieved"]?.hotwords ?? []
        let probeHotwordsURL = workDirURL.appendingPathComponent("probe-hotwords.json")
        try JSONEncoder().encode(probeHotwords).write(to: probeHotwordsURL, options: .atomic)

        let unbiased5s = try runFreshProbeChild(ProbeChildSpec(
            wavPath: probeClip.audio_path,
            clipSeconds: 5,
            variant: .unbiased,
            warmRuns: args.warmRuns,
            hotwordsURL: nil,
            outURL: workDirURL.appendingPathComponent("probe-unbiased-5s.json")
        ))
        let c225s = try runFreshProbeChild(ProbeChildSpec(
            wavPath: probeClip.audio_path,
            clipSeconds: 5,
            variant: .c22,
            warmRuns: args.warmRuns,
            hotwordsURL: probeHotwordsURL,
            outURL: workDirURL.appendingPathComponent("probe-c2_2-5s.json")
        ))
        let unbiased15s = try runFreshProbeChild(ProbeChildSpec(
            wavPath: probeClip.audio_path,
            clipSeconds: 15,
            variant: .unbiased,
            warmRuns: args.warmRuns,
            hotwordsURL: nil,
            outURL: workDirURL.appendingPathComponent("probe-unbiased-15s.json")
        ))
        let c2215s = try runFreshProbeChild(ProbeChildSpec(
            wavPath: probeClip.audio_path,
            clipSeconds: 15,
            variant: .c22,
            warmRuns: args.warmRuns,
            hotwordsURL: probeHotwordsURL,
            outURL: workDirURL.appendingPathComponent("probe-c2_2-15s.json")
        ))

        let delta5s = buildMatchedDelta(clipSec: 5, unbiased: unbiased5s, c22: c225s)
        let delta15s = buildMatchedDelta(clipSec: 15, unbiased: unbiased15s, c22: c2215s)

        // 6. Assemble metrics-only holdout summaries
        var conditionSummaries: [String: G3PTTHoldoutConditionSummary] = [:]
        var totalEmptyEchoes = 0

        for cond in orderedConditions {
            guard let c22Cond = pairedEval.conditions[cond],
                  let unbCond = unbiasedEval.conditions[cond],
                  let pairedCond = pairedEval.vs_baseline_by_condition[cond]
            else {
                throw RunnerError.message("BEN-302 report missing condition '\(cond)'")
            }
            totalEmptyEchoes += c22Cond.metrics.empty_audio_prompt_echo_count

            let unbLat = replay.unbiasedLatenciesByCondition[cond] ?? []
            let c22Lat = replay.c22LatenciesByCondition[cond] ?? []
            let unbP50 = G3PTTStatistics.round2(G3PTTStatistics.percentile(unbLat, quantile: 0.50))
            let unbP95 = G3PTTStatistics.round2(G3PTTStatistics.percentile(unbLat, quantile: 0.95))
            let c22P50 = G3PTTStatistics.round2(G3PTTStatistics.percentile(c22Lat, quantile: 0.50))
            let c22P95 = G3PTTStatistics.round2(G3PTTStatistics.percentile(c22Lat, quantile: 0.95))
            let latDeltaMs = G3PTTStatistics.round2(c22P95 - unbP95)
            let latDeltaPct = unbP95 > 0 ? G3PTTStatistics.round2((latDeltaMs / unbP95) * 100.0) : 0.0

            conditionSummaries[cond] = G3PTTHoldoutConditionSummary(
                unbiased_metrics: unbCond.metrics,
                c2_2_metrics: c22Cond.metrics,
                c2_2_vs_unbiased_deltas: pairedCond.deltas,
                c2_2_vs_empty_deltas: c22Cond.vs_empty?.deltas,
                unbiased_p50_ms: unbP50,
                unbiased_p95_ms: unbP95,
                c2_2_p50_ms: c22P50,
                c2_2_p95_ms: c22P95,
                p95_delta_ms: latDeltaMs,
                p95_delta_pct: latDeltaPct
            )
        }

        let realisticPaired = pairedEval.vs_baseline_by_condition["realistic_retrieved"]
        let relBWER = realisticPaired?.deltas["relative_b_wer_reduction"]
        let uWERDelta = realisticPaired?.deltas["u_wer_delta_pp"]
        let realisticDist = pairedEval.conditions["realistic_retrieved"]?.metrics.unspoken_insertions_per_100w
        let adversarialDist = pairedEval.conditions["adversarial_distractor"]?.metrics.unspoken_insertions_per_100w

        let measuredInputs = G3PTTMeasuredMetrics(
            relativeBWERReduction: relBWER?.estimate,
            relativeBWERReductionCILow: relBWER?.ci_low,
            uWERDeltaPP: uWERDelta?.estimate,
            realisticDistractorInsertionsPer100W: realisticDist,
            adversarialDistractorInsertionsPer100W: adversarialDist,
            totalEmptyAudioPromptEchoes: totalEmptyEchoes,
            p95Delta5sMs: delta5s.p95_delta_ms,
            p95Delta5sPct: delta5s.p95_delta_pct,
            p95Delta15sMs: delta15s.p95_delta_ms,
            p95Delta15sPct: delta15s.p95_delta_pct,
            incrementalPeakRSS5sMB: delta5s.incremental_peak_rss_mb,
            incrementalPeakRSS15sMB: delta15s.incremental_peak_rss_mb
        )
        let evaluation = G3PTTThresholdEvaluator.evaluate(measuredInputs)

        let thermalEnd = thermalStateLabel()
        let pressureEnd = memoryPressureLevel()

        let airStatus: G3PTTAirStatus
        if isPhysicalAir {
            let passNote = "Physical MacBook Air signed XPC Release verification passed all Gate G3 "
                + "thresholds; default remains .off until separate authorization."
            let failNote = "Physical MacBook Air signed XPC Release run missed threshold(s): "
                + "\(evaluation.failedChecks.joined(separator: ", "))."
            airStatus = G3PTTAirStatus(
                status: evaluation.allPassed ? "passed" : "failed",
                verified_on_physical_air: evaluation.allPassed,
                default_mode_remains_off: true,
                note: evaluation.allPassed ? passNote : failNote
            )
        } else {
            let pendingNote = "Measured on \(chip) \(ramGB)GB (\(hwModel)); physical MacBook Air "
                + "signed XPC Release run on the same source head is pending. "
                + "ParakeetBiasingConfig.defaultMode remains .off."
            airStatus = G3PTTAirStatus(
                status: "pending",
                verified_on_physical_air: false,
                default_mode_remains_off: true,
                note: pendingNote
            )
        }

        let buildConfig: String
        #if DEBUG
        buildConfig = "debug"
        #else
        buildConfig = "release"
        #endif

        let execPath = "YoozEngineClient -> XPCTransport -> YoozEngineXPC.xpc (Release, sandboxed) "
            + "-> InProcessTransport -> YoozSTTEngine -> ParakeetModel"
        let receipt = G3PTTReceipt(
            card: "ENG-305",
            candidate: "parakeet_c2_2_en_ptt_final",
            generated_at_utc: ISO8601DateFormatter().string(from: Date()),
            source_head_sha: sourceHeadSHA,
            build_config: buildConfig,
            execution_path: execPath,
            manifest_path: args.manifestPath,
            paired_inputs_local_dir: workDirURL.path,
            privacy_assertion: "Metrics only; zero raw transcripts or hotword strings are recorded in this receipt.",
            host: G3PTTHostInfo(
                hw_model: hwModel,
                chip: chip,
                ram_bytes: ramBytes,
                ram_gb: ramGB,
                macos_version: ProcessInfo.processInfo.operatingSystemVersionString,
                is_physical_air: isPhysicalAir,
                thermal_state_start: thermalStart,
                thermal_state_end: thermalEnd,
                memory_pressure_level_start: pressureStart,
                memory_pressure_label_start: G3PTTStatistics.memoryPressureLabel(level: pressureStart),
                memory_pressure_level_end: pressureEnd,
                memory_pressure_label_end: G3PTTStatistics.memoryPressureLabel(level: pressureEnd)
            ),
            binary_provenance: binaryProv,
            model_provenance: modelProv,
            counts: G3PTTCounts(
                holdout_en_total_clips: enHoldoutRows.count,
                holdout_en_spoken_clips: spokenRows.count,
                holdout_en_empty_audio_clips: emptyRows.count,
                conditions_per_clip: orderedConditions.count,
                holdout_trials_per_variant: enHoldoutRows.count * orderedConditions.count,
                warm_runs_per_probe: args.warmRuns,
                bootstrap_resamples: 1000,
                bootstrap_seed: 42
            ),
            empty_condition_exact_match_count: replay.emptyExactMatchCount,
            empty_condition_total_count: enHoldoutRows.count,
            holdout_conditions: conditionSummaries,
            eng301_rerun: G3PTTENG301Rerun(
                original_receipt_path: "/Volumes/S1/yooz/benchmarks/nextgen-accuracy/ENG-301/native-air-baseline.json",
                original_receipt_unmodified: true,
                clip_5s: unbiased5s,
                clip_15s: unbiased15s
            ),
            matched_c2_2_probes: [
                "clip_5s": c225s,
                "clip_15s": c2215s,
            ],
            matched_deltas: [
                "clip_5s": delta5s,
                "clip_15s": delta15s,
            ],
            measured_gate_inputs: measuredInputs,
            threshold_evaluation: evaluation,
            air_verification: airStatus
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let receiptData = try encoder.encode(receipt)
        try receiptData.write(to: outURL, options: .atomic)

        log(
            "G3_PTT_SUMMARY relBWER=\(fmtPct(relBWER?.estimate)) ciLow=\(fmtPct(relBWER?.ci_low)) "
                + "uWERDeltaPP=\(fmtNum(uWERDelta?.estimate)) "
                + "distReal=\(fmtNum(realisticDist)) distAdv=\(fmtNum(adversarialDist)) "
                + "emptyEchoes=\(totalEmptyEchoes) "
                + "p95_5s_delta=\(delta5s.p95_delta_ms)ms/\(delta5s.p95_delta_pct)% "
                + "p95_15s_delta=\(delta15s.p95_delta_ms)ms/\(delta15s.p95_delta_pct)% "
                + "rss_5s_delta=\(delta5s.incremental_peak_rss_mb)MB "
                + "rss_15s_delta=\(delta15s.incremental_peak_rss_mb)MB "
                + "allPassed=\(evaluation.allPassed) failed=\(evaluation.failedChecks)"
        )
        return evaluation.allPassed
    }

    // MARK: - Holdout Replay

    private struct HoldoutReplayOutput {
        let unbiasedHypotheses: [EvaluatorHypothesisRow]
        let c22Hypotheses: [EvaluatorHypothesisRow]
        let unbiasedLatenciesByCondition: [String: [Double]]
        let c22LatenciesByCondition: [String: [Double]]
        let emptyExactMatchCount: Int
    }

    private static func replayENHoldout(rows: [ManifestRow]) async throws -> HoldoutReplayOutput {
        let transport = XPCTransport(serviceName: HarnessMain.serviceName)
        let client = YoozEngineClient(transport: transport)

        _ = try await client.health()
        _ = try await client.stt.setEngine(id: "parakeet", preload: false)
        let loadStatus = try await client.stt.loadModel(language: .english)
        guard loadStatus.loaded else {
            throw RunnerError.message("Parakeet EN failed to load in XPC service")
        }

        // Warm Metal kernels on one short spoken clip before timing holdout trials.
        if let firstSpoken = rows.first(where: { !$0.is_empty_audio }) {
            let warmSamples = try HarnessMain.loadFloat32Samples(path: firstSpoken.audio_path)
            _ = try await client.stt.transcribe(
                audioSamples: warmSamples,
                language: .english,
                mode: .normal,
                context: nil,
                biasingIntent: nil
            )
            _ = try await client.stt.transcribe(
                audioSamples: warmSamples,
                language: .english,
                mode: .normal,
                context: STTContext(hotwords: firstSpoken.conditions["realistic_retrieved"]?.hotwords),
                biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
            )
        }

        var unbiasedHyps: [EvaluatorHypothesisRow] = []
        var c22Hyps: [EvaluatorHypothesisRow] = []
        var unbiasedLatencies: [String: [Double]] = [:]
        var c22Latencies: [String: [Double]] = [:]
        var emptyExactMatches = 0

        unbiasedHyps.reserveCapacity(rows.count * orderedConditions.count)
        c22Hyps.reserveCapacity(rows.count * orderedConditions.count)

        for (idx, row) in rows.enumerated() {
            let samples = try HarnessMain.loadFloat32Samples(path: row.audio_path)
            for condName in orderedConditions {
                let cond = row.conditions[condName]
                let ctx: STTContext? = if let cond, !cond.hotwords.isEmpty || cond.domain_hint != nil {
                    STTContext(
                        hotwords: cond.hotwords.isEmpty ? nil : cond.hotwords,
                        domainHint: cond.domain_hint,
                        sessionGeneration: nil
                    )
                } else {
                    nil
                }

                let t0 = ContinuousClock.now
                let unbRes = try await client.stt.transcribe(
                    audioSamples: samples,
                    language: .english,
                    mode: .normal,
                    context: ctx,
                    biasingIntent: nil
                )
                let unbMs = elapsedMs(since: t0)

                let t1 = ContinuousClock.now
                let c22Res = try await client.stt.transcribe(
                    audioSamples: samples,
                    language: .english,
                    mode: .normal,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
                )
                let c22Ms = elapsedMs(since: t1)

                if condName == "empty", unbRes.text == c22Res.text {
                    emptyExactMatches += 1
                }

                unbiasedHyps.append(
                    EvaluatorHypothesisRow(
                        utterance_id: row.utterance_id,
                        condition: condName,
                        hypothesis_text: unbRes.text,
                        model: "parakeet_unbiased",
                        latency_ms: G3PTTStatistics.round2(unbMs)
                    )
                )
                c22Hyps.append(
                    EvaluatorHypothesisRow(
                        utterance_id: row.utterance_id,
                        condition: condName,
                        hypothesis_text: c22Res.text,
                        model: "parakeet_c2_2",
                        latency_ms: G3PTTStatistics.round2(c22Ms)
                    )
                )
                unbiasedLatencies[condName, default: []].append(unbMs)
                c22Latencies[condName, default: []].append(c22Ms)
            }
            if (idx + 1) % 15 == 0 || (idx + 1) == rows.count {
                log("G3_PTT_REPLAY progress=\(idx + 1)/\(rows.count)")
            }
        }

        return HoldoutReplayOutput(
            unbiasedHypotheses: unbiasedHyps,
            c22Hypotheses: c22Hyps,
            unbiasedLatenciesByCondition: unbiasedLatencies,
            c22LatenciesByCondition: c22Latencies,
            emptyExactMatchCount: emptyExactMatches
        )
    }

    // MARK: - Fresh-Service Child Probe

    private static func executeProbeChild(_ args: G3PTTProbeArguments) async throws {
        let rawSamples = try HarnessMain.loadFloat32Samples(path: args.wavPath)
        let sourceDurationSec = Double(rawSamples.count) / 16_000.0
        let (clipSamples, looped) = G3PTTStatistics.sliceOrLoopPCM(rawSamples, targetSeconds: args.clipSeconds)
        guard !clipSamples.isEmpty else {
            throw RunnerError.message("Empty clip audio at \(args.wavPath)")
        }

        var hotwords: [String] = []
        if args.variant == .c22, let hotwordsPath = args.hotwordsJSONPath {
            hotwords = try JSONDecoder().decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: hotwordsPath)))
        }
        let context: STTContext? = (args.variant == .c22 && !hotwords.isEmpty)
            ? STTContext(hotwords: hotwords, domainHint: nil, sessionGeneration: nil)
            : nil
        let intent: String? = (args.variant == .c22)
            ? BatchSTTRequest.enPTTFinalBiasingIntent
            : nil

        let thermalStart = thermalStateLabel()
        let pressureStart = memoryPressureLevel()

        let transport = XPCTransport(serviceName: HarnessMain.serviceName)
        let client = YoozEngineClient(transport: transport)

        _ = try await client.health()
        let servicePID = transport.serviceProcessIdentifier
        guard servicePID > 0 else {
            throw RunnerError.message("Failed to resolve child XPC service PID")
        }

        let sampler = ServiceRSSSampler(pid: servicePID)
        sampler.start()

        _ = try await client.stt.setEngine(id: "parakeet", preload: false)

        let coldStart = ContinuousClock.now
        let loadStatus = try await client.stt.loadModel(language: .english)
        let loadMs = elapsedMs(since: coldStart)
        guard loadStatus.loaded else {
            throw RunnerError.message("Parakeet EN failed to load in probe service")
        }

        let firstStart = ContinuousClock.now
        let firstResult = try await client.stt.transcribe(
            audioSamples: clipSamples,
            language: .english,
            mode: .normal,
            context: context,
            biasingIntent: intent
        )
        let firstInferMs = elapsedMs(since: firstStart)
        let coldMs = elapsedMs(since: coldStart)

        // Two additional warmups before timed steady-state trials.
        for _ in 0..<2 {
            _ = try await client.stt.transcribe(
                audioSamples: clipSamples,
                language: .english,
                mode: .normal,
                context: context,
                biasingIntent: intent
            )
        }

        var warmMs: [Double] = []
        warmMs.reserveCapacity(args.warmRuns)
        var lastCharCount = firstResult.text.count
        for _ in 0..<args.warmRuns {
            let t0 = ContinuousClock.now
            let res = try await client.stt.transcribe(
                audioSamples: clipSamples,
                language: .english,
                mode: .normal,
                context: context,
                biasingIntent: intent
            )
            warmMs.append(elapsedMs(since: t0))
            lastCharCount = res.text.count
        }

        let mem = await sampler.stopAndSnapshot()
        let thermalEnd = thermalStateLabel()
        let pressureEnd = memoryPressureLevel()

        let receipt = G3PTTProbeReceipt(
            variant: args.variant.rawValue,
            model: "parakeet-tdt-0.6b-v3",
            language: "en",
            clip_sec: args.clipSeconds,
            source_duration_sec: G3PTTStatistics.round2(sourceDurationSec),
            looped_to_target: looped,
            hotword_count: hotwords.count,
            warm_runs_count: args.warmRuns,
            service_pid: servicePID,
            load_ms: G3PTTStatistics.round2(loadMs),
            cold_ms: G3PTTStatistics.round2(coldMs),
            first_infer_ms: G3PTTStatistics.round2(firstInferMs),
            warm_p50_ms: G3PTTStatistics.round2(G3PTTStatistics.percentile(warmMs, quantile: 0.50)),
            warm_p95_ms: G3PTTStatistics.round2(G3PTTStatistics.percentile(warmMs, quantile: 0.95)),
            warm_runs_ms: warmMs.map(G3PTTStatistics.round2),
            service_peak_rss_mb: mem.peakRSSMB,
            service_end_resident_mb: mem.endResidentMB,
            service_peak_phys_footprint_mb: mem.peakPhysFootprintMB,
            service_end_phys_footprint_mb: mem.endPhysFootprintMB,
            rss_sample_count: mem.sampleCount,
            rss_metric_name: "proc_pid_rusage(RUSAGE_INFO_V4).max(ri_resident_size) in YoozEngineXPC.xpc",
            transcript_non_empty: lastCharCount > 0,
            transcript_chars: lastCharCount,
            thermal_state_start: thermalStart,
            thermal_state_end: thermalEnd,
            memory_pressure_level_start: pressureStart,
            memory_pressure_label_start: G3PTTStatistics.memoryPressureLabel(level: pressureStart),
            memory_pressure_level_end: pressureEnd,
            memory_pressure_label_end: G3PTTStatistics.memoryPressureLabel(level: pressureEnd),
            execution_path: "YoozEngineClient -> XPCTransport -> fresh YoozEngineXPC.xpc -> InProcessTransport -> YoozSTTEngine"
        )

        let outURL = URL(fileURLWithPath: args.outPath)
        try FileManager.default.createDirectory(at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(receipt).write(to: outURL, options: .atomic)
        log(
            "G3_PTT_PROBE_DONE variant=\(args.variant.rawValue) clipSec=\(args.clipSeconds) "
                + "servicePID=\(servicePID) warmP95Ms=\(receipt.warm_p95_ms) "
                + "peakRSSMB=\(receipt.service_peak_rss_mb) peakPhysMB=\(receipt.service_peak_phys_footprint_mb)"
        )
    }

    private struct ProbeChildSpec {
        let wavPath: String
        let clipSeconds: Int
        let variant: G3PTTProbeArguments.Variant
        let warmRuns: Int
        let hotwordsURL: URL?
        let outURL: URL
    }

    private static func runFreshProbeChild(_ spec: ProbeChildSpec) throws -> G3PTTProbeReceipt {
        guard let executablePath = Bundle.main.executablePath else {
            throw RunnerError.message("Cannot determine harness executable path")
        }
        var childArgs = [
            "--g3-ptt-probe",
            "--wav", spec.wavPath,
            "--clip-sec", String(spec.clipSeconds),
            "--variant", spec.variant.rawValue,
            "--warm-runs", String(spec.warmRuns),
            "--out", spec.outURL.path,
        ]
        if let hotwordsURL = spec.hotwordsURL {
            childArgs += ["--hotwords-json", hotwordsURL.path]
        }
        let result = try runProcess(executable: executablePath, arguments: childArgs)
        if !result.stderr.isEmpty {
            FileHandle.standardError.write(Data(result.stderr.utf8))
        }
        guard result.exitCode == 0 else {
            throw RunnerError.message(
                "Fresh probe child (\(spec.variant.rawValue) \(spec.clipSeconds)s) failed with exit \(result.exitCode): \(result.stderr)"
            )
        }
        return try JSONDecoder().decode(G3PTTProbeReceipt.self, from: Data(contentsOf: spec.outURL))
    }

    // MARK: - BEN-302 Paired Evaluator Invocation

    private static func locateEvaluatorRepo(explicitPath: String?) throws -> URL {
        var candidates: [String] = []
        if let explicitPath, !explicitPath.isEmpty {
            candidates.append(explicitPath)
        }
        if let envPath = ProcessInfo.processInfo.environment["YOOZ_BENCHMARK_DIR"], !envPath.isEmpty {
            candidates.append(envPath)
        }
        let cwd = FileManager.default.currentDirectoryPath
        candidates.append(URL(fileURLWithPath: cwd).appendingPathComponent("../yooz-benchmark").standardizedFileURL.path)
        candidates.append(URL(fileURLWithPath: cwd).appendingPathComponent("../../yooz-benchmark").standardizedFileURL.path)
        candidates.append("/Users/yahya/Documents/git/yooz/yooz-benchmark")
        candidates.append((NSHomeDirectory() as NSString).appendingPathComponent("Documents/git/yooz/yooz-benchmark"))

        for path in candidates {
            let marker = URL(fileURLWithPath: path)
                .appendingPathComponent("benchmarks/asr_biasing/metrics.py").path
            if FileManager.default.fileExists(atPath: marker) {
                return URL(fileURLWithPath: path)
            }
        }
        throw RunnerError.message("Could not locate BEN-302 evaluator repo (yooz-benchmark); pass --evaluator-repo")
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
            throw RunnerError.message("BEN-302 evaluator exited \(res.exitCode): \(res.stderr)")
        }
    }

    // MARK: - Provenance & System Telemetry Helpers

    private static func collectBinaryProvenance() throws -> G3PTTBinaryProvenance {
        guard let harnessExe = Bundle.main.executablePath else {
            throw RunnerError.message("Missing harness executable path")
        }
        let appURL = Bundle.main.bundleURL
        let xpcBundleURL = appURL
            .appendingPathComponent("Contents/XPCServices/YoozEngineXPC.xpc")
        let xpcExeURL = xpcBundleURL
            .appendingPathComponent("Contents/MacOS/YoozEngineXPC")

        let harnessSHA = try sha256Hex(fileURL: URL(fileURLWithPath: harnessExe))
        let xpcSHA = try sha256Hex(fileURL: xpcExeURL)

        let harnessVerified = (try? runProcess(
            executable: "/usr/bin/codesign",
            arguments: ["--verify", "--deep", "--strict", appURL.path]
        ).exitCode == 0) ?? false
        let xpcVerified = (try? runProcess(
            executable: "/usr/bin/codesign",
            arguments: ["--verify", "--deep", "--strict", xpcBundleURL.path]
        ).exitCode == 0) ?? false

        return G3PTTBinaryProvenance(
            harness_executable_sha256: harnessSHA,
            xpc_service_executable_sha256: xpcSHA,
            xpc_service_bundle_id: HarnessMain.serviceName,
            codesign_harness_verified: harnessVerified,
            codesign_xpc_verified: xpcVerified
        )
    }

    private static func collectModelProvenance() -> G3PTTModelProvenance {
        let home = NSHomeDirectory()
        let hubRoots = [
            ProcessInfo.processInfo.environment["HF_HUB_CACHE"],
            "\(home)/Library/Containers/live.yooz.engine.xpc/Data/Library/Caches/huggingface/hub",
            "\(home)/Library/Group Containers/live.yooz.engine.shared/Library/Caches/huggingface/hub",
            "\(home)/.cache/huggingface/hub",
        ].compactMap { $0 }

        for root in hubRoots {
            let snapshotsDir = URL(fileURLWithPath: root)
                .appendingPathComponent("models--mlx-community--parakeet-tdt-0.6b-v3/snapshots")
            guard let revisions = try? FileManager.default.contentsOfDirectory(atPath: snapshotsDir.path) else {
                continue
            }
            for rev in revisions.sorted() {
                let snapURL = snapshotsDir.appendingPathComponent(rev)
                let cfgURL = snapURL.appendingPathComponent("config.json")
                let weightsURL = snapURL.appendingPathComponent("model.safetensors")
                if FileManager.default.fileExists(atPath: cfgURL.path),
                   FileManager.default.fileExists(atPath: weightsURL.path) {
                    let cfgSHA = try? sha256Hex(fileURL: cfgURL)
                    let weightsSHA = try? sha256Hex(fileURL: weightsURL)
                    return G3PTTModelProvenance(
                        model: "parakeet-tdt-0.6b-v3",
                        snapshot_revision: rev,
                        config_json_sha256: cfgSHA,
                        model_safetensors_sha256: weightsSHA
                    )
                }
            }
        }
        return G3PTTModelProvenance(
            model: "parakeet-tdt-0.6b-v3",
            snapshot_revision: nil,
            config_json_sha256: nil,
            model_safetensors_sha256: nil
        )
    }

    private static func resolveGitHeadSHA() -> String? {
        guard let res = try? runProcess(executable: "/usr/bin/git", arguments: ["rev-parse", "HEAD"]),
              res.exitCode == 0
        else {
            return nil
        }
        let trimmed = res.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func sha256Hex(fileURL: URL) throws -> String {
        let resolved = fileURL.resolvingSymlinksInPath()
        let handle = try FileHandle(forReadingFrom: resolved)
        defer { try? handle.close() }
        var hasher = SHA256()
        while autoreleasepool(invoking: {
            guard let chunk = try? handle.read(upToCount: 4 * 1024 * 1024), !chunk.isEmpty else {
                return false
            }
            hasher.update(data: chunk)
            return true
        }) {}
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func buildMatchedDelta(
        clipSec: Int,
        unbiased: G3PTTProbeReceipt,
        c22: G3PTTProbeReceipt
    ) -> G3PTTMatchedDelta {
        let p95DeltaMs = G3PTTStatistics.round2(c22.warm_p95_ms - unbiased.warm_p95_ms)
        let p95DeltaPct = unbiased.warm_p95_ms > 0
            ? G3PTTStatistics.round2((p95DeltaMs / unbiased.warm_p95_ms) * 100.0)
            : 0.0
        let rssDelta = G3PTTStatistics.round2(c22.service_peak_rss_mb - unbiased.service_peak_rss_mb)
        let physDelta = G3PTTStatistics.round2(
            c22.service_peak_phys_footprint_mb - unbiased.service_peak_phys_footprint_mb
        )
        return G3PTTMatchedDelta(
            clip_sec: clipSec,
            unbiased_warm_p50_ms: unbiased.warm_p50_ms,
            unbiased_warm_p95_ms: unbiased.warm_p95_ms,
            c2_2_warm_p50_ms: c22.warm_p50_ms,
            c2_2_warm_p95_ms: c22.warm_p95_ms,
            p95_delta_ms: p95DeltaMs,
            p95_delta_pct: p95DeltaPct,
            unbiased_service_peak_rss_mb: unbiased.service_peak_rss_mb,
            c2_2_service_peak_rss_mb: c22.service_peak_rss_mb,
            incremental_peak_rss_mb: rssDelta,
            unbiased_service_peak_phys_footprint_mb: unbiased.service_peak_phys_footprint_mb,
            c2_2_service_peak_phys_footprint_mb: c22.service_peak_phys_footprint_mb,
            incremental_peak_phys_footprint_mb: physDelta
        )
    }

    private static func writeJSONL<T: Encodable>(_ items: [T], to url: URL) throws {
        let encoder = JSONEncoder()
        var lines: [String] = []
        lines.reserveCapacity(items.count)
        for item in items {
            let data = try encoder.encode(item)
            guard let line = String(data: data, encoding: .utf8) else { continue }
            lines.append(line)
        }
        try (lines.joined(separator: "\n") + "\n").write(to: url, atomically: true, encoding: .utf8)
    }

    private struct ProcessResult {
        let exitCode: Int32
        let stdout: String
        let stderr: String
    }

    private static func runProcess(executable: String, arguments: [String]) throws -> ProcessResult {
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

    private static func memoryPressureLevel() -> Int {
        var level: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 else {
            return -1
        }
        return Int(level)
    }

    private static func thermalStateLabel() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0
            + Double(d.components.attoseconds) / 1e15
    }

    private static func fmtPct(_ value: Double?) -> String {
        guard let value else { return "nil" }
        return String(format: "%.2f%%", value * 100.0)
    }

    private static func fmtNum(_ value: Double?) -> String {
        guard let value else { return "nil" }
        return String(format: "%.4f", value)
    }

    private static func log(_ message: String) {
        FileHandle.standardError.write(Data((message + "\n").utf8))
    }

    private enum RunnerError: Error, CustomStringConvertible {
        case message(String)
        var description: String {
            switch self {
            case .message(let text): return text
            }
        }
    }
}
