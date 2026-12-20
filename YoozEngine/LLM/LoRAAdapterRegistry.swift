// LoRAAdapterRegistry.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

#if canImport(MLXLMCommon)
import MLX
import MLXLMCommon
import MLXNN
#endif

// MARK: - Errors & CPU-Testable Manifest Validation

public enum LoRAAdapterRegistryError: Error, LocalizedError, Equatable, Sendable {
    case reservedAdapterID(String)
    case emptyAdapterID
    case unknownAdapter(String)
    case invalidConfiguration(String)
    case invalidTensorKey(String)
    case unpairedAdapterTensors(missingA: [String], missingB: [String])
    case shapeMismatch(path: String, expected: [Int], actual: [Int])
    case missingTargetLayer(String)
    case modelNotLoaded
    case incompatibleModel

    public var errorDescription: String? {
        switch self {
        case .reservedAdapterID(let id):
            return "Adapter id '\(id)' is reserved"
        case .emptyAdapterID:
            return "Adapter id must not be empty"
        case .unknownAdapter(let id):
            return "Unknown LoRA adapter '\(id)'"
        case .invalidConfiguration(let reason):
            return "Invalid LoRA adapter configuration: \(reason)"
        case .invalidTensorKey(let key):
            return "Unexpected LoRA tensor key '\(key)' (expected .lora_a or .lora_b)"
        case .unpairedAdapterTensors(let missingA, let missingB):
            return "Unpaired LoRA tensors (missing lora_a: \(missingA.prefix(5)), missing lora_b: \(missingB.prefix(5)))"
        case .shapeMismatch(let path, let expected, let actual):
            return "Shape mismatch at '\(path)': expected \(expected), got \(actual)"
        case .missingTargetLayer(let path):
            return "Target layer '\(path)' not found on loaded model"
        case .modelNotLoaded:
            return "Cannot bind LoRA adapter before model is loaded"
        case .incompatibleModel:
            return "Loaded model does not conform to LoRAModel"
        }
    }
}

/// Pure-Swift metadata extracted from `adapter_config.json` + `adapters.safetensors` header
/// without invoking Metal GPU kernels (safe under headless `swift test`).
public struct LoRAAdapterManifest: Equatable, Sendable {
    public let numLayers: Int
    public let fineTuneType: String
    public let rank: Int
    public let scale: Float
    public let keys: [String]?
    /// Map of module path (e.g. `"language_model.model.layers.16.linear_attn.in_proj_a"`)
    /// to `(inDim, outDim)` inferred from `lora_a` `[inDim, rank]` and `lora_b` `[rank, outDim]`.
    public let layerDimensions: [String: (inDim: Int, outDim: Int)]
    public let tensorDTypes: Set<String>
    public let tensorCount: Int

    public static func == (lhs: LoRAAdapterManifest, rhs: LoRAAdapterManifest) -> Bool {
        lhs.numLayers == rhs.numLayers
            && lhs.fineTuneType == rhs.fineTuneType
            && lhs.rank == rhs.rank
            && lhs.scale == rhs.scale
            && lhs.keys == rhs.keys
            && lhs.tensorDTypes == rhs.tensorDTypes
            && lhs.tensorCount == rhs.tensorCount
            && lhs.layerDimensions.count == rhs.layerDimensions.count
            && lhs.layerDimensions.allSatisfy { key, val in
                guard let other = rhs.layerDimensions[key] else { return false }
                return other.inDim == val.inDim && other.outDim == val.outDim
            }
    }
}

private struct RawLoRAAdapterConfig: Decodable {
    struct Params: Decodable {
        let rank: Int
        let scale: Float
        let keys: [String]?
    }

    let numLayers: Int
    let fineTuneType: String
    let loraParameters: Params

    enum CodingKeys: String, CodingKey {
        case numLayers = "num_layers"
        case fineTuneType = "fine_tune_type"
        case loraParameters = "lora_parameters"
    }
}

/// Pure-Foundation validator for MLX LoRA adapter directories (`adapter_config.json` +
/// `adapters.safetensors` header). Performs 100% key and shape validation on CPU without
/// allocating Metal buffers.
public enum LoRAAdapterValidator {
    private static let supportedTensorDTypes: Set<String> = ["F32", "F16", "BF16"]

    public static func inspectSafetensorsHeader(
        at url: URL
    ) throws -> [String: (dtype: String, shape: [Int])] {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count >= 8 else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "Safetensors file too small (\(data.count) bytes): \(url.path)"
            )
        }

        var headerLength: UInt64 = 0
        for i in 0..<8 {
            headerLength |= UInt64(data[i]) << (UInt64(i) * 8)
        }
        guard headerLength > 0,
              let headerLen = Int(exactly: headerLength),
              headerLen <= data.count - 8 else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "Invalid safetensors header length \(headerLength) in \(url.path)"
            )
        }

        let headerData = data.subdata(in: 8..<(8 + headerLen))
        guard let rawObject = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "Safetensors header is not a JSON object in \(url.path)"
            )
        }

        var result: [String: (dtype: String, shape: [Int])] = [:]
        for (key, value) in rawObject where key != "__metadata__" {
            guard let dict = value as? [String: Any],
                  let dtype = dict["dtype"] as? String,
                  let shape = dict["shape"] as? [Int] else {
                throw LoRAAdapterRegistryError.invalidConfiguration(
                    "Malformed tensor metadata for '\(key)' in \(url.path)"
                )
            }
            result[key] = (dtype: dtype, shape: shape)
        }
        return result
    }

    public static func validateDirectory(
        at directory: URL,
        expectedLayerDimensions: [String: (inDim: Int, outDim: Int)]? = nil
    ) throws -> LoRAAdapterManifest {
        let configURL = directory.appendingPathComponent("adapter_config.json")
        let configData = try Data(contentsOf: configURL)
        let config = try JSONDecoder().decode(RawLoRAAdapterConfig.self, from: configData)

        guard config.fineTuneType == "lora" else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "Unsupported fine_tune_type '\(config.fineTuneType)' (expected 'lora')"
            )
        }
        guard config.numLayers > 0 else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "num_layers must be > 0 (got \(config.numLayers))"
            )
        }
        guard config.loraParameters.rank > 0 else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "rank must be > 0 (got \(config.loraParameters.rank))"
            )
        }
        guard config.loraParameters.scale.isFinite else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "lora_parameters.scale must be finite (got \(config.loraParameters.scale))"
            )
        }

        let weightsURL = directory.appendingPathComponent("adapters.safetensors")
        let header = try inspectSafetensorsHeader(at: weightsURL)
        guard !header.isEmpty else {
            throw LoRAAdapterRegistryError.invalidConfiguration(
                "adapters.safetensors contains zero tensors"
            )
        }

        var aShapes: [String: [Int]] = [:]
        var bShapes: [String: [Int]] = [:]
        var dtypes = Set<String>()

        for (key, info) in header {
            guard Self.supportedTensorDTypes.contains(info.dtype) else {
                throw LoRAAdapterRegistryError.invalidConfiguration(
                    "Unsupported tensor dtype '\(info.dtype)' for '\(key)' (expected F32, F16, or BF16)"
                )
            }
            dtypes.insert(info.dtype)
            if key.hasSuffix(".lora_a") {
                aShapes[String(key.dropLast(".lora_a".count))] = info.shape
            } else if key.hasSuffix(".lora_b") {
                bShapes[String(key.dropLast(".lora_b".count))] = info.shape
            } else {
                throw LoRAAdapterRegistryError.invalidTensorKey(key)
            }
        }

        let aPaths = Set(aShapes.keys)
        let bPaths = Set(bShapes.keys)
        if aPaths != bPaths {
            throw LoRAAdapterRegistryError.unpairedAdapterTensors(
                missingA: bPaths.subtracting(aPaths).sorted(),
                missingB: aPaths.subtracting(bPaths).sorted()
            )
        }

        let rank = config.loraParameters.rank
        var dims: [String: (inDim: Int, outDim: Int)] = [:]
        dims.reserveCapacity(aPaths.count)

        for path in aPaths.sorted() {
            let aShape = aShapes[path]!
            let bShape = bShapes[path]!

            guard aShape.count == 2, aShape[1] == rank, aShape[0] > 0 else {
                throw LoRAAdapterRegistryError.shapeMismatch(
                    path: "\(path).lora_a",
                    expected: [expectedLayerDimensions?[path]?.inDim ?? -1, rank],
                    actual: aShape
                )
            }
            guard bShape.count == 2, bShape[0] == rank, bShape[1] > 0 else {
                throw LoRAAdapterRegistryError.shapeMismatch(
                    path: "\(path).lora_b",
                    expected: [rank, expectedLayerDimensions?[path]?.outDim ?? -1],
                    actual: bShape
                )
            }

            let inDim = aShape[0]
            let outDim = bShape[1]

            if let expectedMap = expectedLayerDimensions {
                guard let expected = expectedMap[path] else {
                    throw LoRAAdapterRegistryError.missingTargetLayer(path)
                }
                guard inDim == expected.inDim else {
                    throw LoRAAdapterRegistryError.shapeMismatch(
                        path: "\(path).lora_a",
                        expected: [expected.inDim, rank],
                        actual: aShape
                    )
                }
                guard outDim == expected.outDim else {
                    throw LoRAAdapterRegistryError.shapeMismatch(
                        path: "\(path).lora_b",
                        expected: [rank, expected.outDim],
                        actual: bShape
                    )
                }
            }

            dims[path] = (inDim: inDim, outDim: outDim)
        }

        return LoRAAdapterManifest(
            numLayers: config.numLayers,
            fineTuneType: config.fineTuneType,
            rank: rank,
            scale: config.loraParameters.scale,
            keys: config.loraParameters.keys,
            layerDimensions: dims,
            tensorDTypes: dtypes,
            tensorCount: header.count
        )
    }
}

// MARK: - Runtime Multi-Adapter Registry

#if canImport(MLXLMCommon)
/// Reusable runtime multi-adapter registry for MLX `LanguageModel`s.
///
/// Design:
/// - `"vanilla"` disables all attached LoRA residuals (`loraEnabled = false`) so the
///   underlying quantized/base linear weights run identically to bare base.
/// - Named adapters (`adapterId`) preload `adapters.safetensors` once as `.bfloat16`
///   (with optional `scale` folded into `loraB` for `scale == 1.0`), validate 100%
///   of keys and `[in, rank]` / `[rank, out]` shapes against the model, and bind
///   directly to cached `[QLoRALinear]` / `[LoRALayer]` handles.
/// - `activate(adapterId:on:)` mutates pre-bound layer handles inside `container.perform`
///   with zero allocations and zero `Mirror` reflection (`< 0.05 ms`).
public final class LoRAAdapterRegistry: @unchecked Sendable {
    public static let vanillaAdapterID = "vanilla"

    private struct RegisteredAdapter {
        let id: String
        let directory: URL
        let preloaded: LoRAPreloadedAdapter
    }

    private struct BoundLayerUpdate {
        let layer: LoRALayer
        let loraA: MLXArray
        let loraB: MLXArray
        let scale: Float
    }

    private struct BoundAdapter {
        let updates: [BoundLayerUpdate]
        let inactiveLayers: [LoRALayer]
    }

    private struct RegistrationRollback {
        let previousRegistered: RegisteredAdapter?
        let previousBound: BoundAdapter?
        let wasActive: Bool
    }

    private let lock = NSLock()
    private var registered: [String: RegisteredAdapter] = [:]
    private var boundAdapters: [String: BoundAdapter] = [:]
    private var pendingRollback: [String: RegistrationRollback] = [:]
    private var pendingNeedsLayerDisable: Bool?
    private var allLayers: [LoRALayer] = []
    private var qLoRALayers: [QLoRALinear] = []
    private var layerMap: [String: LoRALayer] = [:]
    private var isBoundToModel = false
    private var needsLayerDisable = false
    private var activeAdapterId: String = LoRAAdapterRegistry.vanillaAdapterID

    public init() {}

    public var registeredAdapterIDs: [String] {
        lock.lock()
        defer { lock.unlock() }
        return Array(registered.keys).sorted()
    }

    public var currentActiveAdapterID: String {
        lock.lock()
        defer { lock.unlock() }
        return activeAdapterId
    }

    public var cachedQLoRALayerCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return qLoRALayers.count
    }

    public var cachedLoRALayerCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return allLayers.count
    }

    public var hasRegisteredAdapters: Bool {
        lock.lock()
        defer { lock.unlock() }
        return !registered.isEmpty
    }

    /// Preload and register a named LoRA adapter directory in `.bfloat16`.
    /// Validates `adapter_config.json` and 100% of `adapters.safetensors` keys/rank shapes.
    public func registerAdapter(
        id: String,
        directory: URL,
        foldScale: Bool = false
    ) throws {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw LoRAAdapterRegistryError.emptyAdapterID
        }
        guard trimmed != Self.vanillaAdapterID else {
            throw LoRAAdapterRegistryError.reservedAdapterID(trimmed)
        }

        // Pure-Swift header validation first (catches malformed config/keys/shapes before MLX load).
        _ = try LoRAAdapterValidator.validateDirectory(at: directory)

        let preloaded = try LoRAContainer.loadWeightsDictionary(
            from: directory,
            dtype: .bfloat16,
            foldScale: foldScale
        )

        lock.lock()
        if pendingRollback.isEmpty {
            pendingNeedsLayerDisable = needsLayerDisable
        }
        if pendingRollback[trimmed] == nil {
            pendingRollback[trimmed] = RegistrationRollback(
                previousRegistered: registered[trimmed],
                previousBound: boundAdapters[trimmed],
                wasActive: activeAdapterId == trimmed
            )
        }
        registered[trimmed] = RegisteredAdapter(id: trimmed, directory: directory, preloaded: preloaded)
        boundAdapters.removeValue(forKey: trimmed)
        if activeAdapterId == trimmed {
            activeAdapterId = Self.vanillaAdapterID
            if isBoundToModel {
                needsLayerDisable = true
            }
        }
        lock.unlock()
    }

    /// Remove a registered LoRA adapter. If it was currently active (or left stale
    /// layers enabled after a re-registration), disables all `LoRALayer` handles and
    /// resets the active adapter to `"vanilla"`. Must be called inside
    /// `container.perform` when a model is loaded.
    @discardableResult
    public func unregisterAdapter(id: String) throws -> Bool {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw LoRAAdapterRegistryError.emptyAdapterID
        }
        guard trimmed != Self.vanillaAdapterID else {
            throw LoRAAdapterRegistryError.reservedAdapterID(trimmed)
        }

        lock.lock()
        let existed = registered.removeValue(forKey: trimmed) != nil
        boundAdapters.removeValue(forKey: trimmed)
        pendingRollback.removeValue(forKey: trimmed)
        let shouldDisable = activeAdapterId == trimmed || needsLayerDisable
        let layersToDisable = shouldDisable ? allLayers : []
        if shouldDisable {
            activeAdapterId = Self.vanillaAdapterID
            needsLayerDisable = false
        }
        lock.unlock()

        for layer in layersToDisable {
            layer.loraEnabled = false
        }
        return existed
    }

    private func restorePendingRollback() {
        lock.lock()
        defer { lock.unlock() }
        for (id, snapshot) in pendingRollback {
            if let prevReg = snapshot.previousRegistered {
                registered[id] = prevReg
            } else {
                registered.removeValue(forKey: id)
            }
            if let prevBound = snapshot.previousBound {
                boundAdapters[id] = prevBound
            } else {
                boundAdapters.removeValue(forKey: id)
            }
            if snapshot.wasActive {
                activeAdapterId = id
            }
        }
        if let savedNeedsDisable = pendingNeedsLayerDisable {
            needsLayerDisable = savedNeedsDisable
        }
        pendingRollback.removeAll()
        pendingNeedsLayerDisable = nil
    }

    /// Install skeleton LoRA layers once (if needed) and bind all registered adapters
    /// to cached layer handles transactionally. On failure, rolls back pending
    /// registrations from `registerAdapter` so the registry never wedges.
    /// Must be called inside `container.perform`.
    public func bindAll(to model: LanguageModel) throws {
        lock.lock()
        let entries = Array(registered.values)
        let shouldDisableOnEmpty = needsLayerDisable
        let layersOnEmpty = allLayers
        lock.unlock()

        guard !entries.isEmpty else {
            if shouldDisableOnEmpty {
                for layer in layersOnEmpty {
                    layer.loraEnabled = false
                }
                lock.lock()
                needsLayerDisable = false
                pendingRollback.removeAll()
                lock.unlock()
            }
            return
        }

        do {
            guard model is LoRAModel else {
                throw LoRAAdapterRegistryError.incompatibleModel
            }

            let maxLayers = entries.map { $0.preloaded.configuration.numLayers }.max() ?? 16
            let firstConfig = entries[0].preloaded.configuration
            let handles = try LoRAContainer.installSkeleton(
                into: model,
                numLayers: maxLayers,
                keys: nil,
                rank: firstConfig.loraParameters.rank,
                scale: firstConfig.loraParameters.scale,
                dtype: .bfloat16
            )

            var newLayerMap: [String: LoRALayer] = [:]
            newLayerMap.reserveCapacity(handles.count)
            var newAllLayers: [LoRALayer] = []
            newAllLayers.reserveCapacity(handles.count)
            var newQLoRALayers: [QLoRALinear] = []

            for (path, layer) in handles {
                newLayerMap[path] = layer
                newAllLayers.append(layer)
                if let qLayer = layer as? QLoRALinear {
                    newQLoRALayers.append(qLayer)
                }
            }

            var newBound: [String: BoundAdapter] = [:]
            newBound.reserveCapacity(entries.count)

            for entry in entries {
                try LoRAContainer.validateAdapterWeights(entry.preloaded, against: newLayerMap)
                var updates: [BoundLayerUpdate] = []
                updates.reserveCapacity(entry.preloaded.weights.count)
                let activePaths = Set(entry.preloaded.weights.keys)

                for path in activePaths.sorted() {
                    guard let layer = newLayerMap[path],
                          let pair = entry.preloaded.weights[path] else {
                        continue
                    }
                    updates.append(
                        BoundLayerUpdate(
                            layer: layer,
                            loraA: pair.a,
                            loraB: pair.b,
                            scale: entry.preloaded.effectiveScale
                        )
                    )
                }

                let inactive = handles.compactMap { path, layer in
                    activePaths.contains(path) ? nil : layer
                }

                newBound[entry.id] = BoundAdapter(updates: updates, inactiveLayers: inactive)
            }

            lock.lock()
            let shouldDisable = needsLayerDisable
            lock.unlock()

            if shouldDisable {
                for layer in newAllLayers {
                    layer.loraEnabled = false
                }
            }

            lock.lock()
            allLayers = newAllLayers
            qLoRALayers = newQLoRALayers
            layerMap = newLayerMap
            boundAdapters = newBound
            isBoundToModel = true
            needsLayerDisable = false
            pendingRollback.removeAll()
            pendingNeedsLayerDisable = nil
            lock.unlock()
        } catch {
            restorePendingRollback()
            throw error
        }
    }

    /// Activate `adapterId` (`"vanilla"` or a registered adapter id) on `model`.
    /// Must be called inside `container.perform` so activation is strictly serialized
    /// with GPU inference.
    ///
    /// - Parameter force: When `true`, re-applies weights/flags even if `adapterId` is
    ///   already marked active (useful for deterministic switch benchmarks).
    public func activate(
        adapterId: String,
        on model: LanguageModel,
        force: Bool = false
    ) throws {
        lock.lock()
        let needsBind = !registered.isEmpty && (!isBoundToModel || registered.keys.contains { boundAdapters[$0] == nil })
        let hasAnyRegistered = !registered.isEmpty
        let mustDisableBeforeVanilla = needsLayerDisable
        lock.unlock()

        if needsBind {
            try bindAll(to: model)
        }

        if adapterId == Self.vanillaAdapterID {
            if !hasAnyRegistered && !mustDisableBeforeVanilla {
                // Keep model 100% bare when no adapters are registered.
                lock.lock()
                activeAdapterId = Self.vanillaAdapterID
                lock.unlock()
                return
            }
            lock.lock()
            let currentlyActive = activeAdapterId
            let disableNow = needsLayerDisable
            let layers = allLayers
            lock.unlock()
            if !force && !disableNow && currentlyActive == Self.vanillaAdapterID {
                return
            }
            for layer in layers {
                layer.loraEnabled = false
            }
            lock.lock()
            activeAdapterId = Self.vanillaAdapterID
            needsLayerDisable = false
            lock.unlock()
            return
        }

        lock.lock()
        let currentlyActive = activeAdapterId
        let disableNow = needsLayerDisable
        let binding = boundAdapters[adapterId]
        lock.unlock()

        guard let binding else {
            throw LoRAAdapterRegistryError.unknownAdapter(adapterId)
        }

        if !force && !disableNow && currentlyActive == adapterId {
            return
        }

        for layer in binding.inactiveLayers {
            layer.loraEnabled = false
        }
        for update in binding.updates {
            update.layer.setAdapterWeights(
                loraA: update.loraA,
                loraB: update.loraB,
                scale: update.scale
            )
            update.layer.loraEnabled = true
        }

        lock.lock()
        activeAdapterId = adapterId
        needsLayerDisable = false
        lock.unlock()
    }

    /// Clear bound model references on `unload()` while preserving registered adapters.
    public func resetModelBinding() {
        lock.lock()
        boundAdapters.removeAll()
        allLayers.removeAll()
        qLoRALayers.removeAll()
        layerMap.removeAll()
        isBoundToModel = false
        needsLayerDisable = false
        pendingRollback.removeAll()
        pendingNeedsLayerDisable = nil
        activeAdapterId = Self.vanillaAdapterID
        lock.unlock()
    }
}
#endif
