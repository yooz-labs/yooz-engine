// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Tokenizers
import XCTest

#if canImport(Qwen3ASRMelFrontend)
import Qwen3ASRMelFrontend
#endif

#if canImport(YoozEngine)
@testable import STTModule
@testable import YoozEngine
#elseif canImport(Qwen3ASR)
@testable import Qwen3ASR
#endif

/// Bit-identity unit tests for `Qwen3ASRPipeline.buildInputEmbeds` and
/// `spliceAudioEmbeddings` contiguous concatenation (ENG-603).
final class Qwen3ASRBuildInputEmbedsTests: XCTestCase {

    private struct StubTokenizer: Tokenizers.Tokenizer {
        var bosToken: String? { nil }
        var bosTokenId: Int? { nil }
        var eosToken: String? { "<|im_end|>" }
        var eosTokenId: Int? { 151_645 }
        var unknownToken: String? { nil }
        var unknownTokenId: Int? { nil }

        func tokenize(text: String) -> [String] { [] }
        func encode(text: String) -> [Int] { [] }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
        func decode(tokens: [Int], skipSpecialTokens: Bool) -> String { "" }
        func convertTokenToId(_ token: String) -> Int? { nil }
        func convertIdToToken(_ id: Int) -> String? { nil }

        func applyChatTemplate(messages: [Message]) throws -> [Int] { [] }
        func applyChatTemplate(messages: [Message], tools: [ToolSpec]?) throws -> [Int] { [] }
        func applyChatTemplate(
            messages: [Message],
            tools: [ToolSpec]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
        func applyChatTemplate(messages: [Message], chatTemplate: ChatTemplateArgument) throws -> [Int] { [] }
        func applyChatTemplate(messages: [Message], chatTemplate: String) throws -> [Int] { [] }
        // swiftlint:disable:next function_parameter_count
        func applyChatTemplate(
            messages: [Message],
            chatTemplate: ChatTemplateArgument?,
            addGenerationPrompt: Bool,
            truncation: Bool,
            maxLength: Int?,
            tools: [ToolSpec]?
        ) throws -> [Int] { [] }
        // swiftlint:disable:next function_parameter_count
        func applyChatTemplate(
            messages: [Message],
            chatTemplate: ChatTemplateArgument?,
            addGenerationPrompt: Bool,
            truncation: Bool,
            maxLength: Int?,
            tools: [ToolSpec]?,
            additionalContext: [String: any Sendable]?
        ) throws -> [Int] { [] }
    }

    private let audioTokenId = 151_676
    private let vocabSize = 64
    private let hiddenDim = 16

    private func makePipeline(embedDtype: DType) throws -> Qwen3ASRPipeline {
        let cfg = Qwen3ASRFullConfig(
            audio: Qwen3ASRConfig(
                numMelBins: 16,
                encoderLayers: 1,
                encoderAttentionHeads: 4,
                encoderFFNDim: 32,
                dModel: hiddenDim,
                downsampleHiddenSize: 16,
                outputDim: hiddenDim,
                maxSourcePositions: 32,
                nWindow: 25,
                nWindowInfer: 200,
                convChunkSize: 50
            ),
            text: Qwen3ASRTextConfig(
                vocabSize: vocabSize,
                hiddenSize: hiddenDim,
                intermediateSize: 32,
                numHiddenLayers: 1,
                numAttentionHeads: 4,
                numKeyValueHeads: 2,
                headDim: 4,
                maxPositionEmbeddings: 256,
                rmsNormEps: 1e-6,
                ropeTheta: 10_000.0,
                tieWordEmbeddings: true,
                attentionBias: false
            ),
            audioTokenId: audioTokenId,
            audioStartTokenId: 1,
            audioEndTokenId: 2,
            supportLanguages: ["English"],
            quantBits: nil,
            quantGroupSize: nil
        )
        let pipeline = Qwen3ASRPipeline(
            config: cfg,
            modelDirectory: FileManager.default.temporaryDirectory,
            melFrontend: MelFrontend(config: .qwen3ASR),
            tokenizer: StubTokenizer()
        )
        let rawWeight = MLXArray(
            (0..<(vocabSize * hiddenDim)).map { Float($0) * 0.03125 - 4.0 },
            [vocabSize, hiddenDim]
        ).asType(embedDtype)
        try pipeline.updateDecoderParametersForTesting(
            ModuleParameters.unflattened(["model.embed_tokens.weight": rawWeight])
        )
        return pipeline
    }

    /// Reference per-token stacking implementation replaced by ENG-603.
    private static func referenceBuildInputEmbeds(
        baseEmbeds: MLXArray,
        promptIDs: [Int],
        audioTokenId: Int,
        audioFeatures: MLXArray
    ) -> MLXArray {
        let audioCast = audioFeatures.asType(baseEmbeds.dtype)
        let padIndices = promptIDs.enumerated().compactMap { idx, tok in
            tok == audioTokenId ? idx : nil
        }
        if padIndices.isEmpty {
            return baseEmbeds
        }

        let seqLen = promptIDs.count
        let hiddenDim = baseEmbeds.dim(2)
        let flatBase = baseEmbeds.reshaped(seqLen, hiddenDim)

        var rows: [MLXArray] = []
        rows.reserveCapacity(seqLen)
        var audioCursor = 0
        for i in 0..<seqLen {
            if audioCursor < padIndices.count, padIndices[audioCursor] == i,
                audioCursor < audioCast.dim(0) {
                rows.append(audioCast[audioCursor])
                audioCursor += 1
            } else {
                rows.append(flatBase[i])
            }
        }
        let stacked = MLX.stacked(rows, axis: 0)
        return stacked.reshaped(1, seqLen, hiddenDim)
    }

    private func assertBitIdentical(
        _ actual: MLXArray,
        _ expected: MLXArray,
        context: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        let actualContig = contiguous(actual)
        let expectedContig = contiguous(expected)
        eval(actualContig, expectedContig)

        XCTAssertEqual(actualContig.shape, expectedContig.shape, "\(context): shape mismatch", file: file, line: line)
        XCTAssertEqual(actualContig.dtype, expectedContig.dtype, "\(context): dtype mismatch", file: file, line: line)

        let actualBytes = actualContig.asData(access: .copy).data
        let expectedBytes = expectedContig.asData(access: .copy).data
        XCTAssertEqual(actualBytes, expectedBytes, "\(context): raw tensor bytes differ", file: file, line: line)
    }

    private func makeAudioFeatures(rows: Int, dtype: DType) -> MLXArray {
        guard rows > 0 else {
            return MLXArray.zeros([0, hiddenDim], dtype: dtype)
        }
        let values = (0..<(rows * hiddenDim)).map { idx in
            Float((idx * 17) % 251) * 0.0625 - 7.5
        }
        return MLXArray(values, [rows, hiddenDim]).asType(dtype)
    }

    private func verifyCase(
        name: String,
        promptIDs: [Int],
        audioRows: Int,
        embedDtype: DType,
        audioDtype: DType,
        file: StaticString = #filePath,
        line: UInt = #line
    ) throws {
        let pipeline = try makePipeline(embedDtype: embedDtype)
        // Map out-of-vocab audioTokenId sentinel to token 0 inside promptTensor,
        // matching real Qwen3-ASR where embedTokens accepts every token ID in vocab.
        let embedLookupIDs = promptIDs.map { tok in
            tok == audioTokenId ? 0 : (tok % vocabSize)
        }
        let promptTensor = MLXArray(embedLookupIDs.map { Int32($0) }).expandedDimensions(axis: 0)
        let baseEmbeds = MLXArray(
            (0..<(promptIDs.count * hiddenDim)).map { Float($0) * 0.015625 - 2.0 },
            [1, promptIDs.count, hiddenDim]
        ).asType(embedDtype)
        let audioFeatures = makeAudioFeatures(rows: audioRows, dtype: audioDtype)

        // 1. Direct splice helper vs reference loop.
        let splicedActual = Qwen3ASRPipeline.spliceAudioEmbeddings(
            baseEmbeds: baseEmbeds,
            promptIDs: promptIDs,
            audioTokenId: audioTokenId,
            audioFeatures: audioFeatures
        )
        let splicedExpected = Self.referenceBuildInputEmbeds(
            baseEmbeds: baseEmbeds,
            promptIDs: promptIDs,
            audioTokenId: audioTokenId,
            audioFeatures: audioFeatures
        )
        assertBitIdentical(
            splicedActual,
            splicedExpected,
            context: "\(name) [spliceAudioEmbeddings \(embedDtype)/\(audioDtype)]",
            file: file,
            line: line
        )

        // 2. Full `pipeline.buildInputEmbeds(...)` vs reference loop on `embedTokens(promptTensor)`.
        let actualEmbeds = pipeline.buildInputEmbeds(
            promptIDs: promptIDs,
            promptTensor: promptTensor,
            audioFeatures: audioFeatures
        )
        let referenceBase = MLXArray(
            embedLookupIDs.flatMap { id in
                (0..<hiddenDim).map { col in
                    Float(id * hiddenDim + col) * 0.03125 - 4.0
                }
            },
            [1, promptIDs.count, hiddenDim]
        ).asType(embedDtype)
        let expectedEmbeds = Self.referenceBuildInputEmbeds(
            baseEmbeds: referenceBase,
            promptIDs: promptIDs,
            audioTokenId: audioTokenId,
            audioFeatures: audioFeatures
        )
        assertBitIdentical(
            actualEmbeds,
            expectedEmbeds,
            context: "\(name) [buildInputEmbeds \(embedDtype)/\(audioDtype)]",
            file: file,
            line: line
        )
    }

    private struct SpliceCase {
        let name: String
        let promptIDs: [Int]
        let audioRows: Int
    }

    func testBuildInputEmbedsBitIdenticalAcrossAllSpanTopologiesAndDtypes() throws {
        let p = audioTokenId
        let cases: [SpliceCase] = [
            SpliceCase(name: "singleSpanStandard", promptIDs: [3, 4, 5, p, p, p, p, p, 6, 7], audioRows: 5),
            SpliceCase(
                name: "singleSpanLongAudio",
                promptIDs: [10, 11] + Array(repeating: p, count: 64) + [12, 13, 14],
                audioRows: 64
            ),
            SpliceCase(name: "multiSpanSeparated", promptIDs: [3, p, p, 4, 5, p, p, p, 6, p, 7], audioRows: 6),
            SpliceCase(name: "multiSpanAlternating", promptIDs: [p, 1, p, 2, p, 3, p], audioRows: 4),
            SpliceCase(name: "leadingPadOnly", promptIDs: [p, p, p, 8, 9, 10], audioRows: 3),
            SpliceCase(name: "trailingPadOnly", promptIDs: [8, 9, 10, p, p, p], audioRows: 3),
            SpliceCase(name: "allPads", promptIDs: [p, p, p, p], audioRows: 4),
            SpliceCase(name: "zeroPads", promptIDs: [1, 2, 3, 4, 5, 6], audioRows: 4),
            SpliceCase(name: "excessPadsMoreThanAudio", promptIDs: [1, p, p, p, p, 2, p, p, 3], audioRows: 3),
            SpliceCase(name: "excessAudioMoreThanPads", promptIDs: [1, p, p, 2], audioRows: 8),
            SpliceCase(name: "emptyAudioFeatures", promptIDs: [1, p, p, 2], audioRows: 0),
        ]

        let dtypePairs: [(DType, DType)] = [
            (.bfloat16, .bfloat16),
            (.bfloat16, .float32),
            (.float32, .float32),
            (.float32, .bfloat16),
        ]

        for (embedDtype, audioDtype) in dtypePairs {
            for testCase in cases {
                try verifyCase(
                    name: testCase.name,
                    promptIDs: testCase.promptIDs,
                    audioRows: testCase.audioRows,
                    embedDtype: embedDtype,
                    audioDtype: audioDtype
                )
            }
        }
    }
}
