// StructureTypes.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Detected utterance structure kind for Stage-0/1/3 formatting.
public enum StructureKind: String, Sendable, Codable, Equatable {
    case prose
    case bullet
    case numbered
    case paragraphs
}

/// Wire-level structure-formatting mode requested by the caller.
public enum StructureMode: String, Sendable, Codable, Equatable {
    case off
    case explicit
    case smart

    public init?(rawWireValue: String?) {
        guard let rawWireValue else { return nil }
        let normalized = rawWireValue
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        self.init(rawValue: normalized)
    }
}

/// Bullet prefix style for Stage-3 structured list rendering.
public enum BulletStyle: String, Sendable, Codable, Equatable {
    case markdown
    case auto
    case bullet

    public init(rawWireValue: String?) {
        guard let rawWireValue else {
            self = .markdown
            return
        }
        let normalized = rawWireValue
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        self = BulletStyle(rawValue: normalized) ?? .markdown
    }
}

/// Verbatim utterance segmentation plan emitted by Stage-0 deterministic split
/// or Stage-1 (`nava-structure`) model classification.
public struct StructuredUtterancePlan: Equatable, Sendable, Codable {
    public let kind: StructureKind
    public let lead: String?
    public let items: [String]
    public let tail: String?

    public init(
        kind: StructureKind,
        lead: String? = nil,
        items: [String] = [],
        tail: String? = nil
    ) {
        self.kind = kind
        self.lead = lead
        self.items = items
        self.tail = tail
    }

    private enum CodingKeys: String, CodingKey {
        case kind
        case lead
        case items
        case tail
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.kind = try container.decode(StructureKind.self, forKey: .kind)
        self.lead = try container.decodeIfPresent(String.self, forKey: .lead)
        self.items = try container.decodeIfPresent([String].self, forKey: .items) ?? []
        self.tail = try container.decodeIfPresent(String.self, forKey: .tail)
    }

    public static func parseStructuredPlan(_ raw: String) -> StructuredUtterancePlan? {
        StructurePipeline.parseStructuredPlan(raw)
    }
}

/// Outcome of the pure-Swift Stage-0 heuristic gate.
public enum Stage0Decision: Equatable, Sendable {
    case skip
    case explicitSplit(StructuredUtterancePlan)
    case runStage1Model
}
