// StructurePipeline.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Namespace for strict Stage-1 JSON plan decoding.
public enum StructurePipeline {
    /// Strict JSON object decoder for Stage-1 `nava-structure` output.
    ///
    /// Strips optional markdown code fences, normalizes empty `lead`/`tail`
    /// strings to `nil`, and rejects non-prose plans with fewer than two
    /// non-empty items.
    public static func parseStructuredPlan(_ raw: String) -> StructuredUtterancePlan? {
        let stripped = stripMarkdownFence(raw, requireClosingAtEnd: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard stripped.hasPrefix("{"), stripped.hasSuffix("}"),
              let data = stripped.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(StructuredUtterancePlan.self, from: data)
        else {
            return nil
        }

        if decoded.kind == .prose {
            return StructuredUtterancePlan(kind: .prose, lead: nil, items: [], tail: nil)
        }

        let cleanedItems = decoded.items
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard cleanedItems.count >= 2 else {
            return nil
        }

        let cleanedLead = normalizedOptionalText(decoded.lead)
        let cleanedTail = normalizedOptionalText(decoded.tail)
        return StructuredUtterancePlan(
            kind: decoded.kind,
            lead: cleanedLead,
            items: cleanedItems,
            tail: cleanedTail
        )
    }

    private static func normalizedOptionalText(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}
