// StructuredFormatRenderer.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Pure-Swift Stage-3 structured formatter.
public enum StructuredFormatRenderer {
    private static let leadingMarkerRegex = try? NSRegularExpression(
        pattern: #"^(?:(?:[-*•]\s+)|(?:\d+[.)]\s+))+"#,
        options: []
    )

    // swiftlint:disable:next function_parameter_count
    public static func render(
        plan: StructuredUtterancePlan,
        polishedLead: String?,
        polishedItems: [String],
        polishedTail: String?,
        scenario: String,
        bulletStyle: BulletStyle
    ) -> String {
        let normalizedScenario = scenario
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let lead = normalizedSegment(polishedLead)
        let tail = normalizedSegment(polishedTail)
        let items = polishedItems.compactMap(normalizedSegment)

        if normalizedScenario == "terminal" {
            return flattenToSingleLine(lead: lead, items: items, tail: tail)
        }

        if plan.kind == .prose {
            return flattenToSingleLine(lead: lead, items: items, tail: tail)
        }

        let body: String
        switch plan.kind {
        case .prose:
            return flattenToSingleLine(lead: lead, items: items, tail: tail)
        case .bullet:
            let prefix = bulletPrefix(scenario: normalizedScenario, bulletStyle: bulletStyle)
            body = items
                .map { prefix + stripLeadingListPrefix($0) }
                .joined(separator: "\n")
        case .numbered:
            body = items.enumerated()
                .map { idx, item in "\(idx + 1). " + stripLeadingListPrefix(item) }
                .joined(separator: "\n")
        case .paragraphs:
            body = items.joined(separator: "\n\n")
        }

        var output = ""
        if let lead {
            if body.isEmpty {
                output = lead
            } else {
                output = "\(lead)\n\(body)"
            }
        } else {
            output = body
        }

        if let tail {
            if output.isEmpty {
                output = tail
            } else {
                output += "\n\n\(tail)"
            }
        }
        return output
    }

    private static func bulletPrefix(scenario: String, bulletStyle: BulletStyle) -> String {
        switch bulletStyle {
        case .markdown:
            return "- "
        case .bullet:
            return "\u{2022} "
        case .auto:
            if scenario == "email" || scenario == "prose" {
                return "\u{2022} "
            }
            return "- "
        }
    }

    private static func stripLeadingListPrefix(_ item: String) -> String {
        guard let regex = leadingMarkerRegex else { return item }
        let range = NSRange(item.startIndex..., in: item)
        let stripped = regex.stringByReplacingMatches(in: item, range: range, withTemplate: "")
        return stripped.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func flattenToSingleLine(
        lead: String?,
        items: [String],
        tail: String?
    ) -> String {
        var parts: [String] = []
        if let lead { parts.append(lead) }
        parts.append(contentsOf: items)
        if let tail { parts.append(tail) }
        return parts
            .map {
                $0.components(separatedBy: .whitespacesAndNewlines)
                    .filter { !$0.isEmpty }
                    .joined(separator: " ")
            }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    private static func normalizedSegment(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}
