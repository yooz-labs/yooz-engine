// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import YoozEngineClient

@main
struct GrammarXPCProbe {
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else {
            throw CocoaError(.fileReadInvalidFileName)
        }
        let input = URL(fileURLWithPath: CommandLine.arguments[1])
        let output = URL(fileURLWithPath: CommandLine.arguments[2])
        let requests = try JSONDecoder().decode([GrammarCheckRequest].self, from: Data(contentsOf: input))
        let client = YoozEngineClient(transport: XPCTransport(serviceName: "live.yooz.engine.xpc"))
        var responses: [GrammarCheckResponse] = []
        for request in requests {
            responses.append(try await client.grammar.check(request))
        }
        try JSONEncoder().encode(responses).write(to: output, options: .atomic)
    }
}
