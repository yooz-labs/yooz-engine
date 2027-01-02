// LoopbackCaptureServer.swift
// YoozGuardTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Darwin
import EngineCore
import Foundation
import YoozGuard

/// Real POSIX loopback HTTP/1.1 capture server bound strictly to `127.0.0.1:0`.
/// Records every raw byte received on the wire so tests can verify zero secret
/// leakage, redirect refusal, SSE error handling, and zero outbound bytes on
/// blocked/unapproved calls without mocks.
final class LoopbackCaptureServer: @unchecked Sendable {
    struct CapturedRequest: Sendable {
        let method: String
        let path: String
        let headers: [String: String]
        let body: Data
        let rawBytes: Data
    }

    enum ResponseMode: Sendable {
        case providerAutoJSON
        case providerAutoSSE
        case slowDripSSE(chunkCount: Int, intervalMs: UInt64)
        case redirect(location: String)
        case malformedSSE
        case sseErrorEvent
        case prematureEOF
        case endpointTable(EndpointTable)
    }

    private let lock = NSLock()
    private var listenFD: Int32 = -1
    private var running = false
    private var acceptThread: Thread?
    private var _capturedRequests: [CapturedRequest] = []
    private var _totalBytesReceived: Int = 0
    private var _connectionCount: Int = 0
    private var _mode: ResponseMode = .providerAutoJSON

    private(set) var port: UInt16 = 0

    var baseURL: URL {
        URL(string: "http://127.0.0.1:\(port)")!
    }

    var capturedRequests: [CapturedRequest] {
        lock.lock()
        defer { lock.unlock() }
        return _capturedRequests
    }

    var totalBytesReceived: Int {
        lock.lock()
        defer { lock.unlock() }
        return _totalBytesReceived
    }

    var connectionCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _connectionCount
    }

    func setMode(_ mode: ResponseMode) {
        lock.lock()
        _mode = mode
        lock.unlock()
    }

    func reset() {
        lock.lock()
        _capturedRequests.removeAll()
        _totalBytesReceived = 0
        _connectionCount = 0
        lock.unlock()
    }

    func start() throws {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        var reuse: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")

        let bindRes = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                bind(fd, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            let err = errno
            close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        var boundAddr = sockaddr_in()
        var addrLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameRes = withUnsafeMutablePointer(to: &boundAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                getsockname(fd, sockPtr, &addrLen)
            }
        }
        guard nameRes == 0 else {
            let err = errno
            close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        guard listen(fd, 64) == 0 else {
            let err = errno
            close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(err))
        }

        lock.lock()
        self.listenFD = fd
        self.port = UInt16(bigEndian: boundAddr.sin_port)
        self.running = true
        lock.unlock()

        let thread = Thread { [weak self] in
            self?.acceptLoop()
        }
        thread.name = "LoopbackCaptureServer"
        self.acceptThread = thread
        thread.start()
    }

    func stop() {
        lock.lock()
        running = false
        let fd = listenFD
        listenFD = -1
        lock.unlock()
        if fd >= 0 {
            shutdown(fd, SHUT_RDWR)
            close(fd)
        }
    }

    deinit {
        stop()
    }

    private func acceptLoop() {
        while true {
            lock.lock()
            let active = running
            let fd = listenFD
            lock.unlock()
            guard active, fd >= 0 else { break }

            var clientAddr = sockaddr_in()
            var clientLen = socklen_t(MemoryLayout<sockaddr_in>.size)
            let clientFD = withUnsafeMutablePointer(to: &clientAddr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                    accept(fd, sockPtr, &clientLen)
                }
            }
            if clientFD < 0 {
                continue
            }
            var noSigPipe: Int32 = 1
            setsockopt(clientFD, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))
            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                self?.handleConnection(clientFD)
            }
        }
    }

    private func handleConnection(_ clientFD: Int32) {
        defer { close(clientFD) }
        guard let rawRequest = readHTTPRequest(clientFD) else { return }

        let parsed = parseRequest(rawRequest)
        lock.lock()
        _connectionCount += 1
        _totalBytesReceived += rawRequest.count
        _capturedRequests.append(parsed)
        let currentMode = _mode
        lock.unlock()

        switch currentMode {
        case .providerAutoJSON:
            sendAutoJSON(clientFD, path: parsed.path)
        case .providerAutoSSE:
            sendAutoSSE(clientFD, path: parsed.path)
        case .slowDripSSE(let chunkCount, let intervalMs):
            sendSlowDripSSE(clientFD, path: parsed.path, chunkCount: chunkCount, intervalMs: intervalMs)
        case .redirect(let location):
            let resp = "HTTP/1.1 302 Found\r\nLocation: \(location)\r\n"
                + "Content-Length: 0\r\nConnection: close\r\n\r\n"
            writeAll(clientFD, Data(resp.utf8))
        case .malformedSSE:
            let body = "data: {not-valid-json\n\n"
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + "Connection: close\r\n\r\n"
            writeAll(clientFD, Data((header + body).utf8))
        case .sseErrorEvent:
            let body = "data: {\"type\":\"error\",\"error\":{\"message\":\"upstream rate limited\"}}\n\n"
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + "Connection: close\r\n\r\n"
            writeAll(clientFD, Data((header + body).utf8))
        case .prematureEOF:
            let body = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n"
            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + "Connection: close\r\n\r\n"
            writeAll(clientFD, Data((header + body).utf8))
        case .endpointTable(let table):
            dispatchEndpointTable(clientFD, request: parsed, table: table)
        }
    }

    private func dispatchEndpointTable(
        _ fd: Int32,
        request: CapturedRequest,
        table: EndpointTable
    ) {
        let routeMethod: RouteMethod
        switch request.method.uppercased() {
        case "GET": routeMethod = .get
        case "POST": routeMethod = .post
        case "DELETE": routeMethod = .delete
        default:
            sendStatusJSON(fd, status: 405, body: Data("{\"error\":\"method_not_allowed\",\"code\":\"method_not_allowed\"}".utf8))
            return
        }

        let pathOnly: String
        let query: String?
        if let qIdx = request.path.firstIndex(of: "?") {
            pathOnly = String(request.path[..<qIdx])
            query = String(request.path[request.path.index(after: qIdx)...])
        } else {
            pathOnly = request.path
            query = nil
        }

        guard let (endpoint, params) = table.match(method: routeMethod, path: pathOnly) else {
            sendStatusJSON(fd, status: 404, body: Data("{\"error\":\"not_found\",\"code\":\"not_found\"}".utf8))
            return
        }

        let semaphore = DispatchSemaphore(value: 0)
        var status = 500
        var responseBody = Data()
        Task {
            do {
                let wire = try await endpoint.handler(
                    WireRequest(body: request.body, pathParameters: params, query: query)
                )
                status = wire.status
                responseBody = wire.body
            } catch let error as WireError {
                status = error.status
                let payload = ["error": error.message, "code": error.code]
                responseBody = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
            } catch let error as GuardError {
                status = error.httpStatus
                let payload = ["error": error.localizedDescription, "code": error.wireCode]
                responseBody = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
            } catch {
                status = 500
                let payload = ["error": error.localizedDescription, "code": "internal_error"]
                responseBody = (try? JSONSerialization.data(withJSONObject: payload)) ?? Data()
            }
            semaphore.signal()
        }
        semaphore.wait()
        sendStatusJSON(fd, status: status, body: responseBody)
    }

    private func sendStatusJSON(_ fd: Int32, status: Int, body: Data) {
        let header = "HTTP/1.1 \(status) Status\r\nContent-Type: application/json\r\n"
            + "Content-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        writeAll(fd, Data(header.utf8) + body)
    }

    private func readHTTPRequest(_ fd: Int32) -> Data? {
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 65_536)
        var headerEndIndex: Int?
        var expectedBodyLength = 0
        let delimiter = Data("\r\n\r\n".utf8)

        while true {
            let n = recv(fd, &chunk, chunk.count, 0)
            if n <= 0 { break }
            buffer.append(contentsOf: chunk[0..<n])

            if headerEndIndex == nil, let range = buffer.range(of: delimiter) {
                headerEndIndex = range.upperBound
                let headerStr = String(data: buffer[..<range.lowerBound], encoding: .utf8) ?? ""
                for line in headerStr.split(separator: "\r\n") {
                    let lower = line.lowercased()
                    if lower.hasPrefix("content-length:") {
                        let value = line.split(separator: ":", maxSplits: 1).last?
                            .trimmingCharacters(in: .whitespaces) ?? "0"
                        expectedBodyLength = Int(value) ?? 0
                    }
                }
            }

            if let bodyStart = headerEndIndex, buffer.count >= bodyStart + expectedBodyLength {
                break
            }
        }
        return buffer.isEmpty ? nil : buffer
    }

    private func parseRequest(_ raw: Data) -> CapturedRequest {
        let delimiter = Data("\r\n\r\n".utf8)
        let headerData: Data
        let bodyData: Data
        if let range = raw.range(of: delimiter) {
            headerData = raw[..<range.lowerBound]
            bodyData = raw[range.upperBound...]
        } else {
            headerData = raw
            bodyData = Data()
        }
        let headerText = String(data: headerData, encoding: .utf8) ?? ""
        let lines = headerText.components(separatedBy: "\r\n")
        let requestParts = (lines.first ?? "").split(separator: " ")
        let method = requestParts.first.map(String.init) ?? "POST"
        let path = requestParts.count > 1 ? String(requestParts[1]) : "/"
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            if let colon = line.firstIndex(of: ":") {
                let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
                let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                headers[key] = value
            }
        }
        return CapturedRequest(
            method: method,
            path: path,
            headers: headers,
            body: bodyData,
            rawBytes: raw
        )
    }

    private func sendAutoJSON(_ fd: Int32, path: String) {
        let jsonBody: String
        if path.contains("/v1/messages") {
            jsonBody = #"{"id":"msg_1","type":"message","role":"assistant","#
                + #""content":[{"type":"text","text":"ok-anthropic"}],"#
                + #""stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":4}}"#
        } else if path.contains("/converse") {
            jsonBody = #"{"output":{"message":{"role":"assistant","#
                + #""content":[{"text":"ok-bedrock"}]}},"stopReason":"end_turn","#
                + #""usage":{"inputTokens":10,"outputTokens":5,"totalTokens":15}}"#
        } else {
            jsonBody = #"{"id":"chatcmpl_1","object":"chat.completion","#
                + #""choices":[{"index":0,"message":{"role":"assistant","#
                + #""content":"ok-openai"},"finish_reason":"stop"}],"#
                + #""usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14}}"#
        }
        let payload = Data(jsonBody.utf8)
        let header = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + "Content-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
        writeAll(fd, Data(header.utf8) + payload)
    }

    private func sendAutoSSE(_ fd: Int32, path: String) {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            + "Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        guard writeAll(fd, Data(header.utf8)) else { return }

        let frames: [String]
        if path.contains("/v1/messages") {
            frames = [
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\","
                    + "\"delta\":{\"type\":\"text_delta\",\"text\":\"hello \"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\","
                    + "\"delta\":{\"type\":\"text_delta\",\"text\":\"anthropic\"}}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\","
                    + "\"delta\":{\"stop_reason\":\"end_turn\"},"
                    + "\"usage\":{\"input_tokens\":8,\"output_tokens\":2}}\n\n",
            ]
        } else if path.contains("/converse") {
            frames = [
                "data: {\"contentBlockDelta\":{\"delta\":{\"text\":\"hello \"}}}\n\n",
                "data: {\"contentBlockDelta\":{\"delta\":{\"text\":\"bedrock\"}}}\n\n",
                "data: {\"metadata\":{\"usage\":{\"inputTokens\":6,\"outputTokens\":2,\"totalTokens\":8}}}\n\n",
                "data: {\"messageStop\":{\"stopReason\":\"end_turn\"}}\n\n",
            ]
        } else {
            frames = [
                "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"world\"},\"finish_reason\":\"stop\"}],"
                    + "\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}\n\n",
                "data: [DONE]\n\n",
            ]
        }
        for frame in frames {
            guard writeAll(fd, Data(frame.utf8)) else { break }
        }
    }

    private func sendSlowDripSSE(_ fd: Int32, path: String, chunkCount: Int, intervalMs: UInt64) {
        let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            + "Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        guard writeAll(fd, Data(header.utf8)) else { return }

        for idx in 0..<chunkCount {
            let line: String
            if path.contains("/v1/messages") {
                line = "data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"chunk-\(idx) \"}}\n\n"
            } else {
                line = "data: {\"choices\":[{\"delta\":{\"content\":\"chunk-\(idx) \"},\"finish_reason\":null}]}\n\n"
            }
            if !writeAll(fd, Data(line.utf8)) {
                return
            }
            usleep(useconds_t(intervalMs * 1_000))
        }
        let end = "data: [DONE]\n\n"
        _ = writeAll(fd, Data(end.utf8))
    }

    @discardableResult
    private func writeAll(_ fd: Int32, _ data: Data) -> Bool {
        data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return true }
            var remaining = data.count
            var offset = 0
            while remaining > 0 {
                let written = Darwin.send(fd, base.advanced(by: offset), remaining, 0)
                if written <= 0 {
                    return false
                }
                remaining -= written
                offset += written
            }
            return true
        }
    }
}
