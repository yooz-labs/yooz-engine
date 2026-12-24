import EngineCore
import Foundation
import Speech
import XCTest
@testable import AppleSTTModule
import YoozEngineClient
@testable import YoozEngineInProcess

/// Apple Speech must never send audio to Apple's servers.
///
/// Uses the real recognizers of this Mac. Every refusal here is decided before
/// a recognition request exists, so no test hands audio to the Speech
/// framework; the buffers are silence in case that ever regresses. Needs no
/// Speech Recognition permission: on-device support is checked first.
final class AppleSpeechOnDeviceOnlyTests: XCTestCase {
    private static let silence = [Float](repeating: 0, count: 1600)

    /// A language the engine offers for Apple Speech that this Mac cannot
    /// recognize on-device. Skips on a Mac with every model installed, where
    /// no request can be refused.
    private func languageWithoutOnDeviceModel() throws -> AppleSTTLanguage {
        let language = AppleSTTLanguage.allCases.first {
            // Must also exist in the SDK's `STTLanguage` to be requestable.
            STTLanguage(rawValue: $0.rawValue) != nil
                && SFSpeechRecognizer(locale: Locale(identifier: $0.bcp47))?.supportsOnDeviceRecognition == false
        }
        guard let language else {
            throw XCTSkip(
                "This Mac has an on-device model for every Apple Speech language, so nothing can be refused. "
                    + "Run on a Mac without one of them to cover the refusal."
            )
        }
        return language
    }

    private func assertRefused(
        file: StaticString = #filePath,
        line: UInt = #line,
        _ operation: () async throws -> Void
    ) async {
        do {
            try await operation()
            XCTFail("expected an on-device refusal", file: file, line: line)
        } catch let YoozEngineError.serverError(statusCode, code, _) {
            XCTAssertEqual(statusCode, 501, file: file, line: line)
            XCTAssertEqual(code, STTErrorCode.onDeviceModelUnavailable, file: file, line: line)
        } catch {
            XCTFail("expected a typed serverError, got \(error)", file: file, line: line)
        }
    }

    // MARK: - Request construction

    func testEveryRecognizerIsRefusedOrRequiresOnDeviceRecognition() throws {
        let locales = SFSpeechRecognizer.supportedLocales()
        XCTAssertFalse(locales.isEmpty)
        for locale in locales {
            guard let recognizer = SFSpeechRecognizer(locale: locale) else { continue }
            let id = locale.identifier
            do {
                let request = try AppleSTTBackend.makeOnDeviceRequest(for: recognizer, localeIdentifier: id)
                XCTAssertTrue(recognizer.supportsOnDeviceRecognition, "\(id) has no on-device model but got a request")
                XCTAssertTrue(request.requiresOnDeviceRecognition, "\(id) request may use Apple's servers")
            } catch AppleSTTError.onDeviceModelUnavailable(let refused) {
                XCTAssertFalse(recognizer.supportsOnDeviceRecognition, "\(id) refused despite an on-device model")
                XCTAssertEqual(refused, id)
            }
        }
    }

    // MARK: - Engine

    func testBackendRefusesLanguageWithoutOnDeviceModel() async throws {
        let locale = try languageWithoutOnDeviceModel().bcp47
        XCTAssertFalse(AppleSTTBackend.isAvailable(localeIdentifier: locale))
        do {
            _ = try await AppleSTTBackend(localeIdentifier: locale).transcribe(samples: Self.silence)
            XCTFail("expected onDeviceModelUnavailable")
        } catch AppleSTTError.onDeviceModelUnavailable(let refused) {
            XCTAssertEqual(refused, locale)
        }
    }

    // MARK: - Transports

    func testInProcessLoadBatchAndStreamReportTheTypedRefusal() async throws {
        try await assertAllRoutesRefuse(client: .inProcess())
    }

    func testRefusalKeepsItsCodeOverRealXPCConnection() async throws {
        let listener = NSXPCListener.anonymous()
        let delegate = XPCServiceListenerDelegate { XPCServiceHandler(transport: InProcessTransport()) }
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }
        let connection = NSXPCConnection(listenerEndpoint: listener.endpoint)
        try await assertAllRoutesRefuse(client: YoozEngineClient(transport: XPCTransport(connection: connection)))
        withExtendedLifetime(delegate) {}
    }

    /// The model can disappear after a stream started. Closing the stream then
    /// must report the refusal, not transcribe through Apple's servers.
    func testEndOfStreamReportsTheRefusal() async throws {
        let backend = AppleSTTBackend(localeIdentifier: try languageWithoutOnDeviceModel().bcp47)
        let session = InProcessSTTStreamSession(backend: .apple(AppleSTTEngine(startedWith: backend)))
        try await session.sendAudio(Self.silence)
        session.close()

        await assertRefused {
            while let result = try await session.receive() {
                XCTAssertFalse(result.isFinal, "a refused stream must not produce a final result")
            }
        }
    }

    /// The Lite variant binds its own endpoints instead of `STTEndpoints`.
    func testLiteBatchRefusesAndLiteLanguagesDoNotOfferIt() async throws {
        let language = try languageWithoutOnDeviceModel()
        await ModuleRegistry.shared.register(AppleSTTEngine.shared)
        let table = EndpointTable.trusted(AppleSTTEndpoints.liteEndpoints())

        let batch = try XCTUnwrap(table.match(method: .post, path: "/v1/stt/batch"))
        let request = BatchSTTRequest(
            samples: Self.silence, language: language.rawValue, expectedBackend: "apple_stt"
        )
        for body in [try JSONEncoder().encode(request), try request.encodeBinaryWire()] {
            do {
                _ = try await batch.endpoint.handler(WireRequest(body: body, query: nil))
                XCTFail("expected an on-device refusal")
            } catch let error as WireError {
                XCTAssertEqual(error.status, 501)
                XCTAssertEqual(error.code, STTErrorCode.onDeviceModelUnavailable)
            }
        }

        let languages = try XCTUnwrap(table.match(method: .get, path: "/v1/stt/languages"))
        let response = try await languages.endpoint.handler(WireRequest(body: Data(), query: nil))
        let listed = try JSONDecoder().decode(STTLanguagesResponse.self, from: response.body).languages
        XCTAssertEqual(listed.first { $0.code == language.rawValue }?.implemented, false)
    }

    private func assertAllRoutesRefuse(client: YoozEngineClient) async throws {
        let code = try languageWithoutOnDeviceModel().rawValue
        let language = try XCTUnwrap(STTLanguage(rawValue: code))
        try await client.connect()
        _ = try await client.stt.setEngine(id: "apple_stt", preload: false)

        await assertRefused { _ = try await client.stt.loadModel(language: language) }
        await assertRefused {
            _ = try await client.stt.transcribeBinary(
                audioSamples: Self.silence, language: language, expectedBackend: "apple_stt"
            )
        }
        await assertRefused {
            _ = try await client.stt.batchTranscribeAligned(audioSamples: Self.silence, language: language)
        }
        await assertRefused {
            _ = try await client.transport.openSTTStream(language: code, mode: "normal", context: nil)
        }

        // Restore the default so test ordering cannot strand the singleton.
        _ = try await client.stt.setEngine(id: "parakeet", preload: false)
    }

    func testOnlyTheOnDeviceRefusalMapsToTheTypedCode() {
        XCTAssertEqual(
            AppleSTTEndpoints.onDeviceRefusal(for: AppleSTTError.onDeviceModelUnavailable(locale: "de-DE"))?.code,
            STTErrorCode.onDeviceModelUnavailable
        )
        XCTAssertNil(AppleSTTEndpoints.onDeviceRefusal(for: AppleSTTError.recognizerUnavailable(locale: "fa-IR")))
        XCTAssertNil(AppleSTTEndpoints.onDeviceRefusal(for: AppleSTTError.recognitionFailed("boom")))
    }
}
