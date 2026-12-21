// StructurePipelineTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import XCTest
import YoozEngineWire
@testable import LLMModule

/// CPU-only unit tests for Stage-0/1/2A/3 structure pipeline, shared-base
/// 4-bit adapter resolution, dual Hot-KV prewarming, and wire backward
/// compatibility. Zero Metal GPU inference.
final class StructurePipelineTests: XCTestCase {

    // MARK: - Stage0StructureGate

    func testStage0SkipsPlainProseTerminalEmptyAndOffMode() {
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "The meeting is tomorrow at two pm and I think we should prepare the slides.",
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true
            ),
            .skip
        )

        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "First check git status, second run the tests, new paragraph done.",
                scenario: "terminal",
                mode: .smart,
                isPushToTalk: true
            ),
            .skip
        )

        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "   \n  ",
                scenario: "email",
                mode: .smart,
                isPushToTalk: true
            ),
            .skip
        )

        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "First buy milk, second call Bob, new paragraph thanks.",
                scenario: "email",
                mode: .off,
                isPushToTalk: true
            ),
            .skip
        )
    }

    func testStage0ExplicitSplitEnglishPersianArabicAndLiteralNPRejection() {
        let paragraphDecision = Stage0StructureGate.decide(
            text: "Hello team, new paragraph please review the release notes.",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: false
        )
        XCTAssertEqual(
            paragraphDecision,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["Hello team", "please review the release notes."],
                tail: nil
            ))
        )

        let persianDecision = Stage0StructureGate.decide(
            text: "سلام تیم پاراگراف جدید لطفاً گزارش را بررسی کنید",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            persianDecision,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["سلام تیم", "لطفاً گزارش را بررسی کنید"],
                tail: nil
            ))
        )

        let arabicDecision = Stage0StructureGate.decide(
            text: "مرحبا بالفريق فقرة جديدة يرجى مراجعة التقرير",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            arabicDecision,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["مرحبا بالفريق", "يرجى مراجعة التقرير"],
                tail: nil
            ))
        )

        // Clause-boundary "new line" (EN/FA/AR) splits cleanly
        let clauseNewLine = Stage0StructureGate.decide(
            text: "Hey Alice, new line Please send the updated invoice.",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            clauseNewLine,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["Hey Alice", "Please send the updated invoice."],
                tail: nil
            ))
        )

        let persianClauseLine = Stage0StructureGate.decide(
            text: "بخش اول تمام شد خط جدید بخش دوم را شروع کن",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            persianClauseLine,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["بخش اول تمام شد", "بخش دوم را شروع کن"],
                tail: nil
            ))
        )

        let arabicClauseLine = Stage0StructureGate.decide(
            text: "انتهى الجزء الأول سطر جديد ابدأ الجزء الثاني",
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        XCTAssertEqual(
            arabicClauseLine,
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["انتهى الجزء الأول", "ابدأ الجزء الثاني"],
                tail: nil
            ))
        )

        // Terminal skips even explicit paragraph cues
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "echo hello new paragraph echo world",
                scenario: "terminal",
                mode: .explicit,
                isPushToTalk: true
            ),
            .skip
        )

        // Literal NP frames MUST NOT split
        let literalCases = [
            "We need a new line of code in the parser function.",
            "Please add a new line at the bottom of the file.",
            "Check the new line before deploying to production.",
            "There is a new line character at the end.",
            "لطفاً یک خط جدید در فایل اضافه کن",
            "أضف سطر جديد في نهاية الملف",
        ]
        for sample in literalCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "code_editor",
                    mode: .explicit,
                    isPushToTalk: true
                ),
                .skip,
                "Literal NP frame must not split: \(sample)"
            )
        }
    }

    func testStage0SmartTriggersENARFAAndToggleNeverRunsStage1() {
        let smartTriggers = [
            "First check the logs, second restart the worker, third notify the team.",
            "Make this a bullet list buy milk grab eggs and get bread.",
            "Number one review the PR and number two deploy staging.",
            "We have three priorities for today: fix auth, ship docs, and test CI.",
            "اول لاگ ها را چک کن دوم سرور را ریستارت کن سوم تست بگیر",
            "سه تا نکته مهم داریم اول سرعت دوم دقت سوم امنیت",
            "أولاً راجع الخطة وثانياً ابدأ التنفيذ فوراً",
            "لدينا ثلاث نقاط مهمة للمراجعة اليوم قبل الإطلاق",
            "Item one period item two colon check status",
        ]

        for sample in smartTriggers {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "email",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .runStage1Model,
                "Expected .runStage1Model for PTT smart trigger: \(sample)"
            )

            // Toggle mode (isPushToTalk == false) must NEVER return .runStage1Model
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "email",
                    mode: .smart,
                    isPushToTalk: false
                ),
                .skip,
                "Toggle mode must never run Stage-1 for: \(sample)"
            )

            // Explicit mode must NEVER return .runStage1Model
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "email",
                    mode: .explicit,
                    isPushToTalk: true
                ),
                .skip,
                "Explicit mode must never run Stage-1 for: \(sample)"
            )
        }

        // Literal cue nouns & plain prose stay .skip even in smart PTT
        let proseCases = [
            "There is a grace period of thirty days before billing starts.",
            "The bullet train from Tokyo to Kyoto runs every ten minutes.",
            "At first I thought it was broken but it worked fine.",
            "We need a third party audit before the fourth quarter ends.",
            "Short first second", // < 6 words
        ]
        for sample in proseCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .skip,
                "Plain prose/literal cue noun must skip Stage-1: \(sample)"
            )
        }
    }

    func testStage0DirectParagraphAndLineCommandsIncludingLiveLogUtterances() {
        // Real build 86 live log 613E5A1B: standalone sentence-bounded "Paragraph."
        let liveLog613E5A1B =
            "We're gonna start with uh one plan and then we will go for the next phase. Paragraph. " +
            "The plan is to have a notes app."
        let expected613E5A1B = StructuredUtterancePlan(
            kind: .paragraphs,
            lead: nil,
            items: [
                "We're gonna start with uh one plan and then we will go for the next phase.",
                "The plan is to have a notes app.",
            ],
            tail: nil
        )
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: liveLog613E5A1B,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true
            ),
            .explicitSplit(expected613E5A1B)
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: liveLog613E5A1B, plan: expected613E5A1B))

        // Real build 86 live log B6F8FE3D: Parakeet near-miss "Real paragraph."
        let liveLogB6F8FE3D =
            "At its peak I had four cloud subscriptions. Real paragraph. " +
            "Then however it is I find it hypocritical and sad."
        let expectedB6F8FE3D = StructuredUtterancePlan(
            kind: .paragraphs,
            lead: nil,
            items: [
                "At its peak I had four cloud subscriptions.",
                "Then however it is I find it hypocritical and sad.",
            ],
            tail: nil
        )
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: liveLogB6F8FE3D,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true
            ),
            .explicitSplit(expectedB6F8FE3D)
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: liveLogB6F8FE3D, plan: expectedB6F8FE3D))

        // Direct "new paragraph.", "next paragraph", and "next line" commands
        let directCases: [(raw: String, items: [String])] = [
            (
                "First section is done. New paragraph. Second section begins now.",
                ["First section is done.", "Second section begins now."]
            ),
            (
                "Thanks for the update, next paragraph please send the revised budget.",
                ["Thanks for the update", "please send the revised budget."]
            ),
            (
                "Dear team, next line Please find the quarterly summary attached.",
                ["Dear team", "Please find the quarterly summary attached."]
            ),
            (
                "Line one is ready. Next line. Line two starts here.",
                ["Line one is ready.", "Line two starts here."]
            ),
            (
                "First sentence. Paragraph. Paragraph. Second sentence.",
                ["First sentence.", "Second sentence."]
            ),
            (
                "First sentence. Real paragraph. Real paragraph. Second sentence.",
                ["First sentence.", "Second sentence."]
            ),
            (
                "First sentence. New paragraph! Second sentence.",
                ["First sentence.", "Second sentence."]
            ),
            (
                "First section. Next line? Second section.",
                ["First section.", "Second section."]
            ),
        ]

        for sample in directCases {
            let expectedPlan = StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: sample.items,
                tail: nil
            )
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample.raw,
                    scenario: "email",
                    mode: .explicit,
                    isPushToTalk: false
                ),
                .explicitSplit(expectedPlan),
                "Expected explicit paragraph/line split for: \(sample.raw)"
            )
            XCTAssertTrue(
                StructureLosslessGuard.verify(raw: sample.raw, plan: expectedPlan),
                "Lossless guard must pass for: \(sample.raw)"
            )
        }
    }

    func testStage0DirectRepeatedBulletCommandsWithAndWithoutLead() {
        struct BulletCase {
            let raw: String
            let lead: String?
            let items: [String]
        }

        let cases: [BulletCase] = [
            BulletCase(
                raw: "Bullet point check CI. Bullet point merge PR.",
                lead: nil,
                items: ["check CI.", "merge PR."]
            ),
            BulletCase(
                raw: "Action items: bullet point review the PR, next bullet deploy staging, next item notify the team.",
                lead: "Action items:",
                items: ["review the PR", "deploy staging", "notify the team."]
            ),
            BulletCase(
                raw: "For today, next item buy milk, next item call Bob.",
                lead: "For today",
                items: ["buy milk", "call Bob."]
            ),
            BulletCase(
                raw: "Here is the plan. Bullet point. Fix the parser. Next bullet. Add unit tests.",
                lead: "Here is the plan.",
                items: ["Fix the parser.", "Add unit tests."]
            ),
            BulletCase(
                raw: "Bullet point! Check CI. Bullet point! Merge PR.",
                lead: nil,
                items: ["Check CI.", "Merge PR."]
            ),
        ]

        for sample in cases {
            let expectedPlan = StructuredUtterancePlan(
                kind: .bullet,
                lead: sample.lead,
                items: sample.items,
                tail: nil
            )
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample.raw,
                    scenario: "email",
                    mode: .explicit,
                    isPushToTalk: false
                ),
                .explicitSplit(expectedPlan),
                "Expected explicit bullet split for: \(sample.raw)"
            )
            XCTAssertTrue(
                StructureLosslessGuard.verify(raw: sample.raw, plan: expectedPlan),
                "Lossless guard must pass for bullet split: \(sample.raw)"
            )
        }

        // Single bullet marker does NOT deterministic-split in explicit mode
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "Bullet point check CI and merge PR.",
                scenario: "email",
                mode: .explicit,
                isPushToTalk: true
            ),
            .skip
        )

        // 2+ bullet markers in literal-NP prose must NOT split in explicit mode
        let literalMultiBulletCases = [
            "Read next bullet carefully. Check next bullet twice.",
            "Bring next item to the table, and leave next item to Sam.",
            "She made a good bullet point and another bullet point.",
        ]
        for sample in literalMultiBulletCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .explicit,
                    isPushToTalk: true
                ),
                .skip,
                "Literal NP prose with 2+ bullet phrases must stay .skip: \(sample)"
            )
        }

        // Preserve ".txt" when dot is not followed by whitespace/EOS (e.g. "new line.txt")
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "First part, new line.txt is updated.",
                scenario: "code_editor",
                mode: .explicit,
                isPushToTalk: true
            ),
            .explicitSplit(StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["First part", ".txt is updated."],
                tail: nil
            ))
        )
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "Create a new line.txt file in the repo.",
                scenario: "code_editor",
                mode: .explicit,
                isPushToTalk: true
            ),
            .skip
        )

        // Newline and CRLF-separated "Real paragraph." must pass both Stage-0 and StructureLosslessGuard.
        for separator in ["\n", "\r\n"] {
            let sample = "First sentence.\(separator)Real paragraph. Second sentence."
            let expectedPlan = StructuredUtterancePlan(
                kind: .paragraphs,
                lead: nil,
                items: ["First sentence.", "Second sentence."],
                tail: nil
            )
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .explicitSplit(expectedPlan)
            )
            XCTAssertTrue(StructureLosslessGuard.verify(raw: sample, plan: expectedPlan))
        }

        // Paragraph split takes precedence when both paragraph and bullet cues exist
        let mixed = "Intro text. New paragraph. Bullet point check CI. Bullet point merge PR."
        let mixedDecision = Stage0StructureGate.decide(
            text: mixed,
            scenario: "email",
            mode: .explicit,
            isPushToTalk: true
        )
        if case .explicitSplit(let plan) = mixedDecision {
            XCTAssertEqual(plan.kind, .paragraphs)
            XCTAssertTrue(StructureLosslessGuard.verify(raw: mixed, plan: plan))
        } else {
            XCTFail("Expected .explicitSplit(.paragraphs), got \(mixedDecision)")
        }
    }

    func testStage0BroadenedSmartTriggersAndLiteralNPFalseTriggerRejection() {
        // Real build 86 live log E8A2B0C6 + broadened EN/FA/AR Stage-1 smart triggers
        let smartCases = [
            "Uh let's make a list. A buy milk. B call Bob. C send the report.",
            "Insert bullet points: buy milk, call Bob, and send the report.",
            "Make a bullet list: review the PR, run tests, and ship it.",
            "Numbered list: clone the repo, build the app, and verify logs.",
            "Please split this text into paragraphs so it reads more cleanly.",
            "این متن را به دو پاراگراف جدا تقسیم کن لطفاً",
            "قسم هذا النص إلى فقرة أولى وثانية من فضلك",
        ]

        for sample in smartCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .runStage1Model,
                "Expected .runStage1Model in smart PTT for: \(sample)"
            )
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .smart,
                    isPushToTalk: false
                ),
                .skip,
                "Toggle mode must skip Stage-1 for: \(sample)"
            )
        }

        // Negative / literal-NP phrases MUST stay .skip in both explicit and smart PTT
        let literalNPCases = [
            "Write a paragraph about cats.",
            "Write a paragraph about cats and dogs.",
            "Write a paragraph. It should be short.",
            "Read the next paragraph carefully.",
            "Read the next paragraph carefully before answering.",
            "That is a real paragraph of text.",
            "Add a new line of code.",
            "Take a look at the next line.",
            "She made a good bullet point in the meeting.",
            "She made a good bullet point and another bullet point.",
            "The next item is already on the schedule for tomorrow.",
            "یک پاراگراف درباره گربه ها بنویس",
            "اكتب فقرة عن القطط من فضلك",
        ]

        for sample in literalNPCases {
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .explicit,
                    isPushToTalk: true
                ),
                .skip,
                "Literal NP must stay .skip in explicit mode: \(sample)"
            )
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: sample,
                    scenario: "prose",
                    mode: .smart,
                    isPushToTalk: true
                ),
                .skip,
                "Literal NP must stay .skip in smart PTT mode: \(sample)"
            )
        }

        // Anchored "real" cue guard must still reject dropping content word "real" outside
        // a sentence-bounded "Real paragraph." cue frame
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "first there is a real problem second fix it",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["there is a problem", "fix it"]
                )
            ),
            "Dropping content word 'real' outside sentence-bounded 'Real paragraph.' must be rejected"
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "first write a real paragraph of text second review it",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["write a paragraph of text", "review it"]
                )
            ),
            "Dropping 'real' inside 'a real paragraph of text' must be rejected"
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "Real paragraph count is three. Next sentence is short.",
                plan: StructuredUtterancePlan(
                    kind: .paragraphs,
                    items: ["paragraph count is three.", "Next sentence is short."]
                )
            ),
            "Dropping 'real' in 'Real paragraph count is three' (no cue punctuation after paragraph) must be rejected"
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "Wait, real paragraph. Quality matters here.",
                plan: StructuredUtterancePlan(
                    kind: .paragraphs,
                    items: ["Wait,", "Quality matters here."]
                )
            ),
            "Dropping 'real' after comma (not sentence boundary) must be rejected"
        )
    }

    // MARK: - Stage-1 JSON Parser

    func testParseStructuredPlanStrictDecodeAndNormalization() {
        XCTAssertEqual(
            StructurePipeline.parseStructuredPlan(#"{"kind":"prose"}"#),
            StructuredUtterancePlan(kind: .prose, lead: nil, items: [], tail: nil)
        )

        let fenced = """
            ```json
            {"kind":"bullet","lead":"   ","items":["buy milk","  ","call Bob"],"tail":""}
            ```
            """
        XCTAssertEqual(
            StructurePipeline.parseStructuredPlan(fenced),
            StructuredUtterancePlan(
                kind: .bullet,
                lead: nil,
                items: ["buy milk", "call Bob"],
                tail: nil
            )
        )

        // Reject < 2 non-empty items on non-prose kinds
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"{"kind":"bullet","items":["only one"]}"#))
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"{"kind":"numbered","items":["one","   "]}"#))
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"{"kind":"paragraphs","items":[]}"#))

        // Reject non-JSON / trailing chatter (including after closing code fence)
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"Here is JSON: {"kind":"prose"}"#))
        XCTAssertNil(StructurePipeline.parseStructuredPlan("```json\n{\"kind\":\"prose\"}\n``` trailing chatter"))
        XCTAssertNil(StructurePipeline.parseStructuredPlan(#"["a","b"]"#))
    }

    // MARK: - StructureLosslessGuard

    func testLosslessGuardAcceptsValidPlansAndRejectsHallucinationsOrDrops() {
        // Always true for .prose
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "anything at all",
                plan: StructuredUtterancePlan(kind: .prose)
            )
        )

        // Valid bullet plan with framing/cue words dropped cleanly
        let rawBullet = "Make this a bullet list: first buy milk, second call Bob, and finally send the report."
        let validPlan = StructuredUtterancePlan(
            kind: .bullet,
            lead: nil,
            items: ["buy milk", "call Bob", "finally send the report."],
            tail: nil
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: rawBullet, plan: validPlan))

        // Stripped explicit list cue digits ("number 1", "bullet 2", "1.") pass while payload digits must survive
        let rawCueDigits = "1. transfer 500 dollars 2. email Alice at 3pm"
        let planWith500 = StructuredUtterancePlan(
            kind: .numbered,
            items: ["transfer 500 dollars", "email Alice at 3pm"]
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: rawCueDigits, plan: planWith500))

        let planDropped500 = StructuredUtterancePlan(
            kind: .numbered,
            items: ["transfer dollars", "email Alice at 3pm"]
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(raw: rawCueDigits, plan: planDropped500),
            "Dropping payload number 500 must be rejected"
        )

        // Hallucinated novel token rejected
        let hallucinatedPlan = StructuredUtterancePlan(
            kind: .bullet,
            items: ["buy almond milk", "call Bob"]
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(raw: "first buy milk second call Bob", plan: hallucinatedPlan),
            "Hallucinated token 'almond' must be rejected"
        )

        // Dropped payload word rejected
        let droppedPayloadPlan = StructuredUtterancePlan(
            kind: .bullet,
            items: ["buy", "call Bob"]
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(raw: "first buy milk second call Bob", plan: droppedPayloadPlan),
            "Dropping payload token 'milk' must be rejected"
        )

        // Explicit "bullet point" and "number one" cues allowed to drop
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "bullet point check CI bullet point merge PR",
                plan: StructuredUtterancePlan(kind: .bullet, items: ["check CI", "merge PR"])
            )
        )
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "number one check CI number two merge PR",
                plan: StructuredUtterancePlan(kind: .numbered, items: ["check CI", "merge PR"])
            )
        )

        // 95% non-cue content coverage threshold: 19/20 (95%) passes, 9/10 (90%) fails
        let twentyWords = [
            "alpha", "bravo", "charlie", "delta", "echo",
            "foxtrot", "golf", "hotel", "india", "juliet",
            "kilo", "lima", "mike", "november", "oscar",
            "papa", "quebec", "romeo", "sierra", "tango",
        ]
        let twentyRaw = "first " + twentyWords[0..<10].joined(separator: " ")
            + " second " + twentyWords[10..<20].joined(separator: " ")
        let nineteenPlan = StructuredUtterancePlan(
            kind: .bullet,
            items: [
                twentyWords[0..<10].joined(separator: " "),
                twentyWords[10..<19].joined(separator: " "),
            ]
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: twentyRaw, plan: nineteenPlan))

        let tenRaw = "first alpha beta gamma delta epsilon second zeta eta theta iota kappa"
        let ninePlan = StructuredUtterancePlan(
            kind: .bullet,
            items: ["alpha beta gamma delta epsilon", "zeta eta theta iota"]
        )
        XCTAssertFalse(StructureLosslessGuard.verify(raw: tenRaw, plan: ninePlan))

        // Negation safety: "no" must never drop outside anchored "no wait" / "no <1..20>"
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "first there is no backup plan second ship it now",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["there is backup plan", "ship it now"]
                )
            ),
            "Dropping negation 'no' must be rejected"
        )
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "first ship no wait sixty units second notify team",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["ship sixty units", "notify team"]
                )
            )
        )

        // Small non-cue digits ("1 mg", "2 servers"), "(or 2).", "8080:", "500.", "order number 4521" must survive
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "first take 1 mg daily second restart 2 servers",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["take mg daily", "restart servers"]
                )
            )
        )
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "bullet 1 take 1 mg daily bullet 2 restart 2 servers",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["take 1 mg daily", "restart 2 servers"]
                )
            )
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "First transfer 500. Second email Bob.",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["transfer", "email Bob."]
                )
            )
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "first check order number 4521 second check port 8080: third pick 1 (or 2).",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["check order number", "check port", "pick 1."]
                )
            )
        )

        // Persian/Arabic ZWNJ, ي/ك normalization, and Unicode digits ۵۰۰ / ٥٠٠
        XCTAssertTrue(
            StructureLosslessGuard.verify(
                raw: "اول می\u{200C}خواهم كتاب را بخوانم دوم با يك دوست صحبت كنم",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["میخواهم کتاب را بخوانم", "با یک دوست صحبت کنم"]
                )
            )
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "اول ۵۰۰ تومان بفرست دوم به علی زنگ بزن",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["تومان بفرست", "به علی زنگ بزن"]
                )
            ),
            "Dropped Persian digits ۵۰۰ must be rejected"
        )
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "أولاً أرسل ٥٠٠ دولار ثانياً راسل علي",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["أرسل دولار", "راسل علي"]
                )
            ),
            "Dropped Arabic digits ٥٠٠ must be rejected"
        )
    }

    // MARK: - StructuredFormatRenderer

    func testStructuredFormatRendererAcrossStylesAndScenarios() {
        let bulletPlan = StructuredUtterancePlan(
            kind: .bullet,
            lead: "Action items:",
            items: ["- Buy milk.", "• Call Bob.", "- 1. Send report."],
            tail: "Thanks!"
        )

        // Markdown default
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: bulletPlan.lead,
                polishedItems: bulletPlan.items,
                polishedTail: bulletPlan.tail,
                scenario: "email",
                bulletStyle: .markdown
            ),
            "Action items:\n- Buy milk.\n- Call Bob.\n- Send report.\n\nThanks!"
        )

        // Auto: email/prose -> "• ", code_editor/chat -> "- "
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: nil,
                polishedItems: ["Buy milk.", "Call Bob."],
                polishedTail: nil,
                scenario: "email",
                bulletStyle: .auto
            ),
            "• Buy milk.\n• Call Bob."
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: nil,
                polishedItems: ["Buy milk.", "Call Bob."],
                polishedTail: nil,
                scenario: "prose",
                bulletStyle: .auto
            ),
            "• Buy milk.\n• Call Bob."
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: bulletPlan,
                polishedLead: nil,
                polishedItems: ["Fix parser.", "Add tests."],
                polishedTail: nil,
                scenario: "code_editor",
                bulletStyle: .auto
            ),
            "- Fix parser.\n- Add tests."
        )

        // Bullet style -> "• " for .bullet, "1. " for .numbered
        let numberedPlan = StructuredUtterancePlan(
            kind: .numbered,
            lead: "Steps:",
            items: ["1. Clone repo.", "2) Build target.", "2026 roadmap check."],
            tail: nil
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: numberedPlan,
                polishedLead: numberedPlan.lead,
                polishedItems: numberedPlan.items,
                polishedTail: nil,
                scenario: "chat",
                bulletStyle: .bullet
            ),
            "Steps:\n1. Clone repo.\n2. Build target.\n3. 2026 roadmap check."
        )

        // Paragraphs
        let paragraphPlan = StructuredUtterancePlan(
            kind: .paragraphs,
            items: ["First paragraph.", "Second paragraph."]
        )
        XCTAssertEqual(
            StructuredFormatRenderer.render(
                plan: paragraphPlan,
                polishedLead: nil,
                polishedItems: paragraphPlan.items,
                polishedTail: nil,
                scenario: "prose",
                bulletStyle: .markdown
            ),
            "First paragraph.\n\nSecond paragraph."
        )

        // Terminal ALWAYS flattens to single-line prose (never emits \n or \r)
        let terminalOut = StructuredFormatRenderer.render(
            plan: bulletPlan,
            polishedLead: "Run these:\r\n",
            polishedItems: ["git status\r", "swift test"],
            polishedTail: "Done.",
            scenario: "terminal",
            bulletStyle: .markdown
        )
        XCTAssertFalse(terminalOut.contains("\n"))
        XCTAssertFalse(terminalOut.contains("\r"))
        XCTAssertEqual(terminalOut, "Run these: git status swift test Done.")
    }

    // MARK: - Wire DTO Backward Compatibility

    func testTouchUpRequestAndResponseCodableBackwardCompatibility() throws {
        // Legacy JSON decodes all new fields as nil
        let legacyReqJSON = #"{"text":"hello","mode":"standard","language":"en"}"#
        let decodedLegacyReq = try JSONDecoder().decode(
            TouchUpRequest.self,
            from: Data(legacyReqJSON.utf8)
        )
        XCTAssertNil(decodedLegacyReq.structureMode)
        XCTAssertNil(decodedLegacyReq.bulletStyle)
        XCTAssertNil(decodedLegacyReq.isPushToTalk)
        XCTAssertNil(decodedLegacyReq.enableLegacySpokenPunctuation)

        // Nil new fields are omitted on encode
        let minimalReq = TouchUpRequest(text: "hello", mode: .standard)
        let minimalReqObj = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(minimalReq)) as? [String: Any]
        )
        XCTAssertNil(minimalReqObj["structureMode"])
        XCTAssertNil(minimalReqObj["bulletStyle"])
        XCTAssertNil(minimalReqObj["isPushToTalk"])
        XCTAssertNil(minimalReqObj["enableLegacySpokenPunctuation"])

        // Populated round-trip
        let fullReq = TouchUpRequest(
            text: "first buy milk second call Bob",
            mode: .full,
            language: "en",
            contextScenario: "email",
            structureMode: "smart",
            bulletStyle: "auto",
            isPushToTalk: true,
            enableLegacySpokenPunctuation: false
        )
        let roundTrippedReq = try JSONDecoder().decode(
            TouchUpRequest.self,
            from: JSONEncoder().encode(fullReq)
        )
        XCTAssertEqual(roundTrippedReq, fullReq)

        // TouchUpResponse legacy decode + populated round-trip
        let legacyRespJSON = #"{"result":"Hello.","mode":"standard"}"#
        let decodedLegacyResp = try JSONDecoder().decode(
            TouchUpResponse.self,
            from: Data(legacyRespJSON.utf8)
        )
        XCTAssertNil(decodedLegacyResp.structureKind)
        XCTAssertNil(decodedLegacyResp.structureItemCount)
        XCTAssertNil(decodedLegacyResp.stage1Used)

        let fullResp = TouchUpResponse(
            result: "- Buy milk.\n- Call Bob.",
            mode: .full,
            processingTimeMs: 420,
            modelUsed: "yooz-quality-v3",
            warnings: nil,
            structureKind: "bullet",
            structureItemCount: 2,
            stage1Used: true
        )
        let roundTrippedResp = try JSONDecoder().decode(
            TouchUpResponse.self,
            from: JSONEncoder().encode(fullResp)
        )
        XCTAssertEqual(roundTrippedResp, fullResp)
    }

    // MARK: - Shared-Base 4-Bit Adapter Catalog & Resolution

    func testAdapterCatalogAndQualityLoadPlanResolution() async throws {
        XCTAssertTrue(EngineConfig.defaultSharedQualityAdaptersEnabled)
        XCTAssertTrue(EngineConfig.isSharedQualityAdaptersEnabled(environment: [:]))
        XCTAssertFalse(
            EngineConfig.isSharedQualityAdaptersEnabled(
                environment: [EngineConfig.sharedQualityAdaptersEnabledEnvVar: "0"]
            )
        )
        XCTAssertEqual(TouchUpModelSelection.yoozQuality.estimatedSize, 2460 * 1024 * 1024)

        let touchup = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-touchup"))
        XCTAssertEqual(touchup.baseModelID, "yooz-instruct-4b")
        XCTAssertEqual(touchup.huggingFaceID, "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B")
        XCTAssertEqual(touchup.estimatedSize, 16 * 1024 * 1024)

        let structure = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-structure"))
        XCTAssertEqual(structure.baseModelID, "yooz-instruct-4b")
        XCTAssertEqual(structure.huggingFaceID, "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
        XCTAssertEqual(structure.estimatedSize, 9 * 1024 * 1024)

        let tempHub = FileManager.default.temporaryDirectory
            .appendingPathComponent("quality-plan-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempHub, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempHub) }

        let savedHome = ProcessInfo.processInfo.environment["HF_HOME"]
        let savedHub = ProcessInfo.processInfo.environment["HF_HUB_CACHE"]
        let savedSharedFlag = ProcessInfo.processInfo.environment[EngineConfig.sharedQualityAdaptersEnabledEnvVar]
        defer {
            if let savedHome { setenv("HF_HOME", savedHome, 1) } else { unsetenv("HF_HOME") }
            if let savedHub { setenv("HF_HUB_CACHE", savedHub, 1) } else { unsetenv("HF_HUB_CACHE") }
            if let savedSharedFlag {
                setenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar, savedSharedFlag, 1)
            } else {
                unsetenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar)
            }
        }

        // 1. Default (sharedEnabled == true) with empty cache -> shared 4B base + both adapters HF
        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [:],
                hubCacheDirectory: tempHub
            ),
            .sharedBase(
                base: .huggingFace(id: "YoozLabs/Qwen3.5-4B-qat-lean-4bit-mlx"),
                touchUpAdapter: .huggingFace(id: "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B"),
                structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
            )
        )

        // 2. Explicit opt-out (=0) with empty cache -> legacy fused HF
        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [EngineConfig.sharedQualityAdaptersEnabledEnvVar: "0"],
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .huggingFace(id: "YoozLabs/Yooz-Quality-v3-Qwen3.5-4B"))
        )

        // 3. Upgrade path: legacy fused cached locally:
        //    - Default / sharedEnabled == true -> resolves .sharedBase(...) so existing users upgrade
        //      and isModelCached returns false (presents upgraded 2.4 GB download)
        //    - Explicit opt-out (=0) -> resolves .legacyFused(.localDirectory) and isModelCached == true
        //    - Offline fallback helper recovers .legacyFused(.localDirectory) when HF download fails
        let legacySnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Yooz-Quality-v3-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: legacySnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: legacySnapshot.appendingPathComponent("config.json"))
        try Data([1]).write(to: legacySnapshot.appendingPathComponent("model.safetensors"))

        let upgradePlan = MLXLLMBackend.resolveQualityLoadPlan(
            environment: [:],
            hubCacheDirectory: tempHub
        )
        XCTAssertEqual(
            upgradePlan,
            .sharedBase(
                base: .huggingFace(id: "YoozLabs/Qwen3.5-4B-qat-lean-4bit-mlx"),
                touchUpAdapter: .huggingFace(id: "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B"),
                structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
            )
        )
        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [EngineConfig.sharedQualityAdaptersEnabledEnvVar: "0"],
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .localDirectory(legacySnapshot))
        )
        XCTAssertEqual(
            MLXLLMBackend.resolveOfflineLegacyFallbackPlan(
                failedPlan: upgradePlan,
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .localDirectory(legacySnapshot))
        )
        let fakeLocalDir = tempHub.appendingPathComponent("fake-local")
        XCTAssertEqual(
            MLXLLMBackend.resolveOfflineLegacyFallbackPlan(
                failedPlan: .sharedBase(
                    base: .localDirectory(fakeLocalDir),
                    touchUpAdapter: .huggingFace(id: "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B"),
                    structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
                ),
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .localDirectory(legacySnapshot))
        )
        XCTAssertEqual(
            MLXLLMBackend.resolveOfflineLegacyFallbackPlan(
                failedPlan: .sharedBase(
                    base: .huggingFace(id: "YoozLabs/Qwen3.5-4B-qat-lean-4bit-mlx"),
                    touchUpAdapter: .localDirectory(fakeLocalDir),
                    structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
                ),
                hubCacheDirectory: tempHub
            ),
            .legacyFused(source: .localDirectory(legacySnapshot))
        )

        setenv("HF_HUB_CACHE", tempHub.path, 1)
        unsetenv("HF_HOME")
        unsetenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar)
        let qualityBackend = MLXLLMBackend.create(for: .yoozQuality)
        let legacyOnlyCachedByDefault = await qualityBackend.isModelCached
        XCTAssertFalse(legacyOnlyCachedByDefault)
        setenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar, "0", 1)
        let legacyOnlyCachedOptOut = await qualityBackend.isModelCached
        XCTAssertTrue(legacyOnlyCachedOptOut)
        unsetenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar)

        // 4. Shared 4B base cached locally while adapters missing + flag on -> reuses localBase
        let baseSnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Qwen3.5-4B-qat-lean-4bit-mlx/snapshots/main")
        try FileManager.default.createDirectory(at: baseSnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: baseSnapshot.appendingPathComponent("config.json"))
        try Data([1]).write(to: baseSnapshot.appendingPathComponent("model.safetensors"))

        let cleanHubForBaseReuse = FileManager.default.temporaryDirectory
            .appendingPathComponent("quality-plan-base-reuse-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: cleanHubForBaseReuse, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: cleanHubForBaseReuse) }
        let reusedBaseSnap = cleanHubForBaseReuse
            .appendingPathComponent("models--YoozLabs--Qwen3.5-4B-qat-lean-4bit-mlx/snapshots/main")
        try FileManager.default.createDirectory(at: reusedBaseSnap, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: reusedBaseSnap.appendingPathComponent("config.json"))
        try Data([1]).write(to: reusedBaseSnap.appendingPathComponent("model.safetensors"))

        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [:],
                hubCacheDirectory: cleanHubForBaseReuse
            ),
            .sharedBase(
                base: .localDirectory(reusedBaseSnap),
                touchUpAdapter: .huggingFace(id: "YoozLabs/Yooz-Quality-v4-Adapter-Qwen3.5-4B"),
                structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
            )
        )

        // 5. Shared 4B base + nava-touchup cached locally (missing nava-structure):
        //    - with flag ON (default) -> isModelCached must be false (would still download structureAdapter)
        //    - with flag OFF ("0") -> isModelCached must be true (runs touchup without structureAdapter)
        //    - offline fallback returns nil when both base and touchUpAdapter are already local
        let touchUpSnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Yooz-Quality-v4-Adapter-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: touchUpSnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: touchUpSnapshot.appendingPathComponent("adapter_config.json"))
        try Data([1]).write(to: touchUpSnapshot.appendingPathComponent("adapters.safetensors"))

        let touchUpOnlyHub = FileManager.default.temporaryDirectory
            .appendingPathComponent("quality-plan-touchup-only-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: touchUpOnlyHub, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: touchUpOnlyHub) }
        let touchUpOnlyBase = touchUpOnlyHub
            .appendingPathComponent("models--YoozLabs--Qwen3.5-4B-qat-lean-4bit-mlx/snapshots/main")
        let touchUpOnlyAdapter = touchUpOnlyHub
            .appendingPathComponent("models--YoozLabs--Yooz-Quality-v4-Adapter-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: touchUpOnlyBase, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: touchUpOnlyBase.appendingPathComponent("config.json"))
        try Data([1]).write(to: touchUpOnlyBase.appendingPathComponent("model.safetensors"))
        try FileManager.default.createDirectory(at: touchUpOnlyAdapter, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: touchUpOnlyAdapter.appendingPathComponent("adapter_config.json"))
        try Data([1]).write(to: touchUpOnlyAdapter.appendingPathComponent("adapters.safetensors"))

        XCTAssertNil(
            MLXLLMBackend.resolveOfflineLegacyFallbackPlan(
                failedPlan: .sharedBase(
                    base: .localDirectory(touchUpOnlyBase),
                    touchUpAdapter: .localDirectory(touchUpOnlyAdapter),
                    structureAdapter: .huggingFace(id: "YoozLabs/Nava-Structure-v1-Adapter-Qwen3.5-4B")
                ),
                hubCacheDirectory: tempHub
            )
        )

        setenv("HF_HUB_CACHE", touchUpOnlyHub.path, 1)
        unsetenv("HF_HOME")
        unsetenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar)
        let cachedWithDefaultOn = await qualityBackend.isModelCached
        XCTAssertFalse(cachedWithDefaultOn)
        setenv(EngineConfig.sharedQualityAdaptersEnabledEnvVar, "0", 1)
        let cachedWithOptOut = await qualityBackend.isModelCached
        XCTAssertTrue(cachedWithOptOut)

        // 6. Shared 4B base + nava-touchup + nava-structure all cached locally -> prefers sharedBase local
        let structureSnapshot = tempHub
            .appendingPathComponent("models--YoozLabs--Nava-Structure-v1-Adapter-Qwen3.5-4B/snapshots/main")
        try FileManager.default.createDirectory(at: structureSnapshot, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: structureSnapshot.appendingPathComponent("adapter_config.json"))
        try Data([1]).write(to: structureSnapshot.appendingPathComponent("adapters.safetensors"))

        XCTAssertEqual(
            MLXLLMBackend.resolveQualityLoadPlan(
                environment: [:],
                hubCacheDirectory: tempHub
            ),
            .sharedBase(
                base: .localDirectory(baseSnapshot),
                touchUpAdapter: .localDirectory(touchUpSnapshot),
                structureAdapter: .localDirectory(structureSnapshot)
            )
        )
    }

    func testStage1TimeoutSecondsClampingAndValidation() {
        XCTAssertEqual(
            EngineConfig.stage1StructureTimeoutSeconds(environment: [:]),
            EngineConfig.defaultStage1StructureTimeoutSeconds
        )
        XCTAssertEqual(
            EngineConfig.stage1StructureTimeoutSeconds(
                environment: [EngineConfig.stage1StructureTimeoutSecEnvVar: "inf"]
            ),
            EngineConfig.defaultStage1StructureTimeoutSeconds
        )
        XCTAssertEqual(
            EngineConfig.stage1StructureTimeoutSeconds(
                environment: [EngineConfig.stage1StructureTimeoutSecEnvVar: "nan"]
            ),
            EngineConfig.defaultStage1StructureTimeoutSeconds
        )
        XCTAssertEqual(
            EngineConfig.stage1StructureTimeoutSeconds(
                environment: [EngineConfig.stage1StructureTimeoutSecEnvVar: "0"]
            ),
            EngineConfig.defaultStage1StructureTimeoutSeconds
        )
        XCTAssertEqual(
            EngineConfig.stage1StructureTimeoutSeconds(
                environment: [EngineConfig.stage1StructureTimeoutSecEnvVar: "999"]
            ),
            60.0
        )
    }

    // MARK: - TouchUpEngine Stage-0/1/2A/3 + Dual Prewarm Orchestration

    private actor AdapterMockBackend: LLMBackend {
        struct GenerateCall: Equatable {
            let prompt: String
            let systemPrompt: String
            let postProcess: Bool
            let adapterId: String?
        }

        struct PrewarmCall: Equatable {
            let systemPrompt: String
            let adapterId: String?
        }

        let identifier: String
        let modelType: LLMModelType
        let isLoaded: Bool = true
        let downloadProgress: Double = 1.0
        let isModelCached: Bool = true
        let registeredAdapterIDs: [String]

        private(set) var generateCalls: [GenerateCall] = []
        private(set) var prewarmCalls: [PrewarmCall] = []

        var stage1Response: String = #"{"kind":"prose"}"#
        var stage1DelayNanoseconds: UInt64 = 0
        var stage1ShouldThrow = false
        var touchUpOverrideResponse: String?

        init(modelType: LLMModelType, registeredAdapterIDs: [String]) {
            self.identifier = modelType.rawValue
            self.modelType = modelType
            self.registeredAdapterIDs = registeredAdapterIDs
        }

        func setStage1(response: String, delayNanoseconds: UInt64 = 0, shouldThrow: Bool = false) {
            self.stage1Response = response
            self.stage1DelayNanoseconds = delayNanoseconds
            self.stage1ShouldThrow = shouldThrow
        }

        func setTouchUpOverride(_ response: String?) {
            self.touchUpOverrideResponse = response
        }

        func load() async throws {}
        func unload() {}
        func clearSession() {}
        func clearSessionIfLoaded() -> Bool { true }
        func resetForNewSession() async {}

        func prewarm(
            systemPrompt: String,
            workloadClass: MLXWorkloadClass
        ) async throws -> MLXPrewarmOutcome {
            try await prewarm(systemPrompt: systemPrompt, workloadClass: workloadClass, adapterId: nil)
        }

        func prewarm(
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            adapterId: String?
        ) async throws -> MLXPrewarmOutcome {
            prewarmCalls.append(PrewarmCall(systemPrompt: systemPrompt, adapterId: adapterId))
            return MLXPrewarmOutcome(
                wasHit: false,
                tokenCount: 120,
                promptSHA256: EngineConfig.sha256Hex(systemPrompt),
                elapsedMs: 1.0
            )
        }

        func generate(
            prompt: String,
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            postProcess: Bool
        ) async throws -> String {
            try await generate(
                prompt: prompt,
                systemPrompt: systemPrompt,
                workloadClass: workloadClass,
                postProcess: postProcess,
                adapterId: nil
            )
        }

        func generate(
            prompt: String,
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            postProcess: Bool,
            adapterId: String?
        ) async throws -> String {
            generateCalls.append(GenerateCall(
                prompt: prompt,
                systemPrompt: systemPrompt,
                postProcess: postProcess,
                adapterId: adapterId
            ))
            if adapterId == "nava-structure" {
                if stage1DelayNanoseconds > 0 {
                    try await Task.sleep(nanoseconds: stage1DelayNanoseconds)
                }
                if stage1ShouldThrow {
                    throw LLMError.generationFailed("simulated stage1 failure")
                }
                return stage1Response
            }
            if let override = touchUpOverrideResponse {
                return override
            }
            let escaped = prompt
                .replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "\"", with: "\\\"")
            return #"{"result": "\#(escaped)"}"#
        }
    }

    func testEngineOrchestratesStage0Stage1Stage2AStage3AndDualPrewarm() async throws {
        let lightStub = AdapterMockBackend(modelType: .yoozLight, registeredAdapterIDs: [])
        let qualityStub = AdapterMockBackend(
            modelType: .yoozQuality,
            registeredAdapterIDs: ["nava-touchup", "nava-structure"]
        )

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(
                physicalMemoryBytes: 64 * 1024 * 1024 * 1024,
                environment: [:]
            ),
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )
        _ = try await engine.setActiveModel(.yoozQuality, preload: true)

        // 1. Dual prewarm warms nava-structure FIRST and nava-touchup LAST (so nava-touchup is MRU)
        let prewarmResp = await engine.prewarmPrefix(mode: .full, contextScenario: "email")
        XCTAssertEqual(prewarmResp.status, .warmed)
        let prewarms = await qualityStub.prewarmCalls
        XCTAssertEqual(prewarms.count, 2)
        XCTAssertEqual(prewarms[0].adapterId, "nava-structure")
        XCTAssertEqual(prewarms[0].systemPrompt, YoozPrompts.navaStructure)
        XCTAssertEqual(prewarms[1].adapterId, "nava-touchup")

        // 2. Smart trigger on shared-base Quality runs Stage-1 + Stage-2A loop + Stage-3 render
        let rawTranscript = "Here is the update: first buy milk, second call Bob, thanks."
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","lead":"Here is the update:","items":["buy milk","call Bob"],"tail":"thanks."}"#
        )
        let smartResult = await engine.processWithActiveModel(
            text: rawTranscript,
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            bulletStyle: "auto",
            isPushToTalk: true
        )
        XCTAssertEqual(smartResult.structureKind, "bullet")
        XCTAssertEqual(smartResult.structureItemCount, 2)
        XCTAssertEqual(smartResult.stage1Used, true)
        XCTAssertEqual(smartResult.text, "Here is the update:\n• buy milk\n• call Bob\n\nthanks.")

        let callsAfterSmart = await qualityStub.generateCalls
        XCTAssertEqual(callsAfterSmart.count, 5) // 1 Stage-1 + 4 Stage-2A (lead, item1, item2, tail)
        XCTAssertEqual(callsAfterSmart[0].adapterId, "nava-structure")
        XCTAssertFalse(callsAfterSmart[0].postProcess)
        XCTAssertEqual(callsAfterSmart[0].systemPrompt, YoozPrompts.navaStructure)
        XCTAssertEqual(
            callsAfterSmart[0].prompt,
            YoozPrompts.navaStructureUserMessage(scenario: "email", transcript: rawTranscript)
        )
        for idx in 1...4 {
            XCTAssertEqual(callsAfterSmart[idx].adapterId, "nava-touchup")
            XCTAssertTrue(callsAfterSmart[idx].postProcess)
        }

        // 3. Stage-1 hallucination rejected by StructureLosslessGuard -> fails open to prose single-pass
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","items":["buy almond milk","call Bob"]}"#
        )
        let rejectedResult = await engine.processWithActiveModel(
            text: "first buy milk second call Bob",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(rejectedResult.structureKind, "prose")
        XCTAssertNil(rejectedResult.structureItemCount)
        XCTAssertEqual(rejectedResult.stage1Used, true)
        XCTAssertEqual(rejectedResult.text, "first buy milk second call Bob")

        // 4. Plain prose skips Stage-1 (single-pass Touch-Up)
        let callsBeforeProse = await qualityStub.generateCalls.count
        let proseResult = await engine.processWithActiveModel(
            text: "The build succeeded and we are ready to merge the pull request.",
            mode: .standard,
            contextScenario: "chat",
            structureMode: "smart",
            isPushToTalk: true
        )
        let callsAfterProse = await qualityStub.generateCalls
        XCTAssertEqual(callsAfterProse.count, callsBeforeProse + 1)
        XCTAssertEqual(callsAfterProse.last?.adapterId, "nava-touchup")
        XCTAssertEqual(proseResult.structureKind, "prose")
        XCTAssertEqual(proseResult.stage1Used, false)

        // 5. Legacy applyCommands skipped when structureMode is set unless enableLegacySpokenPunctuation == true
        let noLegacyResult = await engine.processWithActiveModel(
            text: "add a new line of code period",
            mode: .standard,
            contextScenario: "code_editor",
            structureMode: "explicit",
            isPushToTalk: true
        )
        XCTAssertEqual(noLegacyResult.text, "add a new line of code period")

        let legacyEnabledResult = await engine.processWithActiveModel(
            text: "hello comma world period",
            mode: .standard,
            contextScenario: "prose",
            structureMode: "explicit",
            isPushToTalk: true,
            enableLegacySpokenPunctuation: true
        )
        XCTAssertEqual(legacyEnabledResult.text, "Hello, world.")

        // 6. Stage-1 error falls back cleanly to single-pass prose (.skip)
        await qualityStub.setStage1(response: "", shouldThrow: true)
        let errorFallback = await engine.processWithActiveModel(
            text: "first check status second deploy build",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(errorFallback.structureKind, "prose")
        XCTAssertEqual(errorFallback.stage1Used, false)
        XCTAssertEqual(errorFallback.text, "first check status second deploy build")

        // 7. Light 0.8B NEVER runs Stage-1 even on smart triggers, but still runs Stage-0 explicitSplit
        _ = try await engine.setActiveModel(.yoozLight, preload: true)
        let lightSmartResult = await engine.processWithActiveModel(
            text: "first buy milk second call Bob third send report",
            mode: .standard,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        let lightCalls = await lightStub.generateCalls
        XCTAssertFalse(lightCalls.contains { $0.adapterId == "nava-structure" })
        XCTAssertEqual(lightSmartResult.structureKind, "prose")
        XCTAssertEqual(lightSmartResult.stage1Used, false)

        let lightExplicitResult = await engine.processWithActiveModel(
            text: "First paragraph new paragraph second paragraph",
            mode: .standard,
            contextScenario: "prose",
            structureMode: "explicit",
            isPushToTalk: false
        )
        XCTAssertEqual(lightExplicitResult.structureKind, "paragraphs")
        XCTAssertEqual(lightExplicitResult.structureItemCount, 2)
        XCTAssertEqual(lightExplicitResult.stage1Used, false)
        XCTAssertEqual(lightExplicitResult.text, "First paragraph\n\nsecond paragraph")

        // 8. Stage-1 timeout falls back gracefully to single-pass prose (.skip)
        _ = try await engine.setActiveModel(.yoozQuality, preload: true)
        let priorTimeout = ProcessInfo.processInfo.environment[EngineConfig.stage1StructureTimeoutSecEnvVar]
        setenv(EngineConfig.stage1StructureTimeoutSecEnvVar, "0.05", 1)
        defer {
            if let priorTimeout {
                setenv(EngineConfig.stage1StructureTimeoutSecEnvVar, priorTimeout, 1)
            } else {
                unsetenv(EngineConfig.stage1StructureTimeoutSecEnvVar)
            }
        }
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","items":["check status","deploy build"]}"#,
            delayNanoseconds: 300_000_000
        )
        let timeoutFallback = await engine.processWithActiveModel(
            text: "first check status second deploy build",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(timeoutFallback.structureKind, "prose")
        XCTAssertEqual(timeoutFallback.stage1Used, false)
        XCTAssertEqual(timeoutFallback.text, "first check status second deploy build")

        // 9. Stage-2A empty {"result": ""} falls back to raw segment rather than dropping item
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","items":["check status","deploy build"]}"#,
            delayNanoseconds: 0
        )
        await qualityStub.setTouchUpOverride(#"{"result":"   "}"#)
        let emptySegmentFallback = await engine.processWithActiveModel(
            text: "first check status second deploy build",
            mode: .full,
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(emptySegmentFallback.structureKind, "bullet")
        XCTAssertEqual(emptySegmentFallback.structureItemCount, 2)
        XCTAssertEqual(emptySegmentFallback.text, "- check status\n- deploy build")
        await qualityStub.setTouchUpOverride(nil)

        // 10. Non-empty replacements bypass Stage-0 / Stage-1 cleanly
        let stage1CountBeforeReplacements = await qualityStub.generateCalls
            .filter { $0.adapterId == "nava-structure" }
            .count
        let withReplacements = await engine.processWithActiveModel(
            text: "first check status new paragraph second deploy build",
            mode: .full,
            replacements: [(original: "state", replacement: "status")],
            contextScenario: "email",
            structureMode: "smart",
            isPushToTalk: true
        )
        let stage1CountAfterReplacements = await qualityStub.generateCalls
            .filter { $0.adapterId == "nava-structure" }
            .count
        XCTAssertEqual(stage1CountAfterReplacements, stage1CountBeforeReplacements)
        XCTAssertEqual(withReplacements.structureKind, "prose")
        XCTAssertEqual(withReplacements.stage1Used, false)

        // 11. Build 88: Quality 4B Smart PTT routes 707EBDE5 to Stage-1 (not Stage-0 bullet regex)
        //     and falls back to .prose if Stage-1 is rejected by lossless guard.
        let dogfood707 =
            "Uh make bullet points. We should be able to be self-sufficient. " +
            "Next bullet point, we need reliable local models. " +
            "Next bullet point, ship fast and iterate."
        let stage1CountBefore707 = await qualityStub.generateCalls
            .filter { $0.adapterId == "nava-structure" }
            .count
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","lead":null,"items":["#
                + #""We should be able to be self-sufficient.","#
                + #""we need reliable local models.","#
                + #""ship fast and iterate."],"tail":null}"#
        )
        let quality707 = await engine.processWithActiveModel(
            text: dogfood707,
            mode: .full,
            contextScenario: "prose",
            structureMode: "smart",
            isPushToTalk: true
        )
        let stage1CountAfter707 = await qualityStub.generateCalls
            .filter { $0.adapterId == "nava-structure" }
            .count
        XCTAssertEqual(stage1CountAfter707, stage1CountBefore707 + 1)
        XCTAssertEqual(quality707.structureKind, "bullet")
        XCTAssertEqual(quality707.structureItemCount, 3)
        XCTAssertEqual(quality707.stage1Used, true)
        XCTAssertFalse(quality707.text.lowercased().contains("make bullet points"))

        // If Stage-1 hallucinates / fails guard, Quality 4B falls back to .prose (never Stage-0 bullet regex)
        await qualityStub.setStage1(
            response: #"{"kind":"bullet","items":["hallucinated alpha","hallucinated beta"]}"#
        )
        let quality707GuardFallback = await engine.processWithActiveModel(
            text: dogfood707,
            mode: .full,
            contextScenario: "prose",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(quality707GuardFallback.structureKind, "prose")
        XCTAssertEqual(quality707GuardFallback.stage1Used, true)
        XCTAssertEqual(quality707GuardFallback.text, dogfood707)

        // 12. Build 88: 6F6D5D0F frozen L0 spoken punctuation runs before Stage-2A on BOTH Quality 4B and Light 0.8B
        let dogfood6F6 =
            "We need to move forward faster. Exclamation point. " +
            "After this step. It is up to us to make money out of our products. Period."
        let expected6F6 =
            "We need to move forward faster! " +
            "After this step. It is up to us to make money out of our products."

        let stage1CountBefore6F6 = await qualityStub.generateCalls
            .filter { $0.adapterId == "nava-structure" }
            .count
        let quality6F6 = await engine.processWithActiveModel(
            text: dogfood6F6,
            mode: .full,
            contextScenario: "prose",
            structureMode: "smart",
            isPushToTalk: true
        )
        let stage1CountAfter6F6 = await qualityStub.generateCalls
            .filter { $0.adapterId == "nava-structure" }
            .count
        XCTAssertEqual(stage1CountAfter6F6, stage1CountBefore6F6, "6F6D5D0F should skip Stage-1 after L0 punct strips Period.")
        XCTAssertEqual(quality6F6.text, expected6F6)
        XCTAssertEqual(quality6F6.structureKind, "prose")

        // Terminal scenario and structureMode == "off" skip L0 spoken punctuation
        let terminal6F6 = await engine.processWithActiveModel(
            text: dogfood6F6,
            mode: .full,
            contextScenario: "terminal",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(terminal6F6.text, dogfood6F6)

        let off6F6 = await engine.processWithActiveModel(
            text: dogfood6F6,
            mode: .full,
            contextScenario: "prose",
            structureMode: "off",
            isPushToTalk: true,
            enableLegacySpokenPunctuation: false
        )
        XCTAssertEqual(off6F6.text, dogfood6F6)

        // Non-empty replacements also bypass L0 spoken punctuation
        let withReplacements6F6 = await engine.processWithActiveModel(
            text: "We need to move faster. Exclamation point.",
            mode: .full,
            replacements: [(original: "foster", replacement: "faster")],
            contextScenario: "prose",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertTrue(withReplacements6F6.text.hasSuffix(". Exclamation point."))
        XCTAssertFalse(withReplacements6F6.text.contains("!"))

        // Light 0.8B: L0 spoken punctuation runs on 6F6D5D0F, and Stage-0 bullet opener fix runs on 707EBDE5
        _ = try await engine.setActiveModel(.yoozLight, preload: true)
        let light6F6 = await engine.processWithActiveModel(
            text: dogfood6F6,
            mode: .standard,
            contextScenario: "prose",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(light6F6.text, expected6F6)

        let light707 = await engine.processWithActiveModel(
            text: dogfood707,
            mode: .standard,
            contextScenario: "prose",
            structureMode: "smart",
            isPushToTalk: true
        )
        XCTAssertEqual(light707.structureKind, "bullet")
        XCTAssertEqual(light707.structureItemCount, 3)
        XCTAssertEqual(light707.stage1Used, false)
        XCTAssertEqual(
            light707.text,
            "- We should be able to be self-sufficient.\n- we need reliable local models.\n- ship fast and iterate."
        )
    }

    // MARK: - Build 88 Dogfood Replay & Frozen L0 Spoken Punctuation

    func testBuild88DogfoodReplayAllFiveCases() {
        // 1. AA9D6B22: Smart PTT + Quality 4B routes mixed/bullet list to Stage-1
        let dogfoodAA9D6B22 =
            "First we need to verify the routing. New paragraph. " +
            "Bullet point check the logs. Next bullet point, run the tests."
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: dogfoodAA9D6B22,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .runStage1Model,
            "AA9D6B22: Smart PTT + Quality 4B must route mixed paragraph+bullet utterance to Stage-1"
        )

        // 2. 613E5A1B: Standalone "Paragraph." stays Stage-0 .explicitSplit even with hasNavaStructure: true
        let dogfood613E5A1B =
            "We're gonna start with uh one plan and then we will go for the next phase. Paragraph. " +
            "The plan is to have a notes app."
        let expected613 = StructuredUtterancePlan(
            kind: .paragraphs,
            lead: nil,
            items: [
                "We're gonna start with uh one plan and then we will go for the next phase.",
                "The plan is to have a notes app.",
            ],
            tail: nil
        )
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: dogfood613E5A1B,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .explicitSplit(expected613)
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: dogfood613E5A1B, plan: expected613))

        // 3. B6F8FE3D: Parakeet near-miss "Real paragraph." stays Stage-0 .explicitSplit with hasNavaStructure: true
        let dogfoodB6F8FE3D =
            "At its peak I had four cloud subscriptions. Real paragraph. " +
            "Then however it is I find it hypocritical and sad."
        let expectedB6F = StructuredUtterancePlan(
            kind: .paragraphs,
            lead: nil,
            items: [
                "At its peak I had four cloud subscriptions.",
                "Then however it is I find it hypocritical and sad.",
            ],
            tail: nil
        )
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: dogfoodB6F8FE3D,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .explicitSplit(expectedB6F)
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: dogfoodB6F8FE3D, plan: expectedB6F))

        // 4. 707EBDE5: Opening bullet directive + "Next bullet point" cues
        let dogfood707EBDE5 =
            "Uh make bullet points. We should be able to be self-sufficient. " +
            "Next bullet point, we need reliable local models. " +
            "Next bullet point, ship fast and iterate."
        let expected707 = StructuredUtterancePlan(
            kind: .bullet,
            lead: nil,
            items: [
                "We should be able to be self-sufficient.",
                "we need reliable local models.",
                "ship fast and iterate.",
            ],
            tail: nil
        )
        // Smart + PTT + Quality 4B -> Stage-1 (never intercepted by Stage-0 bullet regex)
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: dogfood707EBDE5,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .runStage1Model
        )
        // Explicit mode -> Stage-0 .explicitSplit with 3 items and lead: nil
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: dogfood707EBDE5,
                scenario: "prose",
                mode: .explicit,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .explicitSplit(expected707)
        )
        // Light 0.8B (hasNavaStructure: false) -> Stage-0 .explicitSplit with 3 items and lead: nil
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: dogfood707EBDE5,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: false
            ),
            .explicitSplit(expected707)
        )
        XCTAssertTrue(StructureLosslessGuard.verify(raw: dogfood707EBDE5, plan: expected707))

        // Additional opener-directive variants for Explicit Only / Light 0.8B
        let openerVariants: [(raw: String, items: [String])] = [
            (
                "Make bullet points: check CI. Next bullet point, merge PR.",
                ["check CI.", "merge PR."]
            ),
            (
                "Please make bullet points. Check CI. Next bullet point, merge PR.",
                ["Check CI.", "merge PR."]
            ),
            (
                "Insert bullet points. Fix the parser. Next bullet point, add tests.",
                ["Fix the parser.", "add tests."]
            ),
            (
                "Make a bullet list. Buy milk. Next bullet, call Bob.",
                ["Buy milk.", "call Bob."]
            ),
            (
                "Make bullet points: bullet point check CI. Bullet point merge PR.",
                ["check CI.", "merge PR."]
            ),
        ]
        for variant in openerVariants {
            let expected = StructuredUtterancePlan(kind: .bullet, lead: nil, items: variant.items, tail: nil)
            XCTAssertEqual(
                Stage0StructureGate.decide(
                    text: variant.raw,
                    scenario: "email",
                    mode: .explicit,
                    isPushToTalk: false,
                    hasNavaStructure: false
                ),
                .explicitSplit(expected),
                "Expected opener directive stripped with lead: nil for: \(variant.raw)"
            )
            XCTAssertTrue(
                StructureLosslessGuard.verify(raw: variant.raw, plan: expected),
                "Lossless guard must pass for opener variant: \(variant.raw)"
            )
        }

        // Mixed paragraph + singular "Next item" routes straight to Stage-1 in Smart+4B (never .skip)
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "Summary goes here. New paragraph. Next item, ship the fix.",
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .runStage1Model
        )

        // Mid-clause "Add bullets to the slide deck." must NOT strip "Add bullets " as an opening directive
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: "Add bullets to the slide deck. Next bullet point, keep them short.",
                scenario: "prose",
                mode: .explicit,
                isPushToTalk: true,
                hasNavaStructure: false
            ),
            .skip
        )

        // Mid-sentence verb drop must FAIL StructureLosslessGuard.verify
        XCTAssertFalse(
            StructureLosslessGuard.verify(
                raw: "First we must use bullet trains. Second never add bullets here.",
                plan: StructuredUtterancePlan(
                    kind: .bullet,
                    items: ["we must bullet trains.", "never bullets here."]
                )
            ),
            "Dropping mid-sentence 'use'/'add' before 'bullet'/'bullets' must fail lossless guard"
        )

        // 5. 6F6D5D0F: Standalone spoken punctuation rule
        let dogfood6F6D5D0F =
            "We need to move forward faster. Exclamation point. " +
            "After this step. It is up to us to make money out of our products. Period."
        let expected6F6 =
            "We need to move forward faster! " +
            "After this step. It is up to us to make money out of our products."
        let applied6F6 = StandaloneSpokenPunctuation.apply(to: dogfood6F6D5D0F, scenario: "prose")
        XCTAssertEqual(applied6F6, expected6F6)
        XCTAssertEqual(
            Stage0StructureGate.decide(
                text: applied6F6,
                scenario: "prose",
                mode: .smart,
                isPushToTalk: true,
                hasNavaStructure: true
            ),
            .skip,
            "After L0 punctuation strips standalone Period., 6F6D5D0F should skip Stage-1"
        )
    }

    func testStandaloneSpokenPunctuationPositiveAndHardNegatives() {
        // Positive cases
        XCTAssertEqual(
            StandaloneSpokenPunctuation.apply(
                to: "We shipped it. Exclamation mark. Ready for users.",
                scenario: "prose"
            ),
            "We shipped it! Ready for users."
        )
        XCTAssertEqual(
            StandaloneSpokenPunctuation.apply(
                to: "We shipped it! Exclamation point. Ready for users.",
                scenario: "prose"
            ),
            "We shipped it! Ready for users."
        )
        XCTAssertEqual(
            StandaloneSpokenPunctuation.apply(
                to: "Did the build pass. Question mark. Let me know.",
                scenario: "email"
            ),
            "Did the build pass? Let me know."
        )
        XCTAssertEqual(
            StandaloneSpokenPunctuation.apply(
                to: "Did the build pass? Question mark.",
                scenario: "email"
            ),
            "Did the build pass?"
        )
        XCTAssertEqual(
            StandaloneSpokenPunctuation.apply(
                to: "Ship it today. exclamation point. Done. period.",
                scenario: "prose"
            ),
            "Ship it today! Done."
        )
        XCTAssertEqual(
            StandaloneSpokenPunctuation.apply(
                to: "Final answer. Period. Period.",
                scenario: "prose"
            ),
            "Final answer."
        )

        // >= 20 literal hard-negative sentences: MUST remain 100% unchanged
        let hardNegatives: [(text: String, scenario: String)] = [
            ("There is a grace period of thirty days before billing starts.", "prose"),
            ("The time period for the audit is two weeks.", "prose"),
            ("During the pay period we tracked every hour.", "prose"),
            ("Your trial period ends on Friday.", "prose"),
            ("We have a waiting period before deployment.", "prose"),
            ("This is a period of growth for the entire team.", "prose"),
            ("Please add an exclamation point to the headline.", "prose"),
            ("Remove the question mark from the subtitle.", "prose"),
            ("Can you add a question mark at the end of that sentence?", "prose"),
            ("There is a question mark on the screen right now.", "prose"),
            ("This is a real exclamation mark.", "prose"),
            ("Use an exclamation mark here instead of a comma.", "prose"),
            ("Exclamation point. That is how it starts.", "prose"),
            ("Question mark. That is the literal symbol name.", "prose"),
            ("Period. At the very beginning of the utterance.", "prose"),
            ("She ended the sentence with a period.", "prose"),
            ("The grace period. It starts next Monday.", "prose"),
            ("The time period. It covers Q1 through Q3.", "prose"),
            ("The renaissance period. It changed European art.", "prose"),
            ("Check period.txt before merging the PR.", "code_editor"),
            ("We need to move faster, exclamation point. Next step.", "prose"),
            ("He asked about a question mark in the UI.", "prose"),
            ("There is no exclamation point in the string.", "code_editor"),
            ("Wait... Exclamation point.", "prose"),
            ("First sentence.\n\nExclamation point.", "prose"),
            ("First sentence.\r\n\r\nQuestion mark.", "prose"),
            (
                "We need to move forward faster. Exclamation point. Done. Period.",
                "terminal"
            ),
            (
                "We need to move forward faster. Exclamation point. Done. Period.",
                "  TERMINAL  "
            ),
        ]

        XCTAssertGreaterThanOrEqual(hardNegatives.count, 20)
        for sample in hardNegatives {
            XCTAssertEqual(
                StandaloneSpokenPunctuation.apply(to: sample.text, scenario: sample.scenario),
                sample.text,
                "Hard-negative must remain 100% unchanged (\(sample.scenario)): \(sample.text)"
            )
        }
    }
}
