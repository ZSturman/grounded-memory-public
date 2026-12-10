import XCTest

/// Drives the on-device learner through the real interface with a scripted teacher who answers from
/// the photos' answer key (docs/TEST_IMAGES.json), then checks memory and the learning loop.
/// Photos come from build/test-images (make recognition-trials ARGS=--fetch) through a Debug-only
/// hook that replaces the out-of-process system picker; everything after the picker is the real app.
final class TeachingLoopUITests: XCTestCase {
    let app = XCUIApplication()
    // Interleaved like the recognition trial: three kinds, four individuals each.
    let photos = (1...4).flatMap { i in ["stapler", "mug", "claw-hammer"].map { "\($0)-\(i)" } }

    override func setUp() {
        continueAfterFailure = false
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        app.launchEnvironment["GM_UITEST_PHOTOS"] = (photos + ["electric-kettle-1"]).map { root.appendingPathComponent("build/test-images/\($0).jpg").path }
            .joined(separator: ",")
        // A memory of its own, emptied at the start of each test (Debug builds only).
        app.launchEnvironment["GM_UITEST_STORE"] = "1"
        app.launchEnvironment["GM_UITEST_FRESH"] = "1"
        app.launch()
    }

    func truth(_ photo: String) -> String { photo.split(separator: "-").dropLast().joined(separator: " ") }

    /// Open a photo and point at its centre; wait for the question card.
    func show(_ index: Int) {
        app.tabBars.buttons["Teach"].tap()
        let button = app.buttons["uitest-photo-\(index)"]
        XCTAssertTrue(button.waitForExistence(timeout: 5))
        button.tap()
        let photo = app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS 'outlined things'")).firstMatch
        XCTAssertTrue(photo.waitForExistence(timeout: 20))
        if !app.buttons["Not sure"].waitForExistence(timeout: 3) {
            photo.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
        }
        XCTAssertTrue(app.buttons["Not sure"].waitForExistence(timeout: 30), "a question card appears")
    }

    func name(_ text: String) {
        let field = app.textFields["name-field"]
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        field.tap()
        field.typeText(text + "\n")
    }

    /// The scripted teacher of scripts/recognition_trials.py, through the buttons a person would use.
    /// Returns the card's headline (the learner's question or statement before the reply).
    @discardableResult
    func answer(_ truth: String) -> String {
        let headline = app.staticTexts.matching(NSPredicate(format: "label ENDSWITH '?' OR label BEGINSWITH 'This is'")).firstMatch.label
        let mentions = headline.localizedCaseInsensitiveContains(truth)
        if app.textFields["name-field"].exists {
            name(truth)
        } else if app.buttons[truth].exists {
            app.buttons[truth].tap()                       // "Is this X or Y?"
        } else if app.buttons["Neither"].exists {
            app.buttons["Neither"].tap(); name(truth)
        } else if app.buttons["Another one"].exists {
            if mentions { app.buttons["Another one"].tap() } else { app.buttons["No"].tap(); name(truth) }
        } else if app.buttons["That's right"].exists {
            if mentions { app.buttons["That's right"].tap() } else { app.buttons["That's wrong"].tap(); name(truth) }
        } else if app.buttons["Yes"].exists {
            if mentions { app.buttons["Yes"].tap() } else { app.buttons["No"].tap(); name(truth) }
        } else {
            XCTFail("no reply fits: \(headline)")
        }
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Learned' OR label BEGINSWITH 'Corrected' OR label BEGINSWITH 'Confirmed' OR label BEGINSWITH 'Noted'")).firstMatch.waitForExistence(timeout: 5))
        return headline
    }

    func screenshot(_ name: String) {
        let a = XCTAttachment(screenshot: app.screenshot())
        a.name = name
        a.lifetime = .keepAlways
        add(a)
    }

    func testATeachingSessionReachesValidation() {
        // Empty memory: what a first-time user sees on each tab.
        app.tabBars.buttons["Teach"].tap()
        screenshot("0-teach-empty")
        app.tabBars.buttons["What I know"].tap()
        screenshot("0-what-i-know-empty")
        app.tabBars.buttons["Loop"].tap()
        screenshot("0-loop-empty")
        app.tabBars.buttons["Live"].tap()
        screenshot("0-live")
        var headlines: [String] = []
        var confirmedShot = false
        for (i, photo) in photos.enumerated() {
            show(i)
            if i == 0 {
                XCTAssertTrue(app.staticTexts["What is this?"].exists)
                screenshot("1-first-question")
            }
            if i == photos.count - 3 { screenshot("2-later-question") }
            headlines.append(answer(truth(photo)))
            if i == 1 { screenshot("1b-learned-notice") }
            if !confirmedShot, app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Confirmed'")).firstMatch.exists {
                confirmedShot = true
                screenshot("2b-confirmed-notice")
            }
        }
        print("HEADLINES", headlines)
        // Later views of taught kinds are offered by name before the teacher says anything.
        let offered = zip(photos, headlines).suffix(6).filter { $1.localizedCaseInsensitiveContains(truth($0)) }.count
        XCTAssertGreaterThanOrEqual(offered, 4, "\(headlines)")

        app.tabBars.buttons["What I know"].tap()
        for kind in ["stapler", "mug", "claw hammer"] { XCTAssertTrue(app.staticTexts[kind].waitForExistence(timeout: 5)) }
        screenshot("3-what-i-know")

        app.tabBars.buttons["Loop"].tap()
        XCTAssertTrue(app.staticTexts["Named correctly without asking"].waitForExistence(timeout: 5))
        screenshot("4-loop")
        let validate = app.buttons["Validate now"]
        for _ in 0..<4 where !(validate.exists && validate.isHittable) { app.swipeUp() }
        validate.tap()
        XCTAssertTrue(app.staticTexts["reference •"].waitForExistence(timeout: 20))
        app.swipeUp()
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS 'views of 12 individuals in 3 kinds'")).firstMatch.waitForExistence(timeout: 5),
                      "validation ran on held-out individuals")
        screenshot("5-loop-validation")

        // The teacher's own mistake, undone: a kettle taught as "teapot", then withdrawn.
        show(photos.count)
        if app.textFields["name-field"].exists { name("teapot") } else {
            for b in ["Neither", "No", "That's wrong"] where app.buttons[b].exists { app.buttons[b].tap(); break }
            name("teapot")
        }
        let undo = app.buttons["undo-teaching"]
        XCTAssertTrue(undo.waitForExistence(timeout: 5))
        screenshot("5b-undo-offered")
        undo.tap()
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label BEGINSWITH 'Withdrawn'")).firstMatch.waitForExistence(timeout: 5))
        app.tabBars.buttons["What I know"].tap()
        XCTAssertTrue(app.staticTexts["mug"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.staticTexts["teapot"].exists, "a withdrawn teaching no longer counts")
        app.staticTexts["mug"].tap()
        XCTAssertTrue(app.staticTexts["Evidence"].waitForExistence(timeout: 5))
        Thread.sleep(forTimeInterval: 1)                   // let the push transition finish
        screenshot("5c-mug-detail")
        app.navigationBars.buttons.firstMatch.tap()

        // Memory survives a restart: the same kinds, the same loop.
        app.terminate()
        app.launchEnvironment["GM_UITEST_FRESH"] = "0"
        app.launch()
        app.tabBars.buttons["What I know"].tap()
        for kind in ["stapler", "mug", "claw hammer"] { XCTAssertTrue(app.staticTexts[kind].waitForExistence(timeout: 10), "\(kind) after relaunch") }
        XCTAssertFalse(app.staticTexts["teapot"].exists)
        app.tabBars.buttons["Loop"].tap()
        for _ in 0..<6 where !app.staticTexts["Memory in use"].exists { app.swipeUp() }
        XCTAssertTrue(app.staticTexts["Memory in use"].waitForExistence(timeout: 5))
        let report = ["Model load", "Memory load", "Memory in use"].map { label -> String in
            let row = app.descendants(matching: .any).matching(NSPredicate(format: "label BEGINSWITH %@", label)).firstMatch
            return row.exists ? row.label : label + ": (not shown)"
        }
        print("DIAGNOSTICS", report)
        screenshot("6-after-relaunch")
    }
}
