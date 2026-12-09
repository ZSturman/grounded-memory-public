import Foundation
import XCTest

@testable import GroundedLearner

/// A seeded world with the pairwise similarity structure of DINOv2 views (tests/worlds.py): another
/// view of an individual ≈ 0.9, another individual of a kind ≈ 0.3, a different kind ≈ 0.
struct SyntheticWorld {
    var rng: SplitMix
    let dim = 96
    var kinds: [String: [Double]] = [:]
    var scenes: [String: [Double]] = [:]

    init(seed: UInt64) { rng = SplitMix(seed) }

    mutating func direction() -> [Double] { Vector.normalized((0..<dim).map { _ in rng.gaussian() }) }

    mutating func add(_ v: [Double], _ w: [Double], _ k: Double) -> [Double] { Vector.normalized(zip(v, w).map { $0 + k * $1 }) }

    mutating func kind(_ name: String, like other: String? = nil) {
        let d = direction()
        kinds[name] = other.map { add(kinds[$0]!, d, 0.33) } ?? d
    }

    mutating func individual(_ kind: String) -> [Double] { let d = direction(); return add(kinds[kind]!, d, 1.5) }
    mutating func view(_ individual: [Double]) -> [Double] { let d = direction(); return add(individual, d, 0.33) }
    mutating func scene(_ place: String) -> [Double] {
        if scenes[place] == nil { scenes[place] = direction() }
        let d = direction()
        return add(scenes[place]!, d, 0.3)
    }
}

struct SplitMix {
    var state: UInt64
    init(_ seed: UInt64) { state = seed &+ 0x9E37_79B9_7F4A_7C15 }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Double { Double(next() >> 11) / Double(1 << 53) }
    mutating func gaussian() -> Double { (-2 * log(max(uniform(), 1e-12))).squareRoot() * cos(2 * .pi * uniform()) }
}

final class LearnerTests: XCTestCase {
    func view(_ features: [Double], place: String? = nil, scene: [Double]? = nil, session: String = "s") -> Sight {
        Sight(session: session, features: features, encoder: "test", bbox: [0.4, 0.4, 0.2, 0.2], scene: scene,
             sceneEncoder: "test", placeID: place)
    }

    func testAnUnfamiliarThingIsAskedAboutThenRecognized() {
        var w = SyntheticWorld(seed: 1)
        w.kind("stapler"); w.kind("mug")
        let learner = Learner()
        let first = view(w.view(w.individual("stapler")))
        let r = learner.recognize(first)
        XCTAssertEqual(r.decision, .novel)
        XCTAssertEqual(learner.question(for: r)?.text, "What is this?")
        learner.teach(first, reply: .name("It's a stapler"), recognition: r)
        XCTAssertEqual(learner.categories.map(\.label), ["stapler"])
        XCTAssertEqual(learner.memory.concepts.values.first?.phrase, "a stapler")
        for _ in 0..<4 {
            let v = view(w.view(w.individual("stapler")))
            learner.teach(v, reply: .yes(), recognition: learner.recognize(v))
            let m = view(w.view(w.individual("mug")))
            learner.teach(m, reply: .name("mug"))
        }
        let next = learner.recognize(view(w.view(w.individual("stapler"))))
        XCTAssertEqual(next.top?.label, "stapler")
        XCTAssertNotEqual(next.decision, .novel)
        XCTAssertTrue(next.explanation.contains("stapler"), next.explanation)
    }

    func testACorrectionIsACounterexampleAndKeepsEarlierExamples() {
        var w = SyntheticWorld(seed: 2)
        w.kind("paper towels"); w.kind("toilet paper", like: "paper towels")
        let learner = Learner()
        let kitchen = learner.place(named: "my kitchen", kind: "a kitchen")
        let bathroom = learner.place(named: "upstairs bathroom", kind: "a bathroom")
        let towel = w.individual("paper towels")
        learner.teach(view(w.view(towel), place: kitchen.id), reply: .name("paper towels"))
        let roll = view(w.view(w.individual("toilet paper")), place: bathroom.id)
        let before = learner.recognize(roll)
        XCTAssertEqual(before.top?.label, "paper towels")
        XCTAssertNotEqual(before.decision, .known, "a new kind of place should be checked, not assumed")
        XCTAssertTrue(before.explanation.contains("so I'm checking"), before.explanation)
        learner.teach(roll, reply: .correct("No, it's toilet paper"), recognition: before)
        let counter = learner.memory.sightings.last!
        XCTAssertEqual(counter.negativeFor, [Naming.concept("paper towels").id])
        XCTAssertEqual(learner.memory.examples.count, 2, "the earlier example is untouched")
        XCTAssertEqual(learner.categories.first { $0.label == "toilet paper" }?.notConfusedWith, ["paper towels"])
    }

    func testSkippingTeachesNothingButIsRecorded() {
        var w = SyntheticWorld(seed: 3)
        w.kind("lamp")
        let learner = Learner()
        let v = view(w.view(w.individual("lamp")))
        learner.teach(v, reply: .skip)
        XCTAssertTrue(learner.memory.examples.isEmpty)
        XCTAssertTrue(learner.categories.isEmpty)
        XCTAssertEqual(learner.recognize(v).decision, .novel)
    }

    func testAFailedEncoderIsNeverEvidence() {
        let learner = Learner()
        XCTAssertNil(learner.teach(view([Double](repeating: 0, count: 96)), reply: .name("stapler")))
        XCTAssertTrue(learner.memory.sightings.isEmpty)
    }

    func testWithdrawingATeachingRemovesItsEffectButNotItsRecord() {
        var w = SyntheticWorld(seed: 4)
        w.kind("kettle")
        let learner = Learner()
        let t = learner.teach(view(w.view(w.individual("kettle"))), reply: .name("kettle"))!
        learner.withdraw(sighting: t.sighting.id)
        XCTAssertTrue(learner.categories.isEmpty)
        XCTAssertEqual(learner.memory.sightings.count, 1)
        XCTAssertTrue(learner.memory.sightings[0].withdrawn)
    }

    func testMemorySurvivesARestartWithIdenticalRecognitions() throws {
        var w = SyntheticWorld(seed: 5)
        for k in ["a", "b", "c"] { w.kind(k) }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try LearnerStore(root: dir)
        let learner = Learner()
        learner.onAppend = { try? store.append($0) }
        let room = learner.place(named: "lab", kind: "workshop")
        for k in ["a", "b", "c", "a", "b", "c"] {
            learner.teach(view(w.view(w.individual(k)), place: room.id, scene: w.scene("lab")), reply: .name(k))
        }
        let probe = view(w.view(w.individual("b")), place: room.id, scene: w.scene("lab"))
        let expected = learner.recognize(probe)
        // A torn final line from an interrupted write is skipped, not fatal.
        let handle = try FileHandle(forWritingTo: store.exportLog())
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("{\"taught\":{\"sigh".utf8))
        try handle.close()
        let (events, skipped) = try LearnerStore(root: dir).load()
        XCTAssertEqual(skipped, 1)
        let restarted = Learner(events: events)
        let got = restarted.recognize(probe)
        XCTAssertEqual(got.decision, expected.decision)
        XCTAssertEqual(got.hypotheses.map(\.probability), expected.hypotheses.map(\.probability))
        XCTAssertEqual(restarted.places.map(\.label), ["lab"])
    }

    func testEveryTeachingIsAlsoATestOfTheLearner() {
        var w = SyntheticWorld(seed: 6)
        for k in ["a", "b", "c"] { w.kind(k) }
        let learner = Learner()
        for round in 0..<6 {
            for k in ["a", "b", "c"] {
                let v = view(w.view(w.individual(k)))
                let r = learner.recognize(v)
                let q = learner.question(for: r)
                // A patient teacher: confirm what is right, correct what is wrong.
                let reply: Reply = r.top?.label == k && q?.mode != .choose ? .yes() : .correct(k)
                learner.teach(v, reply: r.decision == .known && r.top?.label == k ? .yes() : reply, recognition: r, question: q)
                _ = round
            }
        }
        let trials = Loop.trials(learner.memory)
        XCTAssertEqual(trials.count, 18)
        XCTAssertEqual(trials.prefix(3).map(\.outcome), [.newAndAsked, .newAndAsked, .newAndAsked])
        let late = Loop.tally(trials.suffix(9))
        XCTAssertGreaterThan(late.firstGuess, 0.6, "\(late.counts)")
        XCTAssertEqual(late[.confidentError], 0)
    }

    func testValidationHoldsOutIndividualsAndGatesPolicyChanges() throws {
        var w = SyntheticWorld(seed: 7)
        for k in ["a", "b", "c", "d"] { w.kind(k) }
        let learner = Learner()
        XCTAssertNil(Loop.validate(learner.memory, deployed: learner.policy), "too little to validate")
        for _ in 0..<5 {
            for k in ["a", "b", "c", "d"] {
                learner.teach(view(w.view(w.individual(k))), reply: .name(k))
            }
        }
        let run = try XCTUnwrap(Loop.validate(learner.memory, deployed: learner.policy))
        XCTAssertEqual(run.views, 20)
        XCTAssertEqual(run.individuals, 20)
        XCTAssertEqual(Set(run.results.keys), Set(Loop.candidates.map(\.name)))
        for (_, tally) in run.results { XCTAssertEqual(tally.total, 20) }
        // Stricter thresholds can never name more than looser ones.
        XCTAssertLessThanOrEqual(run.results["cautious"]![.namedCorrectly], run.results["reference"]![.namedCorrectly])
        XCTAssertLessThanOrEqual(run.results["reference"]![.namedCorrectly], run.results["eager"]![.namedCorrectly])
        // Validation itself never changes memory.
        XCTAssertEqual(learner.memory.examples.count, 20)
    }

    func testTheGateNeverTradesConfidentErrorsForCoverage() {
        var careful = Tally(), bold = Tally()
        for _ in 0..<10 { careful.add(.namedCorrectly); bold.add(.namedCorrectly) }
        for _ in 0..<5 { careful.add(.askedRightFirst); bold.add(.namedCorrectly) }
        bold.add(.confidentError)
        careful.add(.askedRightFirst)
        let (chosen, _) = Loop.choose(["reference": careful, "cautious": careful, "eager": bold], deployed: .reference)
        XCTAssertEqual(chosen, "reference")
        var better = careful
        better.counts[.askedRightFirst] = 3
        better.counts[.namedCorrectly] = 13
        let (next, reason) = Loop.choose(["reference": careful, "cautious": careful, "eager": better], deployed: .reference)
        XCTAssertEqual(next, "eager", reason)
    }

    func testConfirmingARepeatedViewReinforcesWithoutAddingEvidence() {
        var w = SyntheticWorld(seed: 9)
        w.kind("mug"); w.kind("stapler")
        let learner = Learner()
        let mug = w.individual("mug")
        for _ in 0..<3 {
            learner.teach(view(w.view(w.individual("mug"))), reply: .name("mug"))
            learner.teach(view(w.view(w.individual("stapler"))), reply: .name("stapler"))
        }
        learner.teach(view(w.view(mug)), reply: .name("mug"))
        let examples = learner.memory.examples.count, individuals = learner.memory.individuals.count
        let probe = view(w.view(w.individual("mug")))
        let before = learner.recognize(probe).top?.probability
        for _ in 0..<10 {
            let again = view(w.view(mug))
            let r = learner.recognize(again)
            let t = learner.teach(again, reply: .yes(), recognition: r, question: learner.question(for: r))
            if r.top?.appearance.similarity ?? 0 >= r.calibration!.sameView { XCTAssertEqual(t?.reinforced, true) }
        }
        XCTAssertEqual(learner.memory.examples.count, examples + learner.memory.sightings.suffix(10).filter { !$0.basis.hasPrefix("confirmed") }.count)
        XCTAssertGreaterThan(learner.memory.sightings.filter { $0.basis == Sighting.confirmed }.count, 0)
        XCTAssertLessThanOrEqual(learner.memory.individuals.count - individuals, 10)
        if learner.memory.examples.count == examples { XCTAssertEqual(learner.recognize(probe).top?.probability, before) }
        // Reinforcements are passed tests in the prequential record.
        XCTAssertEqual(Loop.trials(learner.memory).count, learner.memory.sightings.filter { $0.basis != "skipped" }.count)
    }
}
