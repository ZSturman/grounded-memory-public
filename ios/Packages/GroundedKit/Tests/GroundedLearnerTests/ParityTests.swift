import Foundation
import XCTest

@testable import GroundedLearner

/// The Swift learner must read the same memory the same way the Python reference does.
/// Fixture: `scripts/export_learner_fixture.py` (real WorldEngine, scripted teacher, generated world).
final class ParityTests: XCTestCase {
    struct Fixture: Decodable {
        struct Checkpoint: Decodable {
            var step: Int
            var memory: RawMemory
            var probes: [Probe]
        }
        struct RawMemory: Decodable {
            var examples: [Example]
            var individuals: [Individual]
            var places: [Place]
            var concepts: [Concept]
            var sightings: [Sighting]
        }
        struct Probe: Decodable {
            var truth: String?
            var features: [Double]
            var scene: [Double]?
            var bbox: [Double]
            var place_id: String?
            var expected: Expected
        }
        struct Expected: Decodable {
            var decision: String
            var novel: Double
            var hypotheses: [H]
        }
        struct H: Decodable {
            var concept_id: String
            var probability: Double
            var similarity: Double
            var appearance_log_lr: Double
            var context_log_lr: Double
            var counter_log_lr: Double
            var identity_state: String
            var first_here: Bool
        }
        var checkpoints: [Checkpoint]
    }

    func testRecognitionMatchesThePythonReference() throws {
        let url = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures/parity", withExtension: "json"))
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
        var compared = 0
        for checkpoint in fixture.checkpoints {
            var memory = Memory()
            for c in checkpoint.memory.concepts { memory.concepts[c.id] = c }
            for i in checkpoint.memory.individuals { memory.individuals[i.id] = i }
            for p in checkpoint.memory.places { memory.places[p.id] = p }
            memory.examples = checkpoint.memory.examples
            memory.sightings = checkpoint.memory.sightings
            let snapshot = Snapshot(memory)
            for (n, probe) in checkpoint.probes.enumerated() {
                let got = Recognizer.recognize(
                    snapshot, Region(features: probe.features, encoder: "test", bbox: probe.bbox),
                    ViewContext(placeID: probe.place_id, scene: probe.scene, sceneEncoder: "test"))
                let where_ = "step \(checkpoint.step) probe \(n) (\(probe.truth ?? "-"))"
                XCTAssertEqual(got.decision.rawValue, probe.expected.decision, where_)
                XCTAssertEqual(got.novel, probe.expected.novel, accuracy: 1e-5, where_)
                XCTAssertEqual(got.hypotheses.map(\.conceptID), probe.expected.hypotheses.map(\.concept_id), where_)
                for (h, e) in zip(got.hypotheses, probe.expected.hypotheses) {
                    XCTAssertEqual(h.probability, e.probability, accuracy: 1e-5, "\(where_) p")
                    XCTAssertEqual(h.appearance.similarity, e.similarity, accuracy: 1e-5, "\(where_) s")
                    XCTAssertEqual(h.appearance.logLR, e.appearance_log_lr, accuracy: 1e-4, "\(where_) appearance")
                    XCTAssertEqual(h.contextLogLR, e.context_log_lr, accuracy: 1e-5, "\(where_) context")
                    XCTAssertEqual(h.counter?.logLR ?? 0, e.counter_log_lr, accuracy: 1e-4, "\(where_) counter")
                    XCTAssertEqual(h.identityState, e.identity_state, "\(where_) identity")
                    XCTAssertEqual(h.firstHere, e.first_here, "\(where_) first here")
                }
                compared += 1
            }
        }
        XCTAssertEqual(compared, 56)
    }

    func testConceptIdentityMatchesTheMac() {
        // knowledge.concept("Paper towels") on the Mac.
        XCTAssertEqual(Naming.concept("Paper towels").name, "Paper towels")
        XCTAssertEqual(Naming.concept("the kitchens").id, Naming.concept("kitchen").id)
        XCTAssertNotEqual(Naming.concept("glass").id, Naming.concept("glasses").id)
    }
}
