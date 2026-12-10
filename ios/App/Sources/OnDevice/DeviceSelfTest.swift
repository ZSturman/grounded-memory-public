#if DEBUG
import CoreGraphics
import CoreML
import Foundation
import GroundedLearner
import GroundedVision
import ImageIO
import UIKit

/// Debug-only checks that run on a physical iPhone without a person or XCUITest (whose runner needs
/// Face ID on the phone). Launched with `xcrun devicectl device process launch` and
/// `GM_SELFTEST=run` (fresh UI-test memory) or `GM_SELFTEST=verify` (after a relaunch); results go to
/// Documents/selftest-{run,verify}.json, copied back with `devicectl device copy from`.
/// Uses the licensed trial photos and answer key that Debug builds carry in UITestPhotos.
@MainActor
enum DeviceSelfTest {
    struct Manifest: Decodable {
        struct Image: Decodable {
            struct Teacher: Decodable { var object: String; var box: [Double] }
            var file: String
            var teacher: Teacher
        }
        struct Scenarios: Decodable {
            struct Categories: Decodable { var taught: [String]; var untaught: [String]; var order: [String: [String]] }
            var categories: Categories
        }
        var images: [String: Image]
        var scenarios: Scenarios
    }

    struct Row: Codable {
        var photo: String, truth: String, decision: String, guess: String?, probability: Double, outcome: String
        var asked: String?, outlines: Int, outlineCoversTeacher: Bool, featuresMs: Double, recognitionMs: Double
    }

    static func runIfRequested(_ model: LearnerModel) {
        guard let mode = ProcessInfo.processInfo.environment["GM_SELFTEST"] else { return }
        Task { @MainActor in
            var result: [String: Any] = ["mode": mode, "started": ISO8601DateFormatter().string(from: Date())]
            do {
                if mode == "verify" { try verify(model, into: &result) } else { try await run(model, into: &result) }
                result["ok"] = true
            } catch {
                result["ok"] = false
                result["error"] = "\(error)"
            }
            result["footprintMB"] = LearnerModel.footprintMB()
            result["thermalState"] = ProcessInfo.processInfo.thermalState.rawValue
            write(result, to: "selftest-\(mode).json")
        }
    }

    static var folder: URL { Bundle.main.resourceURL!.appendingPathComponent("UITestPhotos") }

    static func load(_ file: String) throws -> CGImage {
        let url = folder.appendingPathComponent(file)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { throw PerceptionError.emptyCrop }
        // Same loader as LearnerTrials on the Mac, so the two runs see identical pixels.
        let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                        kCGImageSourceThumbnailMaxPixelSize: 1600]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { throw PerceptionError.emptyCrop }
        return image
    }

    static func rect(_ b: [Double]) -> CGRect { CGRect(x: b[0], y: b[1], width: b[2], height: b[3]) }

    static func ms(_ since: Date) -> Double { Date().timeIntervalSince(since) * 1000 }

    /// The categories trial of LearnerTrials, through a learner of its own; then the app's own
    /// learner (persisted) gets a short teaching session with reinforcement, a correction and an undo.
    static func run(_ model: LearnerModel, into result: inout [String: Any]) async throws {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: folder.appendingPathComponent("TEST_IMAGES.json")))
        result["encoder"] = Perception.encoder
        result["computePlan"] = await computePlan()
        result["modelLoadMs"] = model.diagnostics.modelLoad.map { $0 * 1000 }
        let c = manifest.scenarios.categories
        let longest = c.order.values.map(\.count).max()!
        var order: [String] = []
        for i in 0..<longest { for k in c.taught where i < c.order[k]!.count { order.append(c.order[k]![i]) } }
        for i in 0..<longest { for k in c.untaught where i < c.order[k]!.count { order.append(c.order[k]![i]) } }

        // Features of every teacher box, to compare with the Mac's Core ML run.
        var features: [String: [Double]] = [:]
        for teacher in [false, true] {
            let learner = Learner()
            var taught: Set<String> = []
            var rows: [Row] = []
            for id in order {
                let image = manifest.images[id]!
                let truth = image.teacher.object
                let photo = try load(image.file)
                let box = rect(image.teacher.box)
                let outlines = teacher ? [] : Perception.outlines(in: photo)
                let center = CGPoint(x: box.midX, y: box.midY)
                let started = Date()
                let scene = try Perception.features(of: photo)
                let view = try Perception.view(of: photo, box: box, session: id, placeID: nil, asset: nil, scene: scene)
                let featuresMs = ms(started)
                let recognized = Date()
                let r = learner.recognize(view)
                let recognitionMs = ms(recognized)
                if !teacher { features[id] = view.features }
                let question = learner.question(for: r)
                let known = taught.contains(Naming.concept(truth).id)
                let outcome = Outcome.judge(decision: r.decision, top: r.top?.conceptID, second: r.hypotheses.dropFirst().first?.conceptID,
                                            truth: Naming.concept(truth).id, truthWasKnown: known)
                rows.append(Row(photo: id, truth: truth, decision: r.decision.rawValue, guess: r.top?.label, probability: r.top?.probability ?? 0,
                                outcome: outcome.title, asked: question?.text, outlines: outlines.count,
                                outlineCoversTeacher: Perception.outline(at: center, in: outlines) != nil,
                                featuresMs: featuresMs, recognitionMs: recognitionMs))
                if question == nil, teacher, outcome == .namedCorrectly {
                    learner.teach(view, reply: .yes(), recognition: r, question: nil)
                }
                if let question {
                    let proposed = question.proposed.map { learner.memory.label($0) }
                    let reply: Reply
                    switch question.mode {
                    case .name: reply = .name(truth)
                    case .choose where proposed.contains(truth): reply = .choose(Naming.concept(truth).id)
                    case _ where proposed.contains(truth): reply = .yes()
                    default: reply = .correct(truth)
                    }
                    learner.teach(view, reply: reply, recognition: r, question: question)
                    taught.insert(Naming.concept(truth).id)
                }
                await Task.yield()
            }
            result[teacher ? "categoriesConfirming" : "categories"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(rows))
        }
        result["features"] = features

        // The app's own (persisted) learner: teach, reinforce, correct, undo.
        let learner = model.learner
        var steps: [[String: Any]] = []
        func show(_ id: String) throws -> (Sight, Recognition) {
            let image = manifest.images[id]!
            let photo = try load(image.file)
            let view = try Perception.view(of: photo, box: rect(image.teacher.box), session: "selftest-\(id)", placeID: nil, asset: nil,
                                           scene: try Perception.features(of: photo))
            return (view, learner.recognize(view))
        }
        func step(_ name: String, _ r: Recognition, _ t: Teaching?, _ label: String) {
            steps.append(["step": name, "decision": r.decision.rawValue, "guess": r.top?.label ?? "", "probability": r.top?.probability ?? 0,
                          "reinforced": t?.reinforced ?? false, "message": model.describe(t, label: label)])
        }
        for id in ["mug-1", "stapler-1", "mug-2", "stapler-2", "claw-hammer-1", "claw-hammer-2"] {
            let (v, r) = try show(id)
            let truth = manifest.images[id]!.teacher.object
            let t = model.teach(v, reply: r.top?.label == truth ? .yes() : .name(truth), recognition: r, question: learner.question(for: r))
            step("teach \(id)", r, t, truth)
        }
        // The same view again, confirmed: a passed test, not a new example.
        let before = learner.categories.first { $0.label == "mug" }
        let (again, r1) = try show("mug-1")
        let t1 = model.teach(again, reply: .yes(), recognition: r1, question: nil)
        step("confirm mug-1 again", r1, t1, "mug")
        let after = learner.categories.first { $0.label == "mug" }
        result["reinforcement"] = ["reinforced": t1?.reinforced ?? false, "examplesBefore": before?.examples ?? -1, "examplesAfter": after?.examples ?? -1,
                                   "confirmationsAfter": after?.confirmations ?? -1]
        // Something never taught.
        let (kettle, r2) = try show("electric-kettle-1")
        step("electric-kettle-1 (never taught)", r2, nil, "electric kettle")
        result["newKind"] = ["decision": r2.decision.rawValue, "guess": r2.top?.label ?? "", "question": learner.question(for: r2)?.text ?? ""]
        // A wrong guess corrected, if it guessed; otherwise named.
        let t2 = model.teach(kettle, reply: r2.top == nil ? .name("electric kettle") : .correct("electric kettle"), recognition: r2,
                             question: learner.question(for: r2))
        step("teach electric-kettle-1", r2, t2, "electric kettle")
        // The teacher's own mistake, withdrawn.
        let (scissors, r3) = try show("scissors-1")
        let t3 = model.teach(scissors, reply: .name("teapot"), recognition: r3, question: learner.question(for: r3))
        step("teach scissors-1 as teapot", r3, t3, "teapot")
        if let t3 { model.withdraw(t3.sighting.id) }
        let labels = learner.categories.map(\.label).sorted()
        result["undo"] = ["teapotAfterUndo": labels.contains("teapot")]
        result["steps"] = steps
        result["categoriesAfter"] = learner.categories.map { ["label": $0.label, "examples": $0.examples, "individuals": $0.individuals,
                                                              "confirmations": $0.confirmations, "notConfusedWith": $0.notConfusedWith] }
        result["events"] = model.store.map { $0.load().events.count } ?? -1
        result["perceptionMedianMs"] = median(model.diagnostics.perception) * 1000
        result["recognitionMedianMs"] = median(model.diagnostics.recognition) * 1000
        // Live mode: whole-frame glances, as the Live tab does about twice a second.
        let frame = try load(manifest.images["mug-3"]!.file)
        var glances: [Double] = []
        for _ in 0..<10 {
            let s = Date()
            _ = await model.glance(frame, box: CGRect(x: 0.25, y: 0.25, width: 0.5, height: 0.5))
            glances.append(ms(s))
        }
        result["liveGlanceMs"] = glances
        let outlinesStart = Date()
        let outlineCount = Perception.outlines(in: frame).count
        result["outlinesMs"] = ms(outlinesStart)
        result["outlinesInMug3"] = outlineCount
    }

    /// Where Core ML plans to run the bundled DINOv2 with the app's settings: operations and their
    /// estimated share of the cost per compute device.
    static func computePlan() async -> [String: Any] {
        guard #available(iOS 17.4, *), let url = Bundle.main.url(forResource: "DINOv2Small", withExtension: "mlmodelc") else { return [:] }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .all
        guard let plan = try? await MLComputePlan.load(contentsOf: url, configuration: configuration),
              case let .program(program) = plan.modelStructure, let main = program.functions["main"] else { return ["error": "no plan"] }
        var operations: [String: Int] = [:]
        var cost: [String: Double] = [:]
        for op in main.block.operations {
            guard let usage = plan.deviceUsage(for: op) else { continue }
            let device: String
            switch usage.preferred {
            case .cpu: device = "cpu"
            case .gpu: device = "gpu"
            case .neuralEngine: device = "neuralEngine"
            @unknown default: device = "other"
            }
            operations[device, default: 0] += 1
            cost[device, default: 0] += plan.estimatedCost(of: op)?.weight ?? 0
        }
        return ["operations": operations, "costShare": cost]
    }

    /// After a relaunch: the same memory, read back from the log.
    static func verify(_ model: LearnerModel, into result: inout [String: Any]) throws {
        result["memoryLoadMs"] = model.diagnostics.memoryLoad * 1000
        result["events"] = model.diagnostics.events
        result["modelLoadMs"] = model.diagnostics.modelLoad.map { $0 * 1000 }
        result["categories"] = model.learner.categories.map { ["label": $0.label, "examples": $0.examples, "individuals": $0.individuals,
                                                                "confirmations": $0.confirmations, "notConfusedWith": $0.notConfusedWith] }
    }

    static func median(_ x: [Double]) -> Double { x.isEmpty ? 0 : x.sorted()[x.count / 2] }

    static func write(_ object: [String: Any], to name: String) {
        guard let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first,
              let data = try? JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        else { return }
        try? data.write(to: docs.appendingPathComponent(name))
    }
}
#endif
