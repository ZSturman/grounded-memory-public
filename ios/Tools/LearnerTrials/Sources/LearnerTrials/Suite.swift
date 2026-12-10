import CoreGraphics
import CoreImage
import Foundation
import GroundedLearner
import GroundedVision
import Vision

// The reliability suite (`LearnerTrials --suite`): repeatable measurements of the on-device learner on
// the licensed trial photos. Every protocol starts from an empty learner, uses a fixed photo order and
// the scripted teacher, and reports counts. Hard invariants (persistence, withdrawal, reinforcement,
// corrections not degrading other kinds) are checked and fail the run; recognition rates are reported.

/// A changed condition of a view: lighting, angle, framing or background.
enum Condition: String, CaseIterable {
    case original
    case dark, bright, warm, lowContrast
    case rotated, mirrored, closer, wider, distant
    case plainBackground, busyBackground

    var group: String {
        switch self {
        case .original: "original"
        case .dark, .bright, .warm, .lowContrast: "lighting"
        case .rotated, .mirrored, .closer, .wider, .distant: "angle, distance and framing"
        case .plainBackground, .busyBackground: "background"
        }
    }

    var title: String {
        switch self {
        case .original: "as photographed"
        case .dark: "darker (−1.5 EV)"
        case .bright: "brighter (+1.2 EV)"
        case .warm: "warm light (4000 K)"
        case .lowContrast: "flat light (contrast 0.55)"
        case .rotated: "tilted 20°"
        case .mirrored: "seen from the other side (mirrored)"
        case .closer: "closer (inner 70% of the box)"
        case .wider: "farther (box + 60% surroundings)"
        case .distant: "far away (object only 40 px across)"
        case .plainBackground: "cut out onto a plain background"
        case .busyBackground: "cut out onto another photo"
        }
    }
}

struct SuiteImages {
    let context = CIContext(options: [.useSoftwareRenderer: false])

    func render(_ image: CIImage, extent: CGRect) -> CGImage? { context.createCGImage(image, from: extent) }

    /// The region of a photo as perception would crop it, changed by one condition.
    func view(_ photo: CGImage, box: CGRect, _ condition: Condition, backdrop: CGImage?) -> CGImage? {
        switch condition {
        case .closer:
            return Perception.crop(photo, to: box.insetBy(dx: box.width * 0.15, dy: box.height * 0.15))
        case .wider:
            return Perception.crop(photo, to: box, margin: 0.6)
        default: break
        }
        guard let crop = Perception.crop(photo, to: box) else { return nil }
        let source = CIImage(cgImage: crop)
        let extent = source.extent
        var out: CIImage
        switch condition {
        case .dark: out = source.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: -1.5])
        case .bright: out = source.applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: 1.2])
        case .warm:
            out = source.applyingFilter("CITemperatureAndTint", parameters: [
                "inputNeutral": CIVector(x: 6500, y: 0), "inputTargetNeutral": CIVector(x: 4000, y: 0),
            ])
        case .lowContrast: out = source.applyingFilter("CIColorControls", parameters: [kCIInputContrastKey: 0.55])
        case .rotated:
            let center = CGPoint(x: extent.midX, y: extent.midY)
            let t = CGAffineTransform(translationX: center.x, y: center.y).rotated(by: .pi / 9).translatedBy(x: -center.x, y: -center.y)
            out = source.clampedToExtent().transformed(by: t)
        case .mirrored:
            out = source.transformed(by: CGAffineTransform(scaleX: -1, y: 1).translatedBy(x: -extent.width, y: 0))
        case .distant:
            // What a camera resolves of an object across the room: the detail of a 40 px crop.
            let scale = 40 / max(extent.width, extent.height)
            guard scale < 1, let small = render(source.applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: scale]),
                                                extent: source.applyingFilter("CILanczosScaleTransform", parameters: [kCIInputScaleKey: scale]).extent.integral)
            else { return crop }
            return small
        case .plainBackground, .busyBackground:
            guard let mask = foreground(crop) else { return nil }
            let background: CIImage
            if condition == .plainBackground || backdrop == nil {
                background = CIImage(color: CIColor(red: 0.62, green: 0.62, blue: 0.6)).cropped(to: extent)
            } else {
                let b = CIImage(cgImage: backdrop!)
                let scale = max(extent.width / b.extent.width, extent.height / b.extent.height)
                background = b.transformed(by: CGAffineTransform(scaleX: scale, y: scale)).cropped(to: extent)
            }
            out = source.applyingFilter("CIBlendWithMask", parameters: [kCIInputBackgroundImageKey: background, kCIInputMaskImageKey: mask])
        default: out = source
        }
        return render(out.cropped(to: extent), extent: extent)
    }

    /// Vision's foreground mask of a crop, scaled to it; nil when Vision finds no foreground.
    func foreground(_ crop: CGImage) -> CIImage? {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: crop, options: [:])
        guard (try? handler.perform([request])) != nil, let result = request.results?.first,
            let buffer = try? result.generateScaledMaskForImage(forInstances: result.allInstances, from: handler)
        else { return nil }
        let mask = CIImage(cvPixelBuffer: buffer)
        return mask.transformed(by: CGAffineTransform(scaleX: CGFloat(crop.width) / mask.extent.width,
                                                      y: CGFloat(crop.height) / mask.extent.height))
    }
}

/// Features of every trial photo under every condition, measured once.
struct FeatureBank {
    var features: [String: [Condition: [Double]]] = [:]
    var kind: [String: String] = [:]
    var box: [String: CGRect] = [:]
    var scene: [String: [Double]] = [:]
    var place: [String: (name: String, kind: String?)] = [:]
    var missing: [Condition: Int] = [:]
    var featureTimes: [Double] = []

    func sight(_ id: String, _ c: Condition = .original, session: String = "suite", in learner: Learner? = nil) -> Sight? {
        guard let f = features[id]?[c] else { return nil }
        // Place and surroundings only where the photo has them (the rolls), and only for a learner that knows the place.
        let p = place[id].flatMap { p in learner?.places.first { $0.label == p.name } }
        let b = box[id] ?? CGRect(x: 0.3, y: 0.3, width: 0.4, height: 0.4)
        return Sight(session: session, features: f, encoder: Perception.encoder, bbox: [b.minX, b.minY, b.width, b.height].map(Double.init),
                     scene: p == nil ? nil : scene[id], sceneEncoder: p == nil ? nil : Perception.encoder, placeID: p?.id, asset: id)
    }
}

struct SuiteReport {
    var lines: [String] = []
    var failures: [String] = []
    var json: [String: Any] = [:]

    mutating func h(_ s: String) { lines.append("\n## \(s)\n") }
    mutating func p(_ s: String) { lines.append(s) }
    mutating func check(_ ok: Bool, _ what: String) {
        lines.append("- \(ok ? "PASS" : "FAIL"): \(what)")
        if !ok { failures.append(what) }
    }
}

/// Counts of how a frozen learner answers a set of views, none of which it is taught from.
func assess(_ learner: Learner, _ views: [(id: String, sight: Sight)], truth: (String) -> String) -> Tally {
    var t = Tally()
    let known = Set(learner.memory.individuals.values.flatMap(\.concepts))
    for v in views {
        let r = learner.recognize(v.sight)
        let truthID = Naming.concept(truth(v.id)).id
        t.add(Outcome.judge(decision: r.decision, top: r.top?.conceptID, second: r.hypotheses.dropFirst().first?.conceptID,
                            truth: truthID, truthWasKnown: known.contains(truthID)))
    }
    return t
}

func row(_ name: String, _ t: Tally) -> String {
    "| \(name) | \(t.total) | \(t[.namedCorrectly]) | \(t[.confidentError]) | \(t[.askedRightFirst]) | \(t[.askedRightSecond] + t[.askedWithoutIt]) | \(t[.newAndAsked]) |"
}

let tableHead = "| | views | named correctly | named wrongly | asked, right first | asked, other | new, asked |\n|---|---|---|---|---|---|---|"

/// Teach a sequence with the scripted teacher. `confirm`: also say "That's right" to every correct naming.
@discardableResult
func teachSequence(_ learner: Learner, _ ids: [String], bank: FeatureBank, confirm: Bool, condition: Condition = .original) -> Tally {
    var t = Tally()
    for id in ids {
        if let p = bank.place[id] { learner.place(named: p.name, kind: p.kind) }
        guard let v = bank.sight(id, condition, in: learner) else { continue }
        let truth = bank.kind[id]!
        let truthID = Naming.concept(truth).id
        let known = Set(learner.memory.individuals.values.flatMap(\.concepts)).contains(truthID)
        let r = learner.recognize(v)
        let outcome = Outcome.judge(decision: r.decision, top: r.top?.conceptID, second: r.hypotheses.dropFirst().first?.conceptID,
                                    truth: truthID, truthWasKnown: known)
        t.add(outcome)
        if let q = learner.question(for: r) {
            let proposed = q.proposed.map { learner.memory.label($0) }
            let reply: Reply
            switch q.mode {
            case .name: reply = .name(truth)
            case .choose where proposed.contains(truth): reply = .choose(truthID)
            case _ where proposed.contains(truth): reply = .yes()
            default: reply = .correct(truth)
            }
            learner.teach(v, reply: reply, recognition: r, question: q)
        } else if outcome == .confidentError {
            learner.teach(v, reply: .correct(truth), recognition: r, question: nil)
        } else if confirm {
            learner.teach(v, reply: .yes(), recognition: r, question: nil)
        }
    }
    return t
}

func signature(_ learner: Learner, _ views: [Sight]) -> [String] {
    views.map { v in
        let r = learner.recognize(v)
        return r.decision.rawValue + ":" + (r.top?.conceptID ?? "-") + ":" + String(format: "%.9f", r.top?.probability ?? 0)
    }
}

func median(_ x: [Double]) -> Double { let s = x.sorted(); return s.isEmpty ? 0 : s[s.count / 2] }
func percentile(_ x: [Double], _ q: Double) -> Double { let s = x.sorted(); return s.isEmpty ? 0 : s[min(s.count - 1, Int(Double(s.count) * q))] }

func footprintMB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : 0
}

func runSuite(images: [String: (file: String, kind: String, place: String?, placeKind: String?)], order categories: [String: [String]], taught: [String], untaught: [String],
              rolls: [String], load: (String) throws -> CGImage, box: (String) -> CGRect, out: URL, modelURL: URL?) throws -> Int32 {
    var report = SuiteReport()
    let tools = SuiteImages()
    var bank = FeatureBank()

    // MARK: model load and features
    let memoryBefore = footprintMB()
    if let modelURL {
        let start = Date()
        Perception.dinov2 = try DINOv2Encoder(url: modelURL)
        report.json["modelLoadSeconds"] = Date().timeIntervalSince(start)
    }
    let ids = images.keys.sorted()
    let backdrop = try load("tp-jumbo")
    for id in ids {
        let photo = try load(id)
        bank.kind[id] = images[id]!.kind
        bank.box[id] = box(id)
        if let place = images[id]!.place {
            bank.place[id] = (place, images[id]!.placeKind)
            bank.scene[id] = try Perception.features(of: photo)
        }
        let conditions: [Condition] = categories.values.contains(where: { $0.contains(id) }) ? Condition.allCases : [.original]
        for c in conditions {
            guard let crop = tools.view(photo, box: box(id), c, backdrop: id == "tp-jumbo" ? nil : backdrop) else {
                bank.missing[c, default: 0] += 1
                continue
            }
            let start = Date()
            let f = try Perception.features(of: crop)
            if c == .original { bank.featureTimes.append(Date().timeIntervalSince(start)) }
            bank.features[id, default: [:]][c] = f
        }
    }
    report.p("# On-device learner: reliability suite\n")
    report.p("Swift learner (`GroundedLearner`) with `\(Perception.encoder)` features of the licensed photos in `docs/TEST_IMAGES.json`, "
        + "run on this Mac by `make ios-suite`. Counts, not rates: 36 photos of 6 kinds and 23 look-alike rolls are indicative, "
        + "not a calibrated accuracy. Conditions are synthetic edits of the same photos (exposure, white balance, contrast, "
        + "rotation, mirroring, framing, Vision cut-outs on other backgrounds); they test invariance to those edits, not to new photographs.")

    func kindsOrder(_ kinds: [String], half: Int?) -> [String] {
        let longest = kinds.map { categories[$0]!.count }.max() ?? 0
        var out: [String] = []
        for i in 0..<longest {
            for k in kinds {
                let list = categories[k]!
                guard i < list.count else { continue }
                if let half, (half == 0) != (i < list.count / 2) { continue }
                out.append(list[i])
            }
        }
        return out
    }
    let all = taught + untaught
    let trainHalf = kindsOrder(all, half: 0)
    let testHalf = kindsOrder(all, half: 1)
    let taughtAll = kindsOrder(taught, half: nil)
    let untaughtAll = kindsOrder(untaught, half: nil)
    let truth = { (id: String) in bank.kind[id]! }

    // MARK: 1. unfamiliar objects
    report.h("1. Unfamiliar objects")
    report.p("Taught every photo of \(taught.joined(separator: ", ")) (24 photos) in turn; then shown the 12 photos of \(untaught.joined(separator: ", ")), never taught, under every condition. A wrong naming here is a confident error about something new.\n")
    report.p(tableHead.replacingOccurrences(of: "new, asked |\n", with: "new, asked | named wrongly as |\n") + "---|")
    var unfamiliar: [String: [String: Int]] = [:]
    for confirm in [false, true] {
        let learner = Learner()
        teachSequence(learner, taughtAll, bank: bank, confirm: confirm)
        for c in Condition.allCases {
            let views: [(id: String, sight: Sight)] = untaughtAll.compactMap { id in bank.sight(id, c).map { (id, $0) } }
            let t = assess(learner, views, truth: truth)
            if c == .original || confirm {
                let named = views.compactMap { v -> String? in
                    let r = learner.recognize(v.sight)
                    return r.decision == .known ? "\(v.id) as \(r.top!.label)" : nil
                }
                report.p(row("\(confirm ? "teacher confirms" : "teacher answers"), \(c.title)", t) + " " + named.joined(separator: ", ") + " |")
            }
            unfamiliar[(confirm ? "confirm/" : "answer/") + c.rawValue] = ["views": t.total, "namedWrongly": t[.confidentError]]
        }
    }
    report.json["unfamiliar"] = unfamiliar

    // MARK: 2. conditions
    report.h("2. Lighting, angle and background")
    report.p("Taught the first half of every kind's photos (\(trainHalf.count), originals; the teacher answers questions and confirms what was recognized). Tested, without teaching, on (a) the other half — different individuals — and (b) the taught photos themselves, each under every condition.\n")
    let conditioned = Learner()
    teachSequence(conditioned, trainHalf, bank: bank, confirm: true)
    report.p(tableHead)
    var conditions: [String: Any] = [:]
    for c in Condition.allCases {
        let other = assess(conditioned, testHalf.compactMap { id in bank.sight(id, c).map { (id, $0) } }, truth: truth)
        let same = assess(conditioned, trainHalf.compactMap { id in bank.sight(id, c).map { (id, $0) } }, truth: truth)
        report.p(row("other individuals, \(c.title)", other))
        report.p(row("taught photos, \(c.title)", same))
        conditions[c.rawValue] = ["other": ["views": other.total, "named": other[.namedCorrectly], "wrong": other[.confidentError], "rightFirst": other[.askedRightFirst]],
                                  "same": ["views": same.total, "named": same[.namedCorrectly], "wrong": same[.confidentError], "rightFirst": same[.askedRightFirst]]]
    }
    if !bank.missing.isEmpty {
        report.p("\nViews Vision could not cut out (skipped): " + bank.missing.map { "\($0.key.rawValue) \($0.value)" }.sorted().joined(separator: ", "))
    }
    report.json["conditions"] = conditions

    // MARK: 3. visually similar
    report.h("3. Visually similar kinds")
    report.p("The 23 look-alike rolls (paper towels and toilet paper), in order, each assessed before the teacher answers, with the place, kind of place and surroundings the photo was taken in; wrong namings are corrected.\n")
    report.p(tableHead)
    for confirm in [false, true] {
        let learner = Learner()
        let t = teachSequence(learner, rolls, bank: bank, confirm: confirm)
        report.p(row(confirm ? "teacher also confirms" : "teacher answers questions", t))
        report.json["rolls/" + (confirm ? "confirm" : "answer")] = ["named": t[.namedCorrectly], "wrong": t[.confidentError]]
    }

    // MARK: 4. repeated confirmations
    report.h("4. Repeated confirmations")
    report.p("After teaching the first half, the teacher says \"That's right\" 25 times to one mug photo under small changes (the original, lighting and framing edits). The same 25 replies given as new names (each a new individual, which is what a confirmation did before this change) show what redundant examples would do.\n")
    let repeats: [Condition] = Array(repeating: [.original, .bright, .dark, .warm, .lowContrast, .closer], count: 5).flatMap { $0 }.prefix(25).map { $0 }
    let mugPhoto = trainHalf.first { bank.kind[$0] == "mug" }!
    let probe: [(id: String, sight: Sight)] = (testHalf + untaughtAll).compactMap { id in bank.sight(id).map { (id, $0) } }
    let baseline = Learner()
    teachSequence(baseline, trainHalf, bank: bank, confirm: true)
    let before = assess(baseline, probe, truth: truth)
    let baseSignature = signature(baseline, probe.map { $0.1 })
    let baseExamples = baseline.memory.examples.count, baseIndividuals = baseline.memory.individuals.count
    var reinforced = 0
    for c in repeats {
        let v = bank.sight(mugPhoto, c)!
        let r = baseline.recognize(v)
        if baseline.teach(v, reply: .yes(), recognition: r, question: baseline.question(for: r))?.reinforced == true { reinforced += 1 }
    }
    let after = assess(baseline, probe, truth: truth)
    let legacy = Learner()
    teachSequence(legacy, trainHalf, bank: bank, confirm: true)
    for c in repeats { legacy.teach(bank.sight(mugPhoto, c)!, reply: .name("mug")) }
    let legacyAfter = assess(legacy, probe, truth: truth)
    report.p(tableHead)
    report.p(row("before the confirmations", before))
    report.p(row("after 25 confirmations", after))
    report.p(row("after 25 redundant examples (old behaviour)", legacyAfter))
    report.p("\nConfirmations kept as passed tests, not examples: \(reinforced) of 25. Examples \(baseExamples) → \(baseline.memory.examples.count), individuals \(baseIndividuals) → \(baseline.memory.individuals.count); with redundant examples: \(legacy.memory.examples.count) examples, \(legacy.memory.individuals.count) individuals.\n")
    let changedOthers = zip(baseSignature, signature(baseline, probe.map { $0.1 })).filter { $0 != $1 }.count
    report.check(changedOthers == 0 || reinforced < 25, "confirmations that repeat a taught view change no other recognition (\(changedOthers) changed)")
    report.check(after[.confidentError] <= before[.confidentError], "repeated confirmations add no confident errors (\(before[.confidentError]) → \(after[.confidentError]))")
    report.json["confirmations"] = ["reinforced": reinforced, "before": ["named": before[.namedCorrectly], "wrong": before[.confidentError]],
                                    "after": ["named": after[.namedCorrectly], "wrong": after[.confidentError]],
                                    "redundant": ["named": legacyAfter[.namedCorrectly], "wrong": legacyAfter[.confidentError]]]

    // MARK: 5. incorrect classifications
    report.h("5. Correcting wrong answers")
    // (a) The learner's own errors, corrected by the teacher, on the held-out half under every condition.
    let corrected = Learner()
    teachSequence(corrected, trainHalf, bank: bank, confirm: true)
    var errors: [(String, Condition)] = []
    for c in Condition.allCases {
        for id in testHalf {
            guard let v = bank.sight(id, c) else { continue }
            let r = corrected.recognize(v)
            if r.top?.conceptID != Naming.concept(truth(id)).id { errors.append((id, c)) }
        }
    }
    let others = { (excluded: Set<String>) in testHalf.filter { !excluded.contains(truth($0)) }.compactMap { id in bank.sight(id).map { (id, $0) } } }
    let errorKinds = Set(errors.map { truth($0.0) })
    let unaffectedBefore = assess(corrected, others(errorKinds), truth: truth)
    let wholeBefore = assess(corrected, testHalf.compactMap { id in bank.sight(id).map { (id, $0) } }, truth: truth)
    // The teacher sees each of these views in turn and answers what the learner then says: a correction
    // while it is still wrong, a confirmation once an earlier correction has fixed it.
    var correctedCount = 0
    for (id, c) in errors {
        let v = bank.sight(id, c)!
        let r = corrected.recognize(v)
        let right = r.top?.conceptID == Naming.concept(truth(id)).id
        if !right { correctedCount += 1 }
        let q = corrected.question(for: r)
        if right { corrected.teach(v, reply: q?.mode == .choose ? .choose(r.top!.conceptID) : .yes(), recognition: r, question: q) } else {
            corrected.teach(v, reply: .correct(truth(id)), recognition: r, question: q)
        }
    }
    let unaffectedAfter = assess(corrected, others(errorKinds), truth: truth)
    let wholeAfter = assess(corrected, testHalf.compactMap { id in bank.sight(id).map { (id, $0) } }, truth: truth)
    report.p("Taught the first half; \(errors.count) views of the other half (any condition) got a wrong first guess (\(errors.map { "\($0.0) \($0.1.rawValue)" }.joined(separator: ", "))). The teacher then went through them in turn, correcting each view the learner still got wrong (\(correctedCount)) and confirming the rest. Measured on the original photos of the other half:\n")
    report.p(tableHead)
    report.p(row("all kinds, before corrections", wholeBefore))
    report.p(row("all kinds, after corrections", wholeAfter))
    report.p(row("kinds that were never wrong, before", unaffectedBefore))
    report.p(row("kinds that were never wrong, after", unaffectedAfter))
    report.check(unaffectedAfter[.namedCorrectly] >= unaffectedBefore[.namedCorrectly] && unaffectedAfter[.confidentError] <= unaffectedBefore[.confidentError],
                 "corrections do not degrade kinds that were not corrected")
    report.check(wholeAfter[.confidentError] <= wholeBefore[.confidentError], "corrections add no confident errors on the held-out photos")
    // (b) A teacher's mistake, then withdrawn.
    let mistaken = Learner()
    teachSequence(mistaken, trainHalf, bank: bank, confirm: true)
    let clean = signature(mistaken, probe.map { $0.1 })
    let cleanTally = assess(mistaken, probe, truth: truth)
    let stapler = testHalf.first { truth($0) == "stapler" }!
    let wrong = mistaken.teach(bank.sight(stapler)!, reply: .name("mug"))!
    let damaged = assess(mistaken, probe, truth: truth)
    mistaken.withdraw(sighting: wrong.sighting.id)
    let restored = signature(mistaken, probe.map { $0.1 })
    report.p("\nA teacher's mistake: \(stapler) taught as \"mug\", then withdrawn.\n")
    report.p(tableHead)
    report.p(row("before the mistake", cleanTally))
    report.p(row("with the mistake", damaged))
    report.p(row("after withdrawing it", assess(mistaken, probe, truth: truth)))
    report.check(restored == clean, "withdrawing a mistaken teaching restores every recognition exactly")
    report.json["corrections"] = ["errors": errors.count, "corrected": correctedCount,
                                  "before": ["named": wholeBefore[.namedCorrectly], "wrong": wholeBefore[.confidentError]],
                                  "after": ["named": wholeAfter[.namedCorrectly], "wrong": wholeAfter[.confidentError]],
                                  "mistake": ["named": damaged[.namedCorrectly], "wrong": damaged[.confidentError]]]

    // MARK: 6. before and after incremental learning
    report.h("6. Accuracy before and after incremental learning")
    report.p("A fixed test set (the other half, originals; never taught) is assessed after every 3 photos of the first half, in order (the teacher answers and confirms). The first three kinds come before the others in each round, so this also shows whether learning new kinds costs old ones.\n")
    report.p("| teachings | kinds taught | named correctly | named wrongly | asked, right first | new, asked |\n|---|---|---|---|---|---|")
    let incremental = Learner()
    let testSet = testHalf.compactMap { id in bank.sight(id).map { (id, $0) } }
    var curve: [[String: Int]] = []
    var oldKinds: [Int] = []
    for (i, id) in trainHalf.enumerated() {
        teachSequence(incremental, [id], bank: bank, confirm: true)
        if (i + 1) % 3 == 0 || i == trainHalf.count - 1 {
            let t = assess(incremental, testSet, truth: truth)
            let kinds = Set(incremental.memory.individuals.values.flatMap(\.concepts)).count
            report.p("| \(i + 1) | \(kinds) | \(t[.namedCorrectly]) | \(t[.confidentError]) | \(t[.askedRightFirst]) | \(t[.newAndAsked]) |")
            curve.append(["teachings": i + 1, "named": t[.namedCorrectly], "wrong": t[.confidentError]])
            // Old kinds: the first three kinds' test photos.
            let old = assess(incremental, testSet.filter { taught.contains(truth($0.0)) }, truth: truth)
            oldKinds.append(old[.namedCorrectly])
        }
    }
    report.p("\nNamed correctly among the first three kinds' test photos at each step: \(oldKinds.map(String.init).joined(separator: " → ")).")
    report.json["incremental"] = curve

    // MARK: 7. persistence
    report.h("7. Persistence across restarts")
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent("gm-suite-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: dir) }
    let store = try LearnerStore(root: dir)
    let saved = Learner()
    saved.onAppend = { try? store.append($0) }
    teachSequence(saved, trainHalf, bank: bank, confirm: true)
    saved.withdraw(sighting: saved.memory.sightings[3].id)
    let probeViews = Condition.allCases.flatMap { c in testHalf.compactMap { bank.sight($0, c) } }
    let loaded = store.load()
    let start = Date()
    let reopened = Learner(events: loaded.events)
    _ = reopened.snapshot
    let reopen = Date().timeIntervalSince(start)
    report.check(loaded.skipped == 0 && loaded.events.count == saved.events.count, "every event is read back (\(loaded.events.count) of \(saved.events.count))")
    report.check(signature(reopened, probeViews) == signature(saved, probeViews), "a reopened learner gives identical recognitions on \(probeViews.count) views")
    report.check(reopened.categories == saved.categories, "What I know is identical after reopening")
    report.p("Reopening \(loaded.events.count) events and rebuilding memory took \(String(format: "%.1f", reopen * 1000)) ms.")

    // MARK: 8. performance
    report.h("8. Speed and memory (this Mac)")
    let feature = bank.featureTimes
    var timing: [String: Double] = ["featureMedianMs": median(feature) * 1000, "featureP95Ms": percentile(feature, 0.95) * 1000]
    if let load = report.json["modelLoadSeconds"] as? Double { timing["modelLoadMs"] = load * 1000 }
    report.p("| measure | value |\n|---|---|")
    if let load = timing["modelLoadMs"] { report.p("| model compile + load | \(String(format: "%.0f", load)) ms |") }
    report.p("| features of one crop, median / 95th percentile (\(feature.count) crops) | \(String(format: "%.1f / %.1f", timing["featureMedianMs"]!, timing["featureP95Ms"]!)) ms |")
    // Recognition and memory rebuild as memory grows (synthetic 384-d examples, real code path).
    var rng = SystemRandomNumberGenerator()
    for size in [100, 1000, 5000] {
        var events: [Event] = []
        let kinds = max(10, size / 20)
        for i in 0..<size {
            let f = (0..<384).map { _ in Double.random(in: -1...1, using: &rng) }
            let individual = Individual(id: "i\(i / 2)", label: "kind \(i % kinds)", concepts: [Naming.concept("kind \(i % kinds)").id])
            let concept = Concept(id: individual.concepts[0], label: individual.label, domains: ["object"])
            let example = Example(id: "e\(i)", instance: individual.id, features: f, encoder: "bench", observationID: "o\(i)")
            let sighting = Sighting(id: "s\(i)", observationID: "o\(i)", concepts: [concept.id], entityID: individual.id)
            events.append(.taught(Teaching(individual: individual, concepts: [concept], example: example, sighting: sighting)))
        }
        let t0 = Date()
        let learner = Learner(events: events)
        _ = learner.snapshot
        let rebuild = Date().timeIntervalSince(t0)
        var times: [Double] = []
        for _ in 0..<30 {
            let v = Sight(session: "b", features: (0..<384).map { _ in Double.random(in: -1...1, using: &rng) }, encoder: "bench")
            let s = Date()
            _ = learner.recognize(v)
            times.append(Date().timeIntervalSince(s))
        }
        timing["recognize\(size)Ms"] = median(times) * 1000
        timing["rebuild\(size)Ms"] = rebuild * 1000
        report.p("| \(size) examples (\(kinds) kinds): recognize median / memory rebuild | \(String(format: "%.2f", median(times) * 1000)) ms / \(String(format: "%.0f", rebuild * 1000)) ms |")
    }
    let v0 = Date()
    _ = Loop.validate(saved.memory, deployed: .reference)
    timing["validateMs"] = Date().timeIntervalSince(v0) * 1000
    report.p("| held-out validation of \(saved.memory.examples.count) examples, 3 policies × 5 folds | \(String(format: "%.0f", timing["validateMs"]!)) ms |")
    timing["footprintMB"] = footprintMB()
    report.p("| process memory footprint after the suite (started at \(String(format: "%.0f", memoryBefore)) MB) | \(String(format: "%.0f", timing["footprintMB"]!)) MB |")
    report.p("\nOn the iPhone the same measurements appear in Loop → On this iPhone (model load, features, recognition, memory footprint).")
    report.json["timing"] = timing

    report.h("Checks")
    report.p(report.failures.isEmpty ? "All checks passed." : "Failed: " + report.failures.joined(separator: "; "))
    let tag = Perception.dinov2 == nil ? "vision" : "dinov2"
    try (report.lines.joined(separator: "\n") + "\n").write(to: out.appendingPathComponent("suite-\(tag).md"), atomically: true, encoding: .utf8)
    try JSONSerialization.data(withJSONObject: report.json, options: [.prettyPrinted, .sortedKeys]).write(to: out.appendingPathComponent("suite-\(tag).json"))
    print(report.lines.filter { $0.hasPrefix("- ") }.joined(separator: "\n"))
    print("wrote", out.appendingPathComponent("suite-\(tag).md").path)
    return report.failures.isEmpty ? 0 : 1
}
