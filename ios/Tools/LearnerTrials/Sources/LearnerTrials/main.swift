import CoreGraphics
import Foundation
import GroundedLearner
import GroundedVision
import ImageIO

// Usage: swift run --package-path ios/Tools/LearnerTrials LearnerTrials [repo root] [--dinov2] [--calibrate | --calibrate-dev]
// Reads docs/TEST_IMAGES.json and the cached photos in build/test-images (make recognition-trials
// ARGS=--fetch downloads and verifies them). Writes build/ios-trials/report-{vision,dinov2}.{md,json}.

struct Manifest: Decodable {
    struct Image: Decodable {
        struct Teacher: Decodable {
            var object: String
            var box: [Double]
            var place: String?
            var kind: String?
        }
        var file: String
        var teacher: Teacher
        var artist: String?
        var license: String?
    }
    struct Scenarios: Decodable {
        struct Rolls: Decodable { var sequence: [String] }
        struct Categories: Decodable {
            var taught: [String]
            var untaught: [String]
            var order: [String: [String]]
        }
        var rolls: Rolls
        var categories: Categories
    }
    var images: [String: Image]
    var scenarios: Scenarios
}

let args = CommandLine.arguments.dropFirst()
let root = URL(fileURLWithPath: args.first { !$0.hasPrefix("--") } ?? FileManager.default.currentDirectoryPath)
let cache = root.appendingPathComponent("build/test-images")
let out = root.appendingPathComponent("build/ios-trials")
let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: root.appendingPathComponent("docs/TEST_IMAGES.json")))
try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
Perception.registerCalibration()
// --dinov2: the Mac learner's encoder converted to Core ML (scripts/convert_dinov2_coreml.py).
if args.contains("--dinov2") {
    Perception.dinov2 = try DINOv2Encoder(url: root.appendingPathComponent("ios/App/Models/DINOv2Small.mlpackage"))
}
let confirmAll = args.contains("--confirm")
let tag = (Perception.dinov2 == nil ? "vision" : "dinov2") + (confirmAll ? "-confirm" : "")

func load(_ id: String) throws -> CGImage {
    let url = cache.appendingPathComponent(manifest.images[id]!.file)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { throw PerceptionError.emptyCrop }
    // Apply EXIF orientation, as the phone does before perception.
    let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                    kCGImageSourceThumbnailMaxPixelSize: 1600]
    guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { throw PerceptionError.emptyCrop }
    return image
}

func rect(_ b: [Double]) -> CGRect { CGRect(x: b[0], y: b[1], width: b[2], height: b[3]) }

// --device=selftest-run.json: compare a physical iPhone's DeviceSelfTest run (Debug app,
// GM_SELFTEST=run, copied back with devicectl) with this Mac: features of the same teacher boxes and
// the categories trial's outcomes. Writes build/ios-trials/device-dinov2.md.
if let arg = args.first(where: { $0.hasPrefix("--device=") }) {
    let run = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: String(arg.dropFirst("--device=".count))))) as! [String: Any]
    let deviceFeatures = run["features"] as! [String: [Double]]
    var cosines: [(String, Double)] = []
    for (id, f) in deviceFeatures.sorted(by: { $0.key < $1.key }) {
        let photo = try load(id)
        let view = try Perception.view(of: photo, box: rect(manifest.images[id]!.teacher.box), session: id, placeID: nil, asset: nil, scene: nil)
        cosines.append((id, cosine(view.features, f)))
    }
    let sorted = cosines.map(\.1).sorted()
    var md = "# iPhone and Mac: the same learner on the same photos\n\n"
    md += "Device run started \(run["started"] ?? "?"), encoder `\(run["encoder"] ?? "?")`. The Mac side uses the same Core ML model "
    md += "(`ios/App/Models/DINOv2Small.mlpackage`) through LearnerTrials.\n\n"
    md += String(format: "Feature agreement on %d teacher boxes: cosine median %.4f, minimum %.4f (%@).\n\n", sorted.count, sorted[sorted.count / 2], sorted[0],
                 cosines.min(by: { $0.1 < $1.1 })!.0)
    for key in ["categories", "categoriesConfirming"] {
        guard let dev = run[key] as? [[String: Any]],
              let macData = try? Data(contentsOf: out.appendingPathComponent(key == "categories" ? "report-dinov2.json" : "report-dinov2-confirm.json")),
              let mac = (try JSONSerialization.jsonObject(with: macData) as? [String: Any])?["categories"] as? [[String: Any]] else { continue }
        let same = zip(dev, mac).filter { ($0["outcome"] as? String) == ($1["outcome"] as? String) }.count
        let dp = zip(dev, mac).map { abs(($0["probability"] as! Double) - ($1["probability"] as! Double)) }.max() ?? 0
        md += "- \(key == "categories" ? "Answer-only teacher" : "Confirming teacher"): \(same) of \(dev.count) photos have the same outcome on both; largest probability difference \(String(format: "%.3f", dp)).\n"
    }
    try md.write(to: out.appendingPathComponent("device-dinov2.md"), atomically: true, encoding: .utf8)
    print(md)
    exit(0)
}

// --suite: the reliability suite (Suite.swift); with --dinov2 it also times the model load.
if args.contains("--suite") {
    let model = Perception.dinov2 == nil ? nil : root.appendingPathComponent("ios/App/Models/DINOv2Small.mlpackage")
    Perception.dinov2 = nil
    let c = manifest.scenarios.categories
    let code = try runSuite(images: manifest.images.mapValues { ($0.file, $0.teacher.object, $0.teacher.place, $0.teacher.kind) }, order: c.order, taught: c.taught,
                            untaught: c.untaught, rolls: manifest.scenarios.rolls.sequence, load: load, box: { rect(manifest.images[$0]!.teacher.box) },
                            out: out, modelURL: model)
    exit(code)
}

// MARK: calibration measurement

/// Bounding box (normalized, top-left origin) of the white pixels of a mask PNG.
func maskBox(_ url: URL) -> CGRect? {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
        let mask = CGImageSourceCreateImageAtIndex(source, 0, nil)
    else { return nil }
    let w = mask.width, h = mask.height
    var pixels = [UInt8](repeating: 0, count: w * h)
    guard let ctx = CGContext(data: &pixels, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
                              space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)
    else { return nil }
    ctx.draw(mask, in: CGRect(x: 0, y: 0, width: w, height: h))
    var minX = w, minY = h, maxX = -1, maxY = -1
    for y in 0..<h { for x in 0..<w where pixels[y * w + x] > 127 { minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y) } }
    guard maxX > minX, maxY > minY else { return nil }
    return CGRect(x: Double(minX) / Double(w), y: Double(minY) / Double(h), width: Double(maxX - minX) / Double(w), height: Double(maxY - minY) / Double(h))
}

if args.contains("--calibrate-dev") {
    // The object-discovery development split: a tuning set, separate from the trial photos and from
    // every frozen holdout. Same-kind pairs are taken only across different photos.
    struct Discovery: Decodable {
        struct Item: Decodable {
            struct Target: Decodable { var mask: String; var label: String }
            var id: String
            var targets: [Target]
        }
        var splits: [String: [Item]]
    }
    let data = try JSONDecoder().decode(Discovery.self, from: Data(contentsOf: root.appendingPathComponent("docs/OBJECT_DISCOVERY_DATA.json")))
    let dir = root.appendingPathComponent("build/discovery-data")
    var items: [(photo: String, label: String, f: [Double], g: [Double])] = []
    for item in data.splits["development"]! {
        guard let source = CGImageSourceCreateWithURL(dir.appendingPathComponent(item.id + ".jpg") as CFURL, nil),
            let photo = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { continue }
        for t in item.targets {
            guard let box = maskBox(dir.appendingPathComponent(t.mask)), box.width * box.height > 0.004,
                let crop = Perception.crop(photo, to: box)
            else { continue }
            let shifted = box.offsetBy(dx: box.width * 0.06, dy: box.height * 0.04).insetBy(dx: box.width * 0.05, dy: box.height * 0.05)
            items.append((item.id, t.label, try Perception.features(of: crop), try Perception.features(of: Perception.crop(photo, to: shifted)!)))
        }
    }
    if let dump = args.first(where: { $0.hasPrefix("--dump=") }) {
        let rows = items.map { ["photo": $0.photo, "label": $0.label, "f": $0.f.map { String($0) }.joined(separator: " ")] }
        try JSONSerialization.data(withJSONObject: rows).write(to: URL(fileURLWithPath: String(dump.dropFirst(7))))
    }
    var instance: [Double] = [], same: [Double] = [], different: [Double] = []
    for i in items.indices {
        instance.append(cosine(items[i].f, items[i].g))
        for j in items.indices where j > i && items[i].photo != items[j].photo {
            (items[i].label == items[j].label ? { same.append($0) } : { different.append($0) })(cosine(items[i].f, items[j].f))
        }
    }
    for (name, x) in [("reframed same target (instance proxy)", instance), ("same label, different photos", same), ("different labels, different photos", different)] {
        let m = x.reduce(0, +) / Double(x.count)
        let sd = (x.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(x.count)).squareRoot()
        print(String(format: "%@: n=%d mean=%.3f sd=%.3f median=%.3f", name, x.count, m, sd, x.sorted()[x.count / 2]))
    }
    exit(0)
}

if args.contains("--holdout") {
    // A one-time independent check on the frozen object-discovery holdout (24 cluttered photos, 146
    // masked targets of 63 labels), never used to design or tune the learner. Targets are shown one at a
    // time in photo order, each assessed before the scripted teacher answers.
    struct Discovery: Decodable {
        struct Item: Decodable {
            struct Target: Decodable { var mask: String; var label: String }
            var id: String
            var targets: [Target]
        }
        var splits: [String: [Item]]
    }
    let data = try JSONDecoder().decode(Discovery.self, from: Data(contentsOf: root.appendingPathComponent("docs/OBJECT_DISCOVERY_DATA.json")))
    let dir = root.appendingPathComponent("build/discovery-data")
    var views: [(label: String, sight: Sight)] = []
    for item in data.splits["holdout"]!.sorted(by: { $0.id < $1.id }) {
        guard let source = CGImageSourceCreateWithURL(dir.appendingPathComponent(item.id + ".jpg") as CFURL, nil),
            let photo = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { continue }
        for t in item.targets {
            guard let box = maskBox(dir.appendingPathComponent(t.mask)), box.width * box.height > 0.002,
                let crop = Perception.crop(photo, to: box)
            else { continue }
            views.append((t.label, Sight(session: item.id, features: try Perception.features(of: crop), encoder: Perception.encoder,
                                         bbox: [box.minX, box.minY, box.width, box.height].map(Double.init))))
        }
    }
    var text = "# Independent check: object-discovery holdout\n\n\(views.count) masked targets (boxes ≥ 0.2% of the photo) of \(Set(views.map(\.label)).count) labels from the frozen holdout in `docs/OBJECT_DISCOVERY_DATA.json`, shown in photo order with `\(Perception.encoder)` features. Each view is assessed before the scripted teacher answers.\n\n| teacher | named correctly | named wrongly (known kind) | named wrongly (new kind) | asked, right first | asked, other | new, asked |\n|---|---|---|---|---|---|---|\n"
    var errorsByPair: [Bool: [String: Int]] = [:]
    for confirm in [false, true] {
        let learner = Learner()
        var t = Tally()
        var taught: Set<String> = []
        var wrong: [String: Int] = [:]
        for v in views {
            let truth = Naming.concept(v.label).id
            let r = learner.recognize(v.sight)
            let o = Outcome.judge(decision: r.decision, top: r.top?.conceptID, second: r.hypotheses.dropFirst().first?.conceptID,
                                  truth: truth, truthWasKnown: taught.contains(truth))
            t.add(o)
            if o == .confidentError && !taught.contains(truth) { t.novelErrors += 1 }
            if o == .confidentError { wrong["\(v.label) as \(r.top!.label)", default: 0] += 1 }
            if let q = learner.question(for: r) {
                let proposed = q.proposed.map { learner.memory.label($0) }
                let reply: Reply
                switch q.mode {
                case .name: reply = .name(v.label)
                case .choose where proposed.contains(v.label): reply = .choose(truth)
                case _ where proposed.contains(v.label): reply = .yes()
                default: reply = .correct(v.label)
                }
                learner.teach(v.sight, reply: reply, recognition: r, question: q)
                taught.insert(truth)
            } else if o == .confidentError {
                learner.teach(v.sight, reply: .correct(v.label), recognition: r, question: nil)
                taught.insert(truth)
            } else if confirm {
                learner.teach(v.sight, reply: .yes(), recognition: r, question: nil)
            }
        }
        errorsByPair[confirm] = wrong
        text += "| \(confirm ? "answers and confirms" : "answers questions") | \(t[.namedCorrectly]) | \(t[.confidentError] - t.novelErrors) | \(t.novelErrors) | \(t[.askedRightFirst]) | \(t[.askedRightSecond] + t[.askedWithoutIt]) | \(t[.newAndAsked]) |\n"
    }
    text += "\nConfident errors (teacher answers and confirms): " + errorsByPair[true]!.sorted { $0.key < $1.key }.map { "\($0.key)\($0.value > 1 ? " ×\($0.value)" : "")" }.joined(separator: ", ") + ".\n"
    print(text)
    try text.write(to: out.appendingPathComponent("holdout-\(tag).md"), atomically: true, encoding: .utf8)
    exit(0)
}

if args.contains("--calibrate") {
    var features: [(String, [Double])] = []
    var jittered: [(Double)] = []
    for (id, image) in manifest.images.sorted(by: { $0.key < $1.key }) {
        let photo = try load(id)
        let box = rect(image.teacher.box)
        let f = try Perception.features(of: Perception.crop(photo, to: box)!)
        features.append((image.teacher.object, f))
        // A second view of the same individual: the same thing, framed differently.
        let shifted = box.offsetBy(dx: box.width * 0.06, dy: box.height * 0.04).insetBy(dx: box.width * 0.05, dy: box.height * 0.05)
        let g = try Perception.features(of: Perception.crop(photo, to: shifted)!)
        jittered.append(cosine(f, g))
    }
    var same: [Double] = [], different: [Double] = []
    for i in features.indices {
        for j in features.indices where j > i {
            let s = cosine(features[i].1, features[j].1)
            if features[i].0 == features[j].0 { same.append(s) } else { different.append(s) }
        }
    }
    let line = { (name: String, x: [Double]) -> String in
        let m = x.reduce(0, +) / Double(x.count)
        let sd = (x.map { ($0 - m) * ($0 - m) }.reduce(0, +) / Double(x.count)).squareRoot()
        let sorted = x.sorted()
        return String(format: "%@: n=%d mean=%.3f sd=%.3f median=%.3f p25=%.3f p75=%.3f", name, x.count, m, sd,
                      sorted[x.count / 2], sorted[x.count / 4], sorted[3 * x.count / 4])
    }
    print("encoder", Perception.encoder, "dimension", features[0].1.count)
    print(line("reframed same photo (instance proxy)", jittered))
    print(line("same kind, different photos", same))
    print(line("different kinds", different))
    exit(0)
}

func cosine(_ a: [Double], _ b: [Double]) -> Double {
    var dot = 0.0, na = 0.0, nb = 0.0
    for i in a.indices { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
    return dot / ((na * nb).squareRoot() + 1e-12)
}

// MARK: scenarios

struct Row: Codable {
    var photo: String
    var truth: String
    var place: String?
    var decision: String
    var guess: String?
    var probability: Double
    var similarity: Double?
    var outcome: String
    var asked: String?
    var explanation: String
}

func run(_ name: String, sequence: [String]) throws -> (rows: [Row], learner: Learner) {
    let learner = Learner()
    var rows: [Row] = []
    var places: [String: Place] = [:]
    var taught: Set<String> = []
    for id in sequence {
        let image = manifest.images[id]!
        let truth = image.teacher.object
        let photo = try load(id)
        var placeID: String?
        if let p = image.teacher.place {
            places[p] = places[p] ?? learner.place(named: p, kind: image.teacher.kind)
            placeID = places[p]!.id
        }
        let scene = try Perception.features(of: photo)
        let view = try Perception.view(of: photo, box: rect(image.teacher.box), session: id, placeID: placeID,
                                       asset: image.file, scene: scene)
        let r = learner.recognize(view)
        let question = learner.question(for: r)
        let known = taught.contains(Naming.concept(truth).id)
        let outcome = Outcome.judge(decision: r.decision, top: r.top?.conceptID,
                                    second: r.hypotheses.dropFirst().first?.conceptID,
                                    truth: Naming.concept(truth).id, truthWasKnown: known)
        rows.append(Row(photo: id, truth: truth, place: image.teacher.kind, decision: r.decision.rawValue,
                        guess: r.top?.label, probability: r.top?.probability ?? 0, similarity: r.top?.appearance.similarity,
                        outcome: outcome.title, asked: question?.text, explanation: r.explanation))
        if outcome == .confidentError, args.contains("--debug") {
            let cal = r.calibration!
            print("CONFIDENT ERROR", id, "truth", truth, "said", r.top!.label, String(format: "p=%.3f novel=%.3f", r.top!.probability, r.novel))
            print(String(format: "  cal inst %.2f±%.2f cat %.2f±%.2f diff %.2f±%.2f examples %d", cal.instance.mean, cal.instance.sd, cal.category.mean, cal.category.sd, cal.different.mean, cal.different.sd, r.examples))
            for h in r.hypotheses { print(String(format: "  %@ s=%.3f n=%d app=%.2f ctx=%.2f p=%.3f", h.label, h.appearance.similarity, h.appearance.compared, h.appearance.logLR, h.contextLogLR, h.probability)) }
        }
        // The scripted teacher of scripts/recognition_trials.py: answers only what it is asked.
        // --confirm: a teacher who also says "That's right" to everything recognized correctly.
        if question == nil, confirmAll, outcome == .namedCorrectly {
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
    }
    return (rows, learner)
}

let c = manifest.scenarios.categories
let longest = c.order.values.map(\.count).max()!
var categoryOrder: [String] = []
for i in 0..<longest { for k in c.taught where i < c.order[k]!.count { categoryOrder.append(c.order[k]![i]) } }
for i in 0..<longest { for k in c.untaught where i < c.order[k]!.count { categoryOrder.append(c.order[k]![i]) } }

var report = "# On-device learner: recognition trials\n\n"
report += "Swift learner (`GroundedLearner`) with `\(Perception.encoder)` features, run on this Mac with the "
report += "same licensed photos, teacher boxes and scripted teacher as `scripts/recognition_trials.py`. Each photo is assessed before "
report += "anything about it is taught. Few hand-picked photos: indicative, not a calibrated accuracy.\n"
var json: [String: [Row]] = [:]
var summaries: [String: [String: Int]] = [:]
for (name, sequence) in [("categories", categoryOrder), ("rolls", manifest.scenarios.rolls.sequence)] {
    let (rows, learner) = try run(name, sequence: sequence)
    json[name] = rows
    var counts: [String: Int] = [:]
    for r in rows { counts[r.outcome, default: 0] += 1 }
    summaries[name] = counts
    report += "\n## \(name)\n\n| outcome | photos |\n|---|---|\n"
    for (k, v) in counts.sorted(by: { $0.value > $1.value }) { report += "| \(k) | \(v) |\n" }
    report += "\nQuestions about things: \(rows.filter { $0.asked != nil }.count) for \(rows.count) photos.\n\n"
    report += "| photo | truth | where | decision | first guess | p | similarity | outcome |\n|---|---|---|---|---|---|---|---|\n"
    for r in rows {
        report += "| \(r.photo) | \(r.truth) | \(r.place ?? "—") | \(r.decision) | \(r.guess ?? "—") | "
            + String(format: "%.2f", r.probability) + " | " + (r.similarity.map { String(format: "%.3f", $0) } ?? "—")
            + " | \(r.outcome) |\n"
    }
    if let run = Loop.validate(learner.memory, deployed: learner.policy) {
        report += "\nHeld-out validation after the scenario (\(run.folds) folds, \(run.views) taught views, \(run.individuals) individuals):\n\n"
        report += "| policy | named correctly | confident errors | asked, right first | asked, right second | other |\n|---|---|---|---|---|---|\n"
        for p in Loop.candidates {
            let t = run.results[p.name]!
            report += "| \(p.name) | \(t[.namedCorrectly]) | \(t[.confidentError]) | \(t[.askedRightFirst]) | \(t[.askedRightSecond]) | \(t[.askedWithoutIt] + t[.newAndAsked]) |\n"
        }
        report += "\nGate: \(run.reason)\n"
    }
}
try report.write(to: out.appendingPathComponent("report-\(tag).md"), atomically: true, encoding: .utf8)
let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
try encoder.encode(json).write(to: out.appendingPathComponent("report-\(tag).json"))
for (k, v) in summaries.sorted(by: { $0.key < $1.key }) { print(k, v.sorted { $0.key < $1.key }) }
print("wrote", out.appendingPathComponent("report-\(tag).md").path)
