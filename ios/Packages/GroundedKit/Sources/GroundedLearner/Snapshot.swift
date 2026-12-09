import Accelerate
import Foundation

/// Constants of the recognizer. Identical to `world/recognition.py`; see that module and
/// docs/RECOGNITION.md for where each value comes from.
public enum Tuning {
    public static let priorWeight = 6.0
    public static let maxPairs = 20000
    public static let instanceShare = 0.4
    public static let newConcentration = 3.0
    public static let minNew = 0.15
    public static let appearanceRange = (-6.0, 8.0)
    public static let counterTemperature = 0.05
    public static let cueLimit = log(3.0)
    public static let contextLimit = log(6.0)
    public static let sceneMatch = 0.65
    public static let sceneSoftness = 0.05
    public static let sceneMaxArea = 0.35
    public static let smoothing = 1.0
    public static let contrary = -0.5
    /// Different kinds that are related (jeans and trousers, a kettle and a mug) look more alike than
    /// unrelated ones. Measured with DINOv2-small on the object-discovery development split (1,529
    /// pairs of 28 labels): a two-part mixture, 63% at 0.04 ± 0.06 and 37% at 0.21 ± 0.13.
    /// The share is that split's mix of kinds, not a property of every home; see docs/ON_DEVICE.md.
    public static let relatedShare = 0.37
    public static let related = (mean: 0.21, sd: 0.133)
}

/// Mean and standard deviation of one pairwise similarity distribution.
public struct Spread: Codable, Hashable, Sendable {
    public var mean: Double
    public var sd: Double
    public init(_ mean: Double, _ sd: Double) {
        self.mean = mean
        self.sd = sd
    }
}

/// What "this similar" means for one encoder: another view of the same individual, another
/// individual of the same kind, a different kind.
public struct Calibration: Codable, Hashable, Sendable {
    public var instance: Spread
    public var category: Spread
    public var different: Spread
    public var samples: [String: Int] = [:]

    public init(instance: Spread, category: Spread, different: Spread) {
        self.instance = instance
        self.category = category
        self.different = different
    }

    /// Measured on real DINOv2-small views (recognition.py DEFAULT_CALIBRATION).
    public static let dinov2 = Calibration(instance: Spread(0.88, 0.06), category: Spread(0.20, 0.20),
                                           different: Spread(0.03, 0.10))

    /// Starting points before the learner has its own examples, per encoder. Unknown encoders start
    /// from the DINOv2 measurement and are re-estimated from taught examples like every other.
    public static var defaults: [String: Calibration] = [:]

    public static func prior(for encoder: String) -> Calibration {
        defaults[encoder] ?? defaults.first(where: { encoder.hasPrefix($0.key) })?.value ?? dinov2
    }

    /// A similarity at which two views look like the same individual.
    public var sameView: Double { instance.mean - 2 * instance.sd }
}

enum Vector {
    static func normalized(_ v: [Double]) -> [Double] {
        var norm = 0.0
        vDSP_svesqD(v, 1, &norm, vDSP_Length(v.count))
        let scale = 1 / (sqrt(norm) + 1e-9)
        return vDSP.multiply(scale, v)
    }

    static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var r = 0.0
        vDSP_dotprD(a, 1, b, 1, &r, vDSP_Length(min(a.count, b.count)))
        return r
    }
}

/// Taught views of one encoder: one normalized row per example, with its individual's categories.
struct Bank {
    struct Row {
        var id: String
        var instance: String
        var concepts: Set<String>
        var placeID: String?
        var asset: String?
        var taughtAs: [String] = []
    }

    var rows: [Row]
    var X: [[Double]]
    /// Category → row indices, in order of first appearance (Python dict insertion order).
    var members: [String: [Int]] = [:]
    var memberOrder: [String] = []

    init(rows: [Row], features: [[Double]]) {
        self.rows = rows
        X = features.map(Vector.normalized)
        for (i, row) in rows.enumerated() {
            for c in row.concepts.sorted() {
                if members[c] == nil { memberOrder.append(c) }
                members[c, default: []].append(i)
            }
        }
    }

    var dimension: Int { X.first?.count ?? 0 }

    func similarities(_ f: [Double]) -> [Double] { X.map { Vector.dot($0, f) } }
}

/// What recognition may use, rebuilt whenever memory changes: taught examples per encoder,
/// counterexamples, counted contexts and self-calibrated similarity.
public final class Snapshot {
    public let memory: Memory
    var banks: [String: Bank] = [:]
    public private(set) var calibration: [String: Calibration] = [:]
    /// Per encoder and category: how alike that category's individuals are, shrunk toward the pooled
    /// category spread by how many individuals it has. Mugs look more alike than toys.
    public private(set) var kinds: [String: [String: Spread]] = [:]
    var counters: [String: Bank] = [:]
    var identityCounters: [String: Bank] = [:]  // key: encoder + "\u{1}" + instance
    var distinct: [String: Set<String>] = [:]
    var conceptCounts: [String: Int] = [:]
    var cueCounts: [String: [String: Int]] = [:]  // cue key → concept → count
    var cueTotals: [String: Int] = [:]
    var cueValues: [String: Set<String>] = [:]
    var scenes: [(concepts: Set<String>, scene: [Double], encoder: String)] = []
    var total = 0

    public init(_ memory: Memory) {
        self.memory = memory
        var perEncoder: [String: ([Bank.Row], [[Double]])] = [:]
        var encoderOrder: [String] = []
        for example in memory.examples where !example.excluded && !example.features.isEmpty {
            guard let individual = memory.individuals[example.instance] else { continue }
            let row = Bank.Row(id: example.id, instance: example.instance, concepts: Set(individual.concepts),
                               placeID: example.placeID, asset: example.asset)
            if perEncoder[example.encoder] == nil { encoderOrder.append(example.encoder) }
            perEncoder[example.encoder, default: ([], [])].0.append(row)
            perEncoder[example.encoder, default: ([], [])].1.append(example.features)
        }
        for encoder in encoderOrder {
            let (rows, features) = perEncoder[encoder]!
            guard Set(features.map(\.count)).count == 1 else { continue }
            let bank = Bank(rows: rows, features: features)
            banks[encoder] = bank
            let c = Snapshot.calibrate(bank, prior: Calibration.prior(for: encoder))
            calibration[encoder] = c
            kinds[encoder] = Snapshot.kindSpreads(bank, pooled: c)
        }
        countContexts()
    }

    public func label(_ id: String) -> String { memory.label(id) }

    func phrase(_ id: String) -> String { Naming.phrase(label(id), spoken: memory.concepts[id]?.phrase) }

    func domains(_ id: String) -> Set<String> { Set(memory.concepts[id]?.domains ?? []) }

    /// Kinds of place a place belongs to.
    func placeConcepts(_ placeID: String?) -> Set<String> {
        guard let placeID, let place = memory.places[placeID] else { return [] }
        return Set(place.kinds)
    }

    private func countContexts() {
        var counterRows: [String: ([Bank.Row], [[Double]])] = [:]
        var identityRows: [String: ([Bank.Row], [[Double]])] = [:]
        for s in memory.sightings where !s.withdrawn {
            if let rejected = s.rejectedInstanceID, let f = s.features, let enc = s.encoder {
                let key = enc + "\u{1}" + rejected
                identityRows[key, default: ([], [])].0.append(Bank.Row(id: s.id, instance: s.id, concepts: [], asset: s.asset))
                identityRows[key, default: ([], [])].1.append(f)
            }
            if !s.negativeFor.isEmpty, let f = s.features, let enc = s.encoder {
                var row = Bank.Row(id: s.id, instance: s.id, concepts: Set(s.negativeFor), asset: s.asset)
                row.taughtAs = Array(Set(s.concepts)).sorted()
                counterRows[enc, default: ([], [])].0.append(row)
                counterRows[enc, default: ([], [])].1.append(f)
                for c in s.concepts {
                    for wrong in s.negativeFor where wrong != c {
                        distinct[c, default: []].insert(wrong)
                        distinct[wrong, default: []].insert(c)
                    }
                }
            }
            if s.concepts.isEmpty || s.basis == Sighting.confirmed { continue }
            let expanded = Set(s.concepts)
            total += 1
            for c in expanded { conceptCounts[c, default: 0] += 1 }
            var cues: Set<[String]> = []
            if let place = s.placeID {
                cues.insert(["place", place])
                for k in placeConcepts(place) { cues.insert(["kind", k]) }
            }
            for cue in cues {
                let key = cue[0] + "\u{1}" + cue[1]
                cueTotals[key, default: 0] += 1
                cueValues[cue[0], default: []].insert(cue[1])
                for c in expanded { cueCounts[key, default: [:]][c, default: 0] += 1 }
            }
            if let scene = s.scene, let enc = s.sceneEncoder, let bbox = s.bbox, bbox.count == 4,
                bbox[2] * bbox[3] < Tuning.sceneMaxArea
            {
                scenes.append((expanded, Vector.normalized(scene), enc))
            }
        }
        for (enc, (rows, features)) in counterRows where Set(features.map(\.count)).count == 1 {
            counters[enc] = Bank(rows: rows, features: features)
        }
        for (key, (rows, features)) in identityRows where Set(features.map(\.count)).count == 1 {
            identityCounters[key] = Bank(rows: rows, features: features)
        }
    }

    /// Smoothed likelihood ratio of seeing this cue with the category versus with other ones.
    func cue(_ concept: String, kind: String, value: String) -> Cue {
        let key = kind + "\u{1}" + value
        let nC = conceptCounts[concept] ?? 0
        let nNot = total - nC
        let hits = cueCounts[key]?[concept] ?? 0
        let hitsNot = (cueTotals[key] ?? 0) - hits
        let values = Double((cueValues[kind] ?? []).union([value]).count)
        var p = (Double(hits) + Tuning.smoothing) / (Double(nC) + Tuning.smoothing * values)
        var q = (Double(hitsNot) + Tuning.smoothing) / (Double(nNot) + Tuning.smoothing * values)
        if hits == 0 && hitsNot == 0 { p = 1; q = 1 }
        let label = self.label(value)
        return Cue(kind: kind, value: value, label: label,
                   phrase: kind == "kind" ? phrase(value) : label,
                   logLR: clip(log(p / q), -Tuning.cueLimit, Tuning.cueLimit),
                   seen: Double(hits), of: nC, others: Double(hitsNot), othersOf: nNot)
    }

    /// How often the category was seen in surroundings that look like these, versus other ones.
    func sceneCue(_ concept: String, scene: [Double], encoder: String?) -> Cue? {
        let v = Vector.normalized(scene)
        var mine = 0.0, theirs = 0.0
        var nMine = 0, nTheirs = 0
        for entry in scenes where entry.encoder == encoder && entry.scene.count == v.count {
            let match = 1 / (1 + exp(-(Vector.dot(v, entry.scene) - Tuning.sceneMatch) / Tuning.sceneSoftness))
            if entry.concepts.contains(concept) {
                mine += match
                nMine += 1
            } else {
                theirs += match
                nTheirs += 1
            }
        }
        if mine + theirs < 0.5 { return nil }
        let s = Tuning.smoothing
        let ratio = ((mine + s) / (Double(nMine) + 2 * s)) / ((theirs + s) / (Double(nTheirs) + 2 * s))
        return Cue(kind: "scene", value: "surroundings", label: "these surroundings", phrase: "these surroundings",
                   logLR: clip(log(ratio), -Tuning.cueLimit, Tuning.cueLimit),
                   seen: (mine * 100).rounded() / 100, of: nMine, others: (theirs * 100).rounded() / 100,
                   othersOf: nTheirs)
    }

    /// The pooled calibration with the category spread of one category, if it has its own.
    func calibration(_ encoder: String, for concept: String) -> Calibration? {
        guard var c = calibration[encoder] else { return nil }
        if let spread = kinds[encoder]?[concept] { c.category = spread }
        return c
    }

    /// Each category's own spread of similarity between its individuals, shrunk toward the pooled one.
    static func kindSpreads(_ bank: Bank, pooled: Calibration) -> [String: Spread] {
        var result: [String: Spread] = [:]
        for c in bank.memberOrder {
            let mask = bank.members[c]!
            var x = Samples()
            for (k, a) in mask.enumerated() {
                for b in mask[(k + 1)...] where bank.rows[a].instance != bank.rows[b].instance {
                    x.add(Vector.dot(bank.X[a], bank.X[b]), unit: pairKey(bank.rows[a].instance, bank.rows[b].instance),
                          independent: [bank.rows[a].instance, bank.rows[b].instance])
                }
            }
            guard !x.values.isEmpty else { continue }
            let spread = x.shrink(toward: pooled.category)
            result[c] = Spread(max(min(spread.mean, pooled.instance.mean - 0.05), pooled.different.mean + 0.02), spread.sd)
        }
        return result
    }

    static func pairKey(_ a: String, _ b: String) -> String { a < b ? a + "|" + b : b + "|" + a }

    /// Pairwise similarities with the independent things behind them. Views of one thing are not
    /// independent: every pair of individuals (or every individual, for its own views) counts once
    /// however many views of it were taught, and the evidence weighs as many observations as
    /// independent things took part. More views of the same things (a teacher confirming or
    /// correcting the same thing again) add pairs, not evidence.
    struct Samples {
        var values: [Double] = []
        var units: [String] = []
        var independent: Set<String> = []

        mutating func add(_ value: Double, unit: String, independent things: [String]) {
            values.append(value)
            units.append(unit)
            independent.formUnion(things)
        }

        /// Mean and spread, shrunk toward a prior worth `Tuning.priorWeight` observations.
        func shrink(toward prior: Spread) -> Spread {
            var counts: [String: Int] = [:]
            for u in units { counts[u, default: 0] += 1 }
            let w = units.map { 1 / Double(counts[$0]!) }
            let total = w.reduce(0, +)
            let weight = Double(min(values.count, independent.count))
            let sampleMean = values.isEmpty ? 0 : zip(w, values).map { $0 * $1 }.reduce(0, +) / total
            let mu = (Tuning.priorWeight * prior.mean + weight * sampleMean) / (Tuning.priorWeight + weight)
            let spread = values.isEmpty ? 0 : zip(w, values).map { $0 * ($1 - mu) * ($1 - mu) }.reduce(0, +) / total
            let variance = (Tuning.priorWeight * (prior.sd * prior.sd + (prior.mean - mu) * (prior.mean - mu)) + weight * spread)
                / (Tuning.priorWeight + weight)
            return Spread(mu, max(0.03, sqrt(variance)))
        }
    }

    /// Estimate the three pairwise similarity distributions from the learner's own taught examples:
    /// views of one individual, individuals of one kind (units: pairs of individuals, weighed by the
    /// individuals), and different kinds (units: pairs of individuals, weighed by the pairs of kinds).
    static func calibrate(_ bank: Bank, prior: Calibration) -> Calibration {
        let n = bank.rows.count
        var samples: [String: Samples] = ["instance": Samples(), "category": Samples(), "different": Samples()]
        let kindKeys = bank.rows.map { $0.concepts.sorted().joined(separator: "+") }
        if n > 1 {
            var pairs: [(Int, Int)] = []
            pairs.reserveCapacity(n * (n - 1) / 2)
            for i in 0..<n { for j in (i + 1)..<n { pairs.append((i, j)) } }
            if pairs.count > Tuning.maxPairs {
                // Deterministic thinning; Python samples with a seeded generator.
                let stride = Double(pairs.count) / Double(Tuning.maxPairs)
                pairs = (0..<Tuning.maxPairs).map { pairs[Int(Double($0) * stride)] }
            }
            for (a, b) in pairs {
                let value = Vector.dot(bank.X[a], bank.X[b])
                let (i, j) = (bank.rows[a].instance, bank.rows[b].instance)
                if i == j {
                    samples["instance"]!.add(value, unit: i, independent: [i])
                } else if !bank.rows[a].concepts.isDisjoint(with: bank.rows[b].concepts) {
                    samples["category"]!.add(value, unit: pairKey(i, j), independent: [i, j])
                } else {
                    samples["different"]!.add(value, unit: pairKey(i, j), independent: [pairKey(kindKeys[a], kindKeys[b])])
                }
            }
        }
        var c = Calibration(instance: samples["instance"]!.shrink(toward: prior.instance),
                            category: samples["category"]!.shrink(toward: prior.category),
                            different: samples["different"]!.shrink(toward: prior.different))
        c.category.mean = min(c.category.mean, c.instance.mean - 0.05)
        c.different.mean = min(c.different.mean, c.category.mean - 0.02)
        c.samples = samples.mapValues(\.values.count)
        return c
    }
}

func clip(_ x: Double, _ lo: Double, _ hi: Double) -> Double { min(hi, max(lo, x)) }
