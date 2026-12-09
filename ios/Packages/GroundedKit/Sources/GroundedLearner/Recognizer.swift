import Foundation

public enum Decision: String, Codable, Hashable, Sendable, CaseIterable {
    case known, tentative, ambiguous, similar, novel
}

/// One context term: where it was (place, kind of place, surroundings).
public struct Cue: Codable, Hashable, Sendable {
    public var kind: String
    public var value: String
    public var label: String
    public var phrase: String
    public var logLR: Double
    public var seen: Double
    public var of: Int
    public var others: Double
    public var othersOf: Int
    public var used = false
}

public struct Appearance: Codable, Hashable, Sendable {
    public var similarity: Double
    public var compared: Int
    public var logLR: Double
    public var words: String
    public var individuals: Int
    public var examples: Int
    public var nearestExample: String
    public var nearestAsset: String?
    public var nearestPlace: String?
}

public struct CounterEvidence: Codable, Hashable, Sendable {
    public var similarity: Double
    public var logLR: Double
    public var taughtAs: [String]
    public var sightingID: String
    public var asset: String?
}

public struct Hypothesis: Codable, Hashable, Sendable {
    public var conceptID: String
    public var label: String
    public var phrase: String
    public var kinds: String
    public var instanceID: String
    public var instanceLabel: String?
    public var sameIndividual: Double
    public var identityState: String
    public var matchingInstances: [String]
    public var appearance: Appearance
    public var counter: CounterEvidence?
    public var context: [Cue]
    public var deciding: String?
    public var contextLogLR: Double
    public var firstHere: Bool
    public var firstHereLabel: String?
    public var distinctFrom: [String]
    public var probability = 0.0
    public var byAppearance = 0.0
    var score = 0.0
    var appearanceScore = 0.0
}

public struct Recognition: Codable, Hashable, Sendable {
    public var decision: Decision = .novel
    public var conflict = false
    public var contraryContext = false
    public var novel = 1.0
    public var conceptID: String?
    public var hypotheses: [Hypothesis] = []
    public var calibration: Calibration?
    public var examples = 0
    public var placeID: String?
    public var explanation = ""

    public var top: Hypothesis? { hypotheses.first }
}

/// A view of one thing to recognize.
public struct Region: Sendable {
    public var features: [Double]
    public var encoder: String
    /// Normalized x, y, width, height.
    public var bbox: [Double]

    public init(features: [Double], encoder: String, bbox: [Double] = [0, 0, 1, 1]) {
        self.features = features
        self.encoder = encoder
        self.bbox = bbox
    }
}

/// Where a view was taken.
public struct ViewContext: Sendable {
    public var placeID: String?
    public var scene: [Double]?
    public var sceneEncoder: String?

    public init(placeID: String? = nil, scene: [Double]? = nil, sceneEncoder: String? = nil) {
        self.placeID = placeID
        self.scene = scene
        self.sceneEncoder = sceneEncoder
    }
}

/// Decision thresholds. These are engineering thresholds on a posterior built from similarities, not
/// calibrated certainty. The learning loop may deploy a stricter or looser policy only when held-out
/// validation shows it does not add confident errors.
public struct Policy: Codable, Hashable, Sendable {
    public var known = 0.9
    public var knownMargin = 0.5
    public var ambiguous = 0.2
    public var ambiguousGap = 0.35
    public var similar = 0.15
    public var name = "reference"

    public init(name: String = "reference", known: Double = 0.9, knownMargin: Double = 0.5) {
        self.name = name
        self.known = known
        self.knownMargin = knownMargin
    }

    public static let reference = Policy()

    func confident(_ p: Double, rival: Double, similarity: Double, calibration: Calibration) -> Bool {
        p >= known && p - rival >= knownMargin && similarity >= calibration.category.mean
    }
}

public enum Recognizer {
    static func logPhi(_ z: Double) -> Double { log(max(0.5 * erfc(-z / 2.0.squareRoot()), 1e-300)) }

    /// Log density of the largest of n similarities drawn from N(mean, sd).
    static func logBestOf(_ x: Double, _ n: Int, _ mean: Double, _ sd: Double) -> Double {
        let z = (x - mean) / sd
        return log(Double(n)) - 0.5 * z * z - log(sd) + Double(n - 1) * logPhi(z)
    }

    /// Log density and log CDF of similarity to a different kind: the learned spread of unrelated kinds
    /// and, with weight `Tuning.relatedShare`, related ones.
    static func differentLog(_ x: Double, _ d: Spread) -> (density: Double, cdf: Double) {
        let r = Tuning.relatedShare
        guard r > 0 else {
            let z = (x - d.mean) / d.sd
            return (-0.5 * z * z - log(d.sd), logPhi(z))
        }
        let z1 = (x - d.mean) / d.sd, z2 = (x - Tuning.related.mean) / Tuning.related.sd
        return (logAddExp(log(1 - r) - 0.5 * z1 * z1 - log(d.sd), log(r) - 0.5 * z2 * z2 - log(Tuning.related.sd)),
                logAddExp(log(1 - r) + logPhi(z1), log(r) + logPhi(z2)))
    }

    static func logBestOfDifferent(_ x: Double, _ n: Int, _ d: Spread) -> Double {
        let l = differentLog(x, d)
        return log(Double(n)) + l.density + Double(n - 1) * l.cdf
    }

    static func logAddExp(_ a: Double, _ b: Double) -> Double {
        let m = max(a, b)
        return m + log1p(exp(-abs(a - b)))
    }

    /// Log-likelihood ratio that a region belongs to a category (as one of its individuals again, or
    /// another of its kind) rather than to something else, from its similarity to the category's
    /// nearest taught example and, when the category has several individuals, to the nearest
    /// example of another of them. Both sides model these as the top two of n comparisons, so a view
    /// that resembles one member but none of the others (a kettle next to one mug among many) gains
    /// less than one the whole category agrees on. Monotone in both similarities.
    public static func appearanceLogLR(_ s: Double, _ c: Calibration, n: Int = 1, individual: Bool = true,
                                       second: Double? = nil) -> Double {
        let n = max(1, n)
        let m = n - 1
        let pair = m >= 1 ? second : nil
        func ratio(_ x: Double, _ y: Double?) -> Double {
            var same = log(1 - Tuning.instanceShare) + logBestOf(x, n, c.category.mean, c.category.sd)
            var different = logBestOfDifferent(x, n, c.different)
            var again: Double?
            if individual {
                let z = (x - c.instance.mean) / c.instance.sd
                again = log(Tuning.instanceShare) - 0.5 * z * z - log(c.instance.sd)
            }
            if let y {
                // The other n - 1 individuals: the best of them is y, below x unless x is this one again.
                let kind = logBestOf(y, m, c.category.mean, c.category.sd)
                same += kind - Double(m) * logPhi((x - c.category.mean) / c.category.sd)
                different += logBestOfDifferent(y, m, c.different) - Double(m) * differentLog(x, c.different).cdf
                again = again.map { $0 + kind }
            }
            if let again { same = logAddExp(same, again) }
            return same - different
        }
        func floor(_ k: Int) -> Double { c.different.mean + c.different.sd * (k == 1 ? 0 : (2 * log(Double(k))).squareRoot() * 0.7) }
        // Below what a different kind typically reaches, the tails could turn back up; keep it monotone.
        let f1 = floor(n)
        let x = max(s, f1)
        var value: Double
        if let pair {
            let y = min(max(pair, floor(m)), x)
            value = ratio(x, y) - (x - s) / c.different.sd - (y - pair) / c.different.sd
        } else {
            value = ratio(x, nil) - (x - s) / c.different.sd
        }
        return clip(value, Tuning.appearanceRange.0, Tuning.appearanceRange.1)
    }

    /// Of the ways this similarity fits the category, how much is "the same individual".
    public static func individualShare(_ s: Double, _ c: Calibration, n: Int = 1) -> Double {
        let z = (s - c.instance.mean) / c.instance.sd
        let a = log(Tuning.instanceShare) - 0.5 * z * z - log(c.instance.sd)
        let b = log(1 - Tuning.instanceShare) + logBestOf(s, max(1, n), c.category.mean, c.category.sd)
        return 1 / (1 + exp(min(50, b - a)))
    }

    /// Words for a similarity, relative to what this learner has measured, not a percentage.
    public static func resemblance(_ s: Double, _ c: Calibration) -> String {
        if s >= c.instance.mean - c.instance.sd { return "looks just like" }
        if s >= c.category.mean + 1.5 * c.category.sd { return "closely resembles" }
        if s >= c.category.mean + 0.5 * c.category.sd { return "resembles" }
        return "slightly resembles"
    }

    static func softmax(_ scores: [Double]) -> [Double] {
        let m = scores.max() ?? 0
        let e = scores.map { exp($0 - m) }
        let total = e.reduce(0, +)
        return e.map { $0 / total }
    }

    /// Candidate categories for a region with meaningful uncertainty and the evidence behind each.
    /// Reads memory; never writes it.
    public static func recognize(_ snapshot: Snapshot, _ region: Region, _ context: ViewContext = ViewContext(),
                                 policy: Policy = .reference) -> Recognition {
        var result = Recognition()
        guard let bank = snapshot.banks[region.encoder], let calibration = snapshot.calibration[region.encoder],
            !region.features.isEmpty, region.features.count == bank.dimension
        else {
            result.explanation = explain(result, snapshot, rival: nil)
            return result
        }
        let candidates = bank.memberOrder.filter {
            let d = snapshot.domains($0)
            return !d.contains("place") || d.contains("object")
        }
        if candidates.isEmpty {
            result.explanation = explain(result, snapshot, rival: nil)
            return result
        }
        let f = Vector.normalized(region.features)
        let sims = bank.similarities(f)
        let counters = snapshot.counters[region.encoder]
        let counterSims = counters.flatMap { $0.dimension == f.count ? $0.similarities(f) : nil }
        let bbox = region.bbox.count == 4 ? region.bbox : [0, 0, 1, 1]
        let surroundings = bbox[2] * bbox[3] < Tuning.sceneMaxArea
        let place = context.placeID
        let placeConcepts = snapshot.placeConcepts(place)
        let sameView = calibration.sameView
        var hypotheses: [Hypothesis] = []
        for c in candidates {
            guard let mask = bank.members[c], !mask.isEmpty else { continue }
            var i1 = mask[0]
            for i in mask where sims[i] > sims[i1] { i1 = i }
            let s1 = sims[i1]
            let nearest = bank.rows[i1]
            let members = Set(mask.map { bank.rows[$0].instance }).count
            // The nearest view of another individual of the category: whether the category agrees.
            var s2: Double?
            for i in mask where bank.rows[i].instance != nearest.instance && sims[i] > (s2 ?? -.infinity) { s2 = sims[i] }
            let kind = snapshot.calibration(region.encoder, for: c) ?? calibration
            let appearance = appearanceLogLR(s1, kind, n: members, second: s2)
            let floor = calibration.category.mean + 0.5 * calibration.category.sd
            let individuals = Set(mask.filter { sims[$0] >= floor }.map { bank.rows[$0].instance }).count
            let share = individualShare(s1, calibration, n: members)
            var matches: [String] = []
            if share >= 0.5 {
                let plausible = [i1] + mask.filter { sims[$0] >= sameView }.sorted()
                for index in plausible {
                    let instance = bank.rows[index].instance
                    if matches.contains(instance) { continue }
                    if let rejected = snapshot.identityCounters[region.encoder + "\u{1}" + instance],
                        rejected.dimension == f.count, rejected.X.contains(where: { Vector.dot($0, f) >= sameView })
                    {
                        continue
                    }
                    matches.append(instance)
                }
            }
            var identityState = "unknown"
            if share >= 0.5 {
                identityState = !matches.contains(nearest.instance) ? "rejected" : (matches.count > 1 ? "ambiguous" : "candidate")
            }
            var counter: CounterEvidence?
            if let counters, let counterSims, let against = counters.members[c], !against.isEmpty {
                var j = against[0]
                for i in against where counterSims[i] > counterSims[j] { j = i }
                let sn = counterSims[j]
                let elsewhere = Set(counters.rows[j].taughtAs).intersection(candidates)
                let informative = sn >= sameView || elsewhere.isEmpty
                let penalty = informative ? -min(5.0, logAddExp(0, (sn - s1) / Tuning.counterTemperature)) : 0
                counter = CounterEvidence(similarity: sn, logLR: penalty,
                                          taughtAs: counters.rows[j].taughtAs.map(snapshot.label),
                                          sightingID: counters.rows[j].id, asset: counters.rows[j].asset)
            }
            var whereTerms: [Cue] = []
            if let place {
                whereTerms.append(snapshot.cue(c, kind: "place", value: place))
                whereTerms += placeConcepts.sorted().map { snapshot.cue(c, kind: "kind", value: $0) }
            }
            if surroundings, let scene = context.scene, !snapshot.scenes.isEmpty,
                let term = snapshot.sceneCue(c, scene: scene, encoder: context.sceneEncoder)
            {
                whereTerms.append(term)
            }
            let firstHere = place != nil && (snapshot.conceptCounts[c] ?? 0) > 0
                && !whereTerms.contains { ["place", "kind"].contains($0.kind) && $0.seen > 0 }
            let ownName = place.map { Naming.concept(snapshot.label($0)).id }
            let here = whereTerms.first(where: { $0.kind == "kind" && $0.value != ownName })?.phrase
                ?? place.map(snapshot.label)
            var strongest: Int?
            for (i, t) in whereTerms.enumerated() where strongest == nil || abs(t.logLR) > abs(whereTerms[strongest!].logLR) {
                strongest = i
            }
            for i in whereTerms.indices { whereTerms[i].used = i == strongest }
            let strongestLR = strongest.map { whereTerms[$0].logLR } ?? 0
            let contextLR = clip(strongestLR, -Tuning.contextLimit, Tuning.contextLimit)
            hypotheses.append(Hypothesis(
                conceptID: c, label: snapshot.label(c), phrase: snapshot.phrase(c),
                kinds: Naming.kinds(snapshot.label(c), said: snapshot.memory.concepts[c]?.phrase),
                instanceID: nearest.instance, instanceLabel: snapshot.memory.individuals[nearest.instance]?.label,
                sameIndividual: share, identityState: identityState, matchingInstances: matches,
                appearance: Appearance(similarity: s1, compared: members, logLR: appearance,
                                       words: resemblance(s1, calibration), individuals: individuals,
                                       examples: mask.count, nearestExample: nearest.id, nearestAsset: nearest.asset,
                                       nearestPlace: nearest.placeID.map(snapshot.label)),
                counter: counter, context: whereTerms.filter { abs($0.logLR) > 1e-6 },
                deciding: strongest.flatMap { abs(whereTerms[$0].logLR) > 1e-6 ? whereTerms[$0].kind : nil },
                contextLogLR: contextLR, firstHere: firstHere, firstHereLabel: firstHere ? here : nil,
                distinctFrom: (snapshot.distinct[c] ?? []).map(snapshot.label).sorted()))
        }
        if hypotheses.isEmpty {
            result.explanation = explain(result, snapshot, rival: nil)
            return result
        }
        let individuals = Set(bank.rows.map(\.instance)).count
        let pNew = max(Tuning.minNew, Tuning.newConcentration / (Double(individuals) + Tuning.newConcentration))
        let prior = log((1 - pNew) / Double(hypotheses.count))
        for i in hypotheses.indices {
            let counter = hypotheses[i].counter?.logLR ?? 0
            hypotheses[i].score = prior + hypotheses[i].appearance.logLR + counter + hypotheses[i].contextLogLR
            hypotheses[i].appearanceScore = prior + hypotheses[i].appearance.logLR + counter
        }
        let posterior = softmax(hypotheses.map(\.score) + [log(pNew)])
        let byAppearance = softmax(hypotheses.map(\.appearanceScore) + [log(pNew)])
        for i in hypotheses.indices {
            hypotheses[i].probability = posterior[i]
            hypotheses[i].byAppearance = byAppearance[i]
        }
        // Stable sort, like Python's.
        hypotheses = hypotheses.enumerated().sorted {
            $0.element.probability != $1.element.probability ? $0.element.probability > $1.element.probability : $0.offset < $1.offset
        }.map(\.element)
        let novel = posterior.last!
        let top = hypotheses[0]
        let second = hypotheses.count > 1 ? hypotheses[1] : nil
        let p2 = second?.probability ?? 0
        var appearanceTop = 0
        for (i, h) in hypotheses.enumerated() where h.byAppearance > hypotheses[appearanceTop].byAppearance { appearanceTop = i }
        var decision: Decision
        if second != nil, min(top.probability, p2) >= policy.ambiguous, novel < 0.6, top.probability - p2 < policy.ambiguousGap {
            decision = .ambiguous
        } else if novel >= top.probability {
            decision = top.probability >= policy.similar ? .similar : .novel
        } else if policy.confident(top.probability, rival: p2, similarity: top.appearance.similarity, calibration: calibration) {
            decision = .known
        } else if second != nil, p2 >= policy.ambiguous, top.probability - p2 < policy.ambiguousGap {
            decision = .ambiguous
        } else {
            decision = .tentative
        }
        let conflict = appearanceTop != 0
            && min(hypotheses[appearanceTop].probability, top.probability) >= policy.similar && decision != .known
        if conflict { decision = .ambiguous }
        let contrary = (top.contextLogLR <= Tuning.contrary || top.firstHere) && top.appearance.similarity < sameView
        if decision == .known && contrary { decision = .tentative }
        result.decision = decision
        result.conflict = conflict
        result.contraryContext = contrary
        result.novel = novel
        result.conceptID = decision == .known ? top.conceptID : nil
        result.hypotheses = Array(hypotheses.prefix(4))
        result.calibration = calibration
        result.examples = bank.rows.count
        result.placeID = place
        result.explanation = explain(result, snapshot, rival: conflict ? hypotheses[appearanceTop] : nil)
        return result
    }

    static func whereWords(_ term: Cue) -> String { term.kind == "scene" ? "surroundings like these" : term.phrase }

    /// Plain words for the computed evidence. Each sentence names a term that was actually used.
    static func explain(_ result: Recognition, _ snapshot: Snapshot, rival: Hypothesis?) -> String {
        guard let top = result.hypotheses.first else {
            return "I haven't been taught anything that looks like this yet."
        }
        let a = top.appearance
        let many = top.kinds
        if result.decision == .novel {
            return "It doesn't look like anything you've shown me. The closest is \(top.phrase), which it only "
                + a.words.replacingOccurrences(of: "looks just like", with: "resembles") + "."
        }
        var sentences: [String] = []
        if a.individuals >= 2 {
            sentences.append("It \(a.words) \(a.individuals) of the \(many) you've shown me.")
        } else if let place = a.nearestPlace {
            sentences.append("It \(a.words) the \(top.label) you showed me in \(place).")
        } else {
            sentences.append("It \(a.words) the \(top.label) you showed me.")
        }
        for term in top.context.filter(\.used).sorted(by: { abs($0.logLR) > abs($1.logLR) }) {
            switch term.kind {
            case "scene" where term.logLR > 0: sentences.append("These surroundings look like where I've seen \(many) before.")
            case "scene": sentences.append("These surroundings don't look like where I've seen \(many).")
            case "place", "kind":
                if term.logLR > 0 {
                    sentences.append("I've seen \(many) in \(whereWords(term)) before.")
                } else if term.seen == 0 && term.of > 0 {
                    sentences.append("I've never seen \(many) in \(whereWords(term)), where I have seen other things.")
                }
            default: break
            }
        }
        sentences = Array(sentences.prefix(3))
        if result.contraryContext, top.firstHere, let here = top.firstHereLabel {
            sentences.append("I haven't seen \(many) in \(here) before, so I'm checking.")
        }
        if let counter = top.counter, counter.logLR < -0.5 {
            let taughtAs = counter.taughtAs.isEmpty ? "something else" : counter.taughtAs.joined(separator: " or ")
            sentences.append("But something very like it was \(taughtAs), not \(top.phrase), when you corrected me.")
        }
        let hs = result.hypotheses
        if let rival {
            sentences.append("Its appearance is closer to \(rival.phrase), but where it is suggests \(top.phrase).")
        } else if result.decision == .ambiguous && hs.count > 1 {
            sentences.append("It could also be \(hs[1].phrase).")
        } else if result.decision == .similar {
            sentences.append("It also looks different enough that it might be something else.")
        }
        let lead: String
        switch result.decision {
        case .known: lead = "This is \(top.phrase)."
        case .tentative: lead = "I think this may be \(top.phrase)."
        case .ambiguous:
            lead = hs.count > 1 ? "I'm not sure whether this is \(top.phrase) or \(hs[1].phrase)." : "I'm not sure this is \(top.phrase)."
        case .similar: lead = "This might be the same kind of thing as \(top.phrase)."
        case .novel: lead = ""
        }
        return ([lead] + sentences).joined(separator: " ")
    }
}
