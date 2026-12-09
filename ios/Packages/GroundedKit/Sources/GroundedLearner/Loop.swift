import Foundation

/// How one assessed view turned out, judged against what the teacher then said it was.
public enum Outcome: String, Codable, Hashable, Sendable, CaseIterable {
    /// Named without asking, and right.
    case namedCorrectly
    /// Named without asking, and wrong: the error that matters most.
    case confidentError
    /// Asked, offering the right kind first.
    case askedRightFirst
    /// Asked, offering the right kind second.
    case askedRightSecond
    /// Asked, without the right kind among its first two guesses.
    case askedWithoutIt
    /// Something never taught before, and the learner asked rather than assuming.
    case newAndAsked

    public var title: String {
        switch self {
        case .namedCorrectly: "Named correctly without asking"
        case .confidentError: "Named wrongly without asking"
        case .askedRightFirst: "Asked, right kind first"
        case .askedRightSecond: "Asked, right kind second"
        case .askedWithoutIt: "Asked, right kind not offered"
        case .newAndAsked: "Something new, asked about it"
        }
    }

    public static func judge(decision: Decision, top: String?, second: String?, truth: String, truthWasKnown: Bool) -> Outcome {
        if !truthWasKnown { return decision == .known ? .confidentError : .newAndAsked }
        if decision == .known { return top == truth ? .namedCorrectly : .confidentError }
        if top == truth { return .askedRightFirst }
        if second == truth { return .askedRightSecond }
        return .askedWithoutIt
    }
}

public struct Tally: Codable, Hashable, Sendable {
    public var counts: [Outcome: Int] = [:]
    public var total: Int { counts.values.reduce(0, +) }
    public init() {}

    public mutating func add(_ o: Outcome) { counts[o, default: 0] += 1 }
    public subscript(_ o: Outcome) -> Int { counts[o] ?? 0 }

    /// Views of already-taught kinds.
    public var familiar: Int { total - self[.newAndAsked] - novelErrors }
    public var novelErrors = 0

    /// Share of familiar views named correctly without a question.
    public var coverage: Double { familiar == 0 ? 0 : Double(self[.namedCorrectly]) / Double(familiar) }
    /// Share of familiar views whose first guess (asked or not) was right.
    public var firstGuess: Double {
        familiar == 0 ? 0 : Double(self[.namedCorrectly] + self[.askedRightFirst]) / Double(familiar)
    }
    /// Confident errors per assessed view.
    public var errorRate: Double { total == 0 ? 0 : Double(self[.confidentError]) / Double(total) }
    /// Questions per assessed view.
    public var questionRate: Double {
        total == 0 ? 0 : Double(total - self[.namedCorrectly] - self[.confidentError]) / Double(total)
    }

    enum CodingKeys: String, CodingKey { case counts, novelErrors }
}

/// One teaching, seen as a test: what the learner thought before the teacher answered.
public struct Trial: Hashable, Sendable, Identifiable {
    public var id: String
    public var time: Date
    public var truth: String
    public var decision: Decision
    public var guess: String?
    public var outcome: Outcome
    /// Whether its kind had been taught before this view.
    public var familiar: Bool
}

/// A held-out validation of the learner's memory, and the policy decision made from it.
public struct ValidationRun: Codable, Hashable, Sendable, Identifiable {
    public var id: String
    public var time: Date
    /// Views held out (each assessed by a learner that never saw its individual).
    public var views: Int
    public var individuals: Int
    public var categories: Int
    public var folds: Int
    public var results: [String: Tally]
    public var deployed: String
    public var chosen: String
    public var reason: String
}

/// The loop: every teaching is first a test (prequential), memory is periodically validated on
/// held-out individuals, and a different decision policy is deployed only when validation shows it
/// names more without adding confident errors.
public enum Loop {
    /// Candidate decision policies. The reference is the Mac learner's.
    public static let candidates: [Policy] = [
        .reference,
        Policy(name: "cautious", known: 0.95, knownMargin: 0.6),
        Policy(name: "eager", known: 0.8, knownMargin: 0.4),
    ]

    public static let minimumViews = 12
    public static let minimumCategories = 2

    /// The test half of every teaching, in order: assessed before the reply changed memory.
    public static func trials(_ memory: Memory) -> [Trial] {
        var taughtSoFar: Set<String> = []
        var result: [Trial] = []
        for s in memory.sightings where s.basis == "taught" || s.basis == Sighting.confirmed {
            guard let before = s.before, let truth = s.concepts.first else { continue }
            let known = taughtSoFar.contains(truth)
            if !s.withdrawn {
                let outcome = Outcome.judge(decision: before.decision, top: before.top, second: before.second, truth: truth,
                                            truthWasKnown: known)
                result.append(Trial(id: s.id, time: s.time ?? .distantPast, truth: truth, decision: before.decision,
                                    guess: before.top, outcome: outcome, familiar: known))
            }
            taughtSoFar.insert(truth)
        }
        return result
    }

    public static func tally(_ trials: some Sequence<Trial>) -> Tally {
        var t = Tally()
        for trial in trials {
            t.add(trial.outcome)
            if trial.outcome == .confidentError && !trial.familiar { t.novelErrors += 1 }
        }
        return t
    }

    /// Leave-individuals-out validation: individuals are split into folds; each fold's views are
    /// recognized by a learner rebuilt without that fold's individuals (their examples, sightings and
    /// counter-sightings). A held-out individual whose kind has no other individual tests whether the
    /// learner asks about something it has not been taught.
    public static func validate(_ memory: Memory, deployed: Policy, folds k: Int = 5, now: Date = Date()) -> ValidationRun? {
        let taught = memory.sightings.filter { !$0.withdrawn && $0.basis == "taught" && $0.features != nil && $0.entityID != nil }
        let individuals = Array(Set(taught.compactMap(\.entityID))).sorted()
        let categories = Set(taught.flatMap(\.concepts))
        guard taught.count >= minimumViews, categories.count >= minimumCategories, individuals.count >= 3 else { return nil }
        let folds = min(k, individuals.count)
        var fold: [String: Int] = [:]
        for (i, id) in individuals.enumerated() { fold[id] = i % folds }
        var results = Dictionary(uniqueKeysWithValues: candidates.map { ($0.name, Tally()) })
        for f in 0..<folds {
            let out = Set(individuals.filter { fold[$0] == f })
            let heldViews = Set(taught.filter { out.contains($0.entityID!) }.map(\.observationID))
            var train = memory
            train.examples = memory.examples.filter { !out.contains($0.instance) && !$0.excluded }
            train.sightings = memory.sightings.filter { !heldViews.contains($0.observationID) }
            train.individuals = memory.individuals.filter { !out.contains($0.key) }
            let trainedKinds = Set(train.individuals.values.flatMap(\.concepts))
            let snapshot = Snapshot(train)
            for s in taught where out.contains(s.entityID!) {
                guard let truth = s.concepts.first, let features = s.features, let encoder = s.encoder else { continue }
                let region = Region(features: features, encoder: encoder, bbox: s.bbox ?? [0, 0, 1, 1])
                let context = ViewContext(placeID: s.placeID, scene: s.scene, sceneEncoder: s.sceneEncoder)
                for policy in candidates {
                    let r = Recognizer.recognize(snapshot, region, context, policy: policy)
                    let outcome = Outcome.judge(decision: r.decision, top: r.hypotheses.first?.conceptID,
                                                second: r.hypotheses.dropFirst().first?.conceptID, truth: truth,
                                                truthWasKnown: trainedKinds.contains(truth))
                    results[policy.name]!.add(outcome)
                    if outcome == .confidentError && !trainedKinds.contains(truth) { results[policy.name]!.novelErrors += 1 }
                }
            }
        }
        let (chosen, reason) = choose(results, deployed: deployed)
        return ValidationRun(id: UUID().uuidString, time: now, views: taught.count, individuals: individuals.count,
                             categories: categories.count, folds: folds, results: results, deployed: deployed.name,
                             chosen: chosen, reason: reason)
    }

    /// The regression gate. A candidate replaces the current choice when it makes fewer confident
    /// errors at a cost of at most two correct namings, or names at least two more held-out views
    /// with no more confident errors.
    static func choose(_ results: [String: Tally], deployed: Policy) -> (String, String) {
        guard results[deployed.name] != nil else { return (Policy.reference.name, "The deployed policy was unknown; using the reference.") }
        var best = deployed.name
        var reason = "Kept \(deployed.name): no candidate named more held-out views without adding confident errors."
        for p in candidates where p.name != best {
            guard let t = results[p.name], let b = results[best] else { continue }
            let fewerErrors = t[.confidentError] < b[.confidentError] && t[.namedCorrectly] + 2 >= b[.namedCorrectly]
            let moreNamed = t[.confidentError] <= b[.confidentError] && t[.namedCorrectly] >= b[.namedCorrectly] + 2
            if fewerErrors || moreNamed {
                reason = fewerErrors
                    ? "\(p.name) made \(t[.confidentError]) confident errors on held-out individuals versus \(b[.confidentError]) for \(best)."
                    : "\(p.name) named \(t[.namedCorrectly]) held-out views correctly versus \(b[.namedCorrectly]) for \(best), with no more confident errors."
                best = p.name
            }
        }
        return (best, reason)
    }
}
