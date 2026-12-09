import Foundation

/// One observed view of a thing, frozen when it was seen: what recognition and teaching refer to.
public struct Sight: Codable, Hashable, Sendable {
    public var id: String
    public var session: String
    public var time: Date
    public var features: [Double]
    public var encoder: String
    public var bbox: [Double]
    public var scene: [Double]?
    public var sceneEncoder: String?
    public var placeID: String?
    public var asset: String?

    public init(id: String = UUID().uuidString, session: String, time: Date = Date(), features: [Double],
                encoder: String, bbox: [Double] = [0, 0, 1, 1], scene: [Double]? = nil, sceneEncoder: String? = nil,
                placeID: String? = nil, asset: String? = nil) {
        self.id = id
        self.session = session
        self.time = time
        self.features = features
        self.encoder = encoder
        self.bbox = bbox
        self.scene = scene
        self.sceneEncoder = sceneEncoder
        self.placeID = placeID
        self.asset = asset
    }

    public var region: Region { Region(features: features, encoder: encoder, bbox: bbox) }
    public var context: ViewContext { ViewContext(placeID: placeID, scene: scene, sceneEncoder: sceneEncoder) }
}

/// The question a recognition turns into, if any. Recognized things are not asked about.
public struct Question: Hashable, Sendable {
    public enum Mode: String, Codable, Sendable { case name, confirm, identity, choose, sameKind }
    public var mode: Mode
    public var text: String
    public var proposed: [String]
    public var identity: String?
}

/// A teacher's reply to a question about a view.
public enum Reply: Hashable, Sendable {
    /// A name, from "What is this?" or as a correction ("No, it's a mug").
    case name(String, sameAs: String? = nil)
    /// Yes to what was proposed (the first proposal, or `sameAs` for "the very same one").
    case yes(sameAs: String? = nil)
    /// No, without saying what it is.
    case no
    /// No, and this is what it is.
    case correct(String)
    /// One of the offered categories.
    case choose(String)
    /// Not sure, ask me later, not important: teaches nothing.
    case skip
}

/// Everything that ever changed memory. Replayed in order to rebuild memory; never edited.
public enum Event: Codable, Hashable, Sendable {
    case place(Place, concepts: [Concept], time: Date)
    case taught(Teaching)
    case withdrawn(sighting: String, time: Date)
    case deployed(Policy, run: String?, reason: String, time: Date)
    case validated(ValidationRun)
}

/// What one reply taught: an example of an individual and a sighting, plus the categories it named.
public struct Teaching: Codable, Hashable, Sendable {
    public var individual: Individual?
    public var concepts: [Concept]
    public var example: Example?
    public var sighting: Sighting
    public var question: Question.Mode?
    public var skipped: Bool = false

    public init(individual: Individual?, concepts: [Concept], example: Example?, sighting: Sighting,
                question: Question.Mode? = nil, skipped: Bool = false) {
        self.individual = individual
        self.concepts = concepts
        self.example = example
        self.sighting = sighting
        self.question = question
        self.skipped = skipped
    }

    /// A confirmation that added nothing new to memory (see `Sighting.confirmed`).
    public var reinforced: Bool { sighting.basis == Sighting.confirmed }
}

/// The learner: memory, rebuilt from the append-only log, plus the deployed decision policy.
public final class Learner {
    public private(set) var events: [Event] = []
    public private(set) var memory = Memory()
    public private(set) var policy = Policy.reference
    public private(set) var runs: [ValidationRun] = []
    private var cached: Snapshot?
    public var onAppend: ((Event) -> Void)?

    public init(events: [Event] = []) {
        for event in events { apply(event) }
        self.events = events
    }

    public var snapshot: Snapshot {
        if let cached { return cached }
        let s = Snapshot(memory)
        cached = s
        return s
    }

    public func recognize(_ view: Sight) -> Recognition {
        Recognizer.recognize(snapshot, view.region, view.context, policy: policy)
    }

    // MARK: places

    /// "Grandma's kitchen, a kitchen": a place of its own name and, optionally, a kind of place.
    @discardableResult
    public func place(named label: String, kind: String? = nil) -> Place {
        let name = label.trimmingCharacters(in: .whitespacesAndNewlines)
        if let existing = memory.places.values.first(where: { $0.label.caseInsensitiveCompare(name) == .orderedSame }) {
            return existing
        }
        let own = Naming.concept(name)
        var concepts = [concept(own.id, own.name, domain: "place", said: nil)]
        if let kind, !kind.trimmingCharacters(in: .whitespaces).isEmpty {
            let k = Naming.concept(kind)
            concepts.append(concept(k.id, k.name, domain: "place", said: Naming.spoken(kind, label: k.name)))
        }
        let place = Place(id: UUID().uuidString, label: name, kinds: concepts.map(\.id))
        append(.place(place, concepts: concepts, time: Date()))
        return place
    }

    public var places: [Place] { memory.places.values.sorted { $0.label < $1.label } }

    // MARK: questions

    /// At most one question about a view; none for a recognized thing.
    public func question(for recognition: Recognition) -> Question? {
        let hs = recognition.hypotheses
        switch recognition.decision {
        case .known: return nil
        case .novel: return Question(mode: .name, text: "What is this?", proposed: [])
        case .similar:
            return Question(mode: .sameKind, text: "Is this the same kind of thing as \(hs[0].phrase)?", proposed: [hs[0].conceptID])
        case .ambiguous where hs.count > 1:
            return Question(mode: .choose, text: "Is this \(hs[0].phrase) or \(hs[1].phrase)?",
                            proposed: [hs[0].conceptID, hs[1].conceptID])
        case .tentative, .ambiguous:
            let top = hs[0]
            if top.identityState == "candidate", top.sameIndividual >= 0.5, let label = top.instanceLabel {
                return Question(mode: .identity, text: "Is this the \(label) I've seen before?", proposed: [top.conceptID],
                                identity: top.instanceID)
            }
            return Question(mode: .confirm, text: "Is this \(top.phrase)?", proposed: [top.conceptID])
        }
    }

    // MARK: teaching

    /// Apply a reply about a view. `recognition` is what the learner thought before (computed with
    /// the memory before this reply), so every teaching also records a test of the learner.
    @discardableResult
    public func teach(_ view: Sight, reply: Reply, recognition: Recognition? = nil, question: Question? = nil) -> Teaching? {
        // A failed encoder must never become evidence.
        guard view.features.contains(where: { $0 != 0 && $0.isFinite }) else { return nil }
        let before = recognition ?? recognize(view)
        let asked = question ?? self.question(for: before)
        let offered = asked?.proposed ?? before.hypotheses.prefix(1).map(\.conceptID)
        var label: String?
        var negatives: [String] = []
        var sameAs: String?
        var rejectedInstance: String?
        switch reply {
        case .skip:
            let sighting = Sighting(id: UUID().uuidString, observationID: view.id, concepts: [], placeID: view.placeID,
                                    bbox: view.bbox, basis: "skipped", asset: view.asset, session: view.session,
                                    time: view.time, before: Assessment(before))
            let t = Teaching(individual: nil, concepts: [], example: nil, sighting: sighting, question: asked?.mode, skipped: true)
            append(.taught(t))
            return t
        case .name(let text, let same):
            label = Naming.name(from: text)
            sameAs = same
        case .yes(let same):
            label = memory.concepts[offered.first ?? ""]?.label
            sameAs = same ?? (asked?.mode == .identity ? asked?.identity : nil)
        case .choose(let conceptID):
            label = memory.concepts[conceptID]?.label
            negatives = offered.filter { $0 != conceptID }
        case .correct(let text):
            label = Naming.name(from: text)
            if asked?.mode == .identity { rejectedInstance = asked?.identity }
            let chosen = Naming.concept(label ?? "").id
            negatives = offered.filter { $0 != chosen }
        case .no:
            if asked?.mode == .identity { rejectedInstance = asked?.identity }
            let sighting = Sighting(
                id: UUID().uuidString, observationID: view.id, concepts: [],
                negativeFor: rejectedInstance == nil ? offered : [], rejectedInstanceID: rejectedInstance,
                placeID: view.placeID, bbox: view.bbox, features: view.features, encoder: view.encoder,
                scene: view.scene, sceneEncoder: view.sceneEncoder, basis: "rejected", asset: view.asset,
                session: view.session, time: view.time, before: Assessment(before))
            let t = Teaching(individual: nil, concepts: [], example: nil, sighting: sighting, question: asked?.mode)
            append(.taught(t))
            return t
        }
        guard let label, !label.isEmpty, label.count <= 200 else { return nil }
        let named = Naming.concept(label)
        let spokenText: String
        if case .name(let text, _) = reply { spokenText = text } else if case .correct(let text) = reply { spokenText = text } else { spokenText = "" }
        let category = concept(named.id, named.name, domain: "object", said: Naming.spoken(spokenText, label: named.name))
        let mine = before.hypotheses.first { $0.conceptID == named.id }
        // Reinforcement, not new information: "yes" to a view that looks just like one already taught
        // of this category (as similar as two views of one thing) adds no example and no individual.
        // It is kept as a passed test, so confirming the same thing many times cannot outweigh the
        // rest of memory. Saying it is another individual ("Another one") is new information.
        if case .yes = reply, sameAs == nil, asked?.mode != .identity, let mine,
            let calibration = before.calibration, mine.appearance.similarity >= calibration.sameView,
            memory.individuals[mine.instanceID]?.concepts.contains(named.id) == true
        {
            let sighting = Sighting(
                id: UUID().uuidString, observationID: view.id, concepts: [named.id], placeID: view.placeID, bbox: view.bbox,
                features: view.features, encoder: view.encoder, scene: view.scene, sceneEncoder: view.sceneEncoder,
                basis: Sighting.confirmed, entityID: mine.instanceID, asset: view.asset, session: view.session,
                time: view.time, before: Assessment(before))
            let t = Teaching(individual: nil, concepts: [], example: nil, sighting: sighting, question: asked?.mode)
            append(.taught(t))
            return t
        }
        var individual: Individual
        if let sameAs, var existing = memory.individuals[sameAs] {
            if !existing.concepts.contains(named.id) { existing.concepts.append(named.id) }
            individual = existing
        } else {
            individual = Individual(id: UUID().uuidString, label: named.name, concepts: [named.id])
        }
        let example = Example(id: UUID().uuidString, instance: individual.id, features: view.features, encoder: view.encoder,
                              placeID: view.placeID, observationID: view.id, asset: view.asset)
        // Seen where it was not expected: kept as an exception that widens the tendency.
        let deciding = mine?.context.first { $0.used }
        let sighting = Sighting(
            id: UUID().uuidString, observationID: view.id, concepts: [named.id], negativeFor: negatives,
            rejectedInstanceID: rejectedInstance, placeID: view.placeID, bbox: view.bbox, features: view.features,
            encoder: view.encoder, scene: view.scene, sceneEncoder: view.sceneEncoder, entityID: individual.id,
            asset: view.asset, session: view.session, time: view.time, before: Assessment(before),
            exception: (deciding?.logLR ?? 0) < -0.3)
        let t = Teaching(individual: individual, concepts: [category], example: example, sighting: sighting, question: asked?.mode)
        append(.taught(t))
        return t
    }

    /// Withdraw a teaching from recognition. It stays in the log; only its effect is removed.
    public func withdraw(sighting id: String) {
        append(.withdrawn(sighting: id, time: Date()))
    }

    public func deploy(_ policy: Policy, run: String?, reason: String) {
        append(.deployed(policy, run: run, reason: reason, time: Date()))
    }

    public func record(_ run: ValidationRun) {
        append(.validated(run))
    }

    // MARK: replay

    private func concept(_ id: String, _ label: String, domain: String, said: String?) -> Concept {
        var c = memory.concepts[id] ?? Concept(id: id, label: label, phrase: said, domains: [])
        if !c.domains.contains(domain) { c.domains.append(domain) }
        if c.phrase == nil { c.phrase = said }
        return c
    }

    private func append(_ event: Event) {
        apply(event)
        events.append(event)
        onAppend?(event)
    }

    private func apply(_ event: Event) {
        switch event {
        case .place(let place, let concepts, _):
            for c in concepts { memory.concepts[c.id] = c }
            memory.places[place.id] = place
            cached = nil
        case .taught(let t):
            for c in t.concepts { memory.concepts[c.id] = c }
            if let i = t.individual { memory.individuals[i.id] = i }
            if let x = t.example { memory.examples.append(x) }
            memory.sightings.append(t.sighting)
            if !t.skipped && !t.reinforced { cached = nil }
        case .withdrawn(let id, _):
            guard let index = memory.sightings.firstIndex(where: { $0.id == id }) else { return }
            memory.sightings[index].withdrawn = true
            let s = memory.sightings[index]
            for i in memory.examples.indices where memory.examples[i].observationID == s.observationID
                && memory.examples[i].instance == s.entityID
            {
                memory.examples[i].excluded = true
            }
            // A membership stands while any active sighting of the individual supports it.
            if let entity = s.entityID, var individual = memory.individuals[entity] {
                let supported = Set(memory.sightings.filter { !$0.withdrawn && $0.entityID == entity }.flatMap(\.concepts))
                individual.concepts = individual.concepts.filter(supported.contains)
                memory.individuals[entity] = individual
            }
            cached = nil
        case .deployed(let p, _, _, _):
            policy = p
        case .validated(let run):
            runs.append(run)
        }
    }

    // MARK: inspection

    /// Learned categories of things with their individuals and examples, most taught first.
    public var categories: [CategorySummary] {
        let active = memory.sightings.filter { !$0.withdrawn && !$0.concepts.isEmpty }
        return memory.concepts.values.filter { $0.domains.contains("object") }.compactMap { c in
            let individuals = memory.individuals.values.filter { $0.concepts.contains(c.id) }
            guard !individuals.isEmpty else { return nil }
            let ids = Set(individuals.map(\.id))
            let examples = memory.examples.filter { ids.contains($0.instance) && !$0.excluded }
            var placesSeen: [String: Int] = [:]
            let confirmations = active.filter { $0.basis == Sighting.confirmed && $0.concepts.contains(c.id) }.count
            for s in active where s.concepts.contains(c.id) {
                placesSeen[s.placeID.map(memory.label) ?? "Unknown place", default: 0] += 1
            }
            // Distinct-from is symmetric: "X, not Y" separates both.
            let corrections = (active.filter { $0.negativeFor.contains(c.id) }.flatMap(\.concepts)
                + active.filter { $0.concepts.contains(c.id) }.flatMap(\.negativeFor)).map(memory.label)
            return CategorySummary(id: c.id, label: c.label, phrase: Naming.phrase(c.label, spoken: c.phrase),
                                   individuals: individuals.count, examples: examples.count, confirmations: confirmations,
                                   assets: examples.compactMap(\.asset), places: placesSeen,
                                   notConfusedWith: Array(Set(corrections)).sorted())
        }.sorted { $0.examples != $1.examples ? $0.examples > $1.examples : $0.label < $1.label }
    }
}

public struct CategorySummary: Hashable, Sendable, Identifiable {
    public var id: String
    public var label: String
    public var phrase: String
    public var individuals: Int
    public var examples: Int
    /// Confirmations that looked just like an example already taught: passed tests, not examples.
    public var confirmations: Int
    public var assets: [String]
    public var places: [String: Int]
    /// Categories the teacher said this was confused with ("looks like, but is not").
    public var notConfusedWith: [String]
}
