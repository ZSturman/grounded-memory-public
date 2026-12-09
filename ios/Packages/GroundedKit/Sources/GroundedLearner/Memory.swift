import Foundation

/// A teacher-named kind of thing or place. Identified by the teacher's normalized words.
public struct Concept: Codable, Hashable, Sendable {
    public var id: String
    public var label: String
    /// How the teacher first referred to it, article included ("an analog clock").
    public var phrase: String?
    /// What it was used for: "object" and/or "place". A place kind is not offered as a thing.
    public var domains: [String]

    public init(id: String, label: String, phrase: String? = nil, domains: [String]) {
        self.id = id
        self.label = label
        self.phrase = phrase
        self.domains = domains
    }
}

/// One thing in the world. Two things that look alike are two individuals until the teacher says
/// they are the same one.
public struct Individual: Codable, Hashable, Sendable {
    public var id: String
    public var label: String
    /// Current, uncontested memberships.
    public var concepts: [String]

    public init(id: String, label: String, concepts: [String]) {
        self.id = id
        self.label = label
        self.concepts = concepts
    }
}

/// A place, and the kinds of place it belongs to ("Grandma's kitchen, a kitchen").
public struct Place: Codable, Hashable, Sendable {
    public var id: String
    public var label: String
    public var kinds: [String]

    public init(id: String, label: String, kinds: [String]) {
        self.id = id
        self.label = label
        self.kinds = kinds
    }
}

/// One taught view of an individual: the evidence recognition compares new views against.
public struct Example: Codable, Hashable, Sendable {
    public var id: String
    public var instance: String
    public var features: [Double]
    public var encoder: String
    public var placeID: String?
    public var observationID: String?
    public var asset: String?
    public var excluded: Bool

    public init(id: String, instance: String, features: [Double], encoder: String, placeID: String? = nil,
                observationID: String? = nil, asset: String? = nil, excluded: Bool = false) {
        self.id = id
        self.instance = instance
        self.features = features
        self.encoder = encoder
        self.placeID = placeID
        self.observationID = observationID
        self.asset = asset
        self.excluded = excluded
    }

    enum CodingKeys: String, CodingKey {
        case id, instance, features, encoder, asset, excluded
        case placeID = "place_id", observationID = "observation_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        instance = try c.decode(String.self, forKey: .instance)
        features = try c.decode([Double].self, forKey: .features)
        encoder = try c.decode(String.self, forKey: .encoder)
        placeID = try c.decodeIfPresent(String.self, forKey: .placeID)
        observationID = try c.decodeIfPresent(String.self, forKey: .observationID)
        asset = try c.decodeIfPresent(String.self, forKey: .asset)
        excluded = try c.decodeIfPresent(Bool.self, forKey: .excluded) ?? false
    }
}

/// What the learner thought of a view before the teacher's reply. Kept with the sighting: it is the
/// test half of test-then-teach, so every teaching is also a measurement of the learner.
public struct Assessment: Codable, Hashable, Sendable {
    public var decision: Decision
    public var novel: Double
    public var top: String?
    public var topProbability: Double
    public var second: String?
    public var similarity: Double?
    public var explanation: String

    public init(_ recognition: Recognition) {
        decision = recognition.decision
        novel = recognition.novel
        top = recognition.hypotheses.first?.conceptID
        topProbability = recognition.hypotheses.first?.probability ?? 0
        second = recognition.hypotheses.dropFirst().first?.conceptID
        similarity = recognition.hypotheses.first?.appearance.similarity
        explanation = recognition.explanation
    }
}

/// Immutable evidence: one teacher-confirmed observation of a category (or, as a counter-sighting,
/// of what a view was not), with where it was and what the learner had thought before.
public struct Sighting: Codable, Hashable, Sendable {
    public var id: String
    public var observationID: String
    public var concepts: [String]
    public var negativeFor: [String]
    public var rejectedInstanceID: String?
    public var placeID: String?
    /// Normalized x, y, width, height of the region in its view.
    public var bbox: [Double]?
    public var withdrawn: Bool
    public var features: [Double]?
    public var encoder: String?
    public var scene: [Double]?
    public var sceneEncoder: String?
    public var basis: String
    public var entityID: String?
    public var asset: String?
    public var session: String?
    public var time: Date?
    public var before: Assessment?
    public var exception: Bool

    /// Basis of a confirmation that repeated what memory already held: a passed test of the learner
    /// that changes neither its examples nor its context counts.
    public static let confirmed = "confirmed"

    public init(id: String, observationID: String, concepts: [String], negativeFor: [String] = [],
                rejectedInstanceID: String? = nil, placeID: String? = nil, bbox: [Double]? = nil,
                withdrawn: Bool = false, features: [Double]? = nil, encoder: String? = nil,
                scene: [Double]? = nil, sceneEncoder: String? = nil, basis: String = "taught",
                entityID: String? = nil, asset: String? = nil, session: String? = nil, time: Date? = nil,
                before: Assessment? = nil, exception: Bool = false) {
        self.id = id
        self.observationID = observationID
        self.concepts = concepts
        self.negativeFor = negativeFor
        self.rejectedInstanceID = rejectedInstanceID
        self.placeID = placeID
        self.bbox = bbox
        self.withdrawn = withdrawn
        self.features = features
        self.encoder = encoder
        self.scene = scene
        self.sceneEncoder = sceneEncoder
        self.basis = basis
        self.entityID = entityID
        self.asset = asset
        self.session = session
        self.time = time
        self.before = before
        self.exception = exception
    }

    enum CodingKeys: String, CodingKey {
        case id, concepts, bbox, withdrawn, features, encoder, scene, basis, asset, session, time, before, exception
        case observationID = "observation_id", negativeFor = "negative_for"
        case rejectedInstanceID = "rejected_instance_id", placeID = "place_id"
        case sceneEncoder = "scene_encoder", entityID = "entity_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(String.self, forKey: .id)
        observationID = try c.decode(String.self, forKey: .observationID)
        concepts = try c.decodeIfPresent([String].self, forKey: .concepts) ?? []
        negativeFor = try c.decodeIfPresent([String].self, forKey: .negativeFor) ?? []
        rejectedInstanceID = try c.decodeIfPresent(String.self, forKey: .rejectedInstanceID)
        placeID = try c.decodeIfPresent(String.self, forKey: .placeID)
        bbox = try c.decodeIfPresent([Double].self, forKey: .bbox)
        withdrawn = try c.decodeIfPresent(Bool.self, forKey: .withdrawn) ?? false
        features = try c.decodeIfPresent([Double].self, forKey: .features)
        encoder = try c.decodeIfPresent(String.self, forKey: .encoder)
        scene = try c.decodeIfPresent([Double].self, forKey: .scene)
        sceneEncoder = try c.decodeIfPresent(String.self, forKey: .sceneEncoder)
        basis = try c.decodeIfPresent(String.self, forKey: .basis) ?? "taught"
        entityID = try c.decodeIfPresent(String.self, forKey: .entityID)
        asset = try c.decodeIfPresent(String.self, forKey: .asset)
        session = try c.decodeIfPresent(String.self, forKey: .session)
        time = try c.decodeIfPresent(Date.self, forKey: .time)
        before = try c.decodeIfPresent(Assessment.self, forKey: .before)
        exception = try c.decodeIfPresent(Bool.self, forKey: .exception) ?? false
    }
}

/// Everything recognition reads. Built by replaying the append-only teaching log; never edited in
/// place by a correction (a correction appends a sighting and moves memberships).
public struct Memory: Codable, Sendable {
    public var concepts: [String: Concept] = [:]
    public var individuals: [String: Individual] = [:]
    public var places: [String: Place] = [:]
    public var examples: [Example] = []
    public var sightings: [Sighting] = []

    public init() {}

    public func label(_ id: String) -> String {
        concepts[id]?.label ?? places[id]?.label ?? individuals[id]?.label ?? id
    }
}
