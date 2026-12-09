"""Learned categories, their members and contexts: the part of memory that recognition draws on.

Representation, all inside the existing store:

- An individual thing or place is an entity (`object`, `place`). A learned category is a `concept`
  entity identified by the teacher's normalized words, so the same words name the same category and
  two things that share a name share a category, never an identity.
- Relations between them are beliefs with a source, support, conflict and history: `instance_of`
  (individual -> category), `kind_of` (category -> broader category), `same_as` (two names for one
  category), `distinct_from` (taught: not the same kind), `similar_to` (measured: they look alike),
  `differs_from` (the teacher's words), `has_feature`, `typically_in`, `part_of` and `related`.
- A sighting is immutable evidence: one teacher-confirmed observation of a category with the context
  it was seen in (place, surroundings, neighbours and their image-plane relations). A counter-sighting
  records what the teacher said a view was *not*. Context associations are counted from sightings,
  never from the learner's own recognitions, so a guess cannot reinforce itself.
"""

import hashlib
import json
import re
import time

from ..spatial import same_thing
from ..store import uid
from .repository import change_belief, get, meta, new_belief, put, rows, set_meta

# Predicates recognition reads. Everything else stays out of its snapshot.
STRUCTURE = (
    "instance_of",
    "kind_of",
    "same_as",
    "part_of",
    "typically_in",
    "distinct_from",
    "similar_to",
    "related",
)


def key(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def concept(label):
    """Stable identity and display name of a teacher-named kind ("an analog clock" -> analog clock).

    The same words name the same kind, with or without a plural "s" on the last word ("kitchens",
    "kitchen"). Conservative by construction: "glass" and "glasses" stay different, and a missed
    match only means the teacher is asked, never that two kinds are merged unasked.
    """
    name = re.sub(r"^(?:a|an|the|some)\s+", "", " ".join(label.split()), flags=re.I)
    words = name.casefold().split()
    if words and len(words[-1]) >= 4 and words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    return "concept:" + key(" ".join(words))[:24], name


def _plural_looking(name):
    return name.endswith("s") and not name.endswith("ss")


def phrase(label, spoken=None):
    """How to refer to a category in a question: as the teacher did ("an analog clock", "toilet
    paper"). Without that evidence the learner does not guess an article: a plural-looking name is
    used bare and anything else is quoted as the teacher's name for it ("Is this “hole punch”?")."""
    if spoken:
        return spoken
    name = label.strip()
    if re.match(r"(?:the|a|an|some)\s", name, flags=re.I) or _plural_looking(name):
        return name
    return f"“{name}”"


def kinds(label, said=None):
    """How to speak of a category in general: "claw hammers" when the teacher said "a claw hammer",
    "toilet paper" when they used it bare ("it's toilet paper"); otherwise the name as given, quoted
    unless it already looks plural."""
    if said and said.split()[0].lower() in ("a", "an"):
        return plural(label)
    if said or _plural_looking(label.strip()):
        return label
    return f"“{label.strip()}”"


def spoken(text, label):
    """How the teacher used a name in a sentence: with an article ("an analog clock"), or bare after
    "it's" or "that is" ("toilet paper"), or None when the reply was the name alone."""
    plain = (text or "").replace("\u2019", "'")
    match = re.search(r"\b(a|an|some)\s+" + re.escape(label) + r"\b", plain, flags=re.I)
    if match:
        return f"{match.group(1).lower()} {label}"
    bare = re.search(
        r"\b(?:it's|it is|that's|that is|this is|these are|those are|they're|they are)\s+"
        + re.escape(label)
        + r"\b",
        plain,
        flags=re.I,
    )
    return label if bare else None


def plural(word):
    if word.endswith("s"):
        return word
    return word + ("es" if word.endswith(("x", "ch", "sh")) else "s")


def bump(db):
    """Anything recognition depends on changed; cached snapshots are rebuilt."""
    set_meta(db, "knowledge_version", meta(db, "knowledge_version", 0) + 1)


def ensure_concept(db, label, domain=None, said=None):
    """The category named by these words, created on first use. `domain` records what it was used
    for (object, place, sound); a concept used for places is not offered as a thing and vice versa.
    `said` keeps how the teacher first referred to it, article included."""
    concept_id, name = concept(label)
    row = db.execute("SELECT payload FROM entities WHERE id=?", (concept_id,)).fetchone()
    payload = json.loads(row[0]) if row else dict(examples=[])
    domains = payload.setdefault("domains", [])
    changed = not row
    if domain and domain not in domains:
        domains.append(domain)
        changed = True
    if said and not payload.get("phrase"):
        payload["phrase"] = said
        changed = True
    if changed:
        db.execute(
            "INSERT INTO entities VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload",
            (concept_id, "concept", name, json.dumps(payload)),
        )
        bump(db)
    return concept_id


def link(db, subject, predicate, value, *, source, evidence, belief_id=None, reason=None, **details):
    """Add support to a relation, creating or restoring it. One belief per (subject, predicate, value)."""
    belief_id = belief_id or f"{predicate}:" + key(subject, value)
    belief = get(db, "beliefs", belief_id)
    if not belief:
        belief = new_belief(
            db,
            subject=subject,
            predicate=predicate,
            value=value,
            source=source,
            evidence=evidence,
            belief_id=belief_id,
            **details,
        )
    else:
        if belief["status"] == "retracted" and source.get("kind") == "human":
            change_belief(
                db,
                belief,
                operation="restore",
                reason=reason or "The teacher stated it again",
                evidence=list(evidence),
                source=source,
            )
        belief["supporting"] = list(dict.fromkeys(belief["supporting"] + list(evidence)))
        belief.update(details)
    if source.get("kind") == "human":
        belief["certainty"] = "taught"
    put(db, "beliefs", belief)
    bump(db)
    return belief


def taught(reply):
    return {"kind": "human", "id": reply.teacher_id}


def instance_of(db, entity_id, label, reply, evidence, domain):
    """The teacher's statement that an individual belongs to the category these words name."""
    # "a stapler" typed as the name is evidence about "stapler", the category's name.
    concept_id = ensure_concept(db, label, domain, spoken(reply.text, concept(label)[1]))
    return link(
        db, entity_id, "instance_of", concept_id, source=taught(reply), evidence=evidence, domain=domain
    )


def kind_of(db, label, broader, reply, evidence=()):
    """One named category is a kind of another (taught, never inferred from model knowledge)."""
    subject, parent = ensure_concept(db, label), ensure_concept(db, broader)
    if subject == parent:
        return None
    return link(
        db,
        subject,
        "kind_of",
        parent,
        source=taught(reply),
        evidence=[reply.id, *evidence],
        belief_id="kind_of:" + key(subject, parent),
    )


def structure(db):
    """Active category structure: what each individual is an instance of, kinds, aliases and parts."""
    found = rows(
        db,
        "beliefs",
        "json_extract(payload, '$.predicate') IN (%s)" % ",".join("?" * len(STRUCTURE)),
        STRUCTURE,
    )
    return [b for b in found if b["status"] in ("active", "contested")], found


def categories_of(entity, instance_links):
    """Categories an individual belongs to: taught `instance_of`, or the concept of its current name
    for things named before categories were explicit (or named with no other category)."""
    linked = instance_links.get(entity["id"])
    return set(linked) if linked else {concept(entity["label"])[0]}


def object_sightings(db):
    """Read older bare identity rejections in the scope of the original question."""
    found = rows(db, "sightings")
    for sighting in found:
        if sighting.get("basis") != "rejected" or not sighting.get("negative_for"):
            continue
        teaching = get(db, "teachings", sighting.get("teaching_id")) or {}
        proposition = teaching.get("proposition") or {}
        individual = proposition.get("entity_id")
        if individual and proposition.get("mode") in ("identity", None):
            sighting.update(negative_for=[], rejected_instance_id=individual)
    return found


def record_sighting(
    db,
    *,
    observation,
    region,
    entity_id,
    concept_ids,
    reply,
    place_id,
    negative_for=(),
    rejected_instance_id=None,
    exception=None,
    recognition=None,
    basis="taught",
):
    """One teacher-confirmed observation of a category, with its context, as immutable evidence."""
    measurements = observation.get("measurements") or {}
    others = []
    for other in measurements.get("regions") or []:
        if region and (
            other.get("id") == region.get("id") or same_thing(region.get("bbox"), other.get("bbox"))
        ):
            continue
        guess = other.get("recognition") or {}
        others.append(
            dict(
                region_id=other.get("id"),
                bbox=other.get("bbox"),
                concept_id=guess.get("concept_id") if guess.get("decision") == "known" else None,
            )
        )
    sighting = dict(
        id=uid(),
        observation_id=observation["id"],
        episode_id=observation["episode_id"],
        source_id=observation.get("source_id"),
        region_id=(region or {}).get("id"),
        bbox=(region or {}).get("bbox"),
        asset=(region or {}).get("asset"),
        features=list((region or {}).get("features") or observation.get("features") or []),
        encoder=(region or {}).get("encoder") or observation.get("encoder"),
        projection=measurements.get("projection", "unknown"),
        appearance=(region or {}).get("appearance"),
        relations=(region or {}).get("relations") or [],
        scene=list(observation.get("features") or []) if region else [],
        scene_encoder=observation.get("encoder"),
        entity_id=entity_id,
        concepts=sorted(concept_ids),
        negative_for=sorted(negative_for),
        place_id=place_id,
        neighbours=others,
        teaching_id=reply.id,
        teacher_id=reply.teacher_id,
        basis=basis,
        exception=exception,
        recognition=recognition,
        created_at=time.time(),
    )
    if rejected_instance_id:
        sighting["rejected_instance_id"] = rejected_instance_id
    put(db, "sightings", sighting)
    bump(db)
    return sighting


def associate(db, sighting, place_concepts):
    """Keep the tendency "this category is seen in this kind of place" inspectable as a belief.

    Support is the sightings themselves; strength is computed from counts when read, so the
    belief never claims more than the sightings show.
    """
    found = []
    for concept_id in sighting["concepts"]:
        for context in [sighting["place_id"], *sorted(place_concepts)]:
            if not context or context == concept_id:
                continue
            belief = get(db, "beliefs", "typically_in:" + key(concept_id, context))
            if belief and belief["source"].get("kind") == "human":
                continue  # a teacher's statement keeps its own support; experience is counted apart
            belief = belief or new_belief(
                db,
                subject=concept_id,
                predicate="typically_in",
                value=context,
                source={"kind": "observation"},
                evidence=[],
                belief_id="typically_in:" + key(concept_id, context),
                basis="sightings",
            )
            belief["supporting"] = list(dict.fromkeys(belief["supporting"] + [sighting["id"]]))
            belief["episodes"] = list(dict.fromkeys(belief.get("episodes", []) + [sighting["episode_id"]]))
            # Adjacent frames of one experience are one lesson; separate experiences make it a tendency.
            belief["certainty"] = "tentative" if len(belief["episodes"]) < 2 else "repeated"
            put(db, "beliefs", belief)
            found.append(belief["id"])
    return found
