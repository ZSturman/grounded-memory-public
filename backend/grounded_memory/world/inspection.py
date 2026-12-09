"""What the learner knows about each category, assembled from stored evidence for people to read.

Every line is derived from records: examples and their measured appearance, sightings and their
contexts, the teacher's statements, corrections and exceptions. Strengths are counts ("seen in a
kitchen 3 of 4 times"), not probabilities presented as facts. A property is called common to a
kind only when several separate individuals share it; one individual's colour is that individual's.
"""

from collections import Counter, defaultdict

from .knowledge import key, object_sightings, phrase, plural
from .repository import rows

COMMON_INDIVIDUALS = 3
COMMON_SHARE = 0.8


def _picture(example):
    asset = example.get("asset") or ""
    return asset if asset.endswith((".jpg", ".png")) else None


def scope(values, individuals):
    """How far a measured property generalizes, from how many individuals showed it."""
    if individuals < 2:
        return "one individual"
    (value, count), *_ = values.most_common(1)
    if len(values) == 1 and individuals < COMMON_INDIVIDUALS:
        return "so far"
    if count / individuals >= COMMON_SHARE and individuals >= COMMON_INDIVIDUALS:
        return "common"
    return "varies"


def measured(examples_by_individual):
    """Measured colour and shape across individuals: each individual counts once."""
    colours, shapes = Counter(), Counter()
    for examples in examples_by_individual.values():
        latest = next((e for e in reversed(examples) if e.get("appearance")), None)
        if not latest:
            continue
        colour = latest["appearance"].get("colour") or {}
        if colour.get("name"):
            colours[colour["name"] + (" and " + colour["second"] if colour.get("second") else "")] += 1
        words = [w for w in latest.get("described") or [] if w in ("elongated", "round", "has an opening")]
        if words:  # an outline with no distinctive shape says nothing about shape
            shapes[", ".join(words)] += 1
    found = []
    for name, values in (("colour", colours), ("shape", shapes)):
        if values:
            individuals = sum(values.values())
            found.append(
                dict(
                    feature=name,
                    values=dict(values.most_common()),
                    individuals=individuals,
                    scope=scope(values, individuals),
                    basis="measured",
                )
            )
    return found


def looks_of(snapshot, entity_id):
    """An individual named by how it looked ("the brown one"), for a statement scoped to it."""
    words = next(
        (e.get("described") for e in reversed(snapshot.examples_of(entity_id)) if e.get("described")), None
    )
    return f"the {' '.join(words[:2])} one" if words else "one of them"


def categories(db, snapshot):
    """One card per learned category of things."""
    members = defaultdict(list)
    for entity_id, info in snapshot.instances.items():
        for c in info["concepts"]:
            members[c].append(entity_id)
    children = defaultdict(set)
    for child, parents in snapshot.parents.items():
        for parent in parents:
            children[parent].add(child)
    beliefs = [b for b in rows(db, "beliefs") if b["status"] != "retracted"]
    teachings = {t["id"]: t for t in rows(db, "teachings")}
    sightings = object_sightings(db)
    open_conflicts = [
        q
        for q in rows(db, "questions", "json_extract(payload, '$.proposition.mode')='conflict'")
        if q["status"] in ("open", "active")
    ]
    wanted = set(members) | {c for c in children if any(x in members for x in children[c])}
    cards = []
    for c in sorted(wanted, key=lambda x: snapshot.label(x).casefold()):
        label = snapshot.label(c)
        individuals = members.get(c, [])
        examples = {i: snapshot.examples_of(i) for i in individuals}
        pictures = [p for i in individuals for p in map(_picture, reversed(examples[i])) if p][:6]
        n_c = snapshot.concept_counts.get(c, 0)
        environments = []
        for (cue, value), counts in snapshot.cue_counts.items():
            if cue in ("place", "kind") and counts.get(c) and value != c:
                environments.append(
                    dict(
                        label=snapshot.label(value),
                        id=value,
                        kind="place" if cue == "place" else "kind of place",
                        seen=counts[c],
                        of=n_c,
                        others=snapshot.cue_totals[(cue, value)] - counts[c],
                        basis="observed",
                        belief_id="typically_in:" + key(c, value),
                    )
                )
        environments.sort(key=lambda e: (-e["seen"], e["kind"] != "kind of place", e["label"]))
        around = [
            dict(
                relation=value.split(":", 1)[0] if cue == "relation" else "near",
                other=snapshot.label(value.split(":", 1)[-1]),
                seen=counts[c],
                frame="image" if cue == "relation" else "same view",
            )
            for (cue, value), counts in snapshot.cue_counts.items()
            if cue in ("neighbour", "relation") and counts.get(c)
        ]
        own = [b for b in beliefs if snapshot.canon(b["subject"]) == c or b["subject"] in individuals]
        taught = [
            dict(
                id=b["id"],
                label=snapshot.label(b["value"]),
                strength=b.get("strength", "usually"),
                statement=b.get("statement"),
                basis="taught",
                status=b["status"],
                version=b["version"],
                only=looks_of(snapshot, b.get("instance_id")) if b.get("instance_id") else None,
            )
            for b in own
            if b["predicate"] == "typically_in" and b["source"].get("kind") == "human"
        ]
        described = [
            dict(
                id=b["id"],
                feature=b["value"],
                polarity=b.get("polarity", "positive"),
                scope=b.get("scope", "category"),
                statement=b.get("statement"),
                status=b["status"],
                version=b["version"],
                individual=snapshot.instances.get(b["subject"], {}).get("label")
                if b["subject"] in individuals
                else None,
            )
            for b in own
            if b["predicate"] == "has_feature"
        ]
        related = []
        for parent in sorted(snapshot.parents.get(c, ())):
            related.append(dict(relation="kind of", other=snapshot.label(parent), other_id=parent))
        for child in sorted(children.get(c, ())):
            related.append(dict(relation="includes", other=snapshot.label(child), other_id=child))
        for other in sorted(snapshot.distinct.get(c, ())):
            similar = other in snapshot.similar.get(c, set())
            related.append(
                dict(
                    relation="looks like, but is not" if similar else "is not",
                    other=snapshot.label(other),
                    other_id=other,
                )
            )
        for alias, main in snapshot.alias.items():
            if main == c:
                related.append(dict(relation="also called", other=snapshot.label(alias), other_id=alias))
        for b in own:
            if b["predicate"] == "differs_from":
                related.append(
                    dict(
                        relation="differs from",
                        other=b.get("other_label"),
                        statement=b["value"],
                        belief_id=b["id"],
                        version=b["version"],
                    )
                )
            elif b["predicate"] == "related":
                related.append(
                    dict(
                        relation=b.get("relation", "related to").replace("_", " "),
                        other=snapshot.label(b["value"]),
                        statement=b.get("statement"),
                        belief_id=b["id"],
                        version=b["version"],
                    )
                )
        corrections, exceptions = [], []
        for s in sightings:
            concepts = {snapshot.canon(x) for x in s["concepts"]}
            negatives = {snapshot.canon(x) for x in s["negative_for"]}
            said = (teachings.get(s["teaching_id"]) or {}).get("text") or ""
            if c in negatives and not s.get("withdrawn"):
                corrections.append(
                    dict(
                        direction="not this",
                        asset=s.get("asset"),
                        said=said,
                        actually=[snapshot.label(x) for x in sorted(concepts)] or None,
                        sighting_id=s["id"],
                    )
                )
            elif c in concepts and s.get("negative_for") and not s.get("withdrawn"):
                corrections.append(
                    dict(
                        direction="this, not",
                        asset=s.get("asset"),
                        said=said,
                        instead_of=[snapshot.label(x) for x in sorted(negatives)],
                        sighting_id=s["id"],
                    )
                )
            if c in concepts and s.get("exception") and not s.get("withdrawn"):
                exceptions.append(
                    dict(
                        asset=s.get("asset"),
                        where=s["exception"]["label"],
                        sighting_id=s["id"],
                        place=snapshot.label(s.get("place_id")) if s.get("place_id") else None,
                    )
                )
            if c in concepts and s.get("withdrawn"):
                corrections.append(
                    dict(
                        direction="withdrawn",
                        asset=s.get("asset"),
                        said=said,
                        reason=s["withdrawn"]["reason"],
                        sighting_id=s["id"],
                    )
                )
        contexts = len(
            {e["id"] for e in environments if e["kind"] == "kind of place"}
            | {e["id"] for e in environments if e["kind"] == "place"}
        )
        count = len(individuals)
        status = "just learned" if count <= 1 else "learning" if count < 3 or contexts < 2 else "familiar"
        membership = [
            b for b in beliefs if b["predicate"] == "instance_of" and snapshot.canon(b["value"]) == c
        ]
        cards.append(
            dict(
                id=c,
                label=label,
                phrase=phrase(label, snapshot.phrases.get(c)),
                plural=plural(label),
                individuals=[
                    dict(
                        id=i,
                        label=snapshot.instances[i]["label"],
                        examples=len(examples[i]),
                        picture=next((p for p in map(_picture, reversed(examples[i])) if p), None),
                        looks=next(
                            (e.get("described") for e in reversed(examples[i]) if e.get("described")), []
                        ),
                        places=sorted(
                            {snapshot.label(e["place_id"]) for e in examples[i] if e.get("place_id")}
                        ),
                    )
                    for i in individuals
                ],
                pictures=pictures,
                examples=sum(len(v) for v in examples.values()),
                features=measured(examples) + [dict(d, basis="taught") for d in described],
                environments=environments[:8] + taught,
                around=sorted(around, key=lambda a: -a["seen"])[:6],
                related=related,
                corrections=corrections[-8:],
                exceptions=exceptions[-6:],
                conflicts=[
                    dict(id=q["id"], text=q["text"])
                    for q in open_conflicts
                    if c in (q["proposition"].get("concept_id"), q["proposition"].get("other_concept_id"))
                ],
                confidence=dict(
                    individuals=count,
                    examples=sum(len(v) for v in examples.values()),
                    sightings=n_c,
                    contexts=contexts,
                    status=status,
                ),
                evidence=sorted({e for b in membership for e in b["supporting"] if e in teachings})[:20],
            )
        )
    return cards


def places(snapshot):
    """Kinds of place each place belongs to, and the places it is part of."""
    found = {}
    for place_id, entity in snapshot.places.items():
        kinds = sorted({snapshot.label(snapshot.canon(k)) for k in snapshot.categories(entity)})
        found[place_id] = dict(
            kinds=[k for k in kinds if k.casefold() != entity["label"].casefold()],
            part_of=sorted(snapshot.label(p) for p in snapshot.part_of.get(place_id, ())),
        )
    return found
