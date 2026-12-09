"""Teaching things: what a reply about an observed thing changes in memory.

Learning is separate from recognition. A reply turns the question's frozen evidence into an
individual's example, a category membership and a sighting with its context; a rejected guess
becomes a counter-sighting of the category it was not. Nothing the learner proposed is stored as
fact unless the teacher confirmed it, and nothing earlier is overwritten: a contradiction keeps both
statements and asks which is right.
"""

import json
import re

import numpy as np

from ..store import uid
from .attention import offer
from .knowledge import (
    associate,
    bump,
    concept,
    ensure_concept,
    instance_of,
    key,
    kind_of,
    link,
    object_sightings,
    phrase,
    record_sighting,
    spoken,
    taught,
)
from .recognition import context_for, recognize, same_view
from .repository import change_belief, get, new_belief, put, rows

PREFIX = re.compile(
    r"^(?:(?:no|yes|nope)[,.!]?\s+)?(?:(?:that is|this is|it is|that's|it's|these are|those are|they are|they're|a|an)\s+)+",
    re.I,
)


def name_from(text):
    """The name in a short reply ("No, that's a hole punch." -> "hole punch"), as the teacher wrote it."""
    return PREFIX.sub("", text.strip()).rstrip(".!")


def remember(db, entity_id, kind, label, example):
    """Add one example to an individual, creating it if new. Examples are never removed."""
    row = db.execute("SELECT payload FROM entities WHERE id=?", (entity_id,)).fetchone()
    payload = json.loads(row[0]) if row else {}
    examples = payload.setdefault("examples", [])
    if not any(
        e.get("observation_id") == example["observation_id"] and e.get("id") == example.get("id")
        for e in examples
    ):
        examples.append(example)
    db.execute(
        "INSERT INTO entities VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET label=excluded.label,payload=excluded.payload",
        (entity_id, kind, label, json.dumps(payload)),
    )
    bump(db)
    return payload


def support_name(db, entity_id, label, reply, observation_id):
    """Naming the same thing the same way again supports the existing belief."""
    belief = next(
        (
            b
            for b in rows(
                db,
                "beliefs",
                "json_extract(payload, '$.subject')=? AND json_extract(payload, '$.predicate')='named'",
                (entity_id,),
            )
            if b["status"] == "active" and b["value"].casefold() == label.casefold()
        ),
        None,
    )
    if belief:
        belief["supporting"] = list(dict.fromkeys(belief["supporting"] + [reply.id, observation_id]))
    else:
        belief = new_belief(
            db,
            subject=entity_id,
            predicate="named",
            value=label,
            source=taught(reply),
            evidence=[reply.id, observation_id],
        )
    belief["certainty"] = "taught"
    return put(db, "beliefs", belief)


def proposed(question):
    """The categories a question put to the teacher, in the order it proposed them."""
    p = question["proposition"]
    found = list(p.get("proposed") or [])
    if not found and p.get("label") and question["kind"] == "identify":
        found = [dict(concept_id=concept(p["label"])[0], label=p["label"], instance_id=p.get("entity_id"))]
    return found


def mode(question):
    p = question["proposition"]
    return p.get("mode") or ("identity" if p.get("entity_id") else "name")


def frozen_region(question, observation):
    region = question.get("region") or {}
    return dict(
        region,
        features=region.get("features", observation["features"]),
        encoder=region.get("encoder", observation["encoder"]),
        asset=region.get("asset") or next(iter(question["evidence_refs"]), None),
    )


def context_of(observation, region, place_id):
    """The context of a frozen view, for re-reading it with the knowledge before this reply."""
    measured = observation["measurements"].get("regions") or []
    view = type("View", (), dict(features=observation["features"], encoder=observation["encoder"]))
    stored = [r.get("recognition") or {} for r in measured]
    match = next((r for r in measured if r.get("id") == region.get("id")), region)
    return context_for(view, match, measured, stored, place_id)


def summary(recognition):
    """What the learner thought before the reply, kept with the sighting for later inspection."""
    if not recognition:
        return None
    return dict(
        decision=recognition["decision"],
        novel=round(recognition["novel"], 3),
        explanation=recognition.get("explanation"),
        hypotheses=[
            dict(
                concept_id=h["concept_id"],
                label=h["label"],
                probability=round(h["probability"], 3),
                similarity=round(h["appearance"]["similarity"], 3),
            )
            for h in recognition["hypotheses"][:3]
        ],
    )


def related(snapshot, a, b):
    a, b = snapshot.canon(a), snapshot.canon(b)
    return a == b or a in snapshot.ancestors(b) or b in snapshot.ancestors(a)


def teach_thing(db, question, reply, observation, snapshot):
    """A reply naming, confirming, choosing or correcting what an observed thing is."""
    p = question["proposition"]
    offered, how = proposed(question), mode(question)
    if reply.response == "same_kind" and not offered:
        raise ValueError("'Another one' needs something I proposed")
    proposed_instance = p.get("entity_id")
    rejected_instance_id = (
        proposed_instance
        if how == "identity" and reply.response in ("no", "same_kind") and reply.entity_id != proposed_instance
        else None
    )
    if reply.response in ("yes", "same_kind"):
        if how == "choose" and not reply.label:
            raise ValueError("Which one is it? Choose one of the names, or give another")
        label = reply.label or (offered[0]["label"] if offered else None)
    else:
        label = reply.label or name_from(reply.text)
    if not label or len(label) > 200:
        raise ValueError("Give a short name, or select a name from your answer")
    chosen = concept(label)[0]
    # Only what the question actually proposed can be rejected, and only by an explicit "no" or a choice.
    if reply.response == "no" or (how == "choose" and reply.response in ("yes", "answer")):
        negatives = [c for c in offered if not related(snapshot, c["concept_id"], chosen)]
    else:
        negatives = []
    region = frozen_region(question, observation)
    place_id = p.get("place_id")
    before = recognize(snapshot, region, context_of(observation, region, place_id))
    entity_id = reply.entity_id
    if reply.response == "yes" and how == "identity":
        entity_id = entity_id or p.get("entity_id")
    if reply.response == "same_kind":
        entity_id = "new"
    named = [
        dict(id=e_id, label=info["label"], kind="object")
        for e_id, info in snapshot.instances.items()
        if info["label"].casefold() == label.casefold()
    ]
    if named and not entity_id:
        # The same name is a shared category, not an identity. Ask only if it may be the same individual.
        mine = next(
            (h for h in before["hypotheses"] if snapshot.canon(h["concept_id"]) == snapshot.canon(chosen)),
            None,
        )
        matching = set(mine["matching_instances"]) if mine else set()
        if any(n["id"] in matching for n in named):
            return dict(
                needs_clarification=True,
                matches=sorted(named, key=lambda n: (n["id"] not in matching, n["id"] != mine["instance_id"])),
            )
        entity_id = "new"
    if entity_id and entity_id != "new":
        row = db.execute("SELECT kind, label FROM entities WHERE id=?", (entity_id,)).fetchone()
        if not row or row[0] != "object":
            raise ValueError("Choose an existing entity of the same kind")
    individual = uid() if entity_id in (None, "new") else entity_id
    example = dict(
        region,
        observation_id=observation["id"],
        sensor_id=observation["sensor_id"],
        projection=observation["measurements"].get("projection", "unknown"),
        place_id=place_id,
    )
    example.pop("recognition", None)
    earlier = snapshot.instances.get(individual)
    remember(db, individual, "object", label, example)
    belief = support_name(db, individual, label, reply, observation["id"])
    instance_of(db, individual, label, reply, [reply.id, observation["id"]], "object")
    if reply.response == "same_kind" and offered and offered[0]["label"].casefold() != label.casefold():
        kind_of(db, label, offered[0]["label"], reply)
    mine = next(
        (h for h in before["hypotheses"] if snapshot.canon(h["concept_id"]) == snapshot.canon(chosen)), None
    )
    exception = None
    if mine:
        deciding = next((t for t in mine["context"] if t.get("used") and t["cue"] != "taught"), None)
        if deciding and deciding["log_lr"] < -0.3:
            # Seen where it was not expected: kept as an exception that widens the tendency.
            exception = dict(
                cue=deciding["cue"], label=deciding["label"], log_lr=round(deciding["log_lr"], 3)
            )
    sighting = record_sighting(
        db,
        observation=observation,
        region=region,
        entity_id=individual,
        concept_ids=[chosen],
        reply=reply,
        place_id=place_id,
        negative_for=[c["concept_id"] for c in negatives],
        rejected_instance_id=rejected_instance_id,
        exception=exception,
        recognition=summary(before),
    )
    associate(db, sighting, snapshot.place_concepts(place_id))
    corrected = []
    for wrong in negatives:
        corrected.append(wrong["label"])
        link(db, chosen, "distinct_from", wrong["concept_id"], source=taught(reply), evidence=[reply.id])
        guess = next((h for h in before["hypotheses"] if h["concept_id"] == wrong["concept_id"]), None)
        if guess and guess["appearance"]["log_lr"] > 0:
            # They look alike (measured) and are different (taught): context and detail must tell them apart.
            link(
                db,
                chosen,
                "similar_to",
                wrong["concept_id"],
                source={"kind": "observation"},
                evidence=[sighting["id"]],
                similarity=round(guess["appearance"]["similarity"], 3),
            )
    clash = conflicts(
        db, snapshot, before, chosen, label, earlier, negatives, observation, question, reply, sighting
    )
    return dict(
        entity_id=individual,
        belief_id=belief["id"],
        label=label,
        concept_id=chosen,
        sighting_id=sighting["id"],
        corrected=corrected,
        exception=exception,
        conflict=clash,
        needs_clarification=False,
    )


def reject(db, question, reply, observation, snapshot):
    """A plain "no": the view is evidence against the proposed category or individual."""
    offered = proposed(question)
    if not offered:
        return None
    region = frozen_region(question, observation)
    place_id = question["proposition"].get("place_id")
    before = recognize(snapshot, region, context_of(observation, region, place_id))
    rejected_instance_id = question["proposition"].get("entity_id") if mode(question) == "identity" else None
    sighting = record_sighting(
        db,
        observation=observation,
        region=region,
        entity_id=None,
        concept_ids=[],
        reply=reply,
        place_id=place_id,
        negative_for=[] if rejected_instance_id else [c["concept_id"] for c in offered],
        rejected_instance_id=rejected_instance_id,
        recognition=summary(before),
        basis="rejected",
    )
    return sighting


def conflicts(
    db, snapshot, before, chosen, label, earlier, negatives, observation, question, reply, sighting
):
    """Teaching that disagrees with earlier teaching is kept, and the learner asks which is right."""
    addressed = {c["concept_id"] for c in negatives} | snapshot.distinct.get(snapshot.canon(chosen), set())
    clashing = []
    if earlier:
        clashing += [
            c for c in earlier["concepts"] if not related(snapshot, c, chosen) and c not in addressed
        ]
    calibration = snapshot.calibration.get(before.get("encoder") or "")
    if calibration:
        alike = same_view(calibration)
        for h in before["hypotheses"]:
            if (
                h["appearance"]["similarity"] >= alike
                and not related(snapshot, h["concept_id"], chosen)
                and h["concept_id"] not in addressed
            ):
                clashing.append(h["concept_id"])
        mine = next(
            (h for h in before["hypotheses"] if snapshot.canon(h["concept_id"]) == snapshot.canon(chosen)),
            None,
        )
        counter = (mine or {}).get("counter")
        if counter and counter["similarity"] >= alike and counter["taught_as"]:
            clashing += [concept(name)[0] for name in counter["taught_as"] if concept(name)[0] != chosen]
    clashing = [c for c in dict.fromkeys(clashing) if c != chosen]
    if not clashing:
        return None
    other = clashing[0]
    other_label = snapshot.label(other)
    # Exactly the earlier evidence this reply disagrees with: the same individual, or a view that
    # looks just like this one. Nothing else about either category is touched by the answer.
    view = np.asarray(sighting["features"], dtype=float)
    view = view / (np.linalg.norm(view) + 1e-9)
    alike = same_view(calibration) if calibration else 1.0
    earlier_sightings = []
    for s in object_sightings(db):
        if s["id"] == sighting["id"] or s.get("withdrawn"):
            continue
        sides = {snapshot.canon(c) for c in s["concepts"]} | {snapshot.canon(c) for c in s["negative_for"]}
        if other not in sides and chosen not in sides:
            continue
        if earlier and s.get("entity_id") == sighting["entity_id"]:
            earlier_sightings.append(s["id"])
        elif s.get("encoder") == sighting.get("encoder") and len(s["features"]) == len(view):
            other_view = np.asarray(s["features"], dtype=float)
            if float(view @ other_view / (np.linalg.norm(other_view) + 1e-9)) >= alike:
                earlier_sightings.append(s["id"])
    a, b = phrase(other_label, snapshot.phrases.get(other)), phrase(label, spoken(reply.text, concept(label)[1]))
    options = [
        dict(id="earlier", text=f"It's {a}", keep=other, withdraw=chosen),
        dict(id="now", text=f"It's {b}", keep=chosen, withdraw=other),
        dict(id="narrower", text=f"Both: {label} is a kind of {other_label}", kind_of=[chosen, other]),
        dict(id="broader", text=f"Both: {other_label} is a kind of {label}", kind_of=[other, chosen]),
        dict(
            id="same",
            text=f"“{label}” and “{other_label}” are two names for the same thing",
            same_as=[chosen, other],
        ),
        dict(id="different", text="They are different things that look alike", distinct=[chosen, other]),
    ]
    evidence = type(
        "Evidence",
        (),
        dict(
            id=observation["id"],
            clock_id=observation["clock_id"],
            timestamp=observation["timestamp"],
            evidence_refs=[r for r in (sighting.get("asset"), *question["evidence_refs"]) if r][:3],
        ),
    )
    asked = offer(
        db,
        question["episode_id"],
        kind="clarify",
        text=f"Earlier you taught me something like this as {a}; now you said {b}. Which is right?",
        reason="Your answers disagree; I keep both until you tell me",
        observation=evidence,
        proposition=dict(
            mode="conflict",
            concept_id=chosen,
            label=label,
            other_concept_id=other,
            other_label=other_label,
            sighting_id=sighting["id"],
            earlier_sightings=earlier_sightings,
            entity_id=sighting["entity_id"] if earlier else None,
            options=options,
            place_id=question["proposition"].get("place_id"),
        ),
        priority=5,
        discriminator=":".join(sorted([chosen, other])),
        once=True,
    )
    return asked["id"] if asked else None


def choose(question, reply):
    options = question["proposition"].get("options") or []
    picked = next((o for o in options if o["id"] == reply.choice), None)
    if not picked:
        raise ValueError("Choose one of the offered answers")
    return picked


def resolve_conflict(db, question, reply):
    """Apply the teacher's resolution of two disagreeing answers. Both statements stay in history:
    the side found wrong is withdrawn from recognition and becomes evidence against itself."""
    picked = choose(question, reply)
    p = question["proposition"]
    source = taught(reply)
    if picked.get("withdraw"):
        wrong, right = picked["withdraw"], picked["keep"]
        targets = [p["sighting_id"]] if wrong == p["concept_id"] else p.get("earlier_sightings", [])
        for sighting_id in targets:
            s = get(db, "sightings", sighting_id)
            if not s or s.get("withdrawn"):
                continue
            s["withdrawn"] = dict(by=reply.id, reason=picked["text"])
            put(db, "sightings", s)
            observation = get(db, "observations", s["observation_id"]) or dict(
                id=s["observation_id"], episode_id=s["episode_id"], measurements={}, features=[], encoder=None
            )
            record_sighting(
                db,
                observation=observation,
                region=dict(
                    id=s["region_id"],
                    bbox=s.get("bbox"),
                    asset=s.get("asset"),
                    features=s["features"],
                    encoder=s["encoder"],
                ),
                entity_id=s.get("entity_id"),
                concept_ids=[right],
                reply=reply,
                place_id=s.get("place_id"),
                negative_for=[wrong],
                basis="resolved",
            )
            if s.get("entity_id"):
                _move(db, s["entity_id"], wrong, right, picked["text"], reply, source)
        if p.get("entity_id") and wrong == p.get("other_concept_id"):
            _move(db, p["entity_id"], wrong, right, picked["text"], reply, source)
    elif picked.get("kind_of"):
        narrow, broad = picked["kind_of"]
        link(
            db,
            narrow,
            "kind_of",
            broad,
            source=source,
            evidence=[reply.id],
            belief_id="kind_of:" + key(narrow, broad),
        )
    elif picked.get("same_as"):
        alias, main = picked["same_as"]
        link(db, alias, "same_as", main, source=source, evidence=[reply.id])
    elif picked.get("distinct"):
        a, b = picked["distinct"]
        link(db, a, "distinct_from", b, source=source, evidence=[reply.id])
    bump(db)
    return dict(resolved=picked["id"])


def _move(db, entity_id, wrong, right, reason, reply, source):
    """An individual found to be in the wrong category: that membership is contested, not erased."""
    belief = get(db, "beliefs", "instance_of:" + key(entity_id, wrong))
    if belief and belief["status"] not in ("retracted", "contested"):
        change_belief(db, belief, operation="contradict", reason=reason, evidence=[reply.id], source=source)
    link(db, entity_id, "instance_of", right, source=source, evidence=[reply.id])


def same_kind(db, question, reply, observation, snapshot):
    """ "Are these the same kind of thing?" Yes joins the category; no keeps them apart."""
    p = question["proposition"]
    if reply.response in ("yes", "same_kind") or (reply.response == "answer" and reply.label):
        teach = reply.model_copy(
            update=dict(
                response="yes" if not reply.label else "answer",
                label=reply.label or p["label"],
                text=reply.text or p["label"],
            )
        )
        shared = dict(question, kind="identify", proposition=dict(p, mode="confirm", proposed=[]))
        return teach_thing(db, shared, teach, observation, snapshot)
    if reply.response == "no":
        if reply.label:
            return teach_thing(
                db,
                dict(question, kind="identify", proposition=dict(p, mode="confirm")),
                reply,
                observation,
                snapshot,
            )
        sighting = reject(
            db,
            dict(question, kind="identify", proposition=dict(p, mode="confirm")),
            reply,
            observation,
            snapshot,
        )
        return dict(rejected=sighting["id"] if sighting else None, needs_name=True)
    return {}


def ensure_place_kind(db, place_id, kind_label, reply):
    """A taught kind of place ("a kitchen"): this place is an instance of that category."""
    concept_id = ensure_concept(db, kind_label, "place", spoken(reply.text, concept(kind_label)[1]))
    return link(
        db, place_id, "instance_of", concept_id, source=taught(reply), evidence=[reply.id], domain="place"
    )


def answer_situation(db, question, reply, observation):
    """Answers about where a kind of thing is usually found, or how two things are related."""
    p = question["proposition"]
    picked = choose(question, reply) if reply.choice else None
    if not picked:
        return {}  # words only: kept as the teaching and offered as a proposed reading
    source = taught(reply)
    statement = reply.text or picked["text"]
    if question["kind"] == "context":
        belief = link(
            db,
            p["concept_id"],
            "typically_in",
            p["context_id"],
            source=source,
            evidence=[reply.id, observation["id"]],
            strength=picked["strength"],
            statement=statement,
            belief_id="typically_in:taught:" + key(p["concept_id"], p["context_id"], reply.id),
        )
        return dict(typically_in=belief["id"], strength=picked["strength"])
    if picked.get("relation") is None:
        return dict(related=None)
    belief = link(
        db,
        p["entity_id"] or p["concept_id"],
        "related",
        p["other_entity_id"] or p["other_concept_id"],
        source=source,
        evidence=[reply.id, observation["id"]],
        relation=picked["relation"],
        statement=statement,
        measured=p.get("measured"),
        relation_pair=[p["concept_id"], p["other_concept_id"]],
        belief_id="related:" + key(p["concept_id"], picked["relation"], p["other_concept_id"]),
    )
    return dict(related=belief["id"], relation=picked["relation"])


def place_part_of(db, place_id, container_label, reply):
    """This place is part of a larger one, found by the teacher's name for it or created."""
    container = next(
        (
            row[0]
            for row in db.execute("SELECT id, label FROM entities WHERE kind='place'")
            if row[1].casefold() == container_label.casefold() and row[0] != place_id
        ),
        None,
    )
    if not container:
        container = uid()
        db.execute(
            "INSERT INTO entities VALUES (?,?,?,?)",
            (container, "place", container_label, json.dumps(dict(examples=[]))),
        )
        support_name(db, container, container_label, reply, reply.id)
        instance_of(db, container, container_label, reply, [reply.id], "place")
    return link(db, place_id, "part_of", container, source=taught(reply), evidence=[reply.id])
