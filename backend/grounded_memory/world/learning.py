"""Prequential event learning: assess each experience before updating its expectations."""

import hashlib
import math
from types import SimpleNamespace

from . import settings as policy
from .attention import offer
from .repository import change_belief, get, new_belief, put, rows


def key(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def event_modality(event_key):
    if event_key.startswith("sound:"):
        return "audio"
    if event_key.startswith(("object:", "appeared:", "disappeared:", "change:", "region:")):
        return "vision"
    return "event"


def record_exposure(db, observation, place_id):
    # One evidence unit per original source, modality, place, and ten-second interval.
    # Reopening a recording and receiving many adjacent frames do not add independent units.
    eid = key(observation.source_id, observation.modality, place_id, int(observation.timestamp // 10))
    exposure = get(
        db,
        "exposures",
        eid,
        dict(
            id=eid,
            source_id=observation.source_id,
            place_id=place_id,
            modality=observation.modality,
            events=[],
            duration=0,
            observation_ids=[],
        ),
    )
    exposure["duration"] += observation.duration
    exposure["observation_ids"].append(observation.id)
    put(db, "exposures", exposure)
    return exposure


def record_intervention(db, belief, prediction, outcome):
    """An intervention test is kept apart from passive co-occurrence on the belief it tested."""
    if not prediction.get("intervention"):
        return
    belief.setdefault("interventions", []).append(
        dict(prediction_id=prediction["id"], outcome=outcome, evidence=prediction.get("outcome_evidence", []))
    )
    if outcome == "effect followed" and belief["status"] == "active":
        belief["certainty"] = "tested"
    put(db, "beliefs", belief)


def evaluate_predictions(db, observation, events):
    event_keys = {e["key"] for e in events}
    for prediction in rows(
        db,
        "predictions",
        "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.status')='pending'",
        (observation.episode_id,),
    ):
        if prediction["episode_id"] != observation.episode_id or prediction["status"] != "pending":
            continue
        if prediction["clock_id"] != observation.clock_id:
            continue
        belief = get(db, "beliefs", prediction["belief_id"])
        if (
            not belief
            or belief["status"] not in ("active", "contested")
            or belief["version"] != prediction["belief_version"]
        ):
            prediction["status"] = "invalidated"
        elif (
            prediction["start"] < observation.timestamp <= prediction["due"]
            and prediction["event_key"] in event_keys
        ):
            prediction.update(status="observed", outcome_evidence=[observation.id])
            record_intervention(db, belief, prediction, "effect followed")
        elif observation.timestamp >= prediction["due"]:
            intervals = []
            for item in rows(
                db,
                "observations",
                "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.timestamp') BETWEEN ? AND ?",
                (observation.episode_id, prediction["start"] - 60, prediction["due"]),
            ):
                if (
                    item["episode_id"] == observation.episode_id
                    and item["clock_id"] == observation.clock_id
                    and item["modality"] == prediction["modality"]
                    and item["origin"] == "sensor"
                    and item["quality"] >= 0.5
                    and not item.get("excluded")
                ):
                    lo = max(prediction["start"], item["timestamp"])
                    hi = min(prediction["due"], item["timestamp"] + item["duration"])
                    if hi > lo:
                        intervals.append((lo, hi))
            covered, end = 0, prediction["start"]
            for lo, hi in sorted(intervals):
                covered += max(0, hi - max(end, lo))
                end = max(end, hi)
            coverage = covered / (prediction["due"] - prediction["start"])
            prediction.update(
                status="not_observed" if coverage >= 0.7 else "unobserved",
                coverage=coverage,
                outcome_evidence=[observation.id],
            )
            if coverage >= 0.7:
                record_intervention(db, belief, prediction, "effect absent")
                # The source's statement remains intact; only its current reliability is revised.
                change_belief(
                    db,
                    belief,
                    operation="contradict",
                    reason="Expected event was not observed with sufficient sensor coverage",
                    evidence=[observation.id],
                )
                offer(
                    db,
                    observation.episode_id,
                    kind="clarify",
                    text=f"I expected {prediction['label']}, but didn't observe it. What might explain that?",
                    reason="Experience conflicts with an earlier expectation",
                    observation=observation,
                    proposition=dict(
                        belief_id=belief["id"],
                        event_key=prediction["event_key"],
                        place_id=belief.get("context"),
                    ),
                    priority=5,
                    discriminator=str(belief["version"]),
                )
        put(db, "predictions", prediction)


def promote_new_region(db, place_id, region):
    """Something first asked about as unfamiliar has persisted where an earlier visit saw nothing."""
    from .localization import similarity

    for q in rows(
        db,
        "questions",
        "json_extract(payload, '$.status')='open' AND json_extract(payload, '$.proposition.place_id') IS ?",
        (place_id,),
    ):
        if (
            q.get("region")
            and q.get("shown_at") is None
            and similarity(q["region"].get("features", []), region.get("features", [])) >= 0.85
        ):
            q.update(
                text="This wasn't here before. What is it?",
                reason="New since an earlier visit to this place",
                priority=max(q["priority"], 2),
            )
            put(db, "questions", q)


def why(event):
    """A plain question about an event, in words a teacher would use."""
    plain = {
        "change:motion": "Something moved here. What happened?",
        "change:brightness": "The light changed suddenly. What happened?",
    }
    if event["key"] in plain:
        return plain[event["key"]]
    if event["kind"] == "pattern":
        return f"What is happening here? I see {event['label'].lower()}."
    if event["key"].startswith("appeared:"):
        return f"The {event['label'].removesuffix(' appeared')} appeared. What happened?"
    if event["key"].startswith("disappeared:"):
        return f"The {event['label'].removesuffix(' is no longer visible')} is no longer visible. What happened?"
    if event["kind"] == "sound":
        return f"Why did I hear {event['label']} here?"
    return f"Why did I observe {event['label']} here?"


def asked_here(db, region, place_id, exclude=None):
    """A question about something that looks like this was already put in this place (answered,
    saved for later or dismissed): the same thing is not asked about again here."""
    from .localization import similarity

    return any(
        q["id"] != exclude
        and q.get("region")
        and similarity(q["region"].get("features", []), region.get("features", [])) >= 0.85
        for q in rows(
            db,
            "questions",
            "json_extract(payload, '$.region') IS NOT NULL"
            " AND json_extract(payload, '$.proposition.place_id') IS ?",
            (place_id,),
        )
    )


REASONS = dict(
    novel="Something I haven't been taught",
    tentative="I think I recognize this",
    ambiguous="Two things I know look like this",
    conflict="Its look and its surroundings point to different things",
    similar="This resembles something I know, but looks different",
    known="You pointed at this",
)
# Resolving a choice between known things teaches more than naming one more new thing.
BASE_PRIORITY = dict(novel=1.0, tentative=1.5, similar=1.5, ambiguous=2.0, conflict=2.5, known=1.0)


def photo_focus(regions):
    """Choose one photo subject from outline cues, independently of how hard it is to name."""
    scored = [(r["selection"]["focus"], r) for r in regions
              if isinstance((r.get("selection") or {}).get("focus"), (int, float))]
    if not scored:
        return False, None
    score, subject = max(scored, key=lambda item: item[0])
    return True, subject["id"] if score >= 0.45 else None


def entropy(recognition):
    probabilities = [h["probability"] for h in recognition.get("hypotheses", [])] + [recognition.get("novel", 0)]
    return -sum(p * math.log2(p) for p in probabilities if p > 1e-9)


def thing_question(recognition, *, new_here=False, pointed=False):
    """What to ask about a region, from recognition's uncertainty, or None when nothing would help.

    Returns (kind, text, reason, proposition, extra evidence refs, priority). Question types are
    generic; the only words filled in are names the teacher taught.
    """
    recognition = recognition or dict(decision="novel", hypotheses=[], novel=1.0)
    decision = recognition["decision"]
    if decision == "known" and not pointed:
        return None
    hypotheses = recognition.get("hypotheses") or []
    top = hypotheses[0] if hypotheses else None

    def candidate(h):
        return dict(
            concept_id=h["concept_id"],
            label=h["label"],
            phrase=h["phrase"],
            probability=round(h["probability"], 3),
            instance_id=h["instance_id"],
            same_individual=round(h["same_individual"], 3),
        )

    kind, refs, mode, proposed = "identify", [], "name", []
    situation = "conflict" if recognition.get("conflict") else decision
    if decision == "known":
        text, mode, proposed = f"This looks like {top['phrase']}. Is that right?", "confirm", [top]
    elif decision == "tentative":
        if top.get("identity_state") == "candidate":
            text, mode = f"Is this the {top['label']} I've seen before?", "identity"
        else:
            text, mode = f"Is this {top['phrase']}?", "confirm"
        proposed = [top]
    elif decision == "ambiguous":
        first, second = hypotheses[0], hypotheses[1]
        text, mode, proposed = f"Is this {first['phrase']} or {second['phrase']}?", "choose", [first, second]
    elif decision == "similar":
        kind, mode, proposed = "compare", "same_kind", [top]
        text = "Are these the same kind of thing?"
        refs = [r for r in [top["appearance"]["nearest"].get("asset")] if r]
    else:
        text = "This wasn't here before. What is it?" if new_here else "What is this?"
    proposition = dict(
        mode=mode,
        proposed=[candidate(h) for h in proposed],
        recognition=dict(
            decision=decision,
            conflict=bool(recognition.get("conflict")),
            contrary_context=bool(recognition.get("contrary_context")),
            novel=round(recognition.get("novel", 1.0), 3),
            explanation=recognition.get("explanation"),
            hypotheses=[
                dict(
                    concept_id=h["concept_id"],
                    label=h["label"],
                    probability=round(h["probability"], 3),
                    identity_state=h.get("identity_state", "unknown"),
                    appearance=dict(
                        similarity=round(h["appearance"]["similarity"], 3),
                        words=h["appearance"]["words"],
                        individuals=h["appearance"]["individuals"],
                        log_lr=round(h["appearance"]["log_lr"], 2),
                        asset=h["appearance"]["nearest"].get("asset"),
                    ),
                    context=[
                        dict(cue=t["cue"], label=t["label"], log_lr=round(t["log_lr"], 2), used=t.get("used", True),
                             seen=t.get("seen"), of=t.get("of"))
                        for t in h["context"]
                    ],
                    counter=h["counter"] and dict(
                        similarity=round(h["counter"]["similarity"], 3),
                        log_lr=round(h["counter"]["log_lr"], 2),
                        taught_as=h["counter"]["taught_as"],
                    ),
                )
                for h in hypotheses[:3]
            ],
        ),
    )
    if top and mode in ("identity", "confirm", "same_kind"):
        proposition.update(entity_id=top["instance_id"] if mode == "identity" else None, label=top["label"],
                           concept_id=top["concept_id"])
    priority = BASE_PRIORITY.get(situation, 1.0) + min(1.0, entropy(recognition) / 2)
    if new_here:
        priority += 1
    reason = "New since an earlier visit to this place" if new_here and decision == "novel" else REASONS[situation]
    return kind, text, reason, proposition, refs, priority


def ask_about_situation(db, observation, place_id, snapshot):
    """Where a recognized kind of thing is usually found, and how two recognized things are related.

    Asked only when experience leaves a real question: a confidently recognized thing in a kind of
    place where it has not been seen while other things have, or two things measured inside or
    against each other that nobody has related yet. Each is asked once per pair.
    """
    regions = [r for r in observation.measurements.get("regions") or [] if r.get("recognition")]
    known = {r.get("id"): r for r in regions if r["recognition"]["decision"] == "known"}
    for region in known.values():
        top = region["recognition"]["hypotheses"][0]
        deciding = next((t for t in top["context"] if t.get("used") and t["cue"] in ("kind", "place")), None)
        if not deciding or deciding["log_lr"] > -0.5 or top["appearance"]["individuals"] < 1:
            continue
        offer(
            db,
            observation.episode_id,
            kind="context",
            text=f"Is {top['phrase']} usually found in {deciding['label']}?",
            reason=f"I recognize {top['phrase']}, but I haven't seen one in {deciding['label']} before",
            observation=observation,
            proposition=dict(
                mode="typicality",
                concept_id=top["concept_id"],
                label=top["label"],
                context_id=deciding["value"],
                context_label=deciding["label"],
                place_id=place_id,
                options=[
                    dict(id="usually", text="Yes, usually", strength="usually"),
                    dict(id="sometimes", text="Sometimes", strength="sometimes"),
                    dict(id="rarely", text="Rarely", strength="rarely"),
                ],
            ),
            region=region,
            priority=0.8,
            once=True,
            discriminator=top["concept_id"] + ":" + deciding["value"],
        )
    for region in known.values():
        for relation in region.get("relations") or []:
            other = known.get(relation.get("other"))
            if not other or relation["predicate"] not in ("inside", "above", "below") or other is region:
                continue
            a, b = region["recognition"]["hypotheses"][0], other["recognition"]["hypotheses"][0]
            if a["concept_id"] == b["concept_id"] or snapshot.related_pair(a["concept_id"], b["concept_id"]):
                continue
            seen = relation["predicate"].replace("_", " ")
            offer(
                db,
                observation.episode_id,
                kind="relation",
                text=f"How is the {a['label']} related to the {b['label']}?",
                reason=f"In this view the {a['label']} is {seen} the {b['label']}"
                + (" (measured in the picture, without depth)" if relation.get("frame") == "image" else ""),
                observation=observation,
                proposition=dict(
                    mode="relation",
                    concept_id=a["concept_id"],
                    label=a["label"],
                    entity_id=None,
                    other_concept_id=b["concept_id"],
                    other_label=b["label"],
                    other_entity_id=None,
                    measured=dict(predicate=relation["predicate"], frame=relation.get("frame")),
                    place_id=place_id,
                    options=[
                        dict(id="part", text=f"It's part of the {b['label']}", relation="part_of"),
                        dict(id="attached", text=f"It's attached to the {b['label']}", relation="attached_to"),
                        dict(id="inside", text=f"It's inside the {b['label']}", relation="inside"),
                        dict(id="on", text=f"It's on the {b['label']}", relation="on"),
                        dict(id="near", text="They're just near each other", relation="near"),
                        dict(id="none", text="They're not related", relation=None),
                    ],
                ),
                region=region,
                priority=0.7,
                once=True,
                discriminator=":".join(sorted([a["concept_id"], b["concept_id"]])),
            )
            break


def ask_what(db, episode, observation, event, place_id):
    """Ask what an unfamiliar thing or sound is, within the teacher's question budget."""
    region = event.get("region")
    new_here = (region or {}).get("familiarity") == "new_here"
    if event["kind"] != "sound" and observation.clock_id in episode.get("depictions", []):
        return  # letters and logos on a title card are not things in a place; the teacher can still point
    if not new_here:
        settings = policy.current(db)
        # One-frame fragments are not things; a thing persists across separate glimpses.
        if event["kind"] != "sound" and event.get("sightings", 1) < settings["min_sightings"]:
            if not event.get("still"):
                return
        # Per scene and place, things and sounds each have a budget (continuous speech is many sounds).
        # Every question about a thing counts, whether it asks what it is or whether it is the same kind.
        asked = db.execute(
            "SELECT count(*) FROM world_questions WHERE json_extract(payload, '$.episode_id')=?"
            " AND json_extract(payload, '$.kind') IN ('identify', 'compare')"
            " AND json_extract(payload, '$.proposition.modality')=?"
            " AND json_extract(payload, '$.proposition.clock_id') IS ?"
            " AND json_extract(payload, '$.proposition.place_id') IS ?",
            (observation.episode_id, observation.modality, observation.clock_id, place_id),
        ).fetchone()[0]
        if asked >= settings["max_object_questions_per_scene"]:
            return
    if region and asked_here(db, region, place_id):
        return
    if event["kind"] == "sound":
        offer(
            db,
            observation.episode_id,
            kind="identify",
            text="What is that sound?",
            reason="An unfamiliar sensory pattern",
            observation=observation,
            proposition=dict(event_key=event["key"], modality=observation.modality, place_id=place_id),
            priority=3,
        )
        return
    offer_thing(db, observation, region, (region or {}).get("recognition"), event["key"], place_id, new_here)


def offer_thing(db, observation, region, recognition, event_key, place_id, new_here=False):
    """Put the question recognition's uncertainty calls for, if any, about one region of a view."""
    spec = thing_question(recognition, new_here=new_here)
    if not spec:
        return None
    kind, text, reason, proposition, refs, priority = spec
    episode_id = observation.episode_id
    if refs:
        # A comparison shows this thing beside the remembered one it resembles.
        observation = SimpleNamespace(
            id=observation.id,
            clock_id=observation.clock_id,
            timestamp=observation.timestamp,
            evidence_refs=list(observation.evidence_refs) + refs,
        )
    return offer(
        db,
        episode_id,
        kind=kind,
        text=text,
        reason=reason,
        observation=observation,
        proposition=dict(proposition, event_key=event_key, modality="vision", place_id=place_id),
        region=dict(region, recognition=recognition),
        priority=priority,
    )


def learn_event(db, episode, observation, event, exposure, *, ask_object=True):
    place_id = episode["location"].get("place_id")
    event_key = event["key"]
    if event.get("unnamed") and (event.get("region") or {}).get("familiarity") == "new_here":
        promote_new_region(db, place_id, event["region"])
    base = "FROM world_exposures WHERE json_extract(payload, '$.modality')=? AND id<>?"
    hit = "SUM(EXISTS(SELECT 1 FROM json_each(json_extract(world_exposures.payload, '$.events')) WHERE value=?))"
    global_hits = (
        db.execute(
            "SELECT " + hit + " " + base, (event_key, observation.modality, exposure["id"])
        ).fetchone()[0]
        or 0
    )
    count, local_hits = db.execute(
        "SELECT count(*), " + hit + " " + base + " AND json_extract(payload, '$.place_id') IS ?",
        (event_key, observation.modality, exposure["id"], place_id),
    ).fetchone()
    local_hits = local_hits or 0
    probability = (local_hits + 1) / (count + 2)
    surprising = bool(place_id and count >= 3 and global_hits >= 3 and probability <= 0.25)
    # Repeated frames extend one event episode; they do not generate independent evidence.
    recent = episode.setdefault("ongoing_events", {})
    previous = recent.get(event_key)
    if (
        previous
        and observation.timestamp - previous["last"] <= 5
        and previous["clock"] == observation.clock_id
    ):
        previous["last"] = observation.timestamp
        existing = get(db, "events", previous["id"])
        if existing:
            existing["end"] = observation.timestamp + observation.duration
            put(db, "events", existing)
        if ask_object and event.get("unnamed") and event.get("sightings") == policy.current(db)["min_sightings"]:
            # The unfamiliar thing has now persisted long enough to be worth a question.
            if (event.get("region") or {}).get("familiarity") != "fixture":
                ask_what(db, episode, observation, event, place_id)
        return
    event_id = key(exposure["id"], event_key)
    if get(db, "events", event_id):
        return
    record = dict(
        event,
        id=event_id,
        episode_id=observation.episode_id,
        observation_id=observation.id,
        source_id=observation.source_id,
        place_id=place_id,
        start=observation.timestamp,
        end=observation.timestamp + observation.duration,
        heard_at=place_id if observation.modality == "audio" else None,
        source_location=None,
        prior_frequency=probability if place_id and count else None,
        surprising=surprising,
        evidence_refs=observation.evidence_refs,
    )
    put(db, "events", record)
    recent[event_key] = dict(id=event_id, last=observation.timestamp, clock=observation.clock_id)
    exposure["events"] = list(dict.fromkeys(exposure["events"] + [event_key]))
    put(db, "exposures", exposure)
    familiarity = (event.get("region") or {}).get("familiarity")
    if event.get("unnamed") and familiarity != "fixture":  # a fixture is part of the place, not a question
        if ask_object:
            ask_what(db, episode, observation, event, place_id)
    elif surprising or (event["kind"] in ("change", "pattern") and not event.get("appearance")):
        # Things coming and going are routine; they earn a "why" only once they are unexpected here.
        offer(
            db,
            observation.episode_id,
            kind="explain",
            text=why(event),
            reason="Unexpected in this place"
            if surprising
            else "A regular pattern appeared"
            if event["kind"] == "pattern"
            else "A change attracted attention",
            observation=observation,
            # Where in the view the change was measured, so the teacher sees what is meant.
            proposition=dict(event_key=event_key, label=event["label"], place_id=place_id, box=event.get("box")),
            region=event.get("region"),
            priority=4 if surprising else 2,
        )
    if place_id and not event.get("unnamed"):
        bid = "occurrence:" + key(place_id, event_key)
        belief = get(db, "beliefs", bid)
        if not belief:
            belief = new_belief(
                db,
                subject=place_id,
                predicate="occurrence",
                value=event_key,
                source={"kind": "observation"},
                evidence=[],
                context=place_id,
                belief_id=bid,
                label=event["label"],
            )
        belief["supporting"] = list(dict.fromkeys(belief["supporting"] + [exposure["id"]]))
        belief["certainty"] = "tentative" if len(belief["supporting"]) < 3 else "repeated"
        put(db, "beliefs", belief)
    last = episode.get("last_event")
    if (
        last
        # An unnamed glimpse has a fresh key every time; it cannot be a repeatable effect.
        and not event.get("unnamed")
        and last["key"] != event_key
        and 0 < observation.timestamp - last["time"] <= 30
        and last["place_id"] == place_id
    ):
        bid = "transition:" + key(place_id, last["key"], event_key)
        belief = get(db, "beliefs", bid) or new_belief(
            db,
            subject=last["key"],
            predicate="transition",
            value=event_key,
            source={"kind": "observation"},
            evidence=[],
            context=place_id,
            belief_id=bid,
            label=event["label"],
            horizon_seconds=30,
            cause_event=last["key"],
            expected_event=event_key,
        )
        belief["supporting"] = list(dict.fromkeys(belief["supporting"] + [exposure["id"]]))
        put(db, "beliefs", belief)
        if len(belief["supporting"]) >= 3 and not belief.get("interventions"):
            # Repetition is correlation. Only doing the cause and watching for the effect tests it.
            cause = last.get("label") or last["key"]
            offer(
                db,
                observation.episode_id,
                kind="intervene",
                text=f"{event['label']} has followed {cause} {len(belief['supporting'])} times. "
                f"Could you make {cause} happen again so I can see whether {event['label']} follows?",
                reason="Repeated order is not yet evidence of cause",
                observation=observation,
                proposition=dict(belief_id=belief["id"], event_key=last["key"], place_id=place_id),
                priority=2,
                discriminator=str(belief["version"]),
            )
    if not event.get("unnamed"):
        episode["last_event"] = dict(
            key=event_key, label=event["label"], time=observation.timestamp, place_id=place_id
        )
    for belief in rows(db, "beliefs"):
        if (
            belief.get("cause_event") != event_key
            or not belief.get("expected_event")
            or belief.get("context") != place_id
            or belief["status"] != "active"
            or (belief["source"]["kind"] == "observation" and len(belief["supporting"]) < 3)
        ):
            continue
        pid = key(belief["id"], belief["version"], event_id)
        request = belief.get("intervention_request")
        intervention = bool(
            request
            and request["episode_id"] == observation.episode_id
            and request["after"] <= observation.timestamp <= request["expires"]
        )
        if intervention:
            belief.pop("intervention_request")
            put(db, "beliefs", belief)
        if not get(db, "predictions", pid):
            put(
                db,
                "predictions",
                dict(
                    id=pid,
                    episode_id=observation.episode_id,
                    clock_id=observation.clock_id,
                    belief_id=belief["id"],
                    belief_version=belief["version"],
                    event_key=belief["expected_event"],
                    label=belief.get("expected_label", belief.get("label", belief["expected_event"])),
                    modality=event_modality(belief["expected_event"]),
                    start=observation.timestamp,
                    due=observation.timestamp + belief["horizon_seconds"],
                    status="pending",
                    evidence=[observation.id],
                    intervention=intervention,
                ),
            )
