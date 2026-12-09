"""Single ordered owner of world updates. All state transitions commit atomically."""

import hashlib
import json
import re
import time
from types import SimpleNamespace

from ..spatial import image_relations
from ..store import uid
from . import (
    attention,
    executive,
    inspection,
    interpretation,
    knowledge,
    photo_attention,
    photo_feedback,
    stability,
    teaching,
)
from . import settings as policy
from .contracts import LocationEstimate, ObservationEnvelope, WorldState
from .knowledge import concept
from .learning import (
    ask_about_situation,
    asked_here,
    evaluate_predictions,
    key,
    learn_event,
    offer_thing,
    photo_focus,
    record_exposure,
    thing_question,
)
from .localization import add_prototype, anchor, locate, similarity
from .recognition import Snapshot, context_for, recognize
from .repository import WorldRepository, change_belief, get, meta, new_belief, put, rows, set_meta
from .sensing import sensory_events


class Conflict(ValueError):
    pass


def entities(db, canonical=False):
    found = [
        dict(id=r[0], kind=r[1], label=r[2], **json.loads(r[3]))
        for r in db.execute("SELECT id,kind,label,payload FROM entities")
    ]
    if not canonical:
        return found
    redirects = {
        b["subject"]: b["value"]
        for b in rows(db, "beliefs")
        if b["predicate"] == "same_as" and b["status"] == "active"
    }
    by_id = {e["id"]: e for e in found}
    for entity in found:
        destination, seen = entity["id"], set()
        while destination in redirects and destination not in seen:
            seen.add(destination)
            destination = redirects[destination]
        if destination != entity["id"] and destination in by_id:
            target = by_id[destination]
            target["examples"] = target.get("examples", []) + entity.get("examples", [])
            target.setdefault("identity_sources", []).append(entity["id"])
    return [entity for entity in found if entity["id"] not in redirects]


# Region fields derived from memory at the time (appearance matches against what was known, and the
# learner's own readings), not sensed. The same evidence sent twice may differ in these.
DERIVED = ("matches", "recognition", "familiarity", "place_region_id", "relations", "selection", "foreground_v1")


def evidence_digest(encoded):
    """Identity of an observation's evidence, for refusing an ID reused for different evidence."""
    measurements = dict(encoded.get("measurements") or {})
    if measurements.get("regions"):
        measurements["regions"] = [
            {k: v for k, v in r.items() if k not in DERIVED} for r in measurements["regions"]
        ]
    plain = dict(encoded, measurements=measurements)
    return hashlib.sha256(json.dumps(plain, sort_keys=True).encode()).hexdigest()


def clean_region(region):
    return {
        k: v for k, v in region.items() if k not in ("features", "recognition", "selection_signature", "foreground_v1")
    } if region else None


def a_or_an(label):
    name = label.strip()
    if re.match(r"(?:the|a|an)\s", name, flags=re.I):
        return name
    return ("an " if name[:1].lower() in "aeiou" else "a ") + name


def plural(word):
    return word + ("es" if word.endswith(("s", "x", "ch", "sh")) else "s")


class WorldEngine:
    def __init__(self, memory, clock=time.time, *, focused_photo_questions=False, sam_photo_questions=False):
        self.repository = WorldRepository(memory)
        self.memory = memory
        self.clock = clock
        self.focused_photo_questions = focused_photo_questions
        self.sam_photo_questions = sam_photo_questions
        self._snapshot = None
        with self.repository.transaction() as db:
            # Never assume the physical body stayed put while the brain was stopped.
            for episode in rows(db, "episodes"):
                if episode["status"] == "observing":
                    episode["restart_prior"] = episode["location"]
                    episode["location"] = LocationEstimate(
                        previous_place_id=episode["location"].get("place_id")
                    ).model_dump()
                    episode["location_votes"] = []
                    episode["status"] = "interrupted"
                    put(db, "episodes", episode)

    def create_episode(self, episode_id=None, mode="live", origin=None):
        episode_id = episode_id or uid()
        with self.repository.transaction() as db:
            existing = get(db, "episodes", episode_id)
            if existing:
                return existing
            episode = dict(
                id=episode_id,
                mode=mode,
                origin=origin,
                status="observing",
                created_at=self.clock(),
                paused=False,
                location=LocationEstimate().model_dump(),
                sensors={},
                last_times={},
                latest=None,
                # Only the body's own experience continues from where it last was; a recording
                # may come from anywhere, so the last place is no prior for it.
                restart_prior=meta(db, "last_location") if mode == "live" else None,
            )
            put(db, "episodes", episode)
            return episode

    def set_origin(self, episode_id, origin):
        with self.repository.transaction() as db:
            episode = get(db, "episodes", episode_id)
            if not episode:
                raise KeyError(episode_id)
            episode["origin"] = origin
            put(db, "episodes", episode)
            return episode

    def settings(self):
        with self.repository.transaction() as db:
            return policy.current(db)

    def configure(self, change):
        with self.repository.transaction() as db:
            return policy.update(db, change, self.clock())

    def awaiting(self, episode_id):
        with self.repository.transaction() as db:
            episode = get(db, "episodes", episode_id)
            return episode and self._awaiting(db, episode, policy.current(db))

    def _awaiting(self, db, episode, settings):
        """What an imported recording waits for before continuing: its place first, then answers."""
        mode = settings["pause_recordings_for"]
        if episode["mode"] == "live" or episode["status"] == "stopped" or episode.get("unattended"):
            return None
        if mode == "nothing":
            return None
        questions = rows(
            db,
            "questions",
            "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.status') IN ('open','active')"
            " AND NOT COALESCE(json_extract(payload, '$.deferred'), 0)",
            (episode["id"],),
        )
        if attention.current_place_question(questions, episode):
            # A view resembling a known place gets three separate looks to be recognized first.
            plausible = any(c["similarity"] >= 0.65 for c in episode["location"].get("candidates", []))
            if not plausible or len(episode.get("location_votes", [])) >= 3:
                return "location"
        if mode == "questions" and any(
            q["status"] == "active" or (q["kind"] != "locate" and policy.enabled(settings, q)) for q in questions
        ):
            return "question"
        return None

    def recognizable_entities(self, kind):
        with self.repository.transaction() as db:
            return [e for e in entities(db, canonical=True) if e["kind"] == kind]

    def _knowledge(self, db, known=None):
        """Recognition's read-only view of memory, rebuilt only when what it depends on changed."""
        stamp = (
            meta(db, "knowledge_version", 0),
            *db.execute(
                "SELECT count(*), total(length(payload)) FROM entities WHERE kind IN ('object','concept')"
            ).fetchone(),
            db.execute("SELECT count(*) FROM world_beliefs").fetchone()[0],
            db.execute("SELECT count(*) FROM world_sightings").fetchone()[0],
        )
        if not self._snapshot or self._snapshot[0] != stamp:
            self._snapshot = (stamp, Snapshot(db, known if known is not None else entities(db, canonical=True)))
        return self._snapshot[1]

    def _recognize(self, db, known, observation, place_id):
        """Interpret every region of a view with current knowledge. Recognition never writes memory;
        the result travels with the observation as the learner's hypothesis, not as evidence."""
        regions = observation.measurements.get("regions") or []
        if observation.modality != "vision" or not regions:
            return
        for region in regions:
            # Region crops are described by the same encoder as the view they were cut from.
            if region.get("features") and not region.get("encoder"):
                region["encoder"] = observation.encoder
        if not any(r.get("relations") is not None for r in regions):
            image_relations(regions)
        snapshot = self._knowledge(db, known)
        base = dict(place_id=place_id, scene=observation.features, scene_encoder=observation.encoder)
        first = [recognize(snapshot, r, base) if r.get("features") else None for r in regions]
        # Confidently recognized neighbours, and how a region sits relative to them, are context too.
        if any(f and f["decision"] == "known" for f in first):
            final = [
                recognize(snapshot, r, context_for(observation, r, regions, [f or {} for f in first], place_id))
                if r.get("features")
                else None
                for r in regions
            ]
        else:
            final = first
        for region, result in zip(regions, final):
            if result is not None:
                region["recognition"] = result

    def _reassess(self, db, episode_id, taught=False):
        """Read the views of questions not yet shown again, and ask what is still worth asking.

        After a place is established, its views get the place as context. After a teaching
        (`taught`), the other unshown questions about this recording are read with what was just
        learned: something now recognized is no longer asked about."""
        episode = get(db, "episodes", episode_id)
        place = episode["location"].get("place_id")
        if not place and not taught:
            return
        snapshot = self._knowledge(db)
        for q in rows(
            db,
            "questions",
            "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.status')='open'",
            (episode_id,),
        ):
            p = q["proposition"]
            if (
                q["kind"] not in ("identify", "compare")
                or not q.get("region")
                or q.get("shown_at") is not None
                or q.get("deferred")
                or p.get("mode") is None
                or (p.get("place_id") and not taught)
                or p.get("clock_id") not in (None, episode.get("current_clock"))
            ):
                continue
            where = p.get("place_id") or place
            observation = get(db, "observations", q["observation_ids"][0])
            region = teaching.frozen_region(q, observation)
            if not taught and asked_here(db, region, where, exclude=q["id"]):
                q.update(status="dismissed", reason="Already asked about something like this here")
                put(db, "questions", q)
                continue
            result = recognize(snapshot, region, teaching.context_of(observation, region, where))
            spec = thing_question(result, new_here=region.get("familiarity") == "new_here")
            if not spec:
                q.update(
                    status="dismissed",
                    reason="Recognized after your answer" if taught else "Recognized once I knew where this was",
                )
                put(db, "questions", q)
                continue
            kind, text, reason, proposition, refs, priority = spec
            q.update(
                kind=kind,
                text=text,
                reason=reason,
                priority=priority,
                version=q["version"] + 1,
                evidence_refs=list(dict.fromkeys([*q["evidence_refs"][:1], *refs])),
                proposition=dict(
                    {k: v for k, v in p.items() if k in ("event_key", "modality", "clock_id", "timestamp")},
                    **proposition,
                    place_id=where,
                ),
            )
            q["region"] = dict(q["region"], recognition=result)
            put(db, "questions", q)
        if taught:
            return
        # Things the view showed that were taken as familiar before the place was known: read again
        # with the place, since where something is can make a confident guess worth checking.
        latest = get(db, "observations", episode.get("latest_vision") or "")
        if not latest or latest.get("clock_id") != episode.get("current_clock") or latest.get("quality", 1) < 0.5:
            return
        regions = latest["measurements"].get("regions") or []
        if not regions or episode.get("current_clock") in episode.get("depictions", []):
            return
        asked = {
            (q.get("region") or {}).get("id")
            for q in rows(db, "questions", "json_extract(payload, '$.episode_id')=?", (episode_id,))
            if latest["id"] in q["observation_ids"]
        }
        view = SimpleNamespace(**{k: latest[k] for k in ("id", "episode_id", "clock_id", "timestamp", "evidence_refs",
                                                         "features", "encoder")})
        targets = self._photo_targets(latest["measurements"])
        for region in regions:
            if targets is not None and region.get("id") not in targets:
                continue
            earlier = region.get("recognition") or {}
            if region.get("id") in asked or earlier.get("decision") != "known" or not region.get("features"):
                continue
            region = dict(region, encoder=region.get("encoder") or latest["encoder"])
            result = recognize(snapshot, region, teaching.context_of(latest, region, place))
            if result["decision"] != "known" and not asked_here(db, region, place):
                offer_thing(db, view, region, result, "region:" + region["id"], place)

    def _photo_targets(self, measurements):
        if not measurements.get("still"):
            return None
        if measurements.get("photo_attention"):
            return set()  # The inventory gets one separate automatic selection.
        regions = measurements.get("regions") or []
        if self.sam_photo_questions:
            marked = {r["id"]: (r.get("selection") or {}).get("question_subject") for r in regions}
            if any(value is not None for value in marked.values()):
                return {region_id for region_id, eligible in marked.items() if eligible}
        inventory = measurements.get("photo_inventory")
        if inventory:
            regions = regions[:3]
        if self.focused_photo_questions:
            focused, target = photo_focus(regions)
            if focused:
                return {target} if target is not None else set()
        return {r["id"] for r in regions} if inventory else None

    def recognition_of(self, question_id):
        """How the learner would read a question's frozen view now, with what it has learned since."""
        with self.repository.transaction() as db:
            question = get(db, "questions", question_id)
            if not question or not question.get("region"):
                raise KeyError(question_id)
            observation = get(db, "observations", question["observation_ids"][0])
            region = teaching.frozen_region(question, observation)
            snapshot = self._knowledge(db)
            return recognize(
                snapshot,
                region,
                teaching.context_of(observation, region, question["proposition"].get("place_id")),
            )

    def observation(self, observation_id):
        with self.repository.transaction() as db:
            return get(db, "observations", observation_id)

    def explicit_question(self, episode_id, question):
        from .contracts import Question

        with self.repository.transaction() as db:
            episode = get(db, "episodes", episode_id)
            observation = get(db, "observations", episode.get("latest_vision") or episode["latest"])
            for existing in rows(db, "questions"):
                if existing["status"] == "active":
                    existing.update(status="open", deferred=True)
                    put(db, "questions", existing)
            place = episode["location"].get("place_id")
            region = dict(question["region"])
            # What the learner makes of the thing pointed at decides how it asks: confirm, choose or name.
            region["recognition"] = recognize(
                self._knowledge(db),
                region,
                dict(place_id=place, scene=observation["features"], scene_encoder=observation["encoder"]),
            )
            kind, text, _, proposition, refs, _ = thing_question(region["recognition"], pointed=True)
            record = Question(
                id=question["id"],
                episode_id=episode_id,
                kind=kind,
                text=text,
                reason="You directed my attention here",
                evidence_refs=[question["frame"], region["asset"], *refs],
                observation_ids=[observation["id"]],
                region=region,
                proposition=dict(
                    proposition,
                    place_id=place,
                    event_key="region:" + region["id"],
                    modality="vision",
                ),
                status="active",
                created_at=self.clock(),
                shown_at=self.clock(),
                priority=10,
                fingerprint="direct:" + question["id"],
            ).model_dump()
            put(db, "questions", record)

    def withdraw_question(self, question_id, reason):
        with self.repository.transaction() as db:
            record = get(db, "questions", question_id)
            if record:
                record.update(status="dismissed", reason=reason)
                put(db, "questions", record)

    def question(self, question_id):
        with self.repository.transaction() as db:
            return get(db, "questions", question_id)

    def knowledge(self, episode_id=None):
        """What the learner has been taught, in the teacher's words, for review and correction."""
        with self.repository.transaction() as db:
            recap = [
                dict(
                    question=json.loads(question)["text"],
                    kind=json.loads(question)["kind"],
                    answer=json.loads(teaching)["text"],
                    response=json.loads(teaching)["reply"]["response"],
                )
                for teaching, question in db.execute(
                    "SELECT t.payload, q.payload FROM world_teachings t JOIN world_questions q"
                    " ON q.id = json_extract(t.payload, '$.question_id')"
                    " WHERE json_extract(q.payload, '$.episode_id')=? ORDER BY t.rowid",
                    (episode_id,),
                )
            ] if episode_id else []
            found = entities(db)
            beliefs = [b for b in rows(db, "beliefs") if b["status"] != "retracted"]
            names = {e["id"]: e["label"] for e in found}

            def picture(entity):
                return next(
                    (
                        e["asset"]
                        for e in reversed(entity.get("examples", []))
                        if (e.get("asset") or "").endswith((".jpg", ".png"))
                    ),
                    None,
                )

            def kinds_of(label):
                own = concept(label)[0]
                return [
                    names.get(b["value"], b["value"])
                    for b in beliefs
                    if b["predicate"] == "kind_of" and b["subject"] == own
                ]

            def grouped(kind):
                groups = {}
                for entity in found:
                    if entity["kind"] != kind:
                        continue
                    group = groups.setdefault(
                        entity["label"].casefold(),
                        dict(label=entity["label"], ids=[], picture=None, kinds=kinds_of(entity["label"])),
                    )
                    group["ids"].append(entity["id"])
                    group["picture"] = group["picture"] or picture(entity)
                return list(groups.values())

            snapshot = self._knowledge(db)
            place_kinds = inspection.places(snapshot)
            places = [
                dict(
                    id=e["id"],
                    label=e["label"],
                    realm=e.get("realm"),
                    picture=picture(e),
                    views=sum(not x.get("excluded") for x in e.get("examples", [])),
                    **place_kinds.get(e["id"], dict(kinds=[], part_of=[])),
                )
                for e in found
                if e["kind"] == "place"
            ]
            categories = inspection.categories(db, snapshot)
            kinds = [
                dict(
                    id=b["id"],
                    kind=names.get(b["subject"], b["subject"]),
                    of=names.get(b["value"], b["value"]),
                    status=b["status"],
                    version=b["version"],
                )
                for b in beliefs
                if b["predicate"] == "kind_of"
            ]
            differences = [
                dict(
                    id=b["id"],
                    kind=names.get(b["subject"], b["subject"]),
                    other=b.get("other_label"),
                    shared_kind=b.get("shared_kind"),
                    statement=b["value"],
                    status=b["status"],
                    version=b["version"],
                )
                for b in beliefs
                if b["predicate"] == "differs_from"
            ]
            events = {e["key"]: e["label"] for e in rows(db, "events")}
            explanations = [
                dict(
                    id=b["id"],
                    about=events.get(b["subject"], names.get(b["subject"], b["subject"])),
                    statement=b["value"],
                    place=names.get(b.get("context")),
                    expects=b.get("expected_label"),
                    status=b["status"],
                    version=b["version"],
                )
                for b in beliefs
                if b["predicate"] == "explanation"
            ]
            counts = {
                kind: db.execute(f"SELECT count(*) FROM world_{kind}").fetchone()[0]
                for kind in ("teachings", "episodes", "predictions")
            }
            recordings = db.execute(
                "SELECT count(*) FROM world_episodes WHERE json_extract(payload, '$.mode')='recall'"
            ).fetchone()[0]
            return dict(
                recap=recap,
                places=places,
                things=grouped("object"),
                sounds=grouped("sound"),
                categories=categories,
                interpretations=interpretation.pending(db, episode_id),
                kinds=kinds,
                differences=differences,
                explanations=explanations,
                progress=dict(
                    answers=counts["teachings"],
                    episodes=counts["episodes"],
                    recordings=recordings,
                    places=len(places),
                    things=len(grouped("object")) + len(grouped("sound")),
                    kinds=len(kinds),
                    explanations=len(explanations),
                    expectations=counts["predictions"],
                    categories=len(categories),
                    corrections=sum(len(c["corrections"]) for c in categories),
                ),
            )

    def refine_question(self, question, *, expected_version=None):
        with self.repository.transaction() as db:
            record = get(db, "questions", question["id"])
            if record:
                if expected_version is not None and (
                    record["version"] != expected_version or record["status"] not in ("open", "active")
                ):
                    raise Conflict("Question changed; review current evidence")
                # The first automatic outline is kept, so a teacher can always return to it.
                record.setdefault("original_region", record.get("region"))
                photo_feedback.update_target(record, question)
                record["region"] = question["region"]
                if expected_version is not None and record["kind"] in ("identify", "compare"):
                    observation = get(db, "observations", record["observation_ids"][0])
                    region, previous = record["region"], record["proposition"]
                    result = recognize(
                        self._knowledge(db), region,
                        teaching.context_of(observation, region, previous.get("place_id")),
                    )
                    kind, text, _, proposition, refs, _ = thing_question(result, pointed=True)
                    region["recognition"] = result
                    # A new target must never inherit the old target's answer choices or counterexample.
                    record.update(
                        kind=kind, text=text, reason="You corrected what I was looking at",
                        proposition=dict(
                            {k: v for k, v in previous.items() if k in ("clock_id", "timestamp", "place_id", "modality")},
                            **proposition, event_key="region:" + region["id"],
                        ),
                        evidence_refs=list(dict.fromkeys([
                            *(observation["evidence_refs"] or record["evidence_refs"][:1]), *refs,
                        ])),
                    )
                record["version"] += 1
                record["evidence_refs"] = list(
                    dict.fromkeys(record["evidence_refs"] + [question["region"]["asset"]])
                )
                record["touched_at"] = self.clock()
                put(db, "questions", record)
                return record

    def photo_preferences(self, source_id):
        with self.repository.transaction() as db:
            return [item for item in meta(db, photo_feedback.KEY, []) if item["source_id"] != source_id]

    def sync_legacy(self):
        with self.repository.transaction() as db:
            self.repository.import_legacy(db)

    def set_place(self, episode_id, place_id, label):
        with self.repository.transaction() as db:
            episode = get(db, "episodes", episode_id)
            if not episode:
                raise KeyError(episode_id)
            episode["location"] = (
                LocationEstimate(place_id=place_id, label=label, certainty="taught").model_dump()
                if place_id
                else LocationEstimate().model_dump()
            )
            episode["location_votes"] = []
            episode["ongoing_events"] = {}
            episode.pop("continuity", None)
            episode["anchor_pending"] = bool(place_id)
            put(db, "episodes", episode)
            self.repository.import_legacy(db)

    def system_output(self, duration_seconds):
        """Mark speaker output across live capture clocks, including another open review client."""
        with self.repository.transaction() as db:
            for episode in rows(db, "episodes"):
                if episode["mode"] != "live" or episode["status"] != "observing":
                    continue
                for sensor in episode["sensors"].values():
                    if sensor["modality"] != "audio":
                        continue
                    elapsed = self.clock() - sensor.get("received_at", self.clock())
                    if elapsed > 10:
                        continue
                    start = max(0, sensor["timestamp"] + elapsed - 2)
                    end = start + duration_seconds + 4
                    put(
                        db,
                        "playback",
                        dict(
                            id=uid(),
                            episode_id=episode["id"],
                            clock_id=sensor["clock_id"],
                            start=start,
                            end=end,
                            source_id=None,
                            kind="system_output",
                        ),
                    )

    def playback(self, episode_id, clock_id, start, end, source_id=None):
        if end < start or end - start > 300:
            raise ValueError("Playback interval must be ordered and at most five minutes")
        with self.repository.transaction() as db:
            if not get(db, "episodes", episode_id):
                raise KeyError(episode_id)
            put(
                db,
                "playback",
                dict(
                    id=key(episode_id, clock_id, start, end),
                    episode_id=episode_id,
                    clock_id=clock_id,
                    start=start,
                    end=end,
                    source_id=source_id,
                ),
            )

    def observe(self, observation: ObservationEnvelope, retain_evidence=None):
        observation = observation.model_copy(deep=True)
        with self.repository.transaction() as db:
            episode = get(db, "episodes", observation.episode_id)
            if not episode:
                raise KeyError(observation.episode_id)
            old = get(db, "observations", observation.id)
            encoded = observation.model_dump()
            input_digest = evidence_digest(encoded)
            if old:
                if old.get("input_digest") != input_digest:
                    raise Conflict("An observation ID cannot be reused for different evidence")
                return False
            source_key = key(
                observation.source_id, observation.sensor_id, observation.timestamp, observation.modality
            )
            if db.execute("SELECT 1 FROM world_receipts WHERE source_key=?", (source_key,)).fetchone():
                return False
            db.execute("INSERT INTO world_receipts VALUES (?,?)", (source_key, observation.id))
            excluded = observation.origin != "sensor" or observation.quality < 0.2
            if observation.modality == "vision" and observation.origin == "sensor":
                # Arrival is tracked even for unusable frames: a dark view is not a lost camera.
                episode["vision_arrived_at"] = self.clock()
            if observation.modality == "audio":
                excluded = excluded or any(
                    p["episode_id"] == observation.episode_id
                    and p["clock_id"] == observation.clock_id
                    and (p["source_id"] is None or p["source_id"] == observation.source_id)
                    and observation.timestamp < p["end"]
                    and observation.timestamp + observation.duration > p["start"]
                    for p in rows(db, "playback")
                )
            encoded.update(
                input_digest=input_digest,
                learner_id=meta(db, "learner_id"),
                received_at=self.clock(),
                excluded=excluded,
            )
            put(db, "observations", encoded)
            sensor_key = observation.clock_id + ":" + observation.sensor_id
            if observation.timestamp < episode["last_times"].get(sensor_key, -1):
                # Preserve late evidence; learning requires a deliberate ordered replay, not time travel.
                episode["late_observations"] = episode.get("late_observations", 0) + 1
                put(db, "episodes", episode)
                return True
            episode["last_times"][sensor_key] = observation.timestamp
            if excluded:
                put(db, "episodes", episode)
                return True
            if episode.get("current_clock") != observation.clock_id:
                cut = episode.get("current_clock") is not None and episode["mode"] != "live"
                episode.update(
                    current_clock=observation.clock_id, visual={}, ongoing_events={}, location_votes=[]
                )
                for transient in ("last_event", "continuity", "recent_views", "region_tracks"):
                    episode.pop(transient, None)
                if cut:
                    self._scene_cut(db, episode, observation)
            if (
                observation.tracking_frame_id
                and episode.get("tracking_frame_id") != observation.tracking_frame_id
            ):
                episode.update(tracking_frame_id=observation.tracking_frame_id, visual={}, missing_objects={})
            set_meta(db, "now", self.clock())
            episode.update(
                status="stopped" if episode["status"] == "stopped" else "observing", latest=observation.id
            )
            if observation.modality == "vision":
                episode["latest_vision"] = observation.id
            episode["sensors"][observation.sensor_id] = dict(
                modality=observation.modality,
                received_at=self.clock(),
                timestamp=observation.timestamp,
                clock_id=observation.clock_id,
                quality=observation.quality,
            )
            known = entities(db, canonical=True)
            previous_place = episode["location"].get("place_id")
            landmarks = []
            for region in observation.measurements.get("regions", []):
                best = next(iter(region.get("matches") or []), None)
                if best and best["appearance"] >= 0.9:
                    entity = next((e for e in known if e["id"] == best["id"]), None)
                    if entity:
                        landmarks.extend(
                            set(e["place_id"] for e in entity.get("examples", []) if e.get("place_id"))
                        )
            observation.measurements["landmark_places"] = landmarks
            # A stretch the teacher called "not a real place" (a title card) teaches no place.
            depicted = observation.clock_id in episode.get("depictions", [])
            if not depicted:
                episode["location"] = locate(
                    episode,
                    observation,
                    [
                        e
                        for e in known
                        if e["kind"] == "place"
                        # The body's own surroundings are not compared with places seen only in media.
                        and not (episode["mode"] == "live" and e.get("realm") == "elsewhere")
                    ],
                    [b for b in rows(db, "beliefs") if b["predicate"] == "place_transition"],
                )
            place = episode["location"].get("place_id")
            if place != previous_place:
                if place:
                    put(db, "episodes", episode)
                    self._reassess(db, observation.episode_id)
                episode["location_epoch"] = episode.get("location_epoch", 0) + 1
                episode["ongoing_events"] = {}
                episode.pop("last_event", None)
                if previous_place and place:
                    bid = "place-transition:" + key(previous_place, place)
                    belief = get(db, "beliefs", bid) or new_belief(
                        db,
                        subject=previous_place,
                        predicate="place_transition",
                        value=place,
                        source={"kind": "observation"},
                        evidence=[],
                        belief_id=bid,
                    )
                    belief["supporting"] = list(dict.fromkeys(belief["supporting"] + [observation.source_id]))
                    put(db, "beliefs", belief)
            # Only a view is a view: sounds heard in a place are not stored as its appearance.
            learned_view = (
                place
                and observation.modality == "vision"
                and self._remember_view(db, place, observation, episode["location"])
            )
            if place:
                if episode["mode"] == "live":
                    # Where the body last was; a recording from elsewhere says nothing about that.
                    set_meta(db, "last_location", episode["location"])
            # Asked at once, so nothing else is asked first; a recognition before the teacher answers
            # simply saves it for later (and a recording does not pause for it meanwhile).
            elif observation.modality == "vision" and not depicted and observation.quality >= 0.5:
                candidates = episode["location"]["candidates"]
                proposition = dict(
                    place_id=None, candidates=candidates, epoch=episode.get("location_epoch", 0)
                )
                if candidates and candidates[0]["similarity"] >= 0.8:
                    proposition.update(entity_id=candidates[0]["id"], label=candidates[0]["label"])
                recording = episode["mode"] != "live"
                title = "Where was this recorded?" if recording else "Where am I? You can show me while I keep observing."
                reason = (
                    "A new scene: I establish where we are before anything else"
                    if recording and episode.get("location_epoch")
                    else "Location changes what I expect"
                )
                if proposition.get("label"):
                    title = f"Is this {proposition['label']}?"
                elif observation.measurements.get("regions"):
                    snapshot = self._knowledge(db, known)
                    scene = snapshot.scene_profiles.suggest(snapshot, observation, recognize)
                    if scene:
                        proposition.update(scene_kind=scene, label=scene["label"])
                        title = f"Does this look like {scene['phrase']}?"
                        a, b = scene["objects"]
                        arrangement = f"{a} {scene['relation']} {b}" if scene["relation"] else f"{a} and {b} together"
                        reason = f"You showed me {arrangement} in {scene['places']} places of this kind"
                attention.offer(
                    db,
                    observation.episode_id,
                    kind="locate",
                    text=title,
                    reason=reason,
                    observation=observation,
                    proposition=proposition,
                    priority=3,
                    discriminator=str(episode.get("location_epoch", 0)),
                )
            self._recognize(db, known, observation, place)
            if observation.measurements.get("regions"):
                # What the learner thought it saw is kept with the view, marked as its hypothesis.
                encoded["measurements"]["regions"] = observation.measurements["regions"]
                put(db, "observations", encoded)
            stability.annotate(db, episode, observation, episode["location"])
            detected = sensory_events(observation, episode, known)
            evaluate_predictions(db, observation, detected)
            exposure = record_exposure(db, observation, place)
            targets = self._photo_targets(observation.measurements)
            for event in detected:
                ask_object = targets is None or (event.get("region") or {}).get("id") in targets
                learn_event(db, episode, observation, event, exposure, ask_object=ask_object)
            if (
                observation.measurements.get("still")
                and observation.measurements.get("photo_attention")
                and observation.modality == "vision"
                and observation.quality >= 0.5
                and not depicted
                and policy.current(db)["max_object_questions_per_scene"] > 0
            ):
                region = photo_attention.choose(
                    db, observation.measurements.get("regions", []), place,
                    ranked_only=observation.measurements["photo_attention"] == "ranked",
                )
                if region:
                    offer_thing(db, observation, region, region.get("recognition"), "region:" + region["id"], place)
            if (
                observation.modality == "vision"
                and observation.quality >= 0.5
                and not depicted
                and observation.measurements.get("regions")
            ):
                ask_about_situation(db, observation, place, self._knowledge(db, known))
            if retain_evidence:
                questions = rows(
                    db, "questions", "json_extract(payload, '$.episode_id')=?", (observation.episode_id,)
                )
                owned = [q for q in questions if observation.id in q["observation_ids"]]
                event_evidence = rows(
                    db, "events", "json_extract(payload, '$.observation_id')=?", (observation.id,)
                )
                periodic = observation.timestamp - episode.get("retained_at", -1e12) >= 5
                keep = bool(owned or event_evidence or periodic or learned_view)
                refs = list(observation.evidence_refs) if keep else []
                for q in owned:
                    if q.get("region"):
                        refs.append(q["region"]["asset"])
                for event in event_evidence:
                    if event.get("region"):
                        refs.append(event["region"]["asset"])
                if keep:
                    episode["retained_at"] = observation.timestamp
                    geometry = observation.measurements.get("geometry")
                    if geometry and geometry.get("depth"):
                        refs.append(geometry["depth"])
                retain_evidence(list(dict.fromkeys(refs)))
                encoded["evidence_refs"] = observation.evidence_refs if keep else []
                # The recording and source timestamp remain the authoritative reference for other samples.
                encoded["recording_reference"] = dict(
                    source_id=observation.source_id, timestamp=observation.timestamp
                )
                put(db, "observations", encoded)
            put(db, "episodes", episode)
            attention.schedule(db, observation.episode_id, self.clock())
        return True

    def _scene_cut(self, db, episode, observation):
        """An edit in a recording: what follows may be anywhere, so its place is established again.

        Each scene of an imported recording has its own clock; a new clock there is a cut, not a
        movement of the body. The teacher can say a recording stays in one place.
        """
        for prediction in rows(
            db,
            "predictions",
            "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.status')='pending'",
            (episode["id"],),
        ):
            if prediction["clock_id"] != observation.clock_id:
                # The scene ended before its expectation came due: unobserved, not contradicted.
                prediction.update(status="unobserved", coverage=0)
                put(db, "predictions", prediction)
        location = episode["location"]
        episode["location_epoch"] = episode.get("location_epoch", 0) + 1
        if location.get("place_id") and episode.get("same_place_for") == observation.source_id:
            episode["anchor_pending"] = True  # continuity restarts from the new scene's first view
            return
        episode["location"] = LocationEstimate(
            previous_place_id=location.get("place_id") or location.get("previous_place_id")
        ).model_dump()

    def _remember_view(self, db, place_id, observation, estimate):
        """Store a new appearance of a held place on its own record, with the observation as provenance."""
        row = db.execute(
            "SELECT label, payload FROM entities WHERE id=? AND kind='place'", (place_id,)
        ).fetchone()
        if not row:
            return None
        place = dict(id=place_id, label=row[0], **json.loads(row[1]))
        prototype = add_prototype(place, observation, estimate)
        if prototype:
            prototype.update(
                asset=next(iter(observation.evidence_refs), None),
                sensor_id=observation.sensor_id,
                tracking_frame_id=observation.tracking_frame_id,
                timestamp=observation.timestamp,
            )
            payload = {k: v for k, v in place.items() if k not in ("id", "label")}
            db.execute("UPDATE entities SET payload=? WHERE id=?", (json.dumps(payload), place_id))
        return prototype

    def _exclude_views(self, db, question, reply):
        """A rejected place guess stops trusting the learned view that suggested it; the view stays stored."""
        for candidate in question["proposition"].get("candidates", [])[:1]:
            if candidate.get("example_source") != "experience" or not candidate.get("example_observation_id"):
                continue
            row = db.execute("SELECT payload FROM entities WHERE id=?", (candidate["id"],)).fetchone()
            if not row:
                continue
            payload = json.loads(row[0])
            for example in payload.get("examples", []):
                if example.get("observation_id") == candidate["example_observation_id"]:
                    example.update(excluded=True, excluded_by=reply.id)
            db.execute("UPDATE entities SET payload=? WHERE id=?", (json.dumps(payload), candidate["id"]))

    def _name(self, db, question, reply, observation):
        kind = (
            "place"
            if question["kind"] == "locate"
            else "sound"
            if observation["modality"] == "audio"
            else "object"
        )
        if kind == "object":
            result = teaching.teach_thing(db, question, reply, observation, self._knowledge(db))
            if not result.get("needs_clarification"):
                self._offer_comparison(db, question, observation, result["entity_id"], result["label"], kind)
            return result
        text = reply.text.strip()
        proposed = question["proposition"].get("label")
        if reply.response == "same_kind" and not question["proposition"].get("entity_id"):
            raise ValueError("'Another one' needs something I proposed")
        label = reply.label or (proposed if reply.response in ("yes", "same_kind") else None)
        label = label or re.sub(
            r"^(?:(?:that is|this is|it is|that's|it's|we are in|we're in|a|an)\s+)+", "", text, flags=re.I
        ).rstrip(".")
        if not label or len(label) > 200:
            raise ValueError("Give a short name, or select a name from your answer")
        existing = entities(db)
        entity_id = reply.entity_id or (
            question["proposition"].get("entity_id") if reply.response == "yes" else None
        )
        if reply.response == "yes" and question["proposition"].get("scene_kind") and not entity_id:
            entity_id = "new"  # confirmation names a new place of this kind, never an existing identity
        if reply.response == "same_kind":
            # Another individual of the proposed kind: never merged with the one it resembles.
            entity_id = "new"
        named = [e for e in existing if e["kind"] == kind and e["label"].casefold() == label.casefold()]
        if named and not entity_id:
            # A duplicate name is not identity evidence. Return choices without committing the reply.
            return dict(
                needs_clarification=True, matches=[{k: e[k] for k in ("id", "label", "kind")} for e in named]
            )
        entity = next((e for e in existing if e["id"] == entity_id and e["kind"] == kind), None)
        if entity_id and not entity:
            if entity_id != "new":
                raise ValueError("Choose an existing entity of the same kind")
            entity_id = None
        entity_id = entity_id or uid()
        evidence = dict(
            question.get("region") or {},
            features=(question.get("region") or {}).get("features", observation["features"]),
            encoder=(question.get("region") or {}).get("encoder", observation["encoder"]),
            asset=(question.get("region") or {}).get("asset") or next(iter(question["evidence_refs"]), None),
            observation_id=observation["id"],
            sensor_id=observation["sensor_id"],
            projection=observation["measurements"].get("projection", "unknown"),
            place_id=question["proposition"].get("place_id"),
        )
        row = db.execute("SELECT payload FROM entities WHERE id=?", (entity_id,)).fetchone()
        payload = json.loads(row[0]) if row else {}
        examples = payload.setdefault("examples", [])
        if not any(e.get("observation_id") == observation["id"] for e in examples):
            examples.append(evidence)
        episode = get(db, "episodes", question["episode_id"])
        if kind == "place" and episode.get("origin") and "realm" not in payload:
            # Places seen only in recordings from elsewhere are not where the body can be.
            payload["realm"] = "own" if episode["origin"] == "own" else "elsewhere"
        db.execute(
            "INSERT INTO entities VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET label=excluded.label,payload=excluded.payload",
            (entity_id, kind, label, json.dumps(payload)),
        )
        # Naming the same thing the same way again supports the existing belief.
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
            belief["supporting"] = list(dict.fromkeys(belief["supporting"] + [reply.id, observation["id"]]))
        else:
            belief = new_belief(
                db,
                subject=entity_id,
                predicate="named",
                value=label,
                source={"kind": "human", "id": reply.teacher_id},
                evidence=[reply.id, observation["id"]],
            )
        belief["certainty"] = "taught"
        put(db, "beliefs", belief)
        # The name is a category ("kitchen"); two places or sounds named alike share it, not an identity.
        knowledge.instance_of(db, entity_id, label, reply, [reply.id, observation["id"]], kind)
        if reply.response == "same_kind" and proposed and proposed.casefold() != label.casefold():
            self._kind_of(db, label, proposed, reply)
        if kind == "place":
            if reply.kind:
                # A taught kind of place: "Grandma's kitchen" is a kitchen.
                teaching.ensure_place_kind(db, entity_id, reply.kind, reply)
            if reply.part_of:
                # Places nest as the teacher describes them (a room of a building, a corner of a room).
                teaching.place_part_of(db, entity_id, reply.part_of, reply)
            stability.record_visit(db, entity_id, question["episode_id"])
            if reply.applies_to == "recording":
                # Later scene cuts in this recording keep this place instead of asking again.
                episode["same_place_for"] = observation["source_id"]
                put(db, "episodes", episode)
            latest = get(db, "observations", episode.get("latest_vision") or episode.get("latest"))
            if latest and (
                latest["id"] == observation["id"]
                or (
                    latest["clock_id"] == observation["clock_id"]
                    and 0 <= latest["timestamp"] - observation["timestamp"] <= 5
                    and latest["tracking_frame_id"] == observation["tracking_frame_id"]
                    and latest["encoder"] == observation["encoder"]
                    and similarity(latest["features"], observation["features"]) >= 0.88
                )
            ):
                episode["location"] = LocationEstimate(
                    place_id=entity_id, label=label, certainty="taught", evidence_ids=[reply.id]
                ).model_dump()
                episode["location_votes"] = []
                episode["ongoing_events"] = {}
                # Continuity starts from the view the teacher named, not whatever arrives next.
                view = SimpleNamespace(**latest)
                anchor(episode, view, entity_id)
                episode["recent_views"] = [dict(features=view.features, encoder=view.encoder)]
                put(db, "episodes", episode)
        else:
            self._offer_comparison(db, question, observation, entity_id, label, kind)
        return dict(entity_id=entity_id, belief_id=belief["id"], label=label, needs_clarification=False)

    def _concept(self, db, label):
        """A kind named by a teacher. The same words name the same kind; a teacher can revise it."""
        return knowledge.ensure_concept(db, label)

    def _kind_of(self, db, label, kind_label, reply):
        """The teacher's statement that one named kind is a kind of another."""
        return knowledge.kind_of(db, label, kind_label, reply)

    def _withdraw_overlapping(self, db, answered):
        """Other questions about mostly the same part of the same frame are not asked; nothing is
        learned from them, they are simply covered by the teacher's answer."""
        box = (answered.get("region") or {}).get("bbox")
        if answered["kind"] != "identify" or not box:
            return

        def overlap(a, b):
            w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
            h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
            return w * h / max(min(a[2] * a[3], b[2] * b[3]), 1e-9)

        for q in rows(
            db,
            "questions",
            "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.status')='open'",
            (answered["episode_id"],),
        ):
            if (
                q["kind"] == "identify"
                and q["observation_ids"] == answered["observation_ids"]
                and q.get("region")
                and overlap(q["region"]["bbox"], box) >= 0.5
            ):
                q.update(status="dismissed", reason="Covered by your answer about the same area")
                put(db, "questions", q)

    def _depiction(self, db, question, observation):
        """The teacher says a scene of a recording shows no physical place (a title card or graphic).

        That scene still yields observations, but no place views, place questions or place context.
        """
        episode = get(db, "episodes", question["episode_id"])
        if episode["mode"] == "live":
            raise ValueError("Live capture is always somewhere; name the place or answer 'Not sure'")
        clock = observation["clock_id"]
        depictions = episode.setdefault("depictions", [])
        if clock not in depictions:
            depictions.append(clock)
        if episode.get("current_clock") == clock:
            location = episode["location"]
            episode["location"] = LocationEstimate(
                label="Not a real place",
                certainty="not_a_place",
                previous_place_id=location.get("place_id") or location.get("previous_place_id"),
            ).model_dump()
            episode["location_votes"] = []
            episode.pop("continuity", None)
        put(db, "episodes", episode)
        return clock

    def _compare(self, db, question, reply):
        """Whether two named kinds share a broader kind, and in the teacher's words how they differ."""
        proposition = question["proposition"]
        result = {}
        kind_label = reply.kind or proposition["kind_label"]
        if reply.response in ("yes", "same_kind") or (reply.response == "answer" and reply.kind):
            beliefs = [self._kind_of(db, label, kind_label, reply) for label in (
                proposition["label"], proposition["other_label"]
            )]
            result["kind_of"] = [b["id"] for b in beliefs if b]
        statement = reply.text.strip()
        if statement and statement.casefold().rstrip(".!") not in ("yes", "no"):
            belief = new_belief(
                db,
                subject=self._concept(db, proposition["label"]),
                predicate="differs_from",
                value=statement,
                source={"kind": "human", "id": reply.teacher_id},
                evidence=[reply.id],
                other=self._concept(db, proposition["other_label"]),
                other_label=proposition["other_label"],
                shared_kind=kind_label if result.get("kind_of") else None,
            )
            belief["certainty"] = "taught"
            put(db, "beliefs", belief)
            result["difference"] = belief["id"]
        return result

    def _offer_comparison(self, db, question, observation, entity_id, label, kind):
        """Two different names sharing their last word ("analog clock", "digital clock") suggest two
        kinds of one thing. The learner asks rather than assumes; the shared word is the teacher's own."""

        def head(name):
            words = re.findall(r"[\w'-]+", name.casefold())
            return words[-1] if words else ""

        def same(a, b):
            return a == b or a + "s" == b or b + "s" == a

        mine = head(label)
        for other in reversed(entities(db)):
            if (
                other["kind"] != kind
                or other["id"] == entity_id
                or other["label"].casefold() == label.casefold()
                or not mine
                or not same(head(other["label"]), mine)
            ):
                continue
            shared = re.findall(r"[\w'-]+", label)[-1]
            pair = sorted([concept(label)[0], concept(other["label"])[0]])
            kinds = {
                (b["subject"], b["value"])
                for b in rows(db, "beliefs", "json_extract(payload, '$.predicate')='kind_of'")
                if b["status"] == "active"
            }
            if (pair[0], pair[1]) in kinds or (pair[1], pair[0]) in kinds:
                continue  # one is already taught as a kind of the other
            settled = all((member, concept(shared)[0]) in kinds for member in pair)
            mine_asset = (question.get("region") or {}).get("asset") or next(
                iter(question["evidence_refs"]), None
            )
            theirs = next((e.get("asset") for e in reversed(other.get("examples", [])) if e.get("asset")), None)
            evidence = SimpleNamespace(
                id=observation["id"],
                clock_id=observation["clock_id"],
                timestamp=observation["timestamp"],
                evidence_refs=[ref for ref in (mine_asset, theirs) if ref],
            )
            attention.offer(
                db,
                question["episode_id"],
                kind="compare",
                text=f"Both are {plural(shared)}. What makes {a_or_an(label)} different from "
                f"{a_or_an(other['label'])}?"
                if settled
                else f"You named {a_or_an(label)} and {a_or_an(other['label'])}. "
                f"Are both kinds of {shared}? What makes them different?",
                reason="Different things can share a kind; I ask instead of assuming",
                observation=evidence,
                proposition=dict(
                    entity_id=entity_id,
                    label=label,
                    other_entity_id=other["id"],
                    other_label=other["label"],
                    kind_label=shared,
                    place_id=question["proposition"].get("place_id"),
                ),
                priority=2,
                discriminator=":".join(pair),
                once=True,
            )
            return

    def answer(self, question_id, reply):
        original_reply = reply.model_dump()
        with self.repository.transaction() as db:
            old = get(db, "teachings", reply.id)
            if old:
                if old.get("reply") != original_reply or old.get("question_id") != question_id:
                    raise Conflict("Reply ID already belongs to a different answer")
                return old["result"]
            q = get(db, "questions", question_id)
            if not q:
                raise KeyError(question_id)
            if q["version"] != reply.question_version or q["status"] == "answered":
                raise Conflict(
                    "Review the current question; this proposition has already changed or been answered"
                )
            if reply.response == "answer":
                short = reply.text.strip().lower().rstrip(".!?")
                meanings = {
                    "yes": "yes",
                    "no": "no",
                    "i don't know": "unknown",
                    "i don’t know": "unknown",
                    "not sure": "unknown",
                    "later": "later",
                    "not important": "dismiss",
                }
                if short in meanings:
                    reply = reply.model_copy(update={"response": meanings[short]})
            # "No, that's a hole punch" typed in reply to a proposal is an explicit no with a name.
            reply, reading = interpretation.direct_answer(q, reply)
            if reply.response == "not_a_place" and q["kind"] != "locate":
                raise ValueError("Only a place question can be answered with 'not a real place'")
            if reply.response == "same_kind" and q["kind"] not in ("locate", "identify"):
                raise ValueError("'Another one of the same kind' answers a question about a thing")
            observation = get(db, "observations", q["observation_ids"][0])
            result = dict(saved=True)
            p = q["proposition"]
            thing = q["kind"] in ("identify", "compare") and observation["modality"] != "audio"
            # Any reply shows the teacher is present; the next question need not wait a full minute.
            set_meta(db, "last_answered", self.clock())
            if q["kind"] == "intervene" and reply.response in ("no", "yes", "answer"):
                # Agreeing schedules a test; declining is not evidence against the expectation.
                if reply.response != "no":
                    belief = get(db, "beliefs", q["proposition"]["belief_id"])
                    episode = get(db, "episodes", q["episode_id"])
                    after = max(episode["last_times"].values(), default=0)
                    belief["intervention_request"] = dict(
                        reply_id=reply.id, episode_id=q["episode_id"], after=after, expires=after + 120
                    )
                    put(db, "beliefs", belief)
                q["status"] = "answered" if reply.response != "no" else "dismissed"
            elif reply.response in ("unknown", "later", "dismiss"):
                q.update(status="dismissed" if reply.response == "dismiss" else "open", deferred=True)
            elif reply.response == "not_a_place":
                result["not_a_place"] = self._depiction(db, q, observation)
                q["status"] = "answered"
            elif q["kind"] == "clarify" and p.get("mode") == "conflict":
                result.update(teaching.resolve_conflict(db, q, reply))
                q["status"] = "answered"
            elif q["kind"] in ("context", "relation"):
                result.update(teaching.answer_situation(db, q, reply, observation))
                q["status"] = "answered"
            elif q["kind"] == "compare" and p.get("mode") == "same_kind":
                result.update(teaching.same_kind(db, q, reply, observation, self._knowledge(db)))
                if result.get("needs_clarification"):
                    return result
                q["status"] = "answered"
                put(db, "questions", q)
                if result.get("needs_name"):
                    self._follow_up(db, q, reply, "What is it, then?")
                else:
                    self._reassess(db, q["episode_id"], taught=True)
            elif q["kind"] == "compare":
                result.update(self._compare(db, q, reply))
                q["status"] = "answered"
            elif reply.response == "no" and thing and reply.label:
                # A correction that names what it is instead: learned as that, and as not the proposal.
                result = self._name(db, q, reply, observation)
                if result.get("needs_clarification"):
                    return result
                q["status"] = "answered"
                self._withdraw_overlapping(db, q)
                put(db, "questions", q)
                self._reassess(db, q["episode_id"], taught=True)
            elif reply.response == "no":
                if q["kind"] == "locate" and q["proposition"].get("entity_id"):
                    self._exclude_views(db, q, reply)
                if thing:
                    rejected = teaching.reject(db, q, reply, observation, self._knowledge(db))
                    if rejected:
                        result["rejected"] = rejected["id"]
                if q["proposition"].get("belief_id"):
                    belief = get(db, "beliefs", q["proposition"]["belief_id"])
                    change_belief(
                        db,
                        belief,
                        operation="contradict",
                        reason=reply.text or "Teacher disagreed with the proposition",
                        evidence=[reply.id],
                        source={"kind": "human", "id": reply.teacher_id},
                    )
                q["status"] = "answered"
                self._follow_up(
                    db,
                    q,
                    reply,
                    "Where is this, then?"
                    if q["kind"] == "locate"
                    else "What is it, then?"
                    if thing
                    else "What should I understand instead?",
                )
            elif q["kind"] in ("locate", "identify"):
                result = self._name(db, q, reply, observation)
                if result.get("needs_clarification"):
                    return result
                if reply.kind and q["kind"] != "locate":
                    self._kind_of(db, result["label"], reply.kind, reply)
                q["status"] = "answered"
                self._withdraw_overlapping(db, q)
                put(db, "questions", q)
                self._reassess(db, q["episode_id"], taught=q["kind"] != "locate")
            else:
                if reply.response == "yes" and not q["proposition"].get("belief_id"):
                    raise ValueError("This question needs an explanation, not a yes/no answer")
                statement = reply.text or "Teacher confirmed the displayed proposition"
                belief = new_belief(
                    db,
                    subject=q["proposition"].get("event_key", "world"),
                    predicate="explanation",
                    value=statement,
                    source={"kind": "human", "id": reply.teacher_id},
                    evidence=[reply.id, observation["id"]],
                    context=q["proposition"].get("place_id"),
                )
                if reply.expected_event:
                    event_records = rows(db, "events")

                    def resolve(label):
                        return next(
                            (
                                e["key"]
                                for e in reversed(event_records)
                                if e["label"].casefold() == label.casefold()
                            ),
                            "event:" + label,
                        )

                    belief.update(
                        cause_event=resolve(reply.cause_event)
                        if reply.cause_event
                        else q["proposition"].get("event_key"),
                        expected_event=resolve(reply.expected_event),
                        expected_label=reply.expected_event,
                        horizon_seconds=reply.horizon_seconds,
                    )
                belief["certainty"] = "taught"
                put(db, "beliefs", belief)
                q["status"] = "answered"
                result["belief_id"] = belief["id"]
            if result.get("sighting_id") and observation["measurements"].get("still"):
                # One confirmed target completes the automatic teaching turn for a photo.
                # The teacher can still point to any other object in that same photo.
                for other in rows(
                    db, "questions", "json_extract(payload, '$.episode_id')=? AND "
                    "json_extract(payload, '$.status')='open'",
                    (q["episode_id"],),
                ):
                    if (
                        other["id"] != q["id"] and other["shown_at"] is None and not other["deferred"]
                        and other.get("region") and other["kind"] in ("identify", "compare")
                        and observation["id"] in other["observation_ids"]
                    ):
                        other.update(status="dismissed", reason="Teacher confirmed a target in this photo")
                        put(db, "questions", other)
            if (
                q["status"] == "answered"
                and len(reply.text.split()) >= 4
                and q["kind"] in ("identify", "compare", "context", "relation", "clarify")
            ):
                # Anything beyond the direct answer is only a proposed reading until confirmed.
                proposal = interpretation.propose(db, q, reply, result, self._knowledge(db))
                if proposal:
                    result["interpretation"] = {k: proposal[k] for k in ("id", "facts", "things", "text")}
            preference = photo_feedback.record(db, q, observation, reply, result)
            if preference:
                result["selection_saved"] = True
            put(db, "questions", q)
            put(
                db,
                "teachings",
                dict(
                    id=reply.id,
                    question_id=question_id,
                    question_version=q["version"],
                    proposition=q["proposition"],
                    text=reply.text,
                    reply=original_reply,
                    evidence=q["observation_ids"],
                    source={"kind": "human", "id": reply.teacher_id},
                    result=result,
                    interpreted_as=reading,
                    **({"selection_preference": preference} if preference else {}),
                    created_at=self.clock(),
                ),
            )
            if q["kind"] == "locate" and result.get("entity_id"):
                knowledge.bump(db)  # the confirmed place answer can now support a scene profile
            return result

    def _follow_up(self, db, question, reply, text):
        """After a "no", ask again with nothing proposed; what was rejected stays rejected."""
        follow = dict(
            question,
            id=uid(),
            kind="locate" if question["kind"] == "locate" else "identify" if question["kind"] in (
                "identify", "compare") else question["kind"],
            version=1,
            status="open",
            shown_at=None,
            touched_at=None,
            text=text,
            fingerprint=question["fingerprint"] + ":correction:" + reply.id,
        )
        follow["proposition"] = {
            k: v
            for k, v in question["proposition"].items()
            if k not in ("entity_id", "label", "proposed", "concept_id", "options", "scene_kind")
        }
        if question["kind"] in ("identify", "compare"):
            follow["proposition"]["mode"] = "name"
        put(db, "questions", follow)
        return follow

    def interpretations(self, episode_id=None):
        with self.repository.transaction() as db:
            return interpretation.pending(db, episode_id)

    def confirm_interpretation(self, interpretation_id, chosen, reply):
        """The teacher's review of a proposed reading: confirmed facts become beliefs."""
        with self.repository.transaction() as db:
            return interpretation.confirm(db, interpretation_id, chosen, reply)

    def add_interpretation(self, teaching_id, facts, extractor):
        """A reading proposed by another extractor (a local language model), validated against the
        teacher's own words before it is stored as a proposal."""
        with self.repository.transaction() as db:
            taught = get(db, "teachings", teaching_id)
            if not taught:
                raise KeyError(teaching_id)
            question = get(db, "questions", taught["question_id"])
            facts = interpretation.validate(taught["text"] or "", facts)
            if not facts:
                return None
            from .contracts import TeachingReply

            reply = TeachingReply.model_validate(taught["reply"])
            return interpretation.propose(
                db, question, reply, taught["result"], self._knowledge(db), extractor=extractor, facts=facts
            )

    def revise(self, belief_id, revision):
        with self.repository.transaction() as db:
            existing = get(db, "revisions", revision.id)
            if existing:
                if existing.get("request") != revision.model_dump() or existing["belief_id"] != belief_id:
                    raise Conflict("Revision ID already used")
                return get(db, "beliefs", belief_id)
            belief = get(db, "beliefs", belief_id)
            if not belief:
                raise KeyError(belief_id)
            if belief["version"] != revision.expected_version:
                raise Conflict("This belief changed; review its current version")
            if revision.operation == "correct" and not revision.value:
                raise ValueError("A correction requires a replacement statement")
            if revision.operation == "identity":
                known = entities(db)
                subject = next((e for e in known if e["id"] == belief["subject"]), None)
                target = next((e for e in known if e["id"] == revision.target_entity_id), None)
                if (
                    not subject
                    or not target
                    or subject["kind"] != target["kind"]
                    or subject["id"] == target["id"]
                ):
                    raise ValueError("Identity repair requires two distinct entities of the same kind")
                redirects = {
                    b["subject"]: b["value"]
                    for b in rows(db, "beliefs")
                    if b["predicate"] == "same_as" and b["status"] == "active"
                }
                cursor, seen = target["id"], {subject["id"]}
                while cursor in redirects:
                    if cursor in seen:
                        raise ValueError("Identity corrections cannot form a cycle")
                    seen.add(cursor)
                    cursor = redirects[cursor]
                if cursor == subject["id"]:
                    raise ValueError("Identity corrections cannot form a cycle")
                new_belief(
                    db,
                    subject=subject["id"],
                    predicate="same_as",
                    value=target["id"],
                    source={"kind": "human", "id": revision.teacher_id},
                    evidence=[revision.id],
                )
                operation = "contradict"
            else:
                operation = revision.operation
            teacher = {"kind": "human", "id": revision.teacher_id}
            before = belief["value"]
            moved_to = None
            if belief["predicate"] == "instance_of" and operation == "correct":
                # "It belongs to another category": the old membership is retracted, never rewritten.
                operation, moved_to = "retract", knowledge.ensure_concept(db, revision.value)
            if belief["predicate"] == "named" and revision.operation == "correct":
                # The membership the old name created moves first; the teacher's correction is recorded last.
                self._rename_category(db, belief["subject"], before, revision, teacher)
            change_belief(
                db,
                belief,
                operation=operation,
                reason=revision.reason,
                value=revision.value,
                evidence=[revision.id],
                revision_id=revision.id,
                source=teacher,
            )
            if moved_to:
                knowledge.link(db, belief["subject"], "instance_of", moved_to, source=teacher, evidence=[revision.id])
            if belief["predicate"] == "named":
                if revision.operation == "correct":
                    db.execute("UPDATE entities SET label=? WHERE id=?", (revision.value, belief["subject"]))
                elif revision.operation == "retract":
                    others = [
                        b
                        for b in rows(db, "beliefs")
                        if b["subject"] == belief["subject"]
                        and b["predicate"] == "named"
                        and b["status"] == "active"
                    ]
                    db.execute(
                        "UPDATE entities SET label=? WHERE id=?",
                        (others[-1]["value"] if others else "Unlabeled entity", belief["subject"]),
                    )
            record = get(db, "revisions", revision.id)
            record["request"] = revision.model_dump()
            put(db, "revisions", record)
            knowledge.bump(db)
            return belief

    def _rename_category(self, db, entity_id, old_label, revision, teacher):
        """A corrected name moves the membership the old name created; history keeps both."""
        row = db.execute("SELECT kind FROM entities WHERE id=?", (entity_id,)).fetchone()
        old = get(db, "beliefs", "instance_of:" + knowledge.key(entity_id, concept(old_label)[0]))
        if old and old["status"] == "active" and concept(old_label)[0] != concept(revision.value)[0]:
            change_belief(db, old, operation="retract", reason=revision.reason, evidence=[revision.id], source=teacher)
        if row and row[0] in ("object", "place", "sound"):
            target = knowledge.ensure_concept(db, revision.value, row[0])
            knowledge.link(db, entity_id, "instance_of", target, source=teacher, evidence=[revision.id])

    def same_kind_as(self, concept_id, target_id, teacher_id, reason):
        """Two category names mean the same kind: recognition pools them; retracting separates them."""
        from .contracts import TeachingReply

        with self.repository.transaction() as db:
            for c in (concept_id, target_id):
                if not db.execute("SELECT 1 FROM entities WHERE id=? AND kind='concept'", (c,)).fetchone():
                    raise KeyError(c)
            if concept_id == target_id:
                raise ValueError("Choose two different categories")
            reply = TeachingReply(id=uid(), text=reason or "Same kind", teacher_id=teacher_id)
            return knowledge.link(db, concept_id, "same_as", target_id, source=knowledge.taught(reply),
                                  evidence=[reply.id], reason=reason)

    def control(self, episode_id, action):
        with self.repository.transaction() as db:
            episode = get(db, "episodes", episode_id)
            if not episode:
                raise KeyError(episode_id)
            if action not in ("pause", "resume", "stop", "unattended", "attended"):
                raise ValueError("Use pause, resume, stop, unattended or attended")
            if action in ("unattended", "attended"):
                # A recording either waits for its teacher or keeps watching and saves questions.
                episode["unattended"] = action == "unattended"
                put(db, "episodes", episode)
                return
            episode["paused"] = action == "pause"
            if action == "stop":
                episode["status"] = "stopped"
            put(db, "episodes", episode)
            for q in rows(db, "questions"):
                if q["episode_id"] == episode_id and q["status"] == "active" and action != "resume":
                    q.update(status="open", deferred=True)
                    put(db, "questions", q)

    def touch(self, question_id):
        with self.repository.transaction() as db:
            question = get(db, "questions", question_id)
            if not question:
                raise KeyError(question_id)
            question["touched_at"] = self.clock()
            put(db, "questions", question)

    def state(self, episode_id=None):
        with self.repository.transaction() as db:
            self.repository.import_legacy(db)
            episode = get(db, "episodes", episode_id) if episode_id else None
            if episode_id and not episode:
                raise KeyError(episode_id)
            active = attention.schedule(db, episode_id, self.clock(), claim=True) if episode else None

            def public_question(q):
                from .contracts import Question

                return Question.model_validate(
                    {
                        k: v
                        for k, v in dict(q, region=clean_region(q.get("region"))).items()
                        if k in Question.model_fields
                    }
                )

            where = "json_extract(payload, '$.episode_id')=?" if episode_id else None
            params = (episode_id,) if episode_id else ()
            questions = rows(db, "questions", where, params, limit=100)
            events = rows(db, "events", where, params, limit=30)
            predictions = rows(db, "predictions", where, params, limit=30)
            beliefs = rows(db, "beliefs")
            names = {e["id"]: e["label"] for e in entities(db)}
            if episode and episode["location"].get("place_id") in names:
                episode["location"]["label"] = names[episode["location"]["place_id"]]
            for belief in beliefs:
                belief["subject_label"] = names.get(belief["subject"], belief["subject"])
                belief["context_label"] = names.get(belief.get("context"))
                belief["value_label"] = names.get(belief["value"])
            settings = policy.current(db)
            control = (
                executive.assess(
                    episode,
                    self.clock(),
                    [q for q in questions if q["episode_id"] == episode_id],
                    events,
                    predictions,
                )
                if episode
                else {}
            )
            return WorldState(
                learner_id=meta(db, "learner_id"),
                episode_id=episode_id,
                mode=episode["mode"] if episode else None,
                origin=episode.get("origin") if episode else None,
                awaiting=self._awaiting(db, episode, settings) if episode else None,
                unattended=bool(episode and episode.get("unattended")),
                settings=settings,
                executive=control,
                location=LocationEstimate.model_validate(episode["location"])
                if episode
                else LocationEstimate(),
                attention=public_question(active) if active else None,
                questions=[public_question(q) for q in questions[-100:]],
                beliefs=beliefs[-200:],
                predictions=predictions[-30:],
                recent_events=[dict(e, region=clean_region(e.get("region"))) for e in events[-30:]],
                revisions=rows(db, "revisions", limit=30),
                sensors=episode["sensors"] if episode else {},
                status=episode["status"] if episode else "observing",
                limitations=[
                    "Similarity is not calibrated certainty",
                    "A microphone does not establish a sound's source location",
                ],
            )
