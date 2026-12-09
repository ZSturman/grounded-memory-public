"""Persistent question scheduling with a bounded human interruption budget.

Location comes first: while the current place is unknown and a place question for it is pending,
no other question is asked. Live capture keeps an interruption budget; an imported recording is
paced by its teacher, so its questions wait instead of timing out.
"""

import hashlib

from ..store import uid
from . import settings as policy
from .contracts import Question
from .repository import get, meta, put, rows, set_meta

# A question being edited is not displaced by a newer place question.
TOUCH_GRACE = 10


def offer(
    db,
    episode_id,
    *,
    kind,
    text,
    reason,
    observation,
    proposition=None,
    region=None,
    priority=1,
    discriminator="",
    once=False,
):
    """Store a question unless the same one was already asked. `once`: asked once for the learner,
    not once per episode (a comparison or a clarification, answered or dismissed, stays settled)."""
    proposition = dict(proposition or {})
    # The scene (clock) and source time a question arose at: per-scene budgets, and "at 0:42".
    proposition.setdefault("clock_id", getattr(observation, "clock_id", None))
    proposition.setdefault("timestamp", getattr(observation, "timestamp", None))
    fingerprint = hashlib.sha256(
        repr(
            (
                None if once else episode_id,
                kind,
                proposition.get("place_id"),
                proposition.get("event_key"),
                proposition.get("entity_id"),
                proposition.get("belief_id"),
                discriminator,
            )
        ).encode()
    ).hexdigest()
    if rows(db, "questions", "json_extract(payload, '$.fingerprint')=?", (fingerprint,)):
        return None
    q = Question(
        id=uid(),
        episode_id=episode_id,
        kind=kind,
        text=text,
        reason=reason,
        evidence_refs=observation.evidence_refs,
        observation_ids=[observation.id],
        proposition=proposition,
        region=region,
        priority=priority,
        fingerprint=fingerprint,
        created_at=meta(db, "now", 0),
    ).model_dump()
    put(db, "questions", q)
    return q


def location_unknown(episode):
    location = episode.get("location") or {}
    return not location.get("place_id") and location.get("certainty") != "not_a_place"


def current_place_question(questions, episode):
    """The pending place question about the current location, if the location is still unknown."""
    if not location_unknown(episode):
        return None
    epoch = episode.get("location_epoch", 0)
    current = [
        q
        for q in questions
        if q["kind"] == "locate" and q["proposition"].get("epoch", epoch) == epoch and not q.get("deferred")
    ]
    return max(current, key=lambda q: q["created_at"], default=None)


def save_for_later(db, question):
    question.update(status="open", deferred=True)
    put(db, "questions", question)


def schedule(db, episode_id, now, claim=False):
    """Choose the active question. `claim` is set when a teacher is looking at this episode."""
    settings = policy.current(db)
    episode = get(db, "episodes", episode_id)
    # Deferred questions accumulate over long sessions; only active and askable ones are decoded.
    questions = rows(db, "questions", "json_extract(payload, '$.status')='active'")
    limit = settings["defer_untouched_seconds"]
    for q in questions:
        owner = episode if q["episode_id"] == episode_id else get(db, "episodes", q["episode_id"]) or {}
        # A recording waits for its teacher; only live capture moves on from an untouched question.
        if owner.get("mode", "live") == "live" and limit and now - (q.get("touched_at") or q["shown_at"]) >= limit:
            save_for_later(db, q)
    active = next((q for q in questions if q["status"] == "active"), None)
    if active and active["episode_id"] != episode_id:
        owner = get(db, "episodes", active["episode_id"]) or {}
        body_busy = owner.get("mode", "live") == "live" and owner.get("status") == "observing"
        if body_busy or not claim:
            return None
        # A question left open in another recording waits there; the one being watched may ask.
        active["status"] = "open"
        put(db, "questions", active)
        active = None
    pending = rows(
        db,
        "questions",
        "json_extract(payload, '$.episode_id')=? AND json_extract(payload, '$.status')='open'"
        " AND NOT COALESCE(json_extract(payload, '$.deferred'), 0)",
        (episode_id,),
    )
    first = current_place_question(pending + ([active] if active else []), episode)
    halted = episode.get("paused") or episode.get("status") == "stopped"
    if active:
        if halted or not first or first is active or now - (active.get("touched_at") or 0) < TOUCH_GRACE:
            return active
        # Where we are comes first; the displaced question is asked afterwards, not deferred.
        active["status"] = "open"
        put(db, "questions", active)
        active = None
    if halted:
        return None
    epoch = episode.get("location_epoch", 0)
    for q in pending:
        if q["kind"] != "locate" or q is first:
            continue
        if location_unknown(episode) and q["proposition"].get("epoch", epoch) == epoch:
            # Superseded by a newer question about the same scene: nothing is lost by withdrawing it.
            q.update(status="dismissed", reason="Replaced by a newer question about the same place")
            put(db, "questions", q)
        else:
            # A place question about an earlier view, or a place since established, is kept for later.
            save_for_later(db, q)
    if first:
        question = first
    else:
        if episode.get("mode", "live") == "live":
            asked, answered = meta(db, "last_asked", -1e12), meta(db, "last_answered", -1e12)
            # An answer shows the teacher is engaged, so the next question may follow sooner.
            since, wait = (
                (answered, settings["after_answer_seconds"])
                if answered >= asked
                else (asked, settings["question_interval_seconds"])
            )
            if now - since < wait:
                return None
        askable = [q for q in pending if q["kind"] != "locate" and policy.enabled(settings, q)]
        if not askable:
            return None
        question = max(askable, key=lambda q: (q["priority"], -q["created_at"]))
    question.update(status="active", shown_at=now)
    put(db, "questions", question)
    set_meta(db, "last_asked", now)
    return question
