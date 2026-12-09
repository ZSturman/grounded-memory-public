"""Reading a teacher's explanation, keeping four things apart: the original words (an immutable
teaching), a proposed structured reading, the facts the teacher confirmed, and proposals nobody
confirmed.

An extractor proposes facts, each tied to an exact quote of the teacher's words. Proposals are
stored beside the teaching but change nothing: recognition never reads them. Only facts the teacher
confirms become beliefs, sourced to the teacher with the reading as provenance. A reference that
cannot be resolved ("the other one" when it could be either thing) is not guessed; the proposal says
it is ambiguous and the teacher is asked.

Extractors are replaceable. `RULES` is a small set of generic English constructions (a shared kind,
a kind of, different kinds, has / doesn't have, usually found in, part of / attached to); it needs no
model and names nothing in advance. A local language model can propose readings through the same
`validate` step (`world/routes.py`), so no single provider is required and none is trusted.
"""

import re
import time

from ..store import uid
from .knowledge import concept, ensure_concept, link, taught
from .repository import get, put, rows

FACTS = ("same_category", "kind_of", "different_kinds", "has_feature", "typically_in", "relation")
STRENGTH = dict(
    usually=(
        "more common",
        "most common",
        "common",
        "usually",
        "often",
        "typically",
        "mostly",
        "normally",
        "generally",
        "mainly",
    ),
    sometimes=("sometimes", "occasionally"),
    rarely=("rarely", "seldom", "hardly ever", "almost never", "never"),
)
RELATIONS = (
    "part of",
    "attached to",
    "connected to",
    "inside",
    "on top of",
    "under",
    "next to",
    "beside",
    "comes from",
    "come from",
    "belongs to",
    "belong to",
    "hangs on",
    "hang on",
    "sits on",
    "sit on",
)
CURRENT = {"this", "these", "it", "here", "new"}
OTHER = {"that", "those", "other", "earlier", "first", "previous", "before"}
END = r"(?=\s*(?:,|\.|;|!|\?|$|\bbut\b|\bwhile\b|\bwhereas\b|\band\b|\bwhich\b))"
STOP = {"a", "an", "the", "one", "ones", "is", "are", "of", "and", "some"}


def _words(text):
    plain = (text or "").casefold().replace("\u2019", "'")
    return {w for w in re.findall(r"[a-z]+(?:'[a-z]+)?", plain) if w not in STOP}


def _clean(phrase):
    phrase = re.sub(r"^(?:a|an|the|some)\s+", "", phrase.strip(), flags=re.I)
    phrase = re.sub(r"^(?:kinds?|types?|sorts?)\s+of\s+", "", phrase, flags=re.I)
    return phrase.strip(" .,")


def direct_answer(question, reply):
    """A short typed reply to a proposal that begins with "no" is the teacher's explicit rejection:
    "No, that's a hole punch" answers "Is this a stapler?" with no + "hole punch". Nothing else is read
    into it, and the reading is recorded with the teaching."""
    if reply.response != "answer" or reply.label or question["kind"] not in ("identify", "compare"):
        return reply, None
    offered = (question["proposition"].get("proposed") or []) or (
        [question["proposition"]] if question["proposition"].get("label") else []
    )
    match = re.match(
        r"^\s*(?:no|nope)\b[,.!]?\s*(?:(?:it's|it is|that's|that is|this is|these are|those are|they're|they are)\s+)?"
        r"(?:(?:a|an|the|some)\s+)?(?P<name>[^,.;!?]{1,80}?)\s*[.!]?\s*$",
        reply.text,
        flags=re.I,
    )
    if not offered or not match:
        return reply, None
    name = match.group("name").strip()
    if not name or _words(name) & {"not", "no", "isn't", "sure", "idea", "know"} or len(name.split()) > 6:
        return reply.model_copy(update=dict(response="no")), dict(by="rules-v1", response="no")
    return (
        reply.model_copy(update=dict(response="no", label=name)),
        dict(by="rules-v1", response="no", label=name),
    )


def _sentences(text):
    return [s for s in re.split(r"(?<=[.!?;])\s+|\s+(?:but|while|whereas)\s+", text) if s.strip()]


def rules(text):
    """Proposed facts from generic constructions. Each carries the exact words it came from."""
    found = []

    def add(kind, quote, **fields):
        start = text.find(quote)
        if start < 0 or any(f["type"] == kind and f["quote"] == quote for f in found):
            return
        found.append(dict(id=uid()[:12], type=kind, quote=quote, **fields))

    for sentence in _sentences(text):
        for m in re.finditer(
            r"\b(?:(?:they|these|those)\s*(?:'re|are)|both\s+are|they're|are\s+both)\s+(?:both\s+)?"
            r"(?P<cat>(?:(?:a|an|the|some)\s+)?[^,.;!?]+?)" + END,
            sentence,
            flags=re.I,
        ):
            category = _clean(m.group("cat"))
            if (
                category
                and not _words(category) & {"different", "same", "not"}
                and len(category.split()) <= 5
            ):
                add("same_category", m.group(0).strip(), category=category)
        for m in re.finditer(
            r"(?:(?P<subj>\b[\w' -]{1,40}?)\s+(?:is|are)\s+)?(?:(?:a|an)\s+)?(?:kind|type|sort)s?\s+of\s+"
            r"(?P<cat>[^,.;!?]+?)" + END,
            sentence,
            flags=re.I,
        ):
            if not _words(m.group("subj") or "") & {"different", "same"}:
                add(
                    "kind_of",
                    m.group(0).strip(),
                    subject=(m.group("subj") or "").strip(),
                    category=_clean(m.group("cat")),
                )
        m = re.search(
            r"\b(?:different|not the same)\s+(?:kinds?|types?|sorts?|things?)\b", sentence, flags=re.I
        )
        if m:
            add("different_kinds", m.group(0))
        for m in re.finditer(
            r"(?P<subj>\b(?:this|that|these|those|it|the other|the first|the [\w-]+(?:\s[\w-]+)?)(?:\s+ones?)?)\s+"
            r"(?P<neg>doesn't|does not|don't|do not|has no|have no|hasn't|haven't)?\s*(?P<verb>has|have)?\s*"
            r"(?P<feat>[^,.;!?]*?)" + END,
            sentence,
            flags=re.I,
        ):
            negative = bool(m.group("neg"))
            feature = _clean(m.group("feat") or "")
            if not m.group("verb") and not negative:
                continue
            if not feature and negative:
                previous = next((f for f in reversed(found) if f["type"] == "has_feature"), None)
                feature = previous["feature"] if previous else ""
            if feature and len(feature.split()) <= 6:
                add(
                    "has_feature",
                    m.group(0).strip(),
                    subject=m.group("subj").strip(),
                    feature=feature,
                    polarity="negative" if negative else "positive",
                )
        words = "|".join(sorted((w for ws in STRENGTH.values() for w in ws), key=len, reverse=True))
        for m in re.finditer(
            r"(?:(?P<subj>\b(?:the|these|those|this|that|it|they)\b[\w' -]{0,40}?)\s+(?:is|are|'s|'re)\s+)?"
            r"(?:\b(?:much|far)\s+)?(?P<strength>" + words + r")\b\s*(?:(?:found|used|seen|kept|in use)\s+)?"
            r"(?:in|at)\s+(?P<place>(?:(?:a|an|the)\s+)?[^,.;!?]+?)" + END,
            sentence,
            flags=re.I,
        ):
            strength = next(k for k, ws in STRENGTH.items() if m.group("strength").casefold() in ws)
            add(
                "typically_in",
                m.group(0).strip(),
                subject=(m.group("subj") or "").strip(),
                place=_clean(m.group("place")),
                strength=strength,
            )
        predicates = "|".join(sorted(RELATIONS, key=len, reverse=True))
        subject = None
        for m in re.finditer(
            r"(?P<subj>\b(?:this|that|these|those|it|they|the [\w-]+)(?:\s+ones?)?)\s*(?:'s|'re|is|are)?\s*"
            r"(?P<pred>" + predicates + r")\s+(?P<obj>(?:(?:a|an|the)\s+)?[^,.;!?]+?)" + END,
            sentence,
            flags=re.I,
        ):
            subject = m.group("subj").strip()
            add(
                "relation",
                m.group(0).strip(),
                subject=subject,
                predicate=m.group("pred").casefold(),
                object=_clean(m.group("obj")),
            )
        # "It's part of the machine, attached to the front panel": the same subject carries on.
        for m in re.finditer(
            r",\s*(?:and\s+)?(?P<pred>" + predicates + r")\s+(?P<obj>(?:(?:a|an|the)\s+)?[^,.;!?]+?)" + END,
            sentence,
            flags=re.I,
        ):
            if subject:
                add(
                    "relation",
                    m.group(0).strip(" ,"),
                    subject=subject,
                    predicate=m.group("pred").casefold(),
                    object=_clean(m.group("obj")),
                )
    return found


# What a reading keeps about each thing it may refer to: enough to act on, and enough for the teacher
# to see which one was meant (its measured look and where it was seen).
SHOWN = ("side", "ref", "entity_id", "concept_id", "label", "looks", "seen_in")


def _shown(snapshot, entity_id):
    """An earlier individual as the teacher can recognize it: how it measured and where it was seen."""
    examples = snapshot.examples_of(entity_id) if snapshot else []
    described = next((e.get("described") for e in reversed(examples) if e.get("described")), None)
    places = sorted({snapshot.label(e["place_id"]) for e in examples if e.get("place_id")})
    return dict(looks=" ".join(described[:2]) if described else None, seen_in=places)


def sides(question, result, snapshot):
    """The things an explanation can be about: the one asked about now and, when compared, the other."""
    p = question["proposition"]
    region = question.get("region") or {}
    current = dict(
        side="current",
        entity_id=result.get("entity_id"),
        concept_id=result.get("concept_id") or (concept(result["label"])[0] if result.get("label") else None),
        label=result.get("label"),
        words=_words(" ".join(region.get("described") or [])) | _words(result.get("label")),
        looks=" ".join((region.get("described") or [])[:2]) or None,
    )
    other_id = (
        p.get("other_entity_id")
        or p.get("entity_id")
        or next((c.get("instance_id") for c in p.get("proposed") or []), None)
    )
    other = None
    if other_id and other_id != current["entity_id"]:
        info = snapshot.instances.get(other_id, {}) if snapshot else {}
        described = set()
        for e in snapshot.examples_of(other_id) if snapshot else []:
            described |= _words(" ".join(e.get("described") or []))
        label = info.get("label") or p.get("other_label") or p.get("label")
        other = dict(
            side="other",
            entity_id=other_id,
            concept_id=next(iter(info.get("concepts") or []), None) or (concept(label)[0] if label else None),
            label=label,
            words=described | _words(label),
            **_shown(snapshot, other_id),
        )
    things = [t for t in (current, other) if t]
    # "The white one" may mean an earlier individual of the same kind, told apart by how it looked.
    category = current["concept_id"]
    known = {t["entity_id"] for t in things}
    for entity_id, info in snapshot.instances.items() if snapshot else ():
        if entity_id in known or category not in info["concepts"]:
            continue
        described = set()
        for e in snapshot.examples_of(entity_id):
            described |= _words(" ".join(e.get("described") or []))
        things.append(
            dict(
                side="individual",
                entity_id=entity_id,
                concept_id=category,
                label=info["label"],
                words=described,
                **_shown(snapshot, entity_id),
            )
        )
    for t in things:
        t["ref"] = t["side"] if t["side"] != "individual" else "entity:" + t["entity_id"]
    return things


def resolve(subject, things):
    """Which thing a phrase refers to, or None when the words do not settle it."""
    words = _words(subject)
    if not things:
        return None
    if len(things) == 1:
        return things[0]
    deictic_current = bool(words & CURRENT)
    deictic_other = bool(words & OTHER)
    # "These"/"this" point at what is in view now and "that"/"the other" away from it; that outweighs a
    # described colour, which measurement may have named differently.
    scores = [
        len(words & t["words"])
        + (
            1.5
            if (t["side"] == "current" and deictic_current) or (t["side"] != "current" and deictic_other)
            else 0
        )
        for t in things
    ]
    best = max(scores)
    if best <= 0 or scores.count(best) > 1:
        return None
    return things[scores.index(best)]


def propose(db, question, reply, result, snapshot, extractor="rules-v1", facts=None):
    """Store a proposed reading of the teacher's words. It teaches nothing until confirmed."""
    text = reply.text.strip()
    facts = rules(text) if facts is None else facts
    if not facts:
        return None
    things = sides(question, result, snapshot)
    for fact in facts:
        subject = fact.get("subject")
        target = resolve(subject, things) if subject else (things[0] if len(things) == 1 else None)
        if fact["type"] in ("same_category", "different_kinds"):
            target = dict(side="both")
        elif fact["type"] == "kind_of" and not subject:
            target = dict(side="both") if len(things) > 1 else things[0]
        fact["about"] = target and {k: target.get(k) for k in SHOWN}
        fact["ambiguous"] = target is None
    record = dict(
        id=uid(),
        teaching_id=reply.id,
        question_id=question["id"],
        episode_id=question["episode_id"],
        text=text,
        extractor=extractor,
        facts=facts,
        things=[{k: t.get(k) for k in SHOWN} for t in things],
        status="proposed",
        created_at=time.time(),
    )
    return put(db, "interpretations", record)


def confirm(db, interpretation_id, chosen, reply):
    """Turn the facts the teacher confirmed into beliefs. Unconfirmed ones stay proposals only."""
    record = get(db, "interpretations", interpretation_id)
    if not record:
        raise KeyError(interpretation_id)
    if record["status"] != "proposed":
        if record.get("review_id") == reply.id:
            return record  # the same review, retried
        raise ValueError("This reading was already reviewed")
    things = {t["ref"]: t for t in record["things"]}
    source = dict(taught(reply), interpretation=interpretation_id, teaching=record["teaching_id"])
    evidence = [record["teaching_id"], interpretation_id]
    beliefs = []
    for fact in record["facts"]:
        if fact["id"] not in chosen:
            fact["status"] = "not confirmed"
            continue
        if fact["ambiguous"] and not chosen[fact["id"]]:
            raise ValueError(f"Tell me what “{fact.get('subject') or fact['quote']}” refers to")
        about = things.get(chosen[fact["id"]]) if chosen[fact["id"]] else fact["about"]
        beliefs += _apply(db, fact, about, things, source, evidence)
        fact["status"] = "confirmed"
    record.update(
        status="confirmed" if beliefs else "declined",
        reviewed_by=reply.teacher_id,
        review_id=reply.id,
        reviewed_at=time.time(),
        beliefs=[b["id"] for b in beliefs],
    )
    put(db, "interpretations", record)
    return record


def _apply(db, fact, about, things, source, evidence):
    kind = fact["type"]
    # "Both" are the things the question compared, not every earlier individual.
    both = [t for t in things.values() if t.get("concept_id") and t["side"] in ("current", "other")]
    made = []
    if kind == "same_category":
        category = ensure_concept(db, fact["category"], "object")
        for thing in both:
            if thing["concept_id"] != category:
                if thing.get("entity_id") and concept(thing["label"] or "")[0] == category:
                    continue
                made.append(
                    link(db, thing["concept_id"], "kind_of", category, source=source, evidence=evidence)
                )
    elif kind == "kind_of":
        category = ensure_concept(db, fact["category"], "object")
        for thing in both if (about or {}).get("side") == "both" else [about]:
            if thing and thing.get("concept_id") and thing["concept_id"] != category:
                made.append(
                    link(db, thing["concept_id"], "kind_of", category, source=source, evidence=evidence)
                )
    elif kind == "different_kinds" and len(both) == 2:
        made.append(
            link(
                db,
                both[0]["concept_id"],
                "distinct_from",
                both[1]["concept_id"],
                source=source,
                evidence=evidence,
            )
        )
    elif kind == "has_feature" and about:
        made.append(
            link(
                db,
                about.get("entity_id") or about["concept_id"],
                "has_feature",
                fact["feature"],
                source=source,
                evidence=evidence,
                polarity=fact.get("polarity", "positive"),
                scope="individual" if about.get("entity_id") else "category",
                statement=fact["quote"],
                belief_id="has_feature:" + uid(),
            )
        )
    elif kind == "typically_in" and about and about.get("concept_id"):
        place = ensure_concept(db, fact["place"], "place")
        made.append(
            link(
                db,
                about["concept_id"],
                "typically_in",
                place,
                source=source,
                evidence=evidence,
                strength=fact.get("strength", "usually"),
                instance_id=about.get("entity_id")
                if about.get("side") != "both" and fact.get("subject")
                else None,
                statement=fact["quote"],
                belief_id="typically_in:taught:" + uid(),
            )
        )
    elif kind == "relation" and about:
        target = concept(fact["object"])[0]
        known = db.execute("SELECT 1 FROM entities WHERE id=?", (target,)).fetchone()
        made.append(
            link(
                db,
                about.get("entity_id") or about["concept_id"],
                "related",
                target if known else fact["object"],
                source=source,
                evidence=evidence,
                relation=fact["predicate"],
                statement=fact["quote"],
                belief_id="related:" + uid(),
            )
        )
    return made


# What each kind of fact must state, in words that say something (not only "not" or "sometimes").
REQUIRED = dict(
    same_category=("category",),
    kind_of=("category",),
    has_feature=("feature",),
    typically_in=("place",),
    relation=("predicate", "object"),
)
EMPTY = {
    "not",
    "no",
    "doesn't",
    "don't",
    "does",
    "do",
    "isn't",
    "sometimes",
    "usually",
    "often",
    "rarely",
    "it",
    "this",
    "that",
    "they",
    "them",
    "one",
    "ones",
    "has",
    "have",
}


def complete(fact):
    """Whether a proposed fact states what its kind of fact needs. Generic shape, no vocabulary."""
    for field in REQUIRED.get(fact["type"], ()):
        value = fact.get(field) or ""
        if not (_words(value) - EMPTY):
            return False
    return True


def validate(text, facts):
    """Accept a proposed reading only if every quoted word is the teacher's own and each fact says
    what its kind needs. What remains is still only a proposal for the teacher to confirm."""
    clean = []
    for fact in facts or []:
        if fact.get("type") not in FACTS or not isinstance(fact.get("quote"), str):
            continue
        if not complete({k: v for k, v in fact.items() if isinstance(v, str)}):
            continue
        quote = fact["quote"].strip()
        if not quote or quote.casefold() not in text.casefold():
            continue
        fields = {k: v.strip() for k, v in fact.items() if isinstance(v, str) and k not in ("type", "quote")}
        if any(
            v and v.casefold() not in text.casefold()
            for k, v in fields.items()
            if k not in ("strength", "polarity")
        ):
            continue
        start = text.casefold().index(quote.casefold())
        clean.append(dict(fields, id=uid()[:12], type=fact["type"], quote=text[start : start + len(quote)]))
    return clean


def pending(db, episode_id=None):
    where = "json_extract(payload, '$.status')='proposed'"
    if episode_id:
        return rows(
            db, "interpretations", where + " AND json_extract(payload, '$.episode_id')=?", (episode_id,)
        )
    return rows(db, "interpretations", where)
