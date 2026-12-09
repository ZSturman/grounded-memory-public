"""V1 learning behaviour: a thing is taught, recognized again, told apart from a look-alike by
context, corrected, generalized across appearances and places, and kept across restarts.

These are synthetic behavioural tests. Every run draws invented names, kinds of thing and kinds of
place from a seed (tests/worlds.py), with feature vectors that have the similarity structure of real
DINOv2 views. They test how learning works, not whether visual recognition does; real-photo results
are reported separately (scripts/recognition_trials.py, docs/RECOGNITION.md).

SEEDS are the worlds used while developing. Test J's worlds (seeds 10-12, and 7) were fixed in advance and
nothing was tuned on them; held-out real photos are in the recognition trials.
"""

import numpy as np
import pytest
from grounded_memory.store import MemoryRepository
from grounded_memory.world.contracts import ObservationEnvelope, TeachingReply
from grounded_memory.world.engine import WorldEngine
from grounded_memory.world.knowledge import concept
from grounded_memory.world.recognition import recognize
from grounded_memory.world.repository import get, rows
from worlds import Teacher, World

SEEDS = [0, 1, 2, 3]


class Lesson:
    """A learner, a generated world and a teacher who answers from that world's truth."""

    def __init__(self, root, seed):
        self.root = root
        self.world = World(seed, categories=6, lookalikes=1, variants=1, kinds=3, places_per_kind=3)
        self.engine = WorldEngine(MemoryRepository(root))
        self.teacher = Teacher(self.engine, self.world)
        ((self.a, self.b),) = self.world.lookalikes
        self.k1, self.k2, self.k3 = self.world.kinds.values()
        self.count = 0

    def place(self, kind, i=0):
        return kind["places"][i]

    def show(self, place, *things, answer=True, skip=()):
        self.count += 1
        episode = f"photo-{self.count}"
        self.teacher.show(episode, place, list(things))
        asked = self.teacher.answer_all(episode, skip=skip) if answer else []
        return episode, asked

    def thing(self, category, view=None, variant=0):
        thing = self.world.individual(category, variant)
        if view is not None:
            thing["view"] = view
        return thing

    def recognition(self, episode, region_index=0):
        with self.engine.repository.transaction() as db:
            observation = next(
                o
                for o in rows(db, "observations")
                if o["episode_id"] == episode and o["modality"] == "vision"
            )
            return observation["measurements"]["regions"][region_index].get("recognition")

    def probe(self, view, place_entity=None, scene=None):
        """Recognize a view with current knowledge, without showing it (and without learning)."""
        with self.engine.repository.transaction() as db:
            snapshot = self.engine._knowledge(db)
            return recognize(
                snapshot,
                dict(id="probe", features=list(view), encoder="test", bbox=[0.4, 0.4, 0.2, 0.2]),
                dict(
                    place_id=place_entity, scene=None if scene is None else list(scene), scene_encoder="test"
                ),
            )

    def taught_view(self, label):
        """The first stored example of an individual of this category."""
        for entity in self.engine.memory.entities("object"):
            if entity["label"] == label:
                return np.asarray(entity["examples"][0]["features"])
        raise KeyError(label)

    def card(self, label):
        return next(c for c in self.engine.knowledge()["categories"] if c["label"] == label)

    def questions(self, episode):
        return [t for t in self.teacher.transcript if t["question"].episode_id == episode]

    def things_asked(self, episode):
        return [t for t in self.questions(episode) if t["question"].kind in ("identify", "compare")]


def probability(recognition, label):
    return next((h["probability"] for h in recognition["hypotheses"] if h["label"] == label), 0.0)


def top(recognition):
    return recognition["hypotheses"][0]["label"] if recognition["hypotheses"] else None


@pytest.fixture(params=SEEDS)
def lesson(request, tmp_path):
    return Lesson(tmp_path, request.param)


def teach_lookalikes(lesson):
    """Stage A and B: one category taught in one kind of place, its look-alike in another."""
    first = lesson.thing(lesson.a)
    lesson.show(lesson.place(lesson.k1, 0), first)
    a_view = lesson.taught_view(lesson.a)
    second = lesson.thing(lesson.b, view=lesson.world.like(a_view, 0.5))
    episode, _ = lesson.show(lesson.place(lesson.k2, 0), second)
    return first, second, episode


# Test A — initial learning ------------------------------------------------------------------------


def test_a_an_unfamiliar_thing_is_asked_about_and_learned_with_its_context(lesson):
    thing = lesson.thing(lesson.a)
    place = lesson.place(lesson.k1)
    episode, asked = lesson.show(place, thing)
    assert [q.kind for q in asked] == ["locate", "identify"]
    question = asked[1]
    assert question.text == "What is this?" and question.proposition.mode == "name"
    assert question.proposition.recognition["decision"] == "novel"
    card = lesson.card(lesson.a)
    assert [i["label"] for i in card["individuals"]] == [lesson.a]
    assert card["confidence"]["status"] == "just learned"
    kinds = {e["label"]: e for e in card["environments"] if e["kind"] == "kind of place"}
    assert kinds[lesson.k1["name"]]["seen"] == 1 and kinds[lesson.k1["name"]]["of"] == 1
    # One individual's measured colour is that individual's, not yet its kind's.
    colour = next(f for f in card["features"] if f["feature"] == "colour")
    assert colour["values"] == {thing["colour"]: 1} and colour["scope"] == "one individual"
    with lesson.engine.repository.transaction() as db:
        (sighting,) = rows(db, "sightings")
        beliefs = rows(db, "beliefs")
        taught = get(db, "teachings", sighting["teaching_id"])
    assert sighting["concepts"] == [concept(lesson.a)[0]] and sighting["place_id"]
    assert taught["text"] == lesson.a and taught["source"]["kind"] == "human"
    membership = next(
        b for b in beliefs if b["predicate"] == "instance_of" and b["value"] == concept(lesson.a)[0]
    )
    assert membership["source"]["kind"] == "human" and taught["id"] in membership["supporting"]
    tendency = next(
        b for b in beliefs if b["predicate"] == "typically_in" and b["value"] == concept(lesson.k1["name"])[0]
    )
    # Seen once: a tentative tendency backed by that sighting, not a rule.
    assert tendency["certainty"] == "tentative" and tendency["supporting"] == [sighting["id"]]


# Test B — contextual ambiguity --------------------------------------------------------------------


def test_b_a_lookalike_elsewhere_is_proposed_with_uncertainty_not_assumed(lesson):
    first = lesson.thing(lesson.a)
    lesson.show(lesson.place(lesson.k1, 0), first)
    a_view = lesson.taught_view(lesson.a)
    second = lesson.thing(lesson.b, view=lesson.world.like(a_view, 0.5))
    with lesson.engine.repository.transaction() as db:
        before = len(rows(db, "sightings"))
    episode, asked = lesson.show(lesson.place(lesson.k2, 0), second, answer=False)
    question = lesson.engine.state(episode).attention
    assert question.kind == "locate"
    lesson.engine.answer(question.id, lesson.teacher.reply(question, episode))
    question = lesson.engine.state(episode).attention
    proposed = [c.label for c in question.proposition.proposed]
    assert lesson.a in proposed, "what it resembles is offered as a possibility"
    recognition = question.proposition.recognition
    # However strong the resemblance, a kind of thing never confirmed in this kind of place is checked.
    assert recognition["decision"] != "known" and recognition["contrary_context"]
    assert "haven't seen" in recognition["explanation"] and lesson.a in recognition["explanation"], (
        "it says why"
    )
    # Asking is not learning: nothing was recorded from the learner's own guess.
    with lesson.engine.repository.transaction() as db:
        assert len(rows(db, "sightings")) == before


# Test C — correction ------------------------------------------------------------------------------


def test_c_a_correction_changes_later_recognition_and_keeps_earlier_knowledge(lesson):
    first, second, episode = teach_lookalikes(lesson)
    corrected = [t for t in lesson.things_asked(episode) if t["reply"].label == lesson.b]
    assert corrected, "the look-alike was named"
    a_card, b_card = lesson.card(lesson.a), lesson.card(lesson.b)
    assert len(a_card["individuals"]) == 1 and a_card["examples"] == 1, "earlier knowledge is intact"
    if corrected[0]["reply"].response == "no":
        assert any(c["direction"] == "not this" for c in a_card["corrections"])
        relations = {(r["relation"], r["other"]) for r in b_card["related"]}
        assert ("looks like, but is not", lesson.a) in relations or ("is not", lesson.a) in relations
    # Later: something that looks equally like both is read by where it is.
    a_view, b_view = lesson.taught_view(lesson.a), lesson.taught_view(lesson.b)
    ambiguous = lesson.world.between(a_view, b_view, 0.5)
    places = lesson.teacher.places
    in_k1 = lesson.probe(ambiguous, places[lesson.place(lesson.k1, 0)["name"]])
    in_k2 = lesson.probe(ambiguous, places[lesson.place(lesson.k2, 0)["name"]])
    assert probability(in_k1, lesson.a) > probability(in_k1, lesson.b)
    assert probability(in_k2, lesson.b) > probability(in_k2, lesson.a)


# Test D — exceptions ------------------------------------------------------------------------------


def test_d_an_exception_widens_a_tendency_instead_of_being_overruled(lesson):
    first, second, _ = teach_lookalikes(lesson)
    a_view, b_view = lesson.taught_view(lesson.a), lesson.taught_view(lesson.b)
    unusual = lesson.thing(lesson.a, view=lesson.world.between(a_view, b_view, 0.5))
    # Probed in a place of that kind where neither was seen, so the kind of place decides.
    lesson.show(lesson.place(lesson.k2, 2))
    k2_place = lesson.teacher.places[lesson.place(lesson.k2, 2)["name"]]
    probe = lesson.world.between(a_view, b_view, 0.5)
    before = probability(lesson.probe(probe, k2_place), lesson.a)
    assert before > 0.02, "a place never rules a kind of thing out"
    episode, _ = lesson.show(lesson.place(lesson.k2, 1), unusual)
    answers = lesson.things_asked(episode)
    assert answers and answers[-1]["result"]["label"] == lesson.a
    card = lesson.card(lesson.a)
    assert card["exceptions"], "kept as an exception, with its place"
    kinds = {e["label"]: e["seen"] for e in card["environments"] if e["kind"] == "kind of place"}
    assert kinds.get(lesson.k2["name"]) == 1 and kinds.get(lesson.k1["name"]) == 1
    after = probability(lesson.probe(probe, k2_place), lesson.a)
    assert after > before


# Test E — category generalization -----------------------------------------------------------------


def test_e_two_different_looking_individuals_share_a_category_and_keep_their_differences(lesson):
    varied = lesson.world.varied[0]
    one = lesson.thing(varied, variant=0)
    lesson.show(lesson.place(lesson.k3, 0), one)
    first_view = lesson.taught_view(varied)
    other = lesson.thing(varied, variant=1, view=lesson.world.like(first_view, 0.12))
    episode, _ = lesson.show(lesson.place(lesson.k3, 1), other)
    asked = lesson.things_asked(episode)
    assert asked and asked[-1]["result"]["label"] == varied
    card = lesson.card(varied)
    assert len(card["individuals"]) == 2
    with lesson.engine.repository.transaction() as db:
        members = [
            b
            for b in rows(db, "beliefs")
            if b["predicate"] == "instance_of"
            and b["value"] == concept(varied)[0]
            and b["status"] == "active"
        ]
    assert len({b["subject"] for b in members}) == 2, "both individuals, one category"
    colour = next(f for f in card["features"] if f["feature"] == "colour")
    assert len(colour["values"]) == 2 and colour["scope"] == "varies", "their differences are kept"
    # A further individual that looks like the second is offered as the same kind.
    second_view = np.asarray(lesson.engine.memory.entities("object")[-1]["examples"][0]["features"])
    again = lesson.probe(lesson.world.like(second_view, 0.55))
    assert top(again) == varied


# Test F — new environments ------------------------------------------------------------------------


def test_f_a_familiar_kind_of_thing_in_a_new_kind_of_place(lesson):
    first = lesson.thing(lesson.a)
    lesson.show(lesson.place(lesson.k1, 0), first)
    a_view = lesson.taught_view(lesson.a)
    lesson.show(lesson.place(lesson.k1, 1), lesson.thing(lesson.a, view=lesson.world.like(a_view, 0.6)))
    newcomer = lesson.thing(lesson.a, view=lesson.world.like(a_view, 0.6))
    episode, _ = lesson.show(lesson.place(lesson.k3, 0), newcomer, answer=False)
    lesson.teacher.answer_all(episode)
    asked = lesson.things_asked(episode)
    recognition = lesson.recognition(episode)
    assert top(recognition) == lesson.a and recognition["decision"] != "novel"
    assert all(t["reply"].response in ("yes", "answer") for t in asked)
    card = lesson.card(lesson.a)
    kinds = {e["label"] for e in card["environments"] if e["kind"] == "kind of place"}
    assert lesson.k3["name"] in kinds, "a kind of place learned from experience, not a predefined type"


# Test G — persistence -----------------------------------------------------------------------------


def test_g_knowledge_and_corrections_survive_a_restart(lesson):
    teach_lookalikes(lesson)
    varied = lesson.world.varied[0]
    lesson.show(lesson.place(lesson.k3, 0), lesson.thing(varied))
    a_view, b_view = lesson.taught_view(lesson.a), lesson.taught_view(lesson.b)
    probe = lesson.world.between(a_view, b_view, 0.5)
    k2_place = lesson.teacher.places[lesson.place(lesson.k2, 0)["name"]]
    before, cards = lesson.probe(probe, k2_place), lesson.engine.knowledge()["categories"]
    lesson.engine = WorldEngine(MemoryRepository(lesson.root))
    after = lesson.probe(probe, k2_place)
    assert after["decision"] == before["decision"]
    assert [(h["label"], round(h["probability"], 9)) for h in after["hypotheses"]] == [
        (h["label"], round(h["probability"], 9)) for h in before["hypotheses"]
    ]
    restored = lesson.engine.knowledge()["categories"]
    assert [(c["label"], len(c["individuals"]), len(c["corrections"])) for c in restored] == [
        (c["label"], len(c["individuals"]), len(c["corrections"])) for c in cards
    ]
    assert probability(after, lesson.b) > probability(after, lesson.a), "the correction still applies"


# Test H — question efficiency ---------------------------------------------------------------------


def test_h_familiar_things_seen_again_raise_no_questions(lesson, tmp_path):
    things = [lesson.thing(name) for name in list(lesson.world.categories)[:3]]
    lesson.show(lesson.place(lesson.k1, 0), *things)
    engine, teacher = lesson.engine, lesson.teacher
    engine.create_episode("live")
    place = lesson.place(lesson.k1, 0)
    teacher.place_of["live"] = place
    asked = []
    for t in range(20):
        teacher.show("live", place, things, t=t, live=True)
        asked += teacher.answer_all("live")
    kinds = [q.kind for q in asked]
    assert kinds.count("locate") <= 1
    assert not [k for k in kinds if k in ("identify", "compare")], (
        "re-seen familiar things are not asked about"
    )


def test_h_a_skipped_question_is_not_learned_or_asked_again_here(lesson):
    thing = lesson.thing(lesson.a)
    place = lesson.place(lesson.k1, 0)
    lesson.show(place, thing, skip=("identify",))
    with lesson.engine.repository.transaction() as db:
        assert not rows(db, "sightings")
    assert not lesson.engine.knowledge()["categories"], "a skipped question teaches nothing"
    _, asked = lesson.show(place, thing, skip=("identify",))
    assert not [q for q in asked if q.kind == "identify"], (
        "the same thing in the same place is not asked again"
    )
    saved = [q for q in lesson.engine.state().questions if q.kind == "identify" and q.deferred]
    assert len(saved) == 1, "it waits among the questions saved for later"


# Test I — contradictory evidence ------------------------------------------------------------------


def test_i_contradicting_answers_are_kept_and_clarified(lesson):
    thing = lesson.thing(lesson.a)
    other = list(lesson.world.categories)[2]
    legitimate_other = lesson.thing(other)
    lesson.show(lesson.place(lesson.k1, 1), legitimate_other)
    other_view = lesson.world.view_of(legitimate_other)
    assert top(lesson.probe(other_view)) == other
    # Two views of one individual, in two places and recordings; both questions answered only later.
    early, _ = lesson.show(lesson.place(lesson.k1, 0), thing, skip=("identify",))
    late, _ = lesson.show(lesson.place(lesson.k2, 0), thing, skip=("identify",))
    saved = [q for q in lesson.engine.state().questions if q.kind == "identify" and q.status == "open"]
    assert len(saved) == 2
    first = lesson.engine.answer(
        saved[0].id,
        TeachingReply(id="first", text=lesson.a, label=lesson.a, question_version=saved[0].version),
    )
    second = lesson.engine.answer(
        saved[1].id, TeachingReply(id="second", text=other, label=other, question_version=saved[1].version)
    )
    assert first["conflict"] is None and second["conflict"], "a disagreement is noticed"
    with lesson.engine.repository.transaction() as db:
        sightings = rows(db, "sightings")
        clarify = get(db, "questions", second["conflict"])
    assert len(sightings) == 3 and not any(s.get("withdrawn") for s in sightings), "nothing is discarded"
    assert clarify["kind"] == "clarify" and clarify["proposition"]["mode"] == "conflict"
    view = lesson.world.view_of(thing)
    unsure = lesson.probe(view)
    assert {h["label"] for h in unsure["hypotheses"][:2]} == {lesson.a, other}
    assert unsure["decision"] != "known", "while answers disagree, the learner is unsure"
    choice = next(o for o in clarify["proposition"]["options"] if o["id"] == "earlier")
    lesson.engine.answer(
        clarify["id"],
        TeachingReply(
            id="resolve", choice="earlier", text=choice["text"], question_version=clarify["version"]
        ),
    )
    with lesson.engine.repository.transaction() as db:
        sightings = rows(db, "sightings")
        withdrawn = [s for s in sightings if s.get("withdrawn")]
        moved = [
            b for b in rows(db, "beliefs") if b["predicate"] == "instance_of" and b["status"] == "contested"
        ]
    assert len(withdrawn) == 1 and withdrawn[0]["concepts"] == [concept(other)[0]]
    assert moved and moved[0]["history"], "the mistaken membership is contested with its history"
    assert top(lesson.probe(view)) == lesson.a
    assert top(lesson.probe(other_view)) == other, "revising the mistake leaves the real example recognizable"


# Test J — generality across invented worlds -------------------------------------------------------


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_j_held_out_individuals_of_taught_kinds_are_offered_and_untaught_kinds_are_asked(seed, tmp_path):
    lesson = Lesson(tmp_path, seed)
    names = list(lesson.world.categories)
    taught, untaught = names[:4], names[4:]
    kinds = list(lesson.world.kinds.values())
    home = {name: kinds[i % len(kinds)] for i, name in enumerate(names)}
    for round_ in range(3):
        for name in taught:
            lesson.show(lesson.place(home[name], round_ % 3), lesson.thing(name))
    proposals, silent_errors, untaught_known = [], 0, 0
    for name in taught + untaught:
        for i in range(3):
            thing = lesson.thing(name)
            view = lesson.world.view_of(thing)
            result = lesson.probe(view, lesson.teacher.places[lesson.place(home[name], i)["name"]])
            if name in taught:
                proposals.append(top(result) == name)
                silent_errors += result["decision"] == "known" and top(result) != name
            else:
                untaught_known += result["decision"] == "known"
    assert np.mean(proposals) >= 0.6, "held-out individuals of taught kinds are mostly offered correctly"
    assert silent_errors <= 1, "a confident wrong answer is rare"
    assert untaught_known <= 1, "something never taught is asked about, not silently named"


def test_j_how_often_a_kind_was_taught_does_not_decide_between_lookalikes(tmp_path):
    lesson = Lesson(tmp_path, 7)
    a_view = None
    for i in range(5):
        thing = (
            lesson.thing(lesson.a)
            if a_view is None
            else lesson.thing(lesson.a, view=lesson.world.like(a_view, 0.3))
        )
        lesson.show(lesson.place(lesson.k1, i % 3), thing)
        a_view = lesson.taught_view(lesson.a)
    lesson.show(lesson.place(lesson.k2, 0), lesson.thing(lesson.b, view=lesson.world.like(a_view, 0.3)))
    b_view = lesson.taught_view(lesson.b)
    neutral = lesson.probe(lesson.world.between(a_view, b_view, 0.45))
    a_p, b_p = probability(neutral, lesson.a), probability(neutral, lesson.b)
    # Five taught individuals against one: still about as likely, because count alone does not decide.
    # The probe resembles one of the five but not the others, and that weaker agreement across the
    # kind's individuals is evidence (appearance_log_lr), so the bound is not centred on count.
    assert 0.3 < a_p / (a_p + b_p) < 0.8


# Inspection, explanations and the reading of explanations -----------------------------------------


def test_explanations_name_only_the_evidence_that_was_used(lesson):
    teach_lookalikes(lesson)
    a_view = lesson.taught_view(lesson.a)
    k1_place = lesson.teacher.places[lesson.place(lesson.k1, 0)["name"]]
    result = lesson.probe(lesson.world.like(a_view, 0.5), k1_place)
    best = result["hypotheses"][0]
    used = [t for t in best["context"] if t["used"]]
    unused = [t for t in best["context"] if not t["used"]]
    assert len([t for t in used if t["cue"] in ("place", "kind", "scene", "taught")]) <= 1
    # Sentences about where come only from the cue that was used; the nearest example's place is
    # appearance evidence ("it resembles the one you showed me in ...") and may be named too.
    allowed = {t["label"] for t in used} | {best["appearance"]["nearest"].get("place")}
    for sentence in result["explanation"].split(". ")[1:]:
        if "seen" in sentence:
            assert any(label and label in sentence for label in allowed), sentence
    for term in unused:
        if not any(term["label"] in label for label in allowed if label):
            assert term["label"] not in result["explanation"]


def test_an_explanation_is_proposed_and_only_confirmed_facts_teach(lesson):
    varied = lesson.world.varied[0]
    lesson.show(lesson.place(lesson.k3, 0), lesson.thing(varied, variant=0))
    first_view = lesson.taught_view(varied)
    other = lesson.thing(varied, variant=1, view=lesson.world.like(first_view, 0.12))
    episode = "variant"
    lesson.teacher.show(episode, lesson.place(lesson.k1, 0), [other])
    teacher = lesson.teacher
    q = lesson.engine.state(episode).attention
    teacher.remember(q, lesson.engine.answer(q.id, teacher.reply(q, episode)))
    q = lesson.engine.state(episode).attention
    colours = lesson.world.categories[varied]["colours"]
    kind_one, kind_two = lesson.k3["name"], lesson.k1["name"]
    words = (
        f"They're both {varied}. The {colours[0]} one is common in {kind_one}s, "
        f"while these {colours[1]} ones are usually found in {kind_two}s."
    )
    result = lesson.engine.answer(
        q.id,
        TeachingReply(
            id="explained",
            text=words,
            label=varied,
            question_version=q.version,
            response="yes"
            if q.kind == "compare" or q.proposition.mode in ("confirm", "identity")
            else "answer",
        ),
    )
    proposal = result["interpretation"]
    places = {f["place"]: f for f in proposal["facts"] if f["type"] == "typically_in"}
    assert set(places) == {kind_one + "s", kind_two + "s"}
    # "the <colour> one" and "these <colour> ones" are told apart by the measured colours.
    first_individual = next(e["id"] for e in lesson.engine.memory.entities("object") if e["label"] == varied)
    assert places[kind_one + "s"]["about"]["entity_id"] == first_individual
    assert places[kind_two + "s"]["about"]["side"] == "current"
    # The reading shows which earlier one it matched, by its measured look and where it was seen.
    earlier = places[kind_one + "s"]["about"]
    assert colours[0] in earlier["looks"] and earlier["seen_in"]
    # The confirmed tendency was about "these ... ones": it applies to things that look like them.
    current = result["entity_id"]
    current_view = next(e for e in lesson.engine.memory.entities("object") if e["id"] == current)["examples"][
        0
    ]
    probe_view = lesson.world.like(np.asarray(current_view["features"]), 0.5)
    k1_place = lesson.teacher.places[lesson.place(lesson.k1, 0)["name"]]
    before = lesson.probe(probe_view, k1_place)
    assert not any(t["cue"] == "taught" for h in before["hypotheses"] for t in h["context"]), (
        "a proposal teaches nothing"
    )
    # The teacher keeps one fact as read and points the other at the thing in view instead.
    chosen = {places[kind_two + "s"]["id"]: None, places[kind_one + "s"]["id"]: "current"}
    lesson.engine.confirm_interpretation(proposal["id"], chosen, TeachingReply(id="ok", text="yes"))
    after = lesson.probe(probe_view, k1_place)
    taught = [
        t for h in after["hypotheses"] if h["label"] == varied for t in h["context"] if t["cue"] == "taught"
    ]
    assert taught and taught[0]["strength"] == "usually"
    with lesson.engine.repository.transaction() as db:
        record = get(db, "interpretations", proposal["id"])
        repointed = next(
            b
            for b in rows(db, "beliefs")
            if b["id"] in record["beliefs"] and b["value"] == concept(kind_one + "s")[0]
        )
    assert repointed["instance_id"] == current, "the teacher's choice of referent is the one kept"
    assert record["status"] == "confirmed"
    assert {f["status"] for f in record["facts"] if f["id"] not in chosen} == {"not confirmed"}


def test_a_property_becomes_common_only_when_several_individuals_share_it(lesson):
    name = list(lesson.world.categories)[2]
    colour = lesson.world.categories[name]["colours"][0]
    first = None
    for i in range(3):
        # Each individual looks different enough to be asked about (and so taught).
        thing = (
            lesson.thing(name) if first is None else lesson.thing(name, view=lesson.world.like(first, 0.2))
        )
        lesson.show(lesson.place(lesson.k1, i), thing)
        first = lesson.taught_view(name)
        feature = next(f for f in lesson.card(name)["features"] if f["feature"] == "colour")
        assert feature["scope"] == ["one individual", "so far", "common"][i]
    odd = lesson.thing(name, view=lesson.world.like(first, 0.2))
    odd["colour"] = next(c for c in ["red", "blue", "green"] if c != colour)
    lesson.show(lesson.place(lesson.k2, 0), odd)
    feature = next(f for f in lesson.card(name)["features"] if f["feature"] == "colour")
    assert feature["values"][colour] == 3 and feature["scope"] in ("common", "varies")


def test_places_nest_and_their_kinds_are_context(tmp_path):
    engine = WorldEngine(MemoryRepository(tmp_path))
    engine.create_episode("r", mode="recall")
    engine.observe(
        ObservationEnvelope(
            id="o",
            episode_id="r",
            source_id="s",
            sensor_id="c",
            clock_id="s",
            timestamp=0,
            modality="vision",
            features=[1.0, 0, 0],
            encoder="test",
        )
    )
    question = engine.state("r").attention
    engine.answer(
        question.id,
        TeachingReply(
            id="where",
            text="the north wing pantry, a pantry in the Elm Street hall",
            label="north wing pantry",
            kind="pantry",
            part_of="Elm Street hall",
        ),
    )
    places = {p["label"]: p for p in engine.knowledge()["places"]}
    assert places["north wing pantry"]["kinds"] == ["pantry"]
    assert places["north wing pantry"]["part_of"] == ["Elm Street hall"]
    with engine.repository.transaction() as db:
        snapshot = engine._knowledge(db)
        context = {snapshot.label(c) for c in snapshot.place_concepts(places["north wing pantry"]["id"])}
    assert {"pantry", "north wing pantry", "Elm Street hall"} <= context


def test_a_second_outline_of_a_thing_just_taught_is_not_asked_about(lesson):
    thing = lesson.thing(lesson.a)
    view = lesson.world.view_of(thing)
    # Two outlines of one thing that differ too much to be merged as one question (a whole and a part).
    again = dict(thing, view=lesson.world.like(view, 0.7))
    first = dict(thing, view=view)
    episode = "two-outlines"
    lesson.teacher.show(
        episode,
        lesson.place(lesson.k1, 0),
        [first, again],
        positions={0: [0.05, 0.1, 0.3, 0.4], 1: [0.6, 0.5, 0.3, 0.4]},
    )
    question = lesson.engine.state(episode).attention
    lesson.teacher.remember(
        question, lesson.engine.answer(question.id, lesson.teacher.reply(question, episode))
    )
    question = lesson.engine.state(episode).attention
    assert question.kind == "identify"
    lesson.engine.answer(question.id, lesson.teacher.reply(question, episode))
    others = [
        q for q in lesson.engine.state(episode).questions if q.kind == "identify" and q.id != question.id
    ]
    assert [(q.status, q.reason) for q in others] == [("dismissed", "Recognized after your answer")]


def test_this_and_these_refer_to_what_is_in_view_even_when_a_colour_matches_another():
    from grounded_memory.world.interpretation import resolve, rules

    things = [
        dict(side="current", ref="current", words={"gray"}),
        dict(side="individual", ref="entity:x", words={"brown", "roll"}),
    ]
    facts = {
        f["subject"]: f
        for f in rules("These brown ones are often used in sheds, but the brown roll is kept indoors.")
        if f["type"] == "typically_in"
    }
    assert resolve("These brown ones", things)["ref"] == "current"
    assert resolve("the brown roll", things)["ref"] == "entity:x"
    assert (
        facts["These brown ones"]["strength"] == "usually" and facts["These brown ones"]["place"] == "sheds"
    )


def test_kinds_are_spoken_of_as_the_teacher_named_them():
    from grounded_memory.world.knowledge import kinds, phrase, spoken

    assert kinds("claw hammer", "a claw hammer") == "claw hammers" and kinds("paper towels") == "paper towels"
    # No evidence of how the teacher uses a name: it is quoted, not given a guessed article.
    assert kinds("stapler") == "“stapler”" and phrase("hole punch") == "“hole punch”"
    said = spoken("No, it’s toilet paper", "toilet paper")
    assert said == "toilet paper" and kinds("toilet paper", said) == "toilet paper"
    assert phrase("toilet paper", said) == "toilet paper"
    assert phrase("analog clock", spoken("an analog clock", "analog clock")) == "an analog clock"
    assert phrase("analog clock", spoken("analog clock, a kind of clock", "analog clock")) == "“analog clock”"
    assert spoken("hole punch", "hole punch") is None


def test_a_model_reading_is_kept_only_where_it_quotes_the_teacher_and_says_something():
    from grounded_memory.world.interpretation import rules, validate

    # Proposals a local language model actually returned for these sentences (gemma-4-12b, 2026-11-18).
    text = "No, that's a hole punch. This one has a lever on top, and the stapler doesn't."
    proposed = [
        dict(type="different_kinds", quote="No, that's a hole punch.", subject="that", category="hole punch"),
        dict(
            type="has_feature",
            quote="This one has a lever on top",
            subject="This one",
            feature="has a lever on top",
        ),
        dict(type="has_feature", quote="the stapler doesn't", subject="the stapler", feature="doesn't"),
        dict(type="typically_in", quote="in a drawer", subject="This one", place="a drawer"),
    ]
    kept = validate(text, proposed)
    assert [(f["type"], f["quote"]) for f in kept] == [
        ("different_kinds", "No, that's a hole punch."),
        ("has_feature", "This one has a lever on top"),
    ]
    assert (
        validate(
            "Sometimes, but it's more common in workshops.",
            [
                dict(
                    type="typically_in",
                    quote="it's more common in workshops",
                    subject="it",
                    place="workshops",
                ),
                dict(type="has_feature", quote="Sometimes", subject="it", feature="Sometimes"),
            ],
        )[0]["place"]
        == "workshops"
    )
    relations = [
        f for f in rules("It's part of the machine, attached to the front panel.") if f["type"] == "relation"
    ]
    assert [(f["predicate"], f["object"], f["subject"]) for f in relations] == [
        ("part of", "machine", "It"),
        ("attached to", "front panel", "It"),
    ]


def test_the_same_view_sent_again_after_teaching_is_a_retry_not_a_conflict(tmp_path):
    engine = WorldEngine(MemoryRepository(tmp_path))
    engine.create_episode("r", mode="recall")

    def view(matches):
        region = dict(
            id="r1", asset="r1.png", bbox=[0.2, 0.2, 0.3, 0.3], features=[1.0, 0, 0, 0], matches=matches
        )
        return ObservationEnvelope(
            id="frame-0",
            episode_id="r",
            source_id="clip",
            sensor_id="cam",
            clock_id="clip",
            timestamp=0,
            modality="vision",
            features=[0, 1.0, 0, 0],
            encoder="test",
            measurements=dict(regions=[region]),
        )

    assert engine.observe(view([]))
    # The adapter matched the region against memory again after something was taught meanwhile.
    assert engine.observe(view([dict(id="x", label="cup", appearance=0.9, score=0.9)])) is False


def test_a_name_typed_with_its_article_is_asked_about_with_it(tmp_path):
    engine = WorldEngine(MemoryRepository(tmp_path))

    def photo(name, features):
        engine.create_episode(name, mode="recall")
        region = dict(id=name, asset=name + ".png", bbox=[0.3, 0.3, 0.2, 0.2], features=features)
        engine.observe(
            ObservationEnvelope(
                id=name,
                episode_id=name,
                source_id=name,
                sensor_id="c",
                clock_id=name,
                timestamp=0,
                modality="vision",
                features=[0, 0, 1.0, 0],
                encoder="test",
                measurements=dict(regions=[region], still=True),
            )
        )
        place = engine.state(name).attention
        engine.answer(
            place.id,
            TeachingReply(
                id=name + "-where",
                text="the shed",
                label="the shed",
                question_version=place.version,
                entity_id=None if name == "one" else "new",
            ),
        )
        return engine.state(name).attention

    question = photo("one", [1.0, 0, 0, 0])
    engine.answer(
        question.id,
        TeachingReply(id="named", text="a stapler", label="a stapler", question_version=question.version),
    )
    # Resembling it without looking just like it: a guess to confirm. (At 0.3 one example is too weak
    # to guess from, since related kinds reach that too; the learner then asks whether it is the same kind.)
    again = photo("two", [0.5, 0.866, 0, 0])
    assert again.text == "Is this a stapler?"
