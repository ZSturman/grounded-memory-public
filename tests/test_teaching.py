"""Acceptance of the teacher-facing loop: location first, recordings, kinds and configurable asking."""

import json
import math

import pytest
from grounded_memory.media import SceneCuts
from grounded_memory.store import MemoryRepository
from grounded_memory.world.contracts import ObservationEnvelope, SettingsChange, TeachingReply
from grounded_memory.world.engine import WorldEngine
from grounded_memory.world.recognition import known_thing, recognize
from grounded_memory.world.repository import get, meta, put, rows


@pytest.fixture
def learner(tmp_path):
    now = [100.0]
    engine = WorldEngine(MemoryRepository(tmp_path), clock=lambda: now[0])
    return engine, now


def look(
    engine, name, t, *, episode="r", clock="clip", source="clip.mp4", features=(1, 0, 0), regions=(),
    modality="vision", **m
):
    engine.observe(
        ObservationEnvelope(
            id=name,
            episode_id=episode,
            source_id=source,
            sensor_id=modality,
            clock_id=clock,
            timestamp=t,
            duration=0.5,
            modality=modality,
            features=list(features),
            encoder="test",
            evidence_refs=[name + ".jpg"] if modality == "vision" else [name + ".wav"],
            measurements=dict(m, regions=list(regions)),
        )
    )


def region(name, features):
    return dict(id=name, asset=name + ".png", bbox=[0.1, 0.1, 0.2, 0.2], salience=0.5, features=features)


def reply(name, text="", response="answer", **extra):
    return TeachingReply(id=name, text=text, response=response, **extra)


def active(engine, episode="r"):
    return engine.state(episode).attention


def test_recordings_ask_where_first_wait_for_the_teacher_and_do_not_time_out(learner):
    engine, now = learner
    engine.create_episode("r", mode="recall", origin="elsewhere")
    look(engine, "f0", 0, regions=[region("cup", [0, 1, 0])])
    look(engine, "f1", 1, regions=[region("cup", [0, 1, 0])])
    question = active(engine)
    assert question.kind == "locate" and question.text == "Where was this recorded?"
    assert engine.awaiting("r") == "location"
    # A recording is paced by its teacher: the place question does not expire unanswered.
    now[0] += 600
    assert active(engine).id == question.id
    engine.answer(question.id, reply("where", "A lab in Aachen"))
    assert engine.state("r").location.label == "lab in Aachen"
    assert engine.awaiting("r") is None
    # The next question follows at once instead of after a one-minute interruption budget.
    follow = active(engine)
    assert follow.kind == "identify" and follow.text == "What is this?"


def test_location_question_displaces_an_untouched_question(learner):
    engine, now = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench", applies_to="view"))
    for t in (1, 2):
        look(engine, f"f{t}", t, regions=[region("cup", [0, 1, 0])])
    assert active(engine).kind == "identify"
    now[0] += 30
    look(engine, "cut", 3, clock="clip#scene1", features=(0, 0, 1))
    assert active(engine).kind == "locate"
    assert engine.state("r").location.place_id is None
    # The displaced question waits its turn; it is not saved for later.
    waiting = [q for q in engine.state("r").questions if q.kind == "identify"]
    assert waiting[0].status == "open"


def test_a_scene_cut_reestablishes_place_unless_the_teacher_said_it_stays(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    first = engine.answer(active(engine).id, reply("where", "Workbench"))["entity_id"]
    look(engine, "f1", 1)
    look(engine, "cut1", 2, clock="clip#scene1", features=(0, 0, 1))
    state = engine.state("r")
    assert state.location.place_id is None and state.location.previous_place_id == first
    assert state.attention.kind == "locate"
    engine.answer(state.attention.id, reply("same", "Workbench, the whole video", entity_id=first,
                                            label="Workbench", applies_to="recording"))
    assert engine.state("r").location.place_id == first
    look(engine, "cut2", 3, clock="clip#scene2", features=(0, 1, 0))
    assert engine.state("r").location.place_id == first
    assert engine.awaiting("r") is None


def test_a_view_like_a_known_place_gets_a_chance_to_be_recognized_before_pausing(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    look(engine, "cut", 2, clock="clip#scene1", features=(0.95, 0.31, 0))
    assert engine.state("r").location.place_id is None
    assert engine.awaiting("r") is None
    for t in (3, 4, 5):
        look(engine, f"again{t}", t, clock="clip#scene1", features=(0.95, 0.31, 0))
    assert engine.state("r").location.certainty == "recognized"
    assert engine.awaiting("r") is None


def test_not_a_real_place_stops_place_learning_for_that_scene_only(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    bench = engine.answer(active(engine).id, reply("where", "Workbench"))["entity_id"]
    look(engine, "title", 2, clock="clip#scene1", features=(0, 0, 1))
    engine.answer(active(engine).id, reply("title-card", response="not_a_place"))
    state = engine.state("r")
    assert state.location.certainty == "not_a_place" and state.awaiting is None
    for t in (3, 4, 5, 6):
        look(engine, f"title{t}", t, clock="clip#scene1", features=(0, 0.2, 1))
    assert engine.state("r").location.certainty == "not_a_place"
    with engine.repository.transaction() as db:
        views = get(db, "episodes", "r")
        place = db.execute("SELECT payload FROM entities WHERE id=?", (bench,)).fetchone()[0]
    assert "title" not in place
    assert sum(q.kind == "locate" for q in engine.state("r").questions) == 2
    look(engine, "next", 7, clock="clip#scene2", features=(0, 1, 0))
    assert engine.state("r").attention.kind == "locate"
    assert views["depictions"] == ["clip#scene1"]


def test_live_capture_cannot_be_called_not_a_place(learner):
    engine, _ = learner
    engine.create_episode("live")
    look(engine, "f0", 0, episode="live")
    with pytest.raises(ValueError):
        engine.answer(active(engine, "live").id, reply("nope", response="not_a_place"))


def test_sounds_are_not_stored_as_views_of_a_place(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    place = engine.answer(active(engine).id, reply("where", "Workbench"))["entity_id"]
    for t in (1, 2, 3):
        look(engine, f"hum{t}", t, modality="audio", features=(0, 1), rms=0.1)
    with engine.repository.transaction() as db:
        examples = json.loads(db.execute("SELECT payload FROM entities WHERE id=?", (place,)).fetchone()[0])[
            "examples"
        ]
    assert all(not e.get("asset", "").endswith(".wav") for e in examples)


def test_unnamed_glimpses_are_neither_causes_nor_effects(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    for t in range(1, 30, 3):
        look(engine, f"move{t}", t, world_motion=0.1)
        look(engine, f"thing{t}", t + 1, regions=[region(f"part{t}", [0, 1, t])])
    beliefs = engine.state().beliefs
    assert not [b for b in beliefs if b.predicate == "transition" and b.value.startswith("region:")]
    assert not [q for q in engine.state("r").questions if q.kind == "intervene"]


def test_another_one_of_the_same_kind_is_a_new_individual(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Museum"))
    for t in (1, 2):
        look(engine, f"a{t}", t, regions=[region("wallclock", [0, 1, 0])])
    first = engine.answer(active(engine).id, reply("n1", "an analog clock"))
    assert first["label"] == "analog clock"
    # Resembling the clock without looking just like it: a category guess to confirm, not a fact.
    # (0.5 similar: at 0.3, one example is too weak to guess from, since related kinds reach that too.)
    for t in (3, 4):
        look(engine, f"b{t}", t, regions=[region("alarm", [0, 0.5, 0.866])])
    question = active(engine)
    assert question.text == "Is this an analog clock?"
    assert question.proposition.model_dump()["mode"] == "confirm"
    second = engine.answer(question.id, reply("n2", "Another one: an alarm clock", response="same_kind",
                                              label="alarm clock"))
    assert second["entity_id"] != first["entity_id"]
    kinds = [b for b in engine.state().beliefs if b.predicate == "kind_of"]
    assert [(b.subject_label, b.value_label) for b in kinds] == [("alarm clock", "analog clock")]


def test_foreground_teaching_preserves_legacy_examples_and_requires_box_agreement(tmp_path):
    engine = WorldEngine(MemoryRepository(tmp_path))

    def teach(name, label, box, foreground=None):
        engine.create_episode(name, mode="recall", origin="elsewhere")
        look(engine, name, 0, episode=name, clock=name, source=name)
        crop = dict(region(name, box), encoder="test")
        if foreground is not None:
            crop["foreground_v1"] = foreground
        engine.explicit_question(name, dict(id=f"question-{name}", region=crop, frame=f"{name}.jpg"))
        question = active(engine, name)
        result = engine.answer(question.id, reply(f"answer-{name}", label, entity_id="new",
                                                 question_version=question.version))
        return result["entity_id"]

    legacy_id = teach("older", "notebook", [0, 0, 1])
    teach("seed", "paper towel", [1, 0, 0], [1, 0, 0])
    corrected_id = teach("correction", "toilet paper", [0, 1, 0], [0, 1, 0])
    independent = dict(region("other-scene", [0.8, 0.6, 0]), encoder="test", foreground_v1=[0, 1, 0])
    old_crop = dict(region("older-revisit", [0, 0, 1]), encoder="test", foreground_v1=[0, 0, 1])

    def read(learner):
        with learner.repository.transaction() as db:
            memory = learner._knowledge(db)
        assert "foreground_v1" not in memory.examples_of(legacy_id)[0]
        assert memory.examples_of(corrected_id)[0]["foreground_v1"] == [0, 1, 0]
        box = {k: v for k, v in independent.items() if k != "foreground_v1"}
        assert recognize(memory, box)["hypotheses"][0]["label"] == "paper towel"
        result = recognize(memory, independent)
        assert result["hypotheses"][0]["label"] == "toilet paper"
        assert result["decision"] != "known"
        recalled = recognize(memory, old_crop)
        assert recalled["decision"] == "known"
        assert recalled["hypotheses"][0]["label"] == "notebook"
        return result

    assert read(engine) == read(WorldEngine(MemoryRepository(tmp_path)))


@pytest.mark.parametrize("legacy", [False, True])
def test_identity_rejection_keeps_the_category_and_both_individuals(tmp_path, legacy):
    engine = WorldEngine(MemoryRepository(tmp_path))
    a, b = [1, 0, 0], [0.74, math.sqrt(1 - 0.74**2), 0]

    def show(episode, room, scene, view):
        engine.create_episode(episode, mode="recall", origin="elsewhere")
        look(engine, episode, 0, episode=episode, clock=episode, source=episode, features=scene,
             regions=[region(episode, view)], still=True)
        question = active(engine, episode)
        if question.kind == "locate":
            engine.answer(question.id, reply("place-" + episode, room, question_version=question.version))
        return active(engine, episode)

    initial = show("first", "Workshop", (0, 0, 1), a)
    first = engine.answer(initial.id, reply("first-mug", "ceramic mug", question_version=initial.version))
    mistaken = show("second", "Kitchen", (0, 1, 0), b)
    assert mistaken.proposition.mode == "identity"
    assert mistaken.proposition.entity_id == first["entity_id"]
    rejected = engine.answer(mistaken.id, reply("wrong-mug", response="no",
                                              question_version=mistaken.version))["rejected"]
    with engine.repository.transaction() as db:
        counter = get(db, "sightings", rejected)
        assert counter["negative_for"] == []
        assert counter["rejected_instance_id"] == first["entity_id"]
        if legacy:
            counter["negative_for"] = [first["concept_id"]]
            del counter["rejected_instance_id"]
            put(db, "sightings", counter)

    engine = WorldEngine(MemoryRepository(tmp_path))
    follow = active(engine, "second")
    reading = engine.recognition_of(follow.id)
    assert reading["hypotheses"][0]["identity_state"] == "rejected"
    assert reading["hypotheses"][0]["counter"] is None
    assert follow.proposition.mode == "name"
    second = engine.answer(follow.id, reply("different-mug", "ceramic mug", question_version=follow.version))
    assert second["entity_id"] != first["entity_id"]
    assert second["concept_id"] == first["concept_id"]

    engine = WorldEngine(MemoryRepository(tmp_path))
    for episode, source, view, individual in [
        ("moved", "Breakfast room", [0.99, 0, 0.14], first),
        ("other-light", "Den", [0.74, 0.66, 0.13], second),
    ]:
        show(episode, source, (0, 0.6, 0.8), view)
        current = engine.observation(episode)["measurements"]["regions"][0]
        guess = current["recognition"]["hypotheses"][0]
        assert guess["concept_id"] == first["concept_id"]
        assert guess["instance_id"] == individual["entity_id"]
        assert known_thing(current)["entity_id"] is None
    card = next(c for c in engine.knowledge()["categories"] if c["label"] == "ceramic mug")
    assert not card["corrections"]


def test_two_simultaneous_lookalikes_do_not_identify_a_known_individual(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    features = [0, 1, 0]
    left = dict(region("left", features), encoder="test")
    right = dict(region("right", features), encoder="test", bbox=[0.6, 0.1, 0.2, 0.2])
    look(engine, "pair", 0, regions=[left, right], still=True)
    place = active(engine)
    engine.answer(place.id, reply("room", "Kitchen", question_version=place.version))
    ids = set()
    for target in (left, right):
        engine.explicit_question("r", dict(id="point-" + target["id"], region=target, frame="pair.jpg"))
        q = active(engine)
        result = engine.answer(q.id, reply("teach-" + target["id"], "a ceramic mug",
                                          question_version=q.version, entity_id="new"))
        ids.add(result["entity_id"])
    assert len(ids) == 2
    look(engine, "next", 2, regions=[left, right], still=True)
    observed = engine.observation("next")["measurements"]["regions"]
    assert len(observed) == 2
    for crop in observed:
        guess = crop["recognition"]["hypotheses"][0]
        assert guess["identity_state"] == "ambiguous"
        assert set(guess["matching_instances"]) == ids
        assert known_thing(crop) == dict(id=guess["concept_id"], label="ceramic mug", entity_id=None)


def test_two_kinds_of_clock_are_compared_and_their_difference_kept(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Museum"))
    for t in (1, 2):
        look(engine, f"a{t}", t, regions=[region("dial", [0, 1, 0])])
    analog = engine.answer(active(engine).id, reply("n1", "This is an analog clock"))
    for t in (3, 4):
        look(engine, f"d{t}", t, regions=[region("digits", [0, 0, 1])])
    digital = engine.answer(active(engine).id, reply("n2", "a digital clock"))
    question = active(engine)
    assert question.kind == "compare"
    assert question.text == (
        "You named a digital clock and an analog clock. Are both kinds of clock? What makes them different?"
    )
    assert question.evidence_refs == ["digits.png", "dial.png"]
    assert question.proposition.entity_id == digital["entity_id"]
    result = engine.answer(question.id, reply(
        "why", "Both tell the time; the analog one uses hands, the digital one shows numbers", response="yes"
    ))
    beliefs = {b.id: b for b in engine.state().beliefs}
    kinds = sorted((beliefs[i].subject_label, beliefs[i].value_label) for i in result["kind_of"])
    assert kinds == [("analog clock", "clock"), ("digital clock", "clock")]
    difference = beliefs[result["difference"]]
    assert difference.predicate == "differs_from" and "hands" in difference.value
    assert difference.model_dump()["other_label"] == "analog clock"
    assert difference.source.kind == "human"
    assert analog["entity_id"] != digital["entity_id"]


def test_a_kind_must_come_from_the_teachers_words(learner):
    engine, _ = learner
    with pytest.raises(ValueError):
        TeachingReply(id="x", text="a digital clock", kind="timer")
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Desk"))
    for t in (1, 2):
        look(engine, f"d{t}", t, regions=[region("digits", [0, 0, 1])])
    engine.answer(active(engine).id, reply("n", "a digital clock, a kind of clock",
                                            label="digital clock", kind="clock"))
    kinds = [(b.subject_label, b.value_label) for b in engine.state().beliefs if b.predicate == "kind_of"]
    assert kinds == [("digital clock", "clock")]


def test_settings_are_versioned_and_decide_what_is_asked(learner):
    engine, now = learner
    settings = engine.settings()
    assert settings["preset"] == "balanced" and settings["version"] == 1
    changed = engine.configure(SettingsChange(expected_version=1, ask_about=["places", "sounds"],
                                              teacher_id="tester"))
    assert changed["version"] == 2 and changed["preset"] == "custom" and changed["updated_by"] == "tester"
    with pytest.raises(ValueError):
        engine.configure(SettingsChange(expected_version=1, preset="quiet"))
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Desk"))
    for t in (1, 2):
        look(engine, f"d{t}", t, regions=[region("digits", [0, 0, 1])])
    # The question is kept, but things are not asked about under this policy.
    assert active(engine) is None
    assert [q.kind for q in engine.state("r").questions if q.status == "open"] == ["identify"]
    quiet = engine.configure(SettingsChange(expected_version=2, preset="quiet"))
    assert quiet["preset"] == "quiet" and quiet["max_object_questions_per_scene"] == 1
    with engine.repository.transaction() as db:
        history = meta(db, "settings_history")
    assert [(h["version"], h["by"]) for h in history] == [(2, "tester"), (3, "local-human")]


def test_live_capture_keeps_its_budget_but_an_answer_shortens_it(learner):
    engine, now = learner
    engine.create_episode("live")
    look(engine, "f0", 0, episode="live", regions=[region("cup", [0, 1, 0])])
    look(engine, "f1", 1, episode="live", regions=[region("cup", [0, 1, 0])])
    engine.answer(active(engine, "live").id, reply("where", "Kitchen"))
    assert active(engine, "live") is None
    now[0] += 6
    assert active(engine, "live").kind == "identify"
    now[0] += 21
    assert active(engine, "live") is None  # live capture still saves an untouched question for later


def test_recordings_do_not_move_the_body_and_elsewhere_places_stay_elsewhere(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall", origin="elsewhere")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Vienna museum"))
    with engine.repository.transaction() as db:
        assert meta(db, "last_location") is None
    engine.create_episode("home")
    assert engine.state("home").executive.mode == "EXPLORE"
    for t in (1, 2, 3, 4):
        look(engine, f"home{t}", t, episode="home", clock="phone")
    # A place seen only in a video from elsewhere is never where the body is.
    location = engine.state("home").location
    assert location.place_id is None and not location.candidates


def test_pending_expectations_from_an_ended_scene_are_unobserved(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0, brightness=0.1)
    engine.answer(active(engine).id, reply("where", "Lab"))
    look(engine, "flash", 1, brightness=0.9)
    explain = next(q for q in engine.state("r").questions if q.kind == "explain")
    engine.answer(explain.id, reply("why", "The lamp turns on and then it beeps", expected_event="beep",
                                    horizon_seconds=60))
    # Repeats within five seconds extend one event; a later flash triggers the taught expectation.
    look(engine, "dark", 10, brightness=0.1)
    look(engine, "flash2", 11, brightness=0.9)
    with engine.repository.transaction() as db:
        assert [p["status"] for p in rows(db, "predictions")] == ["pending"]
    look(engine, "cut", 13, clock="clip#scene1", features=(0, 0, 1))
    with engine.repository.transaction() as db:
        assert [p["status"] for p in rows(db, "predictions")] == ["unobserved"]


def test_scene_cuts_follow_dissolves_but_not_steady_footage():
    cuts = SceneCuts()
    steady = [[1, 0.02 * i, 0] for i in range(8)]
    assert [cuts.update(v)[1] for v in steady] == [False] * 8
    dissolve = [[0.8, 0, 0.6], [0.3, 0, 0.95], [0, 0, 1], [0, 0.05, 1], [0, 0.1, 1]]
    flags = [cuts.update(v)[1] for v in dissolve]
    assert flags.count(True) == 1 and cuts.index == 1


def test_frames_inside_a_dissolve_settle_before_they_count():
    cuts = SceneCuts(max_settle=4)
    for v in ([1, 0, 0], [1, 0.01, 0], [1, 0.02, 0]):
        cuts.update(v)
    assert not cuts.settling
    assert cuts.update([0, 0, 1])[1] and cuts.settling
    # Handheld motion that never looks steady stops counting as a transition after a few samples.
    for i in range(4):
        cuts.update([0, 0.3 * (i % 2), 1])
    assert not cuts.settling and cuts.index == 1


def test_title_cards_raise_no_questions_about_their_letters(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    look(engine, "card", 2, clock="clip#scene1", features=(0, 0, 1))
    engine.answer(active(engine).id, reply("title", response="not_a_place"))
    for t in (3, 4, 5):
        look(engine, f"letters{t}", t, clock="clip#scene1", features=(0, 0, 1), regions=[region("h", [0, 1, 0])])
    assert not [q for q in engine.state("r").questions if q.kind == "identify"]


def test_naming_the_same_place_again_supports_one_belief(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    bench = engine.answer(active(engine).id, reply("where", "Workbench"))
    look(engine, "cut", 2, clock="clip#scene1", features=(0, 0, 1))
    again = engine.answer(active(engine).id, reply("again", "Workbench", entity_id=bench["entity_id"],
                                                   label="Workbench"))
    assert again["belief_id"] == bench["belief_id"]
    named = [b for b in engine.state().beliefs if b.predicate == "named"]
    assert len(named) == 1 and {"where", "again"} <= set(named[0].supporting)


def test_a_movement_question_shows_where_the_movement_was(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    look(engine, "move", 1, world_motion=0.1, world_motion_box=[0.2, 0.3, 0.1, 0.1])
    question = active(engine)
    assert question.kind == "explain" and question.proposition.model_dump()["box"] == [0.2, 0.3, 0.1, 0.1]


def test_naming_a_thing_is_not_seeing_it_appear_and_routine_comings_go_unasked(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    for t in (1, 2):
        look(engine, f"cup{t}", t, regions=[region("cup", [0, 1, 0])])
    cup = engine.answer(active(engine).id, reply("cup", "a cup"))["entity_id"]
    known = dict(region("cup", [0, 1, 0]), matches=[dict(id=cup, label="cup", appearance=0.95, score=0.95)])
    look(engine, "recognized", 3, regions=[known])
    events = [e.label for e in engine.state("r").recent_events]
    assert "cup appeared" not in events
    for t in range(4, 12):
        look(engine, f"gone{t}", t)
    assert "cup is no longer visible" in [e.label for e in engine.state("r").recent_events]
    assert not [q for q in engine.state("r").questions if q.kind == "explain"]


def test_naming_one_outline_withdraws_overlapping_questions_from_the_same_frame(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    whole = dict(region("whole", [0, 1, 0]), bbox=[0.1, 0.1, 0.5, 0.5])
    part = dict(region("part", [0, 0, 1]), bbox=[0.2, 0.2, 0.2, 0.2])
    elsewhere = dict(region("other", [1, 0, 1]), bbox=[0.7, 0.7, 0.2, 0.2])
    for t in (1, 2):
        look(engine, f"f{t}", t, regions=[whole, part, elsewhere])
    first = active(engine)
    engine.answer(first.id, reply("named", "a laser module"))
    statuses = {q.region.id: (q.status, q.reason) for q in engine.state("r").questions if q.region}
    # Equal priority: the first outline proposed in the frame is asked first.
    assert first.region.id == "whole" and statuses["whole"][0] == "answered"
    assert statuses["part"] == ("dismissed", "Covered by your answer about the same area")
    assert statuses["other"][0] in ("open", "active")


def test_change_questions_are_phrased_plainly(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0, brightness=0.2)
    engine.answer(active(engine).id, reply("where", "Lab"))
    look(engine, "lamp", 1, brightness=0.9)
    assert active(engine).text == "The light changed suddenly. What happened?"


def test_place_comes_first_even_while_a_lookalike_scene_may_still_be_recognized(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    look(engine, "cut", 2, clock="clip#scene1", features=(0.95, 0.31, 0), world_motion=0.1)
    assert active(engine).kind == "locate"
    assert engine.awaiting("r") is None  # three looks for recognition before the recording pauses


def test_continuous_speech_does_not_ask_what_that_sound_is_again_and_again(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    engine.answer(active(engine).id, reply("where", "Workbench"))
    for t in range(1, 30):
        look(engine, f"voice{t}", t * 2, modality="audio", features=(1, (t % 7) * 0.5, t % 3), rms=0.05)
    sounds = [q for q in engine.state("r").questions if q.kind == "identify" and q.proposition.modality == "audio"]
    assert len(sounds) == engine.settings()["max_object_questions_per_scene"]


def test_an_unusable_frame_raises_no_movement_before_the_place_is_asked(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "dark0", 0, local_motion=0.0)
    engine.observe(
        ObservationEnvelope(
            id="dark1", episode_id="r", source_id="clip.mp4", sensor_id="vision", clock_id="clip",
            timestamp=0.5, duration=0.5, modality="vision", features=[1, 0, 0], encoder="test",
            quality=0.3, measurements=dict(local_motion=0.5),
        )
    )
    assert not [e for e in engine.state("r").recent_events if e.label == "Movement"]


def test_a_question_left_in_one_recording_does_not_block_the_next(learner):
    engine, _ = learner
    engine.create_episode("first", mode="recall")
    look(engine, "a0", 0, episode="first")
    left = active(engine, "first")
    engine.create_episode("second", mode="recall")
    look(engine, "b0", 0, episode="second", source="other.mp4", features=(0, 1, 0))
    asked = active(engine, "second")
    assert asked.kind == "locate" and asked.episode_id == "second"
    # The abandoned question waits in its own recording, still unanswered and not deferred.
    waiting = next(q for q in engine.state("first").questions if q.id == left.id)
    assert waiting.status in ("open", "active") and not waiting.deferred


def test_live_capture_keeps_the_single_interruption_slot(learner):
    engine, _ = learner
    engine.create_episode("live")
    look(engine, "l0", 0, episode="live")
    held = active(engine, "live")
    engine.create_episode("clip", mode="recall")
    look(engine, "c0", 0, episode="clip", source="other.mp4", features=(0, 1, 0))
    assert active(engine, "clip") is None
    assert active(engine, "live").id == held.id


def test_a_recording_reports_whether_it_watches_on_its_own(learner):
    engine, _ = learner
    engine.create_episode("r", mode="recall")
    look(engine, "f0", 0)
    assert engine.state("r").unattended is False and engine.awaiting("r") == "location"
    engine.control("r", "unattended")
    assert engine.state("r").unattended is True and engine.awaiting("r") is None
    engine.control("r", "attended")
    assert engine.state("r").unattended is False and engine.awaiting("r") == "location"
