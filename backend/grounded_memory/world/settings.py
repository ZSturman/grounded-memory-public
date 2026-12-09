"""The teacher's configuration of how the learner asks and paces itself.

Settings are policy, not knowledge: they decide when and about what the learner asks, never what is
true. Every change is versioned and attributed, so a question can be traced to the policy that
produced it.
"""

from .contracts import ASK_ABOUT, LearnerSettings
from .repository import meta, set_meta

PRESETS = {
    # Few interruptions: places, sounds and events only, and only things that persist.
    "quiet": dict(
        question_interval_seconds=300,
        ask_about=["places", "sounds", "events"],
        min_sightings=3,
        max_object_questions_per_scene=1,
    ),
    "balanced": dict(
        question_interval_seconds=60,
        ask_about=list(ASK_ABOUT),
        min_sightings=2,
        max_object_questions_per_scene=3,
    ),
    # A lab partner: asks often and about anything new.
    "curious": dict(
        question_interval_seconds=20,
        ask_about=list(ASK_ABOUT),
        min_sightings=1,
        max_object_questions_per_scene=6,
    ),
}

# Which setting governs each question kind; identify depends on the modality asked about.
CATEGORY = dict(
    locate="places",
    explain="events",
    clarify="events",
    predict="events",
    intervene="causes",
    compare="comparisons",
    context="things",
    relation="things",
)


def current(db):
    return LearnerSettings.model_validate(meta(db, "settings") or {}).model_dump()


def update(db, change, now):
    settings = current(db)
    if change.expected_version != settings["version"]:
        raise ValueError("Settings changed meanwhile; review the current settings")
    values = change.model_dump(exclude_none=True, exclude={"expected_version", "teacher_id"})
    preset = values.pop("preset", None)
    if preset and preset != "custom":
        settings.update(PRESETS[preset])
    settings.update(values)
    # Editing any individual value makes the configuration custom.
    settings["preset"] = preset if preset and not values else "custom" if values else settings["preset"]
    settings.update(version=settings["version"] + 1, updated_by=change.teacher_id)
    validated = LearnerSettings.model_validate(settings).model_dump()
    set_meta(db, "settings", validated)
    history = meta(db, "settings_history", [])
    history.append(dict(at=now, by=change.teacher_id, version=validated["version"], change=values | (
        {"preset": preset} if preset else {}
    )))
    set_meta(db, "settings_history", history[-200:])
    return validated


def category(question):
    if question["kind"] == "identify":
        return "sounds" if question["proposition"].get("modality") == "audio" else "things"
    return CATEGORY.get(question["kind"], "events")


def enabled(settings, question):
    return category(question) in settings["ask_about"]
