"""Version two transport. Domain state is owned by WorldEngine, not request handlers."""

import hashlib
import io
import wave
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import Field

from .contracts import (
    BeliefRevision,
    Contract,
    LearnerSettings,
    ObservationEnvelope,
    SettingsChange,
    TeachingReply,
    WorldState,
)
from .engine import Conflict
from .sensing import audio_features


class EpisodeInput(Contract):
    mode: Literal["live", "recall"] = "live"
    # Whether a recording shows the learner's own surroundings or somewhere else; unknown if unset.
    origin: Literal["own", "elsewhere"] | None = None


class EpisodeOrigin(Contract):
    origin: Literal["own", "elsewhere"] | None


class EpisodeControl(Contract):
    # unattended: a recording keeps watching and saves its questions; attended: it waits again.
    action: Literal["pause", "resume", "stop", "unattended", "attended"]


class Playback(Contract):
    clock_id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    source_id: str | None = None


def router(engine, memory, dialogue):
    api = APIRouter(prefix="/api/v2")

    @api.post("/episodes")
    def create(body: EpisodeInput):
        episode = engine.create_episode(mode=body.mode, origin=body.origin)
        memory.save_session(
            dict(
                id=episode["id"],
                mode=body.mode,
                status="ready",
                created_at=episode["created_at"],
                context=None,
                question=None,
                latest=None,
                recordings=[],
                paused=False,
                world_version=2,
            )
        )
        return episode

    @api.get("/episodes")
    def episodes():
        from .repository import rows

        with engine.repository.transaction() as db:
            return rows(db, "episodes")

    @api.get("/world", response_model=WorldState)
    def world(episode_id: str | None = None):
        return engine.state(episode_id)

    @api.post("/episodes/{episode_id}/origin")
    def origin(episode_id: str, body: EpisodeOrigin):
        engine.set_origin(episode_id, body.origin)
        return {"saved": True}

    @api.get("/settings", response_model=LearnerSettings)
    def settings():
        return engine.settings()

    @api.put("/settings", response_model=LearnerSettings)
    def configure(body: SettingsChange):
        return engine.configure(body)

    @api.get("/knowledge")
    def knowledge(episode_id: str | None = None):
        """Places, things, kinds, differences and explanations as taught, with learning progress.

        With an episode, `recap` lists that recording's questions and the teacher's replies."""
        return engine.knowledge(episode_id)

    @api.get("/episodes/{episode_id}/state", response_model=WorldState)
    def state(episode_id: str):
        return engine.state(episode_id)

    @api.post("/episodes/{episode_id}/observations")
    def observe(episode_id: str, body: ObservationEnvelope):
        if body.episode_id != episode_id:
            raise ValueError("Episode does not match the observation")
        for ref in body.evidence_refs:
            if not ref or "/" in ref or "\\" in ref or not (memory.root / "assets" / ref).is_file():
                raise ValueError("Evidence must reference a retained local asset")
        try:
            return dict(accepted=engine.observe(body))
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    class InterpretationInput(Contract):
        text: str = Field(min_length=1, max_length=5000)

    @api.post("/questions/{question_id}/interpret")
    async def interpret(question_id: str, body: InterpretationInput):
        from .repository import get

        with engine.repository.transaction() as db:
            question = get(db, "questions", question_id)
        if not question:
            raise KeyError(question_id)
        try:
            return await dialogue.interpret_world(body.text, question["text"])
        except Exception as exc:
            raise HTTPException(
                503, "Local interpretation unavailable; your original answer can still be saved"
            ) from exc

    @api.post("/questions/{question_id}/answers")
    def answer(question_id: str, body: TeachingReply):
        if body.audio_ref and (
            "/" in body.audio_ref or not (memory.root / "assets" / body.audio_ref).is_file()
        ):
            raise ValueError("Voice evidence is missing")
        try:
            result = engine.answer(question_id, body)
            if not result.get("needs_clarification"):
                for session in memory.sessions():
                    if (session.get("question") or {}).get("id") == question_id:
                        session["question"] = None
                        memory.save_session(session)
            return result
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.post("/questions/{question_id}/touch")
    def touch(question_id: str):
        engine.touch(question_id)
        return {"saved": True}

    @api.get("/questions/{question_id}/recognition")
    def recognition(question_id: str):
        """Why the learner asked (the evidence when it asked), and how it reads the view now."""
        question = engine.question(question_id)
        if not question:
            raise KeyError(question_id)
        return dict(asked=question["proposition"].get("recognition"), now=engine.recognition_of(question_id))

    @api.get("/interpretations")
    def interpretations(episode_id: str | None = None):
        """Proposed readings of the teacher's explanations, awaiting review. None of them teach."""
        return engine.interpretations(episode_id)

    class Confirmation(Contract):
        id: str = Field(min_length=1, max_length=200)
        # Fact id -> what it refers to ("current", "other", "entity:<id>"), or null to keep the proposal's.
        facts: dict[str, str | None] = Field(default_factory=dict)
        teacher_id: str = Field(default="local-human", min_length=1, max_length=200)

    @api.post("/interpretations/{interpretation_id}/confirm")
    def confirm(interpretation_id: str, body: Confirmation):
        """The teacher's review: confirmed facts become beliefs; the rest stay unconfirmed proposals."""
        reply = TeachingReply(id=body.id, text="Confirmed reading", teacher_id=body.teacher_id)
        try:
            return engine.confirm_interpretation(interpretation_id, body.facts, reply)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.post("/teachings/{teaching_id}/interpret")
    async def interpret_teaching(teaching_id: str):
        """Ask the local language model for a reading of an explanation, as another proposal."""
        from .repository import get

        with engine.repository.transaction() as db:
            taught = get(db, "teachings", teaching_id)
            question = taught and get(db, "questions", taught["question_id"])
        if not taught:
            raise KeyError(teaching_id)
        try:
            facts = await dialogue.interpret_explanation(taught["text"] or "", question["text"])
        except Exception as exc:
            raise HTTPException(503, "Local interpretation unavailable; review the rule-based reading instead") from exc
        record = engine.add_interpretation(teaching_id, facts, "local-lm:" + dialogue.model)
        return record or dict(facts=[], reason="Nothing the model proposed quoted your words exactly")

    class SameKind(Contract):
        target: str
        reason: str = Field(default="", max_length=2000)
        teacher_id: str = Field(default="local-human", min_length=1, max_length=200)

    @api.post("/categories/{concept_id}/same_as")
    def same_kind_as(concept_id: str, body: SameKind):
        """Two names for one kind of thing. Retracting the belief separates them again."""
        return engine.same_kind_as(concept_id, body.target, body.teacher_id, body.reason)

    @api.post("/beliefs/{belief_id}/revisions")
    def revise(belief_id: str, body: BeliefRevision):
        try:
            return engine.revise(belief_id, body)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    @api.post("/episodes/{episode_id}/control")
    def control(episode_id: str, body: EpisodeControl):
        engine.control(episode_id, body.action)
        session = memory.session(episode_id)
        if body.action in ("pause", "resume"):
            session["paused"] = body.action == "pause"
        if body.action == "stop":
            session["status"] = "stopped"
        memory.save_session(session)
        return engine.state(episode_id)

    class SystemOutput(Contract):
        duration_seconds: float = Field(ge=0, le=300)

    @api.post("/output")
    def output(body: SystemOutput):
        engine.system_output(body.duration_seconds)
        return {"saved": True}

    @api.post("/episodes/{episode_id}/playback")
    def playback(episode_id: str, body: Playback):
        engine.playback(episode_id, body.clock_id, body.start, body.end, body.source_id)
        return {"saved": True}

    @api.post("/episodes/{episode_id}/audio")
    async def audio(
        episode_id: str,
        request: Request,
        observation_id: str,
        source_id: str,
        clock_id: str,
        timestamp: float,
        device_id: str = "phone",
        playback: bool = False,
    ):
        data = await request.body()
        if len(data) > 2_000_000:
            raise ValueError("Audio chunk too large")
        try:
            with wave.open(io.BytesIO(data)) as wav:
                if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                    raise ValueError("Send mono 16-bit PCM WAV")
                rate = wav.getframerate()
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(float) / 32768
        except (wave.Error, EOFError) as exc:
            raise ValueError("Invalid PCM WAV") from exc
        features, measurements, encoder = audio_features(samples, rate)
        # Content-addressing makes retries reuse the exact original evidence.
        asset = hashlib.sha256(data).hexdigest() + ".wav"
        (memory.root / "assets" / asset).write_bytes(data)
        sensor_id = memory.register_sensor(
            dict(modality="audio", source="native-pcm", device=device_id, sample_rate=rate)
        )
        envelope = ObservationEnvelope(
            id=observation_id,
            episode_id=episode_id,
            source_id=source_id,
            device_id=device_id,
            sensor_id=sensor_id,
            clock_id=clock_id,
            timestamp=timestamp,
            duration=measurements["duration"],
            modality="audio",
            evidence_refs=[asset],
            features=features,
            encoder=encoder,
            measurements=measurements,
            origin="system_playback" if playback else "sensor",
        )
        try:
            return dict(accepted=engine.observe(envelope))
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from exc

    return api
