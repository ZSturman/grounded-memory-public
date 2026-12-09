"""Keep confirmed target choices with the teaching that authorized them."""

from ..proposal_ranking import SIGNATURE_VERSION
from .repository import meta, set_meta

KEY = "photo_preferences_v1"
LIMIT = 32


def signature(region):
    evidence = (region or {}).get("selection_signature") or {}
    if evidence.get("version") == SIGNATURE_VERSION and len(evidence.get("values", [])) == 9:
        return evidence["values"]
    return None


def same_extent(first, second):
    x, y, w, h = first
    a, b, c, d = second
    shared = max(0, min(x + w, a + c) - max(x, a)) * max(0, min(y + h, b + d) - max(y, b))
    return shared >= 0.82 * max(w * h, c * d)


def update_target(question, refinement):
    if refinement.get("reset") or refinement.get("replace"):
        question.pop("selection_retarget", None)
    if (
        refinement.get("different_object")
        and question.get("region", {}).get("selection")
        and signature(question["region"]) is not None
    ):
        question["selection_retarget"] = question["region"]


def record(db, question, observation, reply, result):
    displaced = question.get("selection_retarget")
    preferred = question.get("region")
    if not result.get("sighting_id") or not observation["measurements"].get("still"):
        return None
    if not displaced or not preferred or displaced["id"] == preferred["id"]:
        return None
    if same_extent(displaced["bbox"], preferred["bbox"]):
        return None
    before, after = signature(displaced), signature(preferred)
    scene, encoder = observation.get("features"), observation.get("encoder")
    if before is None or after is None or not scene or not encoder:
        return None
    evidence = dict(
        teaching_id=reply.id,
        question_version=question["version"],
        observation_id=observation["id"],
        source_id=observation["source_id"],
        encoder=encoder,
        scene=scene,
        preferred=after,
        displaced=before,
        preferred_asset=preferred["asset"],
        displaced_asset=displaced["asset"],
    )
    recent = [item for item in meta(db, KEY, []) if item["source_id"] != evidence["source_id"]]
    set_meta(db, KEY, [*recent[-(LIMIT - 1) :], evidence])
    return evidence
