"""Select one automatic photo target from recognized discovery candidates."""

from .learning import entropy
from .localization import similarity
from .repository import rows


def choose(db, regions, place_id, *, ranked_only=False):
    # Use the visual leader as a reference even when it is already known. A weak
    # incidental object should not take its place simply because it is unfamiliar.
    subjects = [
        (region["selection"]["focus"], region)
        for region in regions
        if region.get("features") and isinstance((region.get("selection") or {}).get("focus"), (int, float))
    ]
    if ranked_only:
        # Respect the discovery order. A known, weak or already-examined leader ends the search.
        subjects = [(score, region) for score, region in subjects if region["selection"].get("rank") == 1]
    leading = [score for score, region in subjects if region["selection"].get("rank", 0) <= 3]
    if not leading:
        return None
    floor = max(0.45, max(leading) - 0.12)
    examined = rows(
        db, "questions",
        "json_extract(payload, '$.kind') IN ('identify', 'compare')"
        " AND json_extract(payload, '$.shown_at') IS NOT NULL"
        " AND json_extract(payload, '$.region') IS NOT NULL"
        " AND json_extract(payload, '$.proposition.place_id') IS ?",
        (place_id,),
    )
    candidates = []
    for subject, region in subjects:
        recognition = region.get("recognition") or {}
        selection = region["selection"]
        if selection.get("rank", 0) > 3 and not selection.get("preference"):
            continue  # Additional outlines enter the queue only with a matching confirmed retarget.
        if subject < floor or recognition.get("decision") == "known" or region.get("familiarity") == "fixture":
            continue
        previous = (q["region"] for q in examined)
        if any(
            old["id"] == region["id"]
            or (
                old.get("encoder") == region.get("encoder")
                and similarity(old.get("features", []), region["features"]) >= 0.90
            )
            for old in previous
        ):
            continue
        # Entropy can favor a useful clarification over an equally visible novel
        # object. Bound its influence so it cannot rescue a weak outline.
        uncertainty = 0.0 if ranked_only else min(1.0, entropy(recognition))
        candidates.append((subject + 0.08 * uncertainty, region))
    return max(candidates, key=lambda entry: entry[0])[1] if candidates else None
