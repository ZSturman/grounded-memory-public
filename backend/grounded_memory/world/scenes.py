"""Place-kind hypotheses from co-visible objects, separate from concrete-place localization."""

from collections import defaultdict
from itertools import combinations

from ..spatial import image_relations, same_thing
from .knowledge import phrase


def arrangements(regions):
    """Return distinct pairs and their image-plane relationships from one frozen view."""
    by_id = {r["id"]: r for r in image_relations([dict(r) for r in regions])}
    for a, b in combinations(sorted(by_id.values(), key=lambda r: r["category"]), 2):
        if a["category"] == b["category"] or same_thing(a["bbox"], b["bbox"]) or same_thing(b["bbox"], a["bbox"]):
            continue
        pairs = (a["category"], b["category"])
        relation = next((r["predicate"] for r in a["relations"] if r["other"] == b["id"]), None)
        yield pairs, relation


def confirmed_objects(snapshot, sightings):
    """Only active, independently named objects can contribute training labels."""
    for s in sightings:
        member = snapshot.instances.get(s.get("entity_id"))
        if not member or s.get("withdrawn") or not s.get("region_id") or not s.get("bbox"):
            continue
        categories = {snapshot.canon(c) for c in s["concepts"]} & member["concepts"]
        if len(categories) == 1:
            yield s, next(iter(categories))


class SceneProfiles:
    def __init__(self, db, snapshot, sightings):
        # Learn only from a place answer attached to the exact view, not from a location estimate
        # (even a high-confidence one) or from the names of inferred neighbours.
        confirmed_places = dict(db.execute("""
            SELECT view.value, json_extract(t.payload, '$.result.entity_id')
            FROM world_teachings t JOIN world_questions q
              ON q.id = json_extract(t.payload, '$.question_id'),
              json_each(q.payload, '$.observation_ids') view
            WHERE json_extract(q.payload, '$.kind') = 'locate'
              AND json_extract(t.payload, '$.result.entity_id') IS NOT NULL
            ORDER BY t.rowid
        """))
        views = defaultdict(dict)
        for s, category in confirmed_objects(snapshot, sightings):
            view = s["observation_id"]
            place = confirmed_places.get(view)
            if not place or place != s.get("place_id") or not s.get("source_id"):
                continue
            region = dict(id=s["region_id"], bbox=s["bbox"], category=category)
            views[view, place, s["source_id"]][region["id"]] = region

        supports = defaultdict(set)
        for (_, place, source), regions in views.items():
            for pair, relation in arrangements(regions.values()):
                for kind in snapshot.place_concepts(place):
                    supports[pair, kind, None].add((place, source))
                    if relation:
                        supports[pair, kind, relation].add((place, source))
        self.counts = defaultdict(dict)
        for (pair, kind, relation), evidence in supports.items():
            places = {place for place, _ in evidence}
            sources = {source for _, source in evidence}
            if len(places) >= 2 and len(sources) >= 2:
                self.counts[pair][kind, relation] = len(places)

    def suggest(self, snapshot, observation, recognize):
        if not self.counts:
            return None
        regions = []
        for region in observation.measurements.get("regions", []):
            if not region.get("features") or not region.get("bbox"):
                continue
            # Deliberately omit location, scene embeddings and all neighbour hypotheses.
            guess = recognize(snapshot, dict(region, encoder=region.get("encoder") or observation.encoder), {})
            if guess["decision"] == "known":
                regions.append(dict(id=region["id"], bbox=region["bbox"], category=guess["concept_id"]))
        candidates = {}
        for pair, relation in arrangements(regions):
            counts = self.counts.get(pair, {})
            for (kind, detail), places in counts.items():
                if detail is not None:
                    continue
                related = bool(relation and counts.get((kind, relation)))
                # Saturate repeated examples. Use one strongest pair per kind to avoid counting
                # all pair combinations of the same few objects as independent evidence.
                weight = 2 + min(places, 4) + int(related)
                if kind not in candidates or weight > candidates[kind][0]:
                    candidates[kind] = weight, pair, places, relation if related else None
        total = 2 + sum(c[0] for c in candidates.values())  # leave probability mass for an unfamiliar kind
        if not candidates:
            return None
        kind = max(candidates, key=lambda k: candidates[k][0])
        weight, pair, places, relation = candidates[kind]
        if weight / total < 0.6:
            return None
        label = snapshot.label(kind)
        return dict(
            concept_id=kind, label=label, phrase=phrase(label, snapshot.phrases.get(kind)),
            confidence=round(weight / total, 3), objects=[snapshot.label(c) for c in pair],
            places=places, relation=relation,
        )
