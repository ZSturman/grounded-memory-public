"""Export a recognition parity fixture for the on-device (Swift) and browser (TypeScript) learners.

The real Python engine is taught a generated world by the scripted teacher (tests/worlds.py). At
checkpoints the raw memory that recognition reads (examples, sightings, places and their kinds) is
dumped together with the reference `recognize` output for a set of probe views. Ports rebuild their
own snapshot from the same raw records and must reproduce the decisions and probabilities.

Usage: uv run --no-sync python scripts/export_learner_fixture.py [output.json]
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from grounded_memory.store import MemoryRepository  # noqa: E402
from grounded_memory.world.engine import WorldEngine  # noqa: E402
from grounded_memory.world.knowledge import object_sightings  # noqa: E402
from grounded_memory.world.recognition import recognize  # noqa: E402
from worlds import Teacher, World  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "ios/Packages/GroundedKit/Tests/GroundedLearnerTests/Fixtures/parity.json"


def rounded(v):
    return [round(float(x), 7) for x in v]


def dump_memory(engine):
    with engine.repository.transaction() as db:
        entities = engine.memory.entities("object")
        examples = []
        for e in entities:
            for x in e.get("examples", []):
                if x.get("features") and x.get("encoder"):
                    examples.append(dict(id=x.get("id") or f"{e['id']}:{len(examples)}", instance=e["id"],
                                         features=rounded(x["features"]), encoder=x["encoder"],
                                         place_id=x.get("place_id")))
        snapshot = engine._knowledge(db)
        individuals = [dict(id=i, label=v["label"], concepts=sorted(v["concepts"]))
                       for i, v in snapshot.instances.items()]
        places = [dict(id=p, label=snapshot.label(p),
                       kinds=sorted(snapshot.canon(c) for c in snapshot.categories(e)))
                  for p, e in snapshot.places.items()]
        concepts = [dict(id=c, label=snapshot.label(c), phrase=snapshot.phrases.get(c),
                         domains=sorted(snapshot.domains.get(c, ())))
                    for c in snapshot.domains]
        sightings = []
        for s in object_sightings(db):
            sightings.append(dict(
                id=s["id"], observation_id=s["observation_id"], concepts=s["concepts"],
                negative_for=s["negative_for"], rejected_instance_id=s.get("rejected_instance_id"),
                place_id=s.get("place_id"), bbox=s.get("bbox"), withdrawn=bool(s.get("withdrawn")),
                features=rounded(s["features"]) if s.get("features") else None, encoder=s.get("encoder"),
                scene=rounded(s["scene"]) if s.get("scene") else None, scene_encoder=s.get("scene_encoder"),
                basis=s.get("basis", "taught"),
            ))
        return snapshot, dict(examples=examples, individuals=individuals, places=places,
                              concepts=concepts, sightings=sightings)


def summarize(result):
    return dict(
        decision=result["decision"],
        novel=result["novel"],
        hypotheses=[dict(
            concept_id=h["concept_id"], probability=h["probability"],
            similarity=h["appearance"]["similarity"], appearance_log_lr=h["appearance"]["log_lr"],
            context_log_lr=h["context_log_lr"], counter_log_lr=(h["counter"] or {}).get("log_lr", 0.0),
            identity_state=h["identity_state"], first_here=h["first_here"],
        ) for h in result["hypotheses"]],
        calibration=result.get("calibration"),
    )


def main():
    world = World(7, categories=6, lookalikes=1, variants=1, kinds=3, places_per_kind=2)
    names = list(world.categories)
    kinds = list(world.kinds.values())
    (a, b), = world.lookalikes
    # Each category has a home kind of place; the look-alikes live in different kinds.
    home = {name: kinds[i % 3] for i, name in enumerate(names)}
    home[b] = kinds[(names.index(a) + 1) % 3]
    unseen = names[-1]  # never taught: probes must call it new
    taught = [n for n in names if n != unseen]
    checkpoints, probes_rng = {4, 10, 18, 26}, np.random.default_rng(99)
    fixture = dict(source="tests/worlds.py World(7) taught through WorldEngine with the scripted Teacher",
                   encoder="test", checkpoints=[])
    with tempfile.TemporaryDirectory() as root:
        engine = WorldEngine(MemoryRepository(Path(root)))
        teacher = Teacher(engine, world)
        kept = {}
        for step in range(1, 27):
            name = taught[(step - 1) % len(taught)]
            # Re-show an individual every fourth step so identity evidence is exercised.
            if step % 4 == 0 and name in kept:
                thing = kept[name]
            else:
                thing = world.individual(name)
                kept.setdefault(name, thing)
            place = home[name]["places"][step % 2]
            if step in (13, 21):  # exceptions: a taught kind in another kind of place
                place = kinds[(kinds.index(home[name]) + 1) % 3]["places"][0]
            episode = f"step-{step}"
            teacher.show(episode, place, [thing])
            teacher.answer_all(episode)
            if step not in checkpoints:
                continue
            snapshot, memory = dump_memory(engine)
            probes = []
            for name_ in names:
                for where in (home[name_]["places"][0], kinds[(kinds.index(home[name_]) + 2) % 3]["places"][1]):
                    place_id = teacher.places.get(where["name"])
                    view = world.view_of(world.individual(name_))
                    scene = world.scene(where)
                    bbox = [0.4, 0.4, 0.2, 0.2] if probes_rng.random() < 0.7 else [0.1, 0.1, 0.7, 0.7]
                    probes.append(dict(truth=name_, features=rounded(view), scene=rounded(scene), bbox=bbox,
                                       place_id=place_id))
            # A view between the look-alikes, and a near-copy of a taught example (identity).
            if a in kept and b in kept:
                probes.append(dict(truth=None, features=rounded(world.between(kept[a]["features"], kept[b]["features"], 0.7)),
                                   scene=None, bbox=[0.4, 0.4, 0.2, 0.2], place_id=None))
            first = memory["examples"][0]
            probes.append(dict(truth=None, features=rounded(world.like(np.array(first["features"]), 0.95)),
                               scene=None, bbox=[0.4, 0.4, 0.2, 0.2], place_id=first["place_id"]))
            for probe in probes:
                result = recognize(snapshot, dict(id="probe", features=probe["features"], encoder="test",
                                                  bbox=probe["bbox"]),
                                   dict(place_id=probe["place_id"], scene=probe["scene"], scene_encoder="test"))
                probe["expected"] = summarize(result)
            fixture["checkpoints"].append(dict(step=step, memory=memory, probes=probes))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fixture, indent=1))
    decisions = [p["expected"]["decision"] for c in fixture["checkpoints"] for p in c["probes"]]
    print(f"wrote {OUT.relative_to(ROOT)}: {len(fixture['checkpoints'])} checkpoints, {len(decisions)} probes,",
          {d: decisions.count(d) for d in sorted(set(decisions))})


if __name__ == "__main__":
    main()
