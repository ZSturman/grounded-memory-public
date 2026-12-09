"""Recognition trials on real photos: a disposable learner sees freely licensed photos one at a time and a
scripted teacher answers its questions the way a person would.

Perception is the application's own: DINOv2 features for the whole photo and for the thing, and a SAM 2 outline
prompted by the teacher's pointing (the box in docs/TEST_IMAGES.json, as a click and a box would be in /teach).
Each photo is assessed before anything about it is taught (prequential evaluation): once its place is answered,
what the learner would say about the thing is recorded, and only then does the teacher answer what it asks. The
look-alike sequence also runs with every context cue disabled, to measure what context contributes.

This measures recognition and questioning on a few dozen real photos with the local models. It is not a benchmark
and not calibrated accuracy: photos are few, chosen by hand, and adjacent decisions are not independent. `--fetch`
explicitly downloads missing photos into build/test-images and verifies their checksums; nothing else uses the
Internet. Reports go to build/recognition-trials/.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "TEST_IMAGES.json"
sys.path.insert(0, str(ROOT / "backend"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(manifest, cache, manifest_name=MANIFEST.name):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "KEEP").write_text(f"Trial photos listed in docs/{manifest_name} (fetched with --fetch).\n")
    for key, image in manifest["images"].items():
        target = cache / image["file"]
        if target.exists() and digest(target) == image["sha256"]:
            continue
        print(f"fetching {key} ({image['license']})", flush=True)
        partial = target.with_suffix(".part")
        for attempt in range(5):
            done = subprocess.run(
                [
                    "curl",
                    "-sL",
                    "--fail",
                    "--max-time",
                    "120",
                    "-A",
                    "GroundedMemoryTrials/0.2 (local research test data)",
                    "-o",
                    str(partial),
                    image["url"],
                ]
            )
            if done.returncode == 0:
                break
            time.sleep(5 * (attempt + 1))
        if not partial.exists() or digest(partial) != image["sha256"]:
            partial.unlink(missing_ok=True)
            raise SystemExit(f"{key}: missing or changed at the source, so it is not used")
        partial.replace(target)
        time.sleep(1)


class Trial:
    """One disposable learner, real perception, and a teacher holding the answer key."""

    def __init__(self, manifest, cache, work, context=True):
        from grounded_memory.store import MemoryRepository
        from grounded_memory.world import recognition
        from grounded_memory.world.engine import WorldEngine

        self.manifest, self.cache, self.work = manifest, cache, work
        self.recognition = recognition
        self.saved = (recognition.CUE_LIMIT, recognition.CONTEXT_LIMIT)
        if not context:
            # Ablation: every context cue contributes nothing; appearance and counterexamples remain.
            recognition.CUE_LIMIT = recognition.CONTEXT_LIMIT = 0.0
        self.engine = WorldEngine(MemoryRepository(work / "data"))
        self.places = {}  # teacher's place id -> learner's place entity
        self.things = {}  # learner entity -> photo
        self.log = []

    def close(self):
        self.recognition.CUE_LIMIT, self.recognition.CONTEXT_LIMIT = self.saved

    def perceive(self, key):
        import cv2
        from grounded_memory import perception

        image = self.manifest["images"][key]
        path = self.cache / image["file"]
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        scene, encoder = perception.features(rgb)
        x, y, w, h = image["teacher"]["box"]
        prompt = dict(points=[[x + w / 2, y + h / 2, True]], box=[x, y, w, h])
        region = perception.segment(str(path), prompt, str(self.work))
        region.update(id=key, projection="unknown", sensor_id="photo")
        return scene, encoder, region

    def show(self, key):
        from grounded_memory.world.contracts import ObservationEnvelope

        scene, encoder, region = self.perceive(key)
        self.engine.create_episode(key, mode="recall", origin="elsewhere")
        self.engine.observe(
            ObservationEnvelope(
                id=key,
                episode_id=key,
                source_id=key,
                sensor_id="photo",
                clock_id=key,
                timestamp=0,
                duration=0.5,
                modality="vision",
                features=scene,
                encoder=encoder,
                measurements=dict(regions=[region], still=True),
            )
        )
        truth = self.manifest["images"][key]["teacher"]
        record = dict(photo=key, truth=truth["object"], kind=truth["kind"], questions=[])
        for _ in range(12):
            question = self.engine.state(key).attention
            if not question:
                break
            if question.kind != "locate" and "assessment" not in record:
                record["assessment"] = self.assess(key)
            body = self.reply(question, truth)
            result = self.engine.answer(question.id, body)
            if result.get("needs_clarification"):
                known = self.places.get(truth["place"]) if question.kind == "locate" else None
                body = body.model_copy(update=dict(id=uuid.uuid4().hex, entity_id=known or "new"))
                result = self.engine.answer(question.id, body)
            if question.kind == "locate" and result.get("entity_id"):
                self.places[truth["place"]] = result["entity_id"]
            record["questions"].append(
                dict(
                    kind=question.kind,
                    mode=question.proposition.mode,
                    text=question.text,
                    answer=body.label or body.choice or body.response,
                    result=result.get("label"),
                    explanation=(question.proposition.recognition or {}).get("explanation"),
                )
            )
        record.setdefault("assessment", self.assess(key))
        self.log.append(record)
        return record

    def assess(self, key):
        """What the learner makes of the thing now: its place known, nothing about the thing taught yet."""
        from grounded_memory.world import teaching
        from grounded_memory.world.recognition import recognize
        from grounded_memory.world.repository import get

        with self.engine.repository.transaction() as db:
            observation = get(db, "observations", key)
            episode = get(db, "episodes", key)
            region = observation["measurements"]["regions"][0]
            result = recognize(
                self.engine._knowledge(db),
                region,
                teaching.context_of(observation, region, episode["location"].get("place_id")),
            )
        top = result["hypotheses"][0] if result["hypotheses"] else None
        return dict(
            decision=result["decision"],
            top=top and top["label"],
            probability=round(top["probability"], 3) if top else 0.0,
            novel=round(result["novel"], 3),
            similarity=round(top["appearance"]["similarity"], 3) if top else None,
            offered=[h["label"] for h in result["hypotheses"][:2]],
            explanation=result["explanation"],
        )

    def reply(self, question, truth):
        from grounded_memory.world.contracts import TeachingReply

        p = question.proposition.model_dump()
        make = lambda **kw: TeachingReply(id=uuid.uuid4().hex, question_version=question.version, **kw)  # noqa: E731
        name = truth["object"]
        if question.kind == "locate":
            if truth["place"] is None:
                return make(response="unknown")
            known = self.places.get(truth["place"])
            if p.get("entity_id") and p.get("label"):
                return make(response="yes") if p["entity_id"] == known else make(response="no", text="No")
            return make(text=f"a {truth['kind']}", label=truth["kind"], entity_id=known)
        proposed = [c["label"] for c in p.get("proposed") or []]
        if question.kind == "identify" or (question.kind == "compare" and p.get("mode") == "same_kind"):
            mode = p.get("mode") or "name"
            if mode == "name" or not proposed:
                return make(text=name, label=name)
            if name in proposed:
                return make(text=name, label=name) if mode == "choose" else make(response="yes")
            return make(response="no", text=f"No — {name}", label=name)
        if question.kind == "clarify" and p.get("mode") == "conflict":
            keep = (
                next(o for o in p["options"] if o.get("keep") and self.label(o["keep"]) == name)
                if any(o.get("keep") and self.label(o["keep"]) == name for o in p["options"])
                else p["options"][-1]
            )
            return make(choice=keep["id"], text=keep["text"])
        if question.kind in ("context", "relation"):
            option = p["options"][1] if question.kind == "context" else p["options"][-2]
            return make(choice=option["id"], text=option["text"])
        return make(response="dismiss")

    def label(self, concept_id):
        with self.engine.repository.transaction() as db:
            return self.engine._knowledge(db).label(concept_id)


def outcome(record, taught_before):
    """How the learner handled a photo, judged against the teacher's answer key."""
    a, truth = record["assessment"], record["truth"]
    if truth not in taught_before:
        if a["decision"] == "known":
            return "named something new as a known thing"
        return (
            "asked about something new"
            if a["decision"] == "novel"
            else "asked, with a guess, about something new"
        )
    if a["decision"] == "known":
        return "named correctly without asking" if a["top"] == truth else "named wrongly without asking"
    if a["decision"] == "novel":
        return "asked what it is (did not recognize)"
    if a["top"] == truth:
        return "asked, offering the right kind first"
    return "asked, offering the right kind second" if truth in a["offered"] else "asked, with a wrong guess"


def run(manifest, cache, sequence, context=True):
    work = Path(tempfile.mkdtemp(prefix="grounded-recognition-"))
    trial = Trial(manifest, cache, work, context=context)
    taught, outcomes = set(), []
    try:
        for key in sequence:
            record = trial.show(key)
            record["outcome"] = outcome(record, taught)
            outcomes.append(record)
            taught.add(record["truth"])
            print(
                f"  {key:22s} {record['outcome']:42s} {record['assessment']['decision']:9s} "
                f"{record['assessment']['top'] or '-':14s} {record['assessment']['probability']:.2f}",
                flush=True,
            )
        knowledge = trial.engine.knowledge()
    finally:
        trial.close()
        shutil.rmtree(work, ignore_errors=True)
    return outcomes, knowledge


def summarize(outcomes):
    return Counter(o["outcome"] for o in outcomes)


def report(name, description, runs, knowledge, path):
    lines = [
        f"# Recognition trial: {name}",
        "",
        description,
        "",
        "Real photos and the local DINOv2-small and SAM 2.1-tiny models; the teacher's answers come from "
        "docs/TEST_IMAGES.json. Each photo was assessed after its place was answered and before anything about "
        "the thing was taught. Few hand-picked photos: indicative, not a calibrated accuracy.",
        "",
    ]
    for label, outcomes in runs.items():
        counts = summarize(outcomes)
        lines += [f"## {label}", "", "| outcome | photos |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in counts.most_common()]
        asked = sum(len([q for q in o["questions"] if q["kind"] != "locate"]) for o in outcomes)
        lines += [
            "",
            f"Questions about things: {asked} for {len(outcomes)} photos.",
            "",
            "| photo | truth | where | decision | first guess | p | similarity | outcome |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for o in outcomes:
            a = o["assessment"]
            lines.append(
                f"| {o['photo']} | {o['truth']} | {o['kind'] or '—'} | {a['decision']} | {a['top'] or '—'} | "
                f"{a['probability']:.2f} | {a['similarity'] if a['similarity'] is not None else '—'} | "
                f"{o['outcome']} |"
            )
        lines += ["", "What the learner said, in its own words, when it asked:", ""]
        for o in outcomes:
            q = next((q for q in o["questions"] if q["kind"] != "locate"), None)
            if q:
                lines.append(
                    f"- **{o['photo']}** — “{q['text']}” {q['explanation'] or ''} → teacher: {q['answer']}"
                )
        lines.append("")
    lines += ["## What the learner knows afterwards (with context)", ""]
    for card in knowledge.get("categories", []):
        where = ", ".join(
            f"{e['label']} {e['seen']}/{e['of']}"
            for e in card["environments"]
            if e["basis"] == "observed" and e["kind"] == "kind of place"
        )
        related = ", ".join(f"{r['relation']} {r['other']}" for r in card["related"])
        looks = ", ".join(
            f"{f['feature']}: {', '.join(f['values'])} ({f['scope']})"
            for f in card["features"]
            if f["basis"] == "measured"
        )
        lines.append(
            f"- **{card['label']}**: {len(card['individuals'])} individuals; where: {where or '—'}; "
            f"looks: {looks or '—'}; related: {related or '—'}; corrections: {len(card['corrections'])}; "
            f"exceptions: {len(card['exceptions'])}"
        )
    path.write_text("\n".join(lines) + "\n")
    path.with_suffix(".json").write_text(
        json.dumps(dict(runs=runs, knowledge=knowledge), indent=1, default=str)
    )


def main():
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenarios", nargs="*", metavar="SCENARIO", help=", ".join(manifest["scenarios"]))
    parser.add_argument("--fetch", action="store_true", help="download missing photos (uses the Internet)")
    parser.add_argument("--reports", default="build/recognition-trials")
    args = parser.parse_args()
    unknown = set(args.scenarios) - manifest["scenarios"].keys()
    if unknown:
        parser.error(f"unknown scenario: {', '.join(sorted(unknown))}")
    cache = ROOT / manifest["cache"]
    if args.fetch:
        fetch(manifest, cache)
    missing = [k for k, i in manifest["images"].items() if not (cache / i["file"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} photos are missing; run with --fetch first")
    reports = ROOT / args.reports
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "KEEP").write_text("Recognition trial reports cited in docs/RECOGNITION.md.\n")
    for scenario in args.scenarios or manifest["scenarios"]:
        spec = manifest["scenarios"][scenario]
        if scenario == "rolls":
            runs, kept = {}, None
            for label, context in (("With context", True), ("Ablation: context cues disabled", False)):
                print(f"[{scenario}] {label}", flush=True)
                runs[label], knowledge = run(manifest, cache, spec["sequence"], context)
                kept = kept or knowledge
            report(scenario, spec["description"], runs, kept, reports / f"{scenario}.md")
        else:
            order = spec["order"]
            taught = [
                k
                for i in range(max(len(order[c]) for c in spec["taught"]))
                for c in spec["taught"]
                if i < len(order[c])
                for k in [order[c][i]]
            ]
            untaught = [
                k
                for i in range(max(len(order[c]) for c in spec["untaught"]))
                for c in spec["untaught"]
                if i < len(order[c])
                for k in [order[c][i]]
            ]
            print(f"[{scenario}]", flush=True)
            outcomes, knowledge = run(manifest, cache, taught + untaught)
            report(
                scenario,
                spec["description"],
                {"Taught as they come, then never-taught kinds": outcomes},
                knowledge,
                reports / f"{scenario}.md",
            )
        print(f"report: {reports / (scenario + '.md')}")


if __name__ == "__main__":
    main()
