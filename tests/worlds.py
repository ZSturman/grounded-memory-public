"""Generated worlds for learning tests: random names, kinds of thing, looks, places and kinds of place.

Nothing here is known to the learner. A world is drawn from a seed: invented category names, each
with one or more appearance variants; some pairs of categories look nearly alike; kinds of place with
several places each. Feature vectors have the pairwise similarity structure measured for DINOv2-small
views (another view of the same individual about 0.9, another individual of the same kind about
0.3 with a wide spread, a different kind about 0), so the learner's default calibration is exercised
as it would be on real views. They are not images: passing these tests says the learning logic
works, not that visual recognition does.

A `Teacher` answers the learner's questions from the world's ground truth, the way a patient person
would, and keeps count of what it was asked and how often the learner's proposals were right.
"""

import itertools
import math
import uuid

import numpy as np
from grounded_memory.world.contracts import ObservationEnvelope, TeachingReply

COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "white", "black", "gray"]
SYLLABLES = [
    "ba",
    "ko",
    "ri",
    "tam",
    "vel",
    "dru",
    "sin",
    "mo",
    "pex",
    "lu",
    "gor",
    "fi",
    "zan",
    "qui",
    "orb",
    "nel",
    "trap",
    "sa",
    "wen",
    "hux",
    "yol",
    "cre",
    "dap",
    "mir",
]
DIM = 96


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


class World:
    def __init__(self, seed, categories=6, lookalikes=1, variants=1, kinds=3, places_per_kind=2):
        self.rng = np.random.default_rng(seed)
        self.used = set()

        def direction():
            return unit(self.rng.normal(size=DIM))

        self.categories = {}
        for i in range(categories):
            name = self.name(2 if i % 2 else 1)
            self.categories[name] = dict(
                name=name, variants=[direction()], colours=[self.rng.choice(COLOURS)]
            )
        names = list(self.categories)
        self.lookalikes = []
        for a, b in list(zip(names[::2], names[1::2]))[:lookalikes]:
            # b looks nearly like a: appearance alone cannot tell them apart.
            self.categories[b]["variants"] = [unit(self.categories[a]["variants"][0] + 0.33 * direction())]
            self.categories[b]["colours"] = list(self.categories[a]["colours"])
            self.lookalikes.append((a, b))
        # The categories with several looks are ones without a look-alike.
        self.varied = names[len(names) - variants :] if variants else []
        for name in self.varied:
            first = self.categories[name]["variants"][0]
            self.categories[name]["variants"].append(unit(first + 1.2 * direction()))
            others = [c for c in COLOURS if c != self.categories[name]["colours"][0]]
            self.categories[name]["colours"].append(self.rng.choice(others))
        self.kinds = {}
        for _ in range(kinds):
            kind = self.name(1)
            prototype = direction()
            places = [
                dict(name=f"the {self.name(1)} {kind}", kind=kind, scene=unit(prototype + 0.45 * direction()))
                for _ in range(places_per_kind)
            ]
            self.kinds[kind] = dict(name=kind, places=places)
        self.individuals = itertools.count()

    def name(self, words):
        """An invented name; no two names share a word, so no kinship is implied by wording."""
        while True:
            parts = ["".join(self.rng.choice(SYLLABLES, size=self.rng.integers(2, 4))) for _ in range(words)]
            if len(set(parts)) == len(parts) and not set(parts) & self.used:
                self.used |= set(parts)
                return " ".join(parts)

    def individual(self, category, variant=0):
        """A new individual of a category: its own look, near its kind's."""
        prototype = self.categories[category]["variants"][variant]
        return dict(
            id=f"thing-{next(self.individuals)}",
            category=category,
            variant=variant,
            colour=self.categories[category]["colours"][variant],
            features=unit(prototype + 1.5 * unit(self.rng.normal(size=DIM))),
        )

    def like(self, vector, cos):
        """A direction exactly this similar to `vector` (for controlled situations)."""
        v = unit(vector)
        u = unit(self.rng.normal(size=DIM))
        u = unit(u - (u @ v) * v)
        return unit(cos * v + math.sqrt(1 - cos * cos) * u)

    def between(self, a, b, cos):
        """A view equally similar to two views (an appearance that cannot tell them apart)."""
        middle = unit(unit(a) + unit(b))
        return self.like(middle, cos / max(float(unit(a) @ middle), 1e-6))

    def view_of(self, thing):
        """One view of an individual (another view of the same one is about 0.9 similar)."""
        return unit(thing["features"] + 0.33 * unit(self.rng.normal(size=DIM)))

    def scene(self, place):
        return unit(place["scene"] + 0.3 * unit(self.rng.normal(size=DIM)))


class Teacher:
    """Answers from ground truth and keeps a transcript of what the learner asked."""

    def __init__(self, engine, world, typicality=None):
        self.engine, self.world = engine, world
        self.places = {}  # true place name -> learner entity id
        self.things = {}  # true individual id -> learner entity id
        self.transcript = []
        self.truth = {}  # question id -> what is really there
        self.typicality = typicality or {}

    def show(self, episode, place, things, *, t=0.0, live=False, positions=None):
        """One photo-like view: a place and the things in it. Returns the observation id."""
        if not live:
            self.engine.create_episode(episode, mode="recall")
        regions = []
        for i, thing in enumerate(things):
            box = (positions or {}).get(i) or [0.1 + 0.3 * i, 0.4, 0.2, 0.25]
            region_id = uuid.uuid4().hex[:12]
            view = thing.get("view")
            view = self.world.view_of(thing) if view is None else view
            # A measured colour, as the perception worker reports one; synthetic, like the features.
            look = dict(
                method="synthetic", colour=dict(name=thing.get("colour", "gray"), share=1.0, second=None)
            )
            regions.append(
                dict(
                    id=region_id,
                    asset=region_id + ".png",
                    bbox=box,
                    salience=0.5,
                    features=list(map(float, view)),
                    appearance=look,
                    described=[thing.get("colour", "gray")],
                )
            )
            self.truth[region_id] = thing
        name = uuid.uuid4().hex
        self.engine.observe(
            ObservationEnvelope(
                id=name,
                episode_id=episode,
                source_id=name if not live else episode,
                sensor_id="camera",
                clock_id=name if not live else episode,
                timestamp=t,
                duration=0.5,
                modality="vision",
                features=self.world.scene(place).tolist(),
                encoder="test",
                evidence_refs=[name + ".jpg"],
                measurements=dict(regions=regions, still=True),
            )
        )
        self.place_of = getattr(self, "place_of", {})
        self.place_of[episode] = place
        return name

    def answer_all(self, episode, limit=20, skip=()):
        """Answer every question the learner asks in this episode, as it asks them."""
        asked = []
        for _ in range(limit):
            question = self.engine.state(episode).attention
            if not question:
                break
            asked.append(question)
            body = self.reply(question, episode, skip)
            result = self.engine.answer(question.id, body)
            if result.get("needs_clarification"):
                thing = (
                    self.truth.get((question.region or {}).id if question.region else None)
                    if question.region
                    else None
                )
                same = self.things.get(thing["id"]) if thing else None
                body = body.model_copy(update=dict(id=uuid.uuid4().hex, entity_id=same or "new"))
                result = self.engine.answer(question.id, body)
            self.transcript.append(dict(question=question, reply=body, result=result))
            self.remember(question, result)
        return asked

    def reply(self, question, episode, skip=()):
        p = question.proposition.model_dump()
        make = lambda **kw: TeachingReply(id=uuid.uuid4().hex, question_version=question.version, **kw)  # noqa: E731
        if question.kind in skip:
            return make(response="later")
        if question.kind == "locate":
            place = self.place_of[episode]
            known = self.places.get(place["name"])
            if p.get("label") and p.get("entity_id"):
                return make(response="yes") if p["entity_id"] == known else make(response="no", text="No")
            return make(
                text=f"{place['name']}, a {place['kind']}",
                label=place["name"],
                kind=place["kind"],
                entity_id=known,
            )
        thing = self.truth.get(question.region.id) if question.region else None
        if question.kind in ("identify", "compare") and thing is None:
            return make(response="dismiss")
        if question.kind == "identify" or (question.kind == "compare" and p.get("mode") == "same_kind"):
            true = thing["category"]
            proposed = [c["label"] for c in p.get("proposed") or []]
            mode = p.get("mode") or "name"
            if mode == "name" or not proposed:
                return make(text=true, label=true, entity_id=self.things.get(thing["id"]))
            if true in proposed:
                if mode == "choose":
                    return make(text=true, label=true)
                if mode == "identity" and self.things.get(thing["id"]) == p.get("entity_id"):
                    return make(response="yes")
                return make(response="yes") if mode != "identity" else make(response="same_kind")
            return make(response="no", text=f"No — {true}", label=true)
        if question.kind == "clarify" and p.get("mode") == "conflict":
            # The world's truth decides which earlier answer was the mistake.
            truth = self.conflict_truth(p)
            return make(choice=truth, text=next(o["text"] for o in p["options"] if o["id"] == truth))
        if question.kind == "context":
            label = p["label"]
            strength = self.typicality.get((label, p.get("context_label")), "sometimes")
            return make(choice=strength, text=next(o["text"] for o in p["options"] if o["id"] == strength))
        if question.kind == "relation":
            return make(choice="near", text="They're just near each other")
        return make(response="dismiss")

    def conflict_truth(self, proposition):
        return getattr(self, "next_conflict", "now")

    def remember(self, question, result):
        if result.get("needs_clarification"):
            return
        if question.kind == "locate" and result.get("entity_id"):
            place = next((pl for pl in [self.place_of.get(question.episode_id)] if pl), None)
            if place:
                self.places[place["name"]] = result["entity_id"]
        elif question.region and result.get("entity_id"):
            thing = self.truth.get(question.region.id)
            if thing:
                self.things.setdefault(thing["id"], result["entity_id"])

    def asked(self, kind=None):
        return [t for t in self.transcript if kind is None or t["question"].kind == kind]
