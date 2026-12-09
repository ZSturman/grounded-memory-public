"""Recognition: interpret an observed region with what has been learned, without learning from it.

Candidates are learned categories. For each, evidence is combined as log-likelihood ratios against
"something else":

- appearance: similarity to the nearest taught example of the category. It is scored as the best of
  n comparisons, n being how many individuals of the category were taught, under both "it is one of
  these" and "it is something else", so a category taught more often is not favoured for that
  reason. The pairwise similarity distributions (same individual, another of the same kind, a
  different kind) are estimated from the learner's own taught examples, so the meaning of "0.6
  similar" is learned per encoder rather than fixed;
- counterexamples: a view the teacher said was *not* this category, when it looks just like the
  region, or when what it really was is not among the candidates (otherwise the other category's own
  examples already carry that evidence);
- context: where it was seen (the place, the kinds of place it belongs to, the look of the
  surroundings), what was around it and how it was placed relative to those things, from counted
  teacher-confirmed sightings with additive smoothing. Each cue and the total are capped, so context
  can tip an ambiguous appearance but never override a clear one, and a place never implies a thing.

"Something new" competes with every learned category. The prior over learned categories is
uniform: how often a category was taught does not make it more likely. Nothing here writes to
memory. The returned trace is the explanation shown to the teacher, so what is said is what was
computed.
"""

import json
import math
from collections import defaultdict

import numpy as np

from ..spatial import same_thing
from .knowledge import categories_of, concept, kinds, object_sightings, phrase, plural, structure
from .scenes import SceneProfiles, confirmed_objects

# Pairwise similarity distributions before the learner has its own: (mean, standard deviation) of
# the cosine between two DINOv2-small views. On 219 freely licensed photos of 7 kinds of thing,
# photos of the same kind measured a median of 0.18 (interquartile 0.06-0.36) and of different kinds
# 0.03 (-0.02-0.08); the nearest of about 30 same-kind photos was then 0.60, as the best-of-n model
# predicts. Consecutive views of one object stay near 0.9. The learner's own taught examples replace
# these, weighted by how many examples (not pairs) they come from.
DEFAULT_CALIBRATION = dict(instance=(0.88, 0.06), category=(0.20, 0.20), different=(0.03, 0.10))
# Different kinds that are related (jeans and trousers, a kettle and a mug) look more alike than
# unrelated ones, so "something else" is a mixture: the learned spread of unrelated kinds and, with
# this weight, related ones. Measured with DINOv2-small on the object-discovery development split
# (1,529 pairs of 28 labels): 63% at 0.04 +/- 0.06 and 37% at 0.21 +/- 0.13. The share reflects that
# split's mix of kinds; it is not a property of every home (docs/ON_DEVICE.md).
RELATED = (0.21, 0.133)
RELATED_SHARE = 0.37
PRIOR_WEIGHT = 6
MAX_PAIRS = 20000
INSTANCE_SHARE = 0.4  # how often a resembling view is the same individual rather than another one
NEW_CONCENTRATION = 3.0  # early on, most things are new; with many taught things, fewer are
MIN_NEW = 0.15
APPEARANCE_RANGE = (-6.0, 8.0)
COUNTER_TEMPERATURE = 0.05
CUE_LIMIT = math.log(3)
CONTEXT_LIMIT = math.log(6)
# Surroundings "look like" a sighting's when their scene embeddings are this similar (soft edge).
# DINOv2 whole photos of 23 rolls in their surroundings: same kind of place median 0.67, different
# kinds median 0.29 and 95th percentile 0.58. A development measurement, not a calibrated rate.
SCENE_MATCH = 0.65
SCENE_SOFTNESS = 0.05
SCENE_MAX_AREA = 0.35  # a region filling most of the view leaves no surroundings to compare
SMOOTHING = 1.0
# Decisions. Similarity is not calibrated certainty; these are posterior thresholds over learned
# categories plus "something new", from the evidence above.
KNOWN = 0.9
KNOWN_MARGIN = 0.5
AMBIGUOUS = 0.2
AMBIGUOUS_GAP = 0.35
SIMILAR = 0.15
CONTRARY = -0.5  # context evidence against a category at which confidence alone is not enough
TENDENCY = {"usually": math.log(2), "sometimes": 0.0, "rarely": math.log(0.5)}


def _norm(vector):
    v = np.asarray(vector, dtype=float).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-9)


def _lognormal(x, mean, sd):
    return -0.5 * ((x - mean) / sd) ** 2 - math.log(sd)


def _log_phi(z):
    return math.log(max(0.5 * math.erfc(-z / math.sqrt(2)), 1e-300))


def _log_best_of(x, n, mean, sd):
    """Log density of the largest of n similarities drawn from N(mean, sd)."""
    z = (x - mean) / sd
    return math.log(n) - 0.5 * z * z - math.log(sd) + (n - 1) * _log_phi(z)


def _different(x, mean, sd):
    """Log density and log CDF of similarity to a different kind: unrelated or related."""
    z1, z2 = (x - mean) / sd, (x - RELATED[0]) / RELATED[1]
    density = np.logaddexp(
        math.log(1 - RELATED_SHARE) - 0.5 * z1 * z1 - math.log(sd),
        math.log(RELATED_SHARE) - 0.5 * z2 * z2 - math.log(RELATED[1]),
    )
    cdf = np.logaddexp(math.log(1 - RELATED_SHARE) + _log_phi(z1), math.log(RELATED_SHARE) + _log_phi(z2))
    return float(density), float(cdf)


def _log_best_of_different(x, n, mean, sd):
    density, cdf = _different(x, mean, sd)
    return math.log(n) + density + (n - 1) * cdf


def appearance_log_lr(s, calibration, n=1, individual=True, second=None):
    """Log-likelihood ratio that a region belongs to a category (as one of its individuals again, or
    another of its kind) rather than to something else, from its similarity to the category's nearest
    taught example and, when the category has several individuals, to the nearest example of another
    of them. Both sides model these as the top two of n comparisons, so a view that resembles one
    member but none of the others (a kettle next to one mug among many) gains less than one the whole
    category agrees on. Monotone in both similarities."""
    if s is None:
        return 0.0
    n = max(1, int(n))
    m = n - 1
    pair = second if m >= 1 else None
    (mi, si), (mc, sc), (md, sd) = (calibration[k] for k in ("instance", "category", "different"))

    def ratio(x, y):
        same = math.log(1 - INSTANCE_SHARE) + _log_best_of(x, n, mc, sc)
        different = _log_best_of_different(x, n, md, sd)
        again = math.log(INSTANCE_SHARE) - 0.5 * ((x - mi) / si) ** 2 - math.log(si) if individual else None
        if y is not None:
            # The other n - 1 individuals: the best of them is y, below x unless x is this one again.
            kind = _log_best_of(y, m, mc, sc)
            same += kind - m * _log_phi((x - mc) / sc)
            different += _log_best_of_different(y, m, md, sd) - m * _different(x, md, sd)[1]
            again = again + kind if again is not None else None
        if again is not None:
            same = float(np.logaddexp(same, again))
        return same - different

    def floor(k):
        return md + sd * (0.0 if k == 1 else math.sqrt(2 * math.log(k)) * 0.7)

    # Below what a different kind typically reaches, the tails could turn back up; keep it monotone.
    x = max(s, floor(n))
    if pair is not None:
        y = min(max(pair, floor(m)), x)
        value = ratio(x, y) - (x - s) / sd - (y - pair) / sd
    else:
        value = ratio(x, None) - (x - s) / sd
    return float(np.clip(value, *APPEARANCE_RANGE))


def individual_share(s, calibration, n=1):
    """Of the ways this similarity fits the category, how much is "the same individual"."""
    (mi, si), (mc, sc) = calibration["instance"], calibration["category"]
    a = math.log(INSTANCE_SHARE) - 0.5 * ((s - mi) / si) ** 2 - math.log(si)
    b = math.log(1 - INSTANCE_SHARE) + _log_best_of(s, max(1, n), mc, sc)
    return float(1 / (1 + math.exp(min(50, b - a))))


def resemblance(s, calibration):
    """Words for a similarity, relative to what this learner has measured, not a percentage."""
    (mi, si), (mc, sc) = calibration["instance"], calibration["category"]
    if s >= mi - si:
        return "looks just like"
    if s >= mc + 1.5 * sc:
        return "closely resembles"
    if s >= mc + 0.5 * sc:
        return "resembles"
    return "slightly resembles"


def same_view(calibration):
    """A similarity at which two views look like the same individual."""
    mi, si = calibration["instance"]
    return mi - 2 * si


class Bank:
    """Taught views of one encoder: one row per example, with the categories of its individual."""

    def __init__(self, rows_):
        self.rows = rows_
        self.X = np.stack([_norm(r["features"]) for r in rows_])
        self.instance_ids = np.array([r.get("instance") or r["id"] for r in rows_], dtype=object)
        self.projection = np.array([r.get("projection") or "unknown" for r in rows_], dtype=object)
        self.members = defaultdict(lambda: np.zeros(len(rows_), bool))
        for i, r in enumerate(rows_):
            for c in r["concepts"]:
                self.members[c][i] = True

    def compatible(self, projection):
        if projection in (None, "unknown"):
            return np.ones(len(self.rows), bool)
        return (self.projection == "unknown") | (self.projection == projection)


class Snapshot:
    """What recognition may use, read once per knowledge version: taught examples per encoder,
    counterexamples, the category structure, counted contexts and self-calibrated similarity."""

    def __init__(self, db, entities):
        active, everything = structure(db)
        self.labels = {e["id"]: e["label"] for e in entities}
        for row in db.execute("SELECT id, label FROM entities WHERE kind='concept'"):
            self.labels[row[0]] = row[1]
        domains, self.phrases = {}, {}
        for row in db.execute("SELECT id, payload FROM entities WHERE kind='concept'"):
            payload = json.loads(row[1])
            domains[row[0]] = set(payload.get("domains", []))
            self.phrases[row[0]] = payload.get("phrase")
        self.alias = {}
        links, self.parents, self.part_of = defaultdict(set), defaultdict(set), defaultdict(set)
        self.tendencies, self.withdrawn = [], set()
        self.distinct, self.similar = defaultdict(set), defaultdict(set)
        self.relations = set()
        for b in everything:
            if b["predicate"] == "related" and b.get("relation_pair"):
                self.relations.add(frozenset(b["relation_pair"]))
        for b in active:
            if b["predicate"] == "same_as" and b["subject"].startswith("concept:"):
                self.alias[b["subject"]] = b["value"]
        # An individual whose membership was ever stated keeps only its current, uncontested ones;
        # one named before categories were explicit belongs to the category of its name.
        self.linked = {b["subject"] for b in everything if b["predicate"] == "instance_of"}
        for b in active:
            p, s, v = b["predicate"], b["subject"], b["value"]
            if p == "instance_of":
                if b["status"] == "active":
                    links[s].add(self.canon(v))
            elif p == "kind_of":
                self.parents[self.canon(s)].add(self.canon(v))
            elif p == "part_of":
                self.part_of[s].add(v)
            elif p == "typically_in" and b["source"].get("kind") == "human":
                self.tendencies.append(b)
            elif p in ("distinct_from", "similar_to"):
                target = self.distinct if p == "distinct_from" else self.similar
                target[self.canon(s)].add(self.canon(v))
                target[self.canon(v)].add(self.canon(s))
        for b in everything:
            if b["predicate"] == "typically_in" and b["status"] == "retracted":
                self.withdrawn.add((self.canon(b["subject"]), b["value"]))
        self.instance_links = links
        self.places = {e["id"]: e for e in entities if e["kind"] == "place"}
        # Individuals and their categories; a category implied by a more specific one is dropped.
        self.instances = {}
        self.examples = defaultdict(list)
        per_encoder = defaultdict(list)
        for entity in entities:
            if entity["kind"] != "object":
                continue
            concepts = self.specific({self.canon(c) for c in self.categories(entity)})
            self.instances[entity["id"]] = dict(label=entity["label"], concepts=concepts)
            self.examples[entity["id"]] = entity.get("examples", [])
            for example in entity.get("examples", []):
                if example.get("features") and example.get("encoder") and not example.get("excluded"):
                    per_encoder[example["encoder"]].append(
                        dict(
                            example,
                            instance=entity["id"],
                            concepts=concepts,
                        )
                    )
        self.banks = {enc: Bank(items) for enc, items in per_encoder.items() if self._consistent(items)}
        self.domains = domains
        self.calibration = {enc: calibrate(bank, self) for enc, bank in self.banks.items()}
        self.kinds = {enc: kind_spreads(bank, self.calibration[enc]) for enc, bank in self.banks.items()}
        self.foreground = {}
        for enc, bank in self.banks.items():
            indices = np.flatnonzero([bool(r.get("foreground_v1")) for r in bank.rows])
            if not len(indices):
                continue
            outlines = [dict(bank.rows[i], features=bank.rows[i]["foreground_v1"]) for i in indices]
            if self._consistent(outlines):
                pooled = Bank(outlines)
                self.foreground[enc] = (indices, pooled.X, calibrate(pooled, self))
        self._contexts(db)

    @staticmethod
    def _consistent(items):
        return len({len(i["features"]) for i in items}) == 1

    def canon(self, concept_id, seen=None):
        seen = seen or set()
        while concept_id in self.alias and concept_id not in seen:
            seen.add(concept_id)
            concept_id = self.alias[concept_id]
        return concept_id

    def ancestors(self, concept_id):
        found, stack = set(), list(self.parents.get(concept_id, ()))
        while stack:
            c = stack.pop()
            if c not in found:
                found.add(c)
                stack.extend(self.parents.get(c, ()))
        return found

    def specific(self, concepts):
        broader = set().union(*(self.ancestors(c) for c in concepts)) if concepts else set()
        return frozenset(c for c in concepts if c not in broader)

    def related_pair(self, a, b):
        """Whether the teacher already related two categories (or individuals of them)."""
        return frozenset((self.canon(a), self.canon(b))) in self.relations

    def examples_of(self, entity_id):
        return self.examples.get(entity_id, [])

    def categories(self, entity):
        if entity["id"] in self.linked:
            return set(self.instance_links.get(entity["id"], ()))
        return categories_of(entity, {})

    def label(self, entity_or_concept):
        return self.labels.get(entity_or_concept, entity_or_concept)

    def place_concepts(self, place_id):
        """Kinds of place a place belongs to, including those of the places it is part of."""
        if not place_id:
            return set()
        found, stack, seen = set(), [place_id], set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            entity = self.places.get(current)
            if entity:
                for c in self.categories(entity):
                    c = self.canon(c)
                    found |= {c} | self.ancestors(c)
            stack.extend(self.part_of.get(current, ()))
        return found

    def _contexts(self, db):
        """Count, from teacher-confirmed sightings, in which contexts each category was seen."""
        self.concept_counts = defaultdict(int)
        self.cue_counts = defaultdict(lambda: defaultdict(int))
        self.cue_totals = defaultdict(int)
        self.cue_values = defaultdict(set)
        self.scenes = []
        self.total = 0
        counter_rows = defaultdict(list)
        identity_counter_rows = defaultdict(list)
        sightings = object_sightings(db)
        taught_regions, taught_outlines = {}, defaultdict(set)
        for sighting, category in confirmed_objects(self, sightings):
            key = sighting["observation_id"], sighting["region_id"]
            taught_regions[key] = {category}
            taught_outlines[*key, tuple(sighting["bbox"])].add(category)
        for s in sightings:
            if s.get("withdrawn"):
                continue
            if s.get("rejected_instance_id") and s.get("features") and s.get("encoder"):
                identity_counter_rows[s["encoder"], s["rejected_instance_id"]].append(s)
            if s["negative_for"] and s.get("features") and s.get("encoder"):
                rejected = {self.canon(c) for c in s["negative_for"]}
                taught_as = {self.canon(c) for c in s["concepts"]}
                if s.get("basis") == "rejected" and s.get("region_id"):
                    # A two-step correction has the same supervision as a single reply
                    # when both acts refer to the same immutable outline and observation.
                    outline = s["observation_id"], s["region_id"], tuple(s.get("bbox") or ())
                    confirmed = taught_outlines.get(outline, set())
                    if len(confirmed) == 1 and not confirmed & rejected:
                        taught_as = confirmed
                counter_rows[s["encoder"]].append(
                    dict(
                        id=s["id"],
                        features=s["features"],
                        projection=s.get("projection"),
                        concepts=frozenset(rejected),
                        taught_as=sorted(taught_as),
                        asset=s.get("asset"),
                    )
                )
            if not s["concepts"]:
                continue
            concepts = {self.canon(c) for c in s["concepts"]}
            expanded = set(concepts).union(*(self.ancestors(c) for c in concepts))
            self.total += 1
            for c in expanded:
                self.concept_counts[c] += 1
            cues = set()
            if s.get("place_id"):
                cues.add(("place", s["place_id"]))
                cues |= {("kind", k) for k in self.place_concepts(s["place_id"])}
            neighbours = {}
            for n in s.get("neighbours") or []:
                neighbours[n.get("region_id")] = taught_regions.get((s["observation_id"], n.get("region_id")), set())
                cues |= {("neighbour", c) for c in neighbours[n.get("region_id")]}
            for relation in s.get("relations") or []:
                for c in neighbours.get(relation.get("other"), ()):
                    cues.add(("relation", relation["predicate"] + ":" + c))
            for cue in cues:
                if cue[0] in ("place", "kind") and any((c, cue[1]) in self.withdrawn for c in concepts):
                    continue
                self.cue_totals[cue] += 1
                self.cue_values[cue[0]].add(cue[1])
                for c in expanded:
                    self.cue_counts[cue][c] += 1
            if s.get("scene") and s.get("scene_encoder") and s.get("bbox"):
                if s["bbox"][2] * s["bbox"][3] < SCENE_MAX_AREA:
                    self.scenes.append((expanded, _norm(s["scene"]), s["scene_encoder"]))
        self.counters = {enc: Bank(items) for enc, items in counter_rows.items() if self._consistent(items)}
        self.identity_counters = {
            key: Bank(items) for key, items in identity_counter_rows.items() if self._consistent(items)
        }
        self.scene_profiles = SceneProfiles(db, self, sightings)

    def cue(self, concept_id, kind, value):
        """Smoothed likelihood ratio of seeing this cue with the category versus with other ones."""
        n_c = self.concept_counts.get(concept_id, 0)
        n_not = self.total - n_c
        hits = self.cue_counts.get((kind, value), {}).get(concept_id, 0)
        hits_not = self.cue_totals.get((kind, value), 0) - hits
        values = len(self.cue_values.get(kind, set()) | {value})
        p = (hits + SMOOTHING) / (n_c + SMOOTHING * values)
        q = (hits_not + SMOOTHING) / (n_not + SMOOTHING * values)
        if not hits and not hits_not:
            p = q = 1.0  # nothing was ever confirmed here: no evidence for or against any kind of thing
        label = self.label(value.split(":", 1)[1] if kind == "relation" else value)
        return dict(
            cue=kind,
            value=value,
            label=label,
            phrase=phrase(label, self.phrases.get(value)) if kind == "kind" else label,
            relation=value.split(":", 1)[0] if kind == "relation" else None,
            log_lr=float(np.clip(math.log(p / q), -CUE_LIMIT, CUE_LIMIT)),
            seen=hits,
            of=n_c,
            others=hits_not,
            others_of=n_not,
        )


def _pair(a, b):
    return f"{a}|{b}" if a < b else f"{b}|{a}"


class _Samples:
    """Pairwise similarities with the independent things behind them. Views of one thing are not
    independent: every pair of individuals (or every individual, for its own views) counts once however
    many views of it were taught, and the evidence weighs as many observations as independent things
    took part. More views of the same things (a teacher confirming or correcting the same thing again)
    add pairs, not evidence."""

    def __init__(self):
        self.values, self.units, self.independent = [], [], set()

    def add(self, value, unit, independent):
        self.values.append(float(value))
        self.units.append(unit)
        self.independent |= set(independent)

    def shrink(self, prior):
        mean, sd = prior
        counts = defaultdict(int)
        for u in self.units:
            counts[u] += 1
        w = np.array([1 / counts[u] for u in self.units])
        x = np.asarray(self.values, dtype=float)
        weight = min(len(x), len(self.independent))
        sample_mean = float((w * x).sum() / w.sum()) if len(x) else 0.0
        mu = (PRIOR_WEIGHT * mean + weight * sample_mean) / (PRIOR_WEIGHT + weight)
        spread = float((w * (x - mu) ** 2).sum() / w.sum()) if len(x) else 0.0
        var = (PRIOR_WEIGHT * (sd**2 + (mean - mu) ** 2) + weight * spread) / (PRIOR_WEIGHT + weight)
        return [float(mu), float(max(0.03, math.sqrt(var)))]


def calibrate(bank, snapshot):
    """Estimate the three pairwise similarity distributions from the learner's own taught examples:
    views of one individual, individuals of one kind (units: pairs of individuals, weighed by the
    individuals), and different kinds (units: pairs of individuals, weighed by the pairs of kinds)."""
    X, n = bank.X, len(bank.rows)
    samples = dict(instance=_Samples(), category=_Samples(), different=_Samples())
    kind_keys = ["+".join(sorted(r["concepts"])) for r in bank.rows]
    if n > 1:
        i, j = np.triu_indices(n, k=1)
        if len(i) > MAX_PAIRS:
            pick = np.random.default_rng(0).choice(len(i), MAX_PAIRS, replace=False)
            i, j = i[pick], j[pick]
        sims = np.einsum("ij,ij->i", X[i], X[j])
        expanded = [
            set(r["concepts"]).union(*(snapshot.ancestors(c) for c in r["concepts"])) for r in bank.rows
        ]
        for a, b, value in zip(i, j, sims):
            ia, ib = bank.instance_ids[a], bank.instance_ids[b]
            if ia == ib:
                samples["instance"].add(value, ia, [ia])
            elif bank.rows[a]["concepts"] & bank.rows[b]["concepts"]:
                samples["category"].add(value, _pair(ia, ib), [ia, ib])
            elif not (expanded[a] & expanded[b]):
                samples["different"].add(value, _pair(ia, ib), [_pair(kind_keys[a], kind_keys[b])])
            # else related through a broader kind: neither the same kind nor a different one
    result = {name: samples[name].shrink(prior) for name, prior in DEFAULT_CALIBRATION.items()}
    # Keep the order of the three; if taught examples do not separate kinds, appearance says little.
    result["category"][0] = min(result["category"][0], result["instance"][0] - 0.05)
    result["different"][0] = min(result["different"][0], result["category"][0] - 0.02)
    result["samples"] = {k: len(v.values) for k, v in samples.items()}
    return result


def kind_spreads(bank, pooled):
    """Each category's own spread of similarity between its individuals, shrunk toward the pooled
    category spread by how many individuals take part. Mugs look more alike than toys."""
    result = {}
    for c, mask in bank.members.items():
        idx = np.flatnonzero(mask)
        x = _Samples()
        for k, a in enumerate(idx):
            for b in idx[k + 1 :]:
                ia, ib = bank.instance_ids[a], bank.instance_ids[b]
                if ia != ib:
                    x.add(bank.X[a] @ bank.X[b], _pair(ia, ib), [ia, ib])
        if not x.values:
            continue
        mu, sd = x.shrink(pooled["category"])
        result[c] = [float(max(min(mu, pooled["instance"][0] - 0.05), pooled["different"][0] + 0.02)), sd]
    return result


def kind_calibration(snapshot, encoder, concept_id):
    """The pooled calibration with one category's own spread, if it has one."""
    calibration = snapshot.calibration[encoder]
    spread = snapshot.kinds.get(encoder, {}).get(concept_id)
    return dict(calibration, category=spread) if spread else calibration


def recognize(snapshot, region, context=None):
    """Candidate categories for a region with meaningful uncertainty and the evidence behind each."""
    context = context or {}
    encoder = region.get("encoder")
    bank = snapshot.banks.get(encoder)
    features = np.asarray(region.get("features") or [], dtype=float)
    result = dict(decision="novel", hypotheses=[], novel=1.0, encoder=encoder, concept_id=None)
    candidates = [
        c
        for c in (bank.members if bank else {})
        if "place" not in snapshot.domains.get(c, set()) or "object" in snapshot.domains.get(c, set())
    ]
    if bank is None or not candidates or not features.size or features.shape[0] != bank.X.shape[1]:
        result["explanation"] = explain(result, snapshot, None)
        return result
    f = _norm(features)
    sims = bank.X @ f
    compatible = bank.compatible(region.get("projection"))
    counters = snapshot.counters.get(encoder)
    counter_sims = counters.X @ f if counters is not None and counters.X.shape[1] == f.shape[0] else None
    calibration = snapshot.calibration[encoder]
    foreground = snapshot.foreground.get(encoder)
    pooled = np.asarray(region.get("foreground_v1") or [], dtype=float)
    foreground_sims = None
    if foreground is not None and pooled.shape == (foreground[1].shape[1],):
        indices, vectors, foreground_calibration = foreground
        foreground_sims = np.full(len(bank.rows), -np.inf)
        foreground_sims[indices] = vectors @ _norm(pooled)
    bbox = region.get("bbox") or [0, 0, 1, 1]
    surroundings = bbox[2] * bbox[3] < SCENE_MAX_AREA
    place = context.get("place_id")
    place_concepts = snapshot.place_concepts(place) if place else set()
    hypotheses = []
    for c in candidates:
        mask = bank.members[c] & compatible
        if not mask.any():
            continue
        masked = np.where(mask, sims, -np.inf)
        i1 = int(np.argmax(masked))
        s1, nearest = float(masked[i1]), bank.rows[i1]
        members = len({bank.instance_ids[i] for i in np.flatnonzero(mask)})
        # The nearest view of another individual of the category: whether the category agrees.
        others = mask & (bank.instance_ids != bank.instance_ids[i1])
        s2 = float(sims[others].max()) if others.any() else None
        kind = kind_calibration(snapshot, encoder, c)
        box_score = appearance = appearance_log_lr(s1, kind, n=members, second=s2)
        outline_similarity = None
        if foreground_sims is not None and np.isfinite(foreground_sims[mask]).all():
            outline_similarity = float(foreground_sims[mask].max())
            outline_score = appearance_log_lr(outline_similarity, foreground_calibration, n=members)
            # The two views of a crop are correlated. Average their evidence instead of adding it.
            appearance = (appearance + outline_score) / 2
        floor = calibration["category"][0] + 0.5 * calibration["category"][1]
        individuals = len({bank.instance_ids[i] for i in np.flatnonzero(mask & (sims >= floor))})
        share = individual_share(s1, calibration, members)
        # Multiple plausible individuals can support the same category. Similarity only nominates
        # an individual for confirmation, and a rejected look-alike cannot nominate that individual.
        matches = []
        if share >= 0.5:
            plausible = [i1, *np.flatnonzero(mask & (sims >= same_view(calibration)))]
            for index in plausible:
                instance_id = bank.instance_ids[index]
                if instance_id in matches:
                    continue
                rejected = snapshot.identity_counters.get((encoder, instance_id))
                if rejected is not None and rejected.X.shape[1] == f.shape[0]:
                    against = rejected.X[rejected.compatible(region.get("projection"))]
                    if (against @ f >= same_view(calibration)).any():
                        continue
                matches.append(instance_id)
        identity_state = "unknown"
        if share >= 0.5:
            if nearest["instance"] not in matches:
                identity_state = "rejected"
            else:
                identity_state = "ambiguous" if len(matches) > 1 else "candidate"
        counter = None
        if counter_sims is not None:
            against = counters.members.get(c)
            against = against & counters.compatible(region.get("projection")) if against is not None else None
            if against is not None and against.any():
                j = int(np.argmax(np.where(against, counter_sims, -np.inf)))
                sn = float(counter_sims[j])
                elsewhere = set(counters.rows[j]["taught_as"]) & set(candidates)
                # Informative only when it looks just like this view, or what it was is no candidate.
                informative = sn >= same_view(calibration) or not elsewhere
                penalty = (
                    -min(5.0, float(np.logaddexp(0, (sn - s1) / COUNTER_TEMPERATURE))) if informative else 0.0
                )
                counter = dict(
                    similarity=sn,
                    log_lr=penalty,
                    taught_as=[snapshot.label(x) for x in counters.rows[j]["taught_as"]],
                    asset=counters.rows[j].get("asset"),
                    sighting_id=counters.rows[j]["id"],
                )
        where, around = [], []
        if place:
            where.append(snapshot.cue(c, "place", place))
            where += [snapshot.cue(c, "kind", k) for k in sorted(place_concepts)]
        if surroundings and context.get("scene") and snapshot.scenes:
            where.append(scene_cue(snapshot, c, context["scene"], context.get("scene_encoder")))
        for tendency in snapshot.tendencies:
            scoped = tendency.get("instance_id")
            if (
                snapshot.canon(tendency["subject"]) == c
                and (tendency["value"] == place or tendency["value"] in place_concepts)
                and (not scoped or scoped == nearest["instance"])
            ):
                strength = tendency.get("strength", "usually")
                where.append(
                    dict(
                        cue="taught",
                        value=tendency["value"],
                        label=snapshot.label(tendency["value"]),
                        strength=strength,
                        log_lr=TENDENCY.get(strength, 0.0),
                        belief_id=tendency["id"],
                    )
                )
        for neighbour in context.get("neighbours") or ():
            around.append(snapshot.cue(c, "neighbour", neighbour))
        for predicate, other in context.get("relations") or ():
            around.append(snapshot.cue(c, "relation", predicate + ":" + other))
        where = [t for t in where if t]
        # Confirmed somewhere, but never in this place or any kind of place it belongs to.
        first_here = (
            bool(place)
            and snapshot.concept_counts.get(c, 0) > 0
            and not any(
                t["cue"] in ("place", "kind", "taught") and (t.get("seen", 0) > 0 or t["cue"] == "taught")
                for t in where
            )
        )
        # Name the kind of place the teacher gave, rather than the place's own name.
        own_name = concept(snapshot.label(place))[0] if place else None
        here = next((t["phrase"] for t in where if t["cue"] == "kind" and t["value"] != own_name), None) or (
            snapshot.label(place) if place else None
        )
        # Place, kind of place and surroundings describe one thing, where; only the most telling counts.
        strongest = max(where, key=lambda t: abs(t["log_lr"]), default=None)
        for term in where:
            term["used"] = term is strongest
        for term in around:
            term["used"] = True
        around_sum = float(np.clip(sum(t["log_lr"] for t in around), -CUE_LIMIT, CUE_LIMIT))
        context_log_lr = float(
            np.clip((strongest["log_lr"] if strongest else 0.0) + around_sum, -CONTEXT_LIMIT, CONTEXT_LIMIT)
        )
        hypotheses.append(
            dict(
                concept_id=c,
                label=snapshot.label(c),
                phrase=phrase(snapshot.label(c), snapshot.phrases.get(c)),
                kinds=kinds(snapshot.label(c), snapshot.phrases.get(c)),
                broader=sorted(snapshot.label(a) for a in snapshot.ancestors(c)),
                instance_id=nearest["instance"],
                instance_label=snapshot.instances.get(nearest["instance"], {}).get("label"),
                same_individual=share,
                identity_state=identity_state,
                matching_instances=matches,
                appearance=dict(
                    similarity=s1,
                    compared=members,
                    log_lr=appearance,
                    **({"foreground_similarity": outline_similarity} if outline_similarity is not None else {}),
                    words=resemblance(s1, calibration),
                    individuals=individuals,
                    examples=int(mask.sum()),
                    nearest=dict(
                        observation_id=nearest.get("observation_id"),
                        asset=nearest.get("asset"),
                        place_id=nearest.get("place_id"),
                        place=snapshot.label(nearest.get("place_id")) if nearest.get("place_id") else None,
                    ),
                ),
                counter=counter,
                context=[t for t in where + around if abs(t["log_lr"]) > 1e-6],
                deciding=strongest["cue"] if strongest and abs(strongest["log_lr"]) > 1e-6 else None,
                context_log_lr=context_log_lr,
                box_score=box_score,
                first_here=first_here,
                first_here_label=here if first_here else None,
                distinct_from=sorted(snapshot.label(x) for x in snapshot.distinct.get(c, ())),
            )
        )
    if not hypotheses:
        result["explanation"] = explain(result, snapshot, None)
        return result
    individuals = len({r["instance"] for r in bank.rows})
    p_new = max(MIN_NEW, NEW_CONCENTRATION / (individuals + NEW_CONCENTRATION))
    prior = math.log((1 - p_new) / len(hypotheses))
    for h in hypotheses:
        counter = h["counter"]["log_lr"] if h["counter"] else 0.0
        h["score"] = prior + h["appearance"]["log_lr"] + counter + h["context_log_lr"]
        h["appearance_score"] = prior + h["appearance"]["log_lr"] + counter
        h["box_score"] += prior + counter + h["context_log_lr"]
    posterior = _softmax([h["score"] for h in hypotheses] + [math.log(p_new)])
    by_appearance = _softmax([h["appearance_score"] for h in hypotheses] + [math.log(p_new)])
    for h, p, q in zip(hypotheses, posterior, by_appearance):
        h["probability"], h["by_appearance"] = float(p), float(q)
    hypotheses.sort(key=lambda h: h["probability"], reverse=True)
    novel = float(posterior[-1])
    top = hypotheses[0]
    second = hypotheses[1] if len(hypotheses) > 1 else None
    p2 = second["probability"] if second else 0.0
    appearance_top = max(hypotheses, key=lambda h: h["by_appearance"])
    if (
        second
        and min(top["probability"], p2) >= AMBIGUOUS
        and novel < 0.6
        and top["probability"] - p2 < AMBIGUOUS_GAP
    ):
        # Two learned kinds both fit: asking which one teaches more than asking whether it is new.
        decision = "ambiguous"
    elif novel >= top["probability"]:
        decision = "similar" if top["probability"] >= SIMILAR else "novel"
    elif confident(top["probability"], p2, top["appearance"]["similarity"], calibration):
        decision = "known"
    elif second and p2 >= AMBIGUOUS and top["probability"] - p2 < AMBIGUOUS_GAP:
        decision = "ambiguous"
    else:
        decision = "tentative"
    conflict = (
        appearance_top is not top
        and min(appearance_top["probability"], top["probability"]) >= SIMILAR
        and decision != "known"
    )
    if conflict:
        decision = "ambiguous"
    # Where it is argues against what it looks like, or it was never confirmed in this kind of place:
    # propose and ask rather than assume; the answer teaches the context. Only a view that looks like
    # the very same individual overrides that.
    contrary = (top["context_log_lr"] <= CONTRARY or top["first_here"]) and top["appearance"][
        "similarity"
    ] < same_view(calibration)
    if decision == "known" and contrary:
        decision = "tentative"
    box_disagreement = False
    if decision == "known" and foreground_sims is not None:
        # Foreground can reorder suggestions. An unaided assertion also needs the existing
        # box-only recognition policy to accept the same label under the same context.
        box_probabilities = _softmax([h["box_score"] for h in hypotheses] + [math.log(p_new)])
        if not confident(box_probabilities[0], max(box_probabilities[1:-1], default=0),
                         top["appearance"]["similarity"], calibration):
            decision = "tentative"
            box_disagreement = True
    result.update(
        decision=decision,
        conflict=conflict,
        contrary_context=bool(contrary),
        **({"box_disagreement": True} if box_disagreement else {}),
        novel=novel,
        concept_id=top["concept_id"] if decision == "known" else None,
        hypotheses=[
            {k: v for k, v in h.items() if k not in ("score", "appearance_score", "box_score")} for h in hypotheses[:4]
        ],
        calibration={k: v for k, v in calibration.items() if k != "samples"},
        examples=int(len(bank.rows)),
        place_id=place,
    )
    result["explanation"] = explain(result, snapshot, appearance_top if conflict else None)
    return result


def confident(probability, rival, similarity, calibration):
    return probability >= KNOWN and probability - rival >= KNOWN_MARGIN and similarity >= calibration["category"][0]


def known_thing(region):
    """The learned category a region was confidently recognized as, or None.

    Regions from before category recognition (or from adapters that bypass it) keep the earlier
    rule: a remembered individual matched at appearance 0.8 or more."""
    recognition = region.get("recognition")
    if recognition is not None:
        if recognition.get("decision") != "known" or not recognition.get("hypotheses"):
            return None
        top = recognition["hypotheses"][0]
        return dict(id=top["concept_id"], label=top["label"], entity_id=None)
    match = next(iter(region.get("matches") or []), None)
    if match and match["appearance"] >= 0.8:
        return dict(id=match["id"], label=match["label"], entity_id=match["id"])
    return None


def scene_cue(snapshot, concept_id, scene, encoder):
    """How often the category was seen in surroundings that look like these, versus other categories.

    Each earlier sighting counts softly as "the same-looking surroundings" or not; the counts are
    smoothed like every other cue, so with nothing to contrast the cue says almost nothing."""
    v = _norm(scene)
    mine = theirs = 0.0
    n_mine = n_theirs = 0
    for concepts, other, other_encoder in snapshot.scenes:
        if other_encoder != encoder or other.shape != v.shape:
            continue
        match = 1 / (1 + math.exp(-(float(v @ other) - SCENE_MATCH) / SCENE_SOFTNESS))
        if concept_id in concepts:
            mine, n_mine = mine + match, n_mine + 1
        else:
            theirs, n_theirs = theirs + match, n_theirs + 1
    if mine + theirs < 0.5:
        return None  # these surroundings resemble none seen before: they say nothing either way
    ratio = ((mine + SMOOTHING) / (n_mine + 2 * SMOOTHING)) / (
        (theirs + SMOOTHING) / (n_theirs + 2 * SMOOTHING)
    )
    return dict(
        cue="scene",
        value="surroundings",
        label="these surroundings",
        log_lr=float(np.clip(math.log(ratio), -CUE_LIMIT, CUE_LIMIT)),
        seen=round(mine, 2),
        of=n_mine,
        others=round(theirs, 2),
        others_of=n_theirs,
    )


def _softmax(scores):
    x = np.asarray(scores, dtype=float)
    x = np.exp(x - x.max())
    return (x / x.sum()).tolist()


def _where(term):
    if term["cue"] == "scene":
        return "surroundings like these"
    return term.get("phrase") or term["label"]


def explain(result, snapshot, rival):
    """Plain words for the computed evidence. Each sentence names a term that was actually used."""
    hypotheses = result["hypotheses"]
    if not hypotheses:
        return "I haven't been taught anything that looks like this yet."
    top = hypotheses[0]
    name = top["label"]
    many = top.get("kinds") or plural(name)
    a = top["appearance"]
    decision = result["decision"]
    if decision == "novel":
        return (
            f"It doesn't look like anything you've shown me. The closest is {top['phrase']}, "
            f"which it only {a['words'].replace('looks just like', 'resembles')}."
        )
    sentences = []
    count = a["individuals"]
    used = sorted((t for t in top["context"] if t.get("used")), key=lambda t: -abs(t["log_lr"]))
    if count >= 2:
        sentences.append(f"It {a['words']} {count} of the {many} you've shown me.")
    elif a["nearest"].get("place"):
        sentences.append(f"It {a['words']} the {name} you showed me in {a['nearest']['place']}.")
    else:
        sentences.append(f"It {a['words']} the {name} you showed me.")
    for term in used:
        if term["cue"] == "taught":
            sentences.append(f"You told me {many} are {term['strength']} found in {term['label']}.")
        elif term["cue"] == "scene" and term["log_lr"] > 0:
            sentences.append(f"These surroundings look like where I've seen {many} before.")
        elif term["cue"] == "scene":
            sentences.append(f"These surroundings don't look like where I've seen {many}.")
        elif term["cue"] in ("place", "kind") and term["log_lr"] > 0:
            sentences.append(f"I've seen {many} in {_where(term)} before.")
        elif term["cue"] in ("place", "kind") and term["seen"] == 0 and term["of"]:
            sentences.append(f"I've never seen {many} in {_where(term)}, where I have seen other things.")
        elif term["cue"] == "neighbour" and term["log_lr"] > 0:
            sentences.append(f"I've seen {many} near {term['label']} before.")
        elif term["cue"] == "relation" and term["log_lr"] > 0:
            sentences.append(f"I've seen {many} {term['relation'].replace('_', ' ')} {term['label']} before.")
    # Only the strongest context sentences; the full list is in the trace.
    sentences = sentences[:3]
    if result.get("contrary_context") and top.get("first_here"):
        sentences.append(f"I haven't seen {many} in {top['first_here_label']} before, so I'm checking.")
    if result.get("box_disagreement"):
        sentences.append("I’m checking because the full crop gives me weaker evidence for this guess.")
    if top["counter"] and top["counter"]["log_lr"] < -0.5:
        taught_as = " or ".join(top["counter"]["taught_as"]) or "something else"
        sentences.append(
            f"But something very like it was {taught_as}, not {top['phrase']}, when you corrected me."
        )
    if rival is not None:
        sentences.append(
            f"Its appearance is closer to {rival['phrase']}, but where it is suggests {top['phrase']}."
        )
    elif decision == "ambiguous" and len(hypotheses) > 1:
        sentences.append(f"It could also be {hypotheses[1]['phrase']}.")
    elif decision == "similar":
        sentences.append("It also looks different enough that it might be something else.")
    lead = {
        "known": f"This is {top['phrase']}.",
        "tentative": f"I think this may be {top['phrase']}.",
        "ambiguous": f"I'm not sure whether this is {top['phrase']} or {hypotheses[1]['phrase']}."
        if len(hypotheses) > 1
        else f"I'm not sure this is {top['phrase']}.",
        "similar": f"This might be the same kind of thing as {top['phrase']}.",
    }[decision]
    return " ".join([lead, *sentences])


def context_for(observation, region, regions, recognitions, place_id):
    """The context recognition uses for one region: place, surroundings, neighbours and relations.

    Neighbours count only when recognized confidently; an uncertain guess is no context."""
    neighbours, relations = [], []
    by_id = {r.get("id"): rec for r, rec in zip(regions, recognitions)}
    for other in regions:
        if other is region or same_thing(region.get("bbox"), other.get("bbox")):
            continue
        guess = by_id.get(other.get("id")) or {}
        if guess.get("decision") == "known":
            neighbours.append(guess["concept_id"])
    for relation in region.get("relations") or []:
        guess = by_id.get(relation.get("other")) or {}
        if guess.get("decision") == "known":
            relations.append((relation["predicate"], guess["concept_id"]))
    return dict(
        place_id=place_id,
        scene=observation.features,
        scene_encoder=observation.encoder,
        neighbours=neighbours,
        relations=relations,
    )
