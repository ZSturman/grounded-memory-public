"""Rank outlines using measurements. Scores guide attention and never label an object."""

import json
from functools import lru_cache
from importlib.resources import files

import cv2
import numpy as np

FEATURES = (
    "heuristic",
    "sam_quality",
    "stability",
    "area",
    "area_peak",
    "aspect",
    "fill",
    "centrality",
    "border_contact",
    "salience",
    "boundary",
    "texture",
    "colour_contrast",
    "agreement",
    "containment",
    "detector_support",
)
KERNEL = np.ones((3, 3), np.uint8)
SIGNATURE_VERSION = 1


class PhotoMeasurements:
    def __init__(self, image):
        self.height, self.width = image.shape[:2]
        scale = min(1, 224 / max(self.height, self.width))
        small = cv2.resize(image, (max(1, round(self.width * scale)), max(1, round(self.height * scale))))
        self.lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        self.gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(self.gray, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(self.gray, cv2.CV_32F, 0, 1)
        self.gradient = np.minimum(cv2.magnitude(gx, gy) / 160, 1)
        self.sx = small.shape[1] / self.width
        self.sy = small.shape[0] / self.height

    def measure(self, candidate, salience=0, agreement=0, containment=0, detector_support=0):
        x, y, w, h = candidate.box
        left, top = round(x * self.sx), round(y * self.sy)
        width, height = max(1, round((x + w) * self.sx) - left), max(1, round((y + h) * self.sy) - top)
        mask = np.zeros(self.gray.shape, np.uint8)
        height, width = mask[top : top + height, left : left + width].shape
        if width and height:
            mask[top : top + height, left : left + width] = cv2.resize(
                candidate.pixels.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
            )
        # Work on the tight outline and its immediate surroundings.
        sl = (slice(max(0, top - 4), top + height + 4), slice(max(0, left - 4), left + width + 4))
        inner = mask[sl]
        outside = cv2.dilate(inner, KERNEL, iterations=3) - inner
        rim = inner - cv2.erode(inner, KERNEL)
        gradient = self.gradient[sl]
        lab = self.lab[sl]
        colour = np.asarray(cv2.mean(lab, mask=inner)[:3]) if inner.any() else np.array([128, 128, 128])
        contrast = 0.0
        if outside.any() and inner.any():
            surrounding = cv2.mean(lab, mask=outside)[:3]
            contrast = min(1.0, float(np.linalg.norm(colour - surrounding)) / 75)
        edge = cv2.mean(gradient, mask=rim)[0]
        texture = cv2.mean(gradient, mask=inner)[0]
        area = candidate.area / (self.height * self.width)
        aspect = min(w, h) / max(w, h)
        fill = candidate.area / (w * h)
        distance = np.hypot((x + w / 2) / self.width - 0.5, (y + h / 2) / self.height - 0.5)
        touched = sum((x <= 1, y <= 1, x + w >= self.width - 1, y + h >= self.height - 1))
        vector = np.asarray(
            (
                candidate.score,
                candidate.quality,
                candidate.stability,
                np.sqrt(area),
                np.exp(-0.22 * np.log(area / 0.08) ** 2),
                aspect,
                fill,
                1 - distance,
                touched / 4,
                salience,
                edge,
                texture,
                contrast,
                agreement,
                containment,
                detector_support,
            )
        )
        # Transfer a correction by appearance, excluding proposal source, rank and SAM prompt quality.
        signature = np.r_[colour / 255, np.sqrt(area), aspect, fill, edge, texture, contrast]
        return vector, signature


def clusters(candidates):
    groups = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        for group in groups:
            if candidate.iou(group[0]) >= 0.85:
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    return groups


def intersects(a, b):
    x, y, w, h = a
    bx, by, bw, bh = b
    return max(0, min(x + w, bx + bw) - max(x, bx)) * max(0, min(y + h, by + bh) - max(y, by))


def describe(image, salience, candidates, boxes=()):
    measurements = PhotoMeasurements(image)
    groups = clusters(candidates)
    described = []
    for group in groups:
        candidate = group[0]
        x, y, w, h = candidate.box
        sal = float(salience[y : y + h, x : x + w][candidate.pixels].mean())
        # Agreement is discounted for large regions, which naturally receive more prompts.
        agreement = min(1, (len(group) - 1) / (3 + 20 * candidate.area / salience.size))
        containing = max(
            (
                intersects(candidate.box, other[0].box) / (w * h)
                for other in groups
                if other[0].area > 1.6 * candidate.area
            ),
            default=0.0,
        )
        detector_support = 0.0
        for (left, top, right, bottom), quality in boxes:
            detector_box = (left, top, right - left, bottom - top)
            shared = intersects(candidate.box, detector_box)
            iou = shared / (w * h + detector_box[2] * detector_box[3] - shared)
            detector_support = max(detector_support, iou * quality)
        vector, signature = measurements.measure(candidate, sal, agreement, containing, detector_support)
        described.append((candidate, vector, signature))
    return described


@lru_cache(maxsize=1)
def weights():
    path = files("grounded_memory").joinpath("proposal_weights.json")
    if not path.is_file():
        return {}
    model = json.loads(path.read_text())
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Photo ranker feature version does not match its coefficients")
    return model


def ranked(
    described, mode, limit=3, *, model=None, preference=None, small_slot=False,
    favor_small=False, gallery_diversity=False, recovery=(),
):
    model = weights() if model is None else model
    params = model.get(mode)
    chosen = []
    scored = []
    inventory = [*described, *recovery] if recovery else described
    for candidate, vector, signature in inventory:
        terms = None
        score = candidate.score
        if params:
            terms = (vector - params["centre"]) / params["scale"] * params["coef"]
            score = float(terms.sum())
        adjustment = preference(signature) if preference else 0.0
        scored.append((score + adjustment, candidate, signature, terms, adjustment))

    order = sorted(range(len(described)), key=lambda i: scored[i][0], reverse=True)

    def distinct(i):
        return all(scored[i][1].iou(other[1]) <= 0.65 for other in chosen)

    def gallery_choices():
        for i in order:
            score, candidate, *_ = scored[i]
            overlap = max(candidate.iou(other[1]) for other in chosen)
            if overlap <= 0.65:
                vector = inventory[i][1]
                small = vector[3] ** 2 < 0.016 and vector[-1] > 0.10
                yield score - 0.70 * overlap + 0.30 * small, i

    selected_small = False
    for slot in range(limit):
        if recovery and slot == 5:
            order.extend(range(len(described), len(inventory)))
            order.sort(key=lambda i: scored[i][0], reverse=True)
        if favor_small and slot == 1:
            order.sort(key=lambda i: (scored[i][0] + small_candidate_bonus(described[i][1]), -i), reverse=True)
        if gallery_diversity and slot >= 5:
            _, index = max(gallery_choices(), key=lambda pair: pair[0], default=(0, None))
        else:
            index = next((i for i in order if distinct(i)), None)
        if index is None:
            break
        if small_slot and slot == 2 and not selected_small:
            index = next((i for i in order if supported_small(described[i][1]) and distinct(i)), index)
        order.remove(index)
        chosen.append(scored[index])
        selected_small |= small_slot and supported_small(inventory[index][1])
    return chosen


def supported_small(vector):
    """Reserve a shortlist place only for a small mask with independent box support."""
    return vector[3] <= np.sqrt(0.016) and vector[-1] >= 0.20


def small_candidate_bonus(vector):
    """A detector-backed small outline can compete for slots after the leading proposal."""
    return 0.45 * ((vector[..., 3] <= np.sqrt(0.016)) & (vector[..., -1] >= 0.06))


def preference_for(pairs, scene, encoder):
    """A bounded tie-break for similar scenes. A displaced object receives no global penalty."""
    if not pairs or not scene:
        return None
    scene = np.asarray(scene)
    same_scene = []
    for pair in pairs:
        if pair["encoder"] != encoder or len(pair["scene"]) != len(scene):
            continue
        similarity = float(np.dot(scene, pair["scene"]))
        if similarity >= 0.72:
            same_scene.append((min(1, (similarity - 0.72) / 0.18), pair))
    if not same_scene:
        return None

    def adjustment(signature):
        found = []
        for weight, pair in same_scene:
            positive = np.linalg.norm(signature - pair["preferred"])
            negative = np.linalg.norm(signature - pair["displaced"])
            if positive < 0.26 and positive + 0.04 < negative:
                found.append(weight * (1 - positive / 0.26))
        return 0.25 * max(found, default=0)

    return adjustment
