"""Sensor geometry -> 3D extents -> observed spatial relations. No semantic vocabulary.

Coordinates follow ARKit's world: metres, +Y up (gravity aligned), one world per capture session.
Relations computed here are perceptual observations with sensor provenance, never human teaching.
"""

import numpy as np

# Percentiles trim depth bleeding across object edges.
TRIM = (10, 90)
TOUCH = 0.06  # metres: "on" when the gap between bottom and top is this small
NEAR = 0.30  # metres: "next to" when separated by at most this much


def camera_from(meta):
    """Pose, intrinsics and sensor resolution as numpy; ARKit sends simd matrices column-major."""
    return dict(
        transform=np.asarray(meta["transform"], float).reshape(4, 4, order="F"),
        intrinsics=np.asarray(meta["intrinsics"], float).reshape(3, 3, order="F"),
        resolution=np.asarray(meta["resolution"], float),  # sensor image width, height
    )


def sensor_from_upright(u, v):
    """Upright (portrait) normalized coordinates -> sensor (landscape) normalized coordinates.

    The phone rotates sensor images 90° clockwise before analysis (iOS orientation `.right`).
    """
    return v, 1 - u


def world_extent(mask, depth, camera, confidence=None, max_points=3000):
    """3D axis-aligned extent of an upright-image mask, using a sensor-oriented depth map in metres.

    Returns None when too few pixels have usable depth.
    """
    vs, us = np.nonzero(mask)
    if len(us) < 20:
        return None
    if len(us) > max_points:
        pick = np.random.default_rng(0).choice(len(us), max_points, replace=False)
        us, vs = us[pick], vs[pick]
    h, w = mask.shape
    xs, ys = sensor_from_upright((us + 0.5) / w, (vs + 0.5) / h)
    dh, dw = depth.shape
    di = np.clip((ys * dh).astype(int), 0, dh - 1)
    dj = np.clip((xs * dw).astype(int), 0, dw - 1)
    d = depth[di, dj]
    usable = np.isfinite(d) & (d > 0.1) & (d < 8)
    if confidence is not None:
        usable &= confidence[di, dj] >= 1  # ARKit: 0 low, 1 medium, 2 high
    if usable.sum() < 20:
        return None
    width, height = camera["resolution"]
    k = camera["intrinsics"]
    px, py, d = xs[usable] * width, ys[usable] * height, d[usable]
    # ARKit camera space: +X right, +Y up, looking down -Z; image rows grow downward.
    local = np.stack([(px - k[0, 2]) / k[0, 0] * d, -(py - k[1, 2]) / k[1, 1] * d, -d, np.ones_like(d)])
    points = (camera["transform"] @ local)[:3].T
    low, high = np.percentile(points, TRIM, axis=0)
    return dict(
        min=low.round(4).tolist(),
        max=high.round(4).tolist(),
        center=np.median(points, axis=0).round(4).tolist(),
        points=int(usable.sum()),
    )


def project(point, camera, depth=None, tolerance=0.15):
    """World point -> upright normalized (u, v) in this camera's frame, or None if behind, outside,
    or (with a depth map in metres) hidden behind something nearer."""
    local = np.linalg.inv(camera["transform"]) @ np.append(np.asarray(point, float), 1)
    distance = -local[2]
    if distance <= 0.05:
        return None
    k = camera["intrinsics"]
    width, height = camera["resolution"]
    xs = (k[0, 0] * local[0] / distance + k[0, 2]) / width
    ys = (-k[1, 1] * local[1] / distance + k[1, 2]) / height
    if not (0 <= xs < 1 and 0 <= ys < 1):
        return None
    if depth is not None:
        seen = depth[int(ys * depth.shape[0]), int(xs * depth.shape[1])]
        if 0.1 < seen < distance - tolerance:
            return None
    return float(1 - ys), float(xs)  # inverse of sensor_from_upright


def _footprint_overlap(a, b):
    """Fraction of the smaller horizontal (x, z) footprint shared by both boxes."""
    lo = np.maximum(a["min"], b["min"])[[0, 2]]
    hi = np.minimum(a["max"], b["max"])[[0, 2]]
    shared = np.prod(np.clip(hi - lo, 0, None))
    area = lambda box: np.prod(np.clip((box["max"] - box["min"])[[0, 2]], 1e-4, None))  # noqa: E731
    return float(shared / min(area(a), area(b)))


def relate(a, b):
    """Observed relation of subject extent `a` to object extent `b`, or None."""
    a = {k: np.asarray(v, float) for k, v in a.items() if k in ("min", "max")}
    b = {k: np.asarray(v, float) for k, v in b.items() if k in ("min", "max")}
    volume = lambda box: np.prod(np.clip(box["max"] - box["min"], 1e-3, None))  # noqa: E731
    margin = 0.03
    if (
        np.all(a["min"] >= b["min"] - margin)
        and np.all(a["max"] <= b["max"] + margin)
        and volume(a) < 0.5 * volume(b)
    ):
        return "inside"
    overlap = _footprint_overlap(a, b)
    gap = a["min"][1] - b["max"][1]
    if overlap > 0.2 and abs(gap) <= TOUCH:
        return "on"
    if overlap > 0.2 and gap > TOUCH:
        return "above"
    separation = np.max(np.maximum(b["min"] - a["max"], a["min"] - b["max"]))
    vertical = min(a["max"][1], b["max"][1]) - max(a["min"][1], b["min"][1])
    if overlap <= 0.2 and 0 < separation <= NEAR and vertical > 0:
        return "next_to"
    return None


def same_thing(target, other):
    """Whether another outline overlapping this one is probably a part or another outline of it.

    Automatic proposals often outline one object several times (all of it, its top, the hanging
    end), in either direction. Overlapping outlines are treated as the same thing unless the other
    clearly encloses this one and is at least four times its size, like a case around what it holds.
    Only clearly separate things are neighbours; a measured overlap is not a relation between kinds."""
    if not target or not other:
        return False
    ax, ay, aw, ah = target
    bx, by, bw, bh = other
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    if ix * iy <= 0:
        return False
    target_area, other_area = max(aw * ah, 1e-9), max(bw * bh, 1e-9)
    encloses = ix * iy >= 0.8 * target_area and other_area >= 4 * target_area
    return not encloses


def image_relations(regions):
    """Relations between regions of one picture, measured from their boxes, without depth.

    Each region gets `relations`: [{predicate, other, frame}] where `other` is the other region's id.
    In one picture "above" cannot be told from "on", and "beside" from "in front of"; those
    distinctions need depth (`relate`, frame "metric") or a teacher. With world extents on both
    regions, the metric relation is used instead.
    """
    boxes = [r.get("bbox") for r in regions]
    for i, a in enumerate(regions):
        found = []
        for j, b in enumerate(regions):
            if i == j or not boxes[i] or not boxes[j] or a.get("id") == b.get("id"):
                continue
            if same_thing(boxes[i], boxes[j]):
                continue  # a part or another outline of the same thing is not a neighbour
            if a.get("extent") and b.get("extent"):
                predicate = relate(a["extent"], b["extent"])
                if predicate:
                    found.append(dict(predicate=predicate, other=b["id"], frame="metric"))
                continue
            predicate = _image_relation(boxes[i], boxes[j])
            if predicate:
                found.append(dict(predicate=predicate, other=b["id"], frame="image"))
        a["relations"] = found
    return regions


def _image_relation(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    if aw * ah <= 0 or bw * bh <= 0:
        return None
    if ix * iy >= 0.8 * aw * ah and aw * ah < 0.6 * bw * bh:
        return "inside"
    size = max(ah, bh)
    if ix >= 0.3 * min(aw, bw) and ay + ah <= by + 0.25 * size and by - (ay + ah) <= 0.5 * size:
        return "above"
    if ix >= 0.3 * min(aw, bw) and by + bh <= ay + 0.25 * size and ay - (by + bh) <= 0.5 * size:
        return "below"
    gap = max(bx - (ax + aw), ax - (bx + bw))
    if iy >= 0.3 * min(ah, bh) and gap <= 0.6 * max(aw, bw):
        return "beside"
    centre = np.hypot((ax + aw / 2) - (bx + bw / 2), (ay + ah / 2) - (by + bh / 2))
    if centre <= 0.6 * (np.hypot(aw, ah) + np.hypot(bw, bh)):
        return "near"
    return None


def relations(located):
    """All pairwise relations among located entities: {entity_id: {"label":..., "extent": {...}}}."""
    found = []
    for a_id, a in located.items():
        for b_id, b in located.items():
            if a_id == b_id:
                continue
            predicate = relate(a["extent"], b["extent"])
            # next_to is symmetric; keep one direction.
            if predicate and not (predicate == "next_to" and a_id > b_id):
                found.append((a_id, predicate, b_id))
    return found
