"""File adapters retain source presentation timestamps, not decode wall time."""

import hashlib
import json
import subprocess
from pathlib import Path

import av
import cv2


def probe(path):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if p.returncode:
        raise ValueError("Unsupported or damaged media: " + p.stderr[-300:])
    result = json.loads(p.stdout)
    if not any(s["codec_type"] in ("video", "audio") for s in result["streams"]):
        raise ValueError("No picture or sound found in this file")
    return result


def media_kind(metadata):
    """video, audio (a recording without pictures) or image (one still picture)."""
    if not any(s["codec_type"] == "video" for s in metadata.get("streams", [])):
        return "audio"
    name = metadata.get("format", {}).get("format_name", "")
    return "image" if name == "image2" or name.endswith("_pipe") else "video"


def frames(path, asset_dir, start=0):
    with av.open(str(path)) as container:
        if not container.streams.video:
            return
        origin = None
        last = -1.0
        for frame in container.decode(video=0):
            time = frame.time
            if time is None:
                # A still picture has no presentation time: it is one view at the start.
                if origin is not None:
                    continue
                time = 0.0
            if origin is None:
                origin = time
            offset = float(time - origin)
            if offset < start or offset - last < 0.5:
                continue
            last = offset
            image = frame.to_ndarray(format="bgr24")
            key = hashlib.sha256(image.tobytes()).hexdigest() + ".jpg"
            dest = Path(asset_dir) / key
            if not dest.exists():
                cv2.imwrite(str(dest), image)
            yield offset, dest


def audio_chunks(path, seconds=2):
    """Mono PCM aligned to the video's source origin, decoded without network services."""
    import numpy as np

    with av.open(str(path)) as container:
        if not container.streams.audio:
            return
        video = container.streams.video[0] if container.streams.video else None
        origin = float(video.start_time * video.time_base) if video and video.start_time is not None else 0
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks, count, began = [], 0, None
        for source in container.decode(audio=0):
            for frame in resampler.resample(source):
                if began is None:
                    began = max(0, float(frame.time or 0) - origin)
                pcm = frame.to_ndarray().reshape(-1)
                chunks.append(pcm)
                count += len(pcm)
                if count >= seconds * 16000:
                    yield began, np.concatenate(chunks).astype(float) / 32768, 16000
                    chunks, count, began = [], 0, None
        if chunks:
            yield began, np.concatenate(chunks).astype(float) / 32768, 16000


class SceneCuts:
    """Scene boundaries in an edited recording, from successive scene embeddings.

    A cut or cross-dissolve leaves a view that resembles nothing seen a moment earlier, while
    continuous footage changes gradually. On real recordings sampled every 0.5 s, the similarity to
    the view 1.5 s earlier fell to 0.07-0.53 at the five dissolves of a lab video, and stayed at or
    above 0.72 in continuous handheld clips. FFmpeg's frame-to-frame score missed every dissolve.
    After a cut the detector waits for a steady view before it can fire again, so one transition is
    one cut. A hand passing close to the lens can still look like a cut; the place then has to be
    re-established, which costs a question or a recognition, not a wrong belief.
    """

    def __init__(self, threshold=0.6, steady=0.85, lag=3, max_settle=6):
        self.threshold, self.steady, self.lag, self.max_settle = threshold, steady, lag, max_settle
        self.recent = []
        self.index = 0
        self.armed = True
        self.unsettled = 0

    @property
    def settling(self):
        """Between a cut and a steady view. A dissolve blends two scenes, so these frames show
        neither place; on the lab video the blended frames were the ones a teacher found
        unanswerable. Settling ends when the view holds still, or after max_settle samples."""
        return not self.armed

    def update(self, features):
        """Returns (scene index, whether this view starts a new scene)."""
        import numpy as np

        current = np.asarray(features, dtype=float)
        cut = False
        if len(self.recent) >= self.lag and current.size:
            earlier = self.recent[-self.lag]
            score = float(current @ earlier / (np.linalg.norm(current) * np.linalg.norm(earlier) + 1e-9))
            if score < self.threshold and self.armed:
                self.index, self.armed, cut, self.unsettled = self.index + 1, False, True, 0
                self.recent = []
            elif score >= self.steady:
                self.armed = True
        if not self.armed and not cut:
            self.unsettled += 1
            # Continuous handheld motion may never look steady; stop waiting after a few seconds.
            self.armed = self.unsettled >= self.max_settle
        if current.size:
            self.recent = (self.recent + [current])[-self.lag :]
        return self.index, cut


def multimodal_samples(path, asset_dir):
    """Interleave independent decoders in timestamp order for deterministic replay."""
    import heapq

    video = ((offset, "vision", frame) for offset, frame in frames(path, asset_dir))
    sound = ((offset, "audio", (pcm, rate)) for offset, pcm, rate in audio_chunks(path))
    yield from heapq.merge(video, sound, key=lambda item: item[0])
