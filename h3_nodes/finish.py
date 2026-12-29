"""Composite the face pass with the full-frame H3 render, preserving its audio."""

from pathlib import Path
import json
import math
import subprocess
import sys

import av
import cv2
import numpy as np

from region import blend_frames
from prep import observe, dimensions
from tracking import match_track, mapped_faces, transfer, finite_rows, UnreliableFace, optional_face


def stream_frames(path, width, height):
    with av.open(str(path)) as source:
        video = source.streams.video[0]
        video.thread_count = 2
        for frame in source.decode(video):
            if frame.width != width or frame.height != height:
                raise ValueError("Dynamic video dimensions are not supported.")
            yield frame.to_ndarray(format="yuv420p")


def face_plan(wide, local, metadata, cache):
    plan = json.loads(metadata.read_text())
    w, h, frames = dimensions(wide)
    lw, lh, count = dimensions(local)
    fw, fh = plan["first_size"]
    x, y, cw, ch = plan["rect"]
    if (
        frames != count
        or frames != plan["frames"]
        or (lw, lh) != tuple(plan["local_size"])
        or abs(w * fh / (h * fw) - 1) > 0.05
    ):
        raise ValueError("These two H3 renders have different framing, length or time base.")
    rect = (x * w / fw, y * h / fh, cw * w / fw, ch * h / fh)
    if cache and cache.exists():
        info = json.loads(cache.read_text())
        general, small = [np.asarray(info[k], dtype=np.float32) for k in ("base", "local")]
    else:
        general = observe(wide, w, h, frames)
        small = observe(local, lw, lh, count)
        if cache:
            cache.write_text(
                json.dumps(dict(base=finite_rows(general), local=finite_rows(small)), allow_nan=False)
            )
    patch = mapped_faces(small, plan["rect"], plan["first_size"], plan["local_size"], (w, h))
    poses, adjustments, weights = match_track(general, patch)
    if np.count_nonzero(weights > 0.1) < 3:
        raise UnreliableFace("No reliable matched face track. Keep the full-frame render.")
    return lw, lh, rect, poses, adjustments, weights


def apply(wide, local, metadata, output, amount, diagnostic, cache=None, region=None):
    if not 0.0 <= amount <= 1.0 or not math.isfinite(amount):
        raise ValueError("Blend strength must be a finite number from zero to one.")
    if output.exists():
        raise FileExistsError(output)
    w, h, frames = dimensions(wide)
    plan = None
    if local is not None and amount > 0:
        try:
            plan = face_plan(wide, local, metadata, cache)
        except UnreliableFace:
            if not region:
                raise
            print("No usable face track. Applying only the selected source region.", flush=True)
    if plan is None and not region:
        raise UnreliableFace("No additional sampling layers were selected.")
    lw, lh, rect, poses, adjustments, weights = plan or (0, 0, None, None, None, np.zeros(frames))
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        f"{w}x{h}",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-i",
        str(wide),
        "-map",
        "0:v",
        "-map",
        "1:a:0",
        "-map_metadata",
        "-1",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "fast",
        "-crf",
        "7",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output),
    ]
    changed, areas, peaks, diffs = [], [], [], []

    def compose():
        original = stream_frames(wide, w, h)
        if plan is None:
            yield from original
            return
        for i, (a, b) in enumerate(zip(original, stream_frames(local, lw, lh), strict=True)):
            if i >= frames:
                raise ValueError("Unexpected trailing frame.")
            # Both inputs are limited-range 4:2:0. Transfer only luma before the final encode.
            local_plane = b[:lh].astype(np.float32)
            # Pre-filter only the detail input when decimating by more than one pixel.
            ratio = max(lw / rect[2], lh / rect[3])
            if ratio > 1.1:
                sigma = 0.24 * math.sqrt(ratio * ratio - 1)
                local_plane = cv2.GaussianBlur(local_plane, (0, 0), sigma)
            result = transfer(
                a[:h].astype(np.float32), local_plane, poses[i], adjustments[i], weights[i], amount, rect
            )
            peak = mean = area = 0.0
            if result is not None:
                sl, target, mask = result
                before = a[:h][sl].copy()
                use = mask > 0.0
                after = np.clip(np.round(target), 0, 255).astype(np.uint8)
                delta = np.abs(before.astype(np.float32) - after)
                assert not np.any(delta[~use])
                if np.any(delta):
                    changed.append(i)
                    area = int(np.count_nonzero(delta))
                    mean = float(delta[use].mean())
                    peak = float(np.max(mask))
                    a[:h][sl] = after
            peaks.append(peak)
            areas.append(area)
            diffs.append(mean)
            yield a

    records = []
    i = -1
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        try:
            for i, a in enumerate(blend_frames(compose(), region, (w, h, frames), records)):
                enc.stdin.write(a.tobytes())
                if i % 12 == 0:
                    print(f"Composited {i + 1}/{frames} frames", flush=True)
        finally:
            enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError("Failed to mux the face pass.")
    if i + 1 != frames or dimensions(output) != (w, h, frames):
        raise ValueError("Incomplete face pass.")
    diagnostic.write_text(
        json.dumps(
            dict(
                frames=frames,
                matched=int(np.sum(weights > 0.1)),
                amount=amount,
                changed_indices=changed,
                weights=weights.tolist(),
                changed_area=areas,
                peak_mask=peaks,
                mean_luma_delta=diffs,
                video_rect=rect,
                local_shape=[lw, lh],
                protected_frames=records,
            ),
            indent=2,
        )
    )
    print(f"Restored {len(changed)} of {frames} frames. Original audio copied.")


if __name__ == "__main__":
    optional = sys.argv[-1] == "--optional-face"
    if optional:
        sys.argv.pop()
    region = None
    if "--region" in sys.argv[7:]:
        if sys.argv[-2] != "--region":
            raise ValueError("Invalid region arguments.")
        region = json.loads(Path(sys.argv[-1]).read_text())
        del sys.argv[-2:]
    wide, local, metadata, output, amount, diagnostic = sys.argv[1:7]
    with optional_face(Path(diagnostic).parent / "face.skip" if optional else None):
        apply(
            Path(wide),
            Path(local) if local else None,
            Path(metadata) if metadata else None,
            Path(output),
            float(amount),
            Path(diagnostic),
            Path(sys.argv[7]) if len(sys.argv) > 7 else None,
            region,
        )
