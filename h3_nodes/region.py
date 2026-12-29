"""Restore a time-limited area from the original H3 take before the final encode."""

from pathlib import Path
import math

import av
import numpy as np


def smoothstep(x):
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def envelope(frame, start, end, fade):
    """Endpoint frames are included. Fades are outside the selected interval."""
    if start <= frame <= end:
        return 1.0
    if not fade:
        return 0.0
    distance = start - frame if frame < start else frame - end
    return float(smoothstep(1.0 - distance / (fade + 1.0)))


def frames_and_mask(options, canvas):
    w, h, n = canvas
    x, y, width, height = (options[k] for k in ("left", "top", "width", "height"))
    start, end, fade = (options[k] for k in ("start", "end", "fade"))
    feather, amount = options["feather"], options["strength"]
    if not all(type(v) is int for v in (x, y, width, height, start, end, fade, feather)):
        raise ValueError("Expected integer coordinates and frame numbers.")
    if not 0 <= start <= end < n or not 0 <= fade <= 48:
        raise ValueError("The protected frame range is outside this video.")
    if (
        min(x, y) < 0
        or min(width, height) < 8
        or x + width > w
        or y + height > h
        or any(value % 2 for value in (x, y, width, height))
    ):
        raise ValueError("Use an even, in-frame rectangle in final output pixels.")
    if not 0 <= feather <= min(width, height) / 2 or not math.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("Check the feather width and protection strength.")
    temporal = [envelope(i, start, end, fade) * amount for i in range(n)]
    # Taper all four edges in output space. Compute the chroma mask by true 2x2 area averaging.
    border = lambda d: np.minimum(
        np.arange(d, dtype=np.float32), np.arange(d - 1, -1, -1, dtype=np.float32)
    )
    if feather:
        mask = (
            smoothstep(border(height) / feather)[:, None] * smoothstep(border(width) / feather)[None, :]
        )
    else:
        mask = np.ones((height, width), dtype=np.float32)
    submask = mask.reshape(height // 2, 2, width // 2, 2).mean((1, 3))
    return temporal, ((y, x, mask), (y // 2, x // 2, submask), (y // 2, x // 2, submask))


def planes(picture):
    h, w = picture.shape[0] * 2 // 3, picture.shape[1]
    if h % 2 or w % 2 or h * 3 // 2 != picture.shape[0] or not picture.flags.c_contiguous:
        raise ValueError("Expected a contiguous 4:2:0 frame.")
    u, v = picture[h:].reshape(2, h // 2, w // 2)
    return picture[:h], u, v


def combine(target, source, masks, scale):
    if not scale:
        return 0
    if target.shape != source.shape:
        raise ValueError("The original and refined video canvases differ.")
    changed = 0
    for i, (dst, src, (y, x, mask)) in enumerate(
        zip(planes(target), planes(source), masks, strict=True)
    ):
        h, w = mask.shape
        block = dst[y : y + h, x : x + w]
        delta = src[y : y + h, x : x + w].astype(np.float32) - block
        diff = np.rint(delta * (mask * scale)).astype(np.int16)
        if not i:
            changed = int(np.count_nonzero(diff))
        block[:] = np.clip(block.astype(np.int16) + diff, 0, 255)
    return changed


def blend_frames(iterator, options, canvas, records):
    """Decode only through the last affected source frame, never store a full clip in RAM."""
    if not options:
        yield from iterator
        return
    w, h, n = canvas
    weights, masks = frames_and_mask(options, canvas)
    with av.open(str(Path(options["source"]))) as video:
        track = video.streams.video[0]
        if (
            track.average_rate != 24
            or track.frames != n
            or abs(w * track.height / (h * track.width) - 1) > 0.05
        ):
            raise ValueError("The protected H3 source is not aligned with this output.")
        track.thread_count = 2
        decode = video.decode(track)
        next_index = 0
        for i, image in enumerate(iterator):
            if i >= n:
                raise ValueError("Unexpected extra output frame.")
            alpha = weights[i]
            if alpha > 0:
                while next_index <= i:
                    source = next(decode, None)
                    if source is None:
                        raise ValueError("Unexpected end of source video.")
                    next_index += 1
                aligned = source.reformat(width=w, height=h, format="yuv420p", interpolation="LANCZOS")
                count = combine(image, aligned.to_ndarray(format="yuv420p"), masks, alpha)
                records.append(dict(index=i, weight=alpha, luma_pixels=count))
            yield image
