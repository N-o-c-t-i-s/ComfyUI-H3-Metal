"""Single-performer track selection and motion-aware transfer of H3 facial detail."""

from contextlib import contextmanager
from pathlib import Path
import json
import math

import cv2
import numpy as np

cv2.setNumThreads(2)


class UnreliableFace(ValueError):
    """No safe facial detail can be applied. The whole-frame output is still usable."""


@contextmanager
def optional_face(skip_file):
    """Allow only an unreliable track to bypass the optional face branch."""
    try:
        yield
    except UnreliableFace as exc:
        if skip_file is None:
            raise
        with Path(skip_file).open("x") as stream:
            stream.write(str(exc))
        print(f"Using the whole-frame video. {exc}", flush=True)


def landmarks(row, minimum=32):
    rect = np.asarray(row.get("box", []), dtype=np.float32)
    if rect.shape != (4,) or not np.isfinite(rect).all() or min(rect[2:]) < minimum:
        return None
    points = []
    for name in ("left", "right", "nose", "mouth"):
        region = np.asarray(row.get(name, []), dtype=np.float32)
        if region.ndim != 2 or region.shape[1] != 2 or len(region) < 2 or not np.isfinite(region).all():
            return None
        points.append(region.mean(axis=0))
    if points[1][0] < points[0][0]:
        points[0], points[1] = points[1], points[0]
    a, b, nose, mouth = points
    center = (a + b) * 0.5
    vector = b - a
    distance = np.linalg.norm(vector)
    if not 0.22 * rect[2] <= distance <= 0.64 * rect[2]:
        return None
    axes = np.stack([vector, (-vector[1], vector[0])]) / distance
    lower = axes @ (mouth - center) / distance
    if abs(lower[0]) > 0.89 or not 0.40 <= lower[1] <= 1.68 or vector[0] < distance * 0.37:
        return None
    if float(row.get("confidence", 1.0)) < 0.4:
        return None
    return np.array(
        [*center, distance, math.atan2(*vector[::-1]), *nose, *mouth, rect[2]], dtype=np.float32
    )


def track(frames, minimum=32):
    # Avoid reassigning an occluded face to a second performer.
    points = np.full((len(frames), 9), np.nan, np.float32)
    previous = None
    lost = 0
    for i, faces in enumerate(frames):
        valid = [p for row in faces if (p := landmarks(row, minimum)) is not None]
        valid.sort(key=lambda p: p[8], reverse=True)
        if len(valid) > 1 and valid[1][8] > valid[0][8] * 0.56:
            valid = []
        if valid:
            p = valid[0]
            if previous is not None and lost <= 4:
                size = (p[8] + previous[8]) * 0.5
                jump = np.linalg.norm(p[:2] - previous[:2]) / size
                if jump > 0.55 + lost * 0.36 or not 0.55 < p[8] / previous[8] < 1.75:
                    valid = []
        if valid:
            points[i] = previous = valid[0]
            lost = 0
        else:
            lost += 1
    return points


def rect_for_track(points, display_w, display_h, w, h, padding=1.0):
    """Select one stable, grid-aligned view for the entire clip, leaving motion in the latent."""
    valid = points[np.isfinite(points[:, 0])]
    if len(valid) < max(3, len(points) // 20):
        raise UnreliableFace("No reliable face track. Use a closer single-person clip.")
    if w % 32 or h % 32 or min(w, h) < 128 or not 0.65 <= padding <= 1.8:
        raise ValueError("Invalid canvas or crop padding.")
    ratios = np.array([w / display_w, h / display_h])
    widths = valid[:, 8:9] * ratios[0]
    center = valid[:, :2] * ratios + widths * np.array([[0.0, 0.165]])
    lo = np.percentile(center - 0.6 * widths, 1, axis=0)
    hi = np.percentile(center + 0.6 * widths, 99, axis=0)
    size = float(np.median(widths))

    def grid(x):
        return 32 * math.ceil(x / 32)

    extent = np.array([w, h])
    required = np.maximum(hi - lo + size * 0.86 * padding, size * padding * np.array([3.28, 2.98]))
    crop = np.minimum(extent, np.array([max(160, grid(q)) for q in required]))
    # A single still canvas avoids jitter and preserves the 17-frame timing.
    start = np.clip(32 * np.round(((lo + hi - crop) * 0.5) / 32), 0, extent - crop).astype(int)
    return tuple(map(int, [*start, *crop]))


def target_size(width, height, factor):
    if not 1 < factor <= 4 or min(width, height) <= 0:
        raise ValueError("Invalid local magnification.")
    mult = min(factor, math.sqrt((1344 * 768) / (width * height)), 1344 / max(width, height))
    best = None
    for w in range(width, min(1344, width * 4) + 1, 32):
        for h in range(height, min(1344, height * 4) + 1, 32):
            if (
                w * h > 1344 * 768
                or min(w / width, h / height) < 1.05
                or abs(w * height / (h * width) - 1) > 0.045
            ):
                continue
            error = abs(w / width - mult) + abs(h / height - mult) + 1.6 * abs(w / width - h / height)
            if best is None or error < best[0]:
                best = error, w, h
    if best is None:
        raise UnreliableFace("The face moves too far for a stable enlarged crop. Use a shorter shot.")
    return best[1:]


def load_track(path):
    doc = json.loads(Path(path).read_text())
    return np.asarray(
        [[np.nan if x is None else x for x in row] for row in doc["points"]], dtype=np.float32
    )


def finite_rows(p):
    return [[None if not np.isfinite(float(x)) else float(x) for x in row] for row in p]


def smooth_valid(values, weights, radius=2):
    """Windowed smoothing that cannot turn a missing detection into a valid one."""
    x = np.asarray(values, dtype=np.float32)
    out = np.zeros_like(x)
    for i in range(len(x)):
        if weights[i] <= 0:
            continue
        a, b = max(0, i - radius), min(len(x), i + radius + 1)
        k = np.exp(-0.5 * ((np.arange(a, b) - i) / 1.10) ** 2) * weights[a:b]
        out[i] = np.tensordot(k, np.nan_to_num(x[a:b]), axes=(0, 0)) / max(k.sum(), 1e-6)
    return out


def mapped_faces(local, rect, source_size, local_size, target_size):
    x0, y0, rw, rh = rect
    sx, sy = target_size[0] / source_size[0], target_size[1] / source_size[1]
    fx, fy = sx * rw / local_size[0], sy * rh / local_size[1]
    out = local.copy()
    out[:, [0, 4, 6]] = local[:, [0, 4, 6]] * fx + x0 * sx
    out[:, [1, 5, 7]] = local[:, [1, 5, 7]] * fy + y0 * sy
    out[:, [2, 8]] *= math.sqrt(fx * fy)
    return out


def fill_short(points, length):
    """Interpolate brief detector failures, never extend a track into a cut."""
    values = points.copy()
    visible = np.isfinite(points[:, 0])
    weights = visible.astype(np.float32)
    ids = np.flatnonzero(visible)
    for a, b in zip(ids, ids[1:]):
        if b <= a + 1 or b - a > length + 1:
            continue
        if np.linalg.norm(values[a, :2] - values[b, :2]) > 1.3 * min(values[a, 8], values[b, 8]):
            continue
        if abs(values[a, 3] - values[b, 3]) > 0.85:
            continue
        for i in range(a + 1, b):
            u = (i - a) / (b - a)
            values[i] = (1 - u) * values[a] + u * values[b]
            weights[i] = 0.60
    return values, weights


def match_track(global_pts, local_pts):
    """Estimate only the relative rigid offset of the two views, preserving head movement."""
    local, ql = fill_short(local_pts, 1)
    wide, qw = fill_short(global_pts, 2)
    count = len(wide)
    if len(local) != count:
        raise ValueError("Input and local track length differ.")
    both = (ql > 0) & (qw > 0)
    # Require agreement from both observations. Hold the relative transform
    # across a short fast turn only if the local model still sees the eyes.
    delta = np.zeros((count, 4), dtype=np.float32)
    delta[both, :2] = 0.68 * (wide[both, :2] - local[both, :2]) + 0.32 * (
        wide[both, 6:8] - local[both, 6:8]
    )
    delta[both, 2] = wide[both, 3] - local[both, 3]
    delta[both, 3] = np.log(wide[both, 2] / local[both, 2])
    jump = np.linalg.norm(delta[:, :2], axis=1) / np.maximum(1.0, local[:, 2])
    agreement = np.clip((0.29 - jump) / 0.18, 0.0, 1.0)
    agreement *= np.clip((0.32 - np.abs(delta[:, 2])) / 0.20, 0.0, 1.0)
    agreement *= np.clip((0.34 - np.abs(delta[:, 3])) / 0.19, 0.0, 1.0)
    reliable = both & (agreement > 0.05)
    weights = np.where(reliable, agreement * np.minimum(ql, qw), 0.0).astype(np.float32)
    smoothed = smooth_valid(delta, weights, 2)
    # A small residual motion correction is sufficient for the aligned latent branches.
    smoothed[reliable] = 0.6 * smoothed[reliable] + 0.4 * delta[reliable]
    smoothed[:, 2] = np.clip(smoothed[:, 2] * 0.7, -0.10, 0.10)
    smoothed[:, 3] = np.clip(smoothed[:, 3] * 0.40, -0.06, 0.06)
    ids = np.flatnonzero(reliable)
    for a, b in zip(ids, ids[1:]):
        if b - a <= 1 or b - a > 7 or not np.all(ql[a + 1 : b] > 0) or not np.all(qw[a + 1 : b] == 0):
            continue
        if np.linalg.norm(local[a, :2] - local[b, :2]) > 1.20 * min(local[a, 8], local[b, 8]):
            continue
        for j in range(a + 1, b):
            u = (j - a) / (b - a)
            smoothed[j] = (1 - u) * smoothed[a] + u * smoothed[b]
            weights[j] = 0.66 * ql[j]
    support = np.convolve(
        np.pad(weights, (2, 2), mode="edge"), [0.10, 0.21, 0.38, 0.21, 0.10], mode="valid"
    )
    alpha = np.minimum(weights * 1.25, support).astype(np.float32)
    alpha[~np.isfinite(alpha)] = 0
    return local, smoothed, alpha


def transfer(frame, detail, pose, correction, weight, amount, roi):
    """Transfer luminance texture in the face interior. Keep original chroma, outline and pose."""
    if weight <= 1e-4 or amount <= 0 or not np.isfinite(pose).all():
        return None
    cx, cy, r, angle = map(float, pose[:4])
    if r < 10:
        return None
    dx, dy, theta, log_ratio = map(float, correction)
    x, y, w, h = roi
    ih, iw = frame.shape
    left, top = max(0, int(cx - 2.25 * r)), max(0, int(cy - 2.00 * r))
    right, bottom = min(iw, int(cx + 2.25 * r)), min(ih, int(cy + 2.6 * r))
    if left >= right or top >= bottom:
        return None
    # Inverse mapping from global pixel centers to the enlarged local video.
    yy, xx = np.mgrid[top:bottom, left:right].astype(np.float32)
    a = math.cos(theta) * math.exp(-log_ratio)
    b = math.sin(theta) * math.exp(-log_ratio)
    X, Y = xx - cx - dx, yy - cy - dy
    u = a * X + b * Y + cx
    v = -b * X + a * Y + cy
    mx = (u - x + 0.5) * (detail.shape[1] / w) - 0.5
    my = (v - y + 0.5) * (detail.shape[0] / h) - 0.5
    guard = np.minimum.reduce([u - x, v - y, x + w - 1 - u, y + h - 1 - v])
    patch = cv2.remap(detail, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    base = frame[top:bottom, left:right]
    co, si = math.cos(angle + theta), math.sin(angle + theta)
    lat = (X * co + Y * si) / r
    vert = (-X * si + Y * co) / r
    face_dist = np.sqrt((lat / 1.16) ** 2 + ((vert - 0.34) / 1.32) ** 2)
    alpha = np.clip((1.07 - face_dist) / 0.42, 0, 1)
    alpha *= np.clip(guard / (r * 0.64), 0, 1)
    alpha = alpha * alpha * (3 - 2 * alpha)
    # Suppress strongly different areas such as a hand, loose hair or a profile turn.
    residual = patch - base
    coarse = cv2.GaussianBlur(residual, (0, 0), max(1.2, 0.104 * r))
    mismatch = cv2.GaussianBlur(np.abs(residual), (0, 0), max(1.0, 0.058 * r))
    alpha *= np.clip((60.0 - mismatch) / 34.0, 0.0, 1.0)
    alpha *= np.clip((52.0 - np.abs(coarse)) / 32.0, 0.0, 1.0)
    alpha *= float(weight) * float(amount)
    # Estimate the local residual displacement from smooth luma only. A forward
    # and reverse flow consistency check rejects spurious matches near the jaw.
    norm0 = cv2.GaussianBlur(base, (0, 0), 0.72)
    norm1 = cv2.GaussianBlur(patch, (0, 0), 0.72)
    flow = cv2.calcOpticalFlowFarneback(norm0, norm1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    back = cv2.calcOpticalFlowFarneback(norm1, norm0, None, 0.5, 2, 13, 2, 5, 1.1, 0)
    locx, locy = xx - left, yy - top
    warped_back = cv2.remap(
        back,
        locx + flow[:, :, 0],
        locy + flow[:, :, 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    disagreement = np.linalg.norm(flow + warped_back, axis=2)
    distance = np.linalg.norm(flow, axis=2)
    confidence = np.clip((0.14 * r - distance) / (0.09 * r), 0.0, 1.0) * np.clip(
        (1.85 - disagreement) / 1.4, 0.0, 1.0
    )
    confidence = cv2.GaussianBlur(confidence, (0, 0), 1.5)
    alpha *= confidence
    correction_flow = flow * np.minimum(1.0, (r * 0.072) / np.maximum(distance, 1.0e-5))[:, :, None]
    patch = cv2.remap(
        detail,
        mx + (detail.shape[1] / w) * correction_flow[:, :, 0],
        my + (detail.shape[0] / h) * correction_flow[:, :, 1],
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    def blur(z, sd):
        return cv2.GaussianBlur(z, (0, 0), sd)

    a_fine = base - blur(base, 0.95)
    b_fine = patch - blur(patch, 0.95)
    a_mid = base - blur(base, max(2.0, r * 0.077)) - a_fine
    b_mid = patch - blur(patch, max(2.0, r * 0.077)) - b_fine

    def confident_detail(a, b):
        energy_a = blur(a * a, 2.4)
        energy_b = blur(b * b, 2.4)
        agree = blur(a * b, 2.4) / np.sqrt((energy_a + 1.5) * (energy_b + 1.5))
        accept = np.clip((agree + 0.02) * 1.75, 0.0, 1.0)
        # Local texture can be softer after downsampling. Normalize its
        # RMS before applying a small bounded residual to matching features.
        gain = np.clip(np.sqrt((energy_a + 6.0) / (energy_b + 6.0)), 0.83, 1.88)
        ratio = np.sqrt((energy_b + 1.5) / (energy_a + 1.5))
        mix = np.clip((ratio - 0.18) * 2.4, 0.0, 1.0) * accept
        mix *= np.clip((np.sqrt(energy_b) - 0.55) * 0.55, 0.0, 1.0)
        return mix * (1.58 * b * gain - 0.86 * a)

    fine = confident_detail(a_fine, b_fine)
    mid = confident_detail(a_mid, b_mid)
    # Avoid boosting chroma, pore noise, boundaries or low-frequency makeup.
    region = np.clip((1.15 - np.abs(lat)) * 3, 0.0, 1.0)
    eyes = np.clip((0.50 - np.abs(vert)) * 3, 0.0, 1.0) * region
    lips = np.clip((0.44 - np.abs(vert - 0.98)) * 4, 0.0, 1.0) * np.clip(
        (0.81 - np.abs(lat)) * 3, 0.0, 1.0
    )
    alpha *= 0.10 + 0.90 * np.maximum(eyes, lips)
    target = base + alpha * np.clip(1.08 * fine + 0.55 * mid, -36.0, 36.0)
    return (slice(top, bottom), slice(left, right)), target, alpha
