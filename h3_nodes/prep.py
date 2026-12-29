"""Prepare a stationary H3 latent window and a pixel-aligned RGB motion hint."""

from __future__ import annotations

import ctypes as C
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from tracking import track, finite_rows, rect_for_track, target_size, optional_face

HERE = Path(__file__).resolve().parent
REFINE = HERE.parent


def dimensions(video):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate",
            "-of",
            "json",
            str(video),
        ]
    )
    stream = json.loads(raw)["streams"][0]
    if stream.get("avg_frame_rate") != "24/1":
        raise ValueError("Expected 24 fps H3 video.")
    return int(stream["width"]), int(stream["height"]), int(stream["nb_frames"])


def observe(video, width, height, frames):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(video),
        "-an",
        "-vf",
        f"scale={width}:{height}:flags=lanczos,format=rgba",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "pipe:1",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as ff:
        with subprocess.Popen(
            [str(HERE / "h3-face-points"), str(width), str(height)],
            stdin=ff.stdout,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            ff.stdout.close()
            rows = [json.loads(line) for line in proc.stdout]
            if proc.wait() or ff.wait():
                raise RuntimeError("Landmark detection failed.")
    if [row["index"] for row in rows] != list(range(frames)):
        raise RuntimeError("Expected one landmark record per video frame.")
    return track([row["faces"] for row in rows])


def crop_latent(source, target, rect, w, h, frames):
    """Copy a contiguous view of the video lattice. Preserve every audio sample."""
    loader = importlib.util.spec_from_file_location("natural_av", REFINE / "resize_av.py")
    av = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(av)
    x, y, width, height = rect
    if min(x, y) < 0 or max(x + width - w, y + height - h) > 0 or any(s % 32 for s in rect):
        raise ValueError("Invalid latent crop.")
    if target.exists():
        raise FileExistsError(target)
    lib, data, error = av.codec(), av.AV(), C.create_string_buffer(512)
    if not lib.h3_latent_load(bytes(source), data, error, len(error)):
        raise ValueError(error.value.decode())
    try:
        if (data.width * 16, data.height * 16, data.source_frames, data.temporal_mapping) != (
            w,
            h,
            frames,
            0,
        ):
            raise ValueError("The stored H3 latent does not match this video.")
        if not data.audio_count or not data.video_count:
            raise ValueError("Joint audio and video are required.")
        pixels = np.ctypeslib.as_array(data.video, shape=(24, data.frames, h // 16, w // 16))
        part = np.ascontiguousarray(
            pixels[:, :, y // 16 : (y + height) // 16, x // 16 : (x + width) // 16]
        )
        result = av.AV(
            data.frames,
            height // 16,
            width // 16,
            data.audio_frames,
            part.size,
            data.audio_count,
            part.ctypes.data_as(C.POINTER(C.c_float)),
            data.audio,
            frames,
            0,
        )
        if not lib.h3_latent_save(bytes(target), result, error, len(error)):
            raise ValueError(error.value.decode())
    finally:
        lib.h3_latent_free(data)


def crop_hint(hint, target, rect, w, h, frames):
    x, y, width, height = rect
    # Match h3_ffmpeg_read_video_range_f32 before selecting the exact same field.
    filters = (
        f"fps=24,trim=start_frame=0:end_frame={frames},setpts=PTS-STARTPTS,"
        f"scale={w}:{h}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},setsar=1,format=rgb24,crop={width}:{height}:{x}:{y}"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-i",
            str(hint),
            "-map",
            "0:v:0",
            "-vf",
            filters,
            "-an",
            "-map_metadata",
            "-1",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            "-preset",
            "fast",
            "-threads",
            "2",
            str(target),
        ],
        check=True,
    )
    if dimensions(target) != (width, height, frames):
        raise ValueError("The motion crop is shorter than the source video.")


def prepare(source, video, hint, folder, factor, padding):
    w, h, frames = dimensions(video)
    scale = min(2.0, 1344 / max(w, h))
    dw, dh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    print("Locating visible faces", flush=True)
    points = observe(video, dw, dh, frames)
    rect = rect_for_track(points, dw, dh, w, h, padding)
    target = target_size(*rect[2:], factor)
    print(
        f"Natural detail crop {rect} -> {target}. Reliable frames: {np.isfinite(points[:, 0]).sum()}/{frames}",
        flush=True,
    )
    crop_latent(source, folder / "local.av", rect, w, h, frames)
    if hint:
        crop_hint(hint, folder / "guide.mp4", rect, w, h, frames)
    data = dict(
        first_size=[w, h],
        frames=frames,
        rect=rect,
        local_size=target,
        tracking_size=[dw, dh],
        first_points=finite_rows(points),
    )
    (folder / "crop.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    optional = sys.argv[-1] == "--optional-face"
    if optional:
        sys.argv.pop()
    source, video, hint, folder, factor, padding = sys.argv[1:]
    with optional_face(Path(folder) / "face.skip" if optional else None):
        prepare(
            Path(source),
            Path(video),
            Path(hint) if hint else None,
            Path(folder),
            float(factor),
            float(padding),
        )
