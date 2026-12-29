"""H3 Metal. Reusable whole-frame refinement and motion-aligned facial texture."""

from __future__ import annotations
import json
import logging
from pathlib import Path
import sys
import time
from typing import NamedTuple

import av
import comfy.model_management as mm
from comfy.utils import ProgressBar
from comfy_api.latest import InputImpl

from . import refine as bridge, store

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "saved-layers"
log = logging.getLogger("H3Natural")


class H3NaturalFirstPass(bridge.H3MetalSavedFirstPass):
    DEPRECATED = False
    DESCRIPTION = (
        "Use a saved H3 take or resume the most recent committed step when generating. "
        "After an interruption, requeue unchanged inputs with reuse_or_generate."
    )

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return bridge.clear_cache_on_change()


class Layer(NamedTuple):
    source: str
    video: Path


class Patch(NamedTuple):
    source: str
    video: Path | None
    metadata: Path | None


def coerce(take):
    try:
        data = bridge.Take(*take)
        if (
            not data.video.is_file()
            or not data.latent.is_file()
            or data.clip is not None
            and not data.clip.is_file()
        ):
            raise ValueError("Missing input")
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("Reconnect the first pass to refresh its H3 data.") from exc
    return data


def source_id(take):
    tracking = bridge.saved_take.fingerprint(
        bridge.ENGINE, take.settings, take.clip, take.guide_mode, take.audio_mode
    )
    return store.key(
        dict(config=tracking, latent=store.digest(take.latent), first=store.digest(take.video))
    )


def version():
    return tuple(
        (p.name, p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(HERE.iterdir())
        if p.suffix == ".py" or p.name == "h3-face-points"
    )


def entry(kind, identity, opts):
    files = [ROOT / "resize_av.py", bridge.ENGINE / "libh3latent.dylib", HERE / "refine.py"]
    if kind == "face":
        files.extend([HERE / "prep.py", HERE / "tracking.py", HERE / "h3-face-points"])
    if opts.get("upscale", "lbh") == "lbh":
        files.extend(sorted((ROOT / "upscaler").glob("*.safetensors")))
    signature = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    return (
        CACHE
        / kind
        / store.key(dict(version=2, identity=identity, settings=opts, dependencies=signature))
    )


def read_video(path, size=None):
    with av.open(str(path)) as handle:
        if not handle.streams.video or not handle.streams.audio:
            raise ValueError("Expected joint H3 video and audio.")
        stream = handle.streams.video[0]
        if size and (stream.width, stream.height, stream.frames) != tuple(size):
            raise ValueError("Video size or length differs from the H3 take.")
        if stream.average_rate != 24:
            raise ValueError("Expected a 24 fps H3 clip.")
    return InputImpl.VideoFromFile(str(path))


def hit(bar, name, path):
    bar.update_absolute(100)
    bridge.base.report(bar, "Restored " + name, 0)
    log.info("Reused H3 %s %s", name, path.name[:16])


def unavailable(bar, folder):
    status = folder / "face.skip"
    if not status.is_file():
        return False
    log.warning("Retaining the whole-frame video. %s", status.read_text())
    bar.update_absolute(100)
    bridge.base.report(bar, "No reliable face match. Kept the whole frame", 0)
    return True


class H3NaturalWide:
    CATEGORY = "H3 Metal"
    FUNCTION = "render"
    RETURN_TYPES = ("VIDEO", "H3_NATURAL_LAYER")
    RETURN_NAMES = ("video", "layer")
    DESCRIPTION = "Refine the full image, keep the input first pass intact and store the result locally."

    @classmethod
    def INPUT_TYPES(cls):
        schema = bridge.H3MetalRefine.INPUT_TYPES()
        for key, value in (("width", 1344), ("height", 768), ("tier", 1), ("steps", 3), ("sigma", 0.38)):
            schema["required"][key][1]["default"] = value
        return schema

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return version(), bridge.H3MetalRefine.IS_CHANGED()

    def render(
        self,
        take,
        width,
        height,
        upscale,
        tier,
        steps,
        sigma,
        guide_grid,
        sampler,
        audio,
        extra_prompt,
        unique_id=None,
    ):
        mm.throw_exception_if_processing_interrupted()
        take = coerce(take)
        identity = source_id(take)
        opts = dict(
            width=width,
            height=height,
            upscale=upscale,
            tier=tier,
            steps=steps,
            sigma=sigma,
            guide_grid=guide_grid,
            sampler=sampler,
            audio=audio,
            extra_prompt=extra_prompt,
        )
        dest = entry("wide", identity, opts)
        if not store.restore(dest, ["wide.mp4"]):
            out = bridge.H3MetalRefine().refine(take, **opts, unique_id=unique_id)[0]
            original = Path(out.get_stream_source())
            read_video(original, [width, height, take.settings["frames"]])
            store.publish(dest, {"wide.mp4": original})
            log.info("Saved H3 wide %s", dest.name[:16])
        else:
            hit(ProgressBar(100, node_id=unique_id), "whole-frame pass", dest)
        path = dest / "wide.mp4"
        return read_video(path, [width, height, take.settings["frames"]]), Layer(identity, path)


class H3NaturalFace:
    CATEGORY = "H3 Metal"
    FUNCTION = "detail"
    RETURN_TYPES = ("H3_NATURAL_PATCH",)
    RETURN_NAMES = ("patch",)
    DESCRIPTION = "Track a single face and re-sample the original H3 latent. Keep the whole frame when no reliable face is found."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "take": ("H3_METAL_TAKE",),
                "enable": ("BOOLEAN", {"default": True}),
                "factor": ("FLOAT", {"default": 3.0, "min": 1.5, "max": 4.0, "step": 0.25}),
                "padding": ("FLOAT", {"default": 1.0, "min": 0.65, "max": 1.8, "step": 0.05}),
                "tier": ("INT", {"default": 2, "min": 1, "max": 6}),
                "steps": ("INT", {"default": 2, "min": 1, "max": 8}),
                "sigma": ("FLOAT", {"default": 0.52, "min": 0.05, "max": 0.85, "step": 0.01}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return version(), bridge.H3MetalRefine.IS_CHANGED()

    def detail(self, take, enable, factor, padding, tier, steps, sigma, unique_id=None):
        mm.throw_exception_if_processing_interrupted()
        take = coerce(take)
        identity = source_id(take)
        if not enable:
            return (Patch(identity, None, None),)
        if not (
            1.5 <= factor <= 4.0
            and 0.65 <= padding <= 1.8
            and 1 <= tier <= 6
            and 1 <= steps <= 8
            and 0.05 <= sigma <= 0.85
        ):
            raise ValueError("Invalid local rendering parameters.")
        opts = dict(
            factor=float(factor), padding=float(padding), steps=steps, sigma=float(sigma), tier=tier
        )
        dest = entry("face", identity, opts)
        bar = ProgressBar(100, node_id=unique_id)
        if store.restore(dest, ["patch.mp4", "crop.json"]):
            hit(bar, "local face pass", dest)
            return (Patch(identity, dest / "patch.mp4", dest / "crop.json"),)
        folder, cache = bridge.workspace()
        env = bridge.environment(cache, take.guide_mode)
        try:
            mm.unload_all_models()
            mm.soft_empty_cache()
            bridge.base.report(bar, "Tracking facial landmarks", 0)
            log.info("Preparing H3 face crop in %s", folder)
            bridge.base.run_process(
                [
                    sys.executable,
                    str(HERE / "prep.py"),
                    str(take.latent),
                    str(take.video),
                    str(take.clip) if take.clip else "",
                    str(folder),
                    str(factor),
                    str(padding),
                    "--optional-face",
                ],
                env,
                folder / "prep.log",
                None,
            )
            if unavailable(bar, folder):
                return (Patch(identity, None, None),)
            metadata = json.loads((folder / "crop.json").read_text())
            w, h = metadata["local_size"]
            iw, ih = metadata["rect"][2:]
            bridge.base.report(bar, "Upscaling head and shoulders", 0)
            large = folder / "large.av"
            bridge.base.run_process(
                [
                    sys.executable,
                    str(ROOT / "resize_av.py"),
                    str(folder / "local.av"),
                    str(large),
                    str(w),
                    str(h),
                    "--method",
                    "lbh",
                    "--tier",
                    str(tier),
                ],
                env,
                folder / "resize.log",
                None,
            )
            config = take.settings.copy()
            config.update(width=w, height=h, steps=steps, sampler="euler", scheduler="simple")
            extra = ["--refine-from", str(large), "--refine-sigma", str(sigma)]
            if take.clip:
                extra += bridge.motion_args(folder / "guide.mp4", "generate", config["frames"])
                extra += ["--guide-width", str(iw), "--guide-height", str(ih)]
            out = bridge.run_engine(config, folder, env, bar, extra)
            read_video(out, [w, h, take.settings["frames"]])
            store.publish(dest, {"patch.mp4": out, "crop.json": folder / "crop.json"})
            log.info("Saved H3 face %s", dest.name[:16])
            return (Patch(identity, dest / "patch.mp4", dest / "crop.json"),)
        finally:
            for name in ("guide.mp4", "large.av", "local.av"):
                (folder / name).unlink(missing_ok=True)


class H3NaturalRegion:
    CATEGORY = "H3 Metal"
    FUNCTION = "select"
    RETURN_TYPES = ("H3_NATURAL_REGION",)
    RETURN_NAMES = ("region",)
    DESCRIPTION = (
        "Use the same first pass for a selected region and frame range. "
        "Coordinates are in final output pixels. Frame indices begin at zero."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "take": ("H3_METAL_TAKE",),
                "start": ("INT", {"default": 0, "min": 0, "max": 361}),
                "end": ("INT", {"default": 0, "min": 0, "max": 361}),
                "left": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 2}),
                "top": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 2}),
                "width": ("INT", {"default": 192, "min": 8, "max": 4096, "step": 2}),
                "height": ("INT", {"default": 128, "min": 8, "max": 4096, "step": 2}),
                "feather": ("INT", {"default": 24, "min": 0, "max": 512}),
                "fade": ("INT", {"default": 3, "min": 0, "max": 48}),
                "strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def select(self, take, start, end, left, top, width, height, feather, fade, strength):
        take = coerce(take)
        if not 0 <= strength <= 1:
            raise ValueError("Use a strength between zero and one.")
        if not strength:
            return (None,)
        if not 0 <= start <= end < take.settings["frames"]:
            raise ValueError("Check the selected frame range, or set strength to zero.")
        opts = dict(
            source=str(take.video),
            start=start,
            end=end,
            left=left,
            top=top,
            width=width,
            height=height,
            feather=feather,
            fade=fade,
            strength=strength,
        )
        return ((source_id(take), opts),)


class H3NaturalMix:
    CATEGORY = "H3 Metal"
    FUNCTION = "blend"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    DESCRIPTION = "Blend verified face detail while keeping the original timing, color and audio. Adjusting amount alone never invokes H3 again."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layer": ("H3_NATURAL_LAYER",),
                "patch": ("H3_NATURAL_PATCH",),
                "amount": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {"region": ("H3_NATURAL_REGION",)},
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return version()

    def blend(self, layer, patch, amount, unique_id=None, region=None):
        if not 0 <= amount <= 1:
            raise ValueError("Blend strength must be between zero and one.")
        if layer.source != patch.source:
            raise ValueError("The two branches must start from the same H3 first pass.")
        mm.throw_exception_if_processing_interrupted()
        if region is not None and region[0] != layer.source:
            raise ValueError("The selected region must use the same H3 first pass.")
        if (amount == 0 or patch.video is None) and region is None:
            return (read_video(layer.video),)
        folder, cache = bridge.workspace()
        env = bridge.environment(cache, "aligned")
        start = time.monotonic()
        bar = ProgressBar(100, node_id=unique_id)
        out = folder / "finished.mp4"
        bridge.base.report(bar, "Matching eyes and lips", 0)
        try:
            args = [
                sys.executable,
                str(HERE / "finish.py"),
                str(layer.video),
                str(patch.video or ""),
                str(patch.metadata or ""),
                str(out),
                str(amount),
                str(folder / "stats.json"),
            ]
            if region is not None:
                config = folder / "region.json"
                config.write_text(json.dumps(region[1], allow_nan=False))
                args += ["--region", str(config)]
            bridge.base.run_process([*args, "--optional-face"], env, folder / "mix.log", None)
            if unavailable(bar, folder):
                return (read_video(layer.video),)
            log.info("H3 blended video %s in %.2fs", out, time.monotonic() - start)
            bar.update_absolute(100)
            bridge.base.report(bar, "Face blend completed", time.monotonic() - start)
            return (read_video(out),)
        except BaseException:
            out.unlink(missing_ok=True)
            raise


NODE_CLASS_MAPPINGS = {
    "H3NaturalFirstPass": H3NaturalFirstPass,
    "H3NaturalRegion": H3NaturalRegion,
    "H3NaturalWide": H3NaturalWide,
    "H3NaturalFace": H3NaturalFace,
    "H3NaturalMix": H3NaturalMix,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3NaturalFirstPass": "H3 Metal · Resumable First Pass",
    "H3NaturalRegion": "H3 Metal · Keep First-Pass Region",
    "H3NaturalWide": "H3 Metal · Whole Frame",
    "H3NaturalFace": "H3 Metal · Face Detail",
    "H3NaturalMix": "H3 Metal · Blend Face",
}
