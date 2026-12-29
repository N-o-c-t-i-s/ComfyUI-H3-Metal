"""Two independently cacheable H3 sampling passes for ComfyUI."""

from __future__ import annotations
import logging
from pathlib import Path
import shutil
import sys
from typing import NamedTuple

import comfy.model_management as mm
from comfy.utils import ProgressBar
from comfy_api.latest import InputImpl

from . import base, saved_take
from .base import clear_cache_on_change, environment, motion_args, run_engine, workspace

ENGINE = base.ROOT
ROOT = ENGINE.parent
log = logging.getLogger("H3MetalRefine")


class Take(NamedTuple):
    settings: dict
    clip: Path | None
    latent: Path
    video: Path
    guide_mode: str
    audio_mode: str
    motion_strength: float


class H3MetalFirstPass:
    DEPRECATED = True
    CATEGORY = "H3 Metal"
    RETURN_TYPES = ("VIDEO", "H3_METAL_TAKE")
    RETURN_NAMES = ("video", "take")
    FUNCTION = "sample"
    DESCRIPTION = "First pass with clean H3 video and audio latents. Connect take to H3 Metal Refine. The video output works independently."

    @classmethod
    def INPUT_TYPES(cls):
        schema = base.H3MetalGenerate.INPUT_TYPES()
        schema["required"]["guide_encoder"] = (
            ["aligned", "aligned_exact", "tensor", "exact"],
            {
                "tooltip": "Aligned follows the H3 17-frame grid with M5 TensorOps. Aligned exact uses the same timing in F32. Tensor and exact retain the older continuous timing."
            },
        )
        schema["required"]["width"][1]["default"] = 608
        schema["required"]["height"][1]["default"] = 352
        schema["required"]["steps"][1]["default"] = 8
        schema["required"]["sampler"] = (["euler", "res_multistep"],)
        return schema

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return clear_cache_on_change()

    def sample(
        self,
        prompt,
        width,
        height,
        frames,
        seed,
        steps,
        attention,
        turbo,
        turbo_strength,
        motion_strength,
        audio_mode,
        sampler,
        guide_encoder,
        picture_1=None,
        picture_2=None,
        guide=None,
        loras=(),
        unique_id=None,
        storage=None,
    ):
        folder, cache = workspace()
        try:
            env = environment(cache, guide_encoder)
            settings, clip = base.prepare_inputs(
                folder,
                prompt,
                width,
                height,
                frames,
                seed,
                steps,
                attention,
                turbo,
                turbo_strength,
                motion_strength,
                audio_mode,
                sampler,
                picture_1,
                picture_2,
                guide,
                loras,
            )
            latent = folder / "clean.av"
            extra = motion_args(clip, audio_mode, frames) + ["--latent-out", str(latent)]
            bar = ProgressBar(100, node_id=unique_id)
            entry = None
            if storage is not None:
                if storage not in ("saved_only", "reuse_or_generate"):
                    raise ValueError("Invalid first-pass storage policy.")
                key = saved_take.fingerprint(ENGINE, settings, clip, guide_encoder, audio_mode)
                entry = ROOT / "saved-first" / key
            if entry is not None and saved_take.restore(entry, folder):
                log.info("Reused verified H3 first pass %s", entry.name[:16])
                out = folder / "video.mp4"
                bar.update_absolute(100)
                base.report(bar, "Restored saved first pass", 0)
            elif storage == "saved_only":
                raise ValueError(
                    "No saved first pass matches these inputs. Restore the original "
                    "settings or select reuse_or_generate to render and save a new first pass."
                )
            else:
                out = run_engine(
                    settings, folder, env, bar, extra, clip if audio_mode == "keep_original" else None
                )
                if entry is not None:
                    saved_take.save(entry, folder)
                    log.info("Saved H3 first pass %s", entry.name[:16])
            if not latent.is_file() or not latent.stat().st_size:
                raise RuntimeError("The engine did not write the first-pass latent.")
            return InputImpl.VideoFromFile(str(out)), Take(
                settings, clip, latent, out, guide_encoder, audio_mode, motion_strength
            )
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise


class H3MetalSavedFirstPass(H3MetalFirstPass):
    DEPRECATED = True
    DESCRIPTION = (
        "Reuse a locally saved clean H3 first pass across restarts. "
        "Saved only stops on a miss. Reuse or generate stores new inputs in saved-first."
    )

    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema["required"]["storage"] = (
            ["saved_only", "reuse_or_generate"],
            {
                "tooltip": "Saved only avoids a new render. Reuse or generate saves a new clean AV latent and first-pass MP4 if missing."
            },
        )
        return schema


class H3MetalRefine:
    DEPRECATED = True
    CATEGORY = "H3 Metal"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "refine"
    DESCRIPTION = "Resize the clean video latent and sample again. Preserve first-pass audio by default. Set steps to 0 to decode without re-sampling."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "take": ("H3_METAL_TAKE",),
                "width": ("INT", {"default": 1216, "min": 32, "max": 1344, "step": 32}),
                "height": ("INT", {"default": 704, "min": 32, "max": 1344, "step": 32}),
                "upscale": (["lbh", "bicubic", "bilinear"],),
                "tier": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 6,
                        "tooltip": "LBH sharpness. Lower preserves more of the input.",
                    },
                ),
                "steps": ("INT", {"default": 2, "min": 0, "max": 12}),
                "sigma": (
                    "FLOAT",
                    {
                        "default": 0.28,
                        "min": 0.01,
                        "max": 0.99,
                        "step": 0.01,
                        "tooltip": "Starting video noise level. Higher redraws more.",
                    },
                ),
                "guide_grid": (
                    ["source", "full", "off"],
                    {
                        "tooltip": "Source reuses the original motion grid, full re-encodes at the new size, off removes guide and motion LoRA."
                    },
                ),
                "sampler": (["euler", "res_multistep"],),
                "audio": (["first_pass", "resample"],),
                "extra_prompt": ("STRING", {"multiline": True, "default": ""}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return tuple(
            p.stat().st_mtime_ns
            for p in [
                ROOT / "resize_av.py",
                ENGINE / "libh3latent.dylib",
                *sorted((ROOT / "upscaler").glob("*.safetensors")),
            ]
        )

    def refine(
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
        if not isinstance(take, Take) or not take.latent.is_file() or not take.video.is_file():
            raise ValueError("Re-run the local first pass to refresh its temporary H3 latents.")
        settings = take.settings.copy()
        w, h = settings["width"], settings["height"]
        if (
            width % 32
            or height % 32
            or not w <= width <= 4 * w
            or not h <= height <= 4 * h
            or width * height > 1344 * 768
            or abs(width * h / (height * w) - 1) > 0.05
        ):
            raise ValueError(
                f"Choose multiples of 32 at least {w} x {h}, within 5% of the original aspect and 1344 x 768 total area."
            )
        if not steps and (width, height) == (w, h):
            return (InputImpl.VideoFromFile(str(take.video)),)
        if not 0 < sigma < 1 or not 0 <= steps <= 12 or "\0" in extra_prompt:
            raise ValueError("Invalid refinement parameters.")
        folder, cache = workspace()
        try:
            bar = ProgressBar(100, node_id=unique_id)
            env = environment(cache, take.guide_mode)
            latent = take.latent
            if (width, height) != (w, h):
                mm.throw_exception_if_processing_interrupted()
                mm.unload_all_models()
                mm.soft_empty_cache()
                latent = folder / "enlarged.av"
                base.report(bar, "Upscaling video latent", 0)
                base.run_process(
                    [
                        sys.executable,
                        str(ROOT / "resize_av.py"),
                        str(take.latent),
                        str(latent),
                        str(width),
                        str(height),
                        "--method",
                        upscale,
                        "--tier",
                        str(tier),
                    ],
                    env,
                    folder / "resize.log",
                    None,
                )
            settings.update(
                width=width, height=height, steps=max(steps, 1), sampler=sampler, scheduler="simple"
            )
            settings["loras"] = list(take.settings["loras"])
            extra = []
            if steps:
                extra += ["--refine-from", str(latent), "--refine-sigma", str(sigma)]
                if take.clip and guide_grid != "off":
                    extra += motion_args(take.clip, take.audio_mode, settings["frames"])
                    if guide_grid == "source":
                        extra += ["--guide-width", str(w), "--guide-height", str(h)]
                elif take.clip:
                    settings["loras"] = [
                        l for l in settings["loras"] if Path(l["path"]).name != base.MOTION
                    ]
                    settings["prompt"] = (
                        settings["prompt"].lstrip().removeprefix("motion_transfer:").lstrip()
                    )
                if extra_prompt.strip():
                    settings["prompt"] += "\n" + extra_prompt.strip()
            else:
                extra += ["--decode-av", str(latent)]
                settings.update(loras=[], reference=[], sampler="euler")
            out = run_engine(
                settings,
                folder,
                env,
                bar,
                extra,
                take.video if audio == "first_pass" or not steps else None,
                remux=True,
                decode=not steps,
            )
            if latent != take.latent:
                latent.unlink()
            return (InputImpl.VideoFromFile(str(out)),)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise


NODE_CLASS_MAPPINGS = {
    "H3MetalFirstPass": H3MetalFirstPass,
    "H3MetalSavedFirstPass": H3MetalSavedFirstPass,
    "H3MetalRefine": H3MetalRefine,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3MetalFirstPass": "H3 Metal · First Pass",
    "H3MetalSavedFirstPass": "H3 Metal · Saved First Pass",
    "H3MetalRefine": "H3 Metal · Refine",
}
