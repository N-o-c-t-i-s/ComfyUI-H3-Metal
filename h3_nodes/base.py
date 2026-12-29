"""Local H3 Metal bridge for ComfyUI."""

import importlib.util
import logging
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from uuid import uuid4

import av
import comfy.model_management as mm
from comfy.utils import ProgressBar
from comfy_api.latest import InputImpl, Types
import folder_paths
from PIL import Image

from . import checkpoint

ROOT = Path(__file__).resolve().parent.parent / "engine"
LORAS = ROOT / "models" / "loras"
MOTION = "minimax_h3_motion_transfer_v1.0_ref2va.safetensors"
spec = importlib.util.spec_from_file_location("h3_metal_launcher", ROOT / "run.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
log = logging.getLogger("H3Metal")


def extra_loras():
    return sorted(
        p.name for p in LORAS.glob("*.safetensors") if p.name != MOTION and "ref2v_turbo_" not in p.name
    )


class H3MetalLoRA:
    CATEGORY = "H3 Metal"
    RETURN_TYPES = ("H3_METAL_LORAS",)
    RETURN_NAMES = ("loras",)
    FUNCTION = "append"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": (extra_loras(),),
                "strength": ("FLOAT", {"default": 0.6, "min": -3.0, "max": 3.0, "step": 0.05}),
            },
            "optional": {"loras": ("H3_METAL_LORAS",)},
        }

    def append(self, name, strength, loras=()):
        if name not in extra_loras() or not math.isfinite(strength):
            raise ValueError("Select a valid local H3 LoRA and a finite strength.")
        return (tuple(loras) + ((name, strength),),)


PHASES = {
    b"open": (0, 2),
    b"video VAE encoder": (2, 4),
    b"Qwen vision": (6, 2),
    b"text encoder": (8, 8),
    b"motion guide": (16, 13),
    b"refine text": (29, 2),
    b"precompute AdaLN": (31, 2),
    b"load transformer core": (33, 12),
    b"denoise": (45, 40),
    b"audio VAE": (85, 3),
    b"video VAE load": (88, 3),
    b"video decode": (91, 7),
    b"FFmpeg": (98, 1),
}


def report(bar, label, seconds):
    if bar is not None and bar.node_id is not None:
        from server import PromptServer

        PromptServer.instance.send_progress_text(f"{label} · {int(seconds)} s", bar.node_id)


def run_process(cmd, env, logfile, bar):
    mm.throw_exception_if_processing_interrupted()
    with logfile.open("ab", buffering=0) as stream, logfile.open("rb") as reader:
        child = subprocess.Popen(
            cmd,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            started = time.monotonic()
            update_at = 0
            label = "Starting H3"
            last = 0
            while True:
                mm.throw_exception_if_processing_interrupted()
                status = child.poll()
                for line in reader:
                    m = re.match(rb"@phase \S+ (\d+) (\d+) (.+)", line)
                    if not m or bar is None:
                        continue
                    done, total, phase = m.groups()
                    if (
                        phase == b"text encoder"
                        and done == total
                        and any(flag in cmd for flag in ("--guide-clip", "--guide-clip-audio"))
                    ):
                        label = "Encoding motion guide"
                    elif phase != b"cold":
                        label = f"{phase.decode()} {int(done)}/{int(total)}"
                    span = PHASES.get(phase)
                    if span:
                        step = span[0] + int(span[1] * int(done) / max(1, int(total)))
                        if step > last:
                            bar.update_absolute(step)
                            last = step
                now = time.monotonic()
                if now >= update_at:
                    report(bar, label, now - started)
                    update_at = now + 1.0
                if status is not None:
                    break
                time.sleep(0.2)
        finally:
            if child.poll() is None:
                launcher.stop_process_group(child, signal.SIGTERM)
        if status:
            reader.seek(max(0, reader.tell() - 1500))
            raise RuntimeError(
                f"H3 Metal exited with {status}. Log: {logfile}\n"
                + reader.read().decode(errors="replace")
            )


def workspace():
    root = Path(folder_paths.get_temp_directory()) / "h3-metal"
    cache = root / "guides"
    cache.mkdir(parents=True, exist_ok=True)
    # Bound old guide data; the clean latents are separate, owned by takes.
    size = 0
    candidates = []
    for entry in cache.glob("*.guide"):
        try:
            st = entry.stat()
        except FileNotFoundError:
            continue
        candidates.append((st.st_mtime, st.st_size, entry))
    for _, length, entry in sorted(candidates, reverse=True):
        size += length
        if size > 768 * 1024**2:
            entry.unlink(missing_ok=True)
    folder = root / uuid4().hex
    folder.mkdir(mode=0o700)
    return folder, cache


def environment(cache, mode):
    env = os.environ.copy()
    env.pop("H3_WARM_OUTPUT", None)
    for name in tuple(env):
        if name.startswith("H3_RESUME_"):
            env.pop(name)
    env["PATH"] = os.pathsep.join(
        [env.get("PATH", ""), str(Path.home() / "homebrew/bin"), "/opt/homebrew/bin", "/usr/local/bin"]
    )
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool, path=env["PATH"]):
            raise RuntimeError(f"{tool} not found. Install FFmpeg and restart ComfyUI.")
    env.update(H3_GUIDE_MODE=mode, H3_GUIDE_CACHE=str(cache))
    return env


def run_engine(
    settings, folder, env, bar, extra, audio=None, remux=False, decode=False, checkpointed=True
):
    mm.throw_exception_if_processing_interrupted()
    output = folder / "video.mp4"
    raw = folder / "generated.mp4" if audio else output
    log_path = folder / "native.log"
    if not os.access(ROOT / "h3", os.X_OK):
        raise RuntimeError("H3 is not built. Run make in the ComfyUI-H3-Metal plugin folder.")
    launcher.preflight_generation(settings, raw)
    command, overrides = launcher.build_command(settings, str(raw))
    command.extend(extra)
    env.update(overrides)
    mm.unload_all_models()
    mm.soft_empty_cache()
    start = time.monotonic()
    log.info(
        "H3 Metal %s x %s, %s frames, seed %s, log %s",
        settings["width"],
        settings["height"],
        settings["frames"],
        settings["seed"],
        log_path,
    )
    if checkpointed:
        with checkpoint.managed(ROOT, command, env) as (native_command, native_env):
            run_process(native_command, native_env, log_path, bar)
    else:
        run_process(command, env, log_path, bar)
    if audio:
        audio_options = (
            ["-c:a", "copy"]
            if remux
            else ["-c:a", "aac", "-af", "apad", "-t", str(settings["frames"] / 24)]
        )
        run_process(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(raw),
                "-i",
                str(audio),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-c:v",
                "copy",
                *audio_options,
                "-movflags",
                "+faststart",
                str(output),
            ],
            env,
            log_path,
            None,
        )
    with av.open(str(output)) as container:
        if not container.streams.video or not container.streams.audio:
            raise RuntimeError(f"H3 returned an incomplete AV file. See {log_path}")
        track = container.streams.video[0]
        if (track.width, track.height) != (
            settings["width"],
            settings["height"],
        ) or track.frames not in (0, settings["frames"]):
            raise RuntimeError(f"H3 output shape mismatch. See {log_path}")
    if raw != output:
        raw.unlink()
    bar.update_absolute(100)
    report(bar, "Decoded" if decode else "Completed", time.monotonic() - start)
    log.info("H3 Metal completed in %.2fs", time.monotonic() - start)
    return output


def motion_args(clip, audio, frames):
    if clip is None:
        return []
    return [
        "--guide-clip-audio" if audio == "guide" else "--guide-clip",
        "0",
        str(clip),
        "--guide-source-frames",
        str(frames),
    ]


def clear_cache_on_change():
    # An explicit reset is available in the ComfyUI queue by changing the
    # seed. Model replacement and rebuilding the native backend also invalidate.
    paths = [ROOT / name for name in ("h3", "h3_shaders.metal", "h3_attention.metal", "model.json")]
    paths.extend(sorted(LORAS.glob("*.safetensors")))
    paths.extend(sorted((ROOT / "models/Ref2VA").rglob("*.safetensors")))
    return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.is_file())


def prepare_inputs(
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
):
    """Stage reference images, a motion clip and independent adapter weights for either graph."""
    if not prompt.strip() or "\0" in prompt:
        raise ValueError("Enter an H3 prompt.")
    if frames not in launcher.GENERATION_FRAMES:
        raise ValueError("Frames must be 22, 39, 56, ... 362 at 24 fps.")
    if turbo and steps not in (4, 8):
        raise ValueError("Choose 4 or 8 steps with Turbo, or disable Turbo.")
    if picture_1 is None and (guide is not None or picture_2 is not None):
        raise ValueError("Connect the subject image to picture_1.")
    if guide is None and audio_mode != "generate":
        raise ValueError("Audio guidance and original sound require a guide video.")
    if guide is not None and guide.get_duration() * 24 + 0.5 < frames:
        raise ValueError("The guide is shorter than the requested video. Reduce frames.")
    if not all(math.isfinite(v) for v in (motion_strength, turbo_strength)):
        raise ValueError("LoRA strengths must be finite.")
    if guide is not None and not prompt.lstrip().startswith("motion_transfer:"):
        prompt = "motion_transfer:\n" + prompt
    args = [
        f"--prompt={prompt}",
        "--width",
        str(width),
        "--height",
        str(height),
        "--frames",
        str(frames),
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        "--attention",
        attention,
        "--turbo",
        str(steps) if turbo else "off",
        "--turbo-weight",
        str(turbo_strength),
    ]
    idx = 0
    for batch in (picture_1, picture_2):
        if batch is None:
            continue
        if idx + len(batch) > 9:
            raise ValueError("H3 accepts at most nine images in total.")
        for frame in batch:
            idx += 1
            png = folder / f"ref-{idx}.png"
            rgb = frame[:, :, :3].detach().cpu().mul(255).round().clamp(0, 255).byte().numpy()
            Image.fromarray(rgb).save(png)
            args.extend(["--reference", str(png)])
    for name, weight in loras:
        if name not in extra_loras() or not math.isfinite(weight):
            raise ValueError("Invalid H3 LoRA.")
        if weight:
            args.extend(["--lora", str(LORAS / name), str(weight)])
    if guide is not None and motion_strength:
        args.extend(["--lora", str(LORAS / MOTION), str(motion_strength)])
    config, keys = launcher.load_config(launcher.DEFAULT_CONFIG)
    config.update(sampler=sampler, loras=[], reference=None)
    settings = launcher.resolve_settings(launcher.build_parser().parse_args(args), config, keys)
    clip = None
    if guide is not None:
        clip = folder / "guide.mp4"
        guide.save_to(str(clip), format=Types.VideoContainer.MP4)
        if audio_mode != "generate":
            with av.open(str(clip)) as source:
                if not source.streams.audio:
                    raise ValueError("Silent guide. Choose generate to synthesize the audio.")
    return settings, clip


class H3MetalGenerate:
    CATEGORY = "H3 Metal"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "generate"
    DESCRIPTION = "Singularity V3 Ref2VA INT8. Connect a picture and a VIDEO to transfer motion. Guide starts at frame 0. Output at 24 fps."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A red fox turns its head in falling snow. Soft wind, no music.",
                    },
                ),
                "width": ("INT", {"default": 768, "min": 32, "max": 1344, "step": 32}),
                "height": ("INT", {"default": 448, "min": 32, "max": 1344, "step": 32}),
                "frames": (
                    "INT",
                    {
                        "default": 56,
                        "min": 22,
                        "max": 362,
                        "step": 17,
                        "tooltip": "24 fps. Use 22, 39, 56, ... 243. Guide must be at least this long.",
                    },
                ),
                "seed": (
                    "INT",
                    {"default": 42, "min": 0, "max": 0xFFFFFFFF, "control_after_generate": True},
                ),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "attention": (["preview4", "preview2", "mps", "dense"],),
                "turbo": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Auto-select a matching 4 or 8 step Turbo."},
                ),
                "turbo_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "motion_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Motion Transfer v1.0, used only with a guide.",
                    },
                ),
                "audio_mode": (["generate", "guide", "keep_original"],),
                "sampler": (["res_multistep", "euler"],),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
            "optional": {
                "picture_1": ("IMAGE",),
                "picture_2": ("IMAGE",),
                "guide": ("VIDEO",),
                "loras": ("H3_METAL_LORAS",),
            },
        }

    def generate(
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
        picture_1=None,
        picture_2=None,
        guide=None,
        loras=(),
        unique_id=None,
    ):
        folder, cache = workspace()
        try:
            mode = os.environ.get("H3_GUIDE_MODE", "aligned")
            env = environment(cache, mode)
            with tempfile.TemporaryDirectory(dir=folder) as staging:
                settings, clip = prepare_inputs(
                    Path(staging),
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
                out = run_engine(
                    settings,
                    folder,
                    env,
                    ProgressBar(100, node_id=unique_id),
                    motion_args(clip, audio_mode, frames),
                    clip if audio_mode == "keep_original" else None,
                    checkpointed=False,
                )
            return (InputImpl.VideoFromFile(str(out)),)
        except BaseException:
            for name in ("video.mp4", "generated.mp4"):
                (folder / name).unlink(missing_ok=True)
            raise

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return os.environ.get("H3_GUIDE_MODE", "aligned"), clear_cache_on_change()


NODE_CLASS_MAPPINGS = {"H3MetalGenerate": H3MetalGenerate, "H3MetalLoRA": H3MetalLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3MetalGenerate": "H3 Metal · Singularity V3",
    "H3MetalLoRA": "H3 Metal · LoRA",
}
