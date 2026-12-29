#!/usr/bin/env python3
"""Launch Singularity V3 INT8 generation with local telemetry."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO, TextIO


ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "model.json"
H3_BINARY = ROOT / "h3"
CHECKPOINT_RELATIVE = Path("Ref2VA/transformer/Minimax-h3_Singularity_ref2va_v3_pruned_int8.safetensors")
CHECKPOINT_BYTES = 20_967_647_456
GENERATION_FRAMES = tuple(range(22, 363, 17))
TELEMETRY_INTERVAL_SECONDS = 1.0

DEFAULT_CONFIG_VALUES: dict[str, Any] = {
    "prompt": (
        "A red fox turns its head toward the camera in a snowy pine forest. "
        "Its ears twitch and snowflakes drift past. A soft winter breeze "
        "rustles the branches. Cinematic wildlife photography."
    ),
    "width": 768,
    "height": 448,
    "frames": 56,
    "steps": 20,
    "seed": 42,
    "reference": None,
    "attention": "mps",
    "turbo": "off",
    "loras": [],
    "turbo_models": {
        "4": ("models/loras/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"),
        "8": ("models/loras/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"),
    },
    "turbo_weight": 1.0,
    "video_shift": 12.0,
    "audio_shift": 3.0,
    "vae_precision": "bf16",
    "sampler": "res_multistep",
    "scheduler": "simple",
    "model_dir": "models",
}

SAMPLERS = {"euler", "lcm", "res_multistep", "er_sde"}
SCHEDULERS = {"serving", "simple", "beta", "beta57", "sgm_uniform"}
VAE_PRECISIONS = {"f32", "bf16"}


class LauncherError(Exception):
    """A launcher error with a caller-visible process exit status."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class InterruptState:
    """Records a termination signal observed by the launcher."""

    def __init__(self) -> None:
        self.signum = 0

    def handler(self, signum: int, _frame: Any) -> None:
        if not self.signum:
            self.signum = signum


def fail(message: str, exit_code: int = 1) -> None:
    raise LauncherError(message, exit_code)


def require_string(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        fail(f"{name} must be a nonempty string", 2)
    return value


def require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        fail(f"{name} must be an integer", 2)
    return value


def require_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail(f"{name} must be a number", 2)
    result = float(value)
    if not math.isfinite(result):
        fail(f"{name} must be finite", 2)
    return result


def parse_turbo(value: Any, name: str = "turbo") -> int | str:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "off":
            return "off"
        if lowered in {"4", "8"}:
            return int(lowered)
    if isinstance(value, int) and not isinstance(value, bool) and value in {4, 8}:
        return value
    fail(f"{name} must be 4, 8, or off", 2)


def align_frames(requested: int) -> int:
    if requested < 5 or requested > 362:
        fail("frames must be in the upstream range 5..362", 2)
    return min(GENERATION_FRAMES, key=lambda count: abs(count - requested))


def parse_lora_entries(value: Any, name: str) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        fail(f"{name} must be a list", 2)
    result: list[dict[str, Any]] = []
    for index, entry in enumerate(value):
        label = f"{name}[{index}]"
        if not isinstance(entry, dict):
            fail(f"{label} must be an object with path and weight", 2)
        path = require_string(entry.get("path"), f"{label}.path")
        weight = require_number(entry.get("weight"), f"{label}.weight")
        result.append({"path": path, "weight": weight})
    return result


def load_config(path: Path) -> tuple[dict[str, Any], set[str]]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except OSError as error:
        fail(f"cannot read config {path}: {error}", 2)
    except json.JSONDecodeError as error:
        fail(f"invalid JSON in {path}: {error}", 2)
    if not isinstance(raw, dict):
        fail("config root must be a JSON object", 2)

    config = DEFAULT_CONFIG_VALUES.copy()
    for key in DEFAULT_CONFIG_VALUES:
        if key in raw:
            config[key] = raw[key]
    return config, set(raw)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a video with the local ConvRot INT8 H3 DiT.",
        allow_abbrev=False,
    )
    parser.add_argument("--prompt", help="override the prompt")
    parser.add_argument(
        "--reference", action="append", help="Ref2VA image in prompt order; repeat for more images"
    )
    parser.add_argument(
        "--attention",
        choices=("mps", "dense", "preview2", "preview4"),
        help="Original MPS, full NAX, or approximate NAX video attention",
    )
    parser.add_argument("--width", type=int, help="output width")
    parser.add_argument("--height", type=int, help="output height")
    parser.add_argument("--frames", type=int, help="requested frame count")
    parser.add_argument("--steps", type=int, help="denoising step count")
    parser.add_argument("--seed", type=int, help="random seed")
    parser.add_argument(
        "--turbo",
        metavar="4|8|off",
        help="select a matching Ref2VA Turbo LoRA",
    )
    parser.add_argument(
        "--turbo-weight",
        type=float,
        help="override the Turbo LoRA strength",
    )
    parser.add_argument(
        "--lora",
        action="append",
        nargs=2,
        default=[],
        metavar=("PATH", "WEIGHT"),
        help="append a LoRA path and strength; repeat for multiple LoRAs",
    )
    parser.add_argument("--output", help="primary MP4 output path")
    parser.add_argument("--warm-output", help="second render output path")
    parser.add_argument("--config", help="model JSON path")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and print the command without generating",
    )
    return parser


def resolve_config_path(raw: str | None) -> Path:
    if raw is None:
        return DEFAULT_CONFIG
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def access_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sidecar_paths(output_path: Path) -> tuple[Path, Path]:
    return (
        output_path.with_suffix(".log"),
        output_path.with_suffix(".metrics.jsonl"),
    )


def select_output(raw_output: str | None) -> tuple[str, Path]:
    if raw_output is not None:
        raw = require_string(raw_output, "output")
        return raw, access_path(raw)

    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for attempt in range(1000):
        suffix = "" if attempt == 0 else f"-{attempt}"
        raw = f"renders/h3-{stamp}-{os.getpid()}{suffix}.mp4"
        path = ROOT / raw
        log_path, metrics_path = sidecar_paths(path)
        if not (os.path.lexists(path) or os.path.lexists(log_path) or os.path.lexists(metrics_path)):
            return raw, path
    fail("cannot select a unique output path under renders/", 1)


def format_number(value: float) -> str:
    return repr(float(value))


def resolve_settings(
    args: argparse.Namespace, config: dict[str, Any], raw_config_keys: set[str]
) -> dict[str, Any]:
    prompt = args.prompt if args.prompt is not None else config["prompt"]
    prompt = require_string(prompt, "prompt")

    reference = args.reference if args.reference is not None else config["reference"]
    if reference is None:
        reference = []
    elif not isinstance(reference, list):
        reference = [reference]
    if len(reference) > 9:
        fail("Ref2VA accepts at most nine reference images", 2)
    reference = [require_string(item, "reference") for item in reference]

    width = require_int(args.width if args.width is not None else config["width"], "width")
    height = require_int(args.height if args.height is not None else config["height"], "height")
    if width < 32 or height < 32 or width % 32 or height % 32:
        fail("width and height must be multiples of 32 and at least 32", 2)
    if width * height > 768 * 1344:
        fail("width * height exceeds the supported 768*1344 canvas limit", 2)

    requested_frames = require_int(
        args.frames if args.frames is not None else config["frames"], "frames"
    )
    frames = align_frames(requested_frames)

    turbo = (
        parse_turbo(args.turbo, "turbo")
        if args.turbo is not None
        else parse_turbo(config["turbo"], "config turbo")
    )

    if args.steps is not None:
        steps = require_int(args.steps, "steps")
    elif isinstance(turbo, int) and args.turbo is not None:
        steps = turbo
    elif isinstance(turbo, int) and "steps" not in raw_config_keys:
        steps = turbo
    else:
        steps = require_int(config["steps"], "steps")
    if steps < 1 or steps > 1000:
        fail("steps must be in 1..1000 for an explicit scheduler", 2)

    if isinstance(turbo, int) and steps != turbo:
        fail("Choose the matching first-pass step count for the selected Turbo LoRA.", 2)

    seed = require_int(args.seed if args.seed is not None else config["seed"], "seed")
    if seed < 0 or seed > (1 << 64) - 1:
        fail("seed must be an unsigned 64-bit integer", 2)

    loras = parse_lora_entries(config["loras"], "loras")
    for index, item in enumerate(args.lora):
        path = require_string(item[0], f"lora[{index}].path")
        weight = require_number(float(item[1]), f"lora[{index}].weight")
        loras.append({"path": path, "weight": weight})

    turbo_models = config["turbo_models"]
    if not isinstance(turbo_models, dict):
        fail("turbo_models must be an object", 2)
    turbo_weight = require_number(
        args.turbo_weight if args.turbo_weight is not None else config["turbo_weight"],
        "turbo_weight",
    )
    if isinstance(turbo, int):
        turbo_model = require_string(turbo_models.get(str(turbo)), f"turbo_models.{turbo}")
        loras.append({"path": turbo_model, "weight": turbo_weight})

    video_shift = require_number(config["video_shift"], "video_shift")
    audio_shift = require_number(config["audio_shift"], "audio_shift")
    if video_shift <= 0.0 or audio_shift <= 0.0:
        fail("video_shift and audio_shift must be positive", 2)

    vae_precision = require_string(config["vae_precision"], "vae_precision")
    if vae_precision not in VAE_PRECISIONS:
        fail("vae_precision must be f32 or bf16", 2)

    sampler = require_string(config["sampler"], "sampler")
    if sampler not in SAMPLERS:
        fail(f"sampler must be one of {sorted(SAMPLERS)}", 2)

    scheduler = require_string(config["scheduler"], "scheduler")
    if scheduler not in SCHEDULERS:
        fail(f"scheduler must be one of {sorted(SCHEDULERS)}", 2)

    model_dir = require_string(config["model_dir"], "model_dir")
    attention = args.attention or config["attention"]
    if attention not in ("mps", "dense", "preview2", "preview4"):
        fail("unknown attention mode", 2)

    return {
        "prompt": prompt,
        "reference": reference,
        "attention": attention,
        "width": width,
        "height": height,
        "requested_frames": requested_frames,
        "frames": frames,
        "steps": steps,
        "seed": seed,
        "turbo": turbo,
        "turbo_weight": turbo_weight,
        "loras": loras,
        "video_shift": video_shift,
        "audio_shift": audio_shift,
        "vae_precision": vae_precision,
        "sampler": sampler,
        "scheduler": scheduler,
        "model_dir": model_dir,
    }


def build_command(settings: dict[str, Any], output_raw: str) -> tuple[list[str], dict[str, str]]:
    command = [
        "./h3",
        "-d",
        settings["model_dir"],
        "--prompt",
        settings["prompt"],
        "--output",
        output_raw,
        "--width",
        str(settings["width"]),
        "--height",
        str(settings["height"]),
        "--frames",
        str(settings["frames"]),
        "--steps",
        str(settings["steps"]),
        "--seed",
        str(settings["seed"]),
        "--profile",
        "--layers",
        "50",
        "--reuse",
        "1",
        "--core-reuse",
        "1",
        "--ref-image-size",
        "match",
        "--sampler",
        settings["sampler"],
        "--scheduler",
        settings["scheduler"],
        "--video-shift",
        format_number(settings["video_shift"]),
        "--audio-shift",
        format_number(settings["audio_shift"]),
        "--lora-model",
        "ref2va" if settings["reference"] else "fl2va",
    ]
    for image in settings["reference"]:
        command.extend(["--ref-image", image])
    for lora in settings["loras"]:
        command.extend(["--lora", lora["path"], format_number(lora["weight"])])

    environment = {
        "H3_TIMELINE": "1",
        "H3_NAX_ATTENTION": settings["attention"],
        "H3_QWEN_PREFETCH_DEPTH": "1",
        "H3_QWEN_PREFETCH": "3",
        "H3_QWEN_INT8_THREADS": "3",
        "H3_NAX_DIAGNOSTIC": "1",
        "H3_VAE_PRECISION": settings["vae_precision"],
    }
    return command, environment


def require_regular_file(path: Path, label: str) -> None:
    if not path.is_file():
        fail(f"{label} is missing: {display_path(path)}", 1)


def preflight_generation(settings: dict[str, Any], output_path: Path) -> None:
    model_root = access_path(settings["model_dir"])
    checkpoint = model_root / CHECKPOINT_RELATIVE
    if (
        not (model_root / "Ref2VA").is_dir()
        or not (model_root / "FL2VA").is_symlink()
        or ((model_root / "FL2VA").resolve() != (model_root / "Ref2VA").resolve())
    ):
        fail(
            "Expected FL2VA -> Ref2VA in the model directory. Run scripts/models.py from the plugin root.",
            1,
        )
    require_regular_file(checkpoint, "required Ref2VA INT8 checkpoint")
    try:
        actual_size = checkpoint.stat().st_size
    except OSError as error:
        fail(f"cannot stat checkpoint {display_path(checkpoint)}: {error}", 1)
    if actual_size != CHECKPOINT_BYTES:
        fail(
            "checkpoint size mismatch for "
            f"{display_path(checkpoint)}: got {actual_size} bytes, "
            f"expected {CHECKPOINT_BYTES} bytes",
            1,
        )

    for image in settings["reference"]:
        require_regular_file(access_path(image), "reference image")
    for index, lora in enumerate(settings["loras"]):
        require_regular_file(access_path(lora["path"]), f"LoRA[{index}]")

    log_path, metrics_path = sidecar_paths(output_path)
    if os.path.lexists(output_path):
        fail(f"output already exists: {display_path(output_path)}", 1)
    if os.path.lexists(log_path):
        fail(f"log already exists: {display_path(log_path)}", 1)
    if os.path.lexists(metrics_path):
        fail(f"metrics already exists: {display_path(metrics_path)}", 1)


def signal_group(process: subprocess.Popen[bytes], signum: int) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def stop_process_group(process: subprocess.Popen[bytes], initial_signal: int) -> None:
    for signum, timeout in (
        (initial_signal, 3.0),
        (signal.SIGTERM, 2.0),
        (signal.SIGKILL, 1.0),
    ):
        if process.poll() is None:
            signal_group(process, signum)
        try:
            process.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            continue
    if process.poll() is None:
        process.kill()
        process.wait()
    signal_group(process, signal.SIGTERM)


def pump_output(
    process: subprocess.Popen[bytes],
    log_stream: BinaryIO,
    interrupts: InterruptState,
) -> int:
    assert process.stdout is not None
    descriptor = process.stdout.fileno()
    terminal_ok = True
    while True:
        if interrupts.signum:
            stop_process_group(process, interrupts.signum)
            break
        try:
            ready, _, _ = select.select([descriptor], [], [], 0.2)
        except InterruptedError:
            continue
        if not ready:
            if process.poll() is not None:
                break
            continue
        chunk = os.read(descriptor, 65536)
        if not chunk:
            break
        log_stream.write(chunk)
        log_stream.flush()
        if terminal_ok:
            try:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            except (BrokenPipeError, OSError):
                terminal_ok = False
    return process.wait()


def run_checked_stream(
    command: list[str],
    log_stream: BinaryIO,
    interrupts: InterruptState,
    *,
    environment: dict[str, str] | None = None,
) -> tuple[int, subprocess.Popen[bytes]]:
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
        start_new_session=True,
    )
    return pump_output(process, log_stream, interrupts), process


def capture_command(
    command: list[str], timeout: float = 3.0
) -> tuple[subprocess.CompletedProcess[str] | None, str | None]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return result, None
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, str(error)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def telemetry_sample(pid: int, started_monotonic: float) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "timestamp": utc_now(),
        "elapsed_seconds": round(time.monotonic() - started_monotonic, 3),
        "pid": pid,
    }

    result, error = capture_command(["ioreg", "-r", "-c", "AGXAccelerator"])
    if error is not None:
        sample["ioreg_error"] = error
    elif result is not None:
        performance_line = next(
            (line.strip() for line in result.stdout.splitlines() if '"PerformanceStatistics"' in line),
            "",
        )
        if performance_line:
            sample["ioreg_performance_statistics"] = performance_line
        match = re.search(r'"Device Utilization %"\s*=\s*(\d+)', result.stdout)
        if match:
            sample["agx_device_utilization_percent"] = int(match.group(1))
        match = re.search(r'"In use system memory"\s*=\s*(\d+)', result.stdout)
        if match:
            sample["agx_in_use_system_memory_bytes"] = int(match.group(1))
        if result.returncode != 0:
            sample["ioreg_returncode"] = result.returncode

    result, error = capture_command(["sysctl", "vm.swapusage"])
    if error is not None:
        sample["vm_swapusage_error"] = error
    elif result is not None:
        sample["vm_swapusage"] = result.stdout.rstrip("\r\n")
        if result.returncode != 0:
            sample["vm_swapusage_returncode"] = result.returncode

    result, error = capture_command(["ps", "-o", "rss=", "-p", str(pid)])
    if error is not None:
        sample["ps_rss_error"] = error
    elif result is not None:
        raw_rss = result.stdout.strip()
        sample["ps_rss"] = raw_rss
        if result.returncode == 0 and raw_rss.isdigit():
            sample["process_rss_kib"] = int(raw_rss)
        elif result.returncode != 0:
            sample["ps_rss_returncode"] = result.returncode

    result, error = capture_command(["vm_stat"])
    if error is not None:
        sample["vm_stat_error"] = error
    elif result is not None:
        sample["vm_stat"] = result.stdout
        if result.returncode != 0:
            sample["vm_stat_returncode"] = result.returncode

    return sample


def telemetry_worker(
    pid: int,
    started_monotonic: float,
    metrics_stream: TextIO,
    stopped: threading.Event,
) -> None:
    deadline = started_monotonic
    try:
        while not stopped.is_set():
            sample = telemetry_sample(pid, started_monotonic)
            metrics_stream.write(json.dumps(sample, separators=(",", ":")) + "\n")
            metrics_stream.flush()
            deadline += TELEMETRY_INTERVAL_SECONDS
            delay = max(0.0, deadline - time.monotonic())
            if stopped.wait(delay):
                break
    except Exception as error:  # Telemetry must never terminate generation.
        try:
            metrics_stream.write(
                json.dumps(
                    {
                        "timestamp": utc_now(),
                        "telemetry_error": str(error),
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )
            metrics_stream.flush()
        except Exception:
            pass


def print_dry_run(
    settings: dict[str, Any],
    output_raw: str,
    warm_output: str | None,
    command: list[str],
    environment: dict[str, str],
) -> None:
    output_path = access_path(output_raw)
    log_path, metrics_path = sidecar_paths(output_path)
    print("Dry run: no files written and model weights not checked.")
    print(f"Frames: requested {settings['requested_frames']} -> nearest legal {settings['frames']}")
    print(f"Output: {output_raw}")
    print(f"Warm output: {warm_output if warm_output is not None else '(disabled)'}")
    print(f"Log: {display_path(log_path)}")
    print(f"Metrics: {display_path(metrics_path)}")
    print("Environment overrides:")
    for key in sorted(environment):
        print(f"  {key}={environment[key]}")
    if warm_output is not None:
        print(f"  H3_WARM_OUTPUT={warm_output}")
    print("Command:")
    print(f"  {shlex.join(command)}")


def append_log_note(log_stream: BinaryIO, message: str, *, include_terminal: bool = True) -> None:
    encoded = (message.rstrip("\n") + "\n").encode("utf-8")
    log_stream.write(encoded)
    log_stream.flush()
    if include_terminal:
        try:
            sys.stdout.buffer.write(encoded)
            sys.stdout.buffer.flush()
        except (BrokenPipeError, OSError):
            pass


def generation_exit_code(returncode: int) -> int:
    return returncode if returncode >= 0 else 128 - returncode


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = resolve_config_path(args.config)
    config, raw_config_keys = load_config(config_path)
    settings = resolve_settings(args, config, raw_config_keys)

    output_raw, output_path = select_output(args.output)
    log_path, metrics_path = sidecar_paths(output_path)

    warm_output = args.warm_output
    if warm_output is not None:
        warm_output = require_string(warm_output, "warm output")
        warm_path = access_path(warm_output)
        if os.path.abspath(warm_path) == os.path.abspath(output_path):
            fail("warm output must differ from the primary output", 2)

    command, overrides = build_command(settings, output_raw)
    environment = os.environ.copy()
    environment.pop("H3_WARM_OUTPUT", None)
    environment.update(overrides)
    if warm_output is not None:
        environment["H3_WARM_OUTPUT"] = warm_output

    if args.dry_run:
        if warm_output is not None and os.path.lexists(access_path(warm_output)):
            fail(f"warm output already exists: {display_path(access_path(warm_output))}", 1)
        if os.path.lexists(output_path):
            fail(f"output already exists: {display_path(output_path)}", 1)
        print_dry_run(
            settings,
            output_raw,
            warm_output,
            command,
            overrides,
        )
        return 0

    preflight_generation(settings, output_path)
    if settings["attention"] != "mps":
        require_regular_file(ROOT / "h3_attention.metal", "NAX attention shader")
    if settings["attention"].startswith("preview"):
        print("Preview uses approximate attention over distant video tokens.", flush=True)
    if warm_output is not None and os.path.lexists(access_path(warm_output)):
        fail(f"warm output already exists: {display_path(access_path(warm_output))}", 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        log_stream = log_path.open("xb", buffering=0)
    except OSError as error:
        fail(f"cannot create log {display_path(log_path)}: {error}", 1)

    interrupts = InterruptState()
    previous_handlers: dict[int, Any] = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, interrupts.handler)

    def restore_handlers() -> None:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

    metrics_stream: TextIO | None = None
    sampler_thread: threading.Thread | None = None
    sampler_stopped = threading.Event()
    child_process: subprocess.Popen[bytes] | None = None
    try:
        if not H3_BINARY.is_file() or not os.access(H3_BINARY, os.X_OK):
            append_log_note(log_stream, "launcher: building missing h3 binary")
            try:
                build_code, _ = run_checked_stream(["make", "h3"], log_stream, interrupts)
            except OSError as error:
                append_log_note(log_stream, f"launcher: cannot run make: {error}")
                return 1
            if interrupts.signum:
                return 128 + interrupts.signum
            if build_code != 0:
                return generation_exit_code(build_code)

        try:
            metrics_stream = metrics_path.open("x", encoding="utf-8", buffering=1)
        except OSError as error:
            append_log_note(
                log_stream,
                f"launcher: cannot create metrics {display_path(metrics_path)}: {error}",
            )
            return 1

        started_monotonic = time.monotonic()
        try:
            child_process = process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=0,
                start_new_session=True,
            )
        except OSError as error:
            append_log_note(log_stream, f"launcher: cannot launch h3: {error}")
            return 1

        sampler_thread = threading.Thread(
            target=telemetry_worker,
            args=(
                process.pid,
                started_monotonic,
                metrics_stream,
                sampler_stopped,
            ),
            name="h3-telemetry",
            daemon=True,
        )
        sampler_thread.start()
        returncode = pump_output(process, log_stream, interrupts)
        sampler_stopped.set()
        sampler_thread.join(timeout=5.0)

        if interrupts.signum:
            append_log_note(log_stream, f"launcher: interrupted by signal {interrupts.signum}")
            return 128 + interrupts.signum
        return generation_exit_code(returncode)
    except KeyboardInterrupt:
        interrupts.signum = signal.SIGINT
        return 130
    finally:
        sampler_stopped.set()
        if sampler_thread is not None and sampler_thread.is_alive():
            sampler_thread.join(timeout=5.0)
        if child_process is not None and child_process.poll() is None:
            stop_process_group(child_process, signal.SIGTERM)
        if metrics_stream is not None:
            metrics_stream.close()
        log_stream.close()
        restore_handlers()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LauncherError as error:
        print(f"launcher: {error}", file=sys.stderr)
        raise SystemExit(error.exit_code)
    except KeyboardInterrupt:
        print("launcher: interrupted", file=sys.stderr)
        raise SystemExit(130)
