"""Resume a matching H3 job from the most recent verified step."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "engine/h3"
ACTIVE = ROOT / "in-progress"
log = logging.getLogger("H3Natural")

# Operand counts follow the H3 Metal CLI. Parse operands atomically, including
# prompt text that might itself look like a command option.
SINGLE = {
    "-d",
    "--prompt",
    "--output",
    "--width",
    "--height",
    "--frames",
    "--steps",
    "--seed",
    "--layers",
    "--reuse",
    "--core-reuse",
    "--ref-image-size",
    "--sampler",
    "--scheduler",
    "--video-shift",
    "--audio-shift",
    "--lora-model",
    "--ref-image",
    "--guide-source-frames",
    "--guide-width",
    "--guide-height",
    "--refine-from",
    "--refine-sigma",
    "--latent-out",
    "--decode-av",
}
DOUBLE = {"--lora", "--guide-clip", "--guide-clip-audio"}
OUTPUT = {"--output", "--latent-out"}
STAGING = {"--ref-image", "--refine-from", "--guide-clip", "--guide-clip-audio"}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arguments(command):
    pairs = []
    i = 1
    while i < len(command):
        token = command[i]
        if token == "--profile":
            n = 0
        elif token in SINGLE:
            n = 1
        elif token in DOUBLE:
            n = 2
        else:
            raise ValueError(f"Unrecognized internal H3 option {token!r}.")
        if i + n >= len(command):
            raise ValueError("Incomplete H3 command.")
        pairs.append((token, tuple(map(str, command[i + 1 : i + 1 + n]))))
        i += 1 + n
    return pairs


def descriptor(path):
    target = path.resolve(strict=True)
    st = target.stat()
    return str(target), st.st_size, st.st_mtime_ns, st.st_ino


def fingerprint(engine, pairs, env):
    normalized = []
    for key, values in pairs:
        if key in OUTPUT or key == "--profile":
            continue
        if key in STAGING:
            values = (*values[:-1], sha(engine / values[-1]))
        elif key == "--lora":
            values = (descriptor(engine / values[0]), values[1])
        normalized.append((key, values))
    options = dict(pairs)
    model = engine / options["-d"][0] / ("Ref2VA" if options["--lora-model"] == ("ref2va",) else "FL2VA")
    assets = [
        descriptor(p)
        for p in sorted(model.rglob("*"))
        if p.is_file() and p.suffix in (".safetensors", ".json")
    ]
    if not assets:
        raise FileNotFoundError(f"No H3 assets at {model}")
    ignore = {
        "H3_GUIDE_CACHE",
        "H3_YIELD_FILE",
        "H3_TIMELINE",
        "H3_PROFILE",
        "H3_TEST_PORT",
        "H3_NAX_DIAGNOSTIC",
    }
    controls = {
        key: value
        for key, value in env.items()
        if key.startswith("H3_") and key not in ignore and not key.startswith("H3_RESUME_")
    }
    signature = {
        "version": 1,
        "command": normalized,
        "environment": controls,
        "assets": assets,
        "code": [sha(p) for p in (BINARY, engine / "h3_shaders.metal", engine / "h3_attention.metal")],
    }
    return hashlib.sha256(
        json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def progress(file, key):
    """Read just the native header. The H3 loader validates the entire payload before use."""
    if file.is_symlink() or not file.is_file():
        raise ValueError(f"Unexpected checkpoint file {file}.")
    with file.open("rb") as f:
        header = f.read(176)
    if (
        len(header) != 176
        or header[:8] != b"H3NATIVE"
        or struct.unpack_from("<III", header, 8) != (1, 4, 0x01020304)
        or struct.unpack_from("<Q", header, 24)[0] + 40 != file.stat().st_size
        or header[136:168].hex() != key
    ):
        raise ValueError(f"Invalid H3 checkpoint header at {file}.")
    total = struct.unpack_from("<Q", header, 48)[0]
    step = struct.unpack_from("<Q", header, 88)[0]
    if not 0 < step <= total <= 1000:
        raise ValueError(f"Invalid H3 progress at {file}.")
    return step, total


@contextmanager
def managed(engine, command, environment, root=None):
    """Keep two alternating states only when a render is interrupted or fails."""
    if not command or command[0] != "./h3":
        yield command, environment
        return
    pairs = arguments(command)
    options = dict(pairs)
    if "--decode-av" in options or options.get("--scheduler") != ("simple",):
        yield command, environment
        return
    if not os.access(BINARY, os.X_OK):
        raise RuntimeError("The H3 executable is missing. Run make from the plugin directory.")
    key = fingerprint(engine, pairs, environment)
    folder = (root or ACTIVE) / key
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.is_symlink():
        raise ValueError("Unexpected H3 checkpoint directory link.")
    lock = folder / "run.lock"
    with os.fdopen(os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600), "wb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This H3 request is already rendering in another process.") from exc
        files = [folder / "a.h3state", folder / "b.h3state"]
        saved = []
        for file in files:
            if file.exists() or file.is_symlink():
                step, total = progress(file, key)
                saved.append((step, total, file))
        env = {k: v for k, v in environment.items() if not k.startswith("H3_RESUME_")}
        slot = files[0]
        if saved:
            step, total, source = max(saved)
            if total != int(options["--steps"][0]):
                raise ValueError("The selected checkpoint has a different number of steps.")
            slot = files[1] if source == files[0] else files[0]
            env["H3_RESUME_INPUT"] = str(source)
            log.info("Restoring H3 progress %d/%d from %s", step, total, source)
        env.update(H3_RESUME_ID=key, H3_RESUME_OUTPUT=str(slot), H3_RESUME_EVERY="1")
        try:
            yield [str(BINARY), *command[1:]], env
        except BaseException:
            if any(file.is_file() for file in files):
                log.warning(
                    "H3 sampling state retained. Requeue with identical inputs to resume %s", key[:16]
                )
            raise
        else:
            # A successful process must have written all requested outputs.
            if not all(
                (engine / values[0]).is_file() and (engine / values[0]).stat().st_size
                for flag, values in pairs
                if flag in OUTPUT
            ):
                raise RuntimeError("Missing H3 render output. Saved progress was retained.")
            for file in files:
                if file.exists():
                    progress(file, key)
                    file.unlink()


if __name__ == "__main__":
    states = {}
    for file in ACTIVE.glob("*/*.h3state"):
        key = file.parent.name
        states[key] = max(states.get(key, (0, 0)), progress(file, key))
    for key, (step, total) in sorted(states.items()):
        print(f"{key[:16]}  {step}/{total} steps saved")
    if not states:
        print("No pending H3 Natural checkpoints.")
