"""Opt-in local first-pass persistence. Never deserialize executable objects."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile


FILES = ("clean.av", "video.mp4")


def digest(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(
    engine: Path, settings: dict, guide: Path | None, guide_mode: str, audio_mode: str
) -> str:
    """Match by input content, not by the randomly generated staging directory."""
    normalized = settings.copy()
    normalized["reference"] = [digest(Path(p)) for p in settings["reference"]]
    loras = []
    for adapter in settings["loras"]:
        p = engine / adapter["path"]
        st = p.stat()
        loras.append((str(p.resolve()), st.st_size, st.st_mtime_ns, adapter["weight"]))
    normalized["loras"] = loras
    model = engine / settings["model_dir"] / "Ref2VA"
    assets = []
    for p in sorted(model.rglob("*")):
        if p.suffix in (".safetensors", ".json") and p.is_file():
            st = p.stat()
            assets.append((str(p.relative_to(model)), st.st_size, st.st_mtime_ns))
    if not assets:
        raise FileNotFoundError("Missing Ref2VA model assets.")
    data = {
        "version": 1,
        "settings": normalized,
        "guide": digest(guide) if guide is not None else None,
        "guide_mode": guide_mode,
        "audio_mode": audio_mode,
        "assets": assets,
        "engine": {
            p: digest(engine / p) for p in ("h3", "h3_shaders.metal", "h3_attention.metal", "run.py")
        },
    }
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def restore(entry: Path, folder: Path) -> bool:
    if not entry.exists():
        return False
    try:
        if entry.is_symlink() or (entry / "checks.json").is_symlink():
            raise ValueError("Unexpected link")
        info = json.loads((entry / "checks.json").read_text())
        if info["key"] != entry.name:
            raise ValueError("First-pass key mismatch")
        for name in FILES:
            source = entry / name
            if source.is_symlink() or not source.is_file() or not source.stat().st_size:
                raise ValueError("Unexpected first-pass data")
            target = folder / name
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(target) != info["files"][name]:
                raise ValueError("First-pass file digest mismatch")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f"Saved first pass failed verification. Check {entry}") from exc
    return True


def save(entry: Path, folder: Path) -> None:
    """Publish a complete directory at once. Keep user-saved results immutable."""
    entry.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(dir=entry.parent, prefix=".writing-"))
    try:
        hashes = {}
        for name in FILES:
            source = folder / name
            if not source.is_file() or source.stat().st_size == 0:
                raise ValueError(f"Missing first-pass data: {name}")
            shutil.copyfile(source, staging / name)
            hashes[name] = digest(staging / name)
        (staging / "checks.json").write_text(json.dumps({"key": entry.name, "files": hashes}, indent=2))
        if entry.exists():
            raise FileExistsError(f"Saved first pass already exists: {entry}")
        staging.rename(entry)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
