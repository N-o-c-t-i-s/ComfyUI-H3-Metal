"""Content-addressed postprocessing outputs. No model files or Python pickles."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def restore(entry, names):
    if not entry.exists():
        return False
    try:
        if entry.is_symlink() or (entry / "manifest.json").is_symlink():
            raise ValueError("Unexpected cache link.")
        manifest = json.loads((entry / "manifest.json").read_text())
        if manifest["key"] != entry.name or set(manifest["hashes"]) != set(names):
            raise ValueError("Saved layer mismatch.")
        for name in names:
            file = entry / name
            if (
                file.is_symlink()
                or not file.is_file()
                or not file.stat().st_size
                or digest(file) != manifest["hashes"][name]
            ):
                raise ValueError("Saved layer does not match its recorded digest.")
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Saved H3 layer failed verification: {entry}") from exc
    return True


def publish(entry, files):
    names = list(files)
    if restore(entry, names):
        return
    entry.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = Path(tempfile.mkdtemp(prefix=".new-", dir=entry.parent))
    try:
        hashes = {}
        for name, src in files.items():
            if not src.is_file() or not src.stat().st_size or src.is_symlink():
                raise ValueError(f"Missing local H3 layer: {name}")
            shutil.copyfile(src, tmp / name)
            hashes[name] = digest(tmp / name)
        (tmp / "manifest.json").write_text(json.dumps(dict(key=entry.name, hashes=hashes), indent=2))
        try:
            tmp.rename(entry)
        except OSError:
            if not restore(entry, names):
                raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
