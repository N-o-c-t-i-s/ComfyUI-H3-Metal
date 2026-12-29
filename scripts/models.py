#!/usr/bin/env python3
"""Check, reuse or fetch the exact Ref2VA files in model-sources.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {
    "core": {"core"},
    "basic": {"core", "motion", "turbo8"},
    "hq": {"core", "motion", "turbo8", "upscaler"},
    "all": {"core", "motion", "turbo8", "turbo4", "style", "upscaler"},
}


def selected(profile):
    manifest = json.loads((ROOT / "model-sources.json").read_text())
    result = {}
    for name, entry in manifest.items():
        p = Path(name)
        if (
            p.is_absolute()
            or ".." in p.parts
            or not (p.parts[:2] == ("engine", "models") or p.parts[0] == "upscaler")
            or not entry["url"].startswith("https://huggingface.co/")
        ):
            raise ValueError(f"Invalid model source for {p}")
        if entry["role"] in PROFILES[profile]:
            result[p] = entry
    return result


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readable_size(size):
    if size < 1_000_000:
        return f"{size / 1e3:7.1f} kB"
    if size < 1_000_000_000:
        return f"{size / 1e6:7.2f} MB"
    return f"{size / 1e9:7.3f} GB"


def matches(path, entry, verify=False):
    return (
        path.is_file()
        and path.stat().st_size == entry["bytes"]
        and (not verify or digest(path) == entry["sha256"])
    )


def ensure_local_parent(dest):
    # Never write downloads into a different project's symlinked model tree.
    if not dest.parent.resolve().is_relative_to(ROOT):
        raise ValueError(f"Cannot write into an external directory: {dest.parent}")
    dest.parent.mkdir(parents=True, exist_ok=True)


def alias(create):
    models = ROOT / "engine/models"
    link, target = models / "FL2VA", models / "Ref2VA"
    if create and not os.path.lexists(link) and target.is_dir():
        ensure_local_parent(link)
        link.symlink_to("Ref2VA", target_is_directory=True)
    if not link.is_symlink() or not target.is_dir() or link.resolve() != target.resolve():
        raise ValueError("Expected engine/models/FL2VA -> Ref2VA. Keep other model trees separate.")


def link_local(path, entry, source, upscaler):
    if path.parts[0] == "upscaler":
        if not upscaler:
            return
        original = upscaler.expanduser().resolve()
    else:
        original = source.expanduser().resolve() / path.relative_to("engine/models")
    if not matches(original, entry):
        return
    dest = ROOT / path
    ensure_local_parent(dest)
    dest.symlink_to(original)


def partial_file(dest):
    part = dest.with_name(dest.name + ".part")
    if os.path.lexists(part) and (part.is_symlink() or not part.is_file() or part.stat().st_nlink != 1):
        raise ValueError(f"Unsafe partial file: {part}")
    return part


def download(dest, entry):
    ensure_local_parent(dest)
    part = partial_file(dest)
    size = part.stat().st_size if part.exists() else 0
    if size < entry["bytes"]:
        subprocess.run(
            [
                "curl",
                "-q",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "3",
                "--continue-at",
                "-",
                "--output",
                str(part),
                entry["url"],
            ],
            check=True,
        )
    if not matches(part, entry, verify=True):
        raise ValueError(f"Size or SHA-256 mismatch. Inspect or move aside {part} before retrying.")
    # Publish without clobbering a file created during the download.
    os.link(part, dest)
    part.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="hq")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--check", action="store_true", help="offline inventory by size (default)")
    operation.add_argument("--verify", action="store_true", help="also verify existing SHA-256 hashes")
    operation.add_argument(
        "--download", action="store_true", help="resume missing files and verify each download"
    )
    operation.add_argument(
        "--link-from", type=Path, metavar="DIR", help="reuse a folder with Ref2VA/ and loras/"
    )
    parser.add_argument(
        "--upscaler", type=Path, metavar="FILE", help="local LBH weights for --link-from"
    )
    args = parser.parse_args()
    if args.upscaler and not args.link_from:
        parser.error("--upscaler requires --link-from")
    entries = selected(args.profile)
    print(
        f"{args.profile}: {len(entries)} files, {sum(e['bytes'] for e in entries.values()) / 1e9:.3f} GB total"
    )
    missing = []
    for path, entry in entries.items():
        dest = ROOT / path
        if not os.path.lexists(dest) and args.link_from:
            link_local(path, entry, args.link_from, args.upscaler)
        if not os.path.lexists(dest):
            missing.append((dest, entry))
            print(f"Missing  {readable_size(entry['bytes'])}  {path}")
        elif matches(dest, entry, args.verify):
            print(f"OK       {readable_size(entry['bytes'])}  {path}", flush=True)
        else:
            raise ValueError(
                f"Existing file is missing its target or has the wrong size or hash: {path}"
            )
    if args.download and missing:
        link = ROOT / "engine/models/FL2VA"
        if os.path.lexists(link):
            alias(False)
        for dest, _ in missing:
            ensure_local_parent(dest)
        needed = sum(
            max(0, e["bytes"] - (p.stat().st_size if p.exists() else 0))
            for dest, e in missing
            for p in [partial_file(dest)]
        )
        print(f"Remaining download: {needed / 1e9:.3f} GB", flush=True)
        if shutil.disk_usage(ROOT).free < needed:
            raise ValueError("Insufficient free space for the selected files.")
        for dest, entry in missing:
            print(f"Downloading {dest.name}", flush=True)
            download(dest, entry)
    if missing and not args.download:
        print(f"{len(missing)} missing. Use --link-from or --download to supply these files.")
        return 1
    alias(bool(args.link_from) or args.download)
    print(
        "Ready. "
        + ("All hashes verified." if args.verify else "Use --verify for a full local hash check.")
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Model check failed: {exc}", file=sys.stderr)
        sys.exit(1)
