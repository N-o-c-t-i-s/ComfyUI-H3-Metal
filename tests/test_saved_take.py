"""Disk cache behavior with small, synthetic assets only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_nodes"))
import saved_take as cache


class TestSavedTake(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.engine = self.root / "engine"
        self.source = self.root / "source"
        self.target = self.root / "target"
        self.source.mkdir()
        self.target.mkdir()
        for name in (
            "h3",
            "run.py",
            "h3_shaders.metal",
            "h3_attention.metal",
            "models/Ref2VA/weights.safetensors",
            "adapter.safetensors",
        ):
            path = self.engine / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(name)
        for name in ("ref.png", "clip.mp4", *cache.FILES):
            (self.source / name).write_text(name)
        self.settings = dict(
            reference=[str(self.source / "ref.png")],
            width=896,
            height=512,
            prompt="An adult dancer.",
            seed=42,
            model_dir="models",
            loras=[{"path": "adapter.safetensors", "weight": 1.0}],
        )

    def key(self, settings=None, mode="aligned", audio="generate"):
        return cache.fingerprint(
            self.engine, settings or self.settings, self.source / "clip.mp4", mode, audio
        )

    def test_relocation_is_safe(self):
        new = self.target / "alternate.png"
        new.write_bytes((self.source / "ref.png").read_bytes())
        self.assertEqual(self.key(), self.key(self.settings | {"reference": [str(new)]}))
        new.write_text("different pixels")
        self.assertNotEqual(self.key(), self.key(self.settings | {"reference": [str(new)]}))

    def test_first_pass_changes_invalidate(self):
        key = self.key()
        for name, value in (
            ("prompt", "Other subject"),
            ("seed", 43),
            ("width", 672),
            ("loras", [{"path": "adapter.safetensors", "weight": 0.35}]),
        ):
            self.assertNotEqual(key, self.key(self.settings | {name: value}))
        self.assertNotEqual(key, self.key(mode="aligned_exact"))
        self.assertNotEqual(key, self.key(audio="guide"))
        for asset in (
            self.source / "clip.mp4",
            self.engine / "h3",
            self.engine / "adapter.safetensors",
            self.engine / "models/Ref2VA/weights.safetensors",
        ):
            before = self.key()
            asset.write_bytes(asset.read_bytes() + b"x")
            self.assertNotEqual(before, self.key())

    def test_roundtrip_no_input_copies(self):
        dest = self.root / "saved" / self.key()
        self.assertFalse(cache.restore(dest, self.target))
        cache.save(dest, self.source)
        self.assertEqual({p.name for p in dest.iterdir()}, set(cache.FILES) | {"checks.json"})
        with self.assertRaises(FileExistsError):
            cache.save(dest, self.source)
        self.assertTrue(cache.restore(dest, self.target))
        for name in cache.FILES:
            self.assertEqual((self.source / name).read_bytes(), (self.target / name).read_bytes())

    def test_reject_damage_and_unexpected_links(self):
        dest = self.root / self.key()
        cache.save(dest, self.source)
        (dest / "clean.av").write_text("bad")
        with self.assertRaises(RuntimeError):
            cache.restore(dest, self.target)
        (dest / "clean.av").unlink()
        (dest / "clean.av").symlink_to(self.source / "clean.av")
        with self.assertRaises(RuntimeError):
            cache.restore(dest, self.target)


if __name__ == "__main__":
    unittest.main()
