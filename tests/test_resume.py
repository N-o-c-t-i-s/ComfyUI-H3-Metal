"""The checkpoint manager must match all effective inputs and never touch other H3 projects."""

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("test_checkpoint", ROOT / "h3_nodes/checkpoint.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.e = Path(self.temp.name)
        self.root = self.e / "progress"
        (self.e / "models/Ref2VA").mkdir(parents=True)
        for file in [
            "models/Ref2VA/config.json",
            "h3_shaders.metal",
            "h3_attention.metal",
            "ref.png",
            "guide.mp4",
            "lora.safetensors",
            "clean.av",
        ]:
            (self.e / file).write_bytes(file.encode())
        self.cmd = [
            "./h3",
            "-d",
            "models",
            "--prompt",
            "--output",
            "--steps",
            "20",
            "--seed",
            "42",
            "--lora-model",
            "ref2va",
            "--lora",
            "lora.safetensors",
            "0.65",
            "--scheduler",
            "simple",
            "--ref-image",
            "ref.png",
            "--guide-clip",
            "0",
            "guide.mp4",
            "--guide-source-frames",
            "73",
            "--output",
            "out.mp4",
            "--latent-out",
            "out.av",
        ]
        self.env = {"H3_GUIDE_MODE": "aligned", "H3_NAX_ATTENTION": "dense", "H3_GUIDE_CACHE": "/guide"}

    def key(self, cmd=None, env=None):
        return m.fingerprint(self.e, m.arguments(cmd or self.cmd), env or self.env)

    def session(self):
        return m.managed(self.e, self.cmd, self.env, self.root)

    def mock_header(self, env, step):
        # Header only. Native round-trip and checksum validation run in check.c.
        a = bytearray(176)
        struct.pack_into("<8sIII", a, 0, b"H3NATIVE", 1, 4, 0x01020304)
        struct.pack_into("<Q", a, 24, 136)
        struct.pack_into("<Q", a, 48, 20)
        struct.pack_into("<Q", a, 88, step)
        a[136:168] = bytes.fromhex(env["H3_RESUME_ID"])
        file = Path(env["H3_RESUME_OUTPUT"])
        file.write_bytes(a)
        return file

    def test_paths_and_environment(self):
        key = self.key()
        (self.e / "ref2.png").write_bytes((self.e / "ref.png").read_bytes())
        other = self.cmd.copy()
        other[other.index("ref.png")] = "ref2.png"
        other[-1] = "another.av"
        other[-3] = "another.mp4"
        self.assertEqual(
            self.key(other, self.env | {"H3_GUIDE_CACHE": "/other", "H3_YIELD_FILE": "hold"}), key
        )
        self.assertNotEqual(self.key(env=self.env | {"H3_NAX_ATTENTION": "preview4"}), key)
        self.assertNotEqual(self.key(env=self.env | {"H3_GUIDE_MODE": "tensor"}), key)
        self.assertNotEqual(self.key(self.cmd + ["--refine-from", "clean.av"]), key)
        for i in (4, 6, 8, 13):
            other = self.cmd.copy()
            other[i] += "0"
            self.assertNotEqual(self.key(other), key)
        (self.e / "guide.mp4").write_bytes(b"new")
        self.assertNotEqual(self.key(), key)

    def test_no_cross_run(self):
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            with self.session() as (cmd, env):
                self.assertEqual(cmd[0], str(m.BINARY))
                self.assertNotIn("H3_RESUME_INPUT", env)
                old = self.mock_header(env, 6)
                with self.assertRaisesRegex(RuntimeError, "another process"):
                    with self.session():
                        pass
                raise RuntimeError("interruption")
        with self.assertRaisesRegex(RuntimeError, "Missing H3 render output"):
            with self.session() as (cmd, env):
                self.assertEqual(Path(env["H3_RESUME_INPUT"]), old)
                latest = self.mock_header(env, 11)
                self.assertNotEqual(old, latest)
        self.assertTrue(old.exists() and latest.exists())
        with self.session() as (cmd, env):
            self.assertEqual(Path(env["H3_RESUME_INPUT"]), latest)
            (self.e / "out.mp4").write_bytes(b"video")
            (self.e / "out.av").write_bytes(b"latent")
        self.assertFalse(old.exists() or latest.exists())

    def test_symlink_and_invalid_header(self):
        folder = self.root / self.key()
        folder.mkdir(parents=True)
        slot = folder / "a.h3state"
        slot.symlink_to(self.e / "clean.av")
        with self.assertRaises(ValueError):
            with self.session():
                pass
        slot.unlink()
        slot.write_bytes(b"not a checkpoint")
        with self.assertRaises(ValueError):
            with self.session():
                pass
        self.assertEqual((self.e / "clean.av").read_bytes(), b"clean.av")

    def test_non_sampling_commands_unmodified(self):
        for cmd in (
            ["ffmpeg", "-i", "some.mov"],
            ["./h3", "--decode-av", "raw.av"],
            ["./h3", "--scheduler", "serving"],
        ):
            with m.managed(self.e, cmd, self.env, self.root) as (actual, env):
                self.assertEqual((cmd, self.env), (actual, env))
        self.assertFalse(self.root.exists())
        with self.assertRaises(ValueError):
            m.arguments(["./h3", "--guide-clip", "0"])


if __name__ == "__main__":
    unittest.main()
