"""Non-invasive tests in the Comfy runtime. All files except shared model metadata are temporary."""

import sys, os, tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
import subprocess
import json
import ctypes as C
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_ROOT", ROOT.parent.parent))
sys.path.insert(0, str(COMFY))
from comfy.cli_args import args

args.cpu = True
PLUGIN = ROOT / "h3_nodes"
sys.path.insert(0, str(PLUGIN))
sys.path.insert(0, str(ROOT))
from h3_nodes import natural as nodes
from prep import crop_latent
import resize_av as up


class TestLocalCrop(TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.root = Path(base.name)
        self.latent = self.root / "in.av"
        self.test = self.root / "crop.av"
        self.lib = up.codec()
        self.error = C.create_string_buffer(512)
        self.pixels = np.linspace(-1, 1, 24 * 7 * 16 * 24, dtype=np.float32).reshape(24, 7, 16, 24)
        self.audio = np.linspace(-1, 1, 37 * 64, dtype=np.float32)
        v = up.AV(
            7,
            16,
            24,
            37,
            self.pixels.size,
            self.audio.size,
            self.pixels.ctypes.data_as(C.POINTER(C.c_float)),
            self.audio.ctypes.data_as(C.POINTER(C.c_float)),
            22,
            0,
        )
        self.assertTrue(self.lib.h3_latent_save(bytes(self.latent), v, self.error, len(self.error)))

    def test_native_crop_lattice(self):
        crop_latent(self.latent, self.test, (64, 32, 288, 192), 384, 256, 22)
        v = up.AV()
        self.assertTrue(self.lib.h3_latent_load(bytes(self.test), v, self.error, len(self.error)))
        try:
            self.assertEqual((v.frames, v.height, v.width, v.source_frames), (7, 12, 18, 22))
            np.testing.assert_array_equal(
                np.ctypeslib.as_array(v.video, (24, 7, 12, 18)), self.pixels[:, :, 2:14, 4:22]
            )
            np.testing.assert_array_equal(np.ctypeslib.as_array(v.audio, (37 * 64,)), self.audio)
        finally:
            self.lib.h3_latent_free(v)

    def test_corrupt_and_bounds(self):
        for rect in [(-32, 32, 128, 128), (120, 0, 128, 128), (320, 0, 256, 128), (64, 128, 160, 160)]:
            with self.assertRaises(ValueError):
                crop_latent(self.latent, self.test, rect, 384, 256, 22)
        with self.assertRaises(ValueError):
            crop_latent(self.latent, self.test, (64, 0, 128, 128), 384, 256, 39)
        self.latent.write_bytes(self.latent.read_bytes()[:-3])
        with self.assertRaises(ValueError):
            crop_latent(self.latent, self.test, (64, 0, 128, 128), 384, 256, 22)

    def test_different_takes_cannot_mix(self):
        for strength in (0.0, 0.5):
            with self.assertRaisesRegex(ValueError, "same H3"):
                nodes.H3NaturalMix().blend(
                    nodes.Layer("left", self.test), nodes.Patch("right", None, None), strength
                )

    def test_invalid_strength(self):
        for strength in (float("nan"), 1.01, -0.3):
            with self.assertRaisesRegex(ValueError, "strength"):
                nodes.H3NaturalMix().blend(None, None, strength)

    def test_disabled_face_does_not_run_h3(self):
        t = nodes.bridge.Take({}, None, self.latent, self.latent, "aligned", "generate", 1)
        with (
            patch.object(nodes, "source_id", return_value="id"),
            patch.object(nodes.bridge, "run_engine") as run,
        ):
            result = nodes.H3NaturalFace().detail(t, False, 3.0, 1.0, 2, 2, 0.52)
        self.assertIsNone(result[0].video)
        run.assert_not_called()

    def test_missing_sources(self):
        with self.assertRaisesRegex(ValueError, "Reconnect"):
            nodes.coerce(nodes.bridge.Take({}, None, self.test, self.latent, "aligned", "generate", 1))

    def test_cached_inputs(self):
        args = dict(factor=3.0, padding=1.0, steps=2, sigma=0.52, tier=2)
        path = nodes.entry("face", "a", args)
        self.assertNotEqual(path, nodes.entry("face", "b", args))
        for k, v in (("sigma", 0.23), ("steps", 3), ("padding", 1.4), ("tier", 1), ("factor", 2.5)):
            self.assertNotEqual(path, nodes.entry("face", "a", args | {k: v}))

    def test_stored_source_mismatch(self):
        with self.assertRaisesRegex(ValueError, "Reconnect"):
            nodes.coerce(None)
        with self.assertRaisesRegex(ValueError, "Reconnect"):
            nodes.coerce(
                nodes.bridge.Take({}, self.test, self.latent, self.latent, "aligned", "generate", 1)
            )

    def flat_take(self):
        file = self.root / "blank.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=size=384x256:rate=24",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=48000",
                "-t",
                "0.25",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-c:a",
                "aac",
                str(file),
            ],
            check=True,
        )
        return nodes.bridge.Take(dict(frames=6), None, self.latent, file, "aligned", "generate", 1)

    def test_no_face_keeps_wide_without_render(self):
        take = self.flat_take()
        with (
            patch.object(nodes, "source_id", return_value="id"),
            patch.object(nodes.bridge, "run_engine") as run,
            patch.object(nodes.bridge, "workspace", return_value=(self.root, self.root)),
            patch.object(nodes, "CACHE", self.root / "cache"),
            self.assertLogs("H3Natural", level="WARNING"),
        ):
            result = nodes.H3NaturalFace().detail(take, True, 3.0, 1.0, 2, 2, 0.52)[0]
        self.assertIsNone(result.video)
        self.assertTrue((self.root / "face.skip").is_file())
        run.assert_not_called()
        out = nodes.H3NaturalMix().blend(nodes.Layer("id", take.video), result, 0.55)[0]
        self.assertEqual(Path(out.get_stream_source()), take.video)

    def test_no_matched_track_preserves_original_file(self):
        take = self.flat_take()
        info = self.root / "crop.json"
        info.write_text(
            json.dumps(
                dict(frames=6, first_size=[384, 256], rect=[0, 0, 192, 128], local_size=[384, 256])
            )
        )
        with (
            patch.object(nodes.bridge, "workspace", return_value=(self.root, self.root)),
            self.assertLogs("H3Natural", level="WARNING"),
        ):
            out = nodes.H3NaturalMix().blend(
                nodes.Layer("id", take.video), nodes.Patch("id", take.video, info), 0.55
            )[0]
        self.assertEqual(Path(out.get_stream_source()), take.video)
        self.assertFalse((self.root / "finished.mp4").exists())
        self.assertTrue((self.root / "face.skip").is_file())


if __name__ == "__main__":
    main()
