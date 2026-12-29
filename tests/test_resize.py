"""CPU-only checks of the real native envelope and temporal/spatial conventions."""

from pathlib import Path
import ctypes as C
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resize_av import AV, codec, resize


class TestResize(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.av"
        self.target = self.root / "target.av"
        self.lib = codec()
        self.error = C.create_string_buffer(512)
        self.video = np.arange(24 * 7 * 4 * 6, dtype=np.float32).reshape(24, 7, 4, 6) / 2048
        self.audio = np.random.default_rng(42).normal(size=37 * 64).astype(np.float32)
        v = self.video.ctypes.data_as(C.POINTER(C.c_float))
        a = self.audio.ctypes.data_as(C.POINTER(C.c_float))
        data = AV(7, 4, 6, 37, self.video.size, self.audio.size, v, a, 22, 0)
        self.assertTrue(
            self.lib.h3_latent_save(bytes(self.source), data, self.error, 512), self.error.value
        )

    def test_native_identity(self):
        resize(self.source, self.target, 96, 64, "lbh", 2, "cpu")
        self.assertEqual(self.source.read_bytes(), self.target.read_bytes())

    def test_bicubic(self):
        resize(self.source, self.target, 192, 128, "bicubic", 1, "cpu")
        new = AV()
        self.assertTrue(
            self.lib.h3_latent_load(bytes(self.target), new, self.error, 512), self.error.value
        )
        try:
            self.assertEqual((new.frames, new.width, new.height), (7, 12, 8))
            y = np.ctypeslib.as_array(new.video, (24, 7, 8, 12))
            self.assertTrue(np.isfinite(y).all())
            np.testing.assert_allclose(y.mean((2, 3)), self.video.mean((2, 3)), rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(
                self.audio, np.ctypeslib.as_array(new.audio, (self.audio.size,))
            )
        finally:
            self.lib.h3_latent_free(new)

    def test_bad_dimensions_and_existing_outputs(self):
        for w, h in [(90, 64), (64, 64), (512, 320), (1344, 1344)]:
            with self.assertRaises(ValueError):
                resize(self.source, self.target, w, h, "bicubic", 2, "cpu")
        with self.assertRaises(FileExistsError):
            resize(self.source, self.source, 96, 64, "bicubic", 2, "cpu")

    def test_corrupt_source(self):
        self.source.write_bytes(self.source.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            resize(self.source, self.target, 192, 128, "bicubic", 2, "cpu")
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
