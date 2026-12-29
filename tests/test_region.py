"""Tests for spatial and temporal bounds when restoring a selected source interval."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "h3_nodes"))
from region import frames_and_mask, combine, planes, envelope


class TestSourceArea(unittest.TestCase):
    def setUp(self):
        self.settings = dict(
            left=6, top=4, width=18, height=14, start=4, end=7, feather=3, fade=2, strength=1.0
        )
        self.canvas = (32, 24, 12)

    def test_envelope(self):
        v = [envelope(i, 4, 7, 2) for i in range(12)]
        self.assertTrue(0 < v[2] < v[3] < 1)
        self.assertEqual(v[4:8], [1.0] * 4)
        self.assertEqual(v[8:10], v[2:4][::-1])
        self.assertEqual(v[:2] + v[10:], [0.0] * 4)
        self.assertEqual([envelope(i, 0, 0, 0) for i in range(3)], [1.0, 0.0, 0.0])

    def test_chroma_and_luma_bounds(self):
        target = np.full((36, 32), 43, dtype=np.uint8)
        source = np.full((36, 32), 209, dtype=np.uint8)
        weights, masks = frames_and_mask(self.settings, self.canvas)
        self.assertEqual(combine(target, source, masks, weights[0]), 0)
        self.assertTrue(np.all(target == 43))
        self.assertGreater(combine(target, source, masks, weights[4]), 0)
        for p, (y, x, m) in zip(planes(target), masks):
            h, w = m.shape
            self.assertEqual(p[y + h // 2, x + w // 2], 209)
            outside = np.ones(p.shape, dtype=bool)
            outside[y : y + h, x : x + w] = False
            self.assertTrue(np.all(p[outside] == 43))
            self.assertTrue(np.all((p >= 43) & (p <= 209)))

    def test_reject_misaligned_or_invalid(self):
        for key, value in [
            ("top", 1),
            ("left", -2),
            ("width", 32),
            ("height", 22),
            ("strength", float("nan")),
            ("fade", -1),
            ("feather", 8),
            ("end", 12),
            ("start", 9),
        ]:
            with self.assertRaises(ValueError):
                frames_and_mask(self.settings | {key: value}, self.canvas)

    def test_exact_zero_and_full(self):
        tar = np.full((36, 32), 255, dtype=np.uint8)
        src = np.zeros_like(tar)
        weights, masks = frames_and_mask(self.settings | dict(feather=0, fade=0), self.canvas)
        self.assertEqual(combine(tar, src, masks, weights[3]), 0)
        self.assertEqual(combine(tar, src, masks, weights[4]), 252)
        self.assertEqual(np.count_nonzero(tar != 255), 378)


if __name__ == "__main__":
    unittest.main()
