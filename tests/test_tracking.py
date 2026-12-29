"""Small synthetic checks for crop boundaries, ambiguity, occlusions and fusion."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "h3_nodes"))
import tracking
import store


def subject(x=100.0, y=100.0, r=40.0):
    def pair(x, y):
        return [[x - 1, y], [x + 1, y]]

    return dict(
        box=[x - 1.2 * r, y - r * 0.6, 2.5 * r, 2.5 * r],
        left=pair(x - r * 0.5, y),
        right=pair(x + r * 0.5, y),
        mouth=pair(x, y + 0.98 * r),
        nose=pair(x, y + 0.49 * r),
        confidence=0.99,
    )


class TestTrack(unittest.TestCase):
    def test_fallback_only_for_unsafe_tracks(self):
        with TemporaryDirectory() as tmp:
            marker = Path(tmp) / "skip"
            with self.assertRaises(ValueError):
                with tracking.optional_face(marker):
                    raise ValueError("Corrupt inputs")
            self.assertFalse(marker.exists())
            with self.assertRaises(tracking.UnreliableFace):
                with tracking.optional_face(None):
                    raise tracking.UnreliableFace("Untrusted match")
            with tracking.optional_face(marker):
                raise tracking.UnreliableFace("Untrusted match")
            self.assertEqual(marker.read_text(), "Untrusted match")

    def test_empty_and_too_small(self):
        self.assertIsNone(tracking.landmarks(subject(r=6)))
        self.assertIsNone(tracking.landmarks({}))
        self.assertIsNone(tracking.landmarks(subject() | dict(mouth=[])))
        self.assertIsNone(tracking.landmarks(subject() | dict(left=[[np.nan, 2], [1, 2]])))
        with self.assertRaises(ValueError):
            tracking.rect_for_track(tracking.track([[]] * 22), 1344, 768, 896, 512)

    def test_reject_ambiguous_or_far_away(self):
        pts = tracking.track([[subject()], [subject(), subject(380)], [subject(900)], [subject(121)]])
        np.testing.assert_array_equal(np.isfinite(pts[:, 0]), [True, False, False, True])

    def test_boundaries(self):
        for x, y in ((68, 65), (630, 120), (1245, 658)):
            q = tracking.track([[subject(x + i, y)] for i in range(19)])
            l, t, w, h = tracking.rect_for_track(q, 1344, 768, 896, 512)
            self.assertGreaterEqual(min(l, t), 0)
            self.assertLessEqual(l + w, 896)
            self.assertLessEqual(t + h, 512)
            self.assertEqual((l % 32, t % 32, w % 32, h % 32), (0, 0, 0, 0))
            u, v = tracking.target_size(w, h, 3)
            self.assertLessEqual(u * v, 1344 * 768)
            self.assertLess(abs(u * h / (v * w) - 1), 0.05)

    def test_scale_limits(self):
        self.assertEqual(tracking.target_size(256, 224, 3.0), (768, 672))
        with self.assertRaises(ValueError):
            tracking.target_size(1344, 768, 3.0)
        with self.assertRaises(ValueError):
            tracking.target_size(256, 224, float("nan"))

    def test_gap_and_inconsistent_pose(self):
        q = tracking.track([[subject(x=100 + i)] for i in range(35)])
        dropped = q.copy()
        dropped[3:13] = np.nan
        dropped[18, 0] += 50
        dropped[20] = np.nan
        _, delta, w = tracking.match_track(q, dropped)
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.all(w[3:13] == 0))
        self.assertEqual(w[18], 0.0)
        self.assertTrue(0.0 < w[20] < 1.0)
        self.assertAlmostEqual(w[-1], 1.0)

    def test_coordinates(self):
        q = tracking.track([[subject(x=128, y=160)]])
        p = tracking.mapped_faces(q, (352, 0, 256, 224), (896, 512), (768, 672), (1344, 768))
        np.testing.assert_allclose(p[0, :3], [592.0, 80.0, 20.0])
        self.assertEqual(p[0, 3], 0)

    def test_empty_fusion(self):
        q = tracking.landmarks(subject())
        z = np.full((208, 208), 120.0, np.float32)
        for m, n in [(1, 0), (0, 1)]:
            self.assertIsNone(tracking.transfer(z, z, q, np.zeros(4), m, n, (0, 0, 208, 208)))
        sl, new, mask = tracking.transfer(z, z, q, np.zeros(4), 1, 1, (0, 0, 208, 208))
        np.testing.assert_array_equal(new, z[sl])

    def test_boundary_and_mismatch(self):
        q = tracking.landmarks(subject(x=100))
        yy, xx = np.mgrid[:224, :256].astype("float32")
        base = 120 + 40 * np.sin(0.5 * xx) * np.cos(0.30 * yy)
        patch = base + 10 * np.sin(0.5 * xx) * np.cos(0.30 * yy)
        patch[75:125, 70:125] = 230.0
        sl, z, m = tracking.transfer(base, patch, q, np.zeros(4), 1.0, 0.6, (0, 0, 256, 224))
        self.assertTrue(np.all(np.isfinite(z)))
        self.assertLessEqual(m.max(), 0.601)
        delta = np.zeros_like(base)
        delta[sl] = z - base[sl]
        self.assertTrue(np.all(delta[80:119, 76:117] == 0))
        self.assertTrue(np.all(delta[:42] == 0))
        self.assertTrue(np.all(delta[:, 169:] == 0))
        self.assertLessEqual(abs(delta).max(), 21.61)


class TestCache(unittest.TestCase):
    def test_saved_layer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            k = store.key(dict(seed=42, steps=20))
            self.assertNotEqual(k, store.key(dict(seed=42, steps=30)))
            p = root / k
            f = root / "clip"
            f.write_bytes(b"123")
            self.assertFalse(store.restore(p, ["clip"]))
            store.publish(p, {"clip": f})
            self.assertTrue(store.restore(p, ["clip"]))
            (p / "clip").write_bytes(b"wrong")
            with self.assertRaises(RuntimeError):
                store.restore(p, ["clip"])

    def test_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            k = store.key(dict(seed=42))
            p = root / k
            f = root / "sample"
            f.write_bytes(b"abc")
            store.publish(p, {"clip": f})
            (p / "clip").unlink()
            (p / "clip").symlink_to(f)
            with self.assertRaises(RuntimeError):
                store.restore(p, ["clip"])


if __name__ == "__main__":
    unittest.main()
