"""Check the client timing calculations without a worker or a model."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from ttfa import playback, summary


class Timing(unittest.TestCase):
    def test_early_audio(self):
        # The third chunk misses its deadline after speech has already started.
        pcm = struct.pack("<4h", 327, -327, -328, 0)
        result = playback(pcm, 1000, [(0.1, 0), (0.101, 2), (0.5, 3)])
        self.assertEqual(result["amplitude_onset"], 0.002)
        self.assertAlmostEqual(result["audible"], 0.102)

    def test_late_audio(self):
        pcm = struct.pack("<4h", 0, 0, 0, 328)
        result = playback(pcm, 1000, [(0.1, 0), (0.2, 2)])
        self.assertAlmostEqual(result["audible"], 0.201)

    def test_silence_and_percentiles(self):
        silent = playback(bytes(960), 48000, [(0.1, 0)])
        rows = [dict(ttfa=i, end=i + 1, **silent) for i in range(1, 101)]
        stats = summary(rows)
        self.assertEqual(stats["ttfa"], dict(n=100, median=50.5, p95=95))
        self.assertEqual(stats["audible"], dict(n=0, median=None, p95=None))


if __name__ == "__main__":
    unittest.main()
