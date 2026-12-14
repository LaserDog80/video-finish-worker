"""Guard the opt-in period-four correction against clean and ambiguous input."""
import unittest

import numpy as np

from batch_repair import coherent_offsets, compute_pulse_from_sub


class PulseTests(unittest.TestCase):
    def setUp(self):
        self.signal = np.resize([0, 4, 0, -4], 25)
        self.samples = np.broadcast_to(100 + self.signal[:, None, None], (25, 12, 20)).copy()

    def test_unsigned_signed_and_floating_point_agree(self):
        for kind in (np.uint8, np.int16, np.float32):
            samples = self.samples.astype(kind)
            self.assertAlmostEqual(compute_pulse_from_sub(samples, 24), 4)
            np.testing.assert_allclose(coherent_offsets(samples, []), self.signal)
            np.testing.assert_allclose(coherent_offsets(samples[1:], []), self.signal[1:])

    def test_linear_drift_and_static(self):
        for slope in (0, 1):
            ramp = np.arange(25)[:, None, None] * slope
            clean = np.full_like(self.samples, 100) + ramp
            self.assertIsNone(coherent_offsets(clean, []))
            self.assertEqual(compute_pulse_from_sub(clean, 30), 0)
            np.testing.assert_allclose(coherent_offsets(self.samples + ramp, []), self.signal)

    def test_uncertain_evidence_abstains(self):
        self.assertIsNone(coherent_offsets(self.samples[:16], []))
        self.assertIsNone(coherent_offsets(self.samples, [False, True]))
        self.assertIsNone(coherent_offsets(self.samples * 2, []))
        local = self.samples.copy()
        local[:, :6, :10] = 100
        self.assertIsNone(coherent_offsets(local, []))
        self.samples[12:] = 100
        self.assertIsNone(coherent_offsets(self.samples, []))

    def test_encoded_comparison_and_limited_range(self):
        import json
        from pathlib import Path
        import subprocess
        import tempfile
        import torch
        from batch_repair import encoded_samples, pass2_stream_fuse_and_encode

        with tempfile.TemporaryDirectory() as tmp:
            src = str(Path(tmp) / "pulse.mkv")
            dst = str(Path(tmp) / "output.mov")
            y = np.broadcast_to(100 + np.resize(self.signal, 17)[:, None, None],
                                (17, 64, 96)).astype(np.uint8)
            subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray",
                            "-s", "96x64", "-r", "24", "-i", "-", "-pix_fmt", "yuv444p16le",
                            "-c:v", "ffv1", src], input=y.tobytes(), check=True)
            before = encoded_samples(src, 96, 64, 17)
            offsets = coherent_offsets(before, [])
            self.assertIsNotNone(offsets)
            flow = torch.zeros((16, 2, 16, 24))
            after = pass2_stream_fuse_and_encode(
                src, dst, 96, 64, "24/1", 17, flow, flow, [False] * 16,
                torch.device("cpu"), offsets=offsets)
            np.testing.assert_array_equal(after, encoded_samples(dst, 96, 64, 17))
            self.assertLess(compute_pulse_from_sub(after, 24), 1)
            video = json.loads(subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", dst]))["streams"][0]
            self.assertEqual(video["color_range"], "tv")
            self.assertEqual(video["color_space"], "bt709")
