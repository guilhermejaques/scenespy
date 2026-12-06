import unittest

import numpy as np

from scenespy.reconstruction_audio import (WINDOW_SAMPLES,
                                           AudioSegmentEvidence,
                                           AudioReconstructionEngine,
                                           spectral_fingerprint)
from scenespy.reconstruction_engine import ReconstructionSegment


class ReconstructionAudioTests(unittest.TestCase):
    def test_fingerprint_is_gain_invariant(self):
        time = np.arange(WINDOW_SAMPLES, dtype=np.float32) / 8000.0
        signal = (np.sin(2 * np.pi * 220 * time) +
                  .35 * np.sin(2 * np.pi * 880 * time)).astype(np.float32)
        quiet = spectral_fingerprint(signal * .15)
        loud = spectral_fingerprint(signal * .9)
        self.assertGreater(float(quiet @ loud), .99)

    def test_track_comparison_recovers_offset(self):
        rng = np.random.default_rng(4)
        source = rng.normal(size=(40, 32)).astype(np.float32)
        source /= np.linalg.norm(source, axis=1, keepdims=True)
        reference = source[12:24].copy()
        source_times = np.arange(40) * .25
        reference_times = np.arange(12) * .25
        similarity, coverage, offset = AudioReconstructionEngine.compare_tracks(
            source_times, source, reference_times, reference)
        self.assertGreater(similarity, .99)
        self.assertEqual(coverage, 1.0)
        self.assertAlmostEqual(offset, 3.0)

    def test_segment_audio_uses_visual_time_transform(self):
        rng = np.random.default_rng(8)
        source = rng.normal(size=(50, 32)).astype(np.float32)
        source /= np.linalg.norm(source, axis=1, keepdims=True)
        source_times = np.arange(50) * .25
        # Reference duration is half the source range: a 2x speed transform.
        reference = source[20:32:2].copy()
        reference_times = np.arange(len(reference)) * .25
        segment = ReconstructionSegment(
            0, 1.5, 5.0, 8.0, .95, True)
        evidence = AudioReconstructionEngine.score_segment(
            source_times, source, reference_times, reference, segment)
        self.assertGreater(evidence.similarity, .99)
        self.assertEqual(evidence.coverage, 1.0)

    def test_audio_evidence_classification_is_conservative(self):
        self.assertEqual(
            AudioSegmentEvidence(0, 1, .90, .70, 4).classification, "related")
        self.assertEqual(
            AudioSegmentEvidence(0, 1, .75, .30, 4).classification, "partial")
        self.assertEqual(
            AudioSegmentEvidence(0, 1, .95, .10, 4).classification, "independent")


if __name__ == "__main__":
    unittest.main()
