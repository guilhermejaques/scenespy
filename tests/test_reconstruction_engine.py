import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scenespy.reconstruction_engine import (ReconstructionEngine, VisualMatch,
                                             ReconstructionSegment, VideoTiming,
                                             _confirmed_boundary_index,
                                             descriptor_similarity,
                                             frame_descriptor)


class ReconstructionDescriptorTests(unittest.TestCase):
    @staticmethod
    def sample_frame():
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.rectangle(frame, (70, 50), (280, 300), (40, 180, 230), -1)
        cv2.circle(frame, (470, 170), 90, (220, 70, 30), -1)
        cv2.putText(frame, "SCENE", (220, 340), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (255, 255, 255), 3)
        return frame

    def test_descriptor_is_normalized(self):
        descriptor = frame_descriptor(self.sample_frame())
        self.assertEqual(descriptor.shape[0], 3)
        for view in descriptor:
            self.assertAlmostEqual(float(np.linalg.norm(view)), 1.0, places=5)

    def test_descriptor_survives_resize_compression_and_color_change(self):
        original = self.sample_frame()
        smaller = cv2.resize(original, (320, 180), interpolation=cv2.INTER_AREA)
        changed = cv2.convertScaleAbs(smaller, alpha=0.82, beta=22)
        ok, encoded = cv2.imencode(".jpg", changed,
                                   [cv2.IMWRITE_JPEG_QUALITY, 35])
        self.assertTrue(ok)
        degraded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        similarity = descriptor_similarity(
            frame_descriptor(original), frame_descriptor(degraded))
        self.assertGreater(similarity, 0.90)

    def test_descriptor_ignores_subtitle_and_corner_watermark(self):
        original = self.sample_frame()
        overlaid = original.copy()
        cv2.rectangle(overlaid, (0, 285), (640, 360), (0, 0, 0), -1)
        cv2.putText(overlaid, "LARGE SUBTITLE TEXT", (20, 335),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3)
        cv2.putText(overlaid, "WATERMARK", (430, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        similarity = descriptor_similarity(
            frame_descriptor(original), frame_descriptor(overlaid))
        self.assertGreater(similarity, 0.94)

    def test_unrelated_frames_have_lower_similarity(self):
        original = self.sample_frame()
        unrelated = np.random.default_rng(42).integers(
            0, 256, original.shape, dtype=np.uint8)
        similarity = descriptor_similarity(
            frame_descriptor(original), frame_descriptor(unrelated))
        self.assertLess(similarity, 0.75)

    def test_temporal_alignment_prefers_continuous_candidate(self):
        rows = [
            [(10.0, .96), (100.0, .92)],
            [(80.0, .94), (11.0, .91)],
            [(12.0, .93), (200.0, .90)],
        ]
        aligned = ReconstructionEngine._temporal_alignment([0.0, 1.0, 2.0], rows)
        self.assertEqual([item[0] for item in aligned], [10.0, 11.0, 12.0])

    def test_matches_become_found_segments_and_gaps(self):
        matches = [
            VisualMatch(0, 100, .95), VisualMatch(1, 101, .96),
            VisualMatch(2, 5, .40), VisualMatch(3, 8, .50),
            VisualMatch(4, 300, .93), VisualMatch(5, 301, .94),
        ]
        segments = ReconstructionEngine.matches_to_segments(matches)
        self.assertEqual([item.matched for item in segments], [True, False, True])
        self.assertEqual((segments[1].reference_start, segments[1].reference_end),
                         (2, 4.0))
        self.assertIsNone(segments[1].source_start)

    def test_fps_mapping_repeats_real_frames_without_interpolation(self):
        mapped = ReconstructionEngine.source_frames_for_output(
            source_start_frame=100, source_fps="24000/1001",
            output_frame_count=10, output_fps=30)
        self.assertEqual(mapped, [100, 101, 102, 102, 103, 104, 105, 106, 106, 107])
        self.assertTrue(all(isinstance(frame, int) for frame in mapped))

    def test_boundary_confirmation_rejects_single_noisy_frame(self):
        scores = [.2, .3, .91, .4, .82, .86, .88, .92]
        self.assertEqual(_confirmed_boundary_index(
            scores, entering=True, threshold=.78, confirmation_frames=3), 4)
        self.assertEqual(_confirmed_boundary_index(
            scores, entering=False, threshold=.78, confirmation_frames=3), 8)

    def test_refined_segments_keep_complete_gapless_reference_duration(self):
        engine = ReconstructionEngine("source.mp4")
        values = iter([
            (0.0, 100.0, .95), (2.1, 102.1, .95),
            (2.05, 200.0, .96), (5.0, 202.95, .96),
        ])
        engine.refine_boundary = lambda *_args, **_kwargs: next(values)
        coarse = [
            ReconstructionSegment(0, 2, 100, 102, .9, True),
            ReconstructionSegment(2, 5, 200, 203, .9, True),
            ReconstructionSegment(5, 6, None, None, .3, False),
        ]
        with patch("scenespy.reconstruction_engine.probe_video_timing",
                   return_value=VideoTiming(30, 6, 180)):
            refined = engine.refine_segments("reference.mp4", coarse)
        self.assertEqual(refined[0].reference_start, 0)
        self.assertEqual(refined[-1].reference_end, 6)
        self.assertTrue(all(
            left.reference_end == right.reference_start
            for left, right in zip(refined, refined[1:])))
        self.assertFalse(refined[-1].matched)


if __name__ == "__main__":
    unittest.main()
