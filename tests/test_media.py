import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scenespy.media import probe_media


class MediaProbeTests(unittest.TestCase):
    def test_mkv_prefers_video_tag_duration_over_longer_container_audio(self):
        payload = {
            "streams": [{
                "width": 1920,
                "height": 1080,
                "avg_frame_rate": "24/1",
                "r_frame_rate": "24/1",
                "start_time": "0.083",
                "tags": {"DURATION": "00:00:06.083000000"},
            }],
            "format": {"duration": "6.120"},
        }
        completed = SimpleNamespace(stdout=json.dumps(payload))

        with patch("scenespy.media.subprocess.run", return_value=completed):
            media = probe_media("movie.mkv")

        self.assertEqual(media.duration, 6.0)
        self.assertEqual(media.total_frames, 144)

    def test_probe_exposes_multiple_audio_tracks_for_selection(self):
        payload = {
            "streams": [
                {"index": 0, "codec_type": "video", "width": 1280,
                 "height": 720, "avg_frame_rate": "30/1",
                 "r_frame_rate": "30/1", "duration": "2"},
                {"index": 1, "codec_type": "audio", "codec_name": "aac",
                 "channels": 2, "channel_layout": "stereo",
                 "sample_rate": "48000", "tags": {"language": "eng"}},
                {"index": 2, "codec_type": "audio", "codec_name": "ac3",
                 "channels": 6, "channel_layout": "5.1",
                 "sample_rate": "48000", "tags": {"title": "Commentary"}},
            ],
            "format": {"duration": "2"},
        }
        completed = SimpleNamespace(stdout=json.dumps(payload))

        with patch("scenespy.media.subprocess.run", return_value=completed):
            media = probe_media("multi.mkv")

        self.assertEqual(len(media.audio_tracks), 2)
        self.assertEqual(media.audio_tracks[0]["ordinal"], 0)
        self.assertEqual(media.audio_tracks[0]["language"], "eng")
        self.assertEqual(media.audio_tracks[1]["title"], "Commentary")
        self.assertEqual(media.audio_tracks[1]["channels"], 6)


if __name__ == "__main__":
    unittest.main()
