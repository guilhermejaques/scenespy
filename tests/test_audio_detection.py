import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF

from scenespy.audio_engine import AudioDetectionEngine, detect_audio_regions
from scenespy.frame_map import FrameMap
from scenespy.project import MediaItem, ScenespyProject
from scenespy.qt_app import AudioLevelPreview, ScenespyApp, TimelineView


class AudioDetectionTests(unittest.TestCase):
    def test_preanalysis_levels_return_to_non_linear_source_positions(self):
        media = MediaItem(
            "video.mp4", 10.0, 10.0, 100, mode="audio")
        mapping = FrameMap([(0, 20), (60, 80)], 100)

        levels = ScenespyApp._mapped_audio_levels(
            media, mapping, [-10.0] * 8, .5)

        self.assertEqual(len(levels), 20)
        self.assertEqual(levels[0:4], [-10.0] * 4)
        self.assertEqual(levels[4:12], [-96.0] * 8)
        self.assertEqual(levels[12:16], [-10.0] * 4)
        self.assertEqual(levels[16:], [-96.0] * 4)

    def test_live_waveform_publishes_incremental_chunks_after_warmup(self):
        chunks = []
        engine = AudioDetectionEngine(
            "video.mp4", waveform_callback=lambda *payload:
            chunks.append(payload))
        engine._started_at = time.time() - 2.0

        engine._publish_waveform([-30.04, -20.06], .1, 10.0)
        engine._publish_waveform([-30.04, -20.06, -10.04], .15, 10.0)

        self.assertEqual(chunks[0][:2], (0, (-30.0, -20.1)))
        self.assertEqual(chunks[1][:2], (2, (-10.0,)))

    def test_instant_audio_analysis_skips_provisional_waveform(self):
        chunks = []
        engine = AudioDetectionEngine(
            "video.mp4", waveform_callback=lambda *payload:
            chunks.append(payload))
        engine._started_at = time.time()

        engine._publish_waveform([-20.0], .05, .5)

        self.assertEqual(chunks, [])

    def test_final_audio_result_rejects_late_preview_chunks(self):
        refreshed = []
        media = MediaItem(
            "video.mp4", 10, 30, 300, mode="audio", analyzed=False)
        host = type("Host", (), {})()
        host.task = object()
        host.current_media = media
        host.timeline = type("Timeline", (), {
            "refresh_live_audio_waveform": lambda _self:
            refreshed.append(True)})()

        ScenespyApp._live_audio_waveform(
            host, media, (0, (-30.0, -20.0), .1, 10.0))
        media.audio_levels = [-12.0, -11.0, -10.0]
        media.analyzed = True
        ScenespyApp._live_audio_waveform(
            host, media, (2, (-40.0,), .15, 10.0))

        self.assertEqual(media.audio_levels, [-12.0, -11.0, -10.0])
        self.assertEqual(refreshed, [True])

    def test_automatic_queue_disables_audio_mode_and_switches_to_scene(self):
        class Item:
            enabled = True

            def setEnabled(self, enabled):
                self.enabled = enabled

        class Model:
            def __init__(self, items):
                self.items = items

            def item(self, index):
                return self.items[index]

        class Combo:
            values = ["scene", "audio", "interval"]

            def __init__(self):
                self.index = 1
                self.items = [Item(), Item(), Item()]

            def findData(self, value):
                return self.values.index(value)

            def model(self):
                return Model(self.items)

            def currentData(self):
                return self.values[self.index]

            def setCurrentIndex(self, index):
                self.index = index

            def setItemData(self, index, value, role):
                setattr(self.items[index], f"role_{int(role)}", value)

        class App:
            _set_audio_mode_queue_enabled = (
                ScenespyApp._set_audio_mode_queue_enabled)

        app = App()
        app.mode = Combo()

        app._set_audio_mode_queue_enabled(False)

        self.assertFalse(app.mode.items[1].enabled)
        self.assertEqual(app.mode.currentData(), "scene")
        self.assertEqual(
            app.mode.items[1].role_9.name().lower(), "#50545b")

    def test_player_activates_the_same_track_selected_for_analysis(self):
        class Player:
            active = 0

            def audioTracks(self):
                return [{}, {}]

            def setActiveAudioTrack(self, index):
                self.active = index

            def activeAudioTrack(self):
                return self.active

            def pause(self):
                raise AssertionError("valid track must not pause playback")

        class App:
            _sync_player_audio_track = ScenespyApp._sync_player_audio_track

        app = App()
        app.current_media = MediaItem(
            path="video.mkv", duration=10, fps=30, total_frames=300,
            mode="audio")
        app.current_media.audio_stream_index = 1
        app.player = Player()

        self.assertTrue(app._sync_player_audio_track())
        self.assertEqual(app.player.active, 1)
        self.assertTrue(app._player_audio_track_ready)

    def test_player_disables_audio_when_selected_track_is_unavailable(self):
        class Player:
            active = 0
            paused = False

            def audioTracks(self):
                return [{}]

            def setActiveAudioTrack(self, index):
                self.active = index

            def activeAudioTrack(self):
                return self.active

            def pause(self):
                self.paused = True

        class StatusBar:
            def showMessage(self, *_args):
                pass

        class App:
            _sync_player_audio_track = ScenespyApp._sync_player_audio_track

        app = App()
        app.current_media = MediaItem(
            path="video.mkv", duration=10, fps=30, total_frames=300,
            mode="audio")
        app.current_media.audio_stream_index = 1
        app.player = Player()
        app.statusBar = lambda: StatusBar()

        self.assertFalse(app._sync_player_audio_track())
        self.assertEqual(app.player.active, -1)
        self.assertTrue(app.player.paused)

    def test_detects_contextual_burst_and_keeps_silence_outside(self):
        levels = np.full(200, -72.0, dtype=np.float32)
        levels[70:90] = -12.0

        regions, stats = detect_audio_regions(levels, 0.05, "Normal")

        self.assertEqual(len(regions), 1)
        self.assertLess(regions[0][0], 3.5)
        self.assertGreater(regions[0][1], 4.5)
        self.assertGreater(stats["peak_dbfs"], stats["threshold_dbfs"])

    def test_digital_silence_produces_no_false_region(self):
        regions, stats = detect_audio_regions([-96.0] * 400, 0.05, "Auto")

        self.assertEqual(regions, [])
        self.assertEqual(stats["peak_dbfs"], -96.0)

    def test_consistently_loud_compressed_audio_remains_detected(self):
        regions, _stats = detect_audio_regions([-18.0] * 200, 0.05, "Auto")

        self.assertEqual(regions, [(0.0, 10.0)])

    def test_auto_profile_calculates_adaptive_threshold(self):
        levels = np.concatenate((
            np.full(120, -62.0),
            np.full(40, -48.0),
            np.full(30, -20.0),
            np.full(10, -36.0),
        ))

        _normal_regions, normal = detect_audio_regions(
            levels, 0.05, "Normal")
        _auto_regions, automatic = detect_audio_regions(
            levels, 0.05, "Auto")

        self.assertEqual(automatic["noise_floor_dbfs"], -62.0)
        self.assertEqual(automatic["dynamic_range_db"], 42.0)
        self.assertEqual(automatic["threshold_dbfs"], -48.0)
        self.assertNotEqual(
            automatic["threshold_dbfs"], normal["threshold_dbfs"])

    def test_custom_profile_uses_exact_selected_threshold(self):
        levels = np.concatenate((
            np.full(100, -54.0),
            np.full(100, -12.0),
        ))

        regions, stats = detect_audio_regions(
            levels, 0.05, "Custom", threshold_dbfs=-27.5)

        self.assertTrue(regions)
        self.assertEqual(stats["threshold_dbfs"], -27.5)

    def test_audio_timeline_covers_every_frame_and_excludes_only_gaps(self):
        mapping = FrameMap([(0, 100)], 100)

        cuts, excluded, removed = ScenespyApp._mapped_audio_timeline(
            mapping, [(20, 40), (60, 80)], [], [])

        self.assertEqual([cut.frame for cut in cuts], [20, 40, 60, 80])
        self.assertTrue(all(cut.source == "audio" for cut in cuts))
        self.assertEqual(excluded, [1, 3, 5])
        self.assertEqual(removed, [])
        media = MediaItem(
            "video.mp4", duration=10, fps=10, total_frames=100,
            cuts=cuts, excluded_segments=excluded)
        self.assertEqual(sum(end - start for start, end in media.segments()), 100)

    def test_audio_waveform_and_statistics_round_trip_in_project(self):
        media = MediaItem(
            "video.mp4", duration=1, fps=10, total_frames=10,
            mode="audio", audio_levels=[-60.0, -12.5],
            audio_window_seconds=0.05,
            audio_stats={"threshold_dbfs": -30.0},
            audio_tracks=[{"ordinal": 0}, {"ordinal": 1}],
            audio_stream_index=1, audio_threshold_dbfs=-27.5,
            show_enabled_audio=False,
            show_disabled_audio=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "audio.scenespy")
            ScenespyProject(media=[media]).save(path)
            loaded = ScenespyProject.load(path).media[0]

        self.assertEqual(loaded.mode, "audio")
        self.assertEqual(loaded.audio_levels, [-60.0, -12.5])
        self.assertEqual(loaded.audio_window_seconds, 0.05)
        self.assertEqual(loaded.audio_stats["threshold_dbfs"], -30.0)
        self.assertEqual(loaded.audio_stream_index, 1)
        self.assertEqual(loaded.audio_threshold_dbfs, -27.5)
        self.assertEqual(len(loaded.audio_tracks), 2)
        self.assertFalse(loaded.show_enabled_audio)
        self.assertTrue(loaded.show_disabled_audio)

    def test_timeline_waveform_is_bounded_and_compacted_for_rendering(self):
        media = MediaItem(
            "video.mp4", duration=10, fps=10, total_frames=100,
            mode="audio", audio_levels=[-96.0, -60.0, -30.0, 0.0] * 50,
            audio_window_seconds=0.05)
        host = type("TimelineHost", (), {"media": media})()

        waveform = TimelineView._audio_waveform(host, 0, 100, 80)

        self.assertLessEqual(len(waveform), 40)
        self.assertGreater(len(waveform), 1)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in waveform))

    def test_timeline_waveform_keeps_quiet_levels_visible_and_ordered(self):
        levels = [
            TimelineView._audio_visual_level(dbfs)
            for dbfs in (-96.0, -60.0, -30.0, -12.0, 0.0)
        ]

        self.assertEqual(levels[0], 0.0)
        self.assertGreater(levels[1], 0.0)
        self.assertEqual(levels[-1], 1.0)
        self.assertEqual(levels, sorted(levels))

    def test_timeline_waveform_is_stable_when_cut_boundaries_change(self):
        media = MediaItem(
            "video.mp4", duration=10, fps=10, total_frames=100,
            mode="audio",
            audio_levels=[-60.0, -42.0, -24.0, -12.0] * 50,
            audio_window_seconds=0.05)

        class TimelineHost:
            def __init__(self, value):
                self.media = value

            def x_for_frame(self, frame):
                return float(frame) * 10.0

            def seconds_for_x(self, x):
                return max(0.0, min(10.0, float(x) / 100.0))

        host = TimelineHost(media)
        whole = TimelineView._audio_waveform(host, 0, 100, 1000)
        left = TimelineView._audio_waveform(host, 0, 40, 400)
        right = TimelineView._audio_waveform(host, 40, 100, 600)

        whole_by_x = {round(x, 6): level for x, level in whole}
        split_by_x = {round(x, 6): level for x, level in left}
        split_by_x.update({round(400.0 + x, 6): level
                           for x, level in right})
        shared = set(whole_by_x) & set(split_by_x)
        self.assertGreater(len(shared), 100)
        self.assertTrue(all(whole_by_x[x] == split_by_x[x] for x in shared))

    def test_timeline_waveform_does_not_duplicate_samples_at_high_zoom(self):
        media = MediaItem(
            "video.mp4", duration=10, fps=10, total_frames=100,
            mode="audio", audio_levels=[-30.0] * 200,
            audio_window_seconds=0.05)

        class ZoomedTimeline:
            def __init__(self):
                self.media = media
                self.content_width = 10000.0
                self._display_duration = 10.0

            def x_for_frame(self, frame):
                return float(frame) * 100.0

            def seconds_for_x(self, x):
                return max(0.0, min(10.0, float(x) / 1000.0))

        waveform = TimelineView._audio_waveform(
            ZoomedTimeline(), 0, 100, 10000)

        self.assertLessEqual(len(waveform), len(media.audio_levels) + 3)
        self.assertGreater(len(waveform), 190)

    def test_timeline_waveform_uses_canonical_viewport_after_zoom(self):
        media = MediaItem(
            "video.mp4", duration=100, fps=10, total_frames=1000,
            mode="audio", audio_levels=[-30.0] * 2000,
            audio_window_seconds=0.05)

        class ZoomedTimeline:
            def __init__(self):
                self.media = media
                self.content_width = 10000.0
                self._display_duration = 100.0
                self._zoom_target_visible_rect = None

            def x_for_frame(self, frame):
                return float(frame) * 10.0

            def seconds_for_x(self, x):
                return max(0.0, min(100.0, float(x) / 100.0))

            def mapToScene(self, _rect):
                raise AssertionError("stale graphics mapping must not be used")

            def viewport(self):
                return object()

            def _viewport_scene_rect(self):
                return QRectF(6000.0, 0.0, 1200.0, 175.0)

        waveform = TimelineView._audio_waveform(
            ZoomedTimeline(), 0, 1000, 10000)
        x_values = [point[0] for point in waveform]

        self.assertLessEqual(min(x_values), 6000.0)
        self.assertGreaterEqual(max(x_values), 7200.0)

    def test_audio_selection_graph_uses_fixed_linear_dbfs_scale(self):
        graph = QRectF(0, 10, 100, 72)

        self.assertEqual(AudioLevelPreview._db_y(0.0, graph), graph.top())
        self.assertEqual(AudioLevelPreview._db_y(-72.0, graph), graph.bottom())
        self.assertEqual(AudioLevelPreview._db_y(-36.0, graph), graph.center().y())

    def test_audio_selection_graph_focuses_scale_near_real_peak(self):
        self.assertEqual(AudioLevelPreview._display_floor(-3.0), -36.0)
        self.assertEqual(AudioLevelPreview._display_floor(-12.0), -36.0)
        self.assertEqual(AudioLevelPreview._display_floor(-30.0), -60.0)
        self.assertEqual(AudioLevelPreview._display_floor(-60.0), -72.0)
        self.assertEqual(
            AudioLevelPreview._display_floor(-13.6, -34.1), -48.0)

    def test_selection_reports_segment_minimum_and_maximum_dbfs(self):
        media = MediaItem(
            "video.mp4", duration=1, fps=10, total_frames=10,
            mode="audio", audio_levels=[-60.0, -30.0, -12.0, -45.0],
            audio_window_seconds=0.25)
        host = type("SelectionHost", (), {"current_media": media})()

        db_range = ScenespyApp._audio_db_range(host, 0.25, 0.75)

        self.assertEqual(db_range, (-30.0, -12.0))

    def test_vfr_audio_boundaries_use_real_frame_timestamps(self):
        media = MediaItem(
            "video.mp4", duration=.30, fps=20.0, total_frames=5,
            mode="audio", frame_times=[0.0, .04, .09, .15, .22])
        mapping = FrameMap([(0, 5)], 5)
        engine = type("AudioResult", (), {
            "regions": [(2, 4)],
            "regions_seconds": [(.10, .21)],
        })()

        regions = ScenespyApp._canonical_audio_regions(
            media, mapping, engine)

        self.assertEqual(regions, [(2, 4)])

    def test_audio_track_label_includes_language_codec_and_layout(self):
        label = ScenespyApp._audio_track_label({
            "title": "Main mix", "language": "por", "codec": "AAC",
            "layout": "stereo", "channels": 2, "sample_rate": 48000,
        }, 1)

        self.assertIn("Track 2", label)
        self.assertIn("Main mix", label)
        self.assertIn("POR", label)
        self.assertIn("AAC", label)
        self.assertIn("stereo", label)

    def test_timeline_hover_uses_exact_audio_window_dbfs(self):
        media = MediaItem(
            "video.mp4", duration=1, fps=10, total_frames=10,
            mode="audio", audio_levels=[-60.0, -30.0, -12.5, -45.0],
            audio_window_seconds=0.25)
        host = type("TimelineHost", (), {"media": media})()

        self.assertEqual(
            TimelineView.audio_db_for_seconds(host, 0.55), -12.5)
        self.assertEqual(
            TimelineView.audio_db_for_seconds(host, 9.0), -45.0)


if __name__ == "__main__":
    unittest.main()
