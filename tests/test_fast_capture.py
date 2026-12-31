import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import counter
import live
from panorama import IncrementalPanorama


class FastCaptureTests(unittest.TestCase):
    def test_texture_jump_with_lateral_drift_requires_three_matching_regions(self):
        rng = np.random.default_rng(42)
        image = rng.integers(0, 255, (540, 960), np.uint8)
        moved = np.roll(image, (76, -7), axis=(0, 1))
        self.assertEqual(counter._texture_jump(image, moved, 372, 749), 76)
        moved[:, 630:] = image[:, 630:]
        self.assertIsNone(counter._texture_jump(image, moved, 372, 749))
        self.assertIsNone(counter._texture_jump(image, image, 372, 749))

    def test_fast_known_stack_scan_counts_all_34_rims(self):
        rng=np.random.default_rng(52)
        world=rng.integers(25,150,(2000,960),np.uint8)
        for row in range(150,1636,45):world[row:row+7]=255
        with tempfile.TemporaryDirectory() as directory:
            scan=live.LiveScan(directory)
            try:
                # 100px jumps per captured frame: several rims pass between
                # observations. The expected total is never passed to LiveScan.
                for offset in list(range(1400,-1,-100))+list(range(100,1401,100)):
                    frame=cv2.cvtColor(world[offset:offset+540],cv2.COLOR_GRAY2BGR)
                    _,encoded=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,94])
                    scan.add_frame(encoded.tobytes())
                result = scan.finish()
                self.assertEqual(result['count'], 34)
                self.assertEqual(result['ambiguous_motion_steps'], 0)
                self.assertEqual(result['uncovered_panorama_rows'], 0)
            finally:scan.close()

    def test_incremental_panorama_matches_batch_through_reversals(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = rng.integers(0,256,(360,256,3),np.uint8)  # 640 px frame cropped to the default 35-75%
            incremental = IncrementalPanorama(first)
            shifts = []
            for index,shift in enumerate([0,0,30.5,80.5,50,-50,-120,-80,145]):
                frame = first if index==0 else rng.integers(0,256,first.shape,np.uint8)
                cv2.imwrite(str(root/f'{index:06d}.png'),frame)
                shifts.append(shift)
                incremental.add(frame,shift,index)
                composed = []
                def inspect(image,*_,**kwargs):
                    composed.append(image.copy())
                    return []
                with patch.object(counter,'adaptive_ridges',side_effect=inspect):
                    result=counter.render_scan(root,shifts,list(range(len(shifts))),[True]*len(shifts),
                                               {'width':640,'height':360},counter.Settings(binary_mode=False, left=35, right=75),root/'out','synthetic')
                image,endpoint,_=incremental.snapshot()
                np.testing.assert_array_equal(image,composed[0])
                self.assertEqual(result['scan_end_seconds'],endpoint)

    def test_coverage_uses_written_rows_and_ignores_rounding_padding(self):
        frame = np.zeros((360, 240, 3), np.uint8)
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                panorama = IncrementalPanorama(frame)
                for index, shift in enumerate((0, 60.5, 120.5)):
                    panorama.add(frame, direction*shift, index)
                self.assertEqual(panorama.snapshot()[1:], (2, 0))
                panorama.add(frame, direction*240, 3)
                self.assertEqual(panorama.snapshot()[1:], (3, 39))

    def test_preview_render_does_not_block_frame_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = live.LiveScan(directory)
            entered,release,accepted = threading.Event(),threading.Event(),threading.Event()
            original=scan.snapshot
            def slow_preview(provisional):
                if provisional:
                    entered.set()
                    release.wait(3)
                return original(provisional)
            _,encoded=cv2.imencode('.jpg',np.full((360,640,3),35,np.uint8))
            try:
                with patch.object(scan,'snapshot',side_effect=slow_preview):
                    scan.add_frame(encoded.tobytes())
                    self.assertTrue(entered.wait(2))
                    worker=threading.Thread(target=lambda:(scan.add_frame(encoded.tobytes()),accepted.set()))
                    worker.start()
                    try:
                        self.assertTrue(accepted.wait(1),'Capture waited for the blocked preview renderer')
                    finally:
                        release.set()
                        worker.join()
            finally:
                release.set()
                scan.close()

    def test_capture_without_previews_still_writes_the_recording_and_final_result(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = live.LiveScan(directory, preview_enabled=False)
            _, encoded = cv2.imencode('.jpg', np.full((120, 200, 3), 35, np.uint8))
            try:
                for _ in range(2):
                    self.assertIsNone(scan.add_frame(encoded.tobytes())['result'])
                self.assertIsNone(scan.worker)
                self.assertFalse(scan.preview_dir.exists())
                result = scan.finish()
                self.assertFalse(result['provisional'])
                self.assertEqual(result['processing_timings_ms']['server_frame_total']['samples'], 2)
                self.assertEqual(result['processing_timings_ms']['avi_write']['samples'], 2)
                recording = cv2.VideoCapture(str(Path(directory) / 'live_scan.avi'))
                try:
                    self.assertEqual(int(recording.get(cv2.CAP_PROP_FRAME_COUNT)), 2)
                finally:
                    recording.release()
                self.assertTrue((Path(directory) / 'result.json').exists())
            finally:
                scan.close()

    def test_recording_worker_writes_frames_in_order_without_blocking_capture(self):
        entered, release, accepted = threading.Event(), threading.Event(), threading.Event()
        written = []

        class SlowWriter:
            def isOpened(self):
                return True

            def write(self, frame):
                entered.set()
                release.wait(3)
                written.append(int(frame[0, 0, 0]))

            def release(self):
                pass

        with (tempfile.TemporaryDirectory() as directory,
              patch.object(cv2, 'VIDEOWRITER_PROP_RAW_VIDEO', None, create=True),
              patch.object(cv2, 'VideoWriter', return_value=SlowWriter())):
            scan = live.LiveScan(directory, preview_enabled=False)
            _, first = cv2.imencode('.jpg', np.full((120, 200, 3), 35, np.uint8))
            _, second = cv2.imencode('.jpg', np.full((120, 200, 3), 80, np.uint8))
            def add_frames():
                scan.add_frame(first.tobytes())
                scan.add_frame(second.tobytes())
                accepted.set()

            worker = threading.Thread(target=add_frames)
            worker.start()
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(accepted.wait(1), 'Frame acknowledgement waited for AVI writing')
                self.assertEqual(written, [])
            finally:
                release.set()
                worker.join()
                scan.close()
            self.assertEqual(written, [35, 80])

    def test_live_motion_fast_path_accepts_unique_motion_and_rejects_repeated_rims(self):
        rng = np.random.default_rng(411)
        world = rng.integers(20, 220, (480, 640), np.uint8)
        before, after = world[60:420], world[43:403]
        self.assertAlmostEqual(counter._fast_vertical_motion(before, after, 170, 490), 17, delta=.35)
        periodic = np.tile(world[:24], (15, 1))
        self.assertIsNone(counter._fast_vertical_motion(periodic, np.roll(periodic, 12, axis=0), 170, 490))
        self.assertIsNone(counter._fast_vertical_motion(world[:360], world[100:460], 170, 490))

    def test_jpeg_passthrough_preserves_the_original_packets(self):
        with tempfile.TemporaryDirectory() as directory:
            scan = live.LiveScan(directory, preview_enabled=False)
            rng = np.random.default_rng(227)
            expected = []
            try:
                for _ in range(2):
                    frame = rng.integers(0, 256, (120, 200, 3), np.uint8)
                    ok, jpeg = cv2.imencode('.jpg', frame)
                    self.assertTrue(ok)
                    scan.add_frame(jpeg.tobytes())
                    expected.append(jpeg)
                result = scan.finish()
                if result['recording_mode'] != 'jpeg_passthrough':
                    self.skipTest('This OpenCV build does not support raw MJPEG recording')
                recording = cv2.VideoCapture(str(Path(directory) / 'live_scan.avi'), cv2.CAP_FFMPEG)
                try:
                    self.assertTrue(recording.set(cv2.CAP_PROP_FORMAT, -1))
                    for jpeg in expected:
                        ok, packet = recording.read()
                        self.assertTrue(ok)
                        np.testing.assert_array_equal(packet.ravel(), jpeg)
                    self.assertFalse(recording.read()[0])
                finally:
                    recording.release()
            finally:
                scan.close()

    def test_large_translation_is_tracked_without_plate_count_assumptions(self):
        rng=np.random.default_rng(19)
        source=rng.integers(20,180,(700,640),np.uint8)
        for row in range(0,700,40):source[row:row+7]=250
        before=source[160:520].copy()
        for amount in (120,-120):
            after=source[160-amount:520-amount].copy()
            movement,reliable=counter.estimate_motion(before,after,200,440)
            self.assertTrue(reliable)
            self.assertAlmostEqual(movement,amount,delta=2)

    def test_large_jump_recovery_requires_independent_unique_strips(self):
        rng = np.random.default_rng(71)
        world = rng.integers(0, 256, (700, 960), dtype=np.uint8)
        before = world[80:620]
        for shift in (54, -66):
            after = world[80-shift:620-shift]
            with patch.object(counter, "_fast_vertical_motion", return_value=None), \
                    patch.object(counter, "estimate_motion", return_value=(0., False)):
                self.assertEqual(counter.estimate_live_motion(before, after, 288, 749),
                                 (shift, True))
        repeated = np.tile(world[:30], (18, 1))
        self.assertIsNone(counter._recover_vertical_jump(
            repeated, np.roll(repeated, 52, axis=0), 288, 749))
        self.assertIsNone(counter._recover_vertical_jump(
            before, rng.permutation(before), 288, 749))

    def test_bidirectional_jump_needs_spatial_agreement(self):
        frame = np.zeros((540, 960), np.uint8)
        for local, expected in [([35., 35., 0.], True), ([35., 1., 0.], False)]:
            with patch.object(counter, "_fast_vertical_motion", return_value=None), \
                    patch.object(counter, "estimate_motion", return_value=(35., False)), \
                    patch.object(counter, "_alignment_score", return_value=.62), \
                    patch.object(counter, "_flow_motion", side_effect=[(-35., True)] +
                                 [(v, True) for v in local]):
                self.assertEqual(counter.estimate_live_motion(frame, frame, 372, 749),
                                 (35., expected))

    def test_lost_motion_is_reported_as_unreliable(self):
        rng=np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as directory:
            scan=live.LiveScan(directory)
            try:
                for _ in range(3):
                    _,encoded=cv2.imencode('.jpg',rng.integers(20,230,(360,640,3),np.uint8))
                    with patch.object(live,'estimate_motion',return_value=(0.,False)):
                        scan.add_frame(encoded.tobytes())
                result=scan.finish()
                self.assertEqual(result['tracking_status'],'unreliable')
                self.assertGreater(result['uncertain_motion_steps'],0)
                self.assertTrue(any('UNRELIABLE' in text for text in result['warnings']))
            finally:scan.close()


    def test_repeated_rims_flag_competing_motion_even_when_tracker_accepts_it(self):
        rows = np.arange(430)
        world = np.broadcast_to(np.where(rows % 30 < 7, 220, 40)[:, None], (430, 640)).astype(np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            scan = live.LiveScan(directory)
            try:
                with patch.object(live, 'estimate_motion', return_value=(64., True)):
                    for offset in (64, 0):
                        frame = cv2.cvtColor(world[offset:offset+360], cv2.COLOR_GRAY2BGR)
                        _, encoded = cv2.imencode('.jpg', frame)
                        scan.add_frame(encoded.tobytes())
                result = scan.finish()
                self.assertEqual(result['tracking_status'], 'unreliable')
                self.assertEqual(result['ambiguous_motion_steps'], 1)
                self.assertEqual(result['uncertain_motion_steps'], 0)
                self.assertEqual(result['uncovered_panorama_rows'], 0)
            finally:
                scan.close()


if __name__=='__main__':unittest.main()
