import json
import tempfile
import unittest
from pathlib import Path

from replay_live import compare_rims, replay_recording
from test_counter import make_scan


class ReplayTests(unittest.TestCase):
    def test_rim_matching_reports_miss_and_double_count_even_with_correct_total(self):
        comparison = compare_rims([10, 20, 40], [9, 11, 40], 3)
        self.assertEqual(comparison['missed_rows'], [20])
        self.assertEqual(comparison['extra_rows'], [11])
        self.assertEqual(comparison['possible_double_counts'], [11])

    def test_live_replay_uses_recorded_frames_and_compares_on_the_same_panorama(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = root / 'live_scan.avi'
            make_scan(recording, return_scan=False)
            source = {'frame_timestamps_seconds': [i/10 for i in range(61)]}
            baseline = replay_recording(recording, root / 'baseline', source, expected_count=15)
            self.assertEqual(baseline['baseline']['count'], 15)
            self.assertEqual(baseline['timing_source'], 'saved_session')
            self.assertFalse((root / 'baseline' / 'live_scan.avi').exists())

            # These rows come from make_scan's known world layout, with a
            # three-pixel shift to the middle of each seven-pixel rim.
            reference = {'panorama_sha256': baseline['panorama_sha256'],
                         'visible_rim_rows': list(range(153, 854, 50))}
            report = replay_recording(recording, root / 'scored', source, expected_count=15,
                                      reference=reference, adjustments={'prominence': .2})
            self.assertEqual(report['baseline']['missed_rows'], [])
            self.assertEqual(report['candidate']['extra_rows'], [])
            self.assertEqual(report['unlocated_physical_rims'], 0)
            self.assertEqual(json.loads((root / 'scored' / 'rim_review.json').read_text()), report)
