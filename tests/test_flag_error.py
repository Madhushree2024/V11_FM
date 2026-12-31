"""'Flag error' button: a result that is not exactly 25 is saved as '25- error <count>'."""
import json
import shutil
import tempfile
import unittest
from unittest.mock import patch
import uuid
from pathlib import Path

import cv2
import numpy as np

import os as _os
import tempfile as _tempfile
_os.environ.setdefault('ERRORS_DIR', _tempfile.mkdtemp())
_os.environ.setdefault('SCAN_LOG', _os.path.join(_os.environ['ERRORS_DIR'], 'scan_log.csv'))
import app as server


class FlagErrorTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        self.errors = Path(tempfile.mkdtemp())
        display = patch.object(server, 'DISPLAY_BASE', self.errors / 'display-base.json')
        display.start()
        self.addCleanup(display.stop)
        self.original_errors = server.ERRORS
        server.ERRORS = self.errors
        self.original_log = server.SCAN_LOG
        server.SCAN_LOG = self.errors / 'scan_log.csv'
        self.job_ids = []

    def tearDown(self):
        server.ERRORS = self.original_errors
        server.SCAN_LOG = self.original_log
        shutil.rmtree(self.errors, ignore_errors=True)
        for job_id in self.job_ids:
            shutil.rmtree(server.DATA / job_id, ignore_errors=True)

    def finished_job(self, count):
        job_id = str(uuid.uuid4())
        directory = server.DATA / job_id
        directory.mkdir()
        self.job_ids.append(job_id)
        cv2.imwrite(str(directory / 'numbered.jpg'), np.full((40, 30, 3), count, np.uint8))
        (directory / 'result.json').write_text(json.dumps({'count': count}), encoding='utf-8')
        return job_id

    def flag(self, job_id):
        return self.client.post(f'/api/flag-error/{job_id}')

    def test_expected_count_is_25(self):
        self.assertEqual(server.EXPECTED_PLATES, 25)

    def test_overcount_is_saved_as_25_error_26(self):
        data = self.flag(self.finished_job(26)).get_json()
        self.assertEqual((data['matched'], data['kind'], data['difference']), (False, 'overcount', 1))
        self.assertEqual(data['name'], '25- error 26.jpg')
        self.assertTrue((self.errors / '25- error 26.jpg').exists())
        self.assertEqual(json.loads((self.errors / '25- error 26.json').read_text())['count'], 26)

    def test_undercount_is_saved_as_25_error_23(self):
        data = self.flag(self.finished_job(23)).get_json()
        self.assertEqual((data['kind'], data['difference'], data['name']), ('undercount', -2, '25- error 23.jpg'))
        self.assertTrue((self.errors / '25- error 23.jpg').exists())

    def test_a_correct_count_saves_nothing(self):
        data = self.flag(self.finished_job(25)).get_json()
        self.assertTrue(data['matched'])
        self.assertEqual(list(self.errors.iterdir()), [])

    def test_repeated_error_with_the_same_count_is_not_overwritten(self):
        names = [self.flag(self.finished_job(26)).get_json()['name'] for _ in range(3)]
        self.assertEqual(names, ['25- error 26.jpg', '25- error 26 (2).jpg', '25- error 26 (3).jpg'])
        self.assertEqual(len(list(self.errors.glob('*.jpg'))), 3)

    def test_the_count_comes_from_the_saved_result_not_the_browser(self):
        job_id = self.finished_job(27)
        response = self.client.post(f'/api/flag-error/{job_id}', json={'count': 25})
        self.assertEqual(response.get_json()['name'], '25- error 27.jpg')

    def test_unknown_or_unfinished_jobs_are_rejected(self):
        self.assertEqual(self.flag('not-a-job').status_code, 404)
        self.assertEqual(self.flag(str(uuid.uuid4())).status_code, 404)
        job_id = str(uuid.uuid4())
        (server.DATA / job_id).mkdir()
        self.job_ids.append(job_id)
        self.assertEqual(self.flag(job_id).status_code, 404)   # no result yet

    def test_tally_reports_wrong_out_of_total(self):
        self.assertEqual(self.client.get('/api/scan-stats').get_json()['total'], 0)
        for count in (25, 26, 23, 25):
            server.record_scan('job', count)
        stats = self.client.get('/api/scan-stats').get_json()
        self.assertEqual((stats['total'], stats['correct'], stats['wrong'], stats['overcount'], stats['undercount']),
                         (4, 2, 2, 1, 1))
        self.assertEqual(stats['accuracy'], 50.0)
        self.assertEqual(stats['expected'], 25)

    def test_reset_starts_a_new_tally_and_keeps_the_old_log(self):
        server.record_scan('job', 26)
        stats = self.client.post('/api/scan-stats/reset').get_json()
        self.assertEqual((stats['total'], stats['accuracy']), (0, None))
        self.assertEqual(len(list(self.errors.glob('scan_log_*.csv'))), 1)

    def test_a_broken_log_never_stops_counting(self):
        server.SCAN_LOG = self.errors / 'missing' / 'x' / 'scan_log.csv'
        self.errors.joinpath('missing').write_text('a file, not a folder')
        server.record_scan('job', 25)   # must not raise

    def test_finishing_a_wrong_scan_saves_the_error_file_by_itself(self):
        job_id = self.finished_job(26)
        server.record_scan(job_id, 26)               # what happens when a scan completes
        self.assertTrue((self.errors / '25- error 26.jpg').exists())
        again = self.flag(job_id).get_json()         # the page asks afterwards: same file, no (2) copy
        self.assertEqual(again['name'], '25- error 26.jpg')
        self.assertEqual(sorted(p.name for p in self.errors.glob('*.jpg')), ['25- error 26.jpg'])

    def test_finishing_a_correct_scan_saves_no_error_file(self):
        job_id = self.finished_job(25)
        server.record_scan(job_id, 25)
        self.assertEqual(list(self.errors.glob('*.jpg')), [])

    def test_recount_with_another_detector_saves_the_new_report(self):
        job_id = self.finished_job(26)
        directory = server.DATA / job_id

        def count_video(path, output, settings, progress):
            result = {'count': 26, 'settings': {'binary_mode': settings.binary_mode}}
            (output / 'result.json').write_text(json.dumps(result), encoding='utf-8')
            return result

        with patch.dict(server.jobs, {job_id: {'path': directory / 'video.avi'}}), \
                patch.object(server, 'count_video', side_effect=count_video):
            for binary in (True, False):
                server.jobs[job_id]['status'] = 'processing'
                server.process(job_id, server.Settings(binary_mode=binary))
            self.assertEqual(self.flag(job_id).get_json()['name'], '25- error 26 (2).jpg')

        for name, binary in (('25- error 26.json', True), ('25- error 26 (2).json', False)):
            saved = json.loads((self.errors / name).read_text())
            self.assertIs(saved['settings']['binary_mode'], binary)
        self.assertEqual(server.scan_stats()['total'], 2)

    def test_page_flags_errors_without_a_button(self):
        page = self.client.get('/').get_data(as_text=True)
        self.assertNotIn('id="flag-error"', page)
        self.assertIn('id="flag-note"', page)
        script = Path(server.ROOT / 'static' / 'app.js').read_text(encoding='utf-8')
        self.assertIn('autoFlagError', script)


if __name__ == '__main__':
    unittest.main()
