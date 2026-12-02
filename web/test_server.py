"""Request, queue, video-validation and real-inference checks for feature 1."""
import http.client
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest

import cv2

from processing import ClipError, MAX_UPLOAD, prepare_capture_recording, probe_clip, trim_camera_recording
from server import BusyError, Jobs, Server


class FakeProcessor:
    def health(self):
        return {"status": "ready", "labels": 400}

    def process(self, source, directory, progress, purpose="query"):
        progress(stage="extracting", completed=1, total=1)
        if source.read_bytes() == b"fail":
            raise ClipError("No visible signer.")
        return {"ranking": [{"rank": i + 1, "label": f"Word {i}", "distance": i / 10} for i in range(5)]}


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.jobs = Jobs(FakeProcessor(), cls.tmp.name)
        cls.server = Server(("127.0.0.1", 0), cls.jobs)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.jobs.close()
        cls.tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=10)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def wait_job(self, query_id):
        until = time.monotonic() + 5
        while time.monotonic() < until:
            result = self.jobs.get(query_id)
            if result["status"] in ("complete", "failed"):
                return result
            time.sleep(.01)
        self.fail("Job did not finish")

    def test_upload_progress_and_top_five_contract(self):
        status, _, body = self.request("POST", "/api/queries", b"video", {"Content-Type": "video/mp4"})
        self.assertEqual(status, 202)
        query_id = json.loads(body)["id"]
        job = self.wait_job(query_id)
        self.assertEqual(job["status"], "complete")
        status, _, body = self.request("GET", f"/api/queries/{query_id}")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["result"]["ranking"]), 5)
        self.assertEqual(job["completed"], 1)

    def test_bad_content_empty_and_oversized_uploads(self):
        self.assertEqual(self.request("POST", "/api/queries", b"abc", {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/queries", b"", {"Content-Type": "video/mp4"})[0], 413)
        self.assertEqual(self.request("POST", "/api/queries", b"", {"Content-Type": "video/mp4", "Content-Length": str(MAX_UPLOAD + 1)})[0], 413)

    def test_failed_job_has_actionable_error_and_releases_capacity(self):
        status, _, body = self.request("POST", "/api/queries", b"fail", {"Content-Type": "video/webm"})
        self.assertEqual(status, 202)
        job = self.wait_job(json.loads(body)["id"])
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["message"], "No visible signer.")

    def test_internal_and_arbitrary_files_are_not_served(self):
        for path in ["/../server.py", "/server.py", "/query_runs/", "/api/queries/../../server.py", "/api/queries/" + "f" * 32]:
            self.assertEqual(self.request("GET", path)[0], 404)
        status, headers, _ = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertEqual(headers["X-Content-Type-Options"], "nosniff")

    def test_video_range_requests_support_seek(self):
        query_id, directory = self.jobs.reserve()
        try:
            self.jobs.update(query_id, status="complete")
            (directory / "preview.mp4").write_bytes(b"0123456789")
            url = f"/api/queries/{query_id}/preview.mp4"
            status, headers, body = self.request("GET", url, headers={"Range": "bytes=2-5"})
            self.assertEqual((status, body), (206, b"2345"))
            self.assertEqual(headers["Content-Range"], "bytes 2-5/10")
            self.assertEqual(self.request("GET", url, headers={"Range": "bytes=-3"})[2], b"789")
            self.assertEqual(self.request("GET", url, headers={"Range": "bytes=50-"})[0], 416)
            self.assertEqual(self.request("GET", f"/api/queries/{query_id}/upload.video")[0], 404)
        finally:
            self.jobs.abandon(query_id)

    def test_queue_is_bounded_and_aborted_upload_releases_slot(self):
        with tempfile.TemporaryDirectory() as root:
            jobs = Jobs(FakeProcessor(), root, capacity=1)
            try:
                query_id, _ = jobs.reserve()
                with self.assertRaises(BusyError):
                    jobs.reserve()
                jobs.abandon(query_id)
                second_id, _ = jobs.reserve()
                jobs.abandon(second_id)
            finally:
                jobs.close()


class VideoTests(unittest.TestCase):
    def test_capture_room_trims_both_buffers_without_changing_original_or_retrimming(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'original.mp4'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                'color=red:s=128x128:r=25:d=1', '-f', 'lavfi', '-i', 'color=lime:s=128x128:r=25:d=1',
                '-f', 'lavfi', '-i', 'color=blue:s=128x128:r=25:d=1',
                '-filter_complex', 'concat=n=3:v=1:a=0', str(source)], check=True)
            original = source.read_bytes()
            for index, fps in enumerate((None, 25, None)):
                output = Path(root) / f'processed-{index}.mp4'
                info = prepare_capture_recording(source, output, fps=fps)
                self.assertEqual(info['frames'], 25)
                self.assertAlmostEqual(info['duration'], 1.)
                self.assertEqual(info['timestamps'][0], 0.)
                capture = cv2.VideoCapture(str(output))
                try:
                    for _ in range(25):
                        ok, image = capture.read()
                        self.assertTrue(ok)
                        self.assertGreater(int(image[0, 0, 1]), 200)
                        self.assertLess(max(int(image[0, 0, 0]), int(image[0, 0, 2])), 40)
                    self.assertFalse(capture.read()[0])
                finally:
                    capture.release()
                self.assertEqual(source.read_bytes(), original)
            with self.assertRaisesRegex(ClipError, 'original capture'):
                prepare_capture_recording(source, source)
            self.assertEqual(source.read_bytes(), original)

    def test_capture_room_rejects_short_trim_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as root:
            source, output = Path(root) / 'short.mp4', Path(root) / 'processed.mp4'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                'color=red:s=128x128:r=25:d=2.4', str(source)], check=True)
            original = source.read_bytes()
            output.write_bytes(b'previous processing result')
            with self.assertRaisesRegex(ClipError, 'too short after trimming'):
                prepare_capture_recording(source, output)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(output.read_bytes(), b'previous processing result')

    def test_camera_recording_trims_only_the_last_second(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "upload.video"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                            "color=red:s=128x128:r=25:d=2", "-f", "lavfi", "-i",
                            "color=blue:s=128x128:r=25:d=1", "-filter_complex", "concat=n=2:v=1:a=0",
                            "-f", "mp4", str(source)], check=True)
            self.assertEqual(probe_clip(source)["frames"], 75)
            trimmed = trim_camera_recording(source)
            self.assertEqual(trimmed["frames"], 50)
            self.assertAlmostEqual(trimmed["duration"], 2.)
            capture = cv2.VideoCapture(str(source))
            try:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 49)
                ok, last = capture.read()
                self.assertTrue(ok)
                self.assertGreater(int(last[0, 0, 2]), 200)  # The blue end buffer was removed.
                self.assertFalse(capture.read()[0])
            finally:
                capture.release()

    def test_malformed_and_too_short_clips_fail_before_inference(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "clip.mp4"
            source.write_bytes(b"not a video")
            with self.assertRaises(ClipError):
                probe_clip(source)
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "color=c=black:s=128x128:r=25", "-t", "0.2", str(source)], check=True)
            with self.assertRaises(ClipError):
                probe_clip(source)

    def test_native_timestamps_are_retained(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "clip.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                            "color=c=black:s=128x128:r=25", "-t", "1", str(source)], check=True)
            info = probe_clip(source)
            self.assertEqual(info["frames"], 25)
            self.assertAlmostEqual(info["duration"], 1.)
            self.assertAlmostEqual(info["timestamps"][5], .2)


if __name__ == "__main__":
    unittest.main()
