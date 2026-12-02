"""Real preview conversion and HTTP allowlist/range contract checks."""
import http.client
import json
from pathlib import Path
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from follow_signs import FollowSigns
from processing import ClipError, InferenceBusy
from server import Jobs, Server
from translation import LLMConfig, Translator


class FollowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        source = cls.root / 'source.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i',
            'color=c=blue:s=128x128:r=25', '-t', '0.6', '-c:v', 'libx264', '-threads', '1', str(source)], check=True)
        archive = cls.root / 'source.zip'
        with zipfile.ZipFile(archive, 'w') as handle:
            handle.writestr('videos/example.mp4', source.read_bytes())
        with zipfile.ZipFile(archive) as handle:
            info = handle.getinfo('videos/example.mp4')
        record = {'gloss': 'Xin chào', 'take': '000001', 'source': {
            'archive': 'source.zip', 'member': info.filename, 'crc32': info.CRC, 'bytes': info.file_size}}
        gallery = SimpleNamespace(status=lambda: {'templates': [
            {'id': 'a'*32, 'label': 'Từ mới', 'preview_url': '/api/templates/'+'a'*32+'/preview.mp4'},
            {'id': 'b'*32, 'label': 'Xin chào', 'preview_url': '/api/templates/'+'b'*32+'/preview.mp4'}]})
        cls.processor = SimpleNamespace(recognizer=SimpleNamespace(bundle={'root': str(cls.root)}, root=cls.root.resolve(), templates=[record, record]),
                                        application_gallery=gallery, health=lambda: {'status': 'ready'})

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_catalog_deduplicates_and_includes_saved_words_without_paths(self):
        service = FollowSigns(self.processor, self.root / 'cache')
        catalog = service.catalog()
        self.assertEqual([row['label'] for row in catalog['signs']], ['Từ mới', 'Xin chào'])
        self.assertNotIn(str(self.root), json.dumps(catalog))
        self.assertEqual(len(service.references), 1)
        self.assertEqual(catalog['signs'][0]['video_url'], '/api/templates/'+'a'*32+'/preview.mp4')
        self.assertEqual(FollowSigns(SimpleNamespace(), self.root / 'empty').catalog(), {'signs': []})

    def test_real_conversion_cache_and_no_arbitrary_files(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            service = FollowSigns(self.processor, folder); key = next(iter(service.references))
            self.assertIsNone(service.video('../source.mp4'))
            path = service.video(key)
            data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)]))
            self.assertEqual(len(data['streams']), 1)
            self.assertEqual(data['streams'][0]['codec_name'], 'h264')
            with patch('follow_signs.subprocess.run') as conversion:
                self.assertEqual(service.video(key), path)
                conversion.assert_not_called()
            self.assertFalse(any(p.is_dir() for p in Path(folder).iterdir()))

    def test_source_integrity_busy_and_failure_release(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            service = FollowSigns(self.processor, folder); key = next(iter(service.references))
            service.conversion.acquire()
            try:
                with self.assertRaises(InferenceBusy): service.video(key)
            finally:
                service.conversion.release()
            service.references[key]['source'] = {**service.references[key]['source'], 'crc32': 0}
            with self.assertRaisesRegex(ClipError, 'differs'): service.video(key)
            self.assertTrue(service.conversion.acquire(blocking=False)); service.conversion.release()
            self.assertFalse(list(Path(folder).iterdir()))
            service = FollowSigns(self.processor, folder)
            with patch('follow_signs.subprocess.run', side_effect=subprocess.TimeoutExpired('ffmpeg', 30)):
                with self.assertRaisesRegex(ClipError, 'prepare'): service.video(key)
            self.assertFalse(list(Path(folder).iterdir()))
            self.assertTrue(service.conversion.acquire(blocking=False)); service.conversion.release()

    def test_http_catalog_video_ranges_and_unknown_ids(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            jobs = Jobs(self.processor, Path(folder) / 'runs')
            server = Server(('127.0.0.1', 0), jobs, Translator(LLMConfig()))
            server.follow_signs = FollowSigns(self.processor, Path(folder) / 'previews')
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            def get(path, headers=None):
                connection = http.client.HTTPConnection(*server.server_address, timeout=10)
                try:
                    connection.request('GET', path, headers=headers or {})
                    response = connection.getresponse()
                    return response.status, dict(response.getheaders()), response.read()
                finally:
                    connection.close()
            try:
                status, _, body = get('/api/follow-signs'); self.assertEqual(status, 200)
                video = next(row['video_url'] for row in json.loads(body)['signs'] if row['label'] == 'Xin chào')
                status, headers, content = get(video)
                self.assertEqual(status, 200); self.assertEqual(headers['Content-Type'], 'video/mp4')
                status, headers, body = get(video, {'Range': 'bytes=0-31'})
                self.assertEqual((status, body), (206, content[:32]))
                self.assertEqual(headers['Content-Range'], f'bytes 0-31/{len(content)}')
                self.assertEqual(get('/api/follow-signs/'+'f'*24+'/video.mp4')[0], 404)
                self.assertEqual(get('/api/follow-signs/../../source.mp4')[0], 404)
            finally:
                server.shutdown(); server.server_close(); thread.join(); jobs.close()


if __name__ == '__main__':
    unittest.main()
