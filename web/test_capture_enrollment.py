"""Capture ownership, bounded processing, review approval and asset privacy."""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest

from capture_rooms import CaptureRooms, ROLES
from gallery import normalize_label
from processing import ClipError
from server import Jobs, Server


class CaptureEnrollmentTests(unittest.TestCase):
    def processor(self, root, process):
        published = []
        gallery = SimpleNamespace(label=normalize_label, status=lambda: {'version': len(published), 'templates': []},
            publish=lambda directory, job, version, replace: published.append((job['label'], version)))
        return SimpleNamespace(projected=SimpleNamespace(application_gallery=gallery),
            reconstruction=SimpleNamespace(available=lambda: True, process=process)), published

    def seed(self, rooms):
        owner = rooms.create()
        room_id, token = owner['room_id'], owner['token']
        guest = rooms.join(room_id, 'right')['token']
        take = dict(id='b'*32, word='Chào', signer='', start_ms=0, stop_ms=0,
                    views={role: {'frames': 20, 'file': role + '.webm'} for role in ROLES})
        (rooms.root / take['id']).mkdir(parents=True)
        rooms.rooms[room_id]['take'] = take
        return room_id, token, guest

    def test_owner_only_processing_duplicate_guard_approval_and_slot_release(self):
        with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor(max_workers=1) as executor:
            entered, release = threading.Event(), threading.Event()

            def process(take, source, directory, label, progress):
                (directory / 'native.mp4').write_bytes(b'native poses')
                (directory / 'synchronized.mp4').write_bytes(b'not yet complete')
                progress(stage='synchronizing', message='Synchronizing', completed=0, total=0,
                         stage_preview=dict(key='native', title='Native poses', asset='native.mp4'))
                entered.set()
                self.assertTrue(release.wait(5))
                for name in ('preview', 'front', 'left', 'right'):
                    (directory / (name + '.mp4')).write_bytes(b'video')
                return dict(frames=12, duration=1., warnings=[], hashes={}, model_run_id='model')

            processor, published = self.processor(Path(temporary), process)
            slots = threading.BoundedSemaphore(1)
            rooms = CaptureRooms(temporary, processor, executor, slots)
            room, owner, guest = self.seed(rooms)
            for token, label in ((guest, 'Word'), (owner, ''), (owner, 'bad\x00label')):
                with self.assertRaises(ClipError):
                    rooms.control(room, 'enroll', token, {'label': label})
            rooms.control(room, 'enroll', owner, {'label': '  Chào mới '})
            self.assertTrue(entered.wait(5))
            try:
                with self.assertRaisesRegex(ClipError, 'already'):
                    rooms.control(room, 'enroll', owner, {'label': 'Other'})
                for action in ('start', 'close'):
                    with self.assertRaisesRegex(ClipError, 'processing'):
                        rooms.control(room, action, owner, {})
                with self.assertRaises(ClipError):
                    rooms.enrollment_asset(room, owner, 'preview.mp4')
                self.assertEqual(rooms.enrollment_asset(room, owner, 'native.mp4').read_bytes(), b'native poses')
                for token, name in ((guest, 'native.mp4'), (owner, 'synchronized.mp4')):
                    with self.assertRaises(ClipError):
                        rooms.enrollment_asset(room, token, name)
                self.assertEqual(rooms.status(room, owner)['enrollment']['completed_stages'][0]['key'], 'native')
            finally:
                release.set()
                executor.shutdown(wait=True)
            state = rooms.status(room, owner)['enrollment']
            self.assertEqual((state['state'], state['label']), ('review', 'Chào mới'))
            self.assertNotIn('hashes', state)
            self.assertEqual(state['completed_stages'][0]['key'], 'native')
            self.assertTrue(slots.acquire(blocking=False)); slots.release()
            for token, name in ((guest, 'preview.mp4'), (owner, '../job.json')):
                with self.assertRaises(ClipError):
                    rooms.enrollment_asset(room, token, name)
            self.assertEqual(rooms.enrollment_asset(room, owner, 'preview.mp4').read_bytes(), b'video')
            with self.assertRaisesRegex(ClipError, 'Confirm'):
                rooms.control(room, 'publish', owner, {'approved': False})
            rooms.control(room, 'publish', owner, {'approved': True, 'expected_version': 0})
            rooms.control(room, 'publish', owner, {'approved': True, 'expected_version': 0})
            self.assertEqual(published, [('Chào mới', 0)])
            self.assertEqual(rooms.status(room, owner)['enrollment']['state'], 'published')

    def test_failed_reconstruction_releases_capacity_and_cannot_publish(self):
        with tempfile.TemporaryDirectory() as temporary, ThreadPoolExecutor() as executor:
            def process(*args):
                directory, progress = args[2], args[4]
                (directory / 'native.mp4').write_bytes(b'completed poses')
                progress(stage='synchronizing', message='Synchronizing', stage_preview=dict(
                    key='native', title='Native poses', asset='native.mp4'))
                raise ClipError('Insufficient camera geometry')
            processor, published = self.processor(Path(temporary), process)
            slots = threading.BoundedSemaphore(1)
            rooms = CaptureRooms(temporary, processor, executor, slots)
            room, owner, _ = self.seed(rooms)
            rooms.control(room, 'enroll', owner, {'label': 'Word'})
            executor.shutdown(wait=True)
            self.assertEqual(rooms.status(room, owner)['enrollment']['state'], 'failed')
            self.assertEqual(rooms.enrollment_asset(room, owner, 'native.mp4').read_bytes(), b'completed poses')
            with self.assertRaisesRegex(ClipError, 'successful reconstruction'):
                rooms.control(room, 'publish', owner, {'approved': True, 'expected_version': 0})
            self.assertEqual(published, [])
            self.assertTrue(slots.acquire(blocking=False))

    def test_http_routes_keep_review_assets_private(self):
        with tempfile.TemporaryDirectory() as temporary:
            processor, _ = self.processor(Path(temporary), lambda *args: None)
            jobs = Jobs(processor, Path(temporary) / 'jobs')
            server = Server(('127.0.0.1', 0), jobs, takes=Path(temporary) / 'takes')
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            room, owner, guest = self.seed(server.capture_rooms)

            def request(method, suffix, token, data=None):
                connection = http.client.HTTPConnection(*server.server_address, timeout=5)
                try:
                    connection.request(method, '/api/capture-rooms/' + room + suffix,
                        None if data is None else json.dumps(data),
                        {'Content-Type': 'application/json', 'X-Capture-Token': token})
                    response = connection.getresponse()
                    return response.status, response.read()
                finally:
                    connection.close()
            try:
                code, body = request('POST', '/enroll', guest, {'label': 'Word'})
                self.assertEqual(code, 422)
                self.assertIn(b'no longer paired', body)
                self.assertEqual(request('POST', '/enroll', owner, {'label': ''})[0], 422)
                self.assertEqual(request('GET', '/enrollment/assets/preview.mp4', owner)[0], 422)
                self.assertEqual(request('POST', '/publish', owner, {'approved': False})[0], 422)
                directory = server.capture_rooms.root / ('b'*32) / 'enrollments' / ('c'*32)
                directory.mkdir(parents=True)
                (directory / 'native.mp4').write_bytes(b'native poses')
                server.capture_rooms.rooms[room]['enrollment'] = dict(id='c'*32, take_id='b'*32,
                    state='processing', completed_stages=[dict(key='native', asset='native.mp4')])
                self.assertEqual(request('GET', '/enrollment/assets/native.mp4', owner), (200, b'native poses'))
                self.assertEqual(request('GET', '/enrollment/assets/native.mp4', guest)[0], 422)
                self.assertEqual(request('GET', '/enrollment/assets/final.mp4', owner)[0], 422)
            finally:
                server.shutdown(); server.server_close(); jobs.close(); thread.join(5)


if __name__ == '__main__':
    unittest.main()
