import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from capture_rooms import CaptureRooms, ROLES, combine_rankings
from processing import ClipError


class Processor:
    def query_backend(self, backend):
        return backend or 'projected'

    def process(self, source, directory, progress, backend, *, postprocess):
        if source.stem == 'right':
            raise ClipError('Hand visibility was too low.')
        labels = ['Nhà', 'Ăn'] if source.stem == 'front' else ['Ăn', 'Đi']
        return {'ranking': [{'label': label} for label in labels]}


class CaptureRoomTests(unittest.TestCase):
    def test_preview_is_private_and_discarded_after_turning_off_or_expiry(self):
        rooms = CaptureRooms('.', Processor(), None, threading.BoundedSemaphore(1))
        with patch('capture_rooms.clock_ms', return_value=1000) as clock:
            owner = rooms.create()
            room, front = owner['room_id'], owner['token']
            left = rooms.join(room, 'left')['token']
            right = rooms.join(room, 'right')['token']
            first, second = b'\xff\xd8first\xff\xd9', b'\xff\xd8second\xff\xd9'
            with self.assertRaises(ClipError):
                rooms.publish_preview(room, left, first)
            rooms.control(room, 'ready', left, {'ready': True})
            with self.assertRaises(ClipError):
                rooms.publish_preview(room, left, b'not jpeg')
            rooms.publish_preview(room, left, first)
            rooms.publish_preview(room, left, second)
            self.assertEqual(rooms.status(room, front)['cameras']['left']['preview_id'], 1000)
            self.assertEqual(rooms.read_preview(room, front, 'left'), (1000, first))
            with self.assertRaises(ClipError):
                rooms.read_preview(room, right, 'left')
            self.assertIsNone(rooms.read_preview(room, front, 'right'))
            clock.return_value = 3501
            self.assertIsNone(rooms.read_preview(room, front, 'left'))
            rooms.publish_preview(room, left, second)
            rooms.control(room, 'ready', left, {'ready': False, 'switch_camera': True})
            self.assertIsNone(rooms.read_preview(room, front, 'left'))

    def test_preview_waits_for_a_new_frame(self):
        rooms = CaptureRooms('.', Processor(), None, threading.BoundedSemaphore(1))
        with patch('capture_rooms.clock_ms', return_value=1000) as clock, ThreadPoolExecutor() as executor:
            owner = rooms.create()
            room, front = owner['room_id'], owner['token']
            left = rooms.join(room, 'left')['token']
            rooms.control(room, 'ready', left, {'ready': True})
            first, second = b'\xff\xd8first\xff\xd9', b'\xff\xd8second\xff\xd9'
            rooms.publish_preview(room, left, first)
            waiting = threading.Event()
            wait = rooms.preview_changed.wait

            def observed_wait(timeout):
                waiting.set()
                return wait(timeout)

            with patch.object(rooms.preview_changed, 'wait', observed_wait):
                pending = executor.submit(rooms.read_preview, room, front, 'left', after=1000)
                self.assertTrue(waiting.wait(1))
                clock.return_value = 1067
                rooms.publish_preview(room, left, second)
                self.assertEqual(pending.result(timeout=1), (1067, second))

    def test_three_cameras_archive_and_rank_fusion(self):
        with tempfile.TemporaryDirectory() as root, ThreadPoolExecutor() as executor:
            rooms = CaptureRooms(root, Processor(), executor, threading.BoundedSemaphore(1))
            with patch('capture_rooms.clock_ms', return_value=1000) as clock:
                owner = rooms.create()
                room = owner['room_id']
                tokens = {'front': owner['token']}
                for role in ('left', 'right'):
                    tokens[role] = rooms.join(room, role)['token']
                with self.assertRaisesRegex(ClipError, 'already paired'):
                    rooms.join(room, 'left')
                with self.assertRaisesRegex(ClipError, 'no longer paired'):
                    rooms.control(room, 'start', tokens['left'], {})
                with self.assertRaisesRegex(ClipError, 'all three cameras'):
                    rooms.control(room, 'start', tokens['front'], {})
                for token in tokens.values():
                    rooms.control(room, 'ready', token, {'ready': True})
                state = rooms.control(room, 'start', tokens['front'], {'word': 'Nhà', 'signer': 'P01'})
                take = state['take']
                with self.assertRaisesRegex(ClipError, 'Stop the take'):
                    rooms.control(room, 'ready', tokens['left'], {'ready': False, 'switch_camera': True})
                clock.return_value = take['start_ms'] + 1800
                for role, token in tokens.items():
                    body = role.encode()
                    timing = {'start_ms': take['start_ms'], 'stop_ms': clock.return_value, 'rtt_ms': 20}
                    with patch('capture_rooms.probe_clip', return_value={
                            'width': 640, 'height': 480, 'frames': 15, 'duration': 1.8,
                            'timestamps': np.arange(15) / 30}):
                        rooms.upload(room, token, take['id'], 'video/webm', timing, lambda out: out.write(body))
                duplicate = rooms.upload(room, tokens['left'], take['id'], 'video/mp4', {},
                                         lambda _: self.fail('Duplicate should not read a body'))
                self.assertEqual(set(duplicate['take']['views']), set(ROLES))
                bundle = io.BytesIO()
                rooms.archive(room, tokens['front'], bundle)
                with zipfile.ZipFile(bundle) as archive:
                    self.assertEqual(archive.read('left.webm'), b'left')
                    self.assertEqual(set(archive.namelist()), {'manifest.json', 'front.webm', 'left.webm', 'right.webm'})
                    manifest = json.loads(archive.read('manifest.json'))
                self.assertEqual((manifest['word'], manifest['signer'], manifest['timing_status']), ('Nhà', 'P01', 'unverified'))
                self.assertEqual(len(manifest['views']['front']['frame_times_s']), 15)
                with patch('capture_rooms.prepare_capture_recording') as prepare:
                    rooms.control(room, 'query', tokens['front'], {})
                    executor.shutdown(wait=True)
                self.assertEqual(prepare.call_count, 3)
                for role, call in zip(ROLES, prepare.call_args_list):
                    self.assertEqual(call.args[0], Path(root) / take['id'] / f'{role}.webm')
                    self.assertEqual(call.args[1].name, f'{role}.mp4')
                result = rooms.status(room, tokens['front'])['query']
                self.assertEqual(result['state'], 'complete')
                self.assertEqual(result['ranking'][0]['label'], 'Ăn')
                self.assertIn('error', result['views']['right'])
                self.assertTrue((Path(root) / take['id'] / 'query.json').exists())

    def test_local_room_uploads_all_views_from_one_page(self):
        with tempfile.TemporaryDirectory() as root:
            rooms = CaptureRooms(root, Processor(), None, threading.BoundedSemaphore(1))
            with patch('capture_rooms.clock_ms', return_value=1000):
                owner = rooms.create(local=True)
                room, token = owner['room_id'], owner['token']
                with self.assertRaisesRegex(ClipError, 'one computer'):
                    rooms.join(room, 'left')
                take = rooms.control(room, 'start', token, {'word': 'Nhà'})['take']
                self.assertEqual(take['start_ms'], take['stop_ms'])
                with self.assertRaisesRegex(ClipError, 'front, left or right'):
                    rooms.upload(room, token, take['id'], 'video/webm', None, lambda out: None)
                for role in ROLES:
                    with patch('capture_rooms.probe_clip', return_value={
                            'width': 640, 'height': 480, 'frames': 15, 'duration': 1.8,
                            'timestamps': np.arange(15) / 30}):
                        state = rooms.upload(room, token, take['id'], 'video/webm', {}, lambda out: out.write(b'x'), role)
                self.assertEqual(set(state['take']['views']), set(ROLES))
                manifest = json.loads((Path(root) / take['id'] / 'manifest.json').read_text())
                self.assertEqual(manifest['clock'], 'one_browser')
                self.assertIsNone(manifest['views']['left']['estimated_start_ms'])

    def test_empty_view_rankings(self):
        self.assertEqual(combine_rankings({role: {'error': 'missing'} for role in ROLES}), [])

    def test_short_trim_cannot_reach_matching_and_releases_capacity(self):
        with tempfile.TemporaryDirectory() as root:
            take = dict(id='fixture', views={role: dict(file=f'{role}.webm') for role in ROLES})
            (Path(root) / take['id']).mkdir()
            slots = threading.BoundedSemaphore(1)
            slots.acquire()
            processor = Processor()
            rooms = CaptureRooms(root, processor, None, slots)
            room = {'take': take}
            with patch('capture_rooms.prepare_capture_recording', side_effect=ClipError('too short after trimming')), \
                    patch.object(processor, 'process') as process:
                rooms.match(room, take, 'projected')
            process.assert_not_called()
            self.assertEqual(room['query']['state'], 'failed')
            self.assertTrue(all('too short after trimming' in view['error'] for view in room['query']['views'].values()))
            self.assertTrue(slots.acquire(blocking=False))

    def test_rejected_views_do_not_vote(self):
        for accepted_roles in ({'front'}, set()):
            with self.subTest(accepted_roles=accepted_roles), tempfile.TemporaryDirectory() as root:
                take = {'id': 'fixture', 'views': {role: {'file': role} for role in ROLES}}
                (Path(root) / take['id']).mkdir()
                processor = Processor()
                slots = threading.BoundedSemaphore(1)
                slots.acquire()
                rooms = CaptureRooms(root, processor, None, slots)
                room = {'take': take}

                def process(source, *_args, **_kwargs):
                    return {'ranking': [{'label': source.stem}], 'match_accepted': source.stem in accepted_roles}

                with patch.object(processor, 'process', side_effect=process), patch('capture_rooms.prepare_capture_recording'):
                    rooms.match(room, take, 'projected')
                query = room['query']
                self.assertEqual([row['label'] for row in query['ranking']], sorted(accepted_roles))
                self.assertEqual(query['views']['left']['error'], 'No sign found.')
                if not accepted_roles:
                    self.assertEqual(query['error'], 'No sign found.')
