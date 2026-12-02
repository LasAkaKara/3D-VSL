"""Coordinate three browser recorders and preserve original clips per take."""
from concurrent.futures import Executor
import copy
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import tempfile
import threading
import time
import uuid
import zipfile

from processing import ClipError, InferenceBusy, atomic_json, file_hash, prepare_capture_recording, probe_clip

ROLES = ('front', 'left', 'right')
FORMATS = {'video/webm': 'webm', 'video/mp4': 'mp4'}
ROOM_TTL = 3600
MAX_ROOMS = 8
START_DELAY_MS = 1800
STOP_DELAY_MS = 850
MAX_RECORDING_MS = 10_000
READY_TIMEOUT_MS = 4_000
PREVIEW_TTL_MS = 2_500
PREVIEW_MIN_INTERVAL_MS = 50
PREVIEW_WAIT_SECONDS = 0.8
MAX_PREVIEW_BYTES = 64 * 1024


def clock_ms():
    return round(time.monotonic() * 1000)


def combine_rankings(views):
    scores = {}
    for role in ROLES:
        for index, item in enumerate(views[role].get('ranking', ()), 1):
            label = item['label']
            scores.setdefault(label, {})[role] = index
    rows = [{'label': label, 'score': sum(1 / (60 + rank) for rank in ranks.values()), 'ranks': ranks}
            for label, ranks in scores.items()]
    return sorted(rows, key=lambda row: (-row['score'], min(row['ranks'].values()), row['label']))[:5]


class CaptureRooms:
    def __init__(self, root, processor, executor: Executor, slots):
        self.root, self.processor, self.executor, self.slots = Path(root), processor, executor, slots
        self.rooms = {}
        self.lock = threading.RLock()
        self.preview_changed = threading.Condition(self.lock)

    def create(self, local=False):
        """`local`: one page records all three views itself (phones stream to it) and uploads them after the take."""
        with self.lock:
            now = clock_ms()
            self.rooms = {key: room for key, room in self.rooms.items()
                          if now - room['seen'] < ROOM_TTL * 1000}
            if len(self.rooms) >= MAX_ROOMS:
                raise InferenceBusy('Capture room limit reached. Close an unused room first.')
            room_id, token = uuid.uuid4().hex, uuid.uuid4().hex
            self.rooms[room_id] = {'seen': now, 'members': {'front': self.member(token, now)},
                                   'take': None, 'uploads': set(), 'query': None, 'local': local}
            return {'room_id': room_id, 'token': token}

    @staticmethod
    def member(token, now):
        return {'token': token, 'seen': now, 'ready': False}

    def room(self, room_id):
        room = self.rooms.get(room_id)
        if room is None or clock_ms() - room['seen'] >= ROOM_TTL * 1000:
            raise ClipError('Capture room expired. Create a room and share fresh links.')
        return room

    def join(self, room_id, role):
        with self.lock:
            room = self.room(room_id)
            if room['local']:
                raise ClipError('This room records on one computer; pair phones from Add a word instead.')
            if role not in ('left', 'right'):
                raise ClipError('Choose a left or right camera invite.')
            if role in room['members']:
                raise ClipError('This camera slot is already paired. Ask the controller to release it.')
            token = uuid.uuid4().hex
            room['members'][role] = self.member(token, clock_ms())
            return {'room_id': room_id, 'token': token}

    def participant(self, room_id, token, owner=False):
        room = self.room(room_id)
        for role, member in room['members'].items():
            if member['token'] == token and (not owner or role == 'front'):
                now = clock_ms()
                room['seen'] = member['seen'] = now
                return room, role, now
        raise ClipError('This camera is no longer paired. Reopen its invite.')

    @staticmethod
    def ready(member, now):
        return member is not None and member['ready'] and now - member['seen'] <= READY_TIMEOUT_MS

    def status(self, room_id, token):
        with self.lock:
            room, role, now = self.participant(room_id, token)
            take = room['take']
            summary = None if take is None else dict(take, views={key: view['frames'] for key, view in take['views'].items()})
            cameras = {}
            for key in ROLES:
                member = room['members'].get(key)
                camera = {'joined': member is not None, 'ready': self.ready(member, now)}
                if role == 'front' and key != 'front':
                    preview = self.fresh_preview(member, now)
                    camera['preview_id'] = preview[0] if preview else None
                cameras[key] = camera
            return {
                'role': role, 'server_ms': now, 'take': summary,
                'cameras': cameras,
                'query': room['query'],
                'enrollment': {key: value for key, value in room.get('enrollment', {}).items() if key != 'hashes'} or None,
                'projected_gallery': (self.processor.projected.application_gallery.status()
                    if getattr(self.processor, 'projected', None) is not None else None),
            }

    def fresh_preview(self, member, now):
        preview = member.get('preview') if self.ready(member, now) else None
        return preview if preview and now - preview[0] <= PREVIEW_TTL_MS else None

    def publish_preview(self, room_id, token, image):
        with self.lock:
            room, role, now = self.participant(room_id, token)
            member = room['members'][role]
            if role == 'front' or not member['ready']:
                raise ClipError('Enable a paired side camera before sending a preview.')
            if not (4 <= len(image) <= MAX_PREVIEW_BYTES and
                    image.startswith(b'\xff\xd8') and image.endswith(b'\xff\xd9')):
                raise ClipError('Send a JPEG preview up to 64 KiB.')
            previous = member.get('preview')
            if not previous or now - previous[0] >= PREVIEW_MIN_INTERVAL_MS:
                member['preview'] = (now, image)
                self.preview_changed.notify_all()
            return {'ok': True}

    def read_preview(self, room_id, token, camera, after=None):
        with self.preview_changed:
            room, _, _ = self.participant(room_id, token, owner=True)
            if camera not in ('left', 'right'):
                raise ClipError('Choose a side camera.')
            deadline = time.monotonic() + PREVIEW_WAIT_SECONDS
            while self.rooms.get(room_id) is room:
                now = clock_ms()
                member = room['members'].get(camera)
                preview = self.fresh_preview(member, now)
                if preview and (after is None or preview[0] > after):
                    return preview
                remaining = deadline - time.monotonic()
                if after is None or remaining <= 0 or not self.ready(member, now):
                    break
                self.preview_changed.wait(remaining)
            return None

    def control(self, room_id, action, token, data):
        with self.lock:
            room, role, now = self.participant(room_id, token, owner=action != 'ready')
            take = room['take']
            if action == 'ready':
                if not isinstance(data.get('ready'), bool):
                    raise ClipError('Send camera readiness as a boolean.')
                if data.get('switch_camera') is True and take and now < take['stop_ms']:
                    raise ClipError('Stop the take before flipping the camera.')
                room['members'][role]['ready'] = data['ready']
                if not data['ready']:
                    room['members'][role].pop('preview', None)
                    self.preview_changed.notify_all()
            elif action == 'close':
                if room.get('enrollment', {}).get('state') in ('queued', 'processing'):
                    raise ClipError('Wait for 3D processing to finish before closing this room.')
                if room['uploads'] or (take and now < take['stop_ms']):
                    raise ClipError('Wait for capture and active uploads to finish.')
                del self.rooms[room_id]
                self.preview_changed.notify_all()
                return {'closed': True}
            elif action == 'release':
                camera = data.get('role')
                if camera not in ('left', 'right') or camera in room['uploads'] or (take and now < take['stop_ms']):
                    raise ClipError('Stop capture before releasing a side camera.')
                room['members'].pop(camera, None)
                self.preview_changed.notify_all()
            elif action == 'start':
                if room.get('enrollment', {}).get('state') in ('queued', 'processing'):
                    raise ClipError('Wait for 3D processing to finish before starting another take.')
                if take and (now < take['stop_ms'] + 800 or room['uploads']):
                    raise ClipError('Wait for capture and active uploads to finish.')
                if not room['local'] and not all(self.ready(room['members'].get(camera), now) for camera in ROLES):
                    raise ClipError('Turn on all three cameras before starting.')
                word, signer = data.get('word', ''), data.get('signer', '')
                if any(not isinstance(value, str) or len(value) > 100 for value in (word, signer)):
                    raise ClipError('Use a word and signer label up to 100 characters each.')
                # a local take is opened after its clips were recorded, so it is already stopped
                start = now if room['local'] else now + START_DELAY_MS
                take = {'id': uuid.uuid4().hex, 'start_ms': start, 'stop_ms': start if room['local'] else start + MAX_RECORDING_MS,
                        'word': word.strip(), 'signer': signer.strip(), 'views': {},
                        'created_utc': datetime.now(timezone.utc).isoformat(),
                        'timing_status': 'unverified', 'clock': 'one_browser' if room['local'] else 'server_monotonic_ms'}
                directory = self.root / take['id']
                directory.mkdir(parents=True)
                atomic_json(directory / 'manifest.json', take)
                room['take'], room['query'] = take, None
                room.pop('enrollment', None)
            elif action == 'stop':
                if not take or now >= take['stop_ms']:
                    raise ClipError('No active capture.')
                updated = dict(take, stop_ms=min(take['stop_ms'], max(take['start_ms'] + 1000, now + STOP_DELAY_MS)))
                atomic_json(self.root / take['id'] / 'manifest.json', updated)
                room['take'] = updated
            elif action == 'query':
                if not take or set(take['views']) != set(ROLES):
                    raise ClipError('Wait for all three uploads before matching.')
                if room['query'] and room['query']['state'] == 'processing':
                    raise ClipError('This take is already matching.')
                backend = self.processor.query_backend(data.get('backend'))
                if not self.slots.acquire(blocking=False):
                    raise InferenceBusy('Query queue is full. Try again shortly.')
                room['query'] = {'state': 'processing', 'backend': backend}
                try:
                    self.executor.submit(self.match, room, take, backend)
                except Exception:
                    room['query'] = None
                    self.slots.release()
                    raise
            elif action == 'enroll':
                if not take or set(take['views']) != set(ROLES) or room['uploads']:
                    raise ClipError('Wait for all three uploads before processing a labeled take.')
                if room.get('enrollment', {}).get('state') in ('queued', 'processing'):
                    raise ClipError('This take is already being reconstructed.')
                if not getattr(self.processor, 'reconstruction', None) or not self.processor.reconstruction.available():
                    raise ClipError('3D reconstruction is unavailable. Install its checkpoint and start the projected library.')
                label = self.processor.projected.application_gallery.label(data.get('label'))
                if not self.slots.acquire(blocking=False):
                    raise InferenceBusy('Processing queue is full. Try again shortly.')
                job = dict(id=uuid.uuid4().hex, state='queued', stage='queued', label=label,
                           message='Waiting to reconstruct the labeled take', take_id=take['id'], completed_stages=[])
                try:
                    directory = self.root / take['id'] / 'enrollments' / job['id']
                    directory.mkdir(parents=True)
                    atomic_json(directory / 'job.json', job)
                    room['enrollment'] = job
                    self.executor.submit(self.enroll, room, copy.deepcopy(take), job)
                except Exception:
                    room.pop('enrollment', None)
                    self.slots.release()
                    raise
            elif action == 'publish':
                if data.get('approved') is not True:
                    raise ClipError('Confirm that you reviewed the word, source videos and reconstructed skeleton.')
                job = room.get('enrollment')
                if not job or not take or job['take_id'] != take['id']:
                    raise ClipError('Process and review this take before publishing.')
                if job['state'] == 'published':
                    return self.status(room_id, token)
                if job['state'] != 'review':
                    raise ClipError('Wait for a successful reconstruction and review it before publishing.')
                directory = self.root / take['id'] / 'enrollments' / job['id']
                self.processor.projected.application_gallery.publish(
                    directory, job, data.get('expected_version'), data.get('replace_id'))
                job.update(state='published', message=f"{job['label']} is saved in the reconstructed 3D library.")
                atomic_json(directory / 'job.json', job)
            else:
                raise ClipError('Unknown capture room action.')
            return self.status(room_id, token)

    def enroll(self, room, take, job):
        directory = self.root / take['id'] / 'enrollments' / job['id']

        def progress(**values):
            with self.lock:
                preview = values.pop('stage_preview', None)
                if preview is not None:
                    job['completed_stages'].append(preview)
                job.update(state='processing', **values)
                atomic_json(directory / 'job.json', job)

        try:
            result = self.processor.reconstruction.process(
                take, self.root / take['id'], directory, job['label'], progress)
            with self.lock:
                job.update(result, state='review', stage='review', message='Review the reconstructed sign and label before publishing.')
                atomic_json(directory / 'job.json', job)
        except Exception as error:
            if not isinstance(error, ClipError):
                logging.exception('Three-camera enrollment failed for %s', take['id'])
            with self.lock:
                job.update(state='failed', stage='failed', message=str(error) if isinstance(error, ClipError)
                           else '3D processing failed. Your original clips are saved; retry or check the server log.')
                atomic_json(directory / 'job.json', job)
        finally:
            self.slots.release()

    def enrollment_asset(self, room_id, token, name):
        with self.lock:
            room, _, _ = self.participant(room_id, token, owner=True)
            job = room.get('enrollment')
            stage_assets = {row['asset'] for row in job.get('completed_stages', [])} if job else set()
            if not job or not (name in stage_assets and name in (
                    'native.mp4', 'synchronized.mp4', 'agreement.mp4', 'final.mp4') or
                    name in ('preview.mp4', 'front.mp4', 'left.mp4', 'right.mp4') and
                    job['state'] in ('review', 'published')):
                raise ClipError('Process this take before opening its review assets.')
            return self.root / job['take_id'] / 'enrollments' / job['id'] / name

    def upload(self, room_id, token, take_id, mime, timing, receive, view=None):
        with self.lock:
            room, role, now = self.participant(room_id, token)
            if room['local']:  # the recording page uploads every view; timing comes from the clips themselves
                if view not in ROLES:
                    raise ClipError('Choose the front, left or right view for this upload.')
                role, timing = view, None
            take = room['take']
            if not take or take['id'] != take_id or now < take['start_ms']:
                raise ClipError('This upload belongs to an old or pending take.')
            if role in take['views']:
                return self.status(room_id, token)
            if role in room['uploads']:
                raise InferenceBusy('An upload for this camera is already running.')
            if mime not in FORMATS:
                raise ClipError('Record or upload a WebM or MP4 clip.')
            start = stop = rtt = None
            if timing is not None:
                start, stop, rtt = (timing.get(key) for key in ('start_ms', 'stop_ms', 'rtt_ms'))
                if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in (start, stop, rtt)):
                    raise ClipError('Capture timing metadata is missing or invalid.')
                if not take['start_ms'] - 1000 <= start < stop <= now + 2000 or not 0 <= rtt <= 60_000:
                    raise ClipError('The capture timing is outside this take.')
            room['uploads'].add(role)
        directory = self.root / take_id
        filename = f'{role}.{FORMATS[mime]}'
        temporary = directory / f'{role}.partial'
        try:
            with temporary.open('wb') as stream:
                receive(stream)
            info = probe_clip(temporary)
            view = {'file': filename, 'mime': mime, 'sha256': file_hash(temporary),
                    'width': info['width'], 'height': info['height'], 'frames': info['frames'],
                    'duration_s': info['duration'], 'frame_times_s': info['timestamps'].tolist(),
                    'estimated_start_ms': start, 'estimated_stop_ms': stop, 'clock_rtt_ms': rtt}
            with self.lock:
                self.participant(room_id, token)
                latest = room['take']
                updated = dict(latest, views={**latest['views'], role: view})
                temporary.replace(directory / filename)
                atomic_json(directory / 'manifest.json', updated)
                room['take'] = updated
                return self.status(room_id, token)
        finally:
            temporary.unlink(missing_ok=True)
            with self.lock:
                room['uploads'].discard(role)

    def match(self, room, take, backend):
        directory = self.root / take['id']
        views = {}
        try:
            for role in ROLES:
                source = directory / take['views'][role]['file']
                with tempfile.TemporaryDirectory(dir=directory) as temporary:
                    try:
                        processed = Path(temporary) / f'{role}.mp4'
                        prepare_capture_recording(source, processed)
                        result = self.processor.process(processed, Path(temporary), lambda **_: None, backend=backend, postprocess=False)
                        views[role] = ({'ranking': result['ranking']} if result.get('match_accepted', True) else
                                       {'error': 'No sign found.', 'match_accepted': False})
                    except ClipError as error:
                        views[role] = {'error': str(error)}
            rankings = combine_rankings(views)
            result = {'state': 'complete' if rankings else 'failed', 'backend': backend,
                      'ranking': rankings, 'views': views, 'trim_start_seconds': 1., 'trim_end_seconds': 1.}
            if not rankings:
                result['error'] = ('No sign found.' if any(view.get('match_accepted') is False for view in views.values())
                                   else 'No camera produced a usable match.')
            atomic_json(directory / 'query.json', result)
        except Exception:
            logging.exception('Three-camera query failed for %s', take['id'])
            result = {'state': 'failed', 'backend': backend, 'error': 'Matching failed. Retry this take.'}
        finally:
            with self.lock:
                if room['take']['id'] == take['id']:
                    room['query'] = result
            self.slots.release()

    def archive(self, room_id, token, destination):
        with self.lock:
            room, _, _ = self.participant(room_id, token, owner=True)
            take = room['take']
            if not take or set(take['views']) != set(ROLES):
                raise ClipError('Wait for all three uploads before exporting.')
        directory = self.root / take['id']
        with zipfile.ZipFile(destination, 'w') as archive:
            archive.write(directory / 'manifest.json', 'manifest.json')
            for view in take['views'].values():
                archive.write(directory / view['file'], view['file'])
        return take['id']
