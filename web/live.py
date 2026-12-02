"""Bounded live pose sessions and pause-separated isolated-sign proposals."""
from collections import deque
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from processing import ClipError, InferenceBusy, MANUAL_STOP_TRIM_SECONDS, file_hash
from live_detection import DetectionConfig, DetectionState
from retrieval_core.observations import observation_masks

MAX_FRAME_BYTES = 512 * 1024
MAX_CAPTURE_RGB_BYTES = 50 * 1024 * 1024
MAX_SESSIONS = 4
SESSION_TTL = 60
PAUSE_TOLERANCES = {'precise': .5, 'normal': 1., 'relaxed': 2.}
DEFAULT_PAUSE_TOLERANCE = 'relaxed'


@dataclass(frozen=True)
class BoundaryConfig:
    pause_seconds: float = 1.2
    auto_split: bool = True
    manual_capture: bool = False
    pre_roll: float = .5
    maximum_gap: float = 1.5
    lost_seconds: float = 1.2
    maximum_duration: float = 12.
    maximum_frames: int = 512
    minimum_duration: float = .5
    minimum_frames: int = 4
    minimum_motion_frames: int = 2
    wrist_start_speed: float = .16
    finger_start_speed: float = .45
    fingertip_start_speed: float = .7
    start_score: float = 1.
    stop_score: float = .4
    motion_window_seconds: float = .25
    wrist_noise_fraction: float = .003
    finger_noise_fraction: float = .006
    noise_multiplier: float = 1.
    lowered_wrist_height: float = .75
    lowered_forearm_drop: float = .25
    hand_edge_fraction: float = .05


def motion(previous, current, config=BoundaryConfig()):
    return window_motion([previous, current], config)


def window_motion(frames, config, maximum_span=None):
    """Robust excursion of observed points; shared scales avoid fake scale motion."""
    if len(frames) < 2:
        return None
    width = float(np.median([np.linalg.norm(frame['kp'][5] - frame['kp'][6]) for frame in frames]))
    image_size = max(frames[-1]['wh'])
    values = []

    def speed(points, observed, noise, scale):
        span = observed[-1]['t'] - observed[0]['t']
        if maximum_span is not None:
            span = min(span, maximum_span)
        delta = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
        distance = float(np.quantile(delta, .9))
        return max(0., distance - noise) / max(span, .05) / scale

    for joint in (9, 10):
        observed = [frame for frame in frames if frame['valid'][joint]]
        if len(observed) >= 2:
            points = np.array([frame['kp'][joint] - frame['kp'][[5, 6]].mean(0) for frame in observed])
            noise = max(1., config.wrist_noise_fraction * image_size) * config.noise_multiplier
            values.append(speed(points, observed, noise, max(width, 1.) * config.wrist_start_speed))
    for root in (91, 112):
        lengths = [np.linalg.norm(frame['kp'][root + 9] - frame['kp'][root])
                   for frame in frames if frame['valid'][root] and frame['valid'][root + 9]]
        palm = max(float(np.median(lengths)) if lengths else 0., .06 * width, 1.)
        speeds = []
        for joint in (root + offset for offset in (4, 8, 12, 16, 20)):
            observed = [frame for frame in frames if frame['valid'][root] and frame['valid'][joint]]
            if len(observed) >= 2:
                points = np.array([frame['kp'][joint] - frame['kp'][root] for frame in observed])
                noise = max(1., config.finger_noise_fraction * image_size) * config.noise_multiplier
                speeds.append(speed(points, observed, noise, palm))
        if len(speeds) >= 2:
            values.append(max(float(np.quantile(speeds, .9)) / config.finger_start_speed,
                              max(speeds) / config.fingertip_start_speed))
    return max(values) if values else None


class Segmenter:
    def __init__(self, observation_config, config=BoundaryConfig()):
        self.observation_config, self.config = observation_config, config
        self.pre = deque(maxlen=32)
        self.frames = []
        self.previous = None
        self.motion_samples = deque(maxlen=3)
        self.motion_window = deque(maxlen=32)
        self.quiet_anchor = None
        self.last_t = None
        self.wh = None
        self.quiet_since = None
        self.last_tracked = None
        self.motion_frames = 0
        self.recording = False
        self.capture_started_at = None
        self.rgb_bytes = 0
        self.raised_motion_frames = 0
        self.lowered_rest = False
        self.edge_exits = [None, None]
        self.state = "manual_idle" if config.manual_capture else "waiting"
        self.message = "Click Start sign to begin capturing skeleton frames." if config.manual_capture else "Hold still briefly, then sign one word."

    def discard(self, message="Segment discarded. Ready for the next sign."):
        self.frames = []
        self.pre.clear()
        self.previous = None
        self.motion_samples.clear()
        self.motion_window.clear()
        self.quiet_anchor = None
        self.quiet_since = None
        self.motion_frames = 0
        self.recording = False
        self.capture_started_at = None
        self.rgb_bytes = 0
        self.raised_motion_frames = 0
        self.lowered_rest = False
        self.edge_exits = [None, None]
        self.state, self.message = "manual_idle" if self.config.manual_capture else "waiting", message

    def start_capture(self):
        if not self.config.manual_capture:
            raise ClipError('Switch off automatic splitting before using Start sign.')
        if self.recording:
            raise ClipError('A sign is already recording. Stop and match it, or discard it first.')
        self.discard()
        self.recording = True
        self.capture_started_at = time.monotonic()
        self.state, self.message = 'recording', 'Recording sign. Click Stop sign & match when finished.'

    def finish(self, reason="manual"):
        frames = self.frames
        if not frames:
            raise ClipError("No active sign to finish. Start signing first.")
        original_end, original_count = frames[-1]['t'], len(frames)
        if reason == 'manual_start_stop':
            frames = [frame for frame in frames if frame['t'] <= original_end - MANUAL_STOP_TRIM_SECONDS + 1e-9]
        if not frames:
            self.discard('Capture too short after trimming the final second. Record at least 1.5 seconds after recording starts.')
            raise ClipError(self.message)
        duration = frames[-1]["t"] - frames[0]["t"]
        if len(frames) < self.config.minimum_frames or duration < self.config.minimum_duration or (
                reason not in ("manual", "manual_start_stop") and self.motion_frames < self.config.minimum_motion_frames):
            self.discard('Capture too short after trimming the final second. Record at least 1.5 seconds after recording starts and retain four frames.' if self.config.manual_capture else
                         "Segment too short or sparse. Sign once more slowly, or use manual finish.")
            raise ClipError(self.message)
        times = np.array([row["t"] for row in frames]); times -= times[0]
        native = {"kp": np.stack([row["kp"] for row in frames]),
                  "score": np.stack([row["score"] for row in frames]),
                  "timestamps": times, "wh": np.array(self.wh, np.int32)}
        if all(frame.get('rgb') is not None for frame in frames):
            native['_rgb_frames'] = tuple(frame['rgb'] for frame in frames)
        metadata = {"source_kind": "live", "boundary": reason, "config": asdict(self.config),
                    "boundary_code_sha256": file_hash(Path(__file__)),
                    "capture_start": frames[0]["t"], "capture_end": frames[-1]["t"],
                    "extraction_seconds": sum(row.get("inference_seconds", 0.) for row in frames),
                    "processed_frames": len(frames), "motion_frames": self.motion_frames}
        metadata['rgb_frame_count'] = len(native.get('_rgb_frames', ()))
        if reason == 'pause':
            metadata['pause_kind'] = 'lowered_hands' if self.lowered_rest else 'visible_hands'
        metadata['rgb_bytes'] = sum(len(frame.get('rgb') or b'') for frame in frames)
        metadata["detection_frames"] = [row.get("detection", {}) for row in frames]
        if reason == 'manual_start_stop':
            metadata['capture_controls'] = {'start_received_monotonic': self.capture_started_at,
                                            'stop_received_monotonic': time.monotonic(),
                                            'stop_trim_seconds': MANUAL_STOP_TRIM_SECONDS,
                                            'untrimmed_capture_end': original_end,
                                            'trimmed_frames': original_count - len(frames)}
        last = frames[-1]
        self.discard('Capture stopped. Click Start sign for another capture.' if self.config.manual_capture else
                     "Sign queued. Hold still, then sign the next word.")
        # The last observation can anchor subsequent motion, without replaying the
        # completed segment. Repeated words are distinct subsequent segments.
        if not self.config.manual_capture:
            self.previous = last
            self.pre.append(last)
            self.motion_samples.append(last)
            self.motion_window.append(last)
        return native, metadata

    @staticmethod
    def boundary_pose(samples, hold_first=False):
        samples = list(samples)
        frame = samples[-1]
        points = np.stack([sample['kp'] for sample in samples])
        valid = np.stack([sample['valid'] for sample in samples])
        filtered = frame['kp'].copy()
        # Filtering is used only for boundaries, never stored query coordinates.
        joints = np.r_[0, 5, 6, 7, 8, 9, 10, 91, 100, 112, 121, 95, 99, 103, 107, 111, 116, 120, 124, 128, 132]
        joints = joints[frame['valid'][joints] & (valid[:, joints].sum(0) >= 2)]
        filtered[joints] = (points[0, joints] if hold_first else
                            np.nanmedian(np.where(valid[:, joints, None], points[:, joints], np.nan), axis=0))
        return {**frame, 'kp': filtered}

    def lowered_geometry(self, frame):
        if not frame['valid'][[0, 5, 6]].all() or frame['detection'].get('signer_lost'):
            self.edge_exits = [None, None]
            return False
        points, valid = frame['kp'], frame['valid']
        width = max(float(np.linalg.norm(points[5]-points[6])), 1.)
        shoulder_y = points[[5, 6], 1].mean()
        height = frame['wh'][1]
        lowered = []
        for hand, (elbow, wrist, root) in enumerate(((7, 9, 91), (8, 10, 112))):
            joint = wrist if valid[wrist] else root if valid[root] else None
            elbow_down = valid[elbow] and points[elbow, 1] > shoulder_y + .25*width
            if joint is not None:
                down = bool(elbow_down and points[joint, 1] >= shoulder_y + self.config.lowered_wrist_height*width
                            and points[joint, 1]-points[elbow, 1] >= self.config.lowered_forearm_drop*width)
                self.edge_exits[hand] = frame['t'] if down and points[joint, 1] >= height-self.config.hand_edge_fraction*max(frame['wh']) else None
            else:
                # Missing hands are rest evidence only after a recent, observed lower-edge exit.
                down = bool(elbow_down and self.edge_exits[hand] is not None
                            and frame['t']-self.edge_exits[hand] <= 2*self.config.pause_seconds)
            lowered.append(down)
        return all(lowered)

    def rest_motion(self, frames, anchor=False):
        prepared = []
        for frame in frames:
            valid = frame['valid'].copy(); points = frame['kp']
            margin = self.config.hand_edge_fraction*max(frame['wh'])
            width = max(float(np.linalg.norm(points[5]-points[6])), 1.)
            for root in (91, 112):
                joints = np.r_[root, root+9, root+np.array([4, 8, 12, 16, 20])]
                reliable = (valid[joints].all() and (points[joints] > margin).all()
                            and (points[joints] < np.array(frame['wh'])-margin).all()
                            and np.linalg.norm(points[root+9]-points[root]) >= max(8., .06*width))
                if not reliable: valid[root:root+21] = False
            prepared.append({**frame, 'valid': valid})
        # Keep the strict slow-finger guard when fingers are actually observable.
        fingers = [{**f, 'valid': f['valid'].copy()} for f in prepared]
        for f in fingers: f['valid'][[9, 10]] = False
        values = [window_motion(fingers, self.config, maximum_span=.15 if anchor else None)]
        for source in ((9, 10), (7, 8), (5, 6)):
            proxy = []
            center = np.median([f['kp'][[5, 6]] for f in prepared], axis=0)
            for frame in prepared:
                points, valid = frame['kp'].copy(), frame['valid'].copy()
                points[[9, 10]] = points[list(source)]
                valid[[9, 10]] = valid[list(source)]; valid[91:133] = False
                if source == (5, 6): points[[5, 6]] = center
                proxy.append({**frame, 'kp': points, 'valid': valid})
            # Small cumulative settling is not fast wrist motion over 0.15 seconds.
            values.append(window_motion(proxy, self.config, maximum_span=self.config.pause_seconds if anchor else None))
        return max((value for value in values if value is not None), default=None)

    def measure_motion(self, frame, lowered=False):
        self.motion_samples.append(frame)
        current = self.boundary_pose(self.motion_samples, hold_first=len(self.motion_samples) < 3)
        self.motion_window.append(current)
        while len(self.motion_window) > 2 and frame['t'] - self.motion_window[0]['t'] > self.config.motion_window_seconds:
            self.motion_window.popleft()
        value = self.rest_motion(list(self.motion_window)) if lowered else window_motion(list(self.motion_window), self.config)
        if self.quiet_anchor is not None:
            # Slow movement must not disappear inside a short noise window.
            pair = [self.quiet_anchor, self.boundary_pose(self.motion_window)]
            drift = self.rest_motion(pair, anchor=True) if lowered else window_motion(pair, self.config, maximum_span=.15)
            if drift is not None:
                value = max(value, drift) if value is not None else drift
        return value

    def observe(self, t, kp, score, wh, inference_seconds=0., detection=None, rgb=None):
        if not math.isfinite(t) or t < 0 or (self.last_t is not None and t <= self.last_t):
            raise ClipError("Live timestamps must increase. Restart live capture.")
        gap = self.last_t is not None and t - self.last_t > self.config.maximum_gap
        resized = self.wh is not None and tuple(wh) != tuple(self.wh)
        if gap or resized:
            self.discard("Frame gap or camera size change. Start the sign again.")
        self.last_t, self.wh = t, tuple(wh)
        _, valid, _, _ = observation_masks(kp[None], score[None], np.array(wh), self.observation_config)
        valid = valid[0]
        frame = {"t": t, "kp": kp.copy(), "score": score.copy(), "valid": valid,
                 "inference_seconds": inference_seconds, "detection": dict(detection or {}), 'wh': tuple(wh), 'rgb': rgb}
        tracked = bool(valid[[0, 5, 6]].all() and (valid[91] or valid[112]))
        if self.config.manual_capture:
            if self.recording:
                self.frames.append(frame)
                self.rgb_bytes += len(rgb) if rgb else 0
                if self.rgb_bytes > MAX_CAPTURE_RGB_BYTES:
                    self.discard('Capture video reached 50 MiB. Record a shorter sign.')
                elif t - self.frames[0]['t'] >= self.config.maximum_duration or len(self.frames) >= self.config.maximum_frames:
                    self.discard('Recording reached its limit and was discarded. Click Start sign to try again.')
                else:
                    self.state = 'recording'
                    self.message = ('Recording sign. Click Stop sign & match when finished.' if tracked else
                                    'Recording with weak landmarks. Keep head, shoulders and hands visible.')
            return None, {'motion': None, 'tracked': tracked}
        position = self.boundary_pose([*self.motion_samples, frame][-3:])
        geometry = self.lowered_geometry(position)
        lowered = geometry and self.raised_motion_frames >= self.config.minimum_motion_frames
        if lowered != self.lowered_rest:
            self.quiet_since = self.quiet_anchor = None
        self.lowered_rest = lowered
        torso_tracked = bool(valid[[0, 5, 6]].all() and not frame['detection'].get('signer_lost'))
        tracked = torso_tracked and (tracked or lowered)
        if not tracked:
            if self.frames:
                self.frames.append(frame)
                self.rgb_bytes += len(rgb) if rgb else 0
                if (self.last_tracked is None or t - self.last_tracked >= self.config.lost_seconds
                        or self.rgb_bytes > MAX_CAPTURE_RGB_BYTES
                        or len(self.frames) >= self.config.maximum_frames
                        or t - self.frames[0]["t"] >= self.config.maximum_duration):
                    self.discard("Tracking lost; segment discarded. Keep shoulders and hands visible.")
            self.previous = None
            self.motion_samples.clear()
            self.motion_window.clear()
            self.quiet_anchor = None
            self.pre.clear()
            self.quiet_since = None
            self.raised_motion_frames = 0
            self.lowered_rest = False
            self.edge_exits = [None, None]
            self.state, self.message = "tracking_lost", "Keep head, shoulders and at least one hand visible."
            return None, {"motion": None, "tracked": False}
        self.last_tracked = t
        value = self.measure_motion(frame, lowered=geometry)
        if value is not None and value >= self.config.start_score:
            width = max(float(np.linalg.norm(position['kp'][5]-position['kp'][6])), 1.)
            if any(position['valid'][[elbow, wrist, root]].all()
                   and position['kp'][wrist, 1]-position['kp'][elbow, 1] < .15*width
                   for elbow, wrist, root in ((7, 9, 91), (8, 10, 112))):
                self.raised_motion_frames += 1
        self.previous = frame
        self.pre.append(frame)
        while len(self.pre) > 1 and t - self.pre[0]["t"] > self.config.pre_roll:
            self.pre.popleft()
        if not self.frames:
            self.state = "waiting"
            if value is not None and value >= self.config.start_score:
                self.frames = list(self.pre)
                self.rgb_bytes = sum(len(row['rgb']) if row.get('rgb') else 0 for row in self.frames)
                self.motion_frames = 1
                self.state, self.message = "signing", "Sign in progress. Pause to finish."
        else:
            self.frames.append(frame)
            self.rgb_bytes += len(rgb) if rgb else 0
            if self.rgb_bytes > MAX_CAPTURE_RGB_BYTES:
                self.discard('Capture video reached 50 MiB. Record a shorter sign.')
                return None, {'motion': None, 'tracked': True}
            self.state = "signing"
            if value is not None and value >= self.config.start_score:
                self.motion_frames += 1
            if value is None or value > self.config.stop_score:
                self.quiet_since = None
                self.quiet_anchor = None
                self.message = "Sign in progress. Pause to finish."
            else:
                if self.quiet_since is None:
                    self.quiet_since = t
                    self.quiet_anchor = self.boundary_pose(self.motion_window)
                self.state = 'resting' if self.lowered_rest else 'pausing'
                self.message = ('Hands lowered. Hold this rest to finish the word.' if self.lowered_rest else "Hold still to finish this word.") if self.config.auto_split else "Pause observed. Use Finish word now when the sign is complete."
                if self.config.auto_split and t - self.quiet_since >= self.config.pause_seconds:
                    try:
                        segment = self.finish("pause")
                        return segment, {"motion": value, "tracked": True}
                    except ClipError:
                        return None, {"motion": value, "tracked": True}
            if self.frames and (t - self.frames[0]["t"] >= self.config.maximum_duration or len(self.frames) >= self.config.maximum_frames):
                self.discard("Segment reached its limit. Try a shorter sign or finish manually.")
        return None, {"motion": value, "tracked": True}

    def status(self):
        return {"state": self.state, "message": self.message, "manual_capture": self.config.manual_capture,
                'lowered_rest': self.lowered_rest,
                "recording": self.recording, "segment_frames": len(self.frames),
                "segment_duration": 0. if not self.frames else self.frames[-1]["t"] - self.frames[0]["t"],
                "pause_progress": 0. if self.quiet_since is None else min(1., (self.last_t - self.quiet_since) / self.config.pause_seconds)}


class Session:
    def __init__(self, observation_config, config, detection_config=DetectionConfig()):
        self.lock = threading.Lock()
        self.segmenter = Segmenter(observation_config, config)
        self.detection = DetectionState(detection_config)
        self.touched = time.monotonic()
        self.closed = False
        self.pending = None
        self.paused = False


class LiveSessions:
    def __init__(self, processor, submit):
        self.processor, self.submit = processor, submit
        self.sessions = {}
        self.lock = threading.Lock()

    def start(self, pause_seconds=1.2, auto_split=True, backend=None, pause_tolerance=DEFAULT_PAUSE_TOLERANCE,
              manual_capture=False):
        backend = self.processor.query_backend(backend) if hasattr(self.processor, "query_backend") else (backend or "native")
        if isinstance(pause_seconds, bool) or not isinstance(pause_seconds, (int, float)) or not math.isfinite(pause_seconds) or not .6 <= pause_seconds <= 2.5:
            raise ClipError("Choose a pause interval between 0.6 and 2.5 seconds.")
        if not isinstance(auto_split, bool):
            raise ClipError("Automatic splitting must be enabled or disabled.")
        if not isinstance(manual_capture, bool) or (manual_capture and auto_split):
            raise ClipError('Choose either automatic splitting or manual start/stop capture.')
        if not isinstance(pause_tolerance, str) or pause_tolerance not in PAUSE_TOLERANCES:
            raise ClipError('Choose a valid pause tolerance.')
        with self.lock:
            for key, session in list(self.sessions.items()):
                if time.monotonic() - session.touched > SESSION_TTL:
                    session.closed = True
                    del self.sessions[key]
            if len(self.sessions) >= MAX_SESSIONS:
                raise InferenceBusy("Live session capacity reached. Stop another session or retry shortly.")
            session_id = uuid.uuid4().hex
            self.sessions[session_id] = Session(self.processor.recognizer.config,
                BoundaryConfig(pause_seconds=float(pause_seconds), auto_split=auto_split,
                               noise_multiplier=PAUSE_TOLERANCES[pause_tolerance], manual_capture=manual_capture),
                getattr(self.processor, "live_detection_config", DetectionConfig()))
            self.sessions[session_id].query_backend = backend
        return {"id": session_id, "pause_seconds": pause_seconds, "auto_split": auto_split,
                "pause_tolerance": pause_tolerance, "manual_capture": manual_capture, "max_frame_bytes": MAX_FRAME_BYTES}

    def get(self, session_id):
        with self.lock:
            session = self.sessions.get(session_id)
            if session is None or session.closed or time.monotonic() - session.touched > SESSION_TTL:
                raise ClipError("Live session expired or stopped. Start live capture again.")
            session.touched = time.monotonic()
            return session

    def stop(self, session_id):
        with self.lock:
            session = self.sessions.pop(session_id, None)
            if session:
                session.closed = True
        return {"status": "stopped"}

    def flush(self, session):
        if session.pending is None:
            return None
        with self.lock:
            if session.closed:
                return None
            try:
                native, metadata = session.pending
                query_id = self.submit(native, dict(metadata, query_backend=session.query_backend))
            except InferenceBusy:
                return None
        session.pending = None
        return query_id

    def frame(self, session_id, t, body):
        session = self.get(session_id)
        if not session.lock.acquire(blocking=False):
            raise InferenceBusy("A frame is already processing for this session.")
        try:
            if session.paused:
                return dict(session.segmenter.status(), state='paused', paused=True, job_id=None,
                            message='Recognition paused. Resume live to capture a fresh sign.')
            query_id = self.flush(session)
            if query_id is not None:
                return dict(session.segmenter.status(), job_id=query_id, message="Held sign queued. Continue with the next word.")
            if session.pending is not None:
                return {"state": "waiting_for_query_slot", "message": "Query queue is full. Holding this completed sign.", "job_id": None}
            if not math.isfinite(t) or t < 0 or (session.segmenter.last_t is not None and t <= session.segmenter.last_t):
                raise ClipError("Live timestamps must increase. Restart live capture.")
            image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 64 or max(image.shape[:2]) > 1280:
                raise ClipError("Send a JPEG frame between 64 and 1280 pixels per side.")
            started = time.monotonic()
            kp, score, _ = self.processor.extract_image(image, wait=False, tracking=session.detection, capture_timestamp=t)
            elapsed = time.monotonic() - started
            if session.closed:
                raise ClipError("Live session stopped.")
            if session.detection.signer_lost and not session.segmenter.config.manual_capture:
                session.segmenter.discard("Signer lost. Return to your position or choose a person below the preview.")
            segment, details = session.segmenter.observe(t, kp, score, (image.shape[1], image.shape[0]), elapsed, session.detection.details, rgb=body)
            if segment is not None:
                session.pending = segment
                query_id = self.flush(session) or query_id
            _, valid, _, _ = observation_masks(kp[None], score[None], np.array([image.shape[1], image.shape[0]]), self.processor.recognizer.config)
            visible = np.broadcast_to(valid[0, :, None], kp.shape) & np.isfinite(kp)
            points = kp.astype(object); points[~visible] = None
            response = dict(session.segmenter.status(), **details, job_id=query_id,
                            kp=points.tolist(), wh=[image.shape[1], image.shape[0]],
                            capture_timestamp=t, inference_seconds=elapsed, detection=session.detection.details,
                            signer=session.detection.signer_status())
            if session.detection.signer_lost:
                response.update(message="Signer lost; recording weak frames until Stop sign & match. Return to your position." if session.segmenter.recording else
                                "Signer lost. Return to your position or choose a person below the preview.")
            if session.pending is not None:
                response.update(state="waiting_for_query_slot", message="Query queue is full. Holding this completed sign.")
            return response
        except ClipError:
            raise
        except cv2.error as error:
            raise ClipError("Could not decode the live camera frame.") from error
        finally:
            session.lock.release()

    def control(self, session_id, action, box=None):
        session = self.get(session_id)
        if not session.lock.acquire(blocking=False):
            raise InferenceBusy("Wait for the current frame before finishing or discarding.")
        try:
            if action == 'pause':
                if not session.paused:
                    session.segmenter.discard('Recognition paused. Unfinished sign discarded.')
                    session.detection.clear('paused')
                    session.paused = True
                query_id = self.flush(session)
                return dict(session.segmenter.status(), state='paused', paused=True, holding=session.pending is not None,
                            job_id=query_id, message='Recognition paused. Camera preview stays on. Resume to capture a fresh sign.')
            if action == 'resume':
                if session.paused:
                    session.segmenter.discard()
                    session.segmenter.last_t = session.segmenter.wh = None
                    session.detection.clear('resume')
                    session.paused = False
                return dict(session.segmenter.status(), paused=False, job_id=None,
                            state='waiting_for_query_slot' if session.pending is not None else session.segmenter.state,
                            message='Live recognition resumed. Capture a fresh sign.')
            if session.paused and action != 'discard':
                raise ClipError('Recognition is paused. Resume live before capturing a sign.')
            if action == 'start_sign':
                if session.pending is not None:
                    raise InferenceBusy('The previous sign is waiting for matching capacity. Try again shortly.')
                session.segmenter.start_capture()
                return dict(session.segmenter.status(), job_id=None)
            if action == "select_signer":
                session.detection.select_person(box)
                session.pending = None
                session.segmenter.discard('Signer selected. Click Start sign when ready.' if session.segmenter.config.manual_capture else
                                          "Signer selected. Hold still briefly, then sign one word.")
                return dict(session.segmenter.status(), job_id=None, signer=session.detection.signer_status())
            if action == "discard":
                session.pending = None
                session.segmenter.discard()
                session.detection.clear("discard")
                return dict(session.segmenter.status(), job_id=None, paused=session.paused,
                            state='paused' if session.paused else session.segmenter.state)
            if action not in ('finish', 'stop_sign'):
                raise ClipError("Choose pause, resume, start_sign, stop_sign, finish or discard.")
            if action == 'stop_sign' and not session.segmenter.config.manual_capture:
                raise ClipError('Stop sign requires manual start/stop capture.')
            if session.pending is None:
                session.pending = session.segmenter.finish('manual_start_stop' if session.segmenter.config.manual_capture else 'manual')
            query_id = self.flush(session)
            return dict(session.segmenter.status(), job_id=query_id,
                        state=("manual_idle" if session.segmenter.config.manual_capture else "waiting") if query_id else "waiting_for_query_slot",
                        message="Sign queued. Click Start sign for another capture." if query_id and session.segmenter.config.manual_capture else
                                "Sign queued." if query_id else "Query queue is full. Holding this completed sign.")
        finally:
            session.lock.release()
