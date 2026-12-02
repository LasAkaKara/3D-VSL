#!/usr/bin/env python3
"""Serve the VSL website and bounded asynchronous server-side query jobs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import shutil
import signal
import socket
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid
import zipfile
import numpy as np

from processing import CHECKPOINTS, ClipError, InferenceBusy, MAX_UPLOAD, VideoProcessor, atomic_json, default_bundle, file_hash
from gallery import GalleryConflict
from live import DEFAULT_PAUSE_TOLERANCE, LiveSessions, MAX_FRAME_BYTES
from translation import LLMConfig, Translator, TranslationError
from local_qwen import LocalQwen
from follow_signs import FollowSigns
from reference_skeleton import ReferenceSkeletons
from capture_rooms import CaptureRooms, MAX_PREVIEW_BYTES
from phone_camera import PhoneCameras

WEB = Path(__file__).resolve().parent
JOB_ID = r"[0-9a-f]{32}"
RETENTION_SECONDS = 24 * 60 * 60


class BusyError(InferenceBusy):
    pass


class Jobs:
    def __init__(self, processor, root, capacity=3):
        self.processor, self.root = processor, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(capacity)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsl-query")
        self.records = {}
        self.prune()

    def prune(self):
        cutoff = time.time() - RETENTION_SECONDS
        with self.lock:
            active = {key for key, value in self.records.items() if value["status"] in ("uploading", "queued", "processing")}
            for directory in self.root.iterdir():
                if re.fullmatch(JOB_ID, directory.name) and directory.is_dir() and directory.name not in active:
                    if directory.stat().st_mtime < cutoff:
                        shutil.rmtree(directory)
                        self.records.pop(directory.name, None)

    def reserve(self, kind="query", label=None):
        if not self.slots.acquire(blocking=False):
            raise BusyError("Server is busy. Wait for a current query to finish, then retry.")
        try:
            self.prune()
            query_id = uuid.uuid4().hex
            directory = self.root / query_id
            directory.mkdir()
            with self.lock:
                self.records[query_id] = dict(id=query_id, kind=kind, label=label,
                    status="uploading", stage="uploading", message="Receiving video")
            return query_id, directory
        except Exception:
            self.slots.release()
            raise

    def abandon(self, query_id):
        with self.lock:
            self.records.pop(query_id, None)
        shutil.rmtree(self.root / query_id, ignore_errors=True)
        self.slots.release()

    def submit(self, query_id):
        self.update(query_id, status="queued", stage="queued", message="Waiting for the server")
        self.pool.submit(self.run, query_id)

    def submit_live(self, native, metadata):
        query_id, directory = self.reserve("live")
        try:
            metadata = dict(metadata, models=CHECKPOINTS, observation_config_id=self.processor.recognizer.config.identity(),
                            inference=getattr(self.processor, "inference_config", {}), rgb_reprocessed=False)
            config = getattr(self.processor, "live_detection_config", None)
            if config is not None:
                metadata["live_detection"] = dict(config.__dict__)
                metadata["live_detection_code_sha256"] = file_hash(WEB / "live_detection.py")
            rgb = native.get('_rgb_frames', ())
            if rgb:
                frames = directory / 'frames'; frames.mkdir()
                for index, frame in enumerate(rgb):
                    (frames / f'{index:05d}.jpg').write_bytes(frame)
            np.savez_compressed(directory / "native.npz", **{key: value for key, value in native.items() if key != '_rgb_frames'}, metadata_json=json.dumps(metadata))
            self.submit(query_id)
            return query_id
        except Exception:
            self.abandon(query_id)
            raise

    def update(self, query_id, **values):
        with self.lock:
            self.records[query_id].update(values)

    def get(self, query_id):
        with self.lock:
            value = self.records.get(query_id)
            if value is not None:
                return copy.deepcopy(value)
        saved = self.root / query_id / "result.json"
        if saved.is_file() and time.time() - saved.stat().st_mtime < RETENTION_SECONDS:
            return json.loads(saved.read_text())
        return None

    def run(self, query_id):
        directory = self.root / query_id
        self.update(query_id, status="processing")
        try:
            job = self.get(query_id)
            kind = job.get("kind", "query")
            progress = lambda **values: self.update(query_id, **values)
            if kind == "live":
                result = self.processor.process_live(directory, progress)
            else:
                backend = job.get("backend")
                options = {"backend": backend} if backend is not None else {}
                if job.get("camera_recording"):
                    options["camera_recording"] = True
                result = self.processor.process(directory / "upload.video", directory, progress, purpose=kind, **options)
            endpoint = "enrollments" if kind == "enrollment" else "queries"
            assets = {key: f"/api/{endpoint}/{query_id}/{name}" for key, name in
                      (("preview_url", "preview.mp4"), ("pose_url", "pose.json"))
                      if kind != "live" or (directory / name).is_file()}
            if kind != "enrollment" and (directory / "pose-smoothed.json").is_file():
                assets["postprocessed_pose_url"] = f"/api/queries/{query_id}/pose-smoothed.json"
            self.update(query_id, status="complete", stage="complete",
                        message=("Template ready for review" if kind == "enrollment" else
                                 "No sign found" if result.get("match_accepted") is False else "Five closest words found"),
                        result=result, **assets)
        except ClipError as error:
            self.update(query_id, status="failed", stage="failed", message=str(error))
        except Exception:
            logging.exception("Query %s failed", query_id)
            self.update(query_id, status="failed", stage="failed",
                        message="Processing failed on the server. Retry or check the server log.")
        finally:
            try:
                atomic_json(directory / "result.json", self.get(query_id))
            finally:
                self.slots.release()

    def close(self):
        self.pool.shutdown(wait=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, jobs, translator=None, takes=None):
        self.jobs = jobs
        self.translator = translator if translator is not None else Translator()
        self.live = LiveSessions(jobs.processor, jobs.submit_live)
        self.follow_signs = FollowSigns(jobs.processor, WEB / 'data/follow-signs')
        self.reference_skeletons = ReferenceSkeletons(jobs.processor)
        self.capture_rooms = CaptureRooms(takes or jobs.root / 'takes', jobs.processor, jobs.pool, jobs.slots)
        self.phone_cameras = PhoneCameras()
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    server_version = "VSLQuery/1.0"

    def log_request(self, code="-", size="-"):
        if code in (200, 204) and re.fullmatch(rf"/api/capture-rooms/{JOB_ID}(?:/preview(?:/(?:left|right))?)?|/api/phone-cameras/{JOB_ID}/signal(?:\?after=\d+)?", self.path):
            return
        super().log_request(code, size)

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Camera stop/navigation may intentionally cancel a frame response.

    def do_GET(self):
        path = urlsplit(self.path).path
        enrollment_asset = re.fullmatch(rf"/api/capture-rooms/({JOB_ID})/enrollment/assets/(preview|front|left|right|native|synchronized|agreement|final)\.mp4", path)
        if enrollment_asset:
            try:
                source = self.server.capture_rooms.enrollment_asset(
                    enrollment_asset.group(1), self.headers.get('X-Capture-Token'), enrollment_asset.group(2) + '.mp4')
                self.file(source, 'video/mp4')
            except ClipError as error:
                self.json({'error': str(error)}, 422)
            return
        preview = re.fullmatch(rf"/api/capture-rooms/({JOB_ID})/preview/(left|right)", path)
        if preview:
            self.capture_preview_get(*preview.groups())
            return
        phone = re.fullmatch(rf"/api/phone-cameras/({JOB_ID})/signal", path)
        if phone:
            after = parse_qs(urlsplit(self.path).query).get("after", ["0"])[0]
            self.capture_response(lambda: self.server.phone_cameras.wait(
                phone.group(1), self.headers.get("X-Phone-Token"), int(after) if after.isdigit() else 0))
            return
        room = re.fullmatch(rf"/api/capture-rooms/({JOB_ID})(/archive)?", path)
        if room:
            self.capture_room_get(*room.groups())
            return
        if path == "/api/health":
            self.json(dict(self.server.jobs.processor.health(), translation=self.server.translator.status()))
            return
        if path == "/api/templates":
            self.json(self.server.jobs.processor.application_gallery.status())
            return
        if path == "/api/follow-signs":
            self.json(self.server.follow_signs.catalog())
            return
        reference = re.fullmatch(rf'/api/queries/({JOB_ID})/reference', path)
        if reference:
            job = self.server.jobs.get(reference.group(1))
            if job is None or job['status'] != 'complete':
                self.json({'error': 'Reference is not ready or capture expired.'}, 404)
                return
            try:
                rank = int(parse_qs(urlsplit(self.path).query).get('rank', ['1'])[0])
                self.json(self.server.reference_skeletons.get(job['result'], rank))
            except (ClipError, ValueError, OSError, KeyError, zipfile.BadZipFile):
                self.json({'error': 'Matched skeleton is unavailable for this reference. Try another candidate or make a new capture.'}, 422)
            return
        example = re.fullmatch(r"/api/follow-signs/([0-9a-f]{24})/video\.mp4", path)
        if example:
            try:
                video = self.server.follow_signs.video(example.group(1))
                if video is None:
                    self.json({"error": "Example not found. Choose a word from Follow a Sign."}, 404)
                else:
                    self.file(video, "video/mp4")
            except InferenceBusy as error:
                self.json({"error": str(error)}, 429)
            except ClipError as error:
                self.json({"error": str(error)}, 503)
            return
        match = re.fullmatch(rf"/api/templates/({JOB_ID})/(preview\.mp4|pose\.json)", path)
        if match:
            template_id, filename = match.groups()
            asset = self.server.jobs.processor.application_gallery.asset(template_id, filename)
            if asset is None:
                self.json({"error": "Template not found or replaced."}, 404)
            else:
                self.file(asset, "video/mp4" if filename.endswith("mp4") else "application/json")
            return
        match = re.fullmatch(rf"/api/(queries|enrollments)/({JOB_ID})(?:/(preview\.mp4|pose\.json|pose-smoothed\.json))?", path)
        if match:
            collection, query_id, filename = match.groups()
            job = self.server.jobs.get(query_id)
            if job is None:
                self.json({"error": "Query not found or expired. Upload the video again."}, 404)
            elif filename == "pose-smoothed.json" and (collection != "queries" or job.get("kind") not in ("live", "query")):
                self.json({"error": "Post-processed pose is only available for sign recognition."}, 404)
            elif filename is None:
                self.json(job)
            elif job["status"] != "complete" and not (job.get('kind') == 'live' and job['status'] == 'failed'):
                self.json({"error": "Preview is not ready."}, 404)
            else:
                self.file(self.server.jobs.root / query_id / filename,
                          "video/mp4" if filename.endswith("mp4") else "application/json")
            return
        static = {"/": ("index.html", "text/html; charset=utf-8"),
                  "/capture-room": ("capture-room.html", "text/html; charset=utf-8"),
                  "/capture-room.js": ("capture-room.js", "text/javascript; charset=utf-8"),
                  "/phone-camera": ("phone-camera.html", "text/html; charset=utf-8"),
                  "/phone-camera.js": ("phone-camera.js", "text/javascript; charset=utf-8"),
                  "/phone-link.js": ("phone-link.js", "text/javascript; charset=utf-8"),
                  "/three-camera.js": ("three-camera.js", "text/javascript; charset=utf-8"),
                  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                  "/live.js": ("live.js", "text/javascript; charset=utf-8"),
                  "/comparison.js": ("comparison.js", "text/javascript; charset=utf-8"),
                  "/styles.css": ("styles.css", "text/css; charset=utf-8")}
        if path in static:
            filename, content_type = static[path]
            self.file(WEB / "static" / filename, content_type)
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self.json({"error": "Not found."}, 404)

    def file(self, path, content_type, attachment=None):
        if not path.is_file():
            self.json({"error": "File not found."}, 404)
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header)
            if match and any(match.groups()):
                first, last = match.groups()
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    start = max(0, size - int(last))
            else:
                start = size
            if start >= size or start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if range_header else 200)
        self.send_header("Content-Type", content_type)
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if range_header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path == "/api/capture-rooms":
            local = parse_qs(route.query).get("local") == ["1"]
            self.capture_response(lambda: self.server.capture_rooms.create(local))
            return
        if route.path == "/api/phone-cameras":
            self.capture_response(self.server.phone_cameras.create)
            return
        if route.path == "/api/phone-cameras/join":
            self.capture_response(lambda: self.server.phone_cameras.join(self.read_json().get("code")))
            return
        phone = re.fullmatch(rf"/api/phone-cameras/({JOB_ID})/signal", route.path)
        if phone:
            def signal():
                data = self.read_json(80 * 1024)
                return self.server.phone_cameras.signal(phone.group(1), self.headers.get("X-Phone-Token"),
                                                        data.get("type"), data.get("sdp"), data.get("version"))
            self.capture_response(signal)
            return
        room = re.fullmatch(rf"/api/capture-rooms/({JOB_ID})/(join|ready|start|stop|query|enroll|publish|release|close|upload|preview)", route.path)
        if room:
            self.capture_room_post(*room.groups(), route.query)
            return
        if route.path == "/api/translate":
            try:
                self.json(self.server.translator.translate(self.read_json(32768).get("words")))
            except TranslationError as error:
                self.json({"error": str(error)}, error.status)
            except (ValueError, socket.timeout) as error:
                self.json({"error": "Send a small JSON object containing a words array."}, 422)
            except Exception:
                # Provider failures must not leak credentials or input words to logs.
                self.json({"error": "Sentence generation failed. Your words are preserved; retry."}, 502)
            return
        if route.path == "/api/live":
            self.mutation(lambda data: self.server.live.start(data.get("pause_seconds", 1.2), data.get("auto_split", True),
                data.get("backend"), data.get("pause_tolerance", DEFAULT_PAUSE_TOLERANCE), data.get("manual_capture", False)))
            return
        control = re.fullmatch(rf"/api/live/({JOB_ID})/control", route.path)
        if control:
            self.mutation(lambda data: self.server.live.control(control.group(1), data.get("action"), data.get("box")))
            return
        frame = re.fullmatch(rf"/api/live/({JOB_ID})/frames", route.path)
        if frame:
            self.live_frame(frame.group(1), route.query)
            return
        publish = re.fullmatch(rf"/api/enrollments/({JOB_ID})/publish", route.path)
        if publish:
            def action(data):
                if data.get("approved") is not True:
                    raise ClipError("Confirm that you reviewed the video and word label before publishing.")
                query_id = publish.group(1)
                job = self.server.jobs.get(query_id)
                if job is None:
                    raise ClipError("Enrollment not found or expired. Process the video again.")
                return self.server.jobs.processor.application_gallery.publish(
                    self.server.jobs.root / query_id, job, data.get("expected_version"), data.get("replace_id"))
            self.mutation(action)
            return
        if route.path not in ("/api/queries", "/api/enrollments"):
            self.json({"error": "Not found."}, 404)
            return
        kind, label = "query", None
        parameters = parse_qs(route.query)
        backend = parameters.get("backend", [None])[0]
        if backend is not None:
            try:
                backend = self.server.jobs.processor.query_backend(backend)
            except (ClipError, AttributeError):
                self.json({"error": "That matching library is unavailable on this server."}, 422)
                return
        if route.path == "/api/enrollments":
            try:
                label = self.server.jobs.processor.application_gallery.label(parameters.get("label", [""])[0])
                kind = "enrollment"
            except ClipError as error:
                self.json({"error": str(error)}, 422)
                return
        query_id = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_UPLOAD:
            self.json({"error": "Choose a nonempty video smaller than 50 MiB."}, 413)
            return
        if not self.headers.get("Content-Type", "").split(";")[0].startswith("video/"):
            self.json({"error": "Upload a video file."}, 415)
            return
        try:
            query_id, directory = self.server.jobs.reserve(kind, label)
            if kind == "query" and backend is not None:
                self.server.jobs.update(query_id, backend=backend)
            if kind == "enrollment" and parameters.get("camera_recording") == ["1"]:
                self.server.jobs.update(query_id, camera_recording=True)
            with (directory / "upload.video").open("wb") as handle:
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        raise ClipError("Upload was interrupted. Choose the video and retry.")
                    handle.write(chunk)
                    remaining -= len(chunk)
            self.server.jobs.submit(query_id)
        except BusyError as error:
            self.json({"error": str(error)}, 429)
            return
        except (ClipError, socket.timeout) as error:
            if query_id:
                self.server.jobs.abandon(query_id)
            self.json({"error": str(error) or "Upload timed out. Retry."}, 400)
            return
        endpoint = "enrollments" if kind == "enrollment" else "queries"
        self.json({"id": query_id, "kind": kind, "status": "queued", "status_url": f"/api/{endpoint}/{query_id}"}, 202)

    def capture_response(self, action):
        try:
            self.json(action())
        except GalleryConflict as error:
            self.json({"error": str(error)}, 409)
        except InferenceBusy as error:
            self.json({"error": str(error)}, 429)
        except (ValueError, TimeoutError) as error:
            self.json({"error": str(error)}, 422)
        except Exception:
            logging.exception("Capture room request failed")
            self.json({"error": "Capture room request failed. Try again."}, 500)

    def capture_room_get(self, room_id, archive):
        token = self.headers.get("X-Capture-Token")
        rooms = self.server.capture_rooms
        if not archive:
            self.capture_response(lambda: rooms.status(room_id, token))
            return
        with tempfile.NamedTemporaryFile(suffix=".zip") as output:
            try:
                take_id = rooms.archive(room_id, token, output.name)
                self.file(Path(output.name), "application/zip", f"vsl-take-{take_id}.zip")
            except ClipError as error:
                self.json({"error": str(error)}, 422)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except OSError:
                logging.exception("Capture archive export failed")
                self.json({"error": "Could not export this take."}, 500)

    def capture_preview_get(self, room_id, camera):
        try:
            after = self.headers.get("X-Preview-After")
            frame = self.server.capture_rooms.read_preview(
                room_id, self.headers.get("X-Capture-Token"), camera, int(after) if after is not None else None)
        except ValueError as error:
            self.json({"error": str(error)}, 422)
            return
        if frame is None:
            self.send_response(204)
            self.end_headers()
            return
        sequence, image = frame
        self.send_response(200)
        try:
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(image)))
            self.send_header("X-Preview-Id", str(sequence))
            self.end_headers()
            self.wfile.write(image)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def capture_room_post(self, room_id, action, query):
        rooms = self.server.capture_rooms
        token = self.headers.get("X-Capture-Token")
        if action == "join":
            self.capture_response(lambda: rooms.join(room_id, self.read_json().get("role")))
            return
        if action == "preview":
            def preview():
                length = int(self.headers.get("Content-Length", "0"))
                if self.headers.get("Content-Type") != "image/jpeg" or not 4 <= length <= MAX_PREVIEW_BYTES:
                    raise ClipError("Send a JPEG preview up to 64 KiB.")
                image = self.rfile.read(length)
                if len(image) != length:
                    raise ClipError("Preview upload was interrupted.")
                return rooms.publish_preview(room_id, token, image)
            self.capture_response(preview)
            return
        if action != "upload":
            self.capture_response(lambda: rooms.control(room_id, action, token, self.read_json()))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_UPLOAD:
            self.json({"error": "Upload a clip up to 50 MiB."}, 413)
            return
        values = parse_qs(query)
        def receive(output):
            remaining = length
            while remaining:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    raise ClipError("Upload interrupted. Retry the saved clip.")
                output.write(chunk)
                remaining -= len(chunk)

        def upload():
            mime = self.headers.get("Content-Type", "").split(";", 1)[0]
            timing = {key: float(values.get(key, ["nan"])[0]) for key in ("start_ms", "stop_ms", "rtt_ms")}
            return rooms.upload(room_id, token, values.get("take", [""])[0], mime, timing, receive,
                                values.get("view", [None])[0])

        self.capture_response(upload)

    def read_json(self, maximum=8192):
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= maximum or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise ClipError("Send a small JSON request.")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ClipError("Send a JSON object.")
        return data

    def mutation(self, action):
        try:
            self.json(action(self.read_json()))
        except GalleryConflict as error:
            self.json({"error": str(error)}, 409)
        except InferenceBusy as error:
            self.json({"error": str(error)}, 429)
        except (ValueError, ClipError) as error:
            self.json({"error": str(error)}, 422)
        except Exception:
            logging.exception("Template update failed")
            self.json({"error": "Could not save this template update. Retry or check the server log."}, 500)

    def do_DELETE(self):
        phone = re.fullmatch(rf"/api/phone-cameras/({JOB_ID})", urlsplit(self.path).path)
        if phone:
            self.capture_response(lambda: self.server.phone_cameras.close(phone.group(1), self.headers.get("X-Phone-Token")))
            return
        live = re.fullmatch(rf"/api/live/({JOB_ID})", urlsplit(self.path).path)
        if live:
            self.json(self.server.live.stop(live.group(1)))
            return
        match = re.fullmatch(rf"/api/templates/({JOB_ID})", urlsplit(self.path).path)
        if match is None:
            self.json({"error": "Not found."}, 404)
            return
        self.mutation(lambda data: self.server.jobs.processor.application_gallery.remove(
            match.group(1), data.get("expected_version")))

    def live_frame(self, session_id, query):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_FRAME_BYTES:
                self.json({"error": "Live frame must be a nonempty JPEG below 512 KiB."}, 413)
                return
            if self.headers.get("Content-Type", "").split(";")[0] != "image/jpeg":
                self.json({"error": "Send a JPEG live frame."}, 415)
                return
            timestamp = float(parse_qs(query).get("t", [""])[0])
            body = self.rfile.read(length)
            if len(body) != length:
                raise ClipError("Live frame upload was interrupted.")
            self.json(self.server.live.frame(session_id, timestamp, body))
        except InferenceBusy as error:
            self.json({"error": str(error)}, 429)
        except (ValueError, ClipError) as error:
            self.json({"error": str(error)}, 422)
        except Exception:
            logging.exception("Live frame failed")
            self.json({"error": "Live extraction failed. Stop and start the camera again."}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--llm", choices=["local", "env", "off"],
                        help="Sentence model: managed CPU Qwen3-1.7B (default when its files are installed), VSL_LLM_* API configuration, or disabled")
    parser.add_argument("--live-fps", type=float, help="Live sampling cap, 1–30; defaults: CUDA reuse 18 / baseline 12, CPU 12.5")
    parser.add_argument("--live-detection-interval", type=int, choices=[1, 3], default=3, help="Live-only detector cadence; 1 reproduces the baseline")
    parser.add_argument("--disable-live-motion-guard", action="store_true", help="Reproduce the original third-frame policy for comparison")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--method", choices=["weighted", "learned"], help="Default: frozen bundle primary method")
    parser.add_argument("--backend", choices=["projected", "native"], default="projected", help="Default: newer projected-3D backend; native keeps the previous matcher available")
    parser.add_argument("--projected-artifacts", type=Path, help="Deployment created by build_projected.py")
    parser.add_argument("--projected-views", type=Path, help="Prepared view directory created by build_projected_views.py")
    parser.add_argument("--runs", type=Path, default=WEB / "runs")
    parser.add_argument("--takes", type=Path, default=WEB / "data/takes", help="Persistent three-camera recordings")
    parser.add_argument("--gallery", type=Path, default=WEB / "data/gallery", help="Persistent application templates, separate from research data")
    args = parser.parse_args()
    if args.llm is None:
        from local_qwen import MODEL
        args.llm = "local" if MODEL.exists() else "off"
        if args.llm == "off":
            print("Sentence model not installed (web/.local-llm); running without sentence generation.", flush=True)
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.live_fps is not None and not 1 <= args.live_fps <= 30:
        parser.error("--live-fps must be between 1 and 30")
    logging.basicConfig(level=logging.INFO)
    local = processor = jobs = server = None
    def stop(signum, frame):
        raise KeyboardInterrupt
    previous_term = signal.signal(signal.SIGTERM, stop)
    try:
        if args.llm == "local":
            print("Preparing local Qwen3-1.7B: CPU, 2 threads, thinking disabled…", flush=True)
            local = LocalQwen()
            translator = local.start()
        else:
            translator = Translator() if args.llm == "env" else Translator(LLMConfig())
        print(f"Loading pose models and frozen gallery on {args.device}…", flush=True)
        processor = VideoProcessor(args.bundle or default_bundle(), args.device, args.threads, args.method, args.checkpoints, args.gallery, args.live_fps,
                               live_detection_interval=args.live_detection_interval, live_motion_guard=not args.disable_live_motion_guard,
                               backend=args.backend, projected_artifacts=args.projected_artifacts, projected_views=args.projected_views)
        if processor.projected is not None:
            print("Loading precomputed frontal 3D reference view before accepting queries…", flush=True)
            started = time.perf_counter()
            processor.projected.gallery(0., frozenset())
            processor.projected.frontal_warmup_seconds = time.perf_counter() - started
        jobs = Jobs(processor, args.runs)
        server = Server((args.host, args.port), jobs, translator, args.takes)
        print(f"Ready: http://{args.host}:{args.port} ({processor.health()['labels']} words)", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    except ValueError as error:
        parser.error(str(error))
    finally:
        try:
            if server is not None:
                server.server_close()
            if jobs is not None:
                jobs.close()
            if processor is not None:
                processor.application_gallery.close()
                if processor.projected is not None:
                    processor.projected.close()
        finally:
            if local is not None:
                local.close()
            signal.signal(signal.SIGTERM, previous_term)


if __name__ == "__main__":
    main()
