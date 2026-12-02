"""Video-to-native-observation adapter for the frozen retrieval service."""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from retrieval_core.service import Recognizer, file_hash
from retrieval_core.observations import observation_masks, extract_features
from signlib.reconstruct.smooth import SmoothConfig, smooth_tracks

CHECKPOINTS = {
    "yolox_m_8xb8-300e_humanart-c2c7a14a.onnx": "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
    "rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx": "bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054",
}
MAX_SECONDS = 12
MAX_FRAMES = 720
MAX_UPLOAD = 50 * 1024 * 1024
MANUAL_STOP_TRIM_SECONDS = 1.
# Starter cutoffs use development scores. They are not calibrated for unknown signs.
MATCH_DISTANCE_LIMITS = {"projected": 5.0, "learned": 80.0, "weighted": 5.0}


def match_outcome(result, ranking):
    metric = result["method"] if result["backend"] == "native" else result["backend"]
    limit = MATCH_DISTANCE_LIMITS[metric]
    return {"match_accepted": float(ranking[0]["distance"]) <= limit, "match_distance_limit": limit}


class ClipError(ValueError):
    """A clip error safe to display to the user."""


class InferenceBusy(ClipError):
    """No live frame is queued while the shared pose model is in use."""


def default_bundle() -> Path:
    """The full 2D library from research data if present, otherwise the 20-word sample in web/data/native-2d."""
    current = ROOT / "research/data/work/retrieval_fix_v1/current.json"
    if current.exists():
        return ROOT / json.loads(current.read_text())["out"] / "bundle.json"
    return ROOT / "web/data/native-2d/bundle.json"


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def probe_clip(source: Path, *, max_seconds=MAX_SECONDS) -> dict:
    try:
        result = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height:frame=best_effort_timestamp_time", "-of", "json", str(source),
        ], capture_output=True, timeout=30, check=True)
        data = json.loads(result.stdout)
        stream = data["streams"][0]
        times = np.array([float(frame["best_effort_timestamp_time"]) for frame in data["frames"]])
    except (subprocess.SubprocessError, KeyError, IndexError, ValueError) as error:
        raise ClipError("Could not read this video. Try an MP4, MOV or WebM clip.") from error
    if not 8 <= len(times) <= MAX_FRAMES:
        raise ClipError(f"Use one complete sign: at least 8 frames and at most {MAX_FRAMES} frames.")
    if not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ClipError("Video timestamps are invalid. Re-record or export the video again.")
    times -= times[0]
    duration = float(times[-1] + np.median(np.diff(times)))
    if not .5 <= duration <= max_seconds + .05:
        raise ClipError(f"Keep the video between 0.5 and {max_seconds:g} seconds, with one complete sign.")
    if min(stream["width"], stream["height"]) < 64 or stream["width"] * stream["height"] > 3840 * 2160:
        raise ClipError("Use a video between 64 pixels and 4K resolution.")
    return {"timestamps": times, "duration": duration, "frames": len(times),
            "width": stream["width"], "height": stream["height"]}


def encode_preview(source, output, *, duration=None):
    limit = [] if duration is None else ["-t", f"{duration:.6f}"]
    try:
        subprocess.run([
            "ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source),
            "-map", "0:v:0", "-an", "-vf", "scale=w='trunc(min(1280,iw)/2)*2':h=-2,setsar=1,setpts=PTS-STARTPTS",
            *limit, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-fps_mode", "vfr", "-movflags", "+faststart", str(output),
        ], check=True, capture_output=True, timeout=60)
    except subprocess.SubprocessError as error:
        raise ClipError("Could not prepare video playback. Try exporting the video as MP4.") from error


def trim_camera_recording(source):
    # Allow a little recorder timer drift while keeping at most 12 seconds of the sign.
    original = probe_clip(source, max_seconds=MAX_SECONDS + MANUAL_STOP_TRIM_SECONDS + .5)
    duration = min(MAX_SECONDS, original["duration"] - MANUAL_STOP_TRIM_SECONDS)
    if duration < .5 or np.count_nonzero(original["timestamps"] < duration) < 8:
        raise ClipError("Recording is too short after trimming the final second. Record the sign again and hold for one second before stopping.")
    trimmed = source.with_name("trimmed.mp4")
    try:
        encode_preview(source, trimmed, duration=duration)
        info = probe_clip(trimmed)
        trimmed.replace(source)
        return info
    finally:
        trimmed.unlink(missing_ok=True)


def prepare_capture_recording(source, output, *, fps=None):
    """Trim both room-capture buffers into a separate processing video."""
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve():
        raise ClipError('Keep the original capture separate from its processing copy.')
    original = probe_clip(source)
    end = original['duration'] - 1.
    retained = (original['timestamps'] >= 1.) & (original['timestamps'] < end)
    if end - 1. < .5 or np.count_nonzero(retained) < 8:
        raise ClipError('Capture is too short after trimming one second from each end. Record at least 2.5 seconds, including a one-second hold at both ends.')
    filters = f'setpts=PTS-STARTPTS,trim=start=1:end={end:.9f},setpts=PTS-STARTPTS'
    if fps is not None:
        filters += f',fps={fps}'
    temporary = output.with_name(output.stem + '.partial.mp4')
    try:
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-threads', '1', '-i', str(source),
            '-map', '0:v:0', '-an', '-vf', filters, '-c:v', 'libx264', '-threads', '1',
            '-filter_threads', '1', '-preset', 'veryfast', '-crf', '0', '-pix_fmt', 'yuv420p',
            '-fps_mode', 'vfr', '-movflags', '+faststart', str(temporary)],
            check=True, capture_output=True, timeout=90)
        info = probe_clip(temporary)
        temporary.replace(output)
        return info
    except (OSError, subprocess.SubprocessError) as error:
        raise ClipError('Could not trim the capture. Your original recording is preserved; retry processing.') from error
    finally:
        temporary.unlink(missing_ok=True)


def smooth_live_points(native, config):
    """Run timestamp-aware Kalman/RTS on continuous, trusted image landmarks."""
    scores, times, wh = native["score"], native["timestamps"], native["wh"]
    points, valid, _, details = observation_masks(native["kp"], scores, wh, config)
    shoulder_frames = valid[:, 5] & valid[:, 6]
    if not shoulder_frames.any():
        return native, 0

    joints = np.r_[0:13, 91:133]  # Body anchors, arms and hands used by the matchers.
    points, valid = points[:, joints], valid[:, joints]
    points[~valid] = np.nan
    scale = np.median(scores[shoulder_frames, 5:7])
    weight = np.clip(np.where(valid, scores[:, joints], scale) / scale, 0.01, 1.)
    covariance = (4. / weight)[..., None, None] * np.eye(2)
    spacing = np.diff(times)
    indices = np.r_[0, np.cumsum(1 + (spacing > 1.5 * np.median(spacing)))]
    smoothed, _ = smooth_tracks(points, covariance, times, indices, details["shoulder_width"],
                                noise=10., config=SmoothConfig(max_missing_frames=0))
    smoothed = smoothed.astype(native["kp"].dtype)
    inside = valid & (smoothed >= 0).all(-1) & (smoothed < wh).all(-1)
    kp = native["kp"].copy()
    frame, joint = np.nonzero(inside)
    kp[frame, joints[joint]] = smoothed[frame, joint]
    changed = int(np.any(kp[frame, joints[joint]] != native["kp"][frame, joints[joint]], axis=-1).sum())
    return dict(native, kp=kp), changed


class VideoProcessor:
    """One long-lived pose model and gallery, used by a single job worker."""

    def __init__(self, bundle: Path, device="cpu", threads=4, method=None, checkpoints=None, gallery=None, live_fps=None, warmup=True, live_detection_interval=3, live_motion_guard=True, backend="native", projected_artifacts=None, projected_views=None):
        import onnxruntime as ort
        from rtmlib import Wholebody
        from live_detection import DetectionConfig

        if live_detection_interval not in (1, 3):
            raise ValueError("Live detection interval must be 1 or 3.")
        self.live_detection_config = DetectionConfig(interval=live_detection_interval, motion_guard=live_motion_guard)

        default_fps = (18 if live_detection_interval == 3 else 12) if device == "cuda" else 12.5
        self.live_fps = float(live_fps if live_fps is not None else default_fps)
        if not math.isfinite(self.live_fps) or not 1 <= self.live_fps <= 30:
            raise ValueError("Live FPS cap must be between 1 and 30.")
        self.inference_config = {"runtime": "onnxruntime", "version": ort.__version__,
                                 "device": device, "use_tf32": False, "precision": "float32"}

        bundled = Path(__file__).parent / "data/checkpoints"
        directory = Path(checkpoints) if checkpoints else bundled if bundled.is_dir() else Path.home() / ".cache/rtmlib/hub/checkpoints"
        paths = [directory / name for name in CHECKPOINTS]
        for path in paths:
            if not path.is_file() or file_hash(path) != CHECKPOINTS[path.name]:
                raise ValueError(f"Missing or incompatible gallery pose checkpoint: {path}")
        if device == "cuda":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise ValueError("CUDA is unavailable; start with --device cpu.")
        # rtmlib does not expose SessionOptions. Patch only during construction,
        # before HTTP startup; restore the original constructor immediately.
        constructor = ort.InferenceSession

        def session(*args, **kwargs):
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            kwargs["sess_options"] = options
            if device == "cuda":
                kwargs["providers"] = [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
            return constructor(*args, **kwargs)

        cv2.setNumThreads(1)
        with patch.object(ort, "InferenceSession", session):
            self.pose = Wholebody(det=str(paths[0]), pose=str(paths[1]),
                                  det_input_size=(640, 640), pose_input_size=(288, 384),
                                  backend="onnxruntime", device=device, to_openpose=False)
        if device == "cuda" and any(model.session.get_providers()[0] != "CUDAExecutionProvider"
                                    for model in (self.pose.det_model, self.pose.pose_model)):
            raise ValueError("Pose models did not initialize on CUDA; use --device cpu.")
        if device == "cuda" and warmup:
            # Pay kernel loading/cuDNN selection before accepting live frames.
            # Synthetic warmup produces no saved observations or query inputs.
            image = np.zeros((384, 288, 3), np.uint8)
            for _ in range(3):
                self.pose.det_model(image)
                self.pose.pose_model(image, bboxes=np.array([[0, 0, 288, 384]], np.float32))
        self.recognizer = Recognizer(bundle, threads)
        self.method = method or self.recognizer.bundle["primary_method"]
        if self.method not in ("weighted", "learned"):
            raise ValueError("Method must be weighted or learned.")
        self.device = device
        self.inference_lock = threading.Lock()
        from gallery import EnrollmentGallery
        self.application_gallery = EnrollmentGallery(gallery or Path(__file__).parent / "data/gallery", self.recognizer)
        self.backend = backend
        self.projected = None
        if backend == "projected":
            from projected import DEFAULT_ARTIFACTS
            from projected_views import PrecomputedProjectedRecognizer
            self.projected = PrecomputedProjectedRecognizer(projected_artifacts or DEFAULT_ARTIFACTS, threads,
                                                           views_directory=projected_views,
                                                           gallery_directory=self.application_gallery.root / 'projected')
        elif backend != "native":
            raise ValueError("Backend must be native or projected.")
        from reconstruction_enrollment import ReconstructionEnrollment
        self.reconstruction = ReconstructionEnrollment(self, directory)

    def query_backend(self, backend=None):
        backend = backend or getattr(self, "backend", "native")
        if backend not in ("native", "projected") or (backend == "projected" and getattr(self, "projected", None) is None):
            raise ClipError("That matching library is unavailable on this server.")
        return backend

    def recognize(self, native, backend=None, topk=5):
        backend = self.query_backend(backend)
        if backend == "projected":
            return self.projected.recognize(native, topk, score_guard=True)
        result = self.application_gallery.recognize(native, self.method, topk)
        return dict(result, method=self.method, backend="native")

    def health(self):
        saved = self.application_gallery.status()
        labels = set(self.recognizer.labels) | {row["label"] for row in saved["templates"]}
        projected = getattr(self, "projected", None)
        is_projected = getattr(self, "backend", "native") == "projected"
        return {"status": "ready", "labels": len(projected.labels) if is_projected else len(labels),
                "templates": len(projected.records) if is_projected else len(self.recognizer.templates) + len(saved["templates"]),
                "method": "projected" if is_projected else self.method,
                "backend": getattr(self, "backend", "native"),
                "available_backends": ["projected", "native"] if projected else ["native"],
                "precomputed_views": ({"count": len(projected.view_store.manifest["views"]),
                    "manifest_sha256": projected.view_store.manifest_sha256,
                    "bytes": projected.view_store.manifest["bytes"]} if projected else None),
                "libraries": {"native": {"labels": len(labels), "templates": len(self.recognizer.templates) + len(saved["templates"])},
                              **({"projected": {"labels": len(projected.labels), "templates": len(projected.records)}} if projected else {})},
                "run_id": projected.run_id if is_projected else self.recognizer.bundle["run_id"], "device": self.device,
                "inference": self.inference_config,
                "application_gallery_version": saved["version"],
                "projected_application_gallery": projected.application_gallery.status() if projected else None,
                "reconstruction_available": self.reconstruction.available(),
                "live": {"max_frame_bytes": 524288, "target_fps": self.live_fps, "pause_seconds": 1.2,
                         "detection": self.live_detection_config.__dict__},
                "max_upload_bytes": MAX_UPLOAD, "max_seconds": MAX_SECONDS}

    def extract_image(self, image, wait=True, tracking=None, capture_timestamp=None):
        if not self.inference_lock.acquire(blocking=wait):
            raise InferenceBusy("Pose model is busy. Send a fresh frame shortly.")
        try:
            kp = np.full((133, 2), np.nan, np.float32)
            score = np.zeros(133, np.float32)
            now = time.monotonic()
            wh = (image.shape[1], image.shape[0])
            reason = "every_frame" if tracking is None else tracking.reason(wh, capture_timestamp, now)
            def detect(update_cache=True):
                boxes = self.pose.det_model(image)
                if tracking is not None:
                    boxes = tracking.select_boxes(boxes, wh, update=update_cache)
                elif len(boxes) > 1:
                    raise ClipError("More than one person is visible. Keep only the signer in frame.")
                if tracking is not None and (update_cache or not len(boxes)):
                    if len(boxes): tracking.detected(boxes, wh, capture_timestamp, now)
                    else: tracking.clear("no_person")
                return boxes
            def estimate(boxes):
                if len(boxes):
                    points, reliability = self.pose.pose_model(image, bboxes=boxes)
                    if len(points): return points[0], reliability[0]
                return np.full((133, 2), np.nan, np.float32), np.zeros(133, np.float32)
            boxes = detect() if reason else tracking.boxes
            kp, score = estimate(boxes)
            attempted_reuse, pose_passes = reason is None, int(bool(len(boxes)))
            rejected_tips = []
            probe_box = None
            kept_primary = False
            if tracking is not None:
                quality, counts, roots = (tracking.quality(kp, score, wh, self.recognizer.config)
                                         if len(boxes) else ("no_person", None, None))
                if reason is None and quality:
                    cached_kp, cached_score = kp, score
                    primary_boxes = boxes
                    probe_only = quality == "fast_uncertain_hand"
                    reason = "probe_fast_uncertain_hand" if probe_only else "retry_" + quality
                    boxes = detect(update_cache=not probe_only)
                    kp, score = estimate(boxes)
                    pose_passes += int(bool(len(boxes)))
                    if len(boxes) and probe_only:
                        probe_box = boxes[0, :4].tolist()
                        if tracking.probe_quality(boxes, kp, score, wh, self.recognizer.config) is None:
                            score, rejected_tips = tracking.gate_crop_disagreement(cached_kp, cached_score, kp, score)
                            kp, boxes = cached_kp, primary_boxes
                            kept_primary = True
                        else:
                            # A missing/unsafe fresh track remains a safety failure,
                            # even if the earlier cached pose looked plausible.
                            tracking.detected(boxes, wh, capture_timestamp, now)
                    quality, counts, roots = (tracking.quality(kp, score, wh, self.recognizer.config, check_motion=not kept_primary)
                                             if len(boxes) else ("no_person", None, None))
                if quality:
                    tracking.clear(quality)
                else:
                    tracking.accept(counts, roots)
                tracking.details = {"detected": reason is not None, "reason": reason or "reuse",
                                    "attempted_reuse": attempted_reuse, "pose_passes": pose_passes,
                                    "quality_refresh": quality,
                                    "rejected_crop_tips": rejected_tips,
                                    "probe_box": probe_box,
                                    "probe_kept_primary": kept_primary if probe_box is not None else None,
                                    "box": boxes[0, :4].tolist() if len(boxes) else None,
                                    "people_count": len(tracking.people), "signer_lost": tracking.signer_lost}
            return kp, score, len(boxes)
        except Exception as error:
            if tracking is not None:
                failure = "multiple_people" if isinstance(error, ClipError) else "inference_error"
                tracking.clear(failure)
                tracking.details = {"detected": isinstance(error, ClipError), "reason": failure,
                                    "attempted_reuse": False, "pose_passes": 0,
                                    "quality_refresh": failure, "box": None}
            raise
        finally:
            self.inference_lock.release()

    def process_live(self, directory, progress):
        started = time.monotonic()
        with np.load(directory / "native.npz", allow_pickle=False) as arrays:
            native = {key: arrays[key] for key in ("kp", "score", "timestamps", "wh")}
            metadata = json.loads(str(arrays["metadata_json"]))
        from capture_preview import make_preview
        progress(stage='preview', message='Preparing captured video and skeleton', completed=0, total=0)
        preview_started = time.monotonic()
        preview_warning = None
        try:
            preview_available = make_preview(directory, native, self.recognizer.config)
        except ClipError as error:
            preview_available, preview_warning = False, str(error)
        preview_seconds = time.monotonic() - preview_started
        progress(stage="matching", message="Matching the completed live sign", completed=0, total=0)
        result = self.recognize(native, metadata.get("query_backend"), topk=5)
        if result["status"] != "ranked":
            raise ClipError("Live segment had too few reliable observations. Sign more slowly, keep hands visible, or use video upload.")
        method = result["method"]
        ranking = result["ranking"][method]
        if len(ranking) != 5 or not all(np.isfinite(row["distance"]) for row in ranking):
            raise ClipError("Live segment did not produce five usable matches. Try again.")
        comparison = self.postprocess_sign(directory, native, result, ranking, progress, pad_to_even=True)
        outcome = match_outcome(result, ranking)
        return {"ranking": ranking, **outcome, "method": method, "backend": result["backend"], "model_run_id": result["run_id"],
                "gallery_labels": result["gallery_labels"], "gallery_templates": result["gallery_templates"],
                "application_gallery_version": result["application_gallery_version"],
                "frames": len(native["timestamps"]), "duration": float(native["timestamps"][-1]),
                "quality": result["quality"], "live_segment": metadata, "postprocessing": comparison,
                "preview_available": preview_available, "preview_warning": preview_warning,
                "timing": {"extraction": metadata["extraction_seconds"], "matching": result["seconds"],
                           "preview": preview_seconds, "total": time.monotonic() - started},
                "matcher_latency": result.get("latency", {}),
                "view_manifest_sha256": result.get("view_manifest_sha256"),
                "score_policy": result.get("score_policy"),
                "notice": ("Unconfirmed live candidate. Review or correct the word sequence."
                           if outcome["match_accepted"] else "No sign found.")}

    def postprocess_sign(self, directory, native, baseline, ranking, progress, *, pad_to_even=False):
        progress(stage="postprocessing", message="Comparing DTW matches after 2D Kalman/RTS smoothing", completed=0, total=0)
        started = time.monotonic()
        comparison = self.compare_smoothing(native, baseline, ranking, directory / "pose-smoothed.json", pad_to_even)
        return dict(comparison, method="kalman_rts_2d", seconds=time.monotonic() - started)

    def compare_smoothing(self, native, baseline, ranking, pose_path, pad_to_even):
        from capture_preview import save_pose_preview
        try:
            smoothed, changed = smooth_live_points(native, self.recognizer.config)
            try:
                save_pose_preview(pose_path, smoothed, self.recognizer.config, pad_to_even=pad_to_even)
            except OSError:
                logging.exception("Could not save the smoothed skeleton preview")
            if not changed:
                return {"ranking": ranking, "changed_landmarks": changed}
            result = self.recognize(smoothed, baseline["backend"], topk=5)
            if result["status"] == "ranked":
                if result["application_gallery_version"] != baseline["application_gallery_version"]:
                    return {"message": "The reference library changed during matching. Submit the sign again to compare."}
                comparison = result["ranking"][baseline["method"]]
                if len(comparison) == 5 and all(np.isfinite(row["distance"]) for row in comparison):
                    return {"ranking": comparison, "changed_landmarks": changed}
            return {"message": "The smoothed capture did not produce five usable matches."}
        except Exception:
            logging.exception("Landmark smoothing comparison failed")
            return {"message": "The smoothing comparison could not finish."}

    def process(self, source: Path, directory: Path, progress, purpose="query", backend=None, *,
                postprocess=True, camera_recording=False) -> dict:
        from capture_preview import save_pose_preview

        started = time.monotonic()
        progress(stage="validating", message="Checking video", completed=0, total=0)
        info = trim_camera_recording(source) if camera_recording else probe_clip(source)
        capture = cv2.VideoCapture(str(source))
        kp = np.full((info["frames"], 133, 2), np.nan, np.float32)
        scores = np.zeros((info["frames"], 133), np.float32)
        people = np.zeros(info["frames"], np.int32)
        size = None
        extraction_started = time.monotonic()
        try:
            for index in range(info["frames"]):
                ok, image = capture.read()
                if not ok:
                    raise ClipError("Video could not be decoded completely. Try exporting it again.")
                current_size = (image.shape[1], image.shape[0])
                if size is not None and size != current_size:
                    raise ClipError("Video resolution changes during the clip. Export it at a fixed resolution.")
                size = current_size
                kp[index], scores[index], people[index] = self.extract_image(image)
                progress(stage="extracting", message="Extracting body and hand landmarks",
                         completed=index + 1, total=info["frames"])
            if capture.read()[0]:
                raise ClipError("Decoded frames do not match video timestamps. Export the video again.")
        finally:
            capture.release()
        extraction_seconds = time.monotonic() - extraction_started
        native = dict(kp=kp, score=scores, timestamps=info["timestamps"], wh=np.array(size, np.int32))
        np.savez_compressed(directory / "native.npz", **native, person_count=people,
                            metadata_json=json.dumps({"source_sha256": file_hash(source), "models": CHECKPOINTS,
                                                      "inference": self.inference_config}))
        if purpose == "enrollment":
            try:
                features, quality, _ = extract_features(native, self.recognizer.config)
            except ValueError as error:
                raise ClipError("Not enough usable body and hand motion. Keep shoulders and both hands visible, then sign once.") from error
            progress(stage="encoding", message="Encoding the labeled sign", completed=0, total=0)
            np.savez_compressed(directory / "features.npz", features=features["features"], mask=features["mask"],
                metadata_json=json.dumps({"config_id": self.recognizer.config.identity(),
                    "native_sha256": file_hash(directory / "native.npz"), "source_sha256": file_hash(source)}))
            result = {"quality": quality, "run_id": self.recognizer.bundle["run_id"], "seconds": 0.}
        else:
            progress(stage="matching", message="Finding the five closest words", completed=0, total=0)
            result = self.recognize(native, backend, topk=5)
            if result["status"] != "ranked":
                raise ClipError("Not enough usable observations. Try a clearer recording.")
            ranking = result["ranking"][result["method"]]
            if len(ranking) != 5 or not all(np.isfinite(row["distance"]) for row in ranking):
                raise ClipError("The query did not produce five usable matches. Try a clearer recording.")
            if postprocess:
                comparison = self.postprocess_sign(directory, native, result, ranking, progress)
        progress(stage="preview", message="Preparing video and skeleton preview", completed=0, total=0)
        save_pose_preview(directory / "pose.json", native, self.recognizer.config)
        preview = directory / "preview.mp4"
        if camera_recording:
            shutil.copyfile(source, preview)
        else:
            encode_preview(source, preview)
        common = {"method": result.get("method", self.method), "backend": result.get("backend", "native"),
                "model_run_id": result["run_id"],
                "frames": info["frames"], "duration": info["duration"], "quality": result["quality"],
                "timing": {"extraction": extraction_seconds, "matching": result["seconds"],
                           "total": time.monotonic() - started}}
        if purpose == "enrollment":
            coverage = result["quality"].get("block_coverage", [])
            common["warnings"] = []
            if coverage and coverage[1] < .5:
                common["warnings"].append("Many hand details were unavailable. Inspect both hands in the skeleton preview before publishing.")
            common["notice"] = "Processing passed. Review the sign, label and visible landmarks; this check does not verify the word's meaning or recognition accuracy."
        else:
            common.update(ranking=ranking, gallery_labels=result["gallery_labels"], gallery_templates=result["gallery_templates"],
                          application_gallery_version=result["application_gallery_version"],
                          matcher_latency=result.get("latency", {}),
                          view_manifest_sha256=result.get("view_manifest_sha256"),
                          score_policy=result.get("score_policy"),
                          **match_outcome(result, ranking))
            common["notice"] = ("Nearest matches from the known vocabulary. Distance is not confidence."
                                if common["match_accepted"] else "No sign found.")
            if postprocess:
                common["postprocessing"] = comparison
        return common
