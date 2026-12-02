"""Persistent application enrollment, separate from frozen research galleries."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import threading
import time
import unicodedata
import uuid

import numpy as np

from processing import ClipError, atomic_json, file_hash
from retrieval_core.matcher import clean, pack_gallery
from retrieval_core.observations import extract_features

ASSETS = ("upload.video", "native.npz", "features.npz", "preview.mp4", "pose.json")


class GalleryConflict(ClipError):
    pass


def normalize_label(value):
    if not isinstance(value, str) or any(unicodedata.category(c).startswith("C") for c in value):
        raise ClipError("Enter a word label without control characters.")
    value = " ".join(unicodedata.normalize("NFC", value).split())
    if not value or len(value) > 100:
        raise ClipError("Enter a word label between 1 and 100 characters.")
    return value


class GalleryStore:
    """Versioned manifests and one writer for persistent application libraries."""
    def __init__(self, root, identity, read_only=False):
        self.root, self.identity = Path(root), identity
        self.read_only = read_only
        self.owner = None
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "templates").mkdir(exist_ok=True)
            (self.root / "versions").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        if not read_only:
            self.owner = (self.root / "writer.lock").open("a")
            try:
                fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.owner.close()
                raise ValueError("This application gallery is already open by another server. Use a different --gallery directory.")
        try:
            path = self.root / "manifest.json"
            manifest = json.loads(path.read_text()) if path.exists() else {
                "version": 0, "identity": self.identity, "entries": []}
            if manifest["identity"] != self.identity:
                raise ValueError("Application gallery was encoded with a different model/configuration. Use a compatible --bundle or a separate --gallery.")
            self.snapshot = self.build_snapshot(manifest)
        except Exception:
            self.close()
            raise

    def close(self):
        if self.owner is not None:
            self.owner.close()

    def use_version(self, version):
        if not self.read_only:
            raise ValueError("Historical versions can only be selected for read-only replay")
        manifest = json.loads((self.root / "versions" / f"{version:08d}.json").read_text())
        if manifest["identity"] != self.identity or manifest["version"] != version:
            raise ValueError("Historical gallery identity mismatch")
        self.snapshot = self.build_snapshot(manifest)

    @staticmethod
    def valid_id(value):
        return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)

    def check_version(self, expected):
        if self.read_only:
            raise ClipError("This gallery is open for read-only replay.")
        if isinstance(expected, bool) or not isinstance(expected, int) or expected != self.snapshot[0]["version"]:
            raise GalleryConflict("Saved templates changed. Review the current library, then try again.")

    def commit(self, entries):
        manifest = {"version": self.snapshot[0]["version"] + 1, "identity": self.identity,
                    "published_at": datetime.now(timezone.utc).isoformat(), "entries": entries}
        # Preserve snapshots left by an interruption before manifest publication.
        while (self.root / "versions" / f"{manifest['version']:08d}.json").exists():
            manifest["version"] += 1
        snapshot = self.build_snapshot(manifest)
        atomic_json(self.root / "versions" / f"{manifest['version']:08d}.json", manifest)
        atomic_json(self.root / "manifest.json", manifest)
        self.snapshot = snapshot
        return self.status()


class EnrollmentGallery(GalleryStore):
    def __init__(self, root, recognizer, read_only=False):
        self.recognizer = recognizer
        super().__init__(root, {"run_id": recognizer.bundle["run_id"],
                              "metric_sha256": recognizer.bundle["metric_sha256"],
                              "config_id": recognizer.config.identity()}, read_only)

    def label(self, value):
        label = normalize_label(value)
        key = label.casefold()
        for known in self.recognizer.labels:
            if normalize_label(known).casefold() == key:
                return known
        with self.lock:
            for entry in self.snapshot[0]["entries"]:
                if entry["label"].casefold() == key:
                    return entry["label"]
        return label

    def build_snapshot(self, manifest):
        features = []
        keys = set()
        for entry in manifest["entries"]:
            if entry["label"].casefold() in keys or not self.valid_id(entry["id"]):
                raise ValueError("Invalid or duplicate application template identity")
            if set(entry["hashes"]) != set(ASSETS):
                raise ValueError("Application template is missing required integrity records")
            keys.add(entry["label"].casefold())
            directory = self.root / "templates" / entry["id"]
            for filename, expected in entry["hashes"].items():
                if filename not in ASSETS or file_hash(directory / filename) != expected:
                    raise ValueError("Application template integrity check failed")
            with np.load(directory / "features.npz", allow_pickle=False) as arrays:
                features.append({key: arrays[key] for key in ("features", "mask")})
        packed = pack_gallery(features, self.recognizer.model) if features else None
        return copy.deepcopy(manifest), packed

    def status(self):
        with self.lock:
            manifest = self.snapshot[0]
            return {"version": manifest["version"], "templates": [
                {"id": row["id"], "label": row["label"], "published_at": row["published_at"],
                 "frames": row["frames"], "duration": row["duration"],
                 "preview_url": f"/api/templates/{row['id']}/preview.mp4"}
                for row in manifest["entries"]]}

    def asset(self, template_id, filename):
        with self.lock:
            if filename not in ("preview.mp4", "pose.json") or not any(
                    entry["id"] == template_id for entry in self.snapshot[0]["entries"]):
                return None
            return self.root / "templates" / template_id / filename

    def publish(self, directory, job, expected_version, replace_id=None):
        directory = Path(directory)
        if job.get("kind") != "enrollment" or job["status"] != "complete":
            raise ClipError("Process and review a labeled enrollment video before publishing.")
        with self.lock:
            self.check_version(expected_version)
            label = self.label(job["label"])
            existing = next((row for row in self.snapshot[0]["entries"] if row["label"].casefold() == label.casefold()), None)
            if existing and existing["job_id"] == job["id"]:
                return self.status()
            if (existing and replace_id != existing["id"]) or (not existing and replace_id is not None):
                raise GalleryConflict("This word already has a saved template, or it changed. Confirm replacement after reviewing the library.")
            if job["result"]["model_run_id"] != self.identity["run_id"]:
                raise ClipError("This video was processed with a different model. Process it again before publishing.")
            with np.load(directory / "features.npz", allow_pickle=False) as arrays:
                metadata = json.loads(str(arrays["metadata_json"]))
                clean({key: arrays[key] for key in ("features", "mask")})
            if (metadata["config_id"] != self.identity["config_id"] or
                    metadata["native_sha256"] != file_hash(directory / "native.npz") or
                    metadata["source_sha256"] != file_hash(directory / "upload.video")):
                raise ClipError("Enrollment source or configuration changed. Process the video again.")
            template_id = uuid.uuid4().hex
            destination = self.root / "templates" / template_id
            destination.mkdir()
            try:
                for filename in ASSETS:
                    shutil.copyfile(directory / filename, destination / filename)
                entry = {"id": template_id, "job_id": job["id"], "label": label,
                         "published_at": datetime.now(timezone.utc).isoformat(),
                         "frames": job["result"]["frames"], "duration": job["result"]["duration"],
                         "hashes": {filename: file_hash(destination / filename) for filename in ASSETS}}
                entries = [row for row in self.snapshot[0]["entries"] if row["label"].casefold() != label.casefold()]
                entries.append(entry)
                return self.commit(sorted(entries, key=lambda row: row["label"].casefold()))
            except Exception:
                # Keep any data already referenced by a successfully committed manifest.
                if not any(row["id"] == template_id for row in self.snapshot[0]["entries"]):
                    shutil.rmtree(destination, ignore_errors=True)
                raise

    def remove(self, template_id, expected_version):
        with self.lock:
            self.check_version(expected_version)
            entries = self.snapshot[0]["entries"]
            if not any(row["id"] == template_id for row in entries):
                raise GalleryConflict("This template was already removed or replaced. Refresh the library.")
            return self.commit([row for row in entries if row["id"] != template_id])

    def recognize(self, native, method, topk=5):
        started = time.monotonic()
        with self.lock:
            manifest, packed = self.snapshot
        result = self.recognizer.recognize(native, (method,), topk)
        result["application_gallery_version"] = manifest["version"]
        if result["status"] != "ranked" or packed is None:
            return result
        features, _, _ = extract_features(native, self.recognizer.config)
        entries = manifest["entries"]
        labels = [row["label"] for row in entries]
        scored = self.recognizer.matcher.rank(features, packed, labels, sorted(labels), (method,))[method]
        combined = {row["label"]: row.copy() for row in result["ranking"][method]}
        for index, row in enumerate(entries):
            distance = float(scored["template_distances"][index])
            previous = combined.get(row["label"])
            if previous is None or distance < previous["distance"]:
                combined[row["label"]] = {"label": row["label"], "distance": distance,
                    "template_take": row["id"], "template_signer": "application enrollment",
                    "template_source": "application"}
        ranked = sorted(combined.values(), key=lambda row: (row["distance"], row["label"]))[:topk]
        result["ranking"][method] = [dict(row, rank=index + 1) for index, row in enumerate(ranked)]
        result["gallery_templates"] += len(entries)
        result["gallery_labels"] = len(set(self.recognizer.labels) | set(labels))
        result["seconds"] = time.monotonic() - started
        return result
