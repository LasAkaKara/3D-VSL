"""Enrollment lifecycle checks using the real frozen service and DTW kernel."""
import http.client
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from processing import ClipError, Recognizer, file_hash
from gallery import EnrollmentGallery, GalleryConflict, normalize_label
from retrieval_core.matcher import MaskedMetric
from retrieval_core.observations import ObservationConfig, extract_features
from server import Jobs, Server


def native():
    kp = np.full((8, 133, 2), 200., np.float32)
    kp[:, 0] = [200, 120]; kp[:, 5] = [150, 180]; kp[:, 6] = [250, 180]
    kp[:, 9] = [150, 250]; kp[:, 10] = [250, 200]
    kp[:, 91:112] = [150, 250]; kp[:, 112:133] = [250, 200]
    kp[:, 100, 1] += 15; kp[:, 121, 1] += 15
    return {"kp": kp, "score": np.full((8, 133), 10., np.float32),
            "timestamps": np.arange(8) * .04, "wh": np.array([400, 400])}


def core(root):
    root.mkdir()
    cache = root / "features/support"; cache.mkdir(parents=True)
    config = ObservationConfig()
    payload, _, _ = extract_features(native(), config)
    model = MaskedMetric(np.eye(76), np.ones(76), np.ones(3), 1., metadata={"run_id": "test", "feature_id": "test"})
    model.save(root / "metric.npz")
    rows = []
    for i in range(6):
        take = f"take{i}"
        np.savez_compressed(cache / f"{take}.npz", features=payload["features"] + (i + 1) * .5,
            mask=payload["mask"], metadata_json=json.dumps({"feature_id": "test", "take": take, "native_sha256": "native", "valid": True}))
        rows.append({"take": take, "gloss": f"Word {i}", "feature_valid": True, "cache": {"output_sha256": "native"}})
    (root / "manifest.json").write_text(json.dumps({"labels": [row["gloss"] for row in rows], "support": rows}))
    (root / "protocol.json").write_text(json.dumps({"run_id": "test", "feature_id": "test", "code": {},
        "config": config.__dict__, "parent_manifest_sha256": file_hash(root / "manifest.json")}))
    bundle = {"root": str(root), "protocol": "protocol.json", "metric": "metric.npz", "metric_sha256": file_hash(root / "metric.npz"),
        "gallery_manifest": "manifest.json", "feature_cache": "features", "native_cache": "native", "band": .3, "run_id": "test", "primary_method": "learned"}
    (root / "bundle.json").write_text(json.dumps(bundle))
    return Recognizer(root / "bundle.json", 1)


def enrollment(directory, engine, label="Chào mới", query_id="a" * 32):
    directory.mkdir(exist_ok=True)
    (directory / "upload.video").write_bytes(b"source")
    (directory / "preview.mp4").write_bytes(b"preview")
    (directory / "pose.json").write_text("{}")
    np.savez_compressed(directory / "native.npz", **native())
    payload, quality, _ = extract_features(native(), engine.config)
    np.savez_compressed(directory / "features.npz", features=payload["features"], mask=payload["mask"],
        metadata_json=json.dumps({"config_id": engine.config.identity(), "native_sha256": file_hash(directory / "native.npz"),
                                  "source_sha256": file_hash(directory / "upload.video")}))
    return {"id": query_id, "kind": "enrollment", "status": "complete", "label": label,
            "result": {"model_run_id": engine.bundle["run_id"], "frames": 8, "duration": .32, "quality": quality}}


class GalleryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.engine = core(self.root / "core")
        self.gallery = EnrollmentGallery(self.root / "gallery", self.engine)
        self.directory = self.root / "job"
        self.job = enrollment(self.directory, self.engine)

    def tearDown(self):
        self.gallery.close()
        self.tmp.cleanup()

    def test_new_word_is_invisible_before_publication_then_uses_exact_metric(self):
        before = self.gallery.recognize(native(), "learned")
        self.assertNotIn(self.job["label"], [row["label"] for row in before["ranking"]["learned"]])
        published = self.gallery.publish(self.directory, self.job, 0)
        after = self.gallery.recognize(native(), "learned")
        self.assertEqual(published["version"], 1)
        self.assertEqual(after["application_gallery_version"], 1)
        self.assertEqual(after["gallery_labels"], 7)
        self.assertEqual(after["ranking"]["learned"][0]["label"], self.job["label"])
        expected = self.engine.matcher.distances(extract_features(native(), self.engine.config)[0], self.gallery.snapshot[1], ("learned",))["learned"][0]
        self.assertEqual(after["ranking"]["learned"][0]["distance"], expected)
        self.assertEqual(len({row["label"] for row in after["ranking"]["learned"]}), 5)

    def test_replace_remove_and_idempotent_publish(self):
        first = self.gallery.publish(self.directory, self.job, 0)
        self.assertEqual(self.gallery.publish(self.directory, self.job, 1), first)
        second = enrollment(self.root / "job2", self.engine, "CHÀO MỚI", "b" * 32)
        with self.assertRaises(GalleryConflict): self.gallery.publish(self.root / "job2", second, 1)
        replaced = self.gallery.publish(self.root / "job2", second, 1, first["templates"][0]["id"])
        self.assertEqual(len(replaced["templates"]), 1)
        self.assertNotEqual(first["templates"][0]["id"], replaced["templates"][0]["id"])
        with self.assertRaises(GalleryConflict): self.gallery.remove(replaced["templates"][0]["id"], 1)
        removed = self.gallery.remove(replaced["templates"][0]["id"], 2)
        self.assertEqual(removed, {"version": 3, "templates": []})
        self.assertEqual(self.gallery.recognize(native(), "learned")["ranking"], self.engine.recognize(native(), ("learned",))["ranking"])
        historical = EnrollmentGallery(self.root / "gallery", self.engine, read_only=True)
        historical.use_version(1)
        self.assertEqual(historical.recognize(native(), "learned")["ranking"]["learned"][0]["label"], "Chào mới")
        with self.assertRaisesRegex(ClipError, "read-only"):
            historical.remove(first["templates"][0]["id"], 1)
        historical.close()

    def test_existing_word_keeps_unique_results_and_frozen_reference_unchanged(self):
        before = self.engine.recognize(native(), ("learned",))
        manifest_hash = file_hash(self.root / "core/manifest.json")
        metric_hash = file_hash(self.root / "core/metric.npz")
        self.job["label"] = "word 0"
        self.gallery.publish(self.directory, self.job, 0)
        result = self.gallery.recognize(native(), "learned")
        self.assertEqual(result["gallery_labels"], 6)
        self.assertEqual(result["gallery_templates"], 7)
        self.assertEqual(result["ranking"]["learned"][0]["label"], "Word 0")
        self.assertEqual(len({row["label"] for row in result["ranking"]["learned"]}), 5)
        self.assertEqual(self.engine.recognize(native(), ("learned",))["ranking"], before["ranking"])
        self.assertEqual(file_hash(self.root / "core/manifest.json"), manifest_hash)
        self.assertEqual(file_hash(self.root / "core/metric.npz"), metric_hash)

    def test_published_assets_survive_job_cleanup_and_restart(self):
        published = self.gallery.publish(self.directory, self.job, 0)
        shutil.rmtree(self.directory)
        self.gallery.close()
        self.gallery = EnrollmentGallery(self.root / "gallery", self.engine)
        self.assertEqual(self.gallery.status(), published)
        self.assertEqual(self.gallery.asset(published["templates"][0]["id"], "preview.mp4").read_bytes(), b"preview")
        self.assertIsNone(self.gallery.asset(published["templates"][0]["id"], "upload.video"))
        self.assertEqual(self.gallery.recognize(native(), "learned")["ranking"]["learned"][0]["label"], "Chào mới")

    def test_failed_atomic_publication_keeps_previous_gallery(self):
        original = self.gallery.status()
        with patch("gallery.atomic_json", side_effect=OSError("disk failure")):
            with self.assertRaises(OSError): self.gallery.publish(self.directory, self.job, 0)
        self.assertEqual(self.gallery.status(), original)
        self.assertFalse((self.root / "gallery/manifest.json").exists())

    def test_invalid_or_changed_source_cannot_publish(self):
        self.job["kind"] = "query"
        with self.assertRaises(ClipError): self.gallery.publish(self.directory, self.job, 0)
        self.job["kind"] = "enrollment"
        (self.directory / "upload.video").write_bytes(b"changed")
        with self.assertRaises(ClipError): self.gallery.publish(self.directory, self.job, 0)
        self.assertEqual(self.gallery.status()["version"], 0)

    def test_startup_rejects_changed_template_and_incompatible_configuration(self):
        published = self.gallery.publish(self.directory, self.job, 0)
        self.gallery.close()
        manifest_path = self.root / "gallery/manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["identity"]["run_id"] = "different"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "different model"):
            EnrollmentGallery(self.root / "gallery", self.engine)
        manifest["identity"] = self.gallery.identity
        manifest_path.write_text(json.dumps(manifest))
        (self.root / "gallery/templates" / published["templates"][0]["id"] / "features.npz").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "integrity"):
            EnrollmentGallery(self.root / "gallery", self.engine)

    def test_query_uses_one_snapshot_when_publication_overlaps(self):
        entered, release = threading.Event(), threading.Event()
        original = self.engine.recognize
        result = []
        def delayed(*args, **kwargs):
            entered.set(); release.wait(5)
            return original(*args, **kwargs)
        with patch.object(self.engine, "recognize", delayed):
            worker = threading.Thread(target=lambda: result.append(self.gallery.recognize(native(), "learned")))
            worker.start(); self.assertTrue(entered.wait(5))
            self.gallery.publish(self.directory, self.job, 0)
            release.set(); worker.join(5)
        self.assertEqual(result[0]["application_gallery_version"], 0)
        self.assertEqual(result[0]["gallery_labels"], 6)
        self.assertEqual(self.gallery.recognize(native(), "learned")["application_gallery_version"], 1)

    def test_normalized_labels_and_single_writer(self):
        self.assertEqual(normalize_label("  Cha\u0300o   mới "), "Chào mới")
        self.assertEqual(self.gallery.label("word 0"), "Word 0")
        for label in ["", "   ", "a" * 101, "bad\x00word", None]:
            with self.assertRaises(ClipError): normalize_label(label)
        with self.assertRaisesRegex(ValueError, "another server"):
            EnrollmentGallery(self.root / "gallery", self.engine)


class EnrollmentAPITests(unittest.TestCase):
    def test_review_approval_versioning_and_removal_routes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = core(root / "core")
            gallery = EnrollmentGallery(root / "gallery", engine)
            processor = type("Processor", (), {"application_gallery": gallery})()
            jobs = Jobs(processor, root / "jobs")
            server = Server(("127.0.0.1", 0), jobs)
            thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
            def request(method, path, data):
                conn = http.client.HTTPConnection(*server.server_address, timeout=5)
                try:
                    conn.request(method, path, json.dumps(data), {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    return response.status, json.loads(response.read())
                finally: conn.close()
            try:
                query_id, directory = jobs.reserve("enrollment", "Chào mới")
                job = enrollment(directory, engine, query_id=query_id)
                jobs.update(query_id, **{key: value for key, value in job.items() if key != "id"})
                url = f"/api/enrollments/{query_id}/publish"
                self.assertEqual(request("POST", url, {"expected_version": 0})[0], 422)
                status, saved = request("POST", url, {"approved": True, "expected_version": 0})
                self.assertEqual(status, 200)
                self.assertEqual(request("POST", url, {"approved": True, "expected_version": 0})[0], 409)
                self.assertEqual(request("DELETE", f"/api/templates/{saved['templates'][0]['id']}", {"expected_version": 1})[0], 200)
                jobs.abandon(query_id)
            finally:
                server.shutdown(); server.server_close(); jobs.close(); gallery.close()


if __name__ == "__main__":
    unittest.main()
