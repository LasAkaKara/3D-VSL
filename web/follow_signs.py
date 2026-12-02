"""Allowlisted gallery examples for imitation; conversions never use pose models."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import zipfile

from processing import ClipError, InferenceBusy


class FollowSigns:
    def __init__(self, processor, cache):
        self.processor, self.cache = processor, Path(cache)
        self.references = {}
        self.conversion = threading.Lock()
        recognizer = getattr(processor, 'recognizer', None)
        if getattr(recognizer, 'templates', None):
            root = recognizer.root
            labels = set()
            for row in recognizer.templates:
                source = row.get('source') or {}
                archive = (root / source.get('archive', '')).resolve()
                if (row['gloss'] in labels or not archive.is_relative_to(root)
                        or not archive.is_file() or not source.get('member')):
                    continue
                identity = {key: source[key] for key in ('archive', 'member', 'crc32', 'bytes')}
                key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
                self.references[key] = {'label': row['gloss'], 'archive': archive, 'source': identity}
                labels.add(row['gloss'])

    def catalog(self):
        signs = [{'id': key, 'label': row['label'], 'video_url': f'/api/follow-signs/{key}/video.mp4'}
                 for key, row in self.references.items()]
        labels = {row['label'].casefold() for row in signs}
        gallery = getattr(self.processor, 'application_gallery', None)
        if gallery is not None:
            for row in gallery.status()['templates']:
                if row['label'].casefold() not in labels:
                    signs.append({'id': 'saved-' + row['id'], 'label': row['label'], 'video_url': row['preview_url']})
                    labels.add(row['label'].casefold())
        return {'signs': sorted(signs, key=lambda row: row['label'].casefold())}

    def video(self, key):
        reference = self.references.get(key)
        if reference is None:
            return None
        destination = self.cache / (key + '-h264-v1.mp4')
        if destination.is_file():
            return destination
        if not self.conversion.acquire(blocking=False):
            raise InferenceBusy('Another example is being prepared. Try this word again shortly.')
        try:
            if destination.is_file():
                return destination
            self.cache.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='prepare-', dir=self.cache) as temporary:
                temporary = Path(temporary)
                source = reference['source']
                with zipfile.ZipFile(reference['archive']) as archive:
                    member = archive.getinfo(source['member'])
                    if member.CRC != source['crc32'] or member.file_size != source['bytes'] or member.file_size > 50*1024*1024:
                        raise ClipError('Reference video differs from its gallery record. Choose another word.')
                    # Write only this allowlisted member; never extract archive paths.
                    (temporary / 'source.mp4').write_bytes(archive.read(member))
                subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-threads', '1',
                    '-i', str(temporary / 'source.mp4'), '-map', '0:v:0', '-an',
                    '-vf', 'scale=720:720:force_original_aspect_ratio=decrease:force_divisible_by=2',
                    '-c:v', 'libx264', '-threads', '1', '-filter_threads', '1', '-preset', 'veryfast',
                    '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(temporary / 'video.mp4')],
                    check=True, capture_output=True, timeout=30)
                (temporary / 'video.mp4').replace(destination)
            return destination
        except (OSError, subprocess.SubprocessError, zipfile.BadZipFile, KeyError):
            raise ClipError('Could not prepare this example video. Choose another word or retry.') from None
        finally:
            self.conversion.release()
