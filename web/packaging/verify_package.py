"""Verify the immutable assets shipped in this portable deployment."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'PACKAGE-MANIFEST.json').read_text())
failures = []
for name, expected in manifest['files'].items():
    path = root / name
    if not path.is_file():
        failures.append(name + ': missing')
        continue
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        failures.append(name + ': checksum mismatch')
if failures:
    raise SystemExit('\n'.join(failures))
print(f"Verified {len(manifest['files'])} packaged files.")
