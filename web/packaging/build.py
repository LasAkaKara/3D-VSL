"""Stage a portable deployment from the current checkout and pinned local assets.

Usage: python packaging/build.py --runtime /path/to/standalone-python \
    --wheelhouse /path/to/downloaded-wheels --output /path/to/vsl-studio
Immutable deployment data is hard-linked on the same filesystem to save space;
the final tar archive contains independent file contents.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def link(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def tree(source, destination):
    shutil.copytree(source, destination, copy_function=link, symlinks=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.log', '.git', 'results'))


def subset_zip(source, destination, members):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as original, zipfile.ZipFile(destination, 'w') as output:
        for member in sorted(members):
            info = original.getinfo(member)
            output.writestr(info, original.read(member))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--wheelhouse', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error('Output already exists; choose an empty staging path.')
    if not (args.runtime / 'bin/python3.13').is_file():
        parser.error('Runtime must be an extracted standalone CPython 3.13 directory.')
    if not list(args.wheelhouse.glob('*.whl')):
        parser.error('Wheelhouse is empty.')
    out.mkdir(parents=True)

    def add(relative):
        source, destination = ROOT / relative, out / relative
        if source.is_dir():
            tree(source, destination)
        else:
            link(source, destination)

    # Runtime code: the website and its own copy of the method (signlib).
    for folder in ('web/signlib', 'web/retrieval_core'):
        for source in (ROOT / folder).rglob('*'):
            if source.is_file() and source.suffix in ('.py', '.cpp', '.h') and '__pycache__' not in source.parts:
                add(source.relative_to(ROOT))
    for source in (ROOT / 'web').glob('*.py'):
        add(source.relative_to(ROOT))
    for relative in ('web/static', 'web/prompts', 'web/deployment',
                     'web/requirements-gpu.txt', 'web/README.md'):
        add(relative)

    current_path = 'research/data/work/retrieval_fix_v1/current.json'
    add(current_path)
    current = json.loads((ROOT / current_path).read_text())
    bundle_relative = Path(current['out']) / 'bundle.json'
    bundle = json.loads((ROOT / bundle_relative).read_text())
    bundle['root'] = '.'
    for key in ('protocol', 'metric', 'gallery_manifest'):
        add(bundle[key])
    (out / bundle_relative).write_text(json.dumps(bundle, indent=2) + '\n')
    manifest = json.loads((ROOT / bundle['gallery_manifest']).read_text())
    rows = [row for row in manifest['support'] if row['feature_valid']]
    native, videos, labels = defaultdict(set), defaultdict(set), set()
    for row in rows:
        add(Path(bundle['feature_cache']) / 'support' / (row['take'] + '.npz'))
        native[row['cache']['archive']].add(row['cache']['member'])
        if row['gloss'] not in labels:
            labels.add(row['gloss'])
            videos[row['source']['archive']].add(row['source']['member'])
    assert len(labels) == 400, 'Incomplete example-video catalog'
    print(f'Packing {len(rows)} native skeletons and {len(labels)} example videos...', flush=True)
    for relative, members in {**native, **videos}.items():
        subset_zip(ROOT / relative, out / relative, members)

    deployment = 'web/data/projected-7940'
    for name in ('manifest.json', 'deployment.pkl', 'views'):
        add(deployment + '/' + name)
    with (ROOT / deployment / 'deployment.pkl').open('rb') as stream:
        records = pickle.load(stream)['records']
    assert len(records) == 7940, 'Unexpected projected template count'
    for row in records:
        relative = Path(row['bank']) / row['path']
        assert sha(ROOT / relative) == row['sha256'], relative
        add(relative)

    checkpoints = out / 'web/data/checkpoints'
    checkpoints.mkdir(parents=True)
    names = ('yolox_m_8xb8-300e_humanart-c2c7a14a.onnx',
             'rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx')
    for name in names:
        link(Path.home() / '.cache/rtmlib/hub/checkpoints' / name, checkpoints / name)
    local = 'web/.local-llm/'
    for name in ('Qwen3-1.7B-Q8_0.gguf', 'llama-b12359', 'model-1.7b.json', 'runtime.json'):
        add(local + name)
    for relative in ('web/runs', 'web/data/takes',
                     'web/data/gallery/templates', 'web/data/gallery/versions'):
        (out / relative).mkdir(parents=True, exist_ok=True)

    print('Adding portable Python, offline wheels and current pitch deck...', flush=True)
    tree(args.runtime, out / '.runtime/python')
    link(Path(shutil.which('uv')), out / '.runtime/uv')
    tree(args.wheelhouse, out / 'wheelhouse')
    for name in ('README.md', 'requirements.txt', 'setup.sh', 'start.sh', 'pitch.sh', 'verify_package.py'):
        shutil.copy2(HERE / name, out / name)
        if name.endswith('.sh'):
            (out / name).chmod(0o755)
    tree(ROOT / 'presentation/pitch/media', out / 'presentation/pitch/media')
    tree(HERE / 'vendor/fonts', out / 'presentation/pitch/fonts')
    html = (ROOT / 'presentation/pitch/index.html').read_text()
    html = re.sub(r'<link[^>]+https://fonts\.(?:googleapis|gstatic)\.com[^>]*>\n?', '', html)
    html = html.replace('</title>', '</title>\n<link rel="stylesheet" href="fonts/fonts.css">', 1)
    assert 'https://fonts.googleapis.com' not in html
    (out / 'presentation/pitch/index.html').write_text(html)
    add('pitch_deck.pdf')
    # The smaller deck zip works independently of the full Linux application.
    with zipfile.ZipFile(out.parent / 'VSL-Pitch-offline.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((out / 'presentation/pitch').rglob('*')):
            if path.is_file():
                archive.write(path, Path('VSL-Pitch') / path.relative_to(out / 'presentation/pitch'))
        archive.write(out / 'pitch_deck.pdf', 'VSL-Pitch/pitch_deck.pdf')
        archive.writestr('VSL-Pitch/README.txt',
                        'Open index.html in a modern browser. All media and fonts work offline.\n'
                        'Arrow keys navigate; F toggles fullscreen. PDF is also included.\n')

    print('Hashing packaged files...', flush=True)
    files = {str(path.relative_to(out)): sha(path) for path in sorted(out.rglob('*')) if path.is_file()}
    record = {'built_at': datetime.now(timezone.utc).isoformat(), 'platform': 'linux-x86_64',
              'native_templates': len(rows), 'projected_templates': len(records),
              'labels': len(labels), 'projected_views': 164, 'files': files}
    (out / 'PACKAGE-MANIFEST.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'Staged {len(files)} files in {out}', flush=True)


if __name__ == '__main__':
    main()
