"""Build the website's sample libraries (skeletons only) for a word list, from the full research/web data.

Writes, under --output (a web/data folder):
  projected-sample/  3D library: deployment.pkl filtered to the words, its manifest, and the reference
                     skeletons (fusion_trajectories.npz) used by "Capture details"; then precomputed views
  native-2d/         2D library: bundle, protocol, metric, gallery manifest filtered to the words, per-template
                     features and the native pose zips of those templates
No video, no image and no personal recording is copied. The frozen metrics and calibration are unchanged; only
the gallery is restricted, so scores are the deployed method's scores against fewer words.

Usage: python packaging/build_sample.py --output /path/to/web/data [--words words.json] [--templates-per-word N]
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import zipfile

import numpy as np

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
# The 20 most reliable words (research/results/easy_words.json, 30-word list) minus those weak on external clips.
WORDS = ['Múa', 'Con trâu', 'Nhân viên phục vụ', 'Con dê', 'Chủ tịch', 'Nhân viên văn phòng', 'Tháng sáu', 'Áo đầm',
         'Bóng bàn', 'Mũ bảo hiểm', 'Mới', 'Mùa khô', 'Bàn phím', 'Xa', 'Bơi lội', 'Con mèo', 'Nhảy dây', 'Máy bay',
         'Siêu thị', 'Nồi cơm điện']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def projected(words, output, per_word):
    source = WEB / 'data/projected-7940'
    out = output / 'projected-sample'
    out.mkdir(parents=True)
    with (source / 'deployment.pkl').open('rb') as stream:
        data = pickle.load(stream)
    chosen, counts = [], defaultdict(int)
    for index, row in enumerate(data['records']):
        if row['gloss'] in words and (per_word is None or counts[row['gloss']] < per_word):
            chosen.append(index); counts[row['gloss']] += 1
    assert set(counts) == set(words), f'Missing 3D templates for {set(words) - set(counts)}'
    records = []
    for index in chosen:
        row = dict(data['records'][index])
        original = (ROOT / row['bank'] / row['path']).resolve()
        assert sha(original) == row['sha256'], original
        row['bank'] = 'web/data/projected-sample/bank'
        copy(original, out / 'bank' / row['path'])
        records.append(row)
    data = dict(data, records=records, bodies=[data['bodies'][i] for i in chosen], hub=data['hub'][chosen])
    with (out / 'deployment.pkl').open('wb') as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = json.loads((source / 'manifest.json').read_text())
    manifest.update(artifacts={'deployment.pkl': sha(out / 'deployment.pkl')}, templates=len(records), labels=len(words),
                    template_selection=f'sample: {len(records)} of the 7940 reference templates, {len(words)} words',
                    sample_of_run_id=manifest['run_id'],
                    run_id=hashlib.sha256((manifest['run_id'] + json.dumps(sorted(words))).encode()).hexdigest())
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    subprocess.run([sys.executable, str(WEB / 'build_projected_views.py'), '--base', str(out), '--workers', '4'],
                   cwd=WEB, check=True)
    return len(records)


def native(words, output):
    current = json.loads((ROOT / 'research/data/work/retrieval_fix_v1/current.json').read_text())
    bundle_relative = Path(current['out']) / 'bundle.json'
    bundle = json.loads((ROOT / bundle_relative).read_text())
    root = Path(bundle['root'])
    out = output / 'native-2d'
    manifest = json.loads((root / bundle['gallery_manifest']).read_text())
    manifest = dict(manifest, labels=[label for label in manifest['labels'] if label in words],
                    support=[row for row in manifest['support'] if row['gloss'] in words])
    assert len(manifest['labels']) == len(words), 'Missing 2D labels'
    (out / bundle['gallery_manifest']).parent.mkdir(parents=True, exist_ok=True)
    (out / bundle['gallery_manifest']).write_text(json.dumps(manifest, ensure_ascii=False) + '\n')
    protocol = json.loads((root / bundle['protocol']).read_text())
    protocol['parent_manifest_sha256'] = sha(out / bundle['gallery_manifest'])
    protocol['sample_words'] = sorted(words)
    (out / bundle['protocol']).parent.mkdir(parents=True, exist_ok=True)
    (out / bundle['protocol']).write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n')
    copy(root / bundle['metric'], out / bundle['metric'])
    members = defaultdict(set)
    for row in manifest['support']:
        if row['feature_valid']:
            copy(root / bundle['feature_cache'] / 'support' / f"{row['take']}.npz",
                 out / bundle['feature_cache'] / 'support' / f"{row['take']}.npz")
        members[row['cache']['archive']].add(row['cache']['member'])
    for archive, names in members.items():  # native skeletons for "Capture details"; no source videos
        (out / archive).parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(root / archive) as original, zipfile.ZipFile(out / archive, 'w') as subset:
            for name in sorted(names):
                subset.writestr(original.getinfo(name), original.read(name))
    (out / bundle['native_cache']).mkdir(parents=True, exist_ok=True)
    bundle['root'] = '.'  # resolved against this folder by retrieval_core
    (out / 'bundle.json').write_text(json.dumps(bundle, indent=2) + '\n')
    return len(manifest['support'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True, help='web/data folder to write into')
    parser.add_argument('--words', type=Path, help='JSON list of glosses (default: the 20 sample words)')
    parser.add_argument('--templates-per-word', type=int, help='cap 3D templates per word (default: all)')
    args = parser.parse_args()
    words = json.loads(args.words.read_text()) if args.words else WORDS
    output = args.output.resolve()
    for name in ('projected-sample', 'native-2d'):
        if (output / name).exists():
            parser.error(f'{output / name} exists; remove it first.')
    three = projected(set(words), output, args.templates_per_word)
    two = native(set(words), output)
    (output / 'sample-words.json').write_text(json.dumps(words, ensure_ascii=False, indent=2) + '\n')
    print(f'Sample built: {len(words)} words, {three} 3D templates, {two} 2D templates in {output}')


if __name__ == '__main__':
    main()
