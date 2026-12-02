"""A concrete shared inference entry point for native 2D query observations."""
from pathlib import Path
import hashlib
import json
import time
import numpy as np
from .observations import ObservationConfig,extract_features
from .matcher import MaskedMetric,Matcher,pack_gallery


def file_hash(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


class Recognizer:
    def __init__(self,bundle,threads=4):
        bundle=Path(bundle).resolve();self.bundle=json.loads(bundle.read_text());root=self.root=(bundle.parent/self.bundle['root']).resolve()  # absolute, or relative to the bundle
        self.protocol=json.loads((root/self.bundle['protocol']).read_text())
        if self.bundle['run_id']!=self.protocol['run_id']:raise ValueError('Bundle/protocol identity mismatch')
        # Code moved into web/ (2026-12); model, gallery and feature identities below are still verified.
        metric_path=root/self.bundle['metric'];manifest_path=root/self.bundle['gallery_manifest']
        if file_hash(metric_path)!=self.bundle['metric_sha256'] or file_hash(manifest_path)!=self.protocol['parent_manifest_sha256']:
            raise ValueError('Model/gallery identity does not match inference bundle')
        self.model=MaskedMetric.load(metric_path)
        if (self.model.metadata.get('run_id')!=self.protocol['run_id'] or
            self.model.metadata.get('feature_id')!=self.protocol['feature_id']):raise ValueError('Metric/configuration identity mismatch')
        self.config=ObservationConfig(**self.protocol['config']);manifest=json.loads(manifest_path.read_text())
        self.labels=manifest['labels'];self.templates=[];features=[]
        cache=root/self.bundle['feature_cache']
        for row in manifest['support']:
            if not row['feature_valid']:continue
            with np.load(cache/'support'/f"{row['take']}.npz") as a:
                meta=json.loads(str(a['metadata_json']))
                if (meta['feature_id']!=self.protocol['feature_id'] or meta['take']!=row['take'] or
                    meta['native_sha256']!=row['cache']['output_sha256']):raise ValueError('Observation preprocessing/source identity mismatch')
                if not meta['valid']:continue
                features.append({k:a[k] for k in ['features','mask']});self.templates.append(row)
        self.gallery=pack_gallery(features,self.model)
        self.label_templates={label:np.array([i for i,r in enumerate(self.templates) if r['gloss']==label],dtype=int) for label in self.labels}
        self.matcher=Matcher(self.model,root/self.bundle['native_cache'],threads,self.bundle['band'])

    def recognize(self,native,methods=('weighted','learned'),topk=5):
        if topk<1:raise ValueError('topk must be positive')
        started=time.monotonic()
        try:features,quality,_=extract_features(native,self.config)
        except ValueError as error:
            return dict(status='unusable',reason=str(error),ranking={},run_id=self.protocol['run_id'])
        scored=self.matcher.rank(features,self.gallery,[r['gloss'] for r in self.templates],self.labels,methods)
        rankings={}
        for name,result in scored.items():
            entries=[]
            for entry in result['ranking'][:topk]:
                candidates=self.label_templates[entry['label']]
                winner=int(candidates[np.argmin(result['template_distances'][candidates])])
                entries.append(dict(**entry,template_take=self.templates[winner]['take'],
                    template_signer=self.templates[winner].get('signer_id','unknown')))
            rankings[name]=entries
        return dict(status='ranked',ranking=rankings,quality=quality,run_id=self.protocol['run_id'],
            metric_sha256=self.bundle['metric_sha256'],
            gallery_templates=len(self.templates),gallery_labels=len(self.labels),band_fraction=self.matcher.band_fraction,
            seconds=time.monotonic()-started,notice='Closed-set candidate ranking; distances are not probabilities or certified sign equivalence.')
