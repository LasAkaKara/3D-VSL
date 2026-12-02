"""PSD soft channel regularization and support-only uncertainty calibration.

This derives an optional metric from a fitted checkpoint; it does not alter
the source metric, observations, feature definition or DTW recurrence.
"""
from dataclasses import asdict, dataclass
import numpy as np

from .matcher import MaskedMetric

CHANNELS=(slice(0,32),slice(32,72),slice(72,76))


@dataclass(frozen=True)
class ChannelRegularization:
    cross_channel_shrinkage: float = 0.
    velocity_strength: float = 1.

    def __post_init__(self):
        for name,value in asdict(self).items():
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and in [0, 1]')

    def to_dict(self):return asdict(self)

    def matrix(self,source):
        full=source.matrix
        separate=np.zeros_like(full)
        for block in CHANNELS:separate[block,block]=full[block,block]
        blend=(1-self.cross_channel_shrinkage)*full+self.cross_channel_shrinkage*separate
        scale=np.ones(76);scale[72:]=self.velocity_strength
        result=blend*scale[:,None]*scale[None,:]
        return np.ascontiguousarray((result+result.T)/2)


def regularize_and_calibrate(source,variance,differences,common,parameters,
                             prior_multiplier=.03,metadata=None):
    """Use supplied support covariance variances and negative frame pairs only.

    Reliability follows the new diagonal metric energy. The missing-evidence
    prior is recalibrated for every candidate, rather than copied from source.
    The neutral weighted costs are inherited; this function changes learned DTW.
    """
    if not isinstance(parameters,ChannelRegularization):raise TypeError('Expected ChannelRegularization')
    variance=np.asarray(variance,dtype=float)
    delta=np.asarray(differences,dtype=float)
    raw_mask=np.asarray(common)
    if variance.shape!=(76,) or not np.isfinite(variance).all() or (variance<0).any():
        raise ValueError('Expected finite nonnegative 76D support variances')
    if delta.ndim!=2 or delta.shape[1]!=76 or raw_mask.shape!=delta.shape or len(delta)<100:
        raise ValueError('Expected at least 100 support frame pairs with 76D masks')
    if not np.isin(raw_mask,[0,1]).all():raise ValueError('Calibration masks must be binary')
    mask=raw_mask.astype(bool)
    if not np.isfinite(delta[mask]).all():raise ValueError('Nonfinite observed calibration difference')
    if not np.isfinite(prior_multiplier) or prior_multiplier<=0:raise ValueError('Prior multiplier must be positive')
    delta=np.where(mask,delta,0.)
    matrix=parameters.matrix(source)
    if parameters.cross_channel_shrinkage==0 and parameters.velocity_strength==1:
        transform=source.transform.copy()
    else:
        values,vectors=np.linalg.eigh(matrix)
        if values.min() < -1e-9*max(1.,float(values.max())):raise ValueError('Regularized matrix is not PSD')
        transform=np.sqrt(np.maximum(values,0))[:,None]*vectors.T
    importance=np.maximum(np.diag(matrix)*np.maximum(variance,1e-12),1e-12)
    importance/=importance.sum()
    reliability=mask@importance
    energy=np.maximum(0,np.einsum('ni,ij,nj->n',delta,matrix,delta,optimize=True))
    eligible=reliability>=.5
    if eligible.sum()<100:raise ValueError('Insufficient common support evidence for recalibration')
    base_prior=max(float(np.median(energy[eligible]/reliability[eligible])),1e-9)
    details=dict(source.metadata)
    details.update(metadata or {})
    details.update(regularization=parameters.to_dict(),base_missing_prior=base_prior,
        missing_prior_scale=float(prior_multiplier),negative_frame_pairs=len(delta),
        eligible_full_metric_pairs=int(eligible.sum()),
        calibration_scope='Supplied support-only frame pairs; reliability and prior recomputed',
        query_data_used=False)
    return MaskedMetric(transform,importance,source.block_neutral.copy(),base_prior*prior_multiplier,
                        source.minimum_common_reliability,metadata=details)
