"""Original-image optical-flow timing evidence from the full-pilot audit."""
import cv2
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from .sync_screen import ncc_curves, peak

def extract(path):
    cap=cv2.VideoCapture(str(path));previous=None;channels=[]
    while True:
        ok,image=cap.read()
        if not ok:break
        h,w=image.shape[:2]
        crop=image[int(.4*h):int(.94*h),int(.1*w):int(.9*w)]
        gray=cv2.cvtColor(cv2.resize(crop,(256,176),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if previous is not None:
            flow=cv2.calcOpticalFlowFarneback(previous,gray,None,.5,3,19,3,5,1.2,0)
            magnitude=np.linalg.norm(flow,axis=-1)
            regions=(np.s_[:,:128],np.s_[:,128:],np.s_[:88,:],np.s_[88:,:])
            speed=[];vertical=[]
            for region in regions:
                mag=magnitude[region];vy=flow[region][...,1]
                moving=mag>=np.percentile(mag,95)
                speed.append(float(mag[moving].mean()))
                vertical.append(float(vy[moving].mean()))
            channels.append(speed+vertical)
        previous=gray
    cap.release();assert len(channels)>10
    channels=np.array(channels)
    channels=median_filter(channels,size=(3,1))
    return uniform_filter1d(channels,size=3,axis=0)


def compare(a,b):
    required=max(12,int(np.ceil(.75*min(len(a),len(b)))))
    lags=np.round(np.arange(-(len(a)-required)*10,(len(b)-required)*10+1)/10,1)
    family,_,_=ncc_curves(a,b,lags,np.ones((1,len(a))),np.array([required]))
    curve=family[0].mean(-1);best=peak(curve,lags)
    if best is None:return {'supported':False}
    # Competing periodic peaks remain visible, rather than just reporting the
    # highest one as if pixel motion proved synchronization.
    peaks=[]
    for k in np.argsort(np.where(np.isfinite(curve),curve,-np.inf))[::-1]:
        if all(abs(lags[k]-row['lag'])>2 for row in peaks):peaks.append({'lag':float(lags[k]),'ncc':float(curve[k])})
        if len(peaks)==4:break
    return {'supported':True,'best_lag':float(lags[best]),'best_ncc':float(curve[best]),
            'competing_peaks':peaks,'curve':np.c_[lags,curve]}

