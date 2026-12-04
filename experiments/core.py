import os
import numpy as np, json, itertools, sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import V, E
from evaluation import load_events
from scipy.signal import find_peaks
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment
import pandas as pd
import baselines as BL
from tvic import ROI

# Frame rates of tvic.measured_fps (file metadata for the smartphone recordings; rate of the first 300
# decoded frames for the camera recordings, whose metadata report half of the real rate). The annotation
# tool displayed t = k/f with these rates; they are used only to find the evaluated frames of the windows
# set on that display (K_eval), to pair the annotators' marks as in the adjudication (agreement.py) and in
# the 'nominal' time base of timebase_check.py.
FPS={'A':30.0,'B':60.00672656380572,'olaria_dia':24.24,'olaria_tarde_chuva':30.002006823198872,'olaria_noite':29.894021195760846,
     'raul_tarde_chuva':29.97794265089232,'raul_noite':29.89103269019294,'S1':59.71708301084363,'S2':57.902642741926584}
TESTS=['B','olaria_dia','olaria_tarde_chuva','olaria_noite','raul_tarde_chuva','raul_noite','S1','S2']
LABEL={'A':'A','B':'B','olaria_dia':'C','olaria_tarde_chuva':'D','olaria_noite':'E',
       'raul_tarde_chuva':'F','raul_noite':'G','S1':'H','S2':'I'}   # labels used in the paper
H_P=[1,2,3,4,5,6,8,10,12,15,18,22,26,30,35,40]; D_S=[0.3,0.5,0.7,1.0,1.5,2.0,3.0]
H_FD=[0.5,1,1.5,2,3,4,5,6,8,10,12,15]; ON_MOG=[0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6]
CONF_Y=[0.1,0.25,0.4,0.55]; COVER_Y=[0.1,0.3,0.5,0.7]
TAU=1.0
# Time base of all event times. 'decoded': decoded timestamp of each frame (used for every result
# of the article). 'nominal': t_k = k/f with the mean frame rate f (previous version, kept only
# for the comparison in timebase_check.py).
BASE=os.environ.get('TIMEBASE','decoded')
_Z={}
def Z(n):
    if n not in _Z: _Z[n]=np.load(E+f'full/{n}.npz')
    return _Z[n]
_TS={}
def TS(n):
    """Decoded timestamp (s from the first frame) of every frame of recording n."""
    if n not in _TS: _TS[n]=np.load(E+f'ts/{n}.npy')
    return _TS[n]
def frame_index(n,t):
    """Index of the first frame at or after time t."""
    return int(np.searchsorted(TS(n),t)) if BASE=='decoded' else int(t*FPS[n])
def K_eval(n):
    """Number of evaluated frames: the whole file, or the frames with k/f < end of the window (the window
    of B and of the camera recordings was set in the annotation tool, which showed t_k = k/f)."""
    w=V[n][3]; K=int(Z(n)['frames'])
    return K if w is None else min(K,int(np.ceil(w[1]*FPS[n]-1e-9)))
def F_mean(n):
    """Mean frame rate over the evaluated frames, from the decoded timestamps."""
    t=TS(n); K=K_eval(n); return (K-1)/(t[K-1]-t[0])
def TB(n):
    """Time base passed to the detectors: timestamp array (decoded) or mean frame rate (nominal)."""
    return TS(n) if BASE=='decoded' else FPS[n]
def frame_time(n,k):
    k=np.asarray(k)
    return TS(n)[k] if BASE=='decoded' else k/FPS[n]
def T_end(n):
    """End of the evaluation interval (s)."""
    w=V[n][3]
    if BASE=='nominal': return w[1] if w else Z(n)['frames']/FPS[n]
    t=TS(n); K=K_eval(n)
    return float(t[K]) if K<len(t) else float(t[K-1]+np.median(np.diff(t[:K])))
def split(n): T=T_end(n); return 0.4*T, T
# ---------------- reference events ----------------
def ann(n,tag):
    """Marks of one annotator ('A' or 'B') in the current time base (from the marked frame indices)."""
    a=pd.read_csv(E+f'gt/{n}_{tag}.csv')
    return np.sort(frame_time(n,a['frame'].values.astype(int)).astype(float))
def consensus_times(n):
    """Consensus event times: mean of the times of the two marks for events marked by both annotators
    (matched pairs and accepted class disagreements), time of the single mark otherwise."""
    c=pd.read_csv(E+f'gt/{n}_consensus.csv')
    t=[]
    for fa,fb in zip(c.frame_A.values,c.frame_B.values):
        fr=[int(x) for x in (fa,fb) if x>=0]
        t.append(float(np.mean(frame_time(n,np.array(fr)))))
    return np.sort(np.asarray(t))
_G={}
def gt(n):
    key=(n,BASE)
    if key not in _G:
        g=consensus_times(n); T=T_end(n)
        _G[key]=g[(g>=0)&(g<T)]
    return _G[key]
def match(g,d,tau):
    g=np.asarray(g,float); d=np.asarray(d,float)
    if len(g)==0 or len(d)==0: return np.zeros(len(g),bool),np.zeros(len(d),bool)
    C=np.abs(g[:,None]-d[None,:]); Cm=np.where(C<=tau,C,1e6); r,c=linear_sum_assignment(Cm); ok=Cm[r,c]<1e6
    mg=np.zeros(len(g),bool); md=np.zeros(len(d),bool); mg[r[ok]]=True; md[c[ok]]=True
    return mg,md
def metrics_seg(n,det,a,b,tau=None):
    tau=TAU if tau is None else tau
    g=gt(n); g=g[(g>=a)&(g<b)]; d=np.asarray(det,float); d=d[(d>=a)&(d<b)]
    mg,md=match(g,d,tau); TP=int(mg.sum()); FP=int((~md).sum()); FN=int((~mg).sum())
    P=TP/(TP+FP) if TP+FP else 0.0; R=TP/(TP+FN) if TP+FN else 0.0; F=2*TP/(2*TP+FP+FN) if (2*TP+FP+FN) else 1.0
    return dict(N_gt=len(g),N_det=len(d),TP=TP,FP=FP,FN=FN,P=P,R=R,F1=F,bias=len(d)-len(g),
                Er=100*abs(len(d)-len(g))/len(g) if len(g) else np.nan,g=g,d=d,mg=mg,md=md)
# ---------------- detectors ----------------
def rate(tb,m):
    """Mean frame rate over the first m frames of a time base (timestamp array, or frame rate)."""
    return float(tb) if np.isscalar(tb) else (m-1)/(tb[m-1]-tb[0])
def causal_median(I,win):
    out=np.empty_like(I); buf=[]
    import bisect
    for i,x in enumerate(I):
        bisect.insort(buf,x)
        if len(buf)>win:
            old=I[i-win]; j=bisect.bisect_left(buf,old); buf.pop(j)
        m=len(buf); out[i]=buf[m//2] if m%2 else 0.5*(buf[m//2-1]+buf[m//2])
    return out
_B={}
def baseline_of(I,tb,kind,key=None):
    """Global median, or centered/causal moving median over round(30 f) frames (30 s at the mean rate f)."""
    if key is not None and (key,kind,BASE) in _B: return _B[(key,kind,BASE)]
    fps=rate(tb,len(I))
    if kind=='global': B=np.full_like(I,np.median(I))
    elif kind=='moving': B=median_filter(I,size=max(3,int(round(30*fps))|1),mode='nearest')
    elif kind=='causal': B=causal_median(I,max(3,int(round(30*fps))))
    if key is not None: _B[(key,kind,BASE)]=B
    return B
def select_by_time(t,pk,height,dmin):
    """Keep the peaks pk (indices into t) that are at least dmin seconds from every higher kept peak;
    peaks are visited in decreasing height, as in scipy.signal.find_peaks(distance=...)."""
    if len(pk)<2: return pk
    tt=t[pk]; keep=np.ones(len(pk),bool)
    for i in np.argsort(height,kind='stable')[::-1]:
        if not keep[i]: continue
        k=i-1
        while k>=0 and tt[i]-tt[k]<dmin: keep[k]=False; k-=1
        k=i+1
        while k<len(pk) and tt[k]-tt[i]<dmin: keep[k]=False; k+=1
    return pk[keep]
def peaks(x,tb,h,dsec):
    """Event times of the peaks of x with height >= h and minimum separation dsec (s)."""
    if np.isscalar(tb):
        return find_peaks(x,height=h,distance=max(1,int(round(dsec*tb))))[0]/tb
    pk,pr=find_peaks(x,height=h)
    return tb[select_by_time(tb,pk,pr['peak_heights'],dsec)]
def det_intensity(I,tb,h,dsec,kind='global',key=None):
    D=np.abs(I-baseline_of(I,tb,kind,key))
    return peaks(D,tb,h,dsec)
def det_fd(s,tb,h,dsec):
    return peaks(s,tb,h,dsec)
def det_mog(occ,tb,on,dsec):
    return BL.mog2_events(occ,tb,on,dsec)
def pick(scores):
    """Grid point with the highest score; on a plateau of equal scores, the median point of the plateau
    in lexicographic order (index len//2 of the sorted plateau, i.e. the upper median if it is even)."""
    mx=max(scores.values()); pl=sorted(k for k,v in scores.items() if v>=mx-1e-12)
    return pl[len(pl)//2], mx, pl
def calibrate(n,fn,grid,a,b):
    sc={k:metrics_seg(n,fn(*k),a,b)['F1'] for k in grid}
    return pick(sc)
# signals
def sig_full(n,kind='I_area'):  return Z(n)[kind][0].astype(float)
def mog_occ(n): return np.load(E+f'bsig/{n}_mog.npy')
_Y={}
def yolo_tracks(n):
    """Boxes of the two YOLO runs (calibration and test segments) as (t, track, conf, x1, y1, x2, y2),
    with t the time of the frame in the current time base; the track ids of the calibration run are offset
    so that they cannot coincide with those of the test run."""
    key=(n,BASE)
    if key not in _Y:
        d=json.load(open(E+f'yolo/{n}.json'))
        tr=[(float(frame_time(n,k)),tid+(10**6 if seg=='cal' else 0),c,x1,y1,x2,y2)
            for k,seg,tid,c,x1,y1,x2,y2 in d['tracks']]
        _Y[key]=(tr,(d['W'],d['H']))
    return _Y[key]
def det_yolo(n,conf,cover):
    """YOLO events: for each track, the time of the frame in which its box covers the largest fraction of
    the ROI, if that fraction reaches cover (boxes with confidence >= conf)."""
    tr,sz=yolo_tracks(n); roi=ROI.load(E+'rois/'+V[n][1])
    return BL.yolo_events(tr,roi,sz,conf,cover)
