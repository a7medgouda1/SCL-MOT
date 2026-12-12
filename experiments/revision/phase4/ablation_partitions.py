"""Revision-only partition alternatives; frozen layer source is read-only."""
import numpy as np
from acmot_v7 import V7Layer, logit
from online_calibration import exact_otsu2

def kmeans2(v):
    v=np.sort(np.asarray(v,np.float64))
    if len(v)<2 or v[-1]-v[0]<1e-12:return None
    # Deterministic Lloyd, min/max initialization; ties go to upper cluster.
    a,b=float(v[0]),float(v[-1])
    for _ in range(100):
        cut=(a+b)/2
        i=np.searchsorted(v,cut,side='left')
        if i==0 or i==len(v):return None
        na,nb=float(v[:i].mean()),float(v[i:].mean())
        if na==a and nb==b:break
        a,b=na,nb
    return (a+b)/2

class PartitionLayer(V7Layer):
    partition='single_otsu'
    def _bands(self):
        if not self.window:return None
        H=np.concatenate(self.window)
        if self.spec.domain=='host':H=H[H>=logit(self.host.low)]
        if len(H)<3:return None
        if self.partition=='single_otsu':
            a=exact_otsu2(H)
            if a is None:return None
            b=a
        elif self.partition=='terciles':
            if np.ptp(H)<1e-12:return None
            a,b=np.quantile(H,[1/3,2/3],method='linear')
        elif self.partition=='nested_kmeans':
            a=kmeans2(H)
            if a is None:return None
            b=kmeans2(H[H>=a]);b=a if b is None else b
        elif self.partition=='fixed_host':
            a,b=float(logit(self.host.low)),float(logit(self.host.assoc))
        else:raise ValueError(self.partition)
        lo=max(a,float(logit(min(self.host.assoc,self.host.birth)))) if self.spec.rho_ref=='host' else a
        n=int((H>=lo).sum());rho=float((H>=max(b,lo)).sum()/n) if n else 1.
        self._no_bg=bool(self.spec.bg_check and int((H<a).sum())<int((H>=a).sum()))
        if self._no_bg:rho=1.
        return float(a),float(b),rho
