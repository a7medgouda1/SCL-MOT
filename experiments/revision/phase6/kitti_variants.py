import sys,pathlib,numpy as np
from acmot_v7 import V7Layer,V7Decision,iou_matrix
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'phase4'))
from ablation_partitions import PartitionLayer
class MotionOnly(V7Layer):
 def step(self,boxes,scores,motion=None,classes=None):
  dec=super().step(boxes,scores,motion,classes)
  h=self.host
  return V7Decision(np.arange(len(scores)),np.asarray(scores).copy(),h.assoc,h.birth,dec.match,dict(dec.log,assoc=h.assoc,birth=h.birth,n_dup=0,n_rescued=0,n_pass=len(scores)))
class ClasswiseLayer(V7Layer):
 def __init__(self,spec,host):
  super().__init__(spec,host);self.layers={c:V7Layer(spec,host) for c in (0,2)};self.id_classes={}
 def step(self,boxes,scores,motion=None,classes=None):
  h=self.host;boxes=np.asarray(boxes).reshape(-1,4);scores=np.asarray(scores);classes=np.asarray(classes);assert np.isin(classes,[0,2]).all()
  keeps=[];values=[];matches=[];logs={}
  for c,layer in self.layers.items():
   ids=np.flatnonzero(classes==c);dec=layer.step(boxes[ids],scores[ids],motion,classes[ids])
   single=h.low>=min(h.assoc,h.birth)
   # Piecewise map preserving high/low eligibility; a collapsed low band
   # is explicitly mapped below native low instead of inventing eligibility.
   assert abs(dec.assoc-dec.birth)<1e-12 and abs(h.assoc-h.birth)<1e-12
   z=np.asarray(dec.scores,float);t=float(dec.assoc);v=np.empty_like(z)
   hi=z>=t;v[hi]=h.assoc+(1-h.assoc)*(z[hi]-t)/max(1e-12,1-t)
   if single:
    v[~hi]=h.assoc*z[~hi]/max(t,1e-12)
   elif t>h.low:
    lo=(z<=h.low)&~hi;mid=(~hi)&(~lo)
    v[lo]=z[lo];v[mid]=h.low+(h.assoc-h.low)*(z[mid]-h.low)/(t-h.low)
   else:
    v[~hi]=h.low*z[~hi]/max(t,1e-12)
   mapped=np.clip(v,0,1)
   keeps.extend(ids[dec.keep]);values.extend(mapped);matches.append(dec.match);logs[str(c)]=dec.log
  order=np.argsort(keeps);keep=np.asarray(keeps,int)[order];out=np.asarray(values,float)[order]
  self.last_boxes=boxes[keep];self.last_classes=classes[keep]
  return V7Decision(keep,out,h.assoc,h.birth,max(matches),{'regime':'classwise','assoc':h.assoc,'birth':h.birth,'match':max(matches),'class_logs':logs})
 def observe(self,track_boxes,track_ids=None):
  b=np.asarray(track_boxes).reshape(-1,4);ids=np.asarray(track_ids,int);M=iou_matrix(b,self.last_boxes)
  cs=[]
  for j,i in enumerate(ids):
   c=int(self.last_classes[M[j].argmax()]) if M.shape[1] and M[j].max()>=.5 else self.id_classes.get(int(i),-1)
   if c>=0:self.id_classes[int(i)]=c
   cs.append(c)
  cs=np.asarray(cs)
  for c,l in self.layers.items():l.observe(b[cs==c],ids[cs==c])
