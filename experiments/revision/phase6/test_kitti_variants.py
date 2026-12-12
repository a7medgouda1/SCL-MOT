import sys,pathlib,numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).parent))
from kitti_variants import ClasswiseLayer, MotionOnly, PartitionLayer
from acmot_v7 import HostContract, spec_from_dict
from tools.v7.systems import SYSTEMS
rng=np.random.default_rng(42)
for h in [HostContract(.25,.25,.1,.8),HostContract(.6,.6,.6,.7)]:
 for typ in [ClasswiseLayer,MotionOnly]+[type('P',(PartitionLayer,),{'partition':x}) for x in ['single_otsu','terciles','nested_kmeans','fixed_host']]:
  layer=typ(spec_from_dict(dict(SYSTEMS['V7f'],name='V7f')),h)
  for i in range(25):
   n=0 if i%5==0 else 30
   box=rng.random((n,4));box[:,2:]+=box[:,:2]
   cls=rng.choice([0,2],n);scores=rng.uniform(.01,1,n)*(.5 if i>12 else 1)
   dec=layer.step(box,scores,.1,cls)
   assert len(dec.keep)==len(dec.scores) and np.isfinite(dec.scores).all()
   layer.observe(box[dec.keep],np.arange(len(dec.keep)))
  print('SYNTHETIC PASS',h.assoc,typ.__name__,flush=True)
