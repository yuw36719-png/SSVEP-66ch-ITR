"""Calibration-only orthogonal innovation coordinates and causal EEG prefixes. No predictions or scores."""
from foundation import *
import retfield as rf, innovation as inn, arbank5 as src
import torch as t
from train600 import setup,gpu,lng
OP=dict(kind='d1',reg=.00027,order=20)
def cachepath(s):return Path(f'cache/raw{s:02}.npz')
def fit(raw,blocks,opt=OP):
 model=inn.gen(raw,blocks,opt)
 # order by strength of smoothed directional response, use all coordinates
 U=inn.spatial_filter(model,inn.from_core(model),66,frac=.94).flip(1)
 filt=U@model['W']
 mu=U[:,None]@model['m']
 q=U[:,None]@model['y']
 return dict(W=filt,mu=mu,Q=q,U=U,cov=U@model['R']@U.mT)
def apply_query(query,W):
 # arbitrary n-trial batch, single calibration matrix or one per trial
 z=inn.stacked(inn.shifted(query,'d1',query.shape[-1]),inn.instances(20))
 return W@z
def fetch(s,r=66,keys=('mu','Q')):
 with np.load(cachepath(s)) as f:
  return tuple(gpu(f[k][...,:r,:]) for k in keys)
@t.inference_mode()
def generate(s):
 assert s in ALL
 if cachepath(s).exists():return
 setup(29);tic=time.time();x=src.eeg(s)
 raw=gpu(x[...,:160].copy())
 data=fit(raw,list(range(18)))
 q=data['Q']
 assert q.shape==(18,200,66,140) and all(t.isfinite(a).all() for a in data.values())
 z=apply_query(raw[0,0,...,:40],data['W'][0])
 gap=(z-q[0,0,:,:20]).abs().max().item()
 assert gap<.001,(s,gap)
 save(cachepath(s),**{k:v.cpu().numpy() for k,v in data.items()})
 print('raw',s,'max prefix gap',gap,'time',round(time.time()-tic,2),'sec',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:generate(int(s))

