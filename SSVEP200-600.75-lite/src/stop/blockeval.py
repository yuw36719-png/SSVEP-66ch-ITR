"""Group gate development experiments. The five directions of each competing block remain in the ensemble."""
from foundation import *
BSEEDS=[640,395,176]
RSEEDS=[443,1729,937]
def logits_group(s,seeds,tag='cross'):
 scopes(s);f=[load(f'cache/{tag}_{s:02}_{j}.npz') for j in seeds]
 assert all(y['donors'].tolist()==ids(s,ALL) for y in f)
 return np.mean([a['logit'] for a in f],axis=0)
def logit(p):
 p=np.asarray(p,dtype=np.float64)
 return np.log(p.clip(1.e-10))-np.log((1.-p).clip(1.e-10))
def outsiders(g,y):
 u=np.where(np.arange(40)==g[...,None],-1.e6,y)
 return take(y,g).astype('d')-logsumexp(u,axis=-1)
def correction(s):
 with np.load(f'cache/global{s:02}.npz') as a:u=a['aux'][...,0,:]
 return u[...,1:].mean(-1)-u[...,0]
def patchinfo(s,seeds):
 scopes(s)
 y=logits_group(s,seeds);x=features(s);g=x['g']
 return outsiders(g,y)
def blend(b,score,weight,scale,scheme='prob'):
 q=expit(score*scale)
 if scheme=='prob':return (1.-weight)*b+weight*q
 if scheme=='odds':return expit((1.-weight)*logit(b)+weight*score*scale)
 if scheme=='bounded':return expit(logit(b)+weight*2.6*np.tanh((score*scale-logit(b))/2.6))
 raise ValueError(scheme)
