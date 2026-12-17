"""Only personal, label-free query inputs, exact physical cutoff. Never use an upstream donor logit as another donor's feature."""
from foundation import *
def pathp(s):return Path(f'cache/plus{s:02}.npz')
def own_quality(s,g):
 with np.load(f'cache/global{s:02}.npz') as a:
  u=a['aux'];fp=a['full'];gp=a['gp']
 p=u[...,0];r=u[...,1];m=u[...,1:].mean(-1)
 scale=np.array([5.,5.,1.5,2.,1.5,2.,.35,.80,4.,1.2,1.,8.,3.,6.,5.],dtype='f')
 x=[np.arcsinh(p/scale),np.arcsinh(m/scale),np.arcsinh(2.*(m-p)/scale)]
 for a,b in [(r,p),(u[...,2],r),(u[...,3],r)]:
  x.append(np.arcsinh((a-b)[...,[0,1,3,5,6,7,10,12,13]]*2./scale[[0,1,3,5,6,7,10,12,13]]))
 # Explicitly form cumulative gaps against contestants outside the proposed patch
 result=[]
 def choose(a):return np.take_along_axis(a,g[...,None],axis=2)[...,0]
 for y,v in [(fp[...,0],gp[...,0]),(fp[...,1:].mean(-1),gp[...,1:].mean(-1))]:
  score=logsumexp(y*.40,axis=-1)
  rival=np.where(np.arange(40)==g[...,None],-1.e6,score)
  winner=choose(score)
  main=choose(v)
  for z in [winner-rival.max(2),winner-logsumexp(rival,axis=2),.4*(main-np.where(np.arange(40)==g[...,None],-1.e6,v).max(2)),winner-.4*main]:
   result.append(np.broadcast_to(np.arcsinh(z[...,None]/4.),g.shape+(5,)))
 x.append(np.stack(result,-1))
 a=np.concatenate(x,-1).astype('f')
 assert a.shape==(25,3600,5,80) and np.isfinite(a).all()
 return a
def make(s):
 if pathp(s).exists():return
 start=time.time()
 with np.load(REF/f'cache/bank{s:02}.npz') as a:g=a['g'].astype('i')
 z=own_quality(s,g)
 save(pathp(s),x=z)
 print('aux features',s,round(time.time()-start,2),flush=True)
def extra(s,g,kind):
 make(s);u=load(pathp(s))['x']
 if kind=='full':
  from train600 import pairbank
  return np.concatenate((u,pairbank(s)),-1)
 if kind=='tune':return u
 if kind=='minimal':return u[...,[0,1,2,5,7,15,17,18,19,20,21,22,23,30,31,32,35,36,37,40,42,45,46,48,50,51,56,62,63,64,76,77]]
 raise ValueError(kind)
if __name__=='__main__':
 for s in sys.argv[1:]:make(int(s))

