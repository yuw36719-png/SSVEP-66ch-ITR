"""Nested 17 by 16 calibration. No query prefix, prediction or label participates in any of these statistics."""
from foundation import *
from scipy.ndimage import gaussian_filter1d
import pace5
HORIZONS=[1,2,4,8,14,24]
def file_stats(s):return Path(f'cache/nested{s:02}.npz')
def history(s):
 for i in (0,1):
  p=C0/f'cache/personal{s:02}_{i}.npz'
  with np.load(p) as f:
   assert set(map(tuple,f['hold'].tolist()))=={(a,b) for a in range(18) for b in range(a+1,18)}
 return pace5.inside(s)
def temp_fit(x):
 # Input T,outer,17,40,true direction,entered candidate. Estimate a temperature with regularized Newton updates.
 m=x.reshape(25,18,3400,5).copy()
 diag=m[:,:,np.arange(3400),np.arange(3400)%5];u=m-diag[...,None]
 b=np.ones((25,18,1),np.float32)*.54
 for _ in range(5):
  p=softmax(u*b[...,None],axis=-1);a=(u*p).sum(-1)
  h=(u**2*p).sum(-1)-a*a
  g=a.mean(-1,keepdims=True)+.015*(b-.54)
  b=(b-g/(h.mean(-1,keepdims=True)+.015)).clip(.09,2.5)
 b=gaussian_filter1d(b,.82,axis=0)
 return b,m
def meta(x):
 b,m=temp_fit(x)
 v=m*b[...,None]
 d=v.argmax(-1);hit=(d==np.arange(3400)%5)
 a=np.arange(18)[:,None];n=np.arange(3400)[None,:]
 q=take(v,d)-logsumexp(np.where(d[...,None]==D,-1.e8,v),axis=-1)
 info={'temperature':b[:,:,0], 'curve':hit.mean(-1).astype('f'),'gap':q.mean(-1)}
 # Use only the nested calibration predictions for all the candidate continuation times.
 steps=np.arange(-.35,4.61,.125).astype('f');e=[]
 for k in [0,2,4]:
  rows=[]
  for cut in steps:
   best=first(-q[k:],-cut)+k
   correct=hit[best,a,n].mean(-1)
   ms=M[best].mean(-1)
   itr=itrate(correct,ms)
   rows.append(np.stack([itr,correct,ms],-1))
  opt=np.stack(rows,0)
  w=softmax((opt[...,0]-opt[...,0].max(0))/3.2,axis=0)
  optvals=(w[...,None]*opt).sum(0)
  info[f'cut{k}']=(w*steps[:,None]).sum(0)
  for key,z in zip(['itr','acc','win'],optvals.T):info[f'{key}{k}']=z
 for h in [1,2,4,7]:
  future=hit[(np.arange(len(hit))+h).clip(0,24)]
  info[f'repair{h}']=(~hit&future).mean(-1).astype('f')
  info[f'damage{h}']=(hit&~future).mean(-1).astype('f')
 return info
def stabilize(q,cell=.23,tied=.39):
 smooth=q.mean(2,keepdims=True)
 all_=smooth.sum((-2,-1),keepdims=True)/20
 return gaussian_filter1d(cell*q+tied*smooth+(1-cell-tied)*all_,.6,axis=0)
def moment(x):
 # Each tensor row (i,j) uses the distribution of the i-vs-j margin under true direction i.
 a=x.diagonal(axis1=-2,axis2=-1)[...,None]-x
 eye=np.eye(5,dtype=np.float32);a=np.clip(a,-240,240)
 mean=a.mean(2)
 z=a-mean[:,:,None]
 var=(z*z).sum(2)/16.
 def T(y):return y.swapaxes(-1,-2)
 def avg(y):return (y+T(y))*.5
 out={}
 sep=mean+T(mean);margin_bias=.5*(mean-T(mean))
 spread=avg(var)
 out['late_bias']=margin_bias.astype('f')
 out['strength']=(sep**2/(spread+.6)).astype('f')
 for h in HORIZONS:
  nxt=np.minimum(np.arange(25)+h,24)
  ds=a[nxt]-a
  dz=z[nxt]-z
  gain=ds.mean(2);growth=gain+T(gain)
  dv=avg((dz**2).sum(2)/16.)
  corr=avg((dz*z).sum(2)/16.)
  beta=stabilize(corr)/(stabilize(spread)+.17)
  # Only the part that cannot be predicted from the observed margin counts as new discriminative evidence.
  signal=growth-beta*sep
  resid=dv+beta**2*spread-2*beta*corr
  bias=.5*((gain-beta*mean)-T(gain-beta*mean))
  h0=(nxt-np.arange(25)).clip(1)[:,None,None,None,None]
  for key,w in [('speed',signal/np.sqrt(.55*resid+.45*stabilize(resid)+.08)),
          ('fixed',growth/np.sqrt(dv+.08)),('corr',beta),('bias',bias),('sep',signal)]:
   if key in ['speed','fixed']:w=w/h0**.5
   out[key+str(h)]=w.astype('f')
 return out
def generate(s):
 assert s in ALL
 if file_stats(s).exists():return
 tic=time.time()
 xx=history(s)
 assert xx.shape==(18,17,200,25,5)
 x=xx.reshape(18,17,40,5,25,5).transpose(4,0,1,2,3,5).copy()
 m=meta(x);st=moment(x)
 assert all(np.isfinite(w).all() for w in (*m.values(),*st.values()))
 save(file_stats(s),**m,**st)
 print('nested calibration only',s,round(time.time()-tic,2),'s',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:generate(int(s))

