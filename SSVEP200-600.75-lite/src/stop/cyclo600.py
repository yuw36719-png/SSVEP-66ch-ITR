"""Cyclostationary directional covariance. The stimulus list is public to the decoder. All comparisons are between directions sharing one frequency and phase.
Independent fitted covariance functions use the other 17 repeats. Query factors at lag h always end at the current sample or earlier.
"""
from covar600 import *
from train600 import device
from functools import lru_cache
@lru_cache(None)
def dictionary(lag,style):
 # Mean phase of a calibration cross-product with positive lag.
 r=np.arange(lag,140)
 sec=(20+r-.5*lag)/250.
 f=src.F;ph=src.PH
 if style=='sham':
  perm=np.random.default_rng(1076).permutation(40)
  f=f[perm];ph=ph[perm]
 phase=2*np.pi*f[:,None]*(sec[None,:]-.14)+ph[:,None]
 basis=[]
 def feature(v):
  w=np.broadcast_to(v,phase.shape)
  basis.append(w-w.mean(0,keepdims=True))
 def harmonic(h):
  for x in [np.sin(h*phase),np.cos(h*phase)]:
   feature(x);feature(x*(f[:,None]-11.9)/5.)
   for loc in (.125,.210,.350,.515):
    feature(.8*x*np.exp(-.5*((sec-loc)/(.055 if loc<.25 else .090))**2)[None])
 if style in ('harm','sham','solo','cross'):
  for h in ([1] if style=='solo' else [1,2,3,4]):harmonic(h)
 elif style=='freq':
  x=(f[:,None]-11.9)/4.
  for y in (x,x*x,np.cos(.87*f[:,None]),np.sin(.87*f[:,None]),np.cos(2.*f[:,None]),np.sin(2.*f[:,None])):
   feature(y)
   for loc in [.14,.225,.40,.515]:
    feature(.8*y*np.exp(-.5*((sec-loc)/.10)**2)[None])
 elif style=='position':
  x=np.arange(40)%8/3.5-1;y=np.arange(40)//8/2.-1
  for v in [x,y,x*y,x*x,y*y]:
   feature(v[:,None])
   for loc in [.14,.225,.40,.515]:feature(v[:,None]*np.exp(-.5*((sec-loc)/.10)**2)[None])
 else:raise KeyError(style)
 H=np.stack(basis,-1).reshape(40*len(sec),-1)
 P=np.linalg.solve(H.T@H+.087*len(H)*np.eye(H.shape[-1]),H.T)
 return gpu(H),gpu(P)
def region(q,c,d,g,p):
 n=q.size(1)
 who,rev=t.unique(g+40*t.arange(g.shape[1],device=device)[None],return_inverse=True)
 i=who//40;row=i//n;b=who%40
 residual=q.flatten(0,1)[i,None,:p]-c[row,b,None,:p]-d[row,b,:,:p]
 return (i//n)*40+b,rev,residual.transpose(-2,-1)
def products(res,y,c,d,g,p,styles,kmax=24):
 b=res.size(0);keys,rev,z=region(y,c,d,g,p)
 r=res.unflatten(2,(40,5))[:,:,:,:,:p].permute(0,2,3,5,1,4).contiguous()
 # r is [fold, patch, direction, sample, calibration, spatial coordinate].
 result={}
 for lag in range(kmax+1):
  n=140-lag
  R=r[:,:,:,lag:].mT@r[:,:,:,:n]/16.
  motion=R-R.mean(2,keepdim=True)
  for label,S in [('dir',motion),('common',R.mean(2,keepdim=True))]:
   nd=S.size(2)
   normalized=S.permute(1,3,0,2,4,5).reshape(40*n,-1)
   for style in styles:
    H,P=dictionary(lag,style)
    u=H@(P@normalized)
    q=u.view(40,n,b,nd,p,p).permute(2,0,3,1,4,5).flatten(0,1)[keys]
    inc=(z[:,:,lag:].unsqueeze(-2)@q@z[:,:,:n].unsqueeze(-1)).squeeze(-1).squeeze(-1)
    if not lag:inc=.5*(inc-q.diagonal(dim1=-2,dim2=-1).sum(-1))
    inc=center(inc,1)
    for tau in [5,16]:
     name=style+'_'+label+'_'+str(p)+'_'+str(tau)
     if name not in result:result[name]=t.zeros_like(z[...,0])
     result[name][...,lag:]+=inc*float(np.exp(-.5*(lag/tau)**2))
 return {key:val.cumsum(-1)[rev,:,t.arange(len(rev),device=device)[:,None]*5+19] for key,val in result.items()}
@t.inference_mode()
def run(s):
 assert s in DEV;setup(19);tic=time.time()
 W,u,meta=data(s);g=currentg(s);rows=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));tr,q=calibrated(u,meta['P24'][ix]@W[ix],ix)
  features=process(tr,q,meta['nu24'][ix],meta['med24'][ix])
  piece=g[:,start*200:(start+3)*200];out={}
  for k,style in [(5,['harm','solo','sham','freq','position']),(9,['harm','sham','freq'])]:
   out.update(products(*features,piece,k,style))
  rows.append(out)
  if not start:print(s,'first batch',round(time.time()-tic,2),flush=True)
 result={k:t.cat([a[k] for a in rows],1) for k in rows[0]}
 evalbank(s,result,'cyclo')
 print('completed',s,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for i in sys.argv[1:]:run(int(i))
