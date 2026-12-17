"""Variance, latency and spatial gain using calibration templates. No post-cutoff signal enters a packet."""
from nonlin600 import *
def fieldpath(s):return Path(f'cache/source{s:02}.npz')
def make_source(s,mode='rollsoft'):
 assert s in ALL
 if fieldpath(s).exists():return
 tic=time.time();setup(901)
 W,v,meta=data(s);out=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));rot=meta['P24'][ix];nu=meta['nu24'][ix]
  obs,q=calibrated(v,rot@W[ix],ix)
  tr=chunked(obs,nu,mode)
  U,c,d=forecast_templates(tr,24)
  # Keep sufficient statistics of the *calibration residuals* only. Raw scores stored separately.
  h=U[:,None,None]@tr
  mean=h.mean(1);res=(h-mean[:,None]).view(len(ix),17,40,5,24,-1)
  tplo=U[:,None]@chunked(q,nu,mode)
  # Signal templates without the unsmoothed bias of the sample mean.
  motion=src.regression(src.regressor(160,20,'many'),mean.unflatten(1,(40,5)),.0062)
  y=mean.unflatten(1,(40,5))
  c2=motion.mean(2)
  # Role-independent noise scale over 20-ms increments and spatial components.
  var=res.square().mean(1)*(17/16)
  summaries=(var.unflatten(-1,(28,5)).mean(-1))
  out.append(dict(Q=tplo,mu=mean,ct=c,d=d,csm=c2,basis=U,variance=summaries))
  del obs,q,tr,res,h
 save(fieldpath(s),**{k:t.cat([y[k] for y in out]).cpu().numpy() for k in out[0]})
 print('source',s,round(time.time()-tic,2),flush=True)
def spatial(s,rank=15):
 with np.load(fieldpath(s)) as f:
  a={k:gpu(f[k][...,:rank,:]) for k in ['Q','ct','d','mu','variance','csm']}
 return a
def packet(x):
 m=x.size(-1)
 return x.reshape(*x.shape[:-1],m//5,5).sum(-1)
def speed(y):
 return .5*(t.nn.functional.pad(y,(0,1))[...,1:]-t.nn.functional.pad(y,(1,0))[...,:-1])
def match_data(y,c,d,g):
 n,h,r,k=y.shape
 idx=t.arange(n*h,device='cuda')
 val,rev=t.unique(g+idx[None]*40,return_inverse=True)
 who=val//40;patch=val%40;b=who//h
 q=y.flatten(0,1)[who,None];a=c[b,patch,None];v=d[b,patch]
 return q,a,v,rev,b,patch
def gather(x,rev):
 return x[rev,:,t.arange(rev.size(0),device='cuda')[:,None]+3]
def terms(obs,u,v):
 return t.stack([packet(obs*u),packet(obs*v),packet(u*u),packet(v*v),packet(u*v)],-1)
@t.jit.script
def recursion(f:t.Tensor,A:float,B:float,rho:float):
 # Closed-form 2x2 state filter, one update per 5-sample packet. f is [packet,5,...].
 a=1.+t.zeros_like(f[0,0]);b=a
 m=t.zeros_like(a);n=m;c=m;total=m
 out=t.jit.annotate(list[t.Tensor],[])
 for i in range(f.size(0)):
  z=f[i]
  u=z[0]*A;v=z[1]*B;p=z[2]*(A*A);q=z[3]*(B*B);e=z[4]*(A*B)
  y=u-m*p-n*e;x=v-n*q-m*e
  # precision increment for two latent state components
  d=(a*b-c*c).clamp_min(1.e-14)
  det=(1.+a*p+b*q+2*c*e+d*(p*q-e*e)).clamp_min(1.e-12)
  h=(a+d*q)/det;j=(b+d*p)/det;k=(c-d*e)/det
  dm=h*y+k*x;dn=k*y+j*x
  total=total+.5*(y*dm+x*dn-det.log()+m*(u+y)+n*(v+x))
  out.append(total)
  a=(1.-rho*rho)+rho*rho*h
  b=(1.-rho*rho)+rho*rho*j
  c=rho*rho*k
  m=rho*(m+dm);n=rho*(n+dn)
 return t.stack(out)
def pool(f,mode):
 # [trial,dir,axis,packet,5]
 if mode=='joint':f=f.sum(2,keepdim=True)
 elif mode=='separate':pass
 elif mode=='bands':f=t.stack([f[:,:,:2].sum(2),f[:,:,2:5].sum(2),f[:,:,5:].sum(2)],2)
 elif mode=='leading':f=f[:,:,:4]
 else:raise ValueError(mode)
 return f.permute(3,4,0,1,2).contiguous()
def corrections(q,c,d,rev,modes,selection=None):
 N=q.shape[0]
 z=c+d;diff=q-z
 res={}
 for key,(u,v) in (('shared',(c,speed(c))),('stim',(z,speed(z))),('aim',(d,speed(d))),('contrast',(c,d))):
  if selection and key not in selection:continue
  cond=terms(diff,u.expand_as(diff),v.expand_as(diff))
  for mode in modes:
   f=pool(cond,mode)
   for j,(A,B,rho) in enumerate([(.34,1.45,1.),(.35,1.28,.84),(.55,2.1,.71),(.5,0.,.90),(.20,2.1,.94)]):
    if key=='contrast':B*=.32
    delta=recursion(f,A,B,rho).sum(-1).permute(1,2,0)
    a=gather(delta,rev)
    res[f'{key}_{mode}_{j}']=center(a,-1)
 return res
@t.inference_mode()
def run(s,tag='state'):
 scopes(s);setup(432);tic=time.time()
 a=spatial(s);g=currentg(s)
 q,c,d,r,b,p=match_data(a['Q'],a['ct'],a['d'],g)
 assert q.shape[-1]==140
 out=corrections(q,c,d,r,['joint','bands','separate','leading'])
 evalbank(s,out,tag)
 print('state',s,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for i in sys.argv[1:]:
  s=int(i);make_source(s)
  if s in DEV:run(s)

