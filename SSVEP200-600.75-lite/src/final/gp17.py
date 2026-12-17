"""Training-conditioned residual covariance functions. Hypotheses are defined on the template, never on the true query."""
from drift17 import *
from covar600 import src
from cyclo600 import region
def basis(c,d,kind,lag,n0):
 # [batch,40,5,time,variables]. A variance perturbation can depend on stimulus waveform and spatial response.
 n=140-lag
 z=c[:,:,None]+d
 def norm(w):
  u=w[...,:n0,:].transpose(-1,-2)
  return u/u.square().mean((1,2,3),keepdim=True).sqrt().clamp_min(.04)
 b=len(z)
 def pack(X,Y):
  return (X[...,None]*Y[...,None,:]).flatten(-2)
 if kind.startswith('phase'):
  sec=(20+np.arange(n)+lag*.5)/250.-.14
  angle=gpu(src.F[:,None]*2*np.pi*sec[None]+src.PH[:,None])[None,:,None,:,None]
  h=gpu([1,2,3,4])
  z0=t.cat([(angle*h).sin(),(angle*h).cos()],-1)
  H=t.cat([z0,z0*gpu((src.F-11.9)/4)[None,:,None,None,None]],-1)
  q=norm(d)[...,:n,:]
  return t.cat([q,norm(d)[...,lag:,:],pack(q[...,:2],H[...,:8])],-1)
 w=norm(d if kind=='contrast' else z)
 a=w[...,lag:,:];h=w[...,:n,:]
 if kind=='linear':return t.cat([a,h],-1)
 if kind=='power':return pack(a,h)
 if kind=='contrast':
  e=norm(c[:,:,None])
  return t.cat([pack(a,h),pack(e[...,lag:,:],h)+pack(a,e[...,:n,:])],-1)
 if kind=='common':
  e=norm(c[:,:,None])
  return t.cat([pack(e[...,lag:,:],e[...,:n,:]),e[...,lag:,:],e[...,:n,:]],-1)
 if kind=='delay':
  x=norm(t.diff(z,dim=-1,prepend=z[...,:1]))
  return pack(x[...,lag:,:],x[...,:n,:])
 raise KeyError(kind)
def apply(re,y,c,d,g,p=6,types=('linear','power','contrast','common','delay','phase'),kmax=33):
 b=len(y);keys,rev,q=region(y,c,d,g,p)
 r=re.unflatten(2,(40,5))[:,:,:,:,:p].permute(0,2,3,5,1,4).contiguous()
 outs={}
 def store(k,v,lag):
  target=v.flatten(0,1)[keys]
  if target.size(1)==1:target=target.expand(-1,5,-1,-1,-1)
  z=(q[:,:,lag:].unsqueeze(-2)@target@q[:,:,:140-lag].unsqueeze(-1))[...,0,0]
  if lag==0:z=.5*(z-target.diagonal(dim1=-2,dim2=-1).sum(-1))
  z=center(z,1)
  for tau in (7,24):
   name=k+'_'+str(tau)
   if name not in outs:outs[name]=t.zeros_like(q[...,0])
   outs[name][...,lag:]+=float(np.exp(-.5*(lag/tau)**2))*z
 for lag in range(kmax+1):
  n=140-lag
  raw=r[:,:,:,lag:].mT@r[:,:,:,:n]/16.
  for kind in types:
   common=kind=='common'
   H=basis(c,d,kind,lag,4)
   feat=center(H,1 if common else 2)
   S=center(raw.mean(2,keepdim=True),1) if common else center(raw,2)
   F=feat.flatten(1,3)
   mat=F.mT@F
   lam=.24*F.size(1)
   u=F@t.linalg.solve(mat+lam*t.eye(F.size(-1),device='cuda'),F.mT@S.flatten(1,3).flatten(-2))
   store(kind,u.reshape_as(S),lag)
 return {k:v.cumsum(-1)[rev,:,t.arange(len(rev),device='cuda')[:,None]*5+19] for k,v in outs.items()}
@t.inference_mode()
def generate(s,kind='gp',fn=apply):
 check(s);setup(810);start=time.time()
 if path(s,kind).exists():return
 W,u,m=data(s);g=lng(get(s)['g']);a=[]
 for j in range(0,18,3):
  ix=list(range(j,j+3));x,q=calibrated(u,m['P24'][ix]@W[ix],ix)
  tr,y,c,d=observation(x,q,m['nu24'][ix],m['med24'][ix])
  a.append(fn(tr-tr.mean(1,keepdim=True),y,c,d,g[:,j*200:(j+3)*200]))
  if j==0:print('first',kind,s,round(time.time()-start,2),flush=True)
 z={k:t.cat([v[k] for v in a],1).cpu().numpy() for k in a[0]}
 assert all(np.isfinite(x).all() for x in z.values())
 save(path(s,kind),**z)
 print('end',kind,s,len(z),round(time.time()-start,2),flush=True)
if __name__=='__main__':
 for j in DEV:generate(j)
