"""Shared gaze-relative field plus a personalized empirical basis from development donors only."""
from retfield import *
import math
def configure():t.set_float32_matmul_precision('highest')
def donorpath(s):return Path(f'cache/basis{s:02}.npz')
@t.inference_mode()
def donor(s):
 assert s in groups['dev'];configure()
 if donorpath(s).exists():return
 raw=gpu(src.eeg(s))
 model=inn.gen(raw,[0],OP)
 model['m']=(17.*model['m']+model['y'])/18.
 u=inn.spatial_filter(model,inn.from_core(model),12,frac=.94)
 dr=(u[:,None]@model['m']).unflatten(1,(40,5))
 b=dr.mean(2);d=ctr(dr,2)
 # A fitted contrast, plus locally smoothed residuals preserve the donor time course.
 ret=regress(d,'retinal',model['dt'])
 other=src.regression(src.regressor(160,20,'many'),dr,.008)
 _,tgt=src.axes_decomposition(other,order='damped',strength=.61)
 mean=b*.45+.55*(u[:,None,None]@inn.from_core(model)).mean(2)
 save(donorpath(s),base=mean[0].cpu().numpy(),ret=ret[0].cpu().numpy(),tgt=tgt[0].cpu().numpy(),raw=d[0].cpu().numpy())
 print('donor',s,'saved')
def format_design(u):return u.transpose(-1,-2).reshape(-1,u.size(-2)).contiguous()
def design2(s,mode='full'):
 # Temporal and screen structure shared by all electrodes. Each dev recipient excluded as a donor.
 donors=[i for i in groups['dev'] if i!=s]
 sx=[dict(np.load(donorpath(i))) for i in donors]
 parts=[]
 for u in sx:
  b=gpu(u['base'])
  dr=.27*gpu(u['ret'])+.60*gpu(u['tgt'])+.13*gpu(u['raw'])
  if mode=='perm':
   # Same donor waveforms, fixed within-patch random relabelling.
   perm=np.stack([np.random.default_rng(10001+i).permutation(5) for i in range(40)])
   dr=dr[t.arange(40,device=device)[:,None],longs(perm)]
  if mode=='cross':dr=dr+.35*b[:,None]
  z=dr-dr.mean(0,keepdim=True)*.72
  for shift,weight in [(0,1.),(-3,.50),(3,.50)]:
   f=z.roll(shift,-1)
   if shift<0:f[...,shift:]=0
   if shift>0:f[...,:shift]=0
   parts.append(format_design(f)*weight)
 H=t.cat(parts,-1)
 return H*(4/len(sx))**.5
@functools.lru_cache(None)
def physical(mode='full'):
 u=gpu(phi(20,'own' if mode=='own' else 'retinal'))
 z=u.reshape(28000,-1)
 # More flexible common envelope and cross-frequency interaction dictionary.
 a=src.regressor(160,20,'many')
 X=a-a.mean(0,keepdims=True)
 # Use a low-rank temporal basis for complex waveform modulation.
 U,S,V=t.linalg.svd(X.flatten(0,1).double(),full_matrices=False)
 H=(U[:,:92]*S[:92]).float().reshape(40,140,-1)
 if mode=='own':return z
 axes=gpu([[1,0,-1,0,0],[0,1,0,-1,0],[1,-1,1,-1,0],[-1,-1,-1,-1,4]]).T
 axes=axes/axes.norm(dim=0)
 new=t.einsum('gtk,da->gdtak',H,axes).reshape(28000,-1)
 return t.cat([z,.26*new],1)
def make(H,reg):
 G=H.T@H;L=t.linalg.cholesky((G.double()+G.T.double())*.5+reg*t.eye(len(G),device=device,dtype=t.float64))
 return H,t.cholesky_solve(H.T.double(),L).float()
def designs(s):
 pers=physical();A=design2(s)
 active={
  'detail':make(pers,42.),
  'latent':make(t.cat([pers,2.25*A],1),55.),
  'latstrong':make(t.cat([pers,6.*A],1),100.),
  'data':make(A,4.),
  'joint':make(t.cat([pers,2.25*design2(s,'cross')],1),55.),
  'latent_perm':make(t.cat([pers,2.25*design2(s,'perm')],1),55.),
  'lr':make(t.cat([physical('own'),2.25*A],1),55.)
 }
 return active
def decode(dr,P):
 H,T=P
 x=dr.transpose(-1,-2)
 z=H@(T@x.reshape(len(x),-1,x.shape[-1]))
 return ctr(z.view(x.shape).transpose(-1,-2),2)
def center_fit(model,U):
 mu=(U[:,None]@model['m']).unflatten(1,(40,5));d=ctr(mu,2);ct=mu.mean(2)
 sm=(U[:,None,None]@inn.from_core(model)).mean(2)
 return d,ct,sm
def coords(model,designs):
 U=inn.spatial_filter(model,inn.from_core(model),36,frac=.94)
 dr,ct,sm=center_fit(model,U)
 bank={}
 for key,T in designs.items():
  x=dr if key!='joint' else dr+.35*ctr(ct,1)[:,:,None]
  bank[key]=decode(x,T)
 bank['separate']=bank['latent'].clone()
 bank['separate'][:,:,-1]=bank['latstrong'][:,:,-1]
 bank['separate']=ctr(bank['separate'],2)
 return U,ct,sm,bank
def trunc(bank,n):
 return {key:v[...,-n:,:] for key,v in bank.items()}
def score(model,g,designs):
 U,ct,sm,bank=coords(model,designs)
 q=U[:,None]@model['y']
 n=14
 z=evidence(q[:,:,-n:],g,ct[:,:,-n:],trunc(bank,n),20)
 for cnt in (6,10,22,36):
  keys=['latent','latstrong']
  for key,v in evidence(q[:,:,-cnt:],g,ct[:,:,-cnt:],trunc({k:bank[k] for k in keys},cnt),20).items():
   z[key+str(cnt)]=v
 zs=evidence(q[:,:,-n:],g,sm[:,:,-n:],trunc({'smooth':bank['latent']},n),20)
 z.update(zs)
 return z
def p2(s):return Path(f'cache/aug{s:02}.npz')
@t.inference_mode()
def compute2(s,allow=False):
 configure()
 assert s in groups['dev'] or allow and Path('locks/model.json').exists()
 if p2(s).exists():return
 tic=time.time();raw=gpu(src.eeg(s));Ds=designs(s)
 pg=longs(np.load(f'cache/full{s:02}.npz')['g'])
 out=[]
 for j in range(0,18,6):
  blocks=list(range(j,j+6));g=pg[:,j*200:(j+6)*200]
  model=inn.gen(raw,blocks,OP)
  z=score(model,g,Ds)
  out.append(z)
  print(s,j+6,round(time.time()-tic,2),'sec',round(t.cuda.max_memory_allocated()*1.e-9,2),'GB',flush=True)
  del model
 arr={key:t.cat([d[key] for d in out],1).cpu().numpy() for key in out[0]}
 assert all(z.shape==(25,3600,5) and np.isfinite(z).all() for z in arr.values())
 save(p2(s),**arr)
if __name__=='__main__':
 for sid in groups['dev']:donor(sid)
 for sid in groups['dev']:compute2(sid)
