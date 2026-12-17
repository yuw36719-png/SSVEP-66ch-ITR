"""Personal calibration. The only online inputs are a prefix and current patch hypothesis."""
from baseline import *
import torch as t, time, sys, functools
import arbank5 as src, innovation as inn
device='cuda'
t.backends.cuda.matmul.allow_tf32=False
def gpu(x):return t.as_tensor(x,dtype=t.float32,device=device)
def longs(x):return t.as_tensor(x,dtype=t.int64,device=device)
OP=dict(kind='d1',reg=.00027,order=20)
RANK=16
def ctr(x,axis=-1):return x-x.mean(axis,keepdim=True)
def phi(dt=20,mode='retinal'):
 # Deterministic design, known stimulus schedule only. Rows are (patch, gaze, time).
 g=np.arange(40);xy=np.stack([g%8,g//8],1); tau=np.arange(dt,160)/250
 dirs=np.array([[1,0],[0,1],[-1,0],[0,-1],[0,0]],float)
 gaze=dirs*36/194
 rng=np.random.default_rng(20261214)
 def wave(F,P,order,lags):
  bank=[]
  for lag in lags:
   rel=tau-lag
   env=np.clip(.5+rel/.065,0,1)*np.clip(.5+(.50-rel)/.065,0,1)
   z=(2*np.pi*F[:,None]*rel[None]+P[:,None])[:,:,None]*np.arange(1,order+1)
   bank.extend([env[None,:,None]*np.cos(z),env[None,:,None]*np.sin(z)])
  return np.concatenate(bank,axis=-1)
 main=wave(src.F,src.PH,4,[.085,.123,.165,.225])
 drift=(src.F-11.9)/4
 temp=np.exp(-.5*((tau[:,None]-np.arange(.075,.65,.035))/.022)**2)
 shape=np.concatenate([main,.48*main*drift[:,None,None],np.broadcast_to(temp[None]*1.4,(40,*temp.shape))],-1)
 axes=np.array([[1,0,-1,0,0],[0,1,0,-1,0],[1,-1,1,-1,0],[-1,-1,-1,-1,4]],float).T
 axes/=np.linalg.norm(axes,axis=0)
 own=np.einsum('gtk,da->gdtak',shape,axes).reshape(40,5,len(tau),-1)
 if mode=='own':return own
 # Same candidate patch. Neighbour fields sample continuous functions in gaze coordinates.
 rel=xy[None,None,:,:]-xy[:,None,None,:]-gaze[None,:,None,:]
 keep=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)
 keep=(keep>0)&(keep<=2.01)
 centers=np.array([[0,0],[.68,0],[-.68,0],[0,.68],[0,-.68],[.85,.85],[.85,-.85],[-.85,.85],[-.85,-.85]])
 diff=rel[:,:,:,None,:]-centers[None,None,None,:,:]
 basis=np.exp(-.5*(diff**2).sum(-1)/.52**2)*keep[:,None,:,None]
 basis-=basis.mean(1,keepdims=True)
 if mode=='shuffle_pos':
  for j in range(40):basis[j]=basis[j,rng.permutation(5)]
 if mode=='free':
  for j in range(40):
   # Unstructured control with the same rank and number of regression coefficients.
   rot=axes@np.linalg.qr(rng.standard_normal((4,4)))[0]@axes.T
   basis[j]=(rot@basis[j].reshape(5,-1)).reshape(basis[j].shape)
 order=rng.permutation(40)
 f=src.F[order] if mode in ['shuffle_f','shuffle_joint'] else src.F
 p=src.PH[order] if mode in ['shuffle_p','shuffle_joint'] else src.PH
 neigh=wave(f,p,3,[.092,.128,.183])
 field=np.einsum('gdjb,jtk->gdtbk',basis,neigh,optimize=True).reshape(40,5,len(tau),-1)
 return np.concatenate([own,1.30*field],-1)
@functools.lru_cache(None)
def dictionary(mode,dt):
 z=phi(dt,mode)
 H=gpu(np.ascontiguousarray(z.reshape(-1,z.shape[-1]))).double()
 s=H.T@H
 # Keep one common regularization scale for all ablations.
 I=t.eye(len(s),device=device,dtype=t.float64)
 fit=t.linalg.cholesky(s+95*I)
 return H.float(),t.cholesky_solve(H.T,fit).float()
def regress(dr,mode,dt):
 H,P=dictionary(mode,dt)
 x=dr.transpose(-1,-2)
 z=H@(P@x.reshape(len(x),-1,x.shape[-1]))
 return ctr(z.view(x.shape).transpose(-1,-2),2)
def graph_operator(model,U):
 # Map innovation coordinates back to 66 electrode units for a calibration-only signed graph.
 W=model['W'][:,:,-66:].double()
 M=t.linalg.inv(W)
 vert=M.float()[:,None]@model['m']
 dr=ctr(vert.unflatten(1,(40,5)),2).permute(0,3,1,2,4).flatten(2)
 norm=dr.norm(dim=-1,keepdim=True).clamp_min(1.e-5)
 unit=dr/norm
 A=unit@unit.mT
 A.diagonal(dim1=-2,dim2=-1).zero_()
 A=A*(A.abs()>=A.abs().topk(8,dim=-1).values[...,7:8])
 A=(A+A.mT)*.5
 A=A/A.abs().sum(2,keepdim=True).clamp_min(.01)
 idx=longs(np.random.default_rng(2591).permutation(66))
 # Return graph smoothing in the same low-rank coordinates.
 V=U.double()@W*norm.double().mT
 B=(M@U.double().mT)/norm.double()
 return [(V@G.double()@B).float() for G in (A,A[:,idx][:,:,idx])]
def evidence(query,g,center,bank,dt,indices=None):
 # Evaluate each observed (record, patch) once. Only the indicated sample is read from a causal sum.
 b,n,r,k=query.shape
 if indices is None:indices=np.arange(25)
 q=t.arange(b*n,device=device)
 tags,inv=t.unique(g*1+q[None]*40,return_inverse=True)
 who=tags//40; patch=tags%40; fold=who//n
 ends=longs(np.asarray(indices)*5+39-dt)
 assert int(ends.max())<k
 obs=query.flatten(0,1)[who]-center[fold,patch,...,:k]
 result={}
 for key,patterns in bank.items():
  pred=patterns[fold,patch,...,:k]
  z=((obs[:,None]-.5*pred)*pred).sum(-2).cumsum(-1)
  result[key]=ctr(z[inv,:,ends[:,None]])
 return result
def fit(raw,blocks,modes):
 t.set_float32_matmul_precision('highest')
 model=inn.gen(raw,blocks,OP); dt=model['dt']
 U=inn.spatial_filter(model,inn.from_core(model),RANK,frac=.94)
 mu=(U[:,None]@model['m']).unflatten(1,(40,5))
 base=mu.mean(2)
 true=ctr(mu,2)
 bank={key:regress(true,key,dt) for key in modes}
 if 'retinal' in modes:
  A,B=graph_operator(model,U)
  for name,J in [('graph',A),('fakegraph',B)]:
   bank[name]=J[:,None,None]@bank['retinal']
 return model,U,base,bank
def project(model,U,query,n):
 z=inn.stacked(inn.shifted(query,OP['kind'],n),model['times'])
 return U[:,None]@(model['W'][:,None]@z)
def path(s):return Path(f'cache/spatial{s:02}.npz')
MODES=('own','retinal','shuffle_pos','shuffle_f','shuffle_p','shuffle_joint','free')
@t.inference_mode()
def compute(s,allow=False):
 assert s in groups['dev'] or allow and __import__('portable').approved(__file__)
 if path(s).exists():return
 tic=time.time()
 raw=gpu(src.eeg(s))
 assert tuple(raw.shape)==(18,200,66,185)
 with np.load(f'cache/full{s:02}.npz') as x:pg=longs(x['g'])
 assert pg.min()>=0 and pg.max()<40
 out=[]
 for j in range(0,18,6):
  blocks=list(range(j,j+6));g=pg[:,j*200:(j+6)*200]
  model,U,base,bank=fit(raw,blocks,MODES)
  query=U[:,None]@model['y']
  z=evidence(query,g,base,bank,model['dt'])
  out.append(z)
  print('features',s,j+6,'of 18',round(time.time()-tic,2),'sec',round(t.cuda.max_memory_allocated()*1.e-9,2),'GB',flush=True)
  del model,query,bank,U
 arr={key:t.cat([d[key] for d in out],1).cpu().numpy() for key in out[0]}
 assert all(z.shape==(25,3600,5) and np.isfinite(z).all() for z in arr.values())
 save(path(s),**arr)
 print('saved',s,'logit RMS step8', {k:round(float(v[7].std()),2) for k,v in arr.items()})
if __name__=='__main__':
 for sid in sys.argv[1:]:compute(int(sid))
