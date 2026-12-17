"""Pair-adapted spatial precision over 66 sensors, with coordinate-specific controls."""
from retfield import *
import field2 as f2
import lagfield as lag
def pairpath(s):return Path(f'cache/edges{s:02}.npz')
def basis():
 i,j=t.triu_indices(5,5,1,device=device)
 H=t.eye(5,device=device)
 return i,j,H[i]-H[j]
def precision(model):
 # Each transform whitens the within-target innovations learned with 17 blocks.
 cov=model['R'].double()
 I=t.eye(66,dtype=t.float64,device=device)
 A=t.linalg.solve_triangular(t.linalg.cholesky(.5*(cov+cov.mT)+.008*I),I,upper=False).float()
 return A
def calibrated(model,mode='retinal'):
 U=precision(model)
 d,c,sm=f2.center_fit(model,U)
 ret=regress(d,mode,20)
 rich=src.regression(src.regressor(160,20,'many'),d,.0062)
 _,tgt=src.axes_decomposition(rich,order='damped',strength=.61)
 base=.25*c+.75*sm
 return U,base,ret,.55*ret+.45*tgt
def fit_weights(dr):
 i,j,E=basis()
 u=dr[:,:,i]-dr[:,:,j]
 C=(u@u.mT).mean(1)
 S=C.mean(1,keepdim=True)
 # Estimate the center-vs-ring component without contaminating it with an unrelated opposite pair.
 sm=(dr[:,:,4]-dr[:,:,:4].mean(2))
 c=(sm@sm.mT).mean(1,keepdim=True)
 vert=dr[:,:,1]-dr[:,:,3];hor=dr[:,:,0]-dr[:,:,2]
 vx=(vert@vert.mT).mean(1,keepdim=True)
 hx=(hor@hor.mT).mean(1,keepdim=True)
 dv=(E[:,1]-E[:,3]).square()[None,:,None,None]
 dh=(E[:,0]-E[:,2]).square()[None,:,None,None]
 dc=(j==4).float()[None,:,None,None]
 symbolic=.5*(dv*vx+dh*hx)+1.2*dc*c+.15*S
 short=u[...,:54]
 early=(short@short.mT).mean(1)*(140./54)
 def proj(W,k=10,method='hard'):
  eig,V=t.linalg.eigh(W.double())
  V=V[...,-k:]
  if method=='hard':return (V@V.mT).float()
  a=eig[...,-k:].clamp_min(0)
  gain=((a-eig[...,32:33]).clamp_min(.0)/(a+eig[...,32:33].clamp_min(.0001)))
  return ((V*gain[...,None,:])@V.mT).float()
 p=proj(.86*C+.14*S,9)
 orient=proj(symbolic,9)
 return dict(shared=proj(S,12),specific=p,symbolic=orient,concentrated=proj(.9*C+.1*S,5),
     centers=proj(t.where(dc>0,.48*C+1.1*c+.1*S,.3*C+.7*S),9),
     flexible=proj(.75*C+.25*S,23,'soft'),graph=proj(.3*S+.7*symbolic,22,'soft'),
     temporal=proj(.78*early+.22*C,9),wrong=p[:,longs([4,2,8,7,5,9,0,1,3,6])])
def pair_scores(q,g,c,d,Ps):
 # Every relation reads the same prefix. Compute a signed log odds and exact reverse by negation.
 i,j,E=basis()
 b,n,r,k=q.shape
 tags,iv=t.unique(g+t.arange(b*n,device=device)[None]*40,return_inverse=True)
 idx=tags//40;block=idx//n;patch=tags%40
 ends=longs(np.arange(25)*5+19)
 delta=d[:,:,i]-d[:,:,j]
 mid=.5*(d[:,:,i]+d[:,:,j])
 obs=q.flatten(0,1)[idx]-c[block,patch]
 z={}
 for name,P in Ps.items():
  u=P[:,None]@delta
  const=(u*mid).sum(-2)
  v=(u[block,patch]*obs[:,None]).sum(-2)-const[block,patch]
  val=v.cumsum(-1)[iv,:,ends[:,None]]
  z[name]=val
 return z
def nodes(edges):
 i,j,E=basis()
 return edges@E/5
@t.inference_mode()
def compute5(s,allow=False):
 f2.configure()
 assert s in groups['dev'] or allow and __import__('portable').approved(__file__)
 if pairpath(s).exists():return
 tic=time.time();raw=gpu(src.eeg(s))
 pg=longs(np.load(f'cache/full{s:02}.npz')['g'])
 out=[]
 for b in range(0,18,3):
  blocks=list(range(b,b+3));g=pg[:,b*200:(b+3)*200]
  model=inn.gen(raw,blocks,OP)
  U,c,ret,d=calibrated(model)
  q=U[:,None]@model['y']
  Ps=fit_weights(d)
  z=pair_scores(q,g,c,d,Ps)
  z.update({'self'+k:v for k,v in pair_scores(q,g,c,ret,{'specific':Ps['specific'],'shared':Ps['shared']}).items()})
  out.append(z)
  if b%6==3:print('edges',s,b+3,round(time.time()-tic,2),'sec',round(t.cuda.max_memory_allocated()*1.e-9,2),'GB',flush=True)
  del model,q
 full={key:t.cat([d[key] for d in out],1) for key in out[0]}
 arr={'proj'+k:nodes(v).cpu().numpy() for k,v in full.items()}
 save(pairpath(s),**{k:v.cpu().numpy() for k,v in full.items()})
 assert all(z.shape==(25,3600,5) and np.isfinite(z).all() for z in arr.values())
 save(Path(f'cache/epred{s:02}.npz'),**arr)
if __name__=='__main__':
 for id in groups['dev']:compute5(id)
