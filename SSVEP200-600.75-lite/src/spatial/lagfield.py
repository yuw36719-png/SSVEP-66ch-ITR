"""Hypotheses over latency, common and directional gains. A suffix of the calibration template is legal. Online EEG is always truncated."""
from retfield import *
import field2 as f2
def p3(s,tag='lag'):return Path(f'cache/{tag}{s:02}.npz')
def prepare(model,mode):
 U=inn.spatial_filter(model,inn.from_core(model),66,frac=.94).flip(1)
 d,ct,sm=f2.center_fit(model,U)
 # For gains/latency estimate response shape using common and gaze-dependent calibration.
 reg=regress(d,mode,20)
 motion=src.regression(src.regressor(160,20,'many'),d,.0062)
 _,tgt=src.axes_decomposition(motion,order='damped',strength=.61)
 return U,.28*ct+.72*sm,.62*reg+.38*tgt,reg
def sufficient(model,g,mode='retinal'):
 U,c,d,ref=prepare(model,mode)
 q=U[:,None]@model['y']
 b,n,r,k=q.shape
 idx=t.arange(n*b,device=device)
 unq,inv=t.unique(idx[None]*40+g,return_inverse=True)
 rec=unq//40;pg=unq%40;bl=rec//n
 endpoints=longs(np.arange(25)*5+19)
 x=q.flatten(0,1)[rec]
 # Per-lag linear and quadratic terms for three disjoint spatial subspaces.
 bins=[(0,6),(6,16),(16,40),(40,66)]
 def moments(obs,cent,rel):
  # Time never reduced until the cutoff-specific cumulative sum.
  def sums(x):
   z=x.sum(-2).cumsum(-1)
   return z[inv,:,endpoints[:,None]]
  ac=sums(obs*cent)
  cc=sums(cent*cent)
  ad=sums(obs*rel)
  cd=sums(cent*rel)
  dd=sums(rel*rel)
  out=t.stack([ac.expand_as(ad),cc.expand_as(ad),ad,cd,dd],-1)
  return out
 allstats=[]
 for lag in [-5,-3,-2,-1,0,1,2,3,5]:
  i=(t.arange(k,device=device)-lag)
  legal=((i>=0)&(i<k)).float()
  j=i.clamp(0,k-1)
  cl=c[:,:,:,j]*legal; dl=d[:,:,:,:,j]*legal
  by=[]
  for lo,hi in bins:
   obs=x[:,None,lo:hi]
   cent=cl[bl,pg,None,lo:hi]
   rel=dl[bl,pg,:,lo:hi]
   by.append(moments(obs,cent,rel))
  allstats.append(t.stack(by,-2))
 st=t.stack(allstats,-3)
 return st
def evaluate(st):
 # st: steps x trial x 5 x lag x space x term
 result={}
 delay=gpu([-5,-3,-2,-1,0,1,2,3,5])
 for name,weights in [('high',[1.,0.,0.,0.]),('mid',[1.,1.,0.,0.]),('all',[1.,1.,.52,.17])]:
  ac,cc,ad,cd,dd=(st*gpu(weights)[...,None]).sum(-2).unbind(-1)
  mid=4
  base=ad-cd-.5*dd
  result[name+'0']=ctr(base[...,mid])
  for sigma,temp in [(1.,.64),(2.,.36)]:
   prior=-.5*(delay/sigma)**2
   tag=name+str(int(sigma))
   main=ac-.5*cc
   def lmean(v):return t.logsumexp(v*temp+prior,-1)/temp
   result[tag+'post']=ctr(lmean(base+main))
   result[tag+'common']=ctr((base*(temp*main+prior).softmax(-1)).sum(-1))
   amp=gpu([.4,.7,1.,1.3,1.6])
   Am=-.5*((amp-1.)/.37)**2
   ll=(ac+ad)[...,None]*amp-.5*(cc+2*cd+dd)[...,None]*amp.square()
   result[tag+'gain']=ctr(t.logsumexp((temp*ll+prior[:,None]+Am).flatten(-2),-1)/temp)
   # Distinct directional reliability (possible small lateral offset toward the centre).
   Av=-.5*((amp-.9)/.46)**2
   ld=main[...,None]+(ad-cd)[...,None]*amp-.5*dd[...,None]*amp.square()
   result[tag+'dir']=ctr(t.logsumexp((temp*ld+prior[:,None]+Av).flatten(-2),-1)/temp)
 return result
@t.inference_mode()
def compute(s,allow=False):
 f2.configure();assert s in groups['dev'] or allow and __import__('portable').approved(__file__)
 if p3(s).exists():return
 start=time.time()
 raw=gpu(src.eeg(s));pg=longs(np.load(f'cache/full{s:02}.npz')['g'])
 out=[];allstat=[]
 for j in range(0,18,6):
  blocks=list(range(j,j+6));g=pg[:,j*200:(j+6)*200]
  model=inn.gen(raw,blocks,OP)
  st=sufficient(model,g)
  z=evaluate(st);out.append(z)
  allstat.append(st.cpu().numpy())
  print('lag components',s,j+6,round(time.time()-start,2),'sec',round(t.cuda.max_memory_allocated()*1.e-9,2),'GB',flush=True)
  del model,st
 arr={key:t.cat([d[key] for d in out],1).cpu().numpy() for key in out[0]}
 assert all(z.shape==(25,3600,5) and np.isfinite(z).all() for z in arr.values())
 save(p3(s,'lterms'),x=np.concatenate(allstat,axis=1))
 save(p3(s),**arr)
if __name__=='__main__':
 for sid in groups['dev']:compute(sid)
