"""Noise-adaptive spatial evidence for five mutually exclusive direction hypotheses."""
from prior600 import *
def rotor(s):return Path(f'cache/rotation{s:02}.npz')
def polar(x):
 a,b=t.linalg.eigh((x@x.mT).double())
 return ((b*a.rsqrt()[:,None])@b.mT@x.double()).float()
def rotate(x,K,reg=.32,niter=26):
 # x: fold x 66 x pooled time (calibration repeats only). Optimize the power marginal on orthogonal group.
 b,m,n=x.shape;I=t.eye(m,device='cuda')
 p=I.expand(b,m,m);ks=n//K
 obj=[]
 for j in range(niter+1):
  y=p@x;power=y.view(b,m,ks,K).square().mean(-1)
  w=(reg+power).reciprocal()
  obj.append(w.log().mean(2))
  if j==niter:break
  a=(y.view(b,m,ks,K)*w[...,None]).flatten(2)@y.mT/n
  cross=w@power.mT/ks;sc=cross.diagonal(dim1=-2,dim2=-1)
  h=(cross+cross.mT-sc[:,:,None]-sc[:,None]).clamp_min(.05)
  v=(a.mT-a)/(h+.018)
  v=v*(.38/(v.norm(dim=-1).amax(-1).clamp_min(.36)))[:,None,None]
  if j>niter-6:v*=.40
  p=t.linalg.solve(I-.5*v,(I+.5*v)@p)
 p=polar(p)
 power=(p@x).view(b,m,ks,K).square().mean(-1)
 # Scale estimated from the 17 calibration blocks; regularization discounts the chi-square noise of each chunk.
 med=power.median(2).values
 var=(power/(med[:,:,None]+.08)).clamp_max(6.).log().nan_to_num().clamp(-5,4).var(2)
 var=(var-2/K).clamp(.004,1.)
 nu=(2./var).clamp(3.,180.)
 return p,t.stack(obj),med,nu
def samples(x,W,mu,ind,K=24):
 # For each calibration record, draw a fixed contiguous segment. No held fold can be indexed.
 b=len(ind)
 z=lng(np.stack([np.delete(np.arange(18),i) for i in ind]))
 assert (z!=lng(ind)[:,None]).all()
 z=z[:,:,None].expand(-1,-1,200).flatten(1)
 ix=t.arange(200,device='cuda').repeat(17)[None].expand(b,-1)
 rng=np.random.default_rng(2120);rows=lng(rng.integers(0,141-K,(1,3400,1)))+t.arange(K,device='cuda')
 spectra=x[z[...,None],ix[...,None],rows]
 basis=W@spectra.flatten(1,2).mT
 y=mu.permute(0,1,3,2)[t.arange(b,device='cuda')[:,None,None],ix[...,None],rows]
 return (basis-y.flatten(1,2).mT)*(17./16.)**.5
@t.inference_mode()
def train(s):
 assert s in ALL
 if rotor(s).exists():return
 setup(154);tic=time.time()
 x=gpu(src.eeg(s)[...,:160].copy())
 v=inn.stacked(x.diff(dim=-1),inn.instances(20)).permute(0,1,3,2).contiguous()
 W,mu=fetch(s,66,('W','mu'))
 out={}
 for ind in [list(range(i,i+4)) for i in range(0,16,4)]+[[16,17]]:
  z=samples(v,W[ind],mu[ind],ind)
  for K in (24,3):
   rot,obj,med,nu=rotate(z,K,reg=.30 if K==24 else .57)
   for key,data in zip(['P','trend','med','nu'],[rot,obj.permute(1,0,2),med,nu]):
    out.setdefault(key+str(K),[]).append(data.cpu().numpy())
 out={k:np.concatenate(a) for k,a in out.items()}
 for k in ('24','3'):
  z=out['P'+k];assert np.abs(z@z.transpose(0,2,1)-np.eye(66)).max()<1.e-5
  a=out['trend'+k].mean((0,2))
  print('sensor',s,k,np.round(a[[0,5,-1]],5),np.percentile(out['nu'+k],[5,50,95]).round(2),flush=True)
 save(rotor(s),**out)
 print('rotation',s,round(time.time()-tic,2),'sec',flush=True)
def excess(q,g,common,dr,meta,mode='ica',index=None):
 # Compute corrections to the spherical-Gaussian log odds, always using the true prefix length.
 n,h,r,m=q.shape
 if index is None:index=np.arange(g.shape[0])
 seq=t.arange(n*h,device='cuda')
 both=seq[None]*40+g
 val,back=t.unique(both,return_inverse=True)
 record=val//40;patch=val%40;fold=record//h
 stop=lng(np.asarray(index)*5+19)
 obs=q.flatten(0,1)[record]-common[fold,patch]
 candidates=dr[fold,patch];rank=dr.size(-2)
 out={}
 def cuts(a):return a[back,:,stop[:,None]]
 def add(k,v):out[k]=center(v,-1)
 times=t.arange(1,m+1,device='cuda').float()
 def transform(name,R,nu,level):
  if R is None:
   bg=obs[:,:rank];sig=candidates;unit=t.ones_like(bg[:,:,0]);strength=unit*20
  else:
   mat=R[fold]
   bg=mat@obs;sig=mat[:,None,:,:rank]@candidates
   unit=level[fold].clamp(.2,2.)
   strength=nu[fold]
  energy=(bg[:,None]-sig).square()
  # Spherical reference. All likelihood corrections are incremental, no common term.
  ll=(bg[:,None]-.5*sig)*sig;ref=ll.sum(-2).cumsum(-1)
  lin=cuts(ref)
  S=energy.cumsum(-1)
  def student(a,v,inc=''):
   pp=a[:,None,:,None];scale=v[:,None,:,None]
   adj=-.5*((pp+times)*t.log1p(S/(pp*scale))).sum(-2)
   add(name+inc,cuts(adj)-lin)
  student(0.*unit+20.,0.*unit+1.,'20')
  student(0.*unit+90.,0.*unit+1.,'90')
  student(strength,unit*.50+.50,'emp')
  for w in [3.,10.]:
   val=(-.5*(w+1)*t.log1p(energy/w)).sum(-2).cumsum(-1)
   add(name+'tail'+str(int(w)),cuts(val)-lin)
  # Independent changes in the noise scale of each source every 20 ms.
  for k in [5,20]:
   z=energy.unflatten(-1,(m//k,k))
   sizes=t.arange(1,k+1,device='cuda').float()
   p=8 if k==5 else 14
   rolling=-.5*((p+sizes)*t.log1p(z.cumsum(-1)/p)).sum(-3)
   adj=rolling+t.nn.functional.pad(rolling[...,-1].cumsum(-1)[...,:-1],(1,0))[...,None]
   add(name+'chunk'+str(k),cuts(adj.flatten(-2))-lin)
  weights=(unit*.85+.15).reciprocal().clamp(.45,3.)
  add(name+'cal',cuts((ll*(weights[:,None,:,None]-1.)).sum(-2).cumsum(-1)))
  # prefix-only scale inferred without conditioning on a specific gaze hypothesis
  e=bg.square().cumsum(-1)
  llcum=ll.cumsum(-1)
  a=(18+times)/(18+e)
  add(name+'gate',cuts((llcum*(a-1.)[:,None]).sum(-2)))
  p=bg.square().unflatten(-1,(m//5,5)).mean(-1).repeat_interleave(5,dim=-1)
  add(name+'gate5',cuts((ll*((2+p).reciprocal()*3.-1.)[:,None]).sum(-2).cumsum(-1)))
 if mode in ('all','plain'):transform('raw',None,None,None)
 for k in ['24','3']:
  if mode not in ('all','ica',k):continue
  transform('rot'+k+'_',meta['P'+k],meta['nu'+k],meta['med'+k])
 return out
@t.inference_mode()
def experiment(s,tag='noise',rank=18):
 scopes(s);tic=time.time();setup(321)
 mu,q=fetch(s);ct,dr,z=template(mu[:,:,:rank])
 b=mu.unflatten(1,(40,5)).mean(2)
 g=currentg(s)
 meta={k:gpu(y) for k,y in load(rotor(s)).items()}
 data=[]
 for start in range(0,18,3):
  ii=slice(start,start+3);sl=slice(start*200,(start+3)*200)
  zz=excess(q[ii],g[:,sl],b[ii],z[ii],{k:y[ii] for k,y in meta.items()},mode='all')
  data.append(zz)
 evalbank(s,{k:t.cat([z[k] for z in data],1) for k in data[0]},tag)
 print('noise',s,round(time.time()-tic,2),flush=True)
if __name__=='__main__':
 for i in sys.argv[1:]:
  s=int(i);train(s)
  if s in DEV:experiment(s)

