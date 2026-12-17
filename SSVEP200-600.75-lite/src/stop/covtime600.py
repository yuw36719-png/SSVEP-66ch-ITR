"""Smooth training, exactly causal test. Direction-coded variance without using the current trial's suffix."""
from covar600 import *
def spectral(re,y,c,d,g,p,settings,strength=1.):
 b=len(y)
 x=layout(re,p)
 q=layout(y,p)
 z=layout(c[:,:,None]+d,p).flatten(1,2)
 dx=x.unflatten(2,(40,5)).permute(0,3,1,2,4).flatten(2,3).contiguous()
 Sv=dx.mT@dx/640.
 n=Sv.size(-1);k=n//p
 C=Sv.mean(1,keepdim=True)
 S=Sv-C
 tags=(t.arange(n,device='cuda')//p)
 data=t.cat([q[:,None].expand(-1,5,-1,-1),z.unflatten(1,(40,5)).transpose(1,2)],2)
 I=t.eye(n,device='cuda')
 def conditional(m):
  L=t.linalg.cholesky(I+(m+m.mT)*.5)
  h=t.linalg.solve_triangular(L,data.mT,upper=False).mT
  pts=h.unflatten(-1,(28,p*5)).transpose(2,3)
  R=pts[...,200:,:];a=pts[...,:200,:]
  log=a@R.mT-.5*R.square().sum(-1)[...,None,:]-.5*a.square().sum(-1)[...,None]
  ld=L.diagonal(dim1=-2,dim2=-1).log().unflatten(-1,(28,p*5)).sum(-1)
  w=(log-ld[...,None,None]).cumsum(2)[:,:,3:]
  return pick(w.permute(2,0,3,4,1).flatten(1,2),g)
 base=conditional(t.zeros_like(S))
 # S[a,i,t*p+c,u*p+h] is the variance difference specific to one direction i.
 # Smooth along same-lag diagonals; endpoints use available training samples.
 def smooth(m,h):
  if h==0:return m
  b=t.arange(k,device='cuda')[:,None]
  # append a zero margin along both time axes.
  shifts=t.arange(-h,h+1,device='cuda')
  # Integral along matrix diagonals with zero padding, diagonals indexed by lag
  j=t.arange(k,device='cuda')
  ix=j[:,None]+j[None,:]
  keep=ix<k
  v=m.unflatten(-1,(k,p)).unflatten(-3,(k,p)).transpose(-2,-3)
  cols=v[:,:,j[:,None],ix.clamp_max(k-1)]
  col0=t.nn.functional.pad((cols*keep[...,None,None]).cumsum(2),(0,0,0,0,0,0,1,0))
  lo=(j-h).clip(0);hi=(j+h+1).clip(0,k)
  n=(t.minimum(hi[:,None],k-j[None])-lo[:,None]).clip(1)
  x=(col0[:,:,hi]-col0[:,:,lo])/n[...,None,None]
  a,b=j[:,None],j[None,:]
  r=x[:,:,t.minimum(a,b),abs(a-b)]
  r=t.where((b>=a)[...,None,None],r,r.mT)
  return r.transpose(-2,-3).flatten(-2).flatten(-3,-2)
 res={}
 for h,scales in settings:
  R0=smooth(S,h)
  for band in scales:
   w=t.exp(-.5*((tags[:,None]-tags[None])/band)**2)
   delta=R0*w
   alpha=.06 if h==0 else (.15 if h<=8 else .26)
   a=conditional(delta*(alpha*strength))
   res[f'r{p}_t{h}_l{band}']=center(a-base,-1)
 return res
@t.inference_mode()
def run(s,tag='taper'):
 scopes(s);setup(42);tic=time.time()
 W,u,meta=data(s);g=currentg(s);allrows=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));R=meta['P24'][ix];nu=meta['nu24'][ix];med=meta['med24'][ix]
  tr,q=calibrated(u,R@W[ix],ix);j=slice(start*200,(start+3)*200);a={}
  re,y,c,d=process(tr,q,nu,med,'root')
  for p in [3,5,8]:
   settings=[(h,[4,13,35]) for h in [0,2,6,13,40,140]]
   a.update(spectral(re,y,c,d,g[:,j],p,settings))
  allrows.append(a)
  print('windowed',s,start,round(time.time()-tic,2),flush=True)
 evalbank(s,{k:t.cat([a[k] for a in allrows],1) for k in allrows[0]},tag)
 if s<=5:
  ref=np.load('cache/disp%02d.npz'%s)['root_p5_13_flat'];y=load(f'cache/{tag}{s:02}.npz')['r5_t0_l13']
  print('compare zero smooth',s,abs(ref-y).max(),np.std(y))
  assert abs(ref-y).max()<.002
if __name__=='__main__':
 for s in sys.argv[1:]:run(int(s))
