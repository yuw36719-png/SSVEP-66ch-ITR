"""Nonlinear source-wise adaptive filtering fitted within each outer training split."""
from ica600 import *
def data(s):
 a=load(rotor(s))
 with np.load(cachepath(s)) as f:W=gpu(f['W'])
 x=gpu(src.eeg(s)[...,:160].copy())
 u=inn.stacked(x.diff(dim=-1),inn.instances(20))
 return W,u,{k:gpu(v) for k,v in a.items()}
def calibrated(v,W,idx):
 b,l,r,k=v.shape
 assert b==18 and l==200 and r==1320
 y=(W.flatten(0,1)@v.permute(2,0,1,3).reshape(r,-1)).view(len(idx),66,18,200,k).permute(0,2,3,1,4)
 jj=lng(np.stack([np.delete(np.arange(18),j) for j in idx]))
 tr=y[t.arange(len(idx),device='cuda')[:,None],jj]
 q=y[t.arange(len(idx),device='cuda'),lng(idx)]
 return tr,q
def chunked(x,nu,kind):
 # Every complete five-sample chunk belongs to one decision interval.
 if kind=='identity':return x
 b=x.size(0);k=x.size(-1);r=x.size(-2)
 data=x.reshape(b,-1,r,k)
 nu=nu[:,None,:,None]
 if kind.startswith('winsor'):
  return (3.2*t.tanh(data/3.2)).view_as(x)
 if kind.startswith('point'):
  return (data*6./(4.+data.square())).view_as(x)
 e=data.unflatten(-1,(k//5,5)).square().sum(-1)
 def run(a,n=4):
  # Local trailing sums computed per chunk. Partial chunks are forbidden.
  h=a.cumsum(-1)
  return h-t.nn.functional.pad(h[...,:-n],(n,0))[...,:a.size(-1)]
 if kind.startswith('sum'):
  N=t.arange(5,k+1,5,device='cuda')
  energy=e.cumsum(-1)
 elif kind.startswith('roll'):
  N=t.arange(5,k+1,5,device='cuda').clamp_max(20.)
  energy=run(e)
 else:
  energy=e;N=5
 if kind.endswith('wide'):a=.4*nu.clamp(5.,80.)
 elif kind.endswith('hard'):a=nu.clamp(1.5,120.)*.16
 elif kind.endswith('soft'):a=nu.clamp(5.,130.)
 elif kind.endswith('root'):a=nu.clamp(3.,130.)*.25
 elif kind.endswith('tight'):a=4.
 else:a=12.
 amp=((N+a)/(energy+a)).clip(.07,4.)
 if kind.endswith('root'):amp=amp.sqrt()
 return (data.unflatten(-1,(k//5,5))*amp[...,None]).view_as(x)
def forecast_templates(tr,r=24):
 b,n,g,c,k=tr.shape
 mu=tr.mean(1)
 C=((tr@tr.mT).sum((1,2))-n*(mu@mu.mT).sum(1))/((n-1)*g*k)
 obj=dict(m=mu,R=C,dt=20)
 U=inn.spatial_filter(obj,inn.from_core(obj),r,frac=.94).flip(1)
 center0,raw,dr=template(U[:,None]@mu)
 return U,center0,dr
def features_subset(z,x,nu,kind,g,native=False):
 tr=chunked(z,nu,kind)
 U,ct,dr=forecast_templates(tr,24)
 q=U[:,None]@chunked(x,nu,kind)
 if native:return U,ct,dr,q
 out={}
 for k in [6,15,24]:
  out[k]=evidence(q[:,:,:k],g,ct[:,:,:k],dr[:,:,:,:k])
 return out
@t.inference_mode()
def explore(s,tag='smooth',variants=None):
 scopes(s);setup(331);tic=time.time()
 if variants is None:
  variants={24:['identity','winsor','point','slice12','slicewide','rollwide','rollsoft','rollroot','rollhard','rolltight','sumwide','sumsoft'],3:['slicewide','rollwide']}
 W,v,meta=data(s);g=currentg(s)
 result=[];base=0
 for start in range(0,18,3):
  ix=list(range(start,start+3));d={};j=slice(start*200,(start+3)*200);gi=g[:,j]
  for name,opts in variants.items():
   R=meta['P'+str(name)][ix];nu=meta['nu'+str(name)][ix]
   y,q=calibrated(v,R@W[ix],ix)
   for kind in opts:
    vals=features_subset(y,q,nu,kind,gi)
    if name==24 and kind=='identity':base=vals
    for k,a in vals.items():
     d[f'{name}_{kind}_{k}']=a-base[k]
     if kind=='identity':d[f'full_{k}']=a
  result.append(d)
  print('done',s,start,round(time.time()-tic,2),flush=True)
 evalbank(s,{k:t.cat([a[k] for a in result],1) for k in result[0]},tag)
 print('filtered',s,round(time.time()-tic,2),'s',flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:explore(int(s))

