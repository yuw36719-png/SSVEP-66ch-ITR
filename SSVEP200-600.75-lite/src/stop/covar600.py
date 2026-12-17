"""Causal innovation refinement after the spatial rotation. Full/tapered training covariance and label-conditional variability."""
from markov600 import *
from hybrid600 import dot_by_time,pick
def process(tr,q,nu,med,mode='root'):
 b,n,g,r,k=tr.shape
 if mode=='root':
  yy=t.cat([tr.flatten(1,2),q],dim=1)
  yy=yy-tr.mean((1,2),keepdim=False)[:,None]
  z=latent(yy,nu,med,strength=1.4,power=.5)
  tr=z[:,:3400].unflatten(1,(17,200));q=z[:,3400:]
 U,c,d=forecast_templates(tr,15)
 S=U[:,None,None]@tr
 Y=U[:,None]@q
 residual=S-S.mean(1,keepdim=True)
 return residual,Y,c,d
def layout(x,p):
 return x[...,:p,:].transpose(-1,-2).flatten(-2).contiguous()
def refit(y,v,C,p,ridge,band):
 # Cholesky solve in time-major order, so later query samples receive coefficient exactly zero in all earlier bins.
 n=y.size(-1)
 if band:
  a=t.arange(n,device='cuda')//p
  w=t.exp(-.5*((a[:,None]-a[None])/band)**2)
  S=C*w
 else:S=C
 I=t.eye(n,device='cuda')
 B=(1.-ridge)*S+ridge*I
 L=t.linalg.cholesky((B+B.mT)*.5)
 ys=t.linalg.solve_triangular(L,t.cat([y,v],1).mT,upper=False).mT
 h=ys.reshape(*ys.shape[:2],n//p,p).transpose(-1,-2)
 return h[:,:200],h[:,200:].unflatten(1,(40,5))
def common(res,y,c,d,g,p):
 b=len(y);x=layout(res,p)
 q=layout(y,p);z=layout(c[:,:,None]+d,p).flatten(1,2)
 C=x.flatten(1,2).mT@x.flatten(1,2)/3200.
 result={}
 ref=pick(dot_by_time(y[:,:,:p],(c[:,:,None]+d)[:,:,:,:p]),g)
 for ridge,band in [(.8,None),(.5,None),(.18,None),(.68,7.),(.25,13.),(.5,24.)]:
  Y,u=refit(q,z,C,p,ridge,band)
  s=pick(dot_by_time(Y,u),g)
  result[f'corr{p}_{ridge}_{band}']=center(s-ref,-1)
 # ERP-locked residual variability pooled across the 40 blocks but fitted separately to each of five gaze roles.
 if p in [5,10]:
  dx=x.unflatten(2,(40,5)).permute(0,3,1,2,4).flatten(2,3).contiguous()
  Sv=dx.mT@dx/640.
  for mix in [.025,.1]:
   # isolate the change from direction-conditional covariance (determinant included)
   u=t.arange(q.size(-1),device='cuda')//p
   w=t.exp(-.5*((u[:,None]-u[None])/13.)**2)
   I=t.eye(q.size(-1),device='cuda')
   B=(.6*C*w+.4*I)
   def likelihood(matrix):
    L=t.linalg.cholesky((matrix+matrix.mT)*.5)
    data=t.cat([q[:,None].expand(-1,5,-1,-1),z.unflatten(1,(40,5)).transpose(1,2)],2)
    h=t.linalg.solve_triangular(L,data.mT,upper=False).mT
    pts=h.unflatten(-1,(28,p*5)).transpose(2,3)
    R=pts[...,200:,:];a=pts[...,:200,:]
    # Evaluate only requested block ids; channels within the completed packet are simultaneous.
    ll=a@R.mT-.5*R.square().sum(-1)[...,None,:]-.5*a.square().sum(-1)[...,None]
    ld=L.diagonal(dim1=-2,dim2=-1).log().unflatten(-1,(28,p*5)).sum(-1)
    f=(ll-ld[...,None,None]).cumsum(2)[:,:,3:]
    return pick(f.permute(2,0,3,4,1).flatten(1,2),g)
   if mix==.025:ref2=likelihood(B[:,None].expand(-1,5,-1,-1))
   s=likelihood(B[:,None]+mix*(Sv-C[:,None])*w)
   result[f'var{p}_{mix}']=center(s-ref2,-1)
 return result
def compute(s,part='covar',settings=(5,10,15)):
 scopes(s);setup(873);tic=time.time()
 W,u,meta=data(s);g=currentg(s)
 rows=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));R=meta['P24'][ix];nu=meta['nu24'][ix];med=meta['med24'][ix]
  tr,q=calibrated(u,R@W[ix],ix)
  re,y,c,d=process(tr,q,nu,med)
  j=slice(start*200,(start+3)*200)
  a={}
  for p in settings:a.update(common(re,y,c,d,g[:,j],p))
  rows.append(a)
  print('covar',s,start,round(time.time()-tic,2),flush=True)
 evalbank(s,{k:t.cat([a[k] for a in rows],1) for k in rows[0]},part)
if __name__=='__main__':
 with t.inference_mode():
  for s in sys.argv[1:]:compute(int(s))
