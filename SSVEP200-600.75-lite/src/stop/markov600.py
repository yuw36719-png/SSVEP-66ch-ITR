"""Causal latent source variance model. Uses a finite sum for the current short packet, exact 5-sample boundaries."""
from field600 import *
def latent(y,nu,med,rho=.8,temp=1.,strength=1.,power=1.,base=.0):
 # All measurement scales and switching priors are fixed on the calibration fold.
 b,n,c,k=y.shape
 x=y.unflatten(-1,(k//5,5));var=x.square().mean(-1)
 sigma=(2./nu+.013).sqrt().clamp(.11,.92)*strength
 scale=(med*.90+.10).clamp(.1,1.6)
 eta=gpu([-2.,-1.15,-.5,.0,.55,1.3,2.2,4.2])
 inv=(1./(scale[...,None]*(sigma[...,None]*eta).exp()+base)).clip(.01,5.)
 prior=gpu([.045,.12,.19,.27,.19,.124,.057,.004])
 prior=prior/prior.sum()
 inv=inv[:,None];log=inv.log()
 weights=[];pi=prior
 for h in range(k//5):
  # For a constant variance over one new packet the likelihood is proportional to precision^(5/2) times exp(-energy*precision/2).
  raw=2.5*temp*(log-var[...,h,None]*inv)
  raw=raw-raw.amax(-1,keepdim=True)
  post=pi*raw.exp()
  post=post/post.sum(-1,keepdim=True).clamp_min(1.e-12)
  weight=(post*inv).sum(-1)
  if power!=1.:weight=weight**power
  weights.append(weight)
  pi=rho*post+(1.-rho)*prior
 return (x*t.stack(weights,-1)[...,None]).flatten(-2)
def variance_core(s,trial,query,nu,med,config,g,rawref,spherical=None):
 y=t.cat([trial.flatten(1,2),query],dim=1)
 mu=trial.mean((1,2),keepdim=False)[:,None]
 pri,kw,discount=config
 center0=mu if discount else 0.
 if pri=='roll':
  v=chunked(y-center0,nu,kw['kind'])
 elif pri=='alt':
  v=chunked(y-center0,nu*.5,'rollroot')
 else:
  v=latent(y-center0,nu,med,**kw)
 z=v[:,:3400].unflatten(1,(17,200))
 U,c,d=forecast_templates(z,18)
 q=U[:,None]@v[:,3400:]
 return {rank:evidence(q[:,:,:rank],g,c[:,:,:rank],d[:,:,:,:rank]) for rank in [7,15]}
def configurations():
 return {
  'ref':('roll',dict(kind='identity'),False),'fixed':('roll',dict(kind='rollsoft'),False),
  'static':('h',dict(rho=0.),True),'slow':('h',dict(rho=.93),True),'fast':('h',dict(rho=.52),True),'basic':('h',dict(),True),
  'aggressive':('h',dict(rho=.88,strength=1.6),True),'mild':('h',dict(temp=.6,strength=.8),True),
  'noise':('h',dict(temp=.83,base=.24),False),'root':('h',dict(power=.50,strength=1.4),True),'without':('h',dict(),False)}
@t.inference_mode()
def explore(s,tag='markov'):
 scopes(s);setup(752);tic=time.time()
 W,v,meta=data(s);g=currentg(s)
 result=[]
 for start in range(0,18,3):
  ix=list(range(start,start+3));d={};j=slice(start*200,(start+3)*200);gi=g[:,j]
  R=meta['P24'][ix];nu=meta['nu24'][ix];med=meta['med24'][ix]
  tr,q=calibrated(v,R@W[ix],ix)
  for key,cf in configurations().items():
   out=variance_core(s,tr,q,nu,med,cf,gi,None)
   if key=='ref':ref=out
   elif key=='fixed':fixed=out
   for k,z in out.items():
    if key!='ref':d[f'{key}_{k}']=z-ref[k]
    if key not in ['fixed','ref']:d[f'{key}x_{k}']=z-fixed[k]
  result.append(d)
  print('variance',s,start,round(time.time()-tic,2),flush=True)
 evalbank(s,{k:t.cat([a[k] for a in result],1) for k in result[0]},tag)
if __name__=='__main__':
 for s in sys.argv[1:]:explore(int(s))

