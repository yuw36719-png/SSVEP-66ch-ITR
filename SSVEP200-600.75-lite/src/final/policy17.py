"""Runtime decision module. All arrays refer to a prefix, personal calibration, or previously trained weights."""
from decision17 import *
import ensemble17 as en
def brain(s):
 check(s);en.setup(265)
 obs=en.prepare(s)
 results=[]
 for seed in en.SEEDS:
  dest=HERE/f'locks/value_{1+en.panel.mt.fold(s):02}_{seed}.pt'
  p=en.dual.predict(dest,s,obs,seed)
  results.append(p)
 return {k:np.mean([u[k] for u in results],axis=0) for k in results[0]}
def current(a,c,idx,x,pred):
 b=P.forward(a,c,idx)
 r=P.total(b,**opt)
 changed=push(a,c,b,idx,x)
 z=prior_stage(a,c,b,x)
 w=evaluate_wait(z,pred)
 orig=np.tanh(.5*b['rec']['ratio'])
 learn=w['learned']
 leader=w['p'];d=z['d'];win=take(leader,d);v=take(z['p'],d)*z['b']
 relative=np.tanh(.8*np.log((1.003-win)/(1.003-v)))
 ready=b['z']['reached']
 feats=dict(ref=r,dyn=changed['dyn'],after=ready*changed['dyn'],advise=learn-orig,
     admission=(~ready)*learn,protection=ready*(learn-orig),timing=np.tanh((np.arange(len(r))[:,None]-6.)/6.),
     role=(d==4)*1.,rate=w['cheap']-w['expensive'],analog=b['pre'],rel=relative,risk=changed['net'])
 assert np.isfinite(changed['dyn']).all()
 return dict(base=b['h'],h=changed['h'],feats=feats,correct=w['gain'],damage=w['loss'],cost=w['cost'],g=z['g'])
def decide(m,params):
 r=sum(w*m['feats'][name] for name,w in params['weights'].items() if w)
 assert np.isfinite(r).all()
 return m['h'],r
def run(s):
 # Only the calibration identifier is passed into the score functions
 check(s)
 a,c=P.acquire(s);b=P.forward(a,c,A//200)
 b['raw_taper']=a['taper']
 inc=delta(sensor_bank(s),b)['total']
 pred=brain(s)
 out=current(a,c,A//200,inc,pred)
 return out,(a,c,inc,pred)
