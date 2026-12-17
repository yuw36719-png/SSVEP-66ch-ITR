"""Query-local reasoning and sufficient statistics. This module never accepts a true query label.
All networks are trained outside the target person. The 17-round calibration bank is queried by fold id.
"""
from pair600 import *
from calib600 import file_stats
from blockeval import logit
from private600 import pv
from dataclasses import dataclass
from pathlib import Path
BRS=[1297,657,168]
def mixbranch(s,seeds=BRS):
 scopes(s)
 rec=[load(f'cache/branch_{s:02}_{j}.npz') for j in seeds]
 assert all(a['donors'].tolist()==ids(s,ALL) for a in rec)
 return {k:np.mean([a[k].astype('f') for a in rec],0,dtype='f') for k in ['logit','win','delay']}
def acquire(s,seeds=BRS):
 scopes(s)
 x=features(s)
 v,p,q=update(x,views(s))
 score,mu,sd=races(s)
 branch=mixbranch(s,seeds)
 with np.load(REF/f'cache/bank{s:02}.npz') as b:
  raw=b['ref']
  assert np.array_equal(x['g'],b['g'])
 with np.load(file_stats(s)) as f:
  priors={k:f[k] for k in ['acc0','temperature','curve','speed1']}
 with np.load(pv(s)) as f:
  waves=f['shift'];variance=f['r5_t0_l13']
 a=dict(g=x['g'].astype(int),v=v,p=p,q=q,raw=raw,pb=x['pb'],competitor=x['rival'],share=x['share'],risk=x['risk'],prior=x['pr'],fee=x['q'],
     fac=x['fac'],block_logit=outsiders(x['g'],logits_group(s,BSEEDS)),shift=waves,variation=variance,
     basis=.095*correction(s),race=score,mu=mu,sd=sd,branch=branch['logit'],future=expit(branch['win']),delay=branch['delay'])
 fixed=dict(dist=x['dist'],**priors)
 return a,fixed
def trim(a,idx,n=25):
 return {k:v[:n,idx].copy() for k,v in a.items()}
def contest(a,d,base):
 # For each rival, compare the same oriented margin under all four observers.
 out=D!=d[...,None]
 def margin(z):return np.where(out,take(z,d)[...,None]-z,1.e5)
 evidence=np.stack([margin(a['v']),margin(a['race']),margin(a['v']+base),margin(a['raw'])*1.45])
 least=(evidence.mean(0)-1.05*evidence.std(0)).min(-1)
 return least
def live(x,a):
 return dict(x,g=a['g'],pb=a['pb'],share=a['share'],rival=a['competitor'],risk=a['risk'],pr=a['prior'],q=a['fee'],fac=a['fac'])
def baseline(a,fixed,owner):
 x=live(dict(dist=fixed['dist']),a)
 r0,meta=risk(x,a['v'],a['p'],owner=owner)
 reached=np.maximum.accumulate(r0<=.70,axis=0)
 return x,choose(x,a['v']),r0,reached
def evidence(a,fixed,owner,coef=.12,var=.10,mark=.14,cross=.75,fusion=.5,advice=.13,boost=0.):
 x,ref,oldrisk,reached=baseline(a,fixed,owner)
 pb=blend(x['pb'],a['block_logit'],cross,1.,'odds')
 x=dict(x,pb=pb)
 l=np.log(((1.-fusion)*a['p']+fusion*a['q']).clip(1.e-30))
 linear=a['v']+a['basis']
 adj=advice*(.91*ctr(a['race'])-ctr(linear))
 physical=(mark*a['shift']).astype('d')+var*a['variation']
 raw=a['v']+adj+physical
 move=coef*(.94*ctr(a['branch'])-ctr(raw))
 v=raw+move
 lp=l+physical+.60*adj+.72*move
 post=softmax(lp+boost*(ctr(lp)-ctr(np.log(a['p'].clip(1.e-30)))),axis=-1)
 h=choose(x,v)
 r,m=risk(x,v,post,owner=owner);d=m['d']
 # Shadow proposal calibrated without the two new measurements.
 shadow=(linear+adj).argmax(-1)
 lower=contest(a,shadow,a['basis'])
 waived=(shadow==4)&(lower<1.4)&~reached
 trust=expit(44.*(fixed['acc0'][owner]-.89))
 lead=take(a['race'],d)-np.where(d[...,None]!=D,a['race'],-1.e8).max(-1)
 release=waived*(1.-trust*(lead<1.2))
 t0=np.arange(len(v))[:,None]
 personal=fixed['speed1'][t0,owner,a['g'],d].clip(.05,4.)
 speed=(.6*personal+.4*np.sqrt(.5*m['speed']))**2
 adaptive,pairs=mixrule(x,v,post,d,speed,m)
 cal=.81*(adaptive-m['dp'])
 out=dict(ref=ref,oldrisk=oldrisk,reached=reached,r=r-.7,h=h,v=v,p=post,d=d,b=pb,g=x['g'],cal=cal,speed=speed,
  per=pairs,prior_pairs=m['per'],shadow=shadow,waived=waived,release=release,lead=lead,bound=lower,expert=m['expert'],
  dp=m['dp'],delta=m['delta'],trust=np.broadcast_to(trust,pb.shape))
 return out
def challenge(a,z,j=4,ratio=.64,beta=.5,price=.0174,fee=.93,alternative=None):
 v=z['v'];p=z['p'];d=z['d'];b=z['b'];n=len(v)
 gap=(v[...,None]-v[...,None,:])*ratio
 mu=a['mu'][...,j];sd=a['sd'][...,j]
 if alternative=='permuted':
  order=[4,3,0,2,1];mu=mu[...,order,:][...,order];sd=sd[...,order,:][...,order]
 elif alternative=='flat':
  mask=(~np.eye(5,dtype=bool))
  def avg(u):return (u*mask).sum((-1,-2),keepdims=True)/20.
  mu=avg(mu);sd=avg(sd)
 prob=tcdf((gap+mu)/sd)
 prob[...,D,D]=1.
 # Conditional on each true direction: least favorable single challenger and joint survival surrogate.
 survive=beta*prob.prod(-1)+(1.-beta)*prob.min(-1)
 duration=np.minimum(LAGS[j],24-np.arange(n)[:,None]).clip(1.)
 same=(d[...,None]==D)
 def opportunity(chance):
  rescued=(~same)*b[...,None]*p*chance
  lost=same*b[...,None]*p*(1.-chance)
  positive=rescued.sum(-1)+fee*(1.-b)
  negative=lost.sum(-1)+price*duration
  risk=np.log((positive+.004)/(negative+.004))
  return risk,rescued,lost
 sr,save1,harm1=opportunity(survive)
 branch_idx={0:0,2:1,4:2,5:3}.get(j)
 if branch_idx is None:return dict(race_risk=sr,survive=survive,save1=save1,harm1=harm1)
 future=a['future'][...,branch_idx]
 if alternative=='permuted':future=future[...,order]
 elif alternative=='flat':future=future.mean(-1,keepdims=True)
 br,save2,harm2=opportunity(future)
 return dict(race_risk=sr,branch_risk=br,survive=survive,future=future,save1=save1,harm1=harm1,save2=save2,harm2=harm2)
def policy(z,out,mix=.50,waive=.30,share=.60):
 # The first eligible instant is final. Costs are indexed by the observed prefix length.
 extension=(1.-mix)*(out['race_risk']+1.035)+mix*(out['branch_risk']+1.04)
 return (1.-share)*z['r']+share*extension+.15*z['cal']-waive*z['release']
