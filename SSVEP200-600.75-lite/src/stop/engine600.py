"""Prefix-only explicit controller. No true trial label, test order, held-out duration or test-pool statistic.
The owner argument selects the 17-round calibration bank, never an identification feature in the rule.
"""
from foundation import *
from facts600 import monolithic,role
import interpret600 as I
from recureval import recursive,expected
from bridge600 import add_signal
def assemble(s):
 scopes(s)
 a,c=I.acquire(s)
 with np.load(I.pv(s)) as f:a['taper']=f['r5_t13_l13']
 with np.load(f'cache/neighbor{s:02}.npz') as f:
  x=f['site']
  a['actual']=x[...,:5].copy();a['theory']=x[...,5:10].copy();a['neff']=x[...,-1:].copy()
 for k,v in zip(('adj','win','cost'),recursive(s)):a['rec_'+k]=v
 return a,c
def combine(when,f,g):
 # Broadcast the Boolean guard only across direction, rival or horizon.
 assert f.shape==g.shape and f.shape[:2]==when.shape,(f.shape,g.shape,when.shape)
 return np.where(when.reshape(*when.shape,*([1]*(f.ndim-2))),f,g)
def choose_fields(when,x,y):
 return {k:combine(when,x[k],v) if x[k] is not v else v for k,v in y.items()}
def analog(a,d,p,prior=9.):
 other=p*(d[...,None]!=D)
 other/=other.sum(-1,keepdims=True).clip(.00001)
 stabilizer=prior/a['neff']
 # Empirical vs expected frequency in matched calibration histories. Positive if the leading claim deserves caution.
 err=np.log((a['actual']+.02+stabilizer)/(a['theory']+.02+stabilizer))
 return (other*err).sum(-1)-take(err,d)
def probability(probe):
 return .50*(probe['survive']+probe['future'])
def passes(a,c,owner,*,weak=.22,reference=.10,transfer=.75,mark=.14,var=.10,alternative=None,kind='guard'):
 z0=I.evidence(a,c,owner,boost=reference,mark=mark,var=var,cross=transfer)
 ready=z0['reached']
 active=(~ready)&(z0['d']!=4)
 if kind=='all':active=np.ones_like(active)
 elif kind=='off':active=np.zeros_like(active)
 elif kind=='early':active=~ready
 elif kind=='short':active=np.broadcast_to(np.arange(len(ready))[:,None]<=4,ready.shape)
 elif kind!='guard':raise ValueError(kind)
 if weak==0:active=np.zeros_like(active);z=z0
 else:
  alt=add_signal(a,c,owner,z0,weak*a['taper'])
  z=choose_fields(active,alt,z0)
 # Only current (time, trial) hypotheses are passed to each challenge.
 def challenge(j):return I.challenge(a,z,j=j,alternative=alternative)
 full=challenge(4);mid=challenge(2)
 u=I.policy(z,full)
 data=tuple(a['rec_'+k] for k in ('adj','win','cost'))
 # This branch considers the reference proposals even on earlier looks for which its result is gated out.
 # The history and the switch guard therefore do not depend on the decision to use the extra sensor.
 op=expected(z0,data,.80);op50=expected(z0,data,.50)
 h=z0['h'];loss=op50['loss'];stable=h==monolithic(h)
 harm=-.22*np.tanh(14.*(loss-monolithic(loss)))*stable
 d=z0['d'];p=z0['p'];other=p*(D!=d[...,None])/(1.-take(p,d)[...,None]).clip(1.e-6)
 quality=take(a['shift'],d)-(other*a['shift']).sum(-1)
 rising=.22*np.tanh(.80*(quality-monolithic(quality)))*stable
 # While not ready, compare current claims against matched calibration histories.
 gap=analog(a,d,p)
 # Once ready, the leader's expected conditional survival if waiting 4 or 14 looks.
 reserve=take(probability(mid)-probability(full),z['d'])
 case=np.tanh((gap+.09)/.21)
 late=np.tanh((reserve-.003)/.020)
 pre=(~ready)*case;post=ready*late
 advice=np.tanh(.50*op['ratio'])*ready
 return dict(z0=z0,z=z,full=full,mid=mid,u=u,rec=op,half=op50,advice=advice,harm=harm*ready,rise=rising*ready,
             pre=pre,post=post,gap=gap,reserve=reserve,active=active,stable=stable,h=z['h'])
def weigh(terms,*,memory=.10,reserve=.10,use=1.,rising=0.,advise=1.):
 # Low score favours immediate output. The estimate has no user-tunable time offset or retrospective correction.
 return (terms['u']+advise*terms['advice']+use*terms['harm']+rising*terms['rise']+memory*terms['pre']+reserve*terms['post'])
def first_answer(terms,cut,**kwargs):
 score=weigh(terms,**kwargs)
 assert np.isfinite(score).all() and len(score)==25
 allowed=score<=cut
 k=np.argmax(np.logical_or(allowed,T==24),axis=0)
 return terms['h'][k,np.arange(len(k))],k,score
