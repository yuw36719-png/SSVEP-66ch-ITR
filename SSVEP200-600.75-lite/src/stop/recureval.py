"""Use non-overlapping conditional outcomes to compute the cost/benefit of at least one more observation."""
import interpret600 as intr
from eval600 import *
from blockeval import logit
SEEDS=[928,1239,404]
def recursive(s,seeds=SEEDS,tag='rec'):
 scopes(s)
 a=[load(f'cache/{tag}_{s:02}_{j}.npz') for j in seeds]
 assert all(x['donors'].tolist()==ids(s,ALL) for x in a)
 return tuple(np.mean([y[k] for y in a],axis=0) for k in ['adj','win','duration'])
def expected(z,data,eta=.50,price=.0174,ext=1.):
 adj,win,duration=data
 d=z['d'];b=z['b'];p=z['p']
 p0=np.concatenate([b[...,None]*p,(1.-b)[...,None]],-1)
 posterior=softmax(np.log(p0.clip(1.e-12))+eta*adj,-1)
 selected=d[...,None]==np.arange(6)
 succ=expit(win)
 wait=np.minimum(duration,24.-np.arange(len(p))[:,None,None]).clip(1.)
 positive=(~selected)*posterior*succ
 negative=selected*posterior*(1.-succ)
 gain=positive[...,:5].sum(-1)+ext*positive[...,5]
 loss=negative.sum(-1)
 cost=(posterior*wait).sum(-1)*price
 ratio=np.log((gain+.003)/(loss+cost+.003))
 return dict(ratio=ratio,gain=gain,loss=loss,cost=cost,diff=(gain-loss-cost)/.056,
  outside=positive[...,5],adj=adj,positive=positive,negative=negative,p=posterior)
