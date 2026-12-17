"""Competing posterior over all 200; selective replacement permitted even at the deadline."""
from core import *
import decide as dec
def joint_maps(s,b):
    raw=np.load(folder(s)/f'joint{s:02}.npy')
    u=np.exp(raw)
    u=u/u.sum((2,3),keepdims=True)
    idx=(np.arange(len(u))[:,None],np.arange(u.shape[1]),b['patch'])
    center=u[idx].copy()
    total=center.sum(-1)
    local=center/total.clip(1e-29)[...,None]
    u[idx]=0.
    alt=u.reshape(len(u),-1,200)
    best=alt.argmax(-1)
    rival=take(alt,best)/(alt.sum(-1).clip(1e-26))
    return total,local,best,rival
def combine(b,u,jm,cfg):
    g,local,rival,ratio=jm
    old,stat,res=[cfg[k] for k in ['old','stat','response']]
    v=u*(1-old)+old*b['old']
    lp=v[:,:,:5]
    pb=v[:,:,5]
    w=cfg['joint']
    beta=cfg['local']
    l=(1-beta)*lp+beta*np.log(local.clip(1.e-8))
    r=(1-stat-res)*l+stat*b['z']/3+res*b['skip']*.5
    d=r.argmax(-1)
    p=softmax(l,axis=-1)
    pb=(1-w)*pb+w*g
    pc,fs=dec.factors(b,d,p,pb,True)
    other=(1-pb)*ratio
    use=other>cfg['switch']*pc
    h=np.where(use,rival,5*b['patch']+d)
    # Keep the same request for more evidence while the first stage is unresolved.
    return h,np.where(use,other,pc),fs,use
def selected(s,mode,seed=None):
    modes=mode.split('+')
    return np.mean([dec.pred(s,m,seed) for m in modes],axis=0)
def explore(s):
    b=dec.base(s)
    jm=joint_maps(s,b)
    ref,t0,_=prev(s)[0]
    r0,a0,m0=score(ref,t0)
    rows=[]
    for mode in ['recurrent','recurrent_small','recurrent+recurrent_small+compact']:
        u=selected(s,mode)
        for old,stat,res in [(.45,.15,.22),(.3,.28,.12),(.25,.15,.25)]:
            for w,local in [(0.,0.),(.3,0.),(.6,0.),(1.,0.),(.4,.12),(.4,.25)]:
                cfg=dict(old=old,stat=stat,response=res,joint=w,local=local,switch=1.)
                y,pc,fs,use=combine(b,u,jm,cfg)
                label=100*((y[t0,A]==Y).mean()-a0)
                for k in ['alt','lookmix','lookmix2','even','urgent','straight','lookuni','axis']:
                    for thr in np.arange(-.6,.401,.05).round(2):
                        at=first(fs[k],thr)
                        h=y[at,A]
                        de=use[at,A]
                        i,a,m=score(h,at)
                        rows.append([s,mode,old,stat,res,w,local,k,thr,i,a,m,i-r0,100*(a-a0),m-m0,label,
                                    de.sum(),((h==Y)&de).sum(),(h//5!=Y//5).sum()])
    return pd.DataFrame(rows,columns='sid mode old stat response joint local policy threshold itr acc ms di da dt labels switch correction outside'.split())
def summarize():
    a=pd.concat([explore(s) for s in range(1,6)])
    keys=list(a.columns)[1:9]
    d=dec.rollup(a,keys).merge(a.groupby(keys)[['switch','correction','outside']].sum().reset_index())
    a.to_csv(ROOT/'dev/fusions.csv.gz',index=False)
    d.to_csv(ROOT/'dev/fusions_mean.csv',index=False)
    for expr in ['da>=0','da>=.7','da>=1.1 and da_min>=-.25']:
        print(expr,d.query(expr).drop_duplicates(['joint','local']).head(6).round(4).to_string(index=False))
if __name__=='__main__':summarize()
